// VP8 / VPX boolean arithmetic (range) encoder.
//
// The exact inverse of `oxmpeg_codec_vp8::bool_decoder::BoolDecoder` (which
// is translated from FFmpeg's vpx_rac.h / vpx_rac.c). The interval update
// mirrors the decoder:
//
//   split = 1 + (((range - 1) * prob) >> 8)      // decoder: `low`
//   bit = 0: range = split                      // decoder: high = low
//   bit = 1: low += split; range -= split       // decoder: high -= low
//
// `low` is a window of pending bits; renormalisation shifts out its top
// byte once it is final, propagating a carry into already written bytes.
// The structure follows libvpx's `vpx_encode_bool` / `vpx_stop_encode`.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// VP8 boolean arithmetic encoder.
#[derive(Clone)]
pub(crate) struct BoolEncoder {
    /// Pending low bits of the current interval (24-bit window plus carry).
    low: u32,
    /// Current interval size, in [1, 255] before renormalisation.
    range: u32,
    /// Bits accumulated since the last emitted byte; negative while buffering.
    count: i32,
    /// Emitted bytes.
    buffer: Vec<u8>,
}

/// Number of left shifts needed to normalise `range` into [128, 256).
///
/// Same mapping as the decoder's `NORM_SHIFT` table for non-zero entries.
#[inline]
fn norm_shift(range: u32) -> u32 {
    debug_assert!((1..256).contains(&range));
    7 - (31 - range.leading_zeros())
}

impl BoolEncoder {
    /// Start a boolean-coded stream (`vpx_start_encode`; VP8 has no priming
    /// bit, unlike VP9's marker bit).
    pub(crate) fn new() -> Self {
        Self {
            low: 0,
            range: 255,
            count: -24,
            buffer: Vec::new(),
        }
    }

    /// Encode one boolean with probability `prob` (the value the decoder will
    /// pass to `BoolDecoder::get_prob`).
    pub(crate) fn put(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let mut range = split;
        if bit {
            self.low = self.low.wrapping_add(split);
            range = self.range - split;
        }
        let mut shift = norm_shift(range);
        range <<= shift;
        self.count += shift as i32;
        if self.count >= 0 {
            let offset = (shift as i32 - self.count) as u32;
            debug_assert!(offset >= 1);
            if (self.low << (offset - 1)) & 0x8000_0000 != 0 {
                // Carry: bump the last non-0xff byte and clear the 0xff run.
                let mut x = self.buffer.len();
                while x > 0 && self.buffer[x - 1] == 0xff {
                    x -= 1;
                    self.buffer[x] = 0;
                }
                if x > 0 {
                    self.buffer[x - 1] += 1;
                }
            }
            self.buffer.push(((self.low >> (24 - offset)) & 0xff) as u8);
            self.low <<= offset;
            shift = self.count as u32;
            self.low &= 0x00ff_ffff;
            self.count -= 8;
        }
        self.low <<= shift;
        self.range = range;
    }

    /// Encode one equiprobable bit.
    pub(crate) fn put_bit(&mut self, bit: bool) {
        self.put(bit, 128);
    }

    /// Encode `bits` equiprobable bits of `value`, MSB first
    /// (`vp89_rac_get_uint`'s inverse).
    pub(crate) fn put_uint(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.put_bit((value >> i) & 1 == 1);
        }
    }

    /// Encode a signed value (`vp8_rac_get_sint`'s inverse): an absence bit,
    /// then the magnitude and the sign.
    pub(crate) fn put_sint(&mut self, value: i32, bits: u32) {
        if value == 0 {
            self.put_bit(false);
        } else {
            self.put_bit(true);
            self.put_uint(value.unsigned_abs(), bits);
            self.put_bit(value < 0);
        }
    }

    /// Flush the remaining bits (32 equiprobable zeros, like
    /// `vpx_stop_encode`) and return the coded bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.put(false, 128);
        }
        self.buffer
    }
}

impl Default for BoolEncoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp8::bool_decoder::BoolDecoder;

    /// Deterministic PRNG so failures reproduce.
    struct Lcg(u32);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0
        }
    }

    #[test]
    fn roundtrips_through_the_decoder() {
        let mut rng = Lcg(0xdead_beef);
        for trial in 0..64 {
            let n = 1 + (rng.next() as usize % 500);
            let mut symbols = Vec::with_capacity(n);
            for _ in 0..n {
                let prob = (rng.next() % 255) as u8 + 1;
                let bit = rng.next() & 1 == 1;
                symbols.push((bit, prob));
            }
            let mut enc = BoolEncoder::new();
            for &(bit, prob) in &symbols {
                enc.put(bit, prob);
            }
            let data = enc.finish();
            let mut dec = BoolDecoder::new(&data).expect("non-empty stream");
            for (i, &(bit, prob)) in symbols.iter().enumerate() {
                assert_eq!(dec.get_prob(prob), bit, "trial {trial} symbol {i}");
            }
        }
    }

    #[test]
    fn roundtrips_equiprobable_bits() {
        let mut rng = Lcg(42);
        let bits: Vec<bool> = (0..1000).map(|_| rng.next() & 1 == 1).collect();
        let mut enc = BoolEncoder::new();
        for &bit in &bits {
            enc.put_bit(bit);
        }
        let data = enc.finish();
        let mut dec = BoolDecoder::new(&data).expect("non-empty stream");
        for (i, &bit) in bits.iter().enumerate() {
            assert_eq!(dec.get(), bit, "symbol {i}");
        }
    }

    #[test]
    fn roundtrips_uint_and_sint() {
        let mut rng = Lcg(7);
        let mut values = Vec::new();
        for _ in 0..200 {
            values.push(rng.next() % 128);
        }
        let mut enc = BoolEncoder::new();
        for &v in &values {
            enc.put_uint(v, 7);
        }
        let data = enc.finish();
        let mut dec = BoolDecoder::new(&data).unwrap();
        for &v in &values {
            assert_eq!(dec.get_uint(7), v);
        }

        let mut enc = BoolEncoder::new();
        let sints: Vec<i32> = (0..200)
            .map(|_| {
                let v = (rng.next() % 64) as i32;
                if rng.next() & 1 == 0 { v } else { -v }
            })
            .collect();
        for &v in &sints {
            enc.put_sint(v, 6);
        }
        let data = enc.finish();
        let mut dec = BoolDecoder::new(&data).unwrap();
        for &v in &sints {
            assert_eq!(dec.get_sint(6), v);
        }
    }
}
