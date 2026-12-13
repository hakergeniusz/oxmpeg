// VP9 / VPX boolean arithmetic (range) encoder.
//
// The inverse of `oxmpeg_codec_vp9::bool_decoder::BoolDecoder`, which is
// itself translated from FFmpeg's vpx_rac.h / vpx_rac.c. The interval update
// mirrors the decoder exactly:
//
//   split = 1 + (((range - 1) * prob) >> 8)      // decoder: `low`
//   bit = 0: range = split                      // decoder: high = low
//   bit = 1: low += split; range -= split       // decoder: high -= low
//
// `low` is a window of pending bits; renormalisation shifts out its top byte
// once it is final, propagating a carry into already written bytes.

/// VP9 boolean arithmetic encoder.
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
    /// Ideal code length of everything written so far, in bits
    /// (`-log2(p)` summed per symbol). Used only as an RD cost by the
    /// encoder's search; it does not affect the bitstream.
    bits: f64,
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
    /// Start a boolean-coded stream.
    pub(crate) fn new() -> Self {
        let mut enc = Self {
            low: 0,
            range: 255,
            count: -24,
            buffer: Vec::new(),
            bits: 0.0,
        };
        // libvpx's vpx_start_encode writes one equiprobable zero bit first;
        // it primes the interval without emitting a byte. In VP9 this bit is
        // the marker bit that starts every boolean-coded section (compressed
        // header and each tile), so callers must not write another one.
        enc.put(false, 128);
        enc
    }

    /// Encode one boolean with probability `prob` (the value the decoder will
    /// pass to `BoolDecoder::get_prob`).
    pub(crate) fn put(&mut self, bit: bool, prob: u8) {
        let p = if bit {
            f64::from(prob.max(1)) / 256.0
        } else {
            f64::from(256 - u32::from(prob)) / 256.0
        };
        self.bits -= p.max(f64::MIN_POSITIVE).log2();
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

    /// Ideal code length written so far, in bits.
    pub(crate) fn bits(&self) -> f64 {
        self.bits
    }

    /// Encode one equiprobable bit.
    pub(crate) fn put_bit(&mut self, bit: bool) {
        self.put(bit, 128);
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
    use oxmpeg_codec_vp9::bool_decoder::BoolDecoder;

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
            // The stream starts with one equiprobable priming bit (the VP9
            // marker bit), which the decoder consumes first.
            assert!(!dec.get_prob(128), "trial {trial} marker bit");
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
        assert!(!dec.get(), "marker bit");
        for (i, &bit) in bits.iter().enumerate() {
            assert_eq!(dec.get(), bit, "symbol {i}");
        }
    }
}
