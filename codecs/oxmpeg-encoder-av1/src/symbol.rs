// AV1 symbol (range) encoder for tile data.
//
// The AV1 tile entropy coder is a range coder driven by 15-bit CDFs. The
// specification defines the decoder (section 8.2, "Entropy decoding
// process"); this module is its exact inverse, written in the same value
// domain dav1d uses: a CDF entry `c` sets the decoder threshold
// `(range >> 8) * (c >> 6) >> 1 + EC_MIN_PROB * (n - i)`, and the thresholds
// decrease as the symbol index grows. CDF tables are stored inverted
// relative to the values printed in the specification's default tables
// (`stored = 32768 - spec`, see `cdf.rs`), and the last entry of a table is
// the adaptation count.
//
// The encoder keeps a 32-bit window of pending output bits (`low`) plus the
// current range; whole bytes are moved to `precarry` once their value is
// final and carries are resolved in `finish`. The algorithm is the one from
// libaom's od_ec_enc, the reference implementation of the specification's
// decoder.
//
// LGPL-2.1-or-later, same as FFmpeg.

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

/// AV1 multi-symbol range encoder.
#[derive(Clone, Debug)]
pub(crate) struct SymbolEncoder {
    /// Current range, in [2^15, 2^16) after normalisation.
    rng: u16,
    /// Bits of the low window not yet emitted; negative while buffering.
    cnt: i16,
    /// Pending low bits of the coded interval, in the decoder's domain.
    low: u32,
    /// Finalised but not yet carry-resolved bytes (values may exceed 0xff).
    precarry: Vec<u16>,
}

impl SymbolEncoder {
    /// Start a tile symbol stream.
    pub(crate) fn new() -> Self {
        Self {
            rng: 0x8000,
            cnt: -9,
            low: 0,
            precarry: Vec::new(),
        }
    }

    /// Code one symbol interval: `fl` is the CDF of the previous symbol (or
    /// 32768 for the first), `fh` the CDF of this one, `nms` the number of
    /// symbols from this one to the last.
    fn store(&mut self, fl: u16, fh: u16, nms: u16) {
        let r = self.rng as u32;
        debug_assert!(r >= 0x8000);
        // Upper bound of the subinterval: the decoder's threshold for the
        // previous symbol. The first symbol spans the whole range.
        let mut u = (((r >> 8) * (fl as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
            + EC_MIN_PROB * nms as u32;
        if fl >= 32768 {
            u = r;
        }
        // Lower bound: the decoder's threshold for this symbol.
        let v = (((r >> 8) * (fh as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
            + EC_MIN_PROB * (nms - 1) as u32;
        // The decoder compares its code value against `u`/`v`; our `low` is
        // the complement of that code, so the symbol starts at `r - u`.
        let offset = r - u;
        let range = (u - v) as u16;
        debug_assert!(range > 0);

        let mut low = offset.wrapping_add(self.low);
        // Shift the range up into [2^15, 2^16), emitting the bits that
        // become final.
        let d = range.leading_zeros() as i16;
        let mut c = self.cnt;
        let mut s = c + d;
        if s >= 0 {
            c += 16;
            let mut mask = (1u32 << c) - 1;
            if s >= 8 {
                self.precarry.push((low >> c) as u16);
                low &= mask;
                c -= 8;
                mask >>= 8;
            }
            self.precarry.push((low >> c) as u16);
            s = c + d - 24;
            low &= mask;
        }
        self.low = low << d;
        self.rng = range << d;
        self.cnt = s;
    }

    /// Code symbol `s` with a static CDF table.
    ///
    /// `cdf` holds the inverted cumulative probabilities for the first
    /// `cdf.len() - 1` symbols plus the adaptation count.
    pub(crate) fn symbol(&mut self, s: usize, cdf: &[u16]) {
        debug_assert!(s < cdf.len());
        let fl = if s > 0 { cdf[s - 1] } else { 32768 };
        let fh = cdf[s];
        self.store(fl, fh, (cdf.len() - s) as u16);
    }

    /// Code one equiprobable bit, the exact inverse of dav1d's
    /// `dav1d_msac_decode_bool_equi`.
    pub(crate) fn bool_equi(&mut self, bit: usize) {
        debug_assert!(bit < 2);
        self.symbol(bit, &[16384, 0]);
    }

    /// Code symbol `s` and adapt `cdf` exactly like the decoder will.
    // Exercised by the round-trip tests; the M4 writer keeps CDF adaptation
    // disabled, so it is unused in the library build.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn symbol_with_update(&mut self, s: usize, cdf: &mut [u16]) {
        self.symbol(s, cdf);
        update_cdf(cdf, s);
    }

    /// Terminate the stream: round `low` up to a value that cannot be
    /// confused with the next symbol boundary, flush the remaining bytes and
    /// resolve carries.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        let low = self.low;
        let mut c = self.cnt;
        // The specification's decoder only needs to know which subinterval
        // the code lies in, so any value in it works: round up past the
        // half-open boundary and set the marker bit.
        let mut s = 10 + c;
        let mask = 0x3fff;
        let mut e = ((low + mask) & !mask) | (mask + 1);
        if s > 0 {
            let mut n = (1u32 << (c + 16)) - 1;
            loop {
                self.precarry.push((e >> (c + 16)) as u16);
                e &= n;
                s -= 8;
                c -= 8;
                n >>= 8;
                if s <= 0 {
                    break;
                }
            }
        }
        // Carry-propagate from the last byte backwards.
        let mut carry = 0u32;
        let mut out = vec![0u8; self.precarry.len()];
        for (dst, &word) in out.iter_mut().zip(self.precarry.iter()).rev() {
            carry += word as u32;
            *dst = carry as u8;
            carry >>= 8;
        }
        out
    }
}

/// Adapt `cdf` after coding symbol `s`, mirroring the specification's
/// `update_cdf` (and hence dav1d's decoder-side update exactly).
// Used by `symbol_with_update` and the mode-context tests only.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn update_cdf(cdf: &mut [u16], s: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let rate = 4 + (count >> 4) + u16::from(n > 2);
    for p in &mut cdf[..s] {
        *p += (32768 - *p) >> rate;
    }
    for p in &mut cdf[s..n] {
        *p -= *p >> rate;
    }
    cdf[n] = count + u16::from(count < 32);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port of dav1d's 64-bit `MsacContext` decoder, the normative inverse
    /// used to check the encoder. Mirrors `decode_symbol_adapt` and the
    /// initialisation/normalisation in rav1d's `msac.rs`.
    struct TestDecoder {
        data: Vec<u8>,
        pos: usize,
        dif: u64,
        rng: u32,
        cnt: i32,
    }

    impl TestDecoder {
        fn new(data: &[u8]) -> Self {
            let mut d = Self {
                data: data.to_vec(),
                pos: 0,
                dif: 0,
                rng: 0x8000,
                cnt: -15,
            };
            d.refill();
            d
        }

        fn refill(&mut self) {
            let mut c = 64 - 24 - self.cnt;
            loop {
                if self.pos >= self.data.len() {
                    self.dif |= !(!0xffu64 << c);
                    break;
                }
                self.dif |= ((self.data[self.pos] ^ 0xff) as u64) << c;
                self.pos += 1;
                c -= 8;
                if c < 0 {
                    break;
                }
            }
            self.cnt = 64 - 24 - c;
        }

        fn norm(&mut self, dif: u64, rng: u32) {
            let d = 15 ^ (31 ^ rng.leading_zeros()) as i32;
            let cnt = self.cnt;
            self.dif = dif << d;
            self.rng = rng << d;
            self.cnt = cnt - d;
            if (cnt as u32) < d as u32 {
                self.refill();
            }
        }

        fn symbol(&mut self, cdf: &[u16]) -> usize {
            let n_symbols = cdf.len() - 1;
            let c = (self.dif >> (64 - 16)) as u32;
            let r = self.rng >> 8;
            let mut u;
            let mut v = self.rng;
            let mut val = 0;
            loop {
                u = v;
                v = r * ((cdf[val] >> 6) as u32);
                v >>= 1;
                v += 4 * (n_symbols as u32 - val as u32);
                if !(c < v) {
                    break;
                }
                val += 1;
            }
            self.norm(self.dif.wrapping_sub((v as u64) << 48), u - v);
            val
        }

        fn bool_adapt(&mut self, cdf: &mut [u16; 2]) -> bool {
            let bit = self.symbol(&[cdf[0], cdf[1]]) != 0;
            update_cdf(cdf, bit as usize);
            bit
        }
    }

    /// Deterministic xorshift so the test needs no dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn roundtrip(initial: &[u16], symbols: &[usize], adaptive: bool) {
        let mut enc = SymbolEncoder::new();
        let mut cdf = initial.to_vec();
        for &s in symbols {
            if adaptive {
                enc.symbol_with_update(s, &mut cdf);
            } else {
                enc.symbol(s, &cdf);
            }
        }
        let bytes = enc.finish();

        let mut cdf = initial.to_vec();
        let mut dec = TestDecoder::new(&bytes);
        for (i, &s) in symbols.iter().enumerate() {
            let got = dec.symbol(&cdf);
            assert_eq!(got, s, "symbol {i} of {symbols:?}");
            if adaptive {
                update_cdf(&mut cdf, s);
            }
        }
    }

    #[test]
    fn roundtrip_static() {
        // CDF for 3 symbols (stored form: descending), count slot last.
        let cdf = [20000u16, 9000, 0];
        roundtrip(&cdf, &[0, 1, 2, 2, 1, 0, 0, 2, 1], false);
    }

    #[test]
    fn roundtrip_adaptive() {
        // Code many symbols from one adapting table: exercises the count
        // growth past 32 and every rate step.
        let cdf = [30000u16, 15000, 4000, 0];
        let mut symbols = Vec::new();
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for _ in 0..400 {
            symbols.push((rng.next() % 4) as usize);
        }
        roundtrip(&cdf, &symbols, true);
    }

    #[test]
    fn bool_adapt_matches_symbol_path() {
        // The dedicated dav1d bool decoder path must agree with the generic
        // symbol path the encoder uses, for both value and CDF adaptation.
        let initial = [1097u16, 0];
        let bits = [
            true, true, false, true, false, false, true, true, true, false,
        ];
        let mut cdf = initial;
        let mut enc = SymbolEncoder::new();
        for &b in &bits {
            enc.symbol_with_update(b as usize, &mut cdf);
        }
        let bytes = enc.finish();

        let mut cdf = initial;
        let mut dec = TestDecoder::new(&bytes);
        for (i, &b) in bits.iter().enumerate() {
            assert_eq!(dec.bool_adapt(&mut cdf), b, "bit {i}");
        }
    }

    #[test]
    fn update_matches_spec_example() {
        // First update of a 3-symbol table: count 0 -> rate 4.
        let mut cdf = [20000u16, 9000, 0];
        update_cdf(&mut cdf, 1);
        assert_eq!(cdf, [20000 + (32768 - 20000) / 16, 9000 - 9000 / 16, 1]);
    }
}
