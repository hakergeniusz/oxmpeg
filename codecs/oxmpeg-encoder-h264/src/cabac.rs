//! CABAC arithmetic encoder (ITU-T H.264 9.3.4).
//!
//! Binary arithmetic encoder for H.264 Main/High profile entropy coding.
//! The encoder is the inverse of the decoder in `oxmpeg-codec-h264::cabac`:
//! it shares the decoder's range table, state-transition table and
//! renormalization table so both sides stay in lockstep.
//!
//! The algorithm is the M-coder of H.264 9.3.4: a 26-bit low register, a
//! 9-bit range and a count of fractional bits. Context states use the same
//! 7-bit representation as the decoder (bit 0 = MPS, bits 1..6 = probability
//! index), so `init_cabac_states` output can be used unchanged.

use oxmpeg_codec_h264::cabac_tables::{LPS_RANGE, MLPS_STATE, NORM_SHIFT, init_cabac_states};

/// Width of the low register: 10-bit range window plus 16 fractional bits.
const MAX_BITS: i32 = 26;
/// Carry bit position: `1 << MAX_BITS`.
const ONE: u32 = 1 << MAX_BITS;
/// Mask of the bits kept in the low register.
const ONE_M1: u32 = ONE - 1;
/// Initial range (H.264 9.3.4.1), matching the decoder's `0x1FE`.
const HALF: u32 = 0x01FE;
/// Quarter of the coding interval (range renormalization threshold).
const QUARTER: u32 = 0x0100;

/// Saved arithmetic-encoder state for rate-distortion trials.
///
/// The 1024-entry context array is owned by the caller and must be restored
/// separately; this checkpoint covers the arithmetic engine and output bytes.
#[derive(Debug, Clone, Copy)]
pub struct CabacCheckpoint {
    out_len: usize,
    low: u32,
    range: u32,
    bits_to_go: i32,
    buffered: u32,
    buffered_len: i32,
    outstanding: u32,
}

/// CABAC binary arithmetic encoder.
///
/// Output bytes are appended to an internal buffer; `finish` flushes the
/// terminating bits and returns them. A slice always ends with
/// `encode_terminate(true)` (the `end_of_slice_flag`), and `finish` must be
/// called after it.
#[derive(Debug, Clone)]
pub struct CabacWriter {
    /// Interval base, 26 bits.
    low: u32,
    /// Interval width, 9 bits, 256..=510 after renormalization.
    range: u32,
    /// Fractional bits below the range window.
    bits_to_go: i32,
    /// Pending output bytes, most significant first.
    buffered: u32,
    /// Number of bytes held in `buffered` minus one (-1..=3).
    buffered_len: i32,
    /// Number of 0xFFFF 16-bit chunks waiting for a carry decision.
    outstanding: u32,
    /// Finished output bytes.
    out: Vec<u8>,
}

impl Default for CabacWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl CabacWriter {
    /// Create an encoder at the start of a slice's arithmetic-coded data.
    pub fn new() -> Self {
        Self {
            low: 0,
            range: HALF,
            bits_to_go: 17,
            buffered: 0,
            buffered_len: -1,
            outstanding: 0,
            out: Vec::new(),
        }
    }

    /// Save the engine state so a trial encoding can be discarded with
    /// [`Self::rollback`].
    pub fn checkpoint(&self) -> CabacCheckpoint {
        CabacCheckpoint {
            out_len: self.out.len(),
            low: self.low,
            range: self.range,
            bits_to_go: self.bits_to_go,
            buffered: self.buffered,
            buffered_len: self.buffered_len,
            outstanding: self.outstanding,
        }
    }

    /// Restore a checkpoint taken by [`Self::checkpoint`].
    pub fn rollback(&mut self, checkpoint: CabacCheckpoint) {
        self.out.truncate(checkpoint.out_len);
        self.low = checkpoint.low;
        self.range = checkpoint.range;
        self.bits_to_go = checkpoint.bits_to_go;
        self.buffered = checkpoint.buffered;
        self.buffered_len = checkpoint.buffered_len;
        self.outstanding = checkpoint.outstanding;
    }

    /// Encode one context-modelled binary symbol (H.264 9.3.4.2).
    #[inline]
    pub fn encode_bin(&mut self, state: &mut u8, bin: bool) {
        let s = usize::from(*state);
        let lps = u32::from(LPS_RANGE[2 * (self.range & 0xC0) as usize + s]);

        self.range -= lps;

        if bin == (s & 1 != 0) {
            // MPS
            *state = MLPS_STATE[128 + s];
            if self.range >= QUARTER {
                return;
            }
            self.range <<= 1;
            self.bits_to_go -= 1;
            if self.bits_to_go > 0 {
                return;
            }
        } else {
            // LPS
            let renorm = i32::from(NORM_SHIFT[lps as usize]);
            self.low += self.range << self.bits_to_go;
            self.range = lps << renorm;
            self.bits_to_go -= renorm;
            *state = MLPS_STATE[127 - s];
            if self.low >= ONE {
                self.low -= ONE;
                self.propagate_carry();
            }
            if self.bits_to_go > 0 {
                return;
            }
        }
        self.write_out();
    }

    /// Encode one equiprobable binary symbol (H.264 9.3.4.3).
    #[inline]
    pub fn encode_bypass(&mut self, bin: bool) {
        self.bits_to_go -= 1;
        if bin {
            self.low += self.range << self.bits_to_go;
            if self.low >= ONE {
                self.low -= ONE;
                self.propagate_carry();
            }
        }
        if self.bits_to_go == 0 {
            self.write_out();
        }
    }

    /// Encode the terminating symbol (H.264 9.3.4.4).
    ///
    /// `end` is `end_of_slice_flag`; `false` is also used for the
    /// `mb_type == I_PCM` decision in CABAC-coded slices.
    pub fn encode_terminate(&mut self, end: bool) {
        let mut range = self.range - 2;
        let mut bits_to_go = self.bits_to_go;

        if !end {
            if range >= QUARTER {
                self.range = range;
                return;
            }
            range <<= 1;
            bits_to_go -= 1;
            if bits_to_go > 0 {
                self.range = range;
                self.bits_to_go = bits_to_go;
                return;
            }
        } else {
            self.low += range << bits_to_go;
            range = 2;
            if self.low >= ONE {
                self.low -= ONE;
                self.propagate_carry();
            }
            bits_to_go -= 7;
            range <<= 7;
            if bits_to_go > 0 {
                self.range = range;
                self.bits_to_go = bits_to_go;
                return;
            }
        }

        self.write_out_with(range, bits_to_go);
    }

    /// Renormalize and emit one 16-bit chunk (H.264 9.3.4.5).
    #[inline]
    fn write_out(&mut self) {
        let chunk = (self.low >> 10) & 0xFFFF;
        self.low = (self.low << 16) & ONE_M1;
        self.put_chunk(chunk);
        self.bits_to_go += 16;
    }

    /// [`Self::write_out`] for the terminate path, which renormalizes with a
    /// range it computed locally.
    #[inline]
    fn write_out_with(&mut self, range: u32, bits_to_go: i32) {
        let chunk = (self.low >> 10) & 0xFFFF;
        self.low = (self.low << 16) & ONE_M1;
        self.put_chunk(chunk);
        self.range = range;
        self.bits_to_go = bits_to_go + 16;
    }

    /// Emit a chunk, first resolving chunks held back by a possible carry.
    #[inline]
    fn put_chunk(&mut self, chunk: u32) {
        if chunk < 0xFFFF {
            while self.outstanding > 0 {
                self.put_word(0xFFFF);
                self.outstanding -= 1;
            }
            self.put_word(chunk);
        } else {
            // 0xFFFF may become 0x0000 if a later carry propagates into it.
            self.outstanding += 1;
        }
    }

    /// Add one to the pending buffer and resolve outstanding 0xFFFF chunks to
    /// 0x0000 (carry propagation).
    #[inline]
    fn propagate_carry(&mut self) {
        self.buffered += 1;
        while self.outstanding > 0 {
            self.put_word(0);
            self.outstanding -= 1;
        }
    }

    /// Append 16 bits to the pending buffer.
    #[inline]
    fn put_word(&mut self, word: u32) {
        if self.buffered_len >= 3 {
            self.flush_buffer();
        }
        self.buffered = (self.buffered << 16) | (word & 0xFFFF);
        self.buffered_len += 2;
    }

    /// Append 8 bits to the pending buffer.
    #[inline]
    fn put_byte(&mut self, byte: u32) {
        if self.buffered_len == 3 {
            self.flush_buffer();
        }
        self.buffered = (self.buffered << 8) | (byte & 0xFF);
        self.buffered_len += 1;
    }

    /// Append a byte directly to the output, bypassing the pending buffer.
    #[inline]
    fn put_byte_final(&mut self, byte: u32) {
        self.out.push((byte & 0xFF) as u8);
    }

    /// Write the pending buffer to the output.
    #[inline]
    fn flush_buffer(&mut self) {
        while self.buffered_len >= 0 {
            let shift = (self.buffered_len * 8) as u32;
            self.out.push(((self.buffered >> shift) & 0xFF) as u8);
            self.buffered_len -= 1;
        }
        self.buffered = 0;
    }

    /// Approximate number of bits emitted so far, for rate-distortion costs.
    pub fn bits_written(&self) -> usize {
        ((self.out.len() as i32 + self.buffered_len + 1) * 8 + self.outstanding as i32 * 16 + 16
            - self.bits_to_go)
            .max(0) as usize
    }

    /// Terminate the arithmetic code word and return the slice data bytes.
    ///
    /// The final byte carries the `rbsp_stop_one_bit`, so the caller must not
    /// append another trailing-bit sequence (H.264 7.3.2.11).
    pub fn finish(mut self) -> Vec<u8> {
        let remaining = 16 - self.bits_to_go;

        if remaining <= 5 {
            // One terminating byte.
            let mask = 255 - ((1 << (6 - remaining)) - 1);
            let mut low = (self.low >> 18) & mask;
            low += 32 >> remaining;
            self.put_final_chunk(low);
            self.flush_buffer();
        } else if remaining <= 13 {
            // Two terminating bytes.
            self.put_final_chunk((self.low >> 18) & 0xFF);
            self.flush_buffer();
            if remaining > 6 {
                let mask = 255 - ((1 << (14 - remaining)) - 1);
                let mut low = (self.low >> 10) & mask;
                low += 0x2000 >> remaining;
                self.put_byte_final(low);
            } else {
                self.put_byte_final(128);
            }
        } else {
            // Three terminating bytes.
            self.put_chunk((self.low >> 10) & 0xFFFF);
            self.flush_buffer();
            if remaining > 14 {
                let mask = 255 - ((1 << (22 - remaining)) - 1);
                let mut low = (self.low >> 2) & mask;
                low += 0x200000 >> remaining;
                self.put_byte_final(low);
            } else {
                self.put_byte_final(128);
            }
        }
        self.bits_to_go = 8;
        self.out
    }

    /// Resolve outstanding chunks, then buffer one final byte.
    fn put_final_chunk(&mut self, byte: u32) {
        while self.outstanding > 0 {
            self.put_word(0xFFFF);
            self.outstanding -= 1;
        }
        self.put_byte(byte);
    }
}

/// Initial context states for a slice (H.264 9.3.1.1), re-exported so the
/// encoder has one entry point for context setup.
pub fn init_contexts(qp: i32, is_intra: bool, cabac_init_idc: u32) -> [u8; 1024] {
    init_cabac_states(qp, 8, is_intra, cabac_init_idc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_h264::cabac::CabacReader;

    /// Small deterministic generator so the tests do not need an RNG crate.
    struct XorShift(u32);

    impl XorShift {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }
    }

    /// Pad the code word like a decoder input buffer would.
    fn padded(bytes: &[u8]) -> Vec<u8> {
        let mut data = bytes.to_vec();
        data.resize(data.len() + 64, 0);
        data
    }

    #[test]
    fn context_bins_roundtrip_through_the_decoder() {
        let mut rng = XorShift(0x1234_5678);
        let mut bins = Vec::new();
        for _ in 0..2000 {
            bins.push(((rng.next() % 1024) as usize, rng.next() & 1 != 0));
        }

        let mut enc_ctx = init_contexts(26, true, 0);
        let mut writer = CabacWriter::new();
        for &(ctx, bin) in &bins {
            writer.encode_bin(&mut enc_ctx[ctx], bin);
        }
        writer.encode_terminate(true);
        let bytes = writer.finish();
        assert!(!bytes.is_empty());

        let data = padded(&bytes);
        let mut reader = CabacReader::new(&data).unwrap();
        let mut dec_ctx = init_contexts(26, true, 0);
        for (i, &(ctx, bin)) in bins.iter().enumerate() {
            assert_eq!(reader.get_cabac(&mut dec_ctx[ctx]) != 0, bin, "bin {i}");
        }
        assert!(reader.get_cabac_terminate());
    }

    #[test]
    fn bypass_bins_roundtrip_through_the_decoder() {
        let mut rng = XorShift(0xDEAD_BEEF);
        let mut bins = Vec::new();
        for _ in 0..1000 {
            bins.push(rng.next() & 1 != 0);
        }

        let mut enc_ctx = init_contexts(26, false, 0);
        let mut writer = CabacWriter::new();
        for &bin in &bins {
            writer.encode_bypass(bin);
        }
        // Interleave a few context bins so both paths share one code word.
        writer.encode_bin(&mut enc_ctx[0], true);
        writer.encode_terminate(true);
        let bytes = writer.finish();

        let data = padded(&bytes);
        let mut reader = CabacReader::new(&data).unwrap();
        for (i, &bin) in bins.iter().enumerate() {
            assert_eq!(reader.get_cabac_bypass() != 0, bin, "bypass {i}");
        }
        let mut dec_ctx = init_contexts(26, false, 0);
        assert_eq!(reader.get_cabac(&mut dec_ctx[0]), 1);
        assert!(reader.get_cabac_terminate());
    }

    #[test]
    fn mixed_syntax_with_intermediate_terminates_roundtrips() {
        let mut rng = XorShift(0x0BAD_F00D);
        let mut enc_ctx = init_contexts(30, false, 1);
        let mut dec_ctx = init_contexts(30, false, 1);
        let mut writer = CabacWriter::new();
        let mut expected = Vec::new();

        for _ in 0..300 {
            match rng.next() % 3 {
                0 => {
                    let ctx = (rng.next() % 1024) as usize;
                    let bin = rng.next() & 1 != 0;
                    writer.encode_bin(&mut enc_ctx[ctx], bin);
                    expected.push((ctx, bin));
                }
                1 => {
                    let bin = rng.next() & 1 != 0;
                    writer.encode_bypass(bin);
                    expected.push((usize::MAX, bin));
                }
                _ => {
                    // Not the end of the slice: end_of_slice_flag = 0.
                    writer.encode_terminate(false);
                    expected.push((usize::MAX - 1, false));
                }
            }
        }
        writer.encode_terminate(true);
        let bytes = writer.finish();

        let data = padded(&bytes);
        let mut reader = CabacReader::new(&data).unwrap();
        for (i, &(ctx, bin)) in expected.iter().enumerate() {
            if ctx == usize::MAX {
                assert_eq!(reader.get_cabac_bypass() != 0, bin, "bypass {i}");
            } else if ctx == usize::MAX - 1 {
                assert!(!reader.get_cabac_terminate(), "terminate {i}");
            } else {
                assert_eq!(reader.get_cabac(&mut dec_ctx[ctx]) != 0, bin, "bin {i}");
            }
        }
        assert!(reader.get_cabac_terminate());
    }

    #[test]
    fn checkpoint_rollback_restores_the_stream() {
        let mut rng = XorShift(0xFEED_FACE);
        let mut ctx = init_contexts(26, true, 0);
        let mut writer = CabacWriter::new();
        for _ in 0..100 {
            let c = (rng.next() % 1024) as usize;
            writer.encode_bin(&mut ctx[c], rng.next() & 1 != 0);
        }
        let tail: Vec<(usize, bool)> = (0..100)
            .map(|_| ((rng.next() % 1024) as usize, rng.next() & 1 != 0))
            .collect();

        // Reference code word for the tail.
        let mut reference = writer.clone();
        let mut reference_ctx = ctx;
        for &(c, b) in &tail {
            reference.encode_bin(&mut reference_ctx[c], b);
        }
        reference.encode_terminate(true);
        let expected = reference.finish();

        // Encode the tail, roll back, and encode it again: the checkpoint must
        // restore the engine and the caller's context state exactly.
        let checkpoint = writer.checkpoint();
        let ctx_before = ctx;
        for &(c, b) in &tail {
            writer.encode_bin(&mut ctx[c], b);
        }
        writer.rollback(checkpoint);
        ctx = ctx_before;
        for &(c, b) in &tail {
            writer.encode_bin(&mut ctx[c], b);
        }
        writer.encode_terminate(true);
        assert_eq!(writer.finish(), expected);
    }
}
