//! CABAC arithmetic encoder for the minimal HEVC I_PCM slice (H.265 9.3.5).
//!
//! Only the bins a PCM-only I slice needs are implemented: context-coded
//! decisions (`part_mode`) and terminate bins (`pcm_flag`,
//! `end_of_slice_segment_flag`). The engine is the specification's
//! arithmetic encoding process (H.265 9.3.5.2 to 9.3.5.6), which mirrors the
//! decoding engine of 9.3.4.3.
//!
//! The probability tables are shared with H.264 (H.265 Table 9-52 and the
//! state transition tables). They are FFmpeg-derived and match
//! `ff_h264_cabac_tables` in `libavcodec/cabac.c`, as used by the project's
//! HEVC CABAC port.

use crate::bitwriter::BitWriter;

/// `part_mode` context init values (contexts 0..3) from `init_values[0]`
/// (I slice), H.265 Table 9-5.
pub const PART_MODE_INIT: [u8; 4] = [184, 154, 154, 154];

// Table values are generated data; keep them one-per-line as extracted.
#[rustfmt::skip]
pub const LPS_RANGE: [u8; 512] = [
    128, 128, 128, 128, 128, 128, 123, 123, 116, 116, 111, 111, 105, 105, 100, 100,
     95,  95,  90,  90,  85,  85,  81,  81,  77,  77,  73,  73,  69,  69,  66,  66,
     62,  62,  59,  59,  56,  56,  53,  53,  51,  51,  48,  48,  46,  46,  43,  43,
     41,  41,  39,  39,  37,  37,  35,  35,  33,  33,  32,  32,  30,  30,  29,  29,
     27,  27,  26,  26,  24,  24,  23,  23,  22,  22,  21,  21,  20,  20,  19,  19,
     18,  18,  17,  17,  16,  16,  15,  15,  14,  14,  14,  14,  13,  13,  12,  12,
     12,  12,  11,  11,  11,  11,  10,  10,  10,  10,   9,   9,   9,   9,   8,   8,
      8,   8,   7,   7,   7,   7,   7,   7,   6,   6,   6,   6,   6,   6,   2,   2,
    176, 176, 167, 167, 158, 158, 150, 150, 142, 142, 135, 135, 128, 128, 122, 122,
    116, 116, 110, 110, 104, 104,  99,  99,  94,  94,  89,  89,  85,  85,  80,  80,
     76,  76,  72,  72,  69,  69,  65,  65,  62,  62,  59,  59,  56,  56,  53,  53,
     50,  50,  48,  48,  45,  45,  43,  43,  41,  41,  39,  39,  37,  37,  35,  35,
     33,  33,  31,  31,  30,  30,  28,  28,  27,  27,  26,  26,  24,  24,  23,  23,
     22,  22,  21,  21,  20,  20,  19,  19,  18,  18,  17,  17,  16,  16,  15,  15,
     14,  14,  14,  14,  13,  13,  12,  12,  12,  12,  11,  11,  11,  11,  10,  10,
      9,   9,   9,   9,   9,   9,   8,   8,   8,   8,   7,   7,   7,   7,   2,   2,
    208, 208, 197, 197, 187, 187, 178, 178, 169, 169, 160, 160, 152, 152, 144, 144,
    137, 137, 130, 130, 123, 123, 117, 117, 111, 111, 105, 105, 100, 100,  95,  95,
     90,  90,  86,  86,  81,  81,  77,  77,  73,  73,  69,  69,  66,  66,  63,  63,
     59,  59,  56,  56,  54,  54,  51,  51,  48,  48,  46,  46,  43,  43,  41,  41,
     39,  39,  37,  37,  35,  35,  33,  33,  32,  32,  30,  30,  29,  29,  27,  27,
     26,  26,  25,  25,  23,  23,  22,  22,  21,  21,  20,  20,  19,  19,  18,  18,
     17,  17,  16,  16,  15,  15,  15,  15,  14,  14,  13,  13,  12,  12,  12,  12,
     11,  11,  11,  11,  10,  10,  10,  10,   9,   9,   9,   9,   8,   8,   2,   2,
    240, 240, 227, 227, 216, 216, 205, 205, 195, 195, 185, 185, 175, 175, 166, 166,
    158, 158, 150, 150, 142, 142, 135, 135, 128, 128, 122, 122, 116, 116, 110, 110,
    104, 104,  99,  99,  94,  94,  89,  89,  85,  85,  80,  80,  76,  76,  72,  72,
     69,  69,  65,  65,  62,  62,  59,  59,  56,  56,  53,  53,  50,  50,  48,  48,
     45,  45,  43,  43,  41,  41,  39,  39,  37,  37,  35,  35,  33,  33,  31,  31,
     30,  30,  28,  28,  27,  27,  25,  25,  24,  24,  23,  23,  22,  22,  21,  21,
     20,  20,  19,  19,  18,  18,  17,  17,  16,  16,  15,  15,  14,  14,  14,  14,
     13,  13,  12,  12,  12,  12,  11,  11,  11,  11,  10,  10,   9,   9,   2,   2,
];

#[rustfmt::skip]
pub const MLPS_STATE: [u8; 256] = [
    127, 126,  77,  76,  77,  76,  75,  74,  75,  74,  75,  74,  73,  72,  73,  72,
     73,  72,  71,  70,  71,  70,  71,  70,  69,  68,  69,  68,  67,  66,  67,  66,
     67,  66,  65,  64,  65,  64,  63,  62,  61,  60,  61,  60,  61,  60,  59,  58,
     59,  58,  57,  56,  55,  54,  55,  54,  53,  52,  53,  52,  51,  50,  49,  48,
     49,  48,  47,  46,  45,  44,  45,  44,  43,  42,  43,  42,  39,  38,  39,  38,
     37,  36,  37,  36,  33,  32,  33,  32,  31,  30,  31,  30,  27,  26,  27,  26,
     25,  24,  23,  22,  23,  22,  19,  18,  19,  18,  17,  16,  15,  14,  13,  12,
     11,  10,   9,   8,   9,   8,   5,   4,   5,   4,   3,   2,   1,   0,   0,   1,
      2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,  16,  17,
     18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,
     34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,
     50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,
     66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,
     82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,
     98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 124, 125, 126, 127,
];

/// Initialise one context model from its init value and the slice QP
/// (H.265 9.3.2.2, equation 9-6).
pub fn init_context(init_value: u8, slice_qp: i32) -> u8 {
    let qp = slice_qp.clamp(0, 51);
    let m = i32::from(init_value >> 4) * 5 - 45;
    let n = (i32::from(init_value & 15) << 3) - 16;
    let mut pre = 2 * (((m * qp) >> 4) + n) - 127;
    pre ^= pre >> 31;
    if pre > 124 {
        pre = 124 + (pre & 1);
    }
    pre as u8
}

/// Arithmetic encoding engine state (H.265 9.3.5.2).
///
/// `state` values are the 7-bit CABAC context models `(pStateIdx << 1) | valMPS`.
pub struct CabacEncoder {
    /// `ivlLow`: low end of the current interval.
    low: u32,
    /// `ivlCurrRange`: width of the current interval (9 bits).
    range: u32,
    /// `firstBitFlag`: the first output bit is implicit in the decoder init.
    first_bit: bool,
    /// `bitsOutstanding`: pending carry-propagation bits.
    outstanding: u64,
}

impl Default for CabacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CabacEncoder {
    /// `InitEncoder` (H.265 9.3.5.2): also used to re-arm after PCM samples.
    pub fn new() -> Self {
        Self {
            low: 0,
            range: 510,
            first_bit: true,
            outstanding: 0,
        }
    }

    /// `PutBit( B )` (H.265 9.3.5.4, Figure 9-12): carry-over control. The
    /// first bit of a slice segment's arithmetic codeword is not written.
    fn put_bit(&mut self, out: &mut BitWriter, bit: bool) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            out.put_bit(bit);
        }
        while self.outstanding > 0 {
            out.put_bit(!bit);
            self.outstanding -= 1;
        }
    }

    /// `RenormE` (H.265 9.3.5.3, Figure 9-11).
    fn renorm(&mut self, out: &mut BitWriter) {
        while self.range < 256 {
            if self.low >= 512 {
                self.low -= 512;
                self.put_bit(out, true);
            } else if self.low < 256 {
                self.put_bit(out, false);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// `EncodeDecision` (H.265 9.3.5.5): one context-coded bin, updating the
    /// context model exactly as the decoder's 9.3.4.3.2.2 transition does.
    pub fn encode_bin(&mut self, out: &mut BitWriter, state: &mut u8, bin: bool) {
        let lps = u32::from(LPS_RANGE[2 * (self.range & 0xC0) as usize + *state as usize]);
        self.range -= lps;
        let mps = *state & 1 == 1;
        if bin != mps {
            // LPS path: the LPS sub-interval sits above the MPS one.
            self.low += self.range;
            self.range = lps;
            *state = MLPS_STATE[127 - *state as usize];
        } else {
            *state = MLPS_STATE[128 + *state as usize];
        }
        self.renorm(out);
    }

    /// `EncodeTerminate` (H.265 9.3.5.6): `pcm_flag`,
    /// `end_of_slice_segment_flag` and `end_of_subset_one_bit`.
    pub fn encode_terminate(&mut self, out: &mut BitWriter, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.flush(out);
        } else {
            self.renorm(out);
        }
    }

    /// `EncodeFlush` (H.265 9.3.5.7, Figure 9-15). The final written bit is
    /// always 1 and doubles as the RBSP stop bit of
    /// `rbsp_slice_segment_trailing_bits()`.
    fn flush(&mut self, out: &mut BitWriter) {
        self.range = 2;
        self.renorm(out);
        self.put_bit(out, (self.low >> 9) & 1 == 1);
        out.put_bits(((self.low >> 7) & 3) | 1, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_init_matches_ffmpeg_formula() {
        // init_value 184 (part_mode context 0) at QP 26 yields state 1:
        // pStateIdx 0 with valMPS 1.
        assert_eq!(init_context(184, 26), 1);
        // init_value 154 (CNU) at QP 26 also yields state 1.
        assert_eq!(init_context(154, 26), 1);
    }

    #[test]
    fn part_mode_bin_and_terminate_roundtrip_through_decoder() {
        use oxmpeg_codec_hevc_cabac::Cabac;

        let mut out = BitWriter::default();
        let mut enc = CabacEncoder::new();
        let mut state = init_context(PART_MODE_INIT[0], 26);
        enc.encode_bin(&mut out, &mut state, true);
        enc.encode_terminate(&mut out, true);
        out.byte_align_zero();
        let bytes = out.into_bytes();

        let mut dec = Cabac::new(&bytes).unwrap();
        dec.init_state(0, 26);
        assert_eq!(
            dec.get_cabac(oxmpeg_codec_hevc_cabac::ctx::PART_MODE_OFFSET),
            1,
            "part_mode = PART_2Nx2N"
        );
        assert_ne!(dec.get_cabac_terminate(), 0, "pcm_flag = 1 terminates");
    }

    #[test]
    fn pcm_samples_are_byte_aligned_raw_data() {
        let mut out = BitWriter::default();
        let mut enc = CabacEncoder::new();
        let mut state = init_context(PART_MODE_INIT[0], 26);
        enc.encode_bin(&mut out, &mut state, true);
        enc.encode_terminate(&mut out, true);
        out.byte_align_zero();
        let pcm_start = {
            let mut probe = BitWriter::default();
            let mut enc2 = CabacEncoder::new();
            let mut s2 = init_context(PART_MODE_INIT[0], 26);
            enc2.encode_bin(&mut probe, &mut s2, true);
            enc2.encode_terminate(&mut probe, true);
            probe.byte_align_zero();
            probe.into_bytes().len()
        };
        for sample in [0u8, 1, 2, 0xFF, 0x80] {
            out.put_bits(u32::from(sample), 8);
        }
        let bytes = out.into_bytes();
        assert_eq!(&bytes[pcm_start..], &[0, 1, 2, 0xFF, 0x80]);
    }
}
