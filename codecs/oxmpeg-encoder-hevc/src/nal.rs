//! NAL unit encapsulation for HEVC Annex B output (H.265 7.3.1, 7.4.1, 7.4.2).
//!
//! RBSP payloads are produced by the syntax writers; this module turns them
//! into encapsulated byte sequence payloads (EBSP) by inserting emulation
//! prevention bytes, and frames them with Annex B start codes.

/// Four-byte Annex B start code (a `zero_byte` followed by `0x000001`).
const START_CODE: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

/// NAL unit types used by the encoder (H.265 Table 7-1).
pub const NAL_TYPE_TRAIL_R: u8 = 1;
pub const NAL_TYPE_IDR_W_RADL: u8 = 19;
pub const NAL_TYPE_VPS: u8 = 32;
pub const NAL_TYPE_SPS: u8 = 33;
pub const NAL_TYPE_PPS: u8 = 34;

/// Build the two-byte NAL unit header (H.265 7.3.1): `forbidden_zero_bit` 0,
/// `nuh_layer_id` 0 and `nuh_temporal_id_plus1` 1.
pub fn nal_header(nal_unit_type: u8) -> [u8; 2] {
    debug_assert!(nal_unit_type <= 63);
    let header = (u16::from(nal_unit_type) << 9) | 1;
    header.to_be_bytes()
}

/// Append an RBSP as EBSP to `out`, inserting `emulation_prevention_three_byte`
/// whenever two consecutive zero bytes would be followed by a byte in
/// 0x00..=0x03 (H.265 7.4.2).
pub fn append_ebsp(rbsp: &[u8], out: &mut Vec<u8>) {
    let mut zeros = 0u32;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(byte);
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
}

/// Build one complete Annex B NAL unit: start code, two-byte header, EBSP.
pub fn nal_to_annexb(nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(START_CODE.len() + 2 + rbsp.len() + rbsp.len() / 2);
    out.extend_from_slice(&START_CODE);
    out.extend_from_slice(&nal_header(nal_unit_type));
    append_ebsp(rbsp, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebsp_inserts_prevention_byte() {
        let mut out = Vec::new();
        append_ebsp(&[0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04], &mut out);
        assert_eq!(
            out,
            vec![0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x01, 0x02, 0x03, 0x04]
        );
    }

    #[test]
    fn ebsp_leaves_non_zero_runs_alone() {
        let mut out = Vec::new();
        append_ebsp(&[0x26, 0x88, 0x84, 0x00, 0x21], &mut out);
        assert_eq!(out, vec![0x26, 0x88, 0x84, 0x00, 0x21]);
    }

    #[test]
    fn annexb_framing() {
        let nal = nal_to_annexb(NAL_TYPE_VPS, &[0x0C, 0x01]);
        assert_eq!(nal, vec![0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01]);
    }

    #[test]
    fn header_layout() {
        assert_eq!(nal_header(NAL_TYPE_VPS), [0x40, 0x01]);
        assert_eq!(nal_header(NAL_TYPE_SPS), [0x42, 0x01]);
        assert_eq!(nal_header(NAL_TYPE_PPS), [0x44, 0x01]);
        assert_eq!(nal_header(NAL_TYPE_IDR_W_RADL), [0x26, 0x01]);
    }
}
