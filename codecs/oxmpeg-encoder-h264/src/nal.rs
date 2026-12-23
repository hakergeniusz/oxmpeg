//! NAL unit encapsulation for Annex B output (H.264 7.3.1 and 7.4.1).
//!
//! RBSP payloads are produced by the syntax writers; this module turns them
//! into encapsulated byte sequence payloads (EBSP) by inserting emulation
//! prevention bytes, and frames them with Annex B start codes.

/// Four-byte Annex B start code (a `zero_byte` followed by `0x000001`).
const START_CODE: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

/// NAL unit types used by the encoder (H.264 Table 7-1).
pub const NAL_TYPE_NON_IDR: u8 = 1;
pub const NAL_TYPE_IDR: u8 = 5;
pub const NAL_TYPE_SEI: u8 = 6;
pub const NAL_TYPE_SPS: u8 = 7;
pub const NAL_TYPE_PPS: u8 = 8;

/// Build the one-byte NAL unit header: `forbidden_zero_bit` 0,
/// `nal_ref_idc` and `nal_unit_type` (H.264 7.3.1).
pub fn nal_header(nal_ref_idc: u8, nal_unit_type: u8) -> u8 {
    debug_assert!(nal_ref_idc <= 3);
    debug_assert!(nal_unit_type <= 31);
    (nal_ref_idc << 5) | nal_unit_type
}

/// Append an RBSP as EBSP to `out`, inserting `emulation_prevention_three_byte`
/// whenever two consecutive zero bytes would be followed by a byte in
/// 0x00..=0x03 (H.264 7.4.1).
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

/// Build one complete Annex B NAL unit: start code, header byte, EBSP.
pub fn nal_to_annexb(nal_ref_idc: u8, nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(START_CODE.len() + 2 + rbsp.len() + rbsp.len() / 2);
    out.extend_from_slice(&START_CODE);
    out.push(nal_header(nal_ref_idc, nal_unit_type));
    append_ebsp(rbsp, &mut out);
    out
}

/// Build a "naked" NAL unit (header byte + EBSP, no start code), as stored in
/// an `avcC` decoder configuration record.
pub fn nal_to_raw(nal_ref_idc: u8, nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + rbsp.len() + rbsp.len() / 2);
    out.push(nal_header(nal_ref_idc, nal_unit_type));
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
        append_ebsp(&[0x65, 0x88, 0x84, 0x00, 0x21], &mut out);
        assert_eq!(out, vec![0x65, 0x88, 0x84, 0x00, 0x21]);
    }

    #[test]
    fn annexb_framing() {
        let nal = nal_to_annexb(3, NAL_TYPE_SPS, &[0x42, 0x00, 0x1E]);
        assert_eq!(nal, vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E]);
    }

    #[test]
    fn header_byte_layout() {
        assert_eq!(nal_header(3, NAL_TYPE_SPS), 0x67);
        assert_eq!(nal_header(3, NAL_TYPE_PPS), 0x68);
        assert_eq!(nal_header(3, NAL_TYPE_IDR), 0x65);
    }
}
