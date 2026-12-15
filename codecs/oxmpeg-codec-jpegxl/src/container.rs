//! ISOBMFF container handling for JPEG XL.
//!
//! Ports FFmpeg's ff_jpegxl_collect_codestream_header
//! (libavcodec/jpegxl_parse.c): walk top-level boxes, concatenate the
//! payloads of jxlc boxes and indexed jxlp boxes into one codestream, and
//! stop caring about the bytes once the codestream is complete (any boxes
//! after the final jxlc/jxlp payload, such as Exif or JUMB, are still listed
//! in the box walk but do not contribute to the codestream).

use crate::error::{JxlError, Result};

/// The 12-byte ISOBMFF signature box prefix: size 12, type "JXL ", then the
/// JPEG XL signature sequence 0D 0A 87 0A.
pub const CONTAINER_SIGNATURE: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a,
];

/// One top-level ISOBMFF box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxInfo {
    /// Box type (fourCC), e.g. "ftyp", "jxlc", "jxlp", "free", "jumb".
    pub box_type: [u8; 4],
    /// Total box size including the header (largesize boxes included).
    pub size: u64,
    /// Header size: 8, or 16 for largesize (size field == 1) boxes.
    pub header_size: u64,
    /// Offset of the payload within the input.
    pub payload_offset: u64,
    /// Payload length in bytes.
    pub payload_len: u64,
    /// For jxlp boxes: the index without the last-box high bit.
    pub jxlp_index: Option<u32>,
    /// For jxlp boxes: the last-box flag (high bit of the index field).
    pub jxlp_last: Option<bool>,
}

impl BoxInfo {
    /// Box type as a string slice when it is printable ASCII.
    pub fn type_str(&self) -> String {
        String::from_utf8_lossy(&self.box_type).into_owned()
    }
}

/// Result of walking a container: every top-level box, plus the assembled
/// codestream bytes from jxlc/jxlp payloads in file order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectedCodestream {
    /// All top-level boxes encountered.
    pub boxes: Vec<BoxInfo>,
    /// Concatenated codestream payload.
    pub codestream: Vec<u8>,
}

fn be32(data: &[u8], offset: usize) -> Result<u32> {
    let bytes = data.get(offset..offset + 4).ok_or(JxlError::Truncated)?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn be64(data: &[u8], offset: usize) -> Result<u64> {
    let bytes = data.get(offset..offset + 8).ok_or(JxlError::Truncated)?;
    Ok(u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

/// Walk the boxes of a JPEG XL ISOBMFF container and collect the codestream.
///
/// Rules enforced (matching FFmpeg's collector, plus the sequential jxlp
/// index rule from the ISOBMFF binding):
///
/// - the first box must be the 12-byte signature box,
/// - a size field of 1 means a 64-bit largesize follows the type,
/// - a size field of 0 means the box extends to the end of the input,
/// - box sizes must cover at least their header and must not run past the
///   end of the input,
/// - jxlp payloads start with a big-endian index; indices must run
///   0, 1, 2, ... in file order, with the high bit marking the last part.
pub fn collect_codestream(input: &[u8]) -> Result<CollectedCodestream> {
    if input.len() < CONTAINER_SIGNATURE.len() {
        return Err(JxlError::Truncated);
    }
    if input[..CONTAINER_SIGNATURE.len()] != CONTAINER_SIGNATURE {
        return Err(JxlError::InvalidData("missing ISOBMFF signature box"));
    }

    let mut boxes: Vec<BoxInfo> = Vec::new();
    let mut codestream: Vec<u8> = Vec::new();
    let mut next_jxlp_index: u32 = 0;

    let mut offset: usize = 0;
    while offset < input.len() {
        if input.len() - offset < 8 {
            return Err(JxlError::Truncated);
        }
        let size32 = be32(input, offset)?;
        let box_type = [
            input[offset + 4],
            input[offset + 5],
            input[offset + 6],
            input[offset + 7],
        ];

        let mut header_size: u64 = 8;
        let mut total_size: u64 = u64::from(size32);
        if size32 == 1 {
            total_size = be64(input, offset + 8)?;
            header_size = 16;
        }
        if total_size != 0 && total_size <= header_size {
            return Err(JxlError::InvalidData("box size smaller than its header"));
        }
        if total_size == 0 {
            // Box extends to the end of the input.
            total_size = (input.len() - offset) as u64;
        }
        let total =
            usize::try_from(total_size).map_err(|_| JxlError::InvalidData("box size overflow"))?;
        if total > input.len() - offset {
            return Err(JxlError::Truncated);
        }
        let payload_offset = offset as u64 + header_size;
        let payload_len = total_size - header_size;
        let payload_start = (payload_offset) as usize;
        let payload_end = payload_start + payload_len as usize;

        let (jxlp_index, jxlp_last) = if box_type == *b"jxlp" {
            if payload_len < 4 {
                return Err(JxlError::InvalidData("jxlp box shorter than its index"));
            }
            let raw = be32(input, payload_start)?;
            let index = raw & 0x7fff_ffff;
            if index != next_jxlp_index {
                return Err(JxlError::InvalidData("jxlp index out of order"));
            }
            next_jxlp_index = next_jxlp_index.wrapping_add(1);
            (Some(index), Some(raw & 0x8000_0000 != 0))
        } else {
            (None, None)
        };

        if box_type == *b"jxlc" {
            codestream.extend_from_slice(&input[payload_start..payload_end]);
        } else if box_type == *b"jxlp" {
            codestream.extend_from_slice(&input[payload_start + 4..payload_end]);
        }

        boxes.push(BoxInfo {
            box_type,
            size: total_size,
            header_size,
            payload_offset,
            payload_len,
            jxlp_index,
            jxlp_last,
        });

        offset += total;
    }

    if codestream.is_empty() {
        return Err(JxlError::InvalidData("container has no codestream box"));
    }

    Ok(CollectedCodestream { boxes, codestream })
}

/// True when `input` starts with either the bare codestream signature
/// (FF 0A) or the 12-byte ISOBMFF container signature.
pub fn is_jpegxl(input: &[u8]) -> bool {
    (input.len() >= 2 && input[0] == 0xff && input[1] == 0x0a)
        || (input.len() >= CONTAINER_SIGNATURE.len()
            && input[..CONTAINER_SIGNATURE.len()] == CONTAINER_SIGNATURE)
}
