//! Start-code markers and emulation-prevention removal, from FFmpeg
//! `libavcodec/vc1_common.h` (`enum VC1Code`, `find_next_marker`,
//! `vc1_unescape_buffer`) and `libavutil/startcode.h` semantics used there.

/// Marker code bytes (`00 00 01 xx`).
pub const CODE_RES0: u8 = 0x00;
/// 0x0A ENDOFSEQ
pub const CODE_ENDOFSEQ: u8 = 0x0A;
/// 0x0B SLICE
pub const CODE_SLICE: u8 = 0x0B;
/// 0x0C FIELD
pub const CODE_FIELD: u8 = 0x0C;
/// 0x0D FRAME
pub const CODE_FRAME: u8 = 0x0D;
/// 0x0E ENTRYPOINT
pub const CODE_ENTRYPOINT: u8 = 0x0E;
/// 0x0F SEQHDR
pub const CODE_SEQHDR: u8 = 0x0F;

/// Find the next start-code marker (`00 00 01 xx`) at or after `from`.
/// Returns the byte offset of the `00` prefix, mirroring
/// `find_next_marker()` returning `src - 4` in C.
pub fn find_next_marker(data: &[u8], from: usize) -> Option<usize> {
    if data.len() < 4 || from + 4 > data.len() {
        return None;
    }
    let mut i = from;
    while i + 4 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// One marker-delimited segment: the code byte and the payload range
/// (excluding the 4-byte start code, excluding the next marker).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub code: u8,
    pub start: usize,
    pub end: usize,
}

/// Split `data` at every marker, mirroring the scan loop in
/// `vc1_decode_frame()` (`vc1dec.c`) and `ff_vc1_decode_extradata()`
/// (`vc1.c`): data before the first marker is not a segment.
pub fn split_markers(data: &[u8]) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut cur = match find_next_marker(data, 0) {
        Some(p) => p,
        None => return out,
    };
    loop {
        let code = data[cur + 3];
        let payload_start = cur + 4;
        let next = find_next_marker(data, payload_start).unwrap_or(data.len());
        // C skips empty segments (`size <= 0` continue); keep non-empty.
        if next > payload_start {
            out.push(Segment {
                code,
                start: payload_start,
                end: next,
            });
        }
        if next >= data.len() {
            break;
        }
        cur = next;
    }
    out
}

/// FFmpeg `vc1_unescape_buffer()` (`vc1_common.h`): drop the `03`
/// emulation-prevention byte in `00 00 03 xx` (xx < 4) sequences.
pub fn unescape_buffer(src: &[u8]) -> Vec<u8> {
    if src.len() < 4 {
        return src.to_vec();
    }
    let mut dst = Vec::with_capacity(src.len());
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == 3
            && i >= 2
            && src[i - 1] == 0
            && src[i - 2] == 0
            && i + 1 < src.len()
            && src[i + 1] < 4
        {
            dst.push(src[i + 1]);
            i += 2;
        } else {
            dst.push(src[i]);
            i += 1;
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_unescapes() {
        // 00 00 01 0F <seq> 00 00 01 0E <ep> 00 00 01 0D <frame with 00 00 03 00>
        let data = [
            0x00, 0x00, 0x01, 0x0F, 0xC2, 0x00, 0x00, 0x01, 0x0E, 0x18, 0x00, 0x00, 0x01, 0x0D,
            0xAA, 0x00, 0x00, 0x03, 0x00, 0xBB,
        ];
        let segs = split_markers(&data);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].code, CODE_SEQHDR);
        assert_eq!(segs[1].code, CODE_ENTRYPOINT);
        assert_eq!(segs[2].code, CODE_FRAME);
        let un = unescape_buffer(&data[segs[2].start..segs[2].end]);
        assert_eq!(un, vec![0xAA, 0x00, 0x00, 0x00, 0xBB]);
    }

    #[test]
    fn no_marker_no_segments() {
        assert!(split_markers(&[1, 2, 3]).is_empty());
        assert_eq!(find_next_marker(&[1, 2, 3], 0), None);
    }
}
