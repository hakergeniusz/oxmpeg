//! Real-stream conformance against FFmpeg's `vp9_superframe` BSF.
//!
//! `packets.bin` is a naked VP9 frame sequence (with invisible alt-ref frames)
//! and `merged.bin` is what FFmpeg's C implementation produces for it. See
//! `tests/data/README.md` for how the fixtures were generated.

use oxmpeg_bsf_vp9_superframe::Vp9Superframe;
use oxmpeg_codec::bitstream_filter::BitstreamFilter;
use oxmpeg_core::packet::Packet;

/// Decode a length-prefixed packet fixture: u32 BE count, then per packet a
/// u32 BE size followed by the payload.
fn packets(bytes: &[u8]) -> Vec<Vec<u8>> {
    let count = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut pos = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let size = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        pos += 4;
        out.push(bytes[pos..pos + size].to_vec());
        pos += size;
    }
    assert_eq!(pos, bytes.len());
    out
}

#[test]
fn matches_ffmpeg_vp9_superframe_on_a_real_vp9_stream() {
    let input = packets(include_bytes!("data/packets.bin"));
    let expected = packets(include_bytes!("data/merged.bin"));

    let mut bsf = Vp9Superframe::new();
    let mut out = Vec::new();
    for data in &input {
        out.extend(bsf.filter(&Packet::from_slice(data)).unwrap());
    }
    assert!(bsf.flush().unwrap().is_empty());

    let out: Vec<&[u8]> = out.iter().map(|p| p.data.data()).collect();
    let expected: Vec<&[u8]> = expected.iter().map(|p| p.as_slice()).collect();
    assert_eq!(out, expected);
}
