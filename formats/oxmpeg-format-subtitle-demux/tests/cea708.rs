//! Public-API test for the CEA-708 decoder: a hand-built DTVCC pop-on caption.

use oxmpeg_format_subtitle_demux::{CaptionCue, Cea708Decoder};

/// One cc_data triplet with marker bits set and data valid.
fn triplet(cc_type: u8, byte1: u8, byte2: u8) -> [u8; 3] {
    [0xf8 | 0x04 | cc_type, byte1, byte2]
}

/// Split a DTVCC packet body into cc_data triplets (one packet).
fn dtvcc_triplets(payload: &[u8]) -> Vec<[u8; 3]> {
    let size_code = (payload.len() + 1).div_ceil(2).clamp(1, 63);
    let packet_size = size_code * 2 - 1;
    assert!(payload.len() <= packet_size);
    let mut data = payload.to_vec();
    data.resize(packet_size, 0);
    let mut out = vec![triplet(3, size_code as u8, data[0])];
    let mut i = 1;
    while i < data.len() {
        out.push(triplet(2, data[i], data[i + 1]));
        i += 2;
    }
    out
}

/// A packet carrying one service block for service 1.
fn service_one(block: &[u8]) -> Vec<[u8; 3]> {
    let mut payload = vec![(1 << 5) | block.len() as u8];
    payload.extend_from_slice(block);
    dtvcc_triplets(&payload)
}

#[test]
fn pop_on_caption_becomes_a_timed_cue() {
    let mut decoder = Cea708Decoder::new();
    assert_eq!(decoder.service(), 1);

    // Define window 0 (2 rows, 32 columns, hidden), pen to (0, 0),
    // write "Hi", display the window.
    let mut block = vec![0x98, 0x00, 0x00, 0x00, 0x01, 0x1f, 0x00];
    block.extend_from_slice(&[0x92, 0x00, 0x00]);
    block.extend_from_slice(b"Hi");
    block.extend_from_slice(&[0x89, 0x01]);

    let mut cues = Vec::new();
    for cc in service_one(&block) {
        cues.extend(decoder.push_cc_data(cc, 0));
    }
    assert!(cues.is_empty());

    // Hiding the window ends the caption at the hide timestamp.
    for cc in service_one(&[0x8a, 0x01]) {
        cues.extend(decoder.push_cc_data(cc, 3000));
    }
    assert_eq!(
        cues,
        vec![CaptionCue {
            start: 0,
            end: 3000,
            text: "Hi".to_string(),
        }]
    );
    assert!(decoder.flush(4000).is_empty());
}
