//! Env-gated slice validation harness (not part of the normal gate).
//!
//! Set VC1_SAMPLES_DIR to the directory holding the FATE VC-1 samples
//! (SA*.vc1, ...) and run with --nocapture:
//!   VC1_SAMPLES_DIR=... cargo test -p oxmpeg-codec-vc1 --test slice_validate -- --nocapture
//!
//! Feeds one Advanced access unit per packet (FRAME plus its SLICE
//! segments, grouped like FFmpeg's raw VC-1 demuxer/parser does) and
//! compares every decoded frame's tight Y+U+V Adler-32 against the
//! reference list produced by system ffmpeg `-f framecrc`. SA00050
//! (unsliced P) is the full regression control. SA10091 and SA20021 are
//! the sliced Advanced samples, but their entry point enables the loop
//! filter: sliced pictures stay clean-unsupported until the per-MB loop
//! filter port lands (M4), so the harness asserts that no pixels are
//! fabricated. With the loop filter disabled in both decoders
//! (`-skip_loop_filter all` on the reference side) all 30/60 frames were
//! measured bit-exact - see the issue-32 evidence log.

use std::path::{Path, PathBuf};

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u64 = 0;
    let mut s2: u64 = 0;
    for &b in data {
        s1 = (s1 + b as u64) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    ((s2 as u32) << 16) | (s1 as u32)
}

fn tight_yuv(frame: &Frame) -> Vec<u8> {
    let FrameData::Video(v) = &frame.data else {
        return Vec::new();
    };
    let (w, h) = (v.width as usize, v.height as usize);
    let mut out = Vec::new();
    for (i, plane) in v.planes.iter().enumerate() {
        let (cols, rows) = if i == 0 {
            (w, h)
        } else {
            (w.div_ceil(2), h.div_ceil(2))
        };
        let data = plane.buffer.data();
        for y in 0..rows {
            let start = plane.offset + y * plane.linesize;
            out.extend_from_slice(&data[start..start + cols]);
        }
    }
    out
}

/// One packet per access unit: a FRAME segment plus its SLICE segments;
/// header segments go in their own packet. The bool marks picture AUs.
fn access_units(data: &[u8]) -> Vec<(bool, Vec<u8>)> {
    let segs = oxmpeg_codec_vc1::split_markers(data);
    let mut out = Vec::new();
    let mut i = 0;
    while i < segs.len() {
        if segs[i].code == oxmpeg_codec_vc1::CODE_FRAME {
            let mut j = i + 1;
            while j < segs.len() && segs[j].code == oxmpeg_codec_vc1::CODE_SLICE {
                j += 1;
            }
            out.push((true, data[segs[i].start - 4..segs[j - 1].end].to_vec()));
            i = j;
        } else {
            out.push((false, data[segs[i].start - 4..segs[i].end].to_vec()));
            i += 1;
        }
    }
    out
}

fn decode_all(path: &Path) -> Vec<Option<u32>> {
    let data = std::fs::read(path).expect("read sample");
    let params = CodecParameters::new(CodecId::Vc1, MediaType::Video);
    let mut dec = oxmpeg_codec_vc1::Vc1Decoder::new(&params).expect("decoder");
    let dump_prefix = std::env::var("VC1_SLICE_DUMP").ok();
    let mut got = Vec::new();
    let mut pic_idx = 0usize;
    for (idx, (is_pic, au)) in access_units(&data).into_iter().enumerate() {
        dec.send_packet(Some(&Packet::from_slice(&au)))
            .unwrap_or_else(|e| panic!("{} AU {idx}: send failed: {e:?}", path.display()));
        let mut frame = None;
        while let Ok(f) = dec.receive_frame() {
            assert!(frame.is_none(), "AU {idx}: more than one frame");
            let raw = tight_yuv(&f);
            if let Some(p) = &dump_prefix {
                std::fs::write(format!("{p}-au{pic_idx:03}.yuv"), &raw).unwrap();
            }
            frame = Some(adler32(&raw));
        }
        if is_pic {
            if frame.is_none() {
                println!(
                    "AU {idx}: no frame (unsupported={})",
                    dec.unsupported_pictures()
                );
            }
            got.push(frame);
            pic_idx += 1;
        }
    }
    got
}

/// How much of a reference list a sample can currently assert.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Every frame must match.
    Full,
    /// Loop-filtered sliced pictures are clean-unsupported: no frame may
    /// be produced (no pixels fabricated).
    None,
}

fn check(sample: &str, expected: &[u32], dir: &Path, mode: Mode) {
    let path: PathBuf = dir.join(sample);
    let path = if path.exists() {
        path
    } else {
        dir.join("vc1").join(sample)
    };
    if !path.exists() {
        println!("{sample}: missing at {}", path.display());
        return;
    }
    let got = decode_all(&path);
    println!("{sample}: {} picture AUs", got.len());
    assert_eq!(got.len(), expected.len(), "{sample}: AU count");
    match mode {
        Mode::Full => {
            for i in 0..expected.len() {
                assert_eq!(got[i], Some(expected[i]), "{sample}: AU {i} not bit-exact");
            }
            println!("{sample}: all {} frames bit-exact", expected.len());
        }
        Mode::None => {
            for (i, g) in got.iter().enumerate() {
                assert!(g.is_none(), "{sample}: AU {i} produced a frame");
            }
            println!("{sample}: no frames produced (clean-unsupported)");
        }
    }
}

/// `ffmpeg -i SA10091.vc1 -f framecrc -`
const SA10091: &[u32] = &[
    0xae20b4fa, 0x2b4ccdf9, 0x2b4ccdf9, 0x2b4ccdf9, 0x2b4ccdf9, 0x2b4ccdf9, 0x70d9a891, 0x70d9a891,
    0x70d9a891, 0xa461ee86, 0x722bc6e8, 0x722bc6e8, 0x722bc6e8, 0xf752fd2c, 0xf752fd2c, 0x91abcaca,
    0x572727c3, 0x572727c3, 0x24c12382, 0x24c12382, 0x9aa39fe8, 0x9aa39fe8, 0x5cb6bd19, 0x704d9300,
    0x590fad49, 0x590fad49, 0x590fad49, 0x46bea10b, 0x46bea10b, 0x46bea10b,
];

/// `ffmpeg -i SA20021.vc1 -f framecrc -`
const SA20021: &[u32] = &[
    0x884bc093, 0x4b09548f, 0x195cbee1, 0xc8141e28, 0xb170c49b, 0x2782268a, 0x2782268a, 0x2782268a,
    0x2782268a, 0xe6803b32, 0xe6803b32, 0xa5ef9baf, 0xa5ef9baf, 0x46e8cbcb, 0x28a2239b, 0x7667af2f,
    0x7667af2f, 0x8011bcaf, 0xd422115b, 0xd422115b, 0xd422115b, 0xbcee0b5b, 0x08fe9ec8, 0xc8fb8b37,
    0xc8fb8b37, 0x2c698b52, 0x2c698b52, 0x2c698b52, 0x2b4ad9bc, 0x2b4ad9bc, 0x2b4ad9bc, 0x2b4ad9bc,
    0x92e84ebb, 0x92e84ebb, 0xdb877da3, 0xdb877da3, 0xdb877da3, 0x44610654, 0x44610654, 0xe254ce67,
    0xa6085385, 0x2d45d744, 0x2d45d744, 0x6e684f51, 0xe96186cf, 0xb535d369, 0xb535d369, 0xb535d369,
    0xeed0b7e0, 0xeed0b7e0, 0xeed0b7e0, 0xeed0b7e0, 0x8789b20b, 0x0a0f42fb, 0x09bbac2d, 0x09bbac2d,
    0x09bbac2d, 0x09bbac2d, 0x09bbac2d, 0xda77f0df,
];

/// `ffmpeg -i SA00050.vc1 -f framecrc -` (unsliced P regression control)
const SA00050: &[u32] = &[
    0xb8830eef, 0xb8830eef, 0xb8830eef, 0x952ff5e1, 0xa4362b14, 0x32bacbe7, 0x509eb814, 0x509eb814,
    0x11a76c3e, 0x11a76c3e, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a,
    0x00cf734a, 0x00cf734a, 0xfddf48e6, 0xfddf48e6, 0x1eccebbf, 0x3da2f77e, 0x7c232572, 0xedf426e5,
    0x5324ab20, 0x5324ab20, 0xa23e66bb, 0x680a50ff, 0x680a50ff, 0x680a50ff,
];

#[test]
fn sliced_frames_bit_exact() {
    let Ok(dir) = std::env::var("VC1_SAMPLES_DIR") else {
        println!("VC1_SAMPLES_DIR unset; skipping slice validation harness");
        return;
    };
    let dir = Path::new(&dir);
    let only = std::env::var("VC1_SLICE_ONLY").unwrap_or_default();
    let want = |s: &str| only.is_empty() || s.contains(&only);
    if want("SA00050") {
        check("SA00050.vc1", SA00050, dir, Mode::Full);
    }
    if want("SA10091") {
        check("SA10091.vc1", SA10091, dir, Mode::None);
    }
    if want("SA20021") {
        check("SA20021.vc1", SA20021, dir, Mode::None);
    }
}
