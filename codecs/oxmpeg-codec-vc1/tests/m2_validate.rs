//! Env-gated M2 validation harness (not part of the normal gate).
//!
//! Set VC1_SAMPLES_DIR to the directory holding the FATE VC-1 samples
//! (SA*.vc1, SMM*.rcv, ilaced_twomv.vc1) and run with --nocapture:
//!   VC1_SAMPLES_DIR=... cargo test -p oxmpeg-codec-vc1 --test m2_validate -- --nocapture
//! It drives Vc1Decoder directly (the framecrc binary does not link
//! vc1 and there is no raw demuxer in-tree), feeds the first access
//! unit only, and prints the FFmpeg framecrc Adler-32 (init 0) of the
//! tight Y+U+V planes. The Simple/Main samples (SMM0005/SMM0015) and
//! the unsliced progressive Advanced samples (SA00050, plus the
//! loop-filtered SA00040) are asserted bit-exact (hard gate); the
//! sliced samples (SA10091/SA20021, whose first slice carries
//! pic_header_flag=1) and the interlaced samples (SA10143,
//! ilaced_twomv) are reported only as clean-unsupported/remainder.
//! VC1_SAMPLES_DIR may point at the samples root (with a `vc1/`
//! subdirectory) or directly at that subdirectory. Set
//! VC1_M2_DUMP=<prefix> to also
//! write <prefix>-<sample>-<idx>.yuv tight dumps for diffing against
//! ffmpeg rawvideo output.

use std::path::{Path, PathBuf};

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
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

struct Case {
    sample: &'static str,
    first_crc: u32,
    hard_gate: bool,
}

const CASES: &[Case] = &[
    Case {
        sample: "SMM0005.rcv",
        first_crc: 0xfc2e6c0f,
        hard_gate: true,
    },
    Case {
        sample: "SMM0015.rcv",
        first_crc: 0x68c84e70,
        hard_gate: true,
    },
    Case {
        sample: "SA00050.vc1",
        first_crc: 0xb8830eef,
        hard_gate: true,
    },
    Case {
        sample: "SA00040.vc1",
        first_crc: 0xa6f15db5,
        hard_gate: true,
    },
    Case {
        sample: "SA10091.vc1",
        first_crc: 0xae20b4fa,
        hard_gate: false, // sliced picture (SLICE segments), not decoded yet
    },
    Case {
        sample: "SA10143.vc1",
        first_crc: 0x34fa7f55,
        hard_gate: false,
    },
    Case {
        sample: "SA20021.vc1",
        first_crc: 0x884bc093,
        hard_gate: false, // sliced picture (SLICE segments), not decoded yet
    },
    Case {
        sample: "ilaced_twomv.vc1",
        first_crc: 0xc95e8861,
        hard_gate: false,
    },
];

fn rl24(d: &[u8]) -> usize {
    d[0] as usize | (d[1] as usize) << 8 | (d[2] as usize) << 16
}
fn rl32(d: &[u8]) -> u32 {
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

/// Feed one packet; return (send_result_ok, first frame if any).
fn feed(dec: &mut oxmpeg_codec_vc1::Vc1Decoder, pkt: &[u8]) -> (Result<(), Error>, Option<Frame>) {
    let packet = Packet::from_slice(pkt);
    let r = dec.send_packet(Some(&packet));
    let f = dec.receive_frame().ok();
    (r, f)
}

fn run_first(case: &Case, path: &Path) -> String {
    let data = std::fs::read(path).expect("read sample");
    let dump_prefix = std::env::var("VC1_M2_DUMP").ok();
    let name = case
        .sample
        .trim_end_matches(".vc1")
        .trim_end_matches(".rcv");
    if case.sample.ends_with(".rcv") {
        // vc1test header (libavformat/vc1test.c): u24 frames, 0xC5,
        // u32le size, extradata, height, width, 0x0C, ...
        assert_eq!(data[3], 0xC5, "rcv marker");
        let size = rl32(&data[4..8]) as usize;
        let extradata = data[8..8 + 4].to_vec();
        let off = 8 + size;
        let (h, w) = (rl32(&data[off..off + 4]), rl32(&data[off + 4..off + 8]));
        assert_eq!(rl32(&data[off + 8..off + 12]), 0xC, "rcv dims terminator");
        let mut params = CodecParameters::new(CodecId::Wmv3, MediaType::Video);
        params.extradata = extradata;
        params.width = w;
        params.height = h;
        let mut dec = oxmpeg_codec_vc1::Vc1Decoder::new(&params).expect("decoder");
        println!(
            "{name}: rcv {w}x{h} extradata={:02x?} seq={:?}",
            params.extradata,
            dec.sequence_header().map(|s| (
                s.profile,
                s.overlap,
                s.res_fasttx,
                s.loop_filter,
                s.dquant
            ))
        );
        let mut pos = off + 24;
        // header after dims: 4 (0xC) + 8 skip + 4 fps = 16 bytes post-dims;
        // off+8 is the 0xC word, then 8 skip, then fps at off+20..24.
        let mut idx = 0usize;
        while pos + 8 <= data.len() {
            let fsize = rl24(&data[pos..pos + 3]);
            let start = pos + 8;
            if start + fsize > data.len() {
                break;
            }
            let (r, frame) = feed(&mut dec, &data[start..start + fsize]);
            match (&r, &frame) {
                (Ok(()), Some(f)) => {
                    let raw = tight_yuv(f);
                    let crc = adler32(&raw);
                    println!(
                        "{name} pkt={idx} frame crc=0x{crc:08x} size={} expect=0x{:08x} match={}",
                        raw.len(),
                        case.first_crc,
                        crc == case.first_crc
                    );
                    if idx == 0 {
                        if let Some(p) = &dump_prefix {
                            std::fs::write(format!("{p}-{name}-0.yuv"), &raw).unwrap();
                        }
                        if case.hard_gate {
                            assert_eq!(crc, case.first_crc, "{name} first frame not bit-exact");
                        }
                    }
                }
                _ => {
                    println!(
                        "{name} pkt={idx} send={r:?} frame={} hdr={:?}",
                        frame.is_some(),
                        dec.last_frame_header()
                            .map(|h| (h.picture_type, h.pqindex, h.pq))
                    );
                    if idx == 0 && case.hard_gate {
                        panic!("{name}: hard-gate sample produced no first frame (send={r:?})");
                    }
                }
            }
            pos = start + fsize;
            idx += 1;
            if idx >= 8 {
                break;
            }
        }
        format!("{name}: done (unsupported={})", dec.unsupported_pictures())
    } else {
        // Advanced .vc1: feed segment-by-segment (marker-prefixed
        // slices of the file); the decoder splits markers itself.
        // Stop after the first FRAME/FIELD segment for the
        // first-frame check, then report header state.
        let params = CodecParameters::new(CodecId::Vc1, MediaType::Video);
        let mut dec = oxmpeg_codec_vc1::Vc1Decoder::new(&params).expect("decoder");
        let segs = oxmpeg_codec_vc1::split_markers(&data);
        println!(
            "{name}: {} segments, first codes={:?}",
            segs.len(),
            segs.iter().take(6).map(|s| s.code).collect::<Vec<_>>()
        );
        let mut result = String::new();
        for seg in &segs {
            let mstart = seg.start - 4;
            let pkt = &data[mstart..seg.end];
            let (r, frame) = feed(&mut dec, pkt);
            if seg.code == oxmpeg_codec_vc1::CODE_FRAME || seg.code == oxmpeg_codec_vc1::CODE_FIELD
            {
                match (&r, &frame) {
                    (Ok(()), Some(f)) => {
                        let raw = tight_yuv(f);
                        let crc = adler32(&raw);
                        let lh = dec.last_frame_header().cloned();
                        println!(
                            "{name} code=0x{:02x} frame crc=0x{crc:08x} size={} expect=0x{:08x} match={} hdr={:?}",
                            seg.code,
                            raw.len(),
                            case.first_crc,
                            crc == case.first_crc,
                            lh.map(|h| (
                                h.picture_type,
                                h.pq,
                                h.condover,
                                h.acpred_plane.is_some()
                            ))
                        );
                        if let Some(p) = &dump_prefix {
                            std::fs::write(format!("{p}-{name}-0.yuv"), &raw).unwrap();
                        }
                        if case.hard_gate {
                            assert_eq!(crc, case.first_crc);
                        }
                        result = format!("frame crc=0x{crc:08x} match={}", crc == case.first_crc);
                    }
                    _ => {
                        let lh = dec.last_frame_header().cloned();
                        let ep = dec.entry_point().cloned();
                        println!(
                            "{name} code=0x{:02x} send={r:?} frame={} hdr={:?} entry(loop={:?} overlap={:?} dquant={:?} vstrans={:?} w={:?} h={:?}) unsupported={}",
                            seg.code,
                            frame.is_some(),
                            lh.map(|h| (
                                h.picture_type,
                                h.pq,
                                h.pqindex,
                                h.fcm,
                                h.field_mode,
                                h.condover
                            )),
                            ep.as_ref().map(|e| e.loop_filter),
                            ep.as_ref().map(|e| e.overlap),
                            ep.as_ref().map(|e| e.dquant),
                            ep.as_ref().map(|e| e.vstransform),
                            ep.as_ref().map(|e| e.width),
                            ep.as_ref().map(|e| e.height),
                            dec.unsupported_pictures()
                        );
                        result = format!("no-frame send={r:?}");
                        if case.hard_gate {
                            panic!("{name}: hard gate no frame");
                        }
                    }
                }
                break;
            }
        }
        result
    }
}

#[test]
fn m2_first_frames() {
    let Ok(dir) = std::env::var("VC1_SAMPLES_DIR") else {
        println!("VC1_SAMPLES_DIR unset; skipping M2 validation harness");
        return;
    };
    let only = std::env::var("VC1_M2_ONLY").unwrap_or_default();
    for case in CASES {
        if !only.is_empty() && !case.sample.contains(&only) {
            continue;
        }
        let path: PathBuf = Path::new(&dir).join(case.sample);
        let path = if path.exists() {
            path
        } else {
            Path::new(&dir).join("vc1").join(case.sample)
        };
        if !path.exists() {
            println!("{}: missing at {}", case.sample, path.display());
            continue;
        }
        let summary = run_first(case, &path);
        println!("{}: {summary}", case.sample);
    }
}
