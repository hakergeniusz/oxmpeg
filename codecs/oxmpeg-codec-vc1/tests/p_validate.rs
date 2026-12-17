//! Env-gated P-picture validation harness (not part of the normal gate).
//!
//! Set VC1_SAMPLES_DIR to the FATE VC-1 sample directory and run with
//! --nocapture. Decodes every frame of SA00050.vc1 (I + 29 P, progressive,
//! loop_filter=0) and compares the FFmpeg framecrc Adler-32 of the tight
//! Y+U+V planes against the reference list produced by system ffmpeg.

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

/// FFmpeg framecrc of `ffmpeg -i SA00050.vc1 -f framecrc` (frame order).
const SA00050: &[u32] = &[
    0xb8830eef, 0xb8830eef, 0xb8830eef, 0x952ff5e1, 0xa4362b14, 0x32bacbe7, 0x509eb814, 0x509eb814,
    0x11a76c3e, 0x11a76c3e, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a, 0x00cf734a,
    0x00cf734a, 0x00cf734a, 0xfddf48e6, 0xfddf48e6, 0x1eccebbf, 0x3da2f77e, 0x7c232572, 0xedf426e5,
    0x5324ab20, 0x5324ab20, 0xa23e66bb, 0x680a50ff, 0x680a50ff, 0x680a50ff,
];

#[test]
fn p_frames_sa00050() {
    let Ok(dir) = std::env::var("VC1_SAMPLES_DIR") else {
        println!("VC1_SAMPLES_DIR unset; skipping P validation harness");
        return;
    };
    let path = std::path::Path::new(&dir).join("SA00050.vc1");
    let Ok(data) = std::fs::read(&path) else {
        println!("{}: missing", path.display());
        return;
    };
    let dump_prefix = std::env::var("VC1_P_DUMP").ok();
    let params = CodecParameters::new(CodecId::Vc1, MediaType::Video);
    let mut dec = oxmpeg_codec_vc1::Vc1Decoder::new(&params).expect("decoder");
    let segs = oxmpeg_codec_vc1::split_markers(&data);
    let mut out = Vec::new();
    let mut bad = 0usize;
    for seg in &segs {
        if seg.code != oxmpeg_codec_vc1::CODE_FRAME && seg.code != oxmpeg_codec_vc1::CODE_FIELD {
            let mstart = seg.start.saturating_sub(4);
            let pkt = &data[mstart..seg.end];
            let _ = dec.send_packet(Some(&Packet::from_slice(pkt)));
            continue;
        }
        let mstart = seg.start - 4;
        let pkt = &data[mstart..seg.end];
        let r = dec.send_packet(Some(&Packet::from_slice(pkt)));
        if let Err(e) = r {
            println!("send error at frame {}: {e:?}", out.len());
            break;
        }
        while let Ok(f) = dec.receive_frame() {
            out.push(f);
        }
    }
    for (i, frame) in out.iter().enumerate() {
        let raw = tight_yuv(frame);
        let crc = adler32(&raw);
        let expect = SA00050.get(i).copied();
        let ok = expect == Some(crc);
        if !ok {
            bad += 1;
        }
        println!(
            "frame {i}: crc=0x{crc:08x} expect={} match={ok}",
            expect
                .map(|e| format!("0x{e:08x}"))
                .unwrap_or_else(|| "-".into())
        );
        if !ok && let Some(p) = &dump_prefix {
            std::fs::write(format!("{p}-{i}.yuv"), &raw).unwrap();
        }
    }
    println!("decoded {} frames, {} mismatches", out.len(), bad);
    assert_eq!(out.len(), SA00050.len(), "frame count");
    assert_eq!(bad, 0, "P-picture mismatch");
}

fn rl24(d: &[u8]) -> usize {
    d[0] as usize | (d[1] as usize) << 8 | (d[2] as usize) << 16
}
fn rl32(d: &[u8]) -> u32 {
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

/// Full framecrc of SMM0005.rcv (ffmpeg -f framecrc), display order.
const SMM0005_ALL: &[u32] = &[
    0xfc2e6c0f, 0xb6fa68ba, 0x0c13a4c9, 0x351e940d, 0x07ad35cb, 0x0c2b1413, 0xf770b86b, 0xb1ec5f47,
    0xee591da8, 0x18046c55, 0xcfe7bb62, 0x260e7ecd, 0x3a3034cc, 0xee7800dd, 0xdc4176b4, 0x7bb037db,
    0x4d4721d1, 0xbd5cc3b4, 0x678acc34, 0xb3ffba44, 0xda9ebefb, 0xb810bc59, 0xc79fc02d, 0x28d9ad0d,
];

#[test]
fn p_frames_smm0005() {
    let Ok(dir) = std::env::var("VC1_SAMPLES_DIR") else {
        println!("VC1_SAMPLES_DIR unset; skipping");
        return;
    };
    let path = std::path::Path::new(&dir).join("SMM0005.rcv");
    let Ok(data) = std::fs::read(&path) else {
        println!("{}: missing", path.display());
        return;
    };
    assert_eq!(data[3], 0xC5, "rcv marker");
    let size = rl32(&data[4..8]) as usize;
    let extradata = data[8..12].to_vec();
    let off = 8 + size;
    let (h, w) = (rl32(&data[off..off + 4]), rl32(&data[off + 4..off + 8]));
    let mut params = CodecParameters::new(CodecId::Wmv3, MediaType::Video);
    params.extradata = extradata;
    params.width = w;
    params.height = h;
    let mut dec = oxmpeg_codec_vc1::Vc1Decoder::new(&params).expect("decoder");
    let mut pos = off + 24;
    let mut crcs = Vec::new();
    while pos + 8 <= data.len() {
        let fsize = rl24(&data[pos..pos + 3]);
        let start = pos + 8;
        if start + fsize > data.len() {
            break;
        }
        let packet = Packet::from_slice(&data[start..start + fsize]);
        if dec.send_packet(Some(&packet)).is_err() {
            break;
        }
        while let Ok(f) = dec.receive_frame() {
            let raw = tight_yuv(&f);
            if let Ok(d) = std::env::var("VC1_RSMM_DUMP") {
                let _ = std::fs::create_dir_all(&d);
                std::fs::write(format!("{d}/p{}.yuv", crcs.len()), &raw).unwrap();
            }
            crcs.push(adler32(&raw));
        }
        pos = start + fsize;
    }
    println!("decoded {} frames (B skipped)", crcs.len());
    let mut pool: Vec<u32> = SMM0005_ALL.to_vec();
    let mut matched = 0;
    for (i, c) in crcs.iter().enumerate() {
        if let Some(idx) = pool.iter().position(|e| e == c) {
            pool.remove(idx);
            matched += 1;
            println!("frame {i}: 0x{c:08x} matched reference line");
        } else {
            println!("frame {i}: 0x{c:08x} NOT in reference");
        }
    }
    println!("{matched}/{} decoded frames bit-exact", crcs.len());
    assert_eq!(matched, crcs.len(), "P-frame mismatch");
}
