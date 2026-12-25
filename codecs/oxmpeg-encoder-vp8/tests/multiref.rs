//! Multi-reference integration gate: a keyframe followed by P-frames that
//! select GOLDEN/ALTREF references, muxed as IVF, must decode identically with
//! the native VP8 decoder and with the FFmpeg CLI (skipped when absent).

use std::path::PathBuf;
use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_codec_vp8::header::{decode_frame_header, initial_probabilities};
use oxmpeg_codec_vp8::types::{FrameType, LfDelta, Segmentation};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use vp8_native::Vp8Encoder;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const FRAMES: usize = 20;

/// Frame `t` of a sequence with an oscillating pan and a moving square, so
/// older references beat LAST around motion reversals and reveals.
fn source_frame(t: usize) -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let (cw, ch) = (WIDTH.div_ceil(2), HEIGHT.div_ceil(2));
    let phase = t % 12;
    let dx = if phase < 6 {
        3 * phase
    } else {
        3 * (12 - phase)
    };
    for (w, h, seed) in [(WIDTH, HEIGHT, 0usize), (cw, ch, 7), (cw, ch, 13)] {
        let mut data = Vec::with_capacity((w * h) as usize);
        let (sx_off, sy_off) = (dx, t % 5);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let sx = x + sx_off;
                let sy = y + sy_off;
                let base = ((sx * 5 + sy * 3 + seed) % 200) as i32 + 20;
                let square =
                    i32::from((sx as i32 - 20).abs() < 10 && (sy as i32 - 16).abs() < 8) * 30;
                data.push((base + square).min(255) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    frame
}

fn encoder() -> Vp8Encoder {
    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    Vp8Encoder::new(&builder).unwrap()
}

/// Wrap VP8 frame payloads in a minimal IVF container.
fn ivf(frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DKIF");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"VP80");
    out.extend_from_slice(&(WIDTH as u16).to_le_bytes());
    out.extend_from_slice(&(HEIGHT as u16).to_le_bytes());
    out.extend_from_slice(&30u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for (i, frame) in frames.iter().enumerate() {
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        out.extend_from_slice(&(i as u64).to_le_bytes());
        out.extend_from_slice(frame);
    }
    out
}

/// FFmpeg's `av_adler32_update(0, ...)`, the framecrc checksum.
fn adler32(data: &[u8]) -> u32 {
    const BASE: u32 = 65521;
    let (mut s1, mut s2) = (0u32, 0u32);
    for &b in data {
        s1 = (s1 + b as u32) % BASE;
        s2 = (s2 + s1) % BASE;
    }
    (s2 << 16) | s1
}

/// One decoded frame's (payload size, checksum) as framecrc would print it.
fn frame_crc(frame: &Frame) -> (usize, u32) {
    let video = frame.video().unwrap();
    let mut packed = Vec::new();
    for plane in &video.planes {
        packed.extend_from_slice(&plane.buffer.data()[plane.offset..]);
    }
    (packed.len(), adler32(&packed))
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Decode an IVF file with the FFmpeg CLI and return its framecrc entries.
fn ffmpeg_frame_crcs(path: &PathBuf) -> Vec<(usize, u32)> {
    let out = Command::new("ffmpeg")
        .args(["-bitexact", "-v", "error", "-f", "ivf", "-i"])
        .arg(path)
        .args(["-f", "framecrc", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let size: usize = fields[4].parse().unwrap();
            let crc = u32::from_str_radix(fields[5].trim_start_matches("0x"), 16).unwrap();
            (size, crc)
        })
        .collect()
}

#[test]
fn multiref_stream_decodes_identically_in_oxmpeg_and_ffmpeg() {
    let mut enc = encoder();
    let packets: Vec<Vec<u8>> = (0..FRAMES)
        .map(|t| {
            enc.send_frame(Some(&source_frame(t))).unwrap();
            enc.receive_packet().unwrap().data.data().to_vec()
        })
        .collect();

    // The stream must actually use GOLDEN/ALTREF refreshes, or this gate
    // would silently pass on a LAST-only stream.
    let mut refreshed_golden = false;
    let mut refreshed_altref = false;
    for packet in &packets {
        let parsed = decode_frame_header(
            packet,
            &initial_probabilities(),
            &LfDelta::default(),
            &Segmentation::default(),
            WIDTH,
            HEIGHT,
        )
        .expect("header parses");
        refreshed_golden |= parsed.info.update_golden == FrameType::Current as i32;
        refreshed_altref |= parsed.info.update_altref == FrameType::Current as i32;
    }
    assert!(refreshed_golden, "GOLDEN was never refreshed");
    assert!(refreshed_altref, "ALTREF was never refreshed");

    // Decode with the native decoder, collecting per-frame checksums.
    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).unwrap();
    let mut ours = Vec::new();
    let mut psnr_sum = 0f64;
    for (t, packet) in packets.iter().enumerate() {
        dec.send_packet(Some(&oxmpeg_core::packet::Packet::from_slice(packet)))
            .unwrap();
        let frame = dec.receive_frame().unwrap();
        ours.push(frame_crc(&frame));
        psnr_sum += psnr_y(&source_frame(t), &frame);
    }
    let psnr = psnr_sum / FRAMES as f64;
    println!("multi-ref sequence average luma PSNR: {psnr:.2} dB");
    assert!(psnr > 30.0, "average luma PSNR {psnr:.2} dB is too low");

    if !ffmpeg_available() {
        eprintln!("ffmpeg not installed; skipping external decoder comparison");
        return;
    }

    // Decode the same stream with FFmpeg and require identical output.
    let dir = std::env::temp_dir().join(format!("oxmpeg-vp8-multiref-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("multiref.ivf");
    std::fs::write(&path, ivf(&packets)).unwrap();
    let theirs = ffmpeg_frame_crcs(&path);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(ours.len(), theirs.len(), "frame count differs");
    for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        assert_eq!(a, b, "frame {i}: oxmpeg {a:?} vs ffmpeg {b:?}");
    }
}

fn psnr_y(source: &Frame, decoded: &Frame) -> f64 {
    let (src, dec) = (source.video().unwrap(), decoded.video().unwrap());
    let (w, h) = (src.width as usize, src.height as usize);
    let mut sum = 0f64;
    for y in 0..h {
        for x in 0..w {
            let a =
                src.planes[0].buffer.data()[src.planes[0].offset + y * src.planes[0].linesize + x];
            let b =
                dec.planes[0].buffer.data()[dec.planes[0].offset + y * dec.planes[0].linesize + x];
            let d = f64::from(a) - f64::from(b);
            sum += d * d;
        }
    }
    let mse = sum / (w * h) as f64;
    10.0 * (255.0 * 255.0 / mse).log10()
}
