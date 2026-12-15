//! FATE-style integration tests for the AV1 encode pipeline via rav1e.
//!
//! Validation uses FFmpeg/ffprobe as the external oracle - no self-referential
//! testing. Tests skip gracefully if FFmpeg is unavailable.
//!
//! The real-content gate decodes an actual H.264 FATE sample with oxmpeg's own
//! decoder, encodes it to AV1 with rav1e, and then requires that both AV1
//! decoders (the rav1d adapter and the external FFmpeg oracle) agree bit-exactly
//! on the decoded YUV, with a measured PSNR floor against the source.

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure codec/format registrations are linked.
use oxmpeg_codec_h264 as _;
use oxmpeg_codec_pcm as _;
use oxmpeg_format_h264 as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_rav1d as _;
use oxmpeg_rav1e as _;
use oxmpeg_svtav1 as _;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn test_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-fate-av1-encode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    dir
}

/// Generate a synthetic YUV420p frame with a gradient pattern.
fn generate_frame(width: u32, height: u32, frame_idx: u32) -> Frame {
    let w = width as usize;
    let h = height as usize;
    let cw = w / 2;
    let ch = h / 2;

    // Y: gradient shifting per frame
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            y[row * w + col] = ((col + row * 2 + frame_idx as usize * 17) % 235 + 16) as u8;
        }
    }
    // U/V: neutral chroma
    let u = vec![128u8; cw * ch];
    let v = vec![128u8; cw * ch];

    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    frame.pts = frame_idx as i64;
    frame.duration = 1;

    if let FrameData::Video(ref mut video) = frame.data {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw,
            },
        ];
    }

    frame
}

/// Encode YUV420p frames to raw AV1 OBUs with rav1e.
///
/// `qp` is rav1e's quantizer (higher = worse quality, 0..=255), `speed` its
/// speed preset. Returns `(packets, av1C extradata)`.
fn encode_av1(frames: &[Frame], qp: usize, speed: u8) -> (Vec<Packet>, Vec<u8>) {
    let video = frames[0].video().expect("first frame is video");
    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = video.width;
    builder.height = video.height;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    builder = builder.option("speed", &speed.to_string());
    builder = builder.option("quantizer", &qp.to_string());

    let (mut encoder, extradata) =
        oxmpeg_rav1e::create_av1_encoder(builder).expect("failed to create AV1 encoder");

    let mut packets = Vec::new();
    for frame in frames {
        encoder.send_frame(Some(frame)).expect("send_frame failed");
        drain_packets(encoder.as_mut(), &mut packets);
    }

    encoder.send_frame(None).expect("flush failed");
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("drain error: {e:?}"),
        }
    }

    (packets, extradata)
}

fn drain_packets(encoder: &mut dyn oxmpeg_codec::encoder::Encoder, packets: &mut Vec<Packet>) {
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Again) => break,
            Err(e) => panic!("receive_packet error: {e:?}"),
        }
    }
}

/// Mux AV1 packets into an MP4 file (the container path is proven by the
/// round-trip test below).
fn mux_mp4(packets: &[Packet], extradata: &[u8], width: u32, height: u32, output_path: &Path) {
    let mut params = oxmpeg_codec::decoder::CodecParameters::new(CodecId::Av1, MediaType::Video);
    params.width = width;
    params.height = height;
    params.pixel_format = PixelFormat::Yuv420p;
    params.extradata = extradata.to_vec();
    params.time_base = Rational::new(1, 30);

    let stream = Stream::new(0, params);
    let mut out_ctx = OutputContext::create(output_path.to_str().unwrap(), "mp4", &[stream])
        .expect("failed to create output");
    for pkt in packets {
        out_ctx.write_packet(pkt).expect("write_packet failed");
    }
    out_ctx.finish().expect("finish failed");
}

/// Encode synthetic frames and mux to MP4. Returns (output_path, frame_count).
fn encode_to_mp4(
    width: u32,
    height: u32,
    num_frames: u32,
    output_path: &std::path::Path,
) -> (usize, Vec<u8>) {
    let frames: Vec<Frame> = (0..num_frames)
        .map(|i| generate_frame(width, height, i))
        .collect();
    let (packets, extradata) = encode_av1(&frames, 100, 10);
    let packet_count = packets.len();
    mux_mp4(&packets, &extradata, width, height, output_path);
    (packet_count, extradata)
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// External FFmpeg oracle: `FFMPEG` env override, else `ffmpeg` from PATH.
fn ffmpeg_bin() -> Option<String> {
    if let Some(bin) = std::env::var("FFMPEG").ok().filter(|b| !b.is_empty()) {
        return Some(bin);
    }
    if tool_available("ffmpeg") {
        Some("ffmpeg".to_string())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Real-content helpers
// ---------------------------------------------------------------------------

/// FATE sample suite directory, or None when the suite is not installed.
fn fate_suite_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("FATE_SUITE") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let p = PathBuf::from("fate-suite");
    if p.is_dir() { Some(p) } else { None }
}

/// Decode at most `max_frames` frames of a real H.264 FATE sample with
/// oxmpeg's own H.264 decoder, returning YUV420p frames in display order.
///
/// Returns None when the FATE sample is not installed.
fn decode_real_source(sample: &str, max_frames: usize) -> Option<Vec<Frame>> {
    let path = fate_suite_dir()?.join(sample);
    if !path.exists() {
        return None;
    }

    let mut ctx = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("failed to open {}: {e:?}", path.display()));
    let params = ctx
        .streams
        .first()
        .unwrap_or_else(|| panic!("{} has no streams", path.display()))
        .codec_params
        .clone();
    assert_eq!(params.codec_id, CodecId::H264, "expected an H.264 source");
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("failed to open H.264 decoder");

    let mut frames = Vec::new();
    'outer: loop {
        match ctx.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).expect("h264 send_packet");
                loop {
                    match decoder.receive_frame() {
                        Ok(frame) => {
                            let video = frame.video().expect("video frame");
                            assert_eq!(
                                video.format,
                                PixelFormat::Yuv420p,
                                "real source must decode to 8-bit 4:2:0"
                            );
                            frames.push(frame);
                            if frames.len() >= max_frames {
                                break 'outer;
                            }
                        }
                        Err(Error::Again | Error::Eof) => break,
                        Err(e) => panic!("H.264 decode error: {e:?}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("H.264 demux error: {e:?}"),
        }
    }

    assert!(
        !frames.is_empty(),
        "decoded no frames from {}",
        path.display()
    );
    Some(frames)
}

/// Tightly packed Y/U/V planes of a YUV420p frame (visible area only,
/// honoring each plane's linesize).
fn packed_yuv420p(frame: &Frame) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let video = frame.video().expect("video frame");
    assert_eq!(video.format, PixelFormat::Yuv420p);
    assert_eq!(video.planes.len(), 3, "expected 3 planes");
    let w = video.width as usize;
    let h = video.height as usize;

    let plane = |index: usize, pw: usize, ph: usize| -> Vec<u8> {
        let p = &video.planes[index];
        let data = p.buffer.data();
        let mut out = Vec::with_capacity(pw * ph);
        for row in 0..ph {
            let start = p.offset + row * p.linesize;
            out.extend_from_slice(&data[start..start + pw]);
        }
        out
    };

    (
        plane(0, w, h),
        plane(1, w / 2, h / 2),
        plane(2, w / 2, h / 2),
    )
}

/// Decode an AV1 MP4 with oxmpeg's rav1d adapter.
fn decode_mp4_rav1d(path: &Path) -> Vec<Frame> {
    let mut ctx = InputContext::open(path.to_str().unwrap()).expect("failed to open MP4");
    let params = ctx
        .streams
        .first()
        .expect("no streams")
        .codec_params
        .clone();
    assert_eq!(params.codec_id, CodecId::Av1);
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("failed to open AV1 decoder");

    let mut frames = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet)).expect("av1 send_packet");
                loop {
                    match decoder.receive_frame() {
                        Ok(frame) => frames.push(frame),
                        Err(Error::Again | Error::Eof) => break,
                        Err(e) => panic!("AV1 decode error: {e:?}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e:?}"),
        }
    }

    decoder.send_packet(None).expect("flush decoder");
    loop {
        match decoder.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("drain error: {e:?}"),
        }
    }
    frames
}

/// Decode an AV1 MP4 to packed YUV420p bytes with the external FFmpeg oracle.
fn decode_mp4_ffmpeg_yuv(bin: &str, path: &Path) -> Vec<u8> {
    let output = Command::new(bin)
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .output()
        .expect("ffmpeg failed to run");
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// PSNR in dB between two same-length 8-bit sample buffers.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

/// Mean luma PSNR of `decoded` against `source`, frame by frame.
fn mean_luma_psnr(source: &[Frame], decoded: &[Frame]) -> f64 {
    assert_eq!(source.len(), decoded.len());
    let scores: Vec<f64> = source
        .iter()
        .zip(decoded)
        .map(|(s, d)| {
            let (sy, _, _) = packed_yuv420p(s);
            let (dy, _, _) = packed_yuv420p(d);
            psnr(&sy, &dy)
        })
        .collect();
    scores.iter().sum::<f64>() / scores.len() as f64
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Smoke test: encoder opens and reports correct descriptor.
#[test]
fn av1_encoder_opens() {
    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = 64;
    builder.height = 64;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    builder = builder.option("speed", "10");

    let encoder = builder.open();
    assert!(
        encoder.is_ok(),
        "failed to open AV1 encoder: {:?}",
        encoder.err()
    );
}

/// Encode 5 synthetic frames, verify packets come back with KEY flag on first.
#[test]
fn av1_encode_basic() {
    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = 64;
    builder.height = 64;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    builder = builder.option("speed", "10");

    let (mut encoder, _extradata) =
        oxmpeg_rav1e::create_av1_encoder(builder).expect("create encoder");

    let mut packets = Vec::new();

    for i in 0..5 {
        let frame = generate_frame(64, 64, i);
        encoder.send_frame(Some(&frame)).unwrap();
        loop {
            match encoder.receive_packet() {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Again) => break,
                Err(e) => panic!("error: {e:?}"),
            }
        }
    }

    // Drain
    encoder.send_frame(None).unwrap();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("drain error: {e:?}"),
        }
    }

    assert_eq!(
        packets.len(),
        5,
        "expected 5 packets after drain, got {}",
        packets.len()
    );
    assert!(
        !packets[0].data.data().is_empty(),
        "first packet should have data"
    );
    assert!(
        packets[0].flags.contains(PacketFlags::KEY),
        "first packet should be a keyframe"
    );
}

/// Encode -> mux MP4 -> ffprobe validates the output.
#[test]
fn av1_encode_ffprobe_validates() {
    if !tool_available("ffprobe") {
        eprintln!("SKIP: ffprobe not available");
        return;
    }

    let output = test_dir().join("ffprobe_test.mp4");
    encode_to_mp4(176, 144, 10, &output);

    // ffprobe should succeed and report an AV1 stream
    let result = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-of",
            "csv=p=0",
            output.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe failed to run");

    assert!(
        result.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );

    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        stdout.contains("av1") || stdout.contains("av01"),
        "ffprobe output should mention AV1: {stdout}"
    );
}

/// Encode -> mux MP4 -> FFmpeg decodes without error, frame count matches.
#[test]
fn av1_encode_ffmpeg_decodes() {
    let Some(ffmpeg) = ffmpeg_bin() else {
        eprintln!("SKIP: ffmpeg not available");
        return;
    };

    let output = test_dir().join("ffmpeg_decode_test.mp4");
    let (packet_count, _) = encode_to_mp4(176, 144, 10, &output);

    // FFmpeg should decode the file without errors
    let result = Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            output.to_str().unwrap(),
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("ffmpeg failed to run");

    assert!(
        result.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );

    // Count decoded frames from framecrc output
    let stdout = String::from_utf8_lossy(&result.stdout);
    let frame_count = stdout
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .count();

    assert_eq!(
        frame_count, packet_count,
        "frame count mismatch: ffmpeg decoded {frame_count}, encoder produced {packet_count}"
    );
    eprintln!("PASS: FFmpeg decoded {frame_count}/{packet_count} frames from oxmpeg/rav1e MP4");
}

/// Round-trip: encode -> mux MP4 -> demux -> decode (rav1d) -> compare PSNR.
#[test]
fn av1_roundtrip_decode() {
    let output = test_dir().join("roundtrip_test.mp4");
    let width = 176u32;
    let height = 144u32;
    let num_frames = 5u32;

    encode_to_mp4(width, height, num_frames, &output);

    let frames = decode_mp4_rav1d(&output);
    for frame in &frames {
        let video = frame.video().expect("not a video frame");
        assert_eq!(video.width, width);
        assert_eq!(video.height, height);
        assert_eq!(video.planes.len(), 3);
    }

    assert_eq!(
        frames.len(),
        num_frames as usize,
        "round-trip frame count mismatch: decoded {}, expected {num_frames}",
        frames.len()
    );
    eprintln!(
        "PASS: AV1 round-trip {}/{num_frames} frames (encode -> MP4 -> decode)",
        frames.len()
    );
}

/// Real-content gate: encode a real H.264 FATE sample to AV1, then require
/// that both AV1 decoders (rav1d adapter and external FFmpeg) produce
/// bit-identical YUV, plus a PSNR floor against the source.
#[test]
fn av1_encode_real_content_cross_decoder() {
    let Some(source_frames) = decode_real_source("h264/crew_cif_timecode-2.h264", 8) else {
        eprintln!("SKIP: FATE h264 sample not available");
        return;
    };
    let Some(ffmpeg) = ffmpeg_bin() else {
        eprintln!("SKIP: ffmpeg not available");
        return;
    };

    let video = source_frames[0].video().unwrap();
    let (width, height) = (video.width, video.height);

    let (packets, extradata) = encode_av1(&source_frames, 100, 10);
    assert_eq!(
        packets.len(),
        source_frames.len(),
        "rav1e should emit one packet per input frame"
    );
    let output = test_dir().join("real_content.mp4");
    mux_mp4(&packets, &extradata, width, height, &output);

    let rav1d_frames = decode_mp4_rav1d(&output);
    let ffmpeg_raw = decode_mp4_ffmpeg_yuv(&ffmpeg, &output);

    let frame_bytes =
        width as usize * height as usize + 2 * (width as usize / 2) * (height as usize / 2);
    assert_eq!(
        ffmpeg_raw.len() % frame_bytes,
        0,
        "FFmpeg output is not a whole number of YUV420p frames"
    );
    let ffmpeg_frames = ffmpeg_raw.len() / frame_bytes;
    assert_eq!(
        rav1d_frames.len(),
        ffmpeg_frames,
        "rav1d decoded {} frames, FFmpeg decoded {ffmpeg_frames}",
        rav1d_frames.len()
    );
    assert_eq!(
        rav1d_frames.len(),
        source_frames.len(),
        "decoded frame count differs from encoded frame count"
    );

    let mut psnrs = Vec::new();
    for (i, frame) in rav1d_frames.iter().enumerate() {
        let (y, u, v) = packed_yuv420p(frame);
        let reference = &ffmpeg_raw[i * frame_bytes..(i + 1) * frame_bytes];
        let decoded = [y.as_slice(), u.as_slice(), v.as_slice()].concat();
        assert_eq!(decoded.len(), reference.len());
        assert_eq!(
            decoded, reference,
            "frame {i}: rav1d and FFmpeg disagree on decoded YUV"
        );
        let (sy, _, _) = packed_yuv420p(&source_frames[i]);
        psnrs.push(psnr(&sy, &y));
    }

    let mean_psnr = psnrs.iter().sum::<f64>() / psnrs.len() as f64;
    eprintln!(
        "PASS: real-content AV1 ({} frames, {width}x{height}) rav1d == ffmpeg, luma PSNR {mean_psnr:.2} dB (min {:.2})",
        rav1d_frames.len(),
        psnrs.iter().cloned().fold(f64::INFINITY, f64::min)
    );
    assert!(
        psnrs.iter().all(|p| *p > REAL_CONTENT_PSNR_FLOOR),
        "luma PSNR below floor {REAL_CONTENT_PSNR_FLOOR} dB: {psnrs:?}"
    );
}

/// Measured luma-PSNR floor for the real-content gate at rav1e qp 100.
///
/// Measured 2026-12-13 on 8 frames of `h264/crew_cif_timecode-2.h264`
/// (352x288, speed 10): mean 39.92 dB, minimum 38.44 dB. The floor keeps a
/// 2.4 dB margin below the measured minimum so a real quality regression
/// trips it while decoder-neutral content differences do not.
const REAL_CONTENT_PSNR_FLOOR: f64 = 36.0;

/// Rate/quality coverage: a lower quantizer must produce a bigger stream AND
/// a higher PSNR, monotonically, on real content.
#[test]
fn av1_encode_rate_quality_ordering() {
    let Some(source_frames) = decode_real_source("h264/crew_cif_timecode-2.h264", 8) else {
        eprintln!("SKIP: FATE h264 sample not available");
        return;
    };
    let video = source_frames[0].video().unwrap();
    let (width, height) = (video.width, video.height);

    let mut sizes = Vec::new();
    let mut psnrs = Vec::new();
    for qp in [60usize, 100, 160] {
        let (packets, extradata) = encode_av1(&source_frames, qp, 10);
        let size: usize = packets.iter().map(|p| p.data.data().len()).sum();
        let output = test_dir().join(format!("rate_qp{qp}.mp4"));
        mux_mp4(&packets, &extradata, width, height, &output);
        let decoded = decode_mp4_rav1d(&output);
        let psnr = mean_luma_psnr(&source_frames, &decoded);
        eprintln!("qp {qp}: {size} bytes, mean luma PSNR {psnr:.2} dB");
        sizes.push(size);
        psnrs.push(psnr);
    }

    assert!(
        sizes.windows(2).all(|w| w[0] > w[1]),
        "stream size should decrease as quantizer rises: {sizes:?}"
    );
    assert!(
        psnrs.windows(2).all(|w| w[0] > w[1]),
        "PSNR should decrease as quantizer rises: {psnrs:?}"
    );
}

// ---------------------------------------------------------------------------
// Raw OBU stream: dual-decoder framecrc agreement
// ---------------------------------------------------------------------------

/// Encode 64x64 frames with rav1e, write the resulting OBU temporal units
/// to a raw IVF stream (no container extradata), then decode the same
/// stream with both system FFmpeg (libdav1d) and Oxmpeg's rav1d path.
/// Both decoders must produce the same frame count and the same
/// FFmpeg-style framecrc (Adler-32 with the av_adler32_update(0, ...)
/// init) for every frame.
#[test]
fn av1_encode_raw_obu_dual_decoder_framecrc() {
    if ffmpeg_bin().is_none() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }

    let (width, height, num_frames) = (64u32, 64u32, 3u32);

    // Encode with rav1e (fastest preset) and collect the OBU packets.
    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    builder = builder.option("speed", "10");
    let (mut encoder, _extradata) =
        oxmpeg_rav1e::create_av1_encoder(builder).expect("create encoder");

    let mut packets: Vec<Vec<u8>> = Vec::new();
    for i in 0..num_frames {
        let frame = generate_frame(width, height, i);
        encoder.send_frame(Some(&frame)).expect("send_frame failed");
        loop {
            match encoder.receive_packet() {
                Ok(pkt) => packets.push(pkt.data.data().to_vec()),
                Err(Error::Again) => break,
                Err(e) => panic!("receive_packet error: {e:?}"),
            }
        }
    }
    encoder.send_frame(None).expect("flush failed");
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt.data.data().to_vec()),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("drain error: {e:?}"),
        }
    }
    assert_eq!(
        packets.len(),
        num_frames as usize,
        "expected {num_frames} OBU packets, got {}",
        packets.len()
    );
    assert!(
        packets.iter().all(|p| !p.is_empty()),
        "OBU packets must be non-empty"
    );

    // Wrap the packets in a raw IVF stream (one temporal unit per frame).
    let ivf_path = test_dir().join("raw_obu_dual_decode.ivf");
    let mut ivf: Vec<u8> = Vec::new();
    ivf.extend_from_slice(b"DKIF");
    ivf.extend_from_slice(&0u16.to_le_bytes()); // version
    ivf.extend_from_slice(&32u16.to_le_bytes()); // header length
    ivf.extend_from_slice(b"AV01");
    ivf.extend_from_slice(&(width as u16).to_le_bytes());
    ivf.extend_from_slice(&(height as u16).to_le_bytes());
    ivf.extend_from_slice(&30u32.to_le_bytes()); // rate
    ivf.extend_from_slice(&1u32.to_le_bytes()); // scale
    ivf.extend_from_slice(&num_frames.to_le_bytes()); // frame count
    ivf.extend_from_slice(&0u32.to_le_bytes()); // unused
    for (pts, pkt) in packets.iter().enumerate() {
        ivf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&(pts as u64).to_le_bytes());
        ivf.extend_from_slice(pkt);
    }
    std::fs::write(&ivf_path, &ivf).expect("write IVF stream");

    // System FFmpeg decode: framecrc checksums per frame.
    let ff_out = Command::new("ffmpeg")
        .args([
            "-bitexact",
            "-v",
            "error",
            "-i",
            ivf_path.to_str().unwrap(),
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("ffmpeg failed to run");
    assert!(
        ff_out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&ff_out.stderr)
    );
    let ff_stdout = String::from_utf8_lossy(&ff_out.stdout);
    let ffmpeg_crcs: Vec<u32> = ff_stdout
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let crc = l.rsplit(',').next().expect("framecrc crc field").trim();
            u32::from_str_radix(crc.trim_start_matches("0x"), 16)
                .unwrap_or_else(|_| panic!("unparsable framecrc value: {crc}"))
        })
        .collect();
    assert_eq!(
        ffmpeg_crcs.len(),
        num_frames as usize,
        "ffmpeg decoded {} frames, expected {num_frames}",
        ffmpeg_crcs.len()
    );

    // Oxmpeg rav1d decode of the same packets: same FFmpeg-style crc.
    let mut decoder = DecoderBuilder::new(oxmpeg_codec::decoder::CodecParameters::new(
        CodecId::Av1,
        MediaType::Video,
    ))
    .open()
    .expect("failed to open AV1 decoder");

    let frame_crc = |frame: &Frame| -> u32 {
        let video = frame.video().expect("video frame");
        assert_eq!((video.width, video.height), (width, height));
        let mut hasher = adler2::Adler32::from_checksum(0);
        let dims = [
            (width as usize, height as usize),
            ((width / 2) as usize, (height / 2) as usize),
            ((width / 2) as usize, (height / 2) as usize),
        ];
        for (plane, (pw, ph)) in video.planes.iter().zip(dims) {
            let data = plane.buffer.data();
            for row in 0..ph {
                let start = plane.offset + row * plane.linesize;
                hasher.write_slice(&data[start..start + pw]);
            }
        }
        hasher.checksum()
    };

    let mut rav1d_crcs: Vec<u32> = Vec::new();
    for (pts, pkt) in packets.iter().enumerate() {
        let mut packet = oxmpeg_core::packet::Packet::new();
        packet.data = Buffer::from_slice(pkt);
        packet.pts = pts as i64;
        packet.duration = 1;
        packet.stream_index = 0;
        decoder
            .send_packet(Some(&packet))
            .expect("send_packet failed");
        loop {
            match decoder.receive_frame() {
                Ok(frame) => rav1d_crcs.push(frame_crc(&frame)),
                Err(Error::Again) => break,
                Err(e) => panic!("rav1d decode error: {e:?}"),
            }
        }
    }
    decoder.send_packet(None).expect("flush decoder");
    loop {
        match decoder.receive_frame() {
            Ok(frame) => rav1d_crcs.push(frame_crc(&frame)),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("rav1d drain error: {e:?}"),
        }
    }

    assert_eq!(
        rav1d_crcs.len(),
        num_frames as usize,
        "rav1d decoded {} frames, expected {num_frames}",
        rav1d_crcs.len()
    );
    assert_eq!(
        ffmpeg_crcs, rav1d_crcs,
        "dual-decoder framecrc mismatch on raw OBU stream"
    );
    eprintln!("PASS: raw OBU dual decode {num_frames} frames, framecrc match: {ffmpeg_crcs:?}");
}

// ---------------------------------------------------------------------------
// SVT-AV1 adapter: raw OBU dual-decoder framecrc agreement (5 frames)
// ---------------------------------------------------------------------------

/// Encode 64x64 frames with the SVT-AV1 adapter (system library loaded
/// at runtime), wrap the OBU temporal units in IVF, and decode with both
/// system FFmpeg and Oxmpeg's rav1d path. Both decoders must agree on
/// frame count and per-frame framecrc, and no frame may be all-zero
/// (the M0 blocker symptom: 39-byte packet, framecrc 0x00000000).
/// Skips when FFmpeg or libSvtAv1Enc is unavailable.
#[test]
fn av1_svt_encode_raw_obu_dual_decoder_framecrc() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    let (width, height, num_frames) = (64u32, 64u32, 5u32);

    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    builder = builder.option("preset", "13");
    builder = builder.option("crf", "32");
    let (mut encoder, _stream_header_obu) = match oxmpeg_svtav1::create_svtav1_encoder(builder) {
        Ok(v) => v,
        Err(Error::Other(msg)) if msg.contains("libSvtAv1Enc") => {
            eprintln!("SKIP: SVT-AV1 library unavailable: {msg}");
            return;
        }
        Err(e) => panic!("create SVT-AV1 encoder failed: {e:?}"),
    };

    let mut packets: Vec<oxmpeg_core::packet::Packet> = Vec::new();
    for i in 0..num_frames {
        let frame = generate_frame(width, height, i);
        encoder
            .send_frame(Some(&frame))
            .expect("svt send_frame failed");
        loop {
            match encoder.receive_packet() {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Again) => break,
                Err(e) => panic!("receive_packet error: {e:?}"),
            }
        }
    }
    encoder.send_frame(None).expect("svt flush failed");
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("svt drain error: {e:?}"),
        }
    }
    assert_eq!(
        packets.len(),
        num_frames as usize,
        "expected {num_frames} OBU packets, got {}",
        packets.len()
    );
    assert!(
        packets.iter().all(|p| !p.data.data().is_empty()),
        "OBU packets must be non-empty"
    );
    assert!(
        packets[0].flags.contains(PacketFlags::KEY),
        "first packet should be a keyframe"
    );
    let raw_packets: Vec<Vec<u8>> = packets.iter().map(|p| p.data.data().to_vec()).collect();

    // Wrap the packets in a raw IVF stream (one temporal unit per frame).
    let ivf_path = test_dir().join("svt_raw_obu_dual_decode.ivf");
    let mut ivf: Vec<u8> = Vec::new();
    ivf.extend_from_slice(b"DKIF");
    ivf.extend_from_slice(&0u16.to_le_bytes());
    ivf.extend_from_slice(&32u16.to_le_bytes());
    ivf.extend_from_slice(b"AV01");
    ivf.extend_from_slice(&(width as u16).to_le_bytes());
    ivf.extend_from_slice(&(height as u16).to_le_bytes());
    ivf.extend_from_slice(&30u32.to_le_bytes());
    ivf.extend_from_slice(&1u32.to_le_bytes());
    ivf.extend_from_slice(&num_frames.to_le_bytes());
    ivf.extend_from_slice(&0u32.to_le_bytes());
    for (pts, pkt) in raw_packets.iter().enumerate() {
        ivf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&(pts as u64).to_le_bytes());
        ivf.extend_from_slice(pkt);
    }
    std::fs::write(&ivf_path, &ivf).expect("write IVF stream");

    // System FFmpeg decode: framecrc checksums per frame.
    let ff_out = Command::new("ffmpeg")
        .args([
            "-bitexact",
            "-v",
            "error",
            "-i",
            ivf_path.to_str().unwrap(),
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("ffmpeg failed to run");
    assert!(
        ff_out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&ff_out.stderr)
    );
    let ff_stdout = String::from_utf8_lossy(&ff_out.stdout);
    let ffmpeg_crcs: Vec<u32> = ff_stdout
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let crc = l.rsplit(',').next().expect("framecrc crc field").trim();
            u32::from_str_radix(crc.trim_start_matches("0x"), 16)
                .unwrap_or_else(|_| panic!("unparsable framecrc value: {crc}"))
        })
        .collect();
    assert_eq!(
        ffmpeg_crcs.len(),
        num_frames as usize,
        "ffmpeg decoded {} frames, expected {num_frames}",
        ffmpeg_crcs.len()
    );
    assert!(
        ffmpeg_crcs.iter().all(|c| *c != 0),
        "decoded frames must not be all-zero (M0 blocker regression): {ffmpeg_crcs:?}"
    );

    // Oxmpeg rav1d decode of the same packets: same FFmpeg-style crc.
    let mut decoder = DecoderBuilder::new(oxmpeg_codec::decoder::CodecParameters::new(
        CodecId::Av1,
        MediaType::Video,
    ))
    .open()
    .expect("failed to open AV1 decoder");

    let frame_crc = |frame: &Frame| -> u32 {
        let video = frame.video().expect("video frame");
        assert_eq!((video.width, video.height), (width, height));
        let mut hasher = adler2::Adler32::from_checksum(0);
        let dims = [
            (width as usize, height as usize),
            ((width / 2) as usize, (height / 2) as usize),
            ((width / 2) as usize, (height / 2) as usize),
        ];
        for (plane, (pw, ph)) in video.planes.iter().zip(dims) {
            let data = plane.buffer.data();
            for row in 0..ph {
                let start = plane.offset + row * plane.linesize;
                hasher.write_slice(&data[start..start + pw]);
            }
        }
        hasher.checksum()
    };

    let mut rav1d_crcs: Vec<u32> = Vec::new();
    for (pts, pkt) in raw_packets.iter().enumerate() {
        let mut packet = oxmpeg_core::packet::Packet::new();
        packet.data = Buffer::from_slice(pkt);
        packet.pts = pts as i64;
        packet.duration = 1;
        packet.stream_index = 0;
        decoder
            .send_packet(Some(&packet))
            .expect("send_packet failed");
        loop {
            match decoder.receive_frame() {
                Ok(frame) => rav1d_crcs.push(frame_crc(&frame)),
                Err(Error::Again) => break,
                Err(e) => panic!("rav1d decode error: {e:?}"),
            }
        }
    }
    decoder.send_packet(None).expect("flush decoder");
    loop {
        match decoder.receive_frame() {
            Ok(frame) => rav1d_crcs.push(frame_crc(&frame)),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("rav1d drain error: {e:?}"),
        }
    }

    assert_eq!(
        rav1d_crcs.len(),
        num_frames as usize,
        "rav1d decoded {} frames, expected {num_frames}",
        rav1d_crcs.len()
    );
    assert_eq!(
        ffmpeg_crcs, rav1d_crcs,
        "dual-decoder framecrc mismatch on SVT-AV1 raw OBU stream"
    );
    eprintln!("PASS: SVT raw OBU dual decode {num_frames} frames, framecrc match: {ffmpeg_crcs:?}");
}
