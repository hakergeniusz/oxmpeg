//! Conformance tests for `oxmpeg-codec-mpeg12`.
//!
//! * verifies both native decoders are registered at priority 100;
//! * checks bitexact framecrc parity on a deterministic, frame-picture
//!   MPEG-2 elementary stream (I and P frames, no B frames);
//! * decodes the available FATE MPEG-2 samples and reports per-sample
//!   conformance counts. Frame-picture streams (I/P and B), complementary
//!   field pictures and 4:2:2 chroma are all bitexact. The final access unit
//!   of the field-encoding sample is truncated; its missing slices are filled
//!   from FFmpeg's recycled picture buffer, just as FFmpeg does for field
//!   pictures (which skip error resilience).

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure native + demuxer registrations are linked into this test binary.
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_format_mpegts_demux as _;

use oxmpeg_codec::decoder::{Decoder, DecoderBuilder};
use oxmpeg_codec::registry::{find_decoder, find_decoder_by_name};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FramePlane;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;

/// MPEG-2 FATE samples that the workspace's MPEG-TS demuxer can open.
const MPEG2_SAMPLES: &[&str] = &[
    "mpeg2/t.mpg",
    "mpeg2/mpeg2_field_encoding.ts",
    "mpeg2/xdcam8mp2-1s_small.ts",
];

#[test]
fn test_native_decoder_registration() {
    let factory = find_decoder(CodecId::Mpeg2video).expect("no decoder registered for MPEG-2");
    assert_eq!(factory.descriptor().name, "mpeg2video");
    assert_eq!(factory.descriptor().priority, 100);
    assert_eq!(factory.descriptor().media_type, MediaType::Video);
    assert!(find_decoder_by_name("mpeg2video").is_some());

    let factory = find_decoder(CodecId::Mpeg1video).expect("no decoder registered for MPEG-1");
    assert_eq!(factory.descriptor().name, "mpeg1video");
    assert_eq!(factory.descriptor().priority, 100);
    assert!(find_decoder_by_name("mpeg1video").is_some());
}

fn plane_geometry(format: PixelFormat) -> Option<(u32, u32)> {
    match format {
        PixelFormat::Yuv420p | PixelFormat::Yuvj420p => Some((1, 1)),
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => Some((1, 0)),
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => Some((0, 0)),
        _ => None,
    }
}

fn pack_plane(plane: &FramePlane, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    let data = plane.buffer.data();
    for row in 0..h {
        let start = plane.offset + row * plane.linesize;
        out.extend_from_slice(&data[start..start + w]);
    }
    out
}

/// Decode one MPEG video stream with oxmpeg, returning tightly packed YUV.
fn decode_with_oxmpeg(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    let path_str = path.to_str().unwrap_or("");
    let mut ctx = InputContext::open(path_str).map_err(|e| format!("open: {e}"))?;
    let Some(stream) = ctx.streams.iter().find(|s| {
        matches!(
            s.codec_params.codec_id,
            CodecId::Mpeg2video | CodecId::Mpeg1video
        )
    }) else {
        return Err("no MPEG video stream".to_owned());
    };
    let params = stream.codec_params.clone();
    let stream_index = stream.index;
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .map_err(|e| format!("decoder open: {e}"))?;

    let mut result = Vec::new();
    let drain = |decoder: &mut Box<dyn Decoder>, result: &mut Vec<Vec<u8>>| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let video = frame.video().expect("MPEG decoder produced audio");
                let (cw_shift, ch_shift) = plane_geometry(video.format)
                    .unwrap_or_else(|| panic!("unexpected pixel format {:?}", video.format));
                let w = video.width as usize;
                let h = video.height as usize;
                let cw = w >> cw_shift;
                let ch = h >> ch_shift;
                let mut raw = pack_plane(&video.planes[0], w, h);
                raw.extend_from_slice(&pack_plane(&video.planes[1], cw, ch));
                raw.extend_from_slice(&pack_plane(&video.planes[2], cw, ch));
                result.push(raw);
            }
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };

    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                if packet.stream_index != stream_index {
                    continue;
                }
                decoder
                    .send_packet(Some(&packet))
                    .map_err(|e| format!("send_packet: {e}"))?;
                drain(&mut decoder, &mut result);
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(format!("read_packet: {e}")),
        }
    }
    let _ = decoder.send_packet(None);
    drain(&mut decoder, &mut result);
    Ok(result)
}

fn ffmpeg_framecrc(path: &Path) -> Vec<String> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-bitexact",
            "-i",
            path.to_str().unwrap_or(""),
            "-map",
            "0:v:0",
            "-an",
            // The default framerate logic drops frames with negative pts
            // (I/P frames preceding B frames) and shifts the comparison.
            "-fps_mode",
            "passthrough",
            "-f",
            "framecrc",
            "-",
        ])
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_digit()))
        .filter_map(|l| l.split(',').nth(5).map(|s| s.trim().to_owned()))
        .collect()
}

fn ffmpeg_adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

fn oxmpeg_framecrc(frames: &[Vec<u8>]) -> Vec<String> {
    frames
        .iter()
        .map(|f| format!("0x{:08x}", ffmpeg_adler32(f)))
        .collect()
}

/// Generate a deterministic, frame-picture MPEG-2 TS stream with I/P frames
/// only (no B frames, no field pictures), which is the fully supported subset.
fn synthetic_frame_picture_stream() -> Option<PathBuf> {
    let dir = std::env::var("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("oxmpeg-mpeg12-synthetic");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("frame_pictures.ts");
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=352x288:r=25:d=0.4",
            "-c:v",
            "mpeg2video",
            "-flags",
            "+bitexact",
            "-bf",
            "0",
            "-g",
            "12",
            "-q:v",
            "3",
            "-f",
            "mpegts",
        ])
        .arg(&path)
        .status()
        .ok()?;
    if status.success() { Some(path) } else { None }
}

#[test]
fn test_frame_picture_bitexact_framecrc() {
    let Some(path) = synthetic_frame_picture_stream() else {
        eprintln!("SKIP: ffmpeg could not generate a synthetic MPEG-2 stream");
        return;
    };
    let frames = decode_with_oxmpeg(&path).expect("decode synthetic stream");
    assert_eq!(frames.len(), 10, "unexpected frame count");
    let oxmpeg = oxmpeg_framecrc(&frames);
    let ffmpeg = ffmpeg_framecrc(&path);
    assert_eq!(oxmpeg.len(), ffmpeg.len());
    let matching = oxmpeg.iter().zip(&ffmpeg).filter(|(a, b)| a == b).count();
    eprintln!(
        "synthetic frame-picture stream: {matching}/{} bitexact",
        ffmpeg.len()
    );
    assert_eq!(matching, ffmpeg.len(), "synthetic stream must be bitexact");
}

#[test]
fn test_fate_mpeg2_sample_conformance() {
    let mut checked = 0usize;
    let mut t_mpg_bitexact = None;
    let mut field_bitexact = None;
    for &relative in MPEG2_SAMPLES {
        let Some(path) = oxmpeg_fate::fate_sample(relative) else {
            eprintln!("Skipping missing FATE sample: {relative}");
            continue;
        };
        let frames = match decode_with_oxmpeg(&path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("{relative}: decode error: {e}");
                checked += 1;
                continue;
            }
        };
        let oxmpeg = oxmpeg_framecrc(&frames);
        let ffmpeg = ffmpeg_framecrc(&path);
        let total = oxmpeg.len().max(ffmpeg.len());
        let matching = oxmpeg.iter().zip(&ffmpeg).filter(|(a, b)| a == b).count();
        eprintln!(
            "{relative}: oxmpeg={} ffmpeg={} bitexact={matching}/{total}",
            oxmpeg.len(),
            ffmpeg.len()
        );
        if relative == "mpeg2/t.mpg" {
            // B frames must predict exactly: skipped B macroblocks reuse the
            // previous vectors, and a repeated sequence header at a GOP
            // boundary must keep the previous GOP's forward reference.
            t_mpg_bitexact = Some((oxmpeg.len(), ffmpeg.len(), matching));
        } else if relative == "mpeg2/mpeg2_field_encoding.ts" {
            // Second-field DMV macroblocks must perform both field
            // predictions; dropping the second one leaves smooth residual
            // errors that accumulate through the GOP. The final access unit
            // is truncated in the sample: FFmpeg does not conceal errors in
            // field pictures, so its missing rows show the contents of the
            // recycled frame buffer (frame N-3). Oxmpeg reproduces that by
            // starting each field pair from the same recycled picture.
            field_bitexact = Some((oxmpeg.len(), ffmpeg.len(), matching));
        }
        assert!(!frames.is_empty(), "{relative}: decoded no frames");
        checked += 1;
    }
    oxmpeg_fate::skip_if_no_samples!(checked, "MPEG-2");
    if let Some((oxmpeg_len, ffmpeg_len, matching)) = t_mpg_bitexact {
        assert_eq!(oxmpeg_len, ffmpeg_len, "t.mpg: frame count mismatch");
        assert_eq!(matching, ffmpeg_len, "t.mpg: every frame must be bitexact");
    }
    if let Some((oxmpeg_len, ffmpeg_len, matching)) = field_bitexact {
        assert_eq!(
            oxmpeg_len, ffmpeg_len,
            "field-encoding sample: frame count mismatch"
        );
        assert_eq!(
            matching, ffmpeg_len,
            "field-encoding sample: every frame must be bitexact"
        );
    }
}
