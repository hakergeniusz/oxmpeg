//! Cross-decoder coverage for the `ALPH` alpha plane: raw (compression
//! method 0) and VP8L-compressed (method 1) alpha with every filtering
//! method, checked against FFmpeg's WebP decoder.
//!
//! The VP8L alpha stream is a headerless image stream of the frame's
//! implicit dimensions with its own transform set; it is built here with
//! oxmpeg's lossless encoder, so the decoder's handling of the alpha
//! stream's own predictor/palette transforms is exercised too.

use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_webp::WebpDecoder;
use oxmpeg_codec_webp::encoder::{WebpEncoder, encode_lossless};
use oxmpeg_codec_webp::vp8l::apply_alpha_filter;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;

const WIDTH: u32 = 37;
const HEIGHT: u32 = 23;

/// Alpha values with a smooth gradient (predictor-friendly) and a few
/// flat runs (palette-friendly).
fn alpha_plane() -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .map(|i| {
            let (x, y) = (i % WIDTH, i / WIDTH);
            ((x * 7 + y * 11) % 256) as u8
        })
        .collect()
}

/// Encoder side of the `ALPH` filter: each value becomes
/// `original - predictor(original neighbours)`, the inverse of the
/// decoder's raster-order reconstruction. The first row is horizontal,
/// the first column vertical, the rest use the chunk's filter method.
fn forward_alpha_filter(alpha: &[u8], width: usize, height: usize, filter: u8) -> Vec<u8> {
    if filter == 0 {
        return alpha.to_vec();
    }
    let mut out = alpha.to_vec();
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let idx = y * width + x;
            let predictor = if x == 0 && y == 0 {
                0
            } else if x == 0 {
                alpha[idx - width]
            } else if y == 0 {
                alpha[idx - 1]
            } else {
                match filter {
                    1 => alpha[idx - 1],
                    2 => alpha[idx - width],
                    _ => (i32::from(alpha[idx - 1]) + i32::from(alpha[idx - width])
                        - i32::from(alpha[idx - width - 1]))
                    .clamp(0, 255) as u8,
                }
            };
            out[idx] = alpha[idx].wrapping_sub(predictor);
        }
    }
    out
}

#[test]
fn alpha_filter_inverts_all_methods() {
    let alpha = alpha_plane();
    for (w, h) in [(WIDTH as usize, HEIGHT as usize), (1, 9), (9, 1), (1, 1)] {
        let plane: Vec<u8> = alpha.iter().copied().take(w * h).collect();
        for filter in 0..=3 {
            let filtered = forward_alpha_filter(&plane, w, h, filter);
            let mut decoded = filtered.clone();
            apply_alpha_filter(&mut decoded, w, h, filter);
            assert_eq!(decoded, plane, "{w}x{h} filter {filter}");
        }
    }
}

/// An opaque frame through the lossy encoder, returning its `VP8 `
/// RIFF chunk (fourcc, size, payload, padding).
fn vp8_chunk() -> Vec<u8> {
    let mut data = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            data.extend_from_slice(&[255, (x * 4) as u8, (y * 5) as u8, ((x + y) * 2) as u8]);
        }
    }
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Argb);
    if let FrameData::Video(video) = &mut frame.data {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: WIDTH as usize * 4,
        });
    }
    let mut builder = EncoderBuilder::new(CodecId::Webp, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Argb;
    builder.options.set("lossless", "0");
    let mut encoder = WebpEncoder::new(&builder).expect("webp encoder");
    encoder.send_frame(Some(&frame)).unwrap();
    encoder.send_frame(None).unwrap();
    let packet = encoder.receive_packet().unwrap();
    let chunk = packet.data.data();
    assert_eq!(&chunk[0..4], b"VP8 ", "lossy mode must write a VP8 chunk");
    chunk.to_vec()
}

fn push_chunk(body: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
    body.extend_from_slice(fourcc);
    body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    body.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        body.push(0);
    }
}

/// A still WebP with a `VP8X` alpha flag, the given `ALPH` header byte and
/// alpha bitstream, and a lossy `VP8 ` colour chunk.
fn webp_with_alpha(header: u8, alpha_bitstream: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut vp8x = vec![0x10u8, 0, 0, 0];
    vp8x.extend_from_slice(&(WIDTH - 1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&(HEIGHT - 1).to_le_bytes()[..3]);
    push_chunk(&mut body, b"VP8X", &vp8x);
    let mut alph = vec![header];
    alph.extend_from_slice(alpha_bitstream);
    push_chunk(&mut body, b"ALPH", &alph);
    body.extend_from_slice(&vp8_chunk());

    let mut file = Vec::new();
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    file.extend_from_slice(b"WEBP");
    file.extend_from_slice(&body);
    file
}

/// Decode a file with oxmpeg and return the tightly packed alpha plane.
fn decode_alpha(file: &[u8]) -> Vec<u8> {
    let mut decoder =
        WebpDecoder::new(CodecParameters::new(CodecId::Webp, MediaType::Video)).unwrap();
    let mut packet = Packet::from_slice(file);
    packet.pts = 0;
    decoder.send_packet(Some(&packet)).unwrap();
    decoder.send_packet(None).unwrap();
    let frame = decoder.receive_frame().unwrap();
    let video = frame.video().expect("video frame");
    assert_eq!(video.format, PixelFormat::Yuva420p);
    let plane = &video.planes[3];
    let bytes = plane.buffer.data();
    let mut out = Vec::with_capacity(WIDTH as usize * HEIGHT as usize);
    for row in 0..HEIGHT as usize {
        let start = plane.offset + row * plane.linesize;
        out.extend_from_slice(&bytes[start..start + WIDTH as usize]);
    }
    out
}

/// FFmpeg's alpha plane for the same file, or `None` when FFmpeg is not
/// installed.
fn ffmpeg_alpha(file: &[u8]) -> Option<Vec<u8>> {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-webp-alpha-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("alpha.webp");
    std::fs::write(&path, file).unwrap();
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-pix_fmt", "yuva420p", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffmpeg failed to decode crafted WebP"
    );
    let alpha_len = WIDTH as usize * HEIGHT as usize;
    Some(output.stdout[output.stdout.len() - alpha_len..].to_vec())
}

#[test]
fn alph_methods_and_filters_match_ffmpeg() {
    let alpha = alpha_plane();
    let mut saw_transform = false;
    for filter in 0..=3 {
        let filtered = forward_alpha_filter(&alpha, WIDTH as usize, HEIGHT as usize, filter);

        // Method 0: raw alpha bitstream.
        let raw_file = webp_with_alpha(filter << 2, &filtered);
        assert_eq!(decode_alpha(&raw_file), alpha, "raw ALPH filter {filter}");
        if let Some(reference) = ffmpeg_alpha(&raw_file) {
            assert_eq!(reference, alpha, "ffmpeg raw ALPH filter {filter}");
        }

        // Method 1: the filtered plane as a headerless VP8L stream, green
        // channel carrying the alpha values, with the encoder's own
        // transforms chosen per stream.
        let argb: Vec<u8> = filtered
            .iter()
            .flat_map(|&a| [255u8, a.wrapping_mul(3), a, a.wrapping_mul(5)])
            .collect();
        let vp8l = encode_lossless(&argb, WIDTH, HEIGHT).unwrap();
        // 8-bit signature + 14+14 bit dimensions + alpha flag + version.
        let body = &vp8l[5..];
        // First bit: transform present. Keep at least one alpha stream with
        // its own transform set so that path is covered, not just raw VP8L.
        saw_transform |= body[0] & 1 == 1;
        let lossless_file = webp_with_alpha((filter << 2) | 1, body);
        assert_eq!(
            decode_alpha(&lossless_file),
            alpha,
            "VP8L ALPH filter {filter}"
        );
        if let Some(reference) = ffmpeg_alpha(&lossless_file) {
            assert_eq!(reference, alpha, "ffmpeg VP8L ALPH filter {filter}");
        }
    }
    assert!(
        saw_transform,
        "expected the VP8L alpha stream to use its own transforms"
    );
}
