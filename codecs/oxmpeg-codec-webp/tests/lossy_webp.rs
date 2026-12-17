//! Cross-decoder gate for lossy WebP encoding: the `VP8 ` chunk produced
//! by the WebP encoder decodes with oxmpeg's WebP decoder to exactly the
//! YUV frame FFmpeg's WebP/VP8 decoder produces, both as rawvideo bytes
//! and as the framecrc Adler-32.

use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_webp::{WebpDecoder, WebpEncoder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

/// FFmpeg's framecrc checksum: Adler-32 with the non-standard zero seed.
fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (0u32, 0u32);
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn gradient_frame() -> Frame {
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
    frame
}

/// Concatenate the visible Y, U and V samples, the layout framecrc hashes.
fn packed_yuv(frame: &Frame) -> Vec<u8> {
    let video = frame.video().expect("video frame");
    let (w, h) = (video.width as usize, video.height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
    for (index, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
        let plane = &video.planes[index];
        for row in 0..ph {
            let start = plane.offset + row * plane.linesize;
            out.extend_from_slice(&plane.buffer.data()[start..start + pw]);
        }
    }
    out
}

fn encode_lossy() -> Vec<u8> {
    let mut builder = EncoderBuilder::new(CodecId::Webp, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Argb;
    builder.options.set("lossless", "0");
    let mut encoder = WebpEncoder::new(&builder).expect("webp encoder");
    encoder.send_frame(Some(&gradient_frame())).unwrap();
    encoder.send_frame(None).unwrap();
    let packet = encoder.receive_packet().unwrap();
    let inner = packet.data.data();
    assert_eq!(&inner[0..4], b"VP8 ", "lossy mode must write a VP8 chunk");

    let mut file = Vec::with_capacity(inner.len() + 12);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&((inner.len() + 4) as u32).to_le_bytes());
    file.extend_from_slice(b"WEBP");
    file.extend_from_slice(inner);
    file
}

#[test]
fn lossy_webp_matches_ffmpeg_bit_exactly() {
    let file = encode_lossy();

    // oxmpeg's WebP decoder ...
    let mut decoder =
        WebpDecoder::new(CodecParameters::new(CodecId::Webp, MediaType::Video)).unwrap();
    let mut packet = Packet::from_slice(&file);
    packet.pts = 0;
    decoder.send_packet(Some(&packet)).unwrap();
    decoder.send_packet(None).unwrap();
    let frame = decoder.receive_frame().unwrap();
    assert_eq!(frame.video().unwrap().format, PixelFormat::Yuv420p);
    assert_eq!(
        (frame.video().unwrap().width, frame.video().unwrap().height),
        (WIDTH, HEIGHT)
    );
    let ours = packed_yuv(&frame);

    // ... versus FFmpeg's WebP/VP8 decoder.
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("Skipping FFmpeg comparison: ffmpeg not available");
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-webp-lossy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("lossy.webp");
    std::fs::write(&path, &file).unwrap();

    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        raw.status.success(),
        "ffmpeg rawvideo failed: {}",
        String::from_utf8_lossy(&raw.stderr)
    );
    assert_eq!(raw.stdout, ours, "decoded YUV differs from FFmpeg");

    let crc = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "framecrc", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        crc.status.success(),
        "ffmpeg framecrc failed: {}",
        String::from_utf8_lossy(&crc.stderr)
    );
    let text = String::from_utf8(crc.stdout).unwrap();
    let line = text
        .lines()
        .find(|line| line.contains("0x"))
        .unwrap_or_else(|| panic!("no framecrc line in {text:?}"));
    let expected = u32::from_str_radix(line.rsplit("0x").next().unwrap().trim(), 16).unwrap();
    assert_eq!(expected, adler32(&ours), "framecrc checksum differs");

    std::fs::remove_dir_all(&dir).unwrap();
}
