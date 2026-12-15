//! Decode stills encoded by FFmpeg's mjpeg encoder and compare against
//! the CRCs reported by FFmpeg `-bitexact -f framecrc` for the same
//! files (recorded 2026-12-14 with Lavf63.16.100, system ffmpeg).

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_mjpeg::MjpegDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;

/// FFmpeg av_adler32_update with initial value 0 (s1 = 0, s2 = 0).
fn adler32_ffmpeg(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 0;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn decode_asset(name: &str) -> (u32, u32, PixelFormat, u32, usize) {
    let path = format!("{}/tests/assets/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).unwrap();
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    let mut decoder = MjpegDecoder::new(&params).unwrap();
    decoder
        .send_packet(Some(&Packet::from_slice(&bytes)))
        .unwrap();
    let frame = decoder.receive_frame().unwrap();
    let FrameData::Video(video) = &frame.data else {
        panic!("expected video frame");
    };
    let mut raw = Vec::new();
    for plane in &video.planes {
        raw.extend_from_slice(plane.buffer.data());
    }
    (
        video.width,
        video.height,
        video.format,
        adler32_ffmpeg(&raw),
        raw.len(),
    )
}

#[test]
fn still444_matches_ffmpeg_framecrc() {
    let (w, h, fmt, crc, size) = decode_asset("still444.jpg");
    assert_eq!((w, h), (32, 24));
    assert_eq!(fmt, PixelFormat::Yuvj444p);
    assert_eq!(size, 2304);
    assert_eq!(crc, 0xa391_8830);
}

#[test]
fn still420_matches_ffmpeg_framecrc() {
    let (w, h, fmt, crc, size) = decode_asset("still420.jpg");
    assert_eq!((w, h), (32, 24));
    assert_eq!(fmt, PixelFormat::Yuvj420p);
    assert_eq!(size, 1152);
    assert_eq!(crc, 0x0a97_8fa2);
}

#[test]
fn still422odd_matches_ffmpeg_framecrc() {
    let (w, h, fmt, crc, size) = decode_asset("still422odd.jpg");
    assert_eq!((w, h), (33, 25));
    assert_eq!(fmt, PixelFormat::Yuvj422p);
    assert_eq!(size, 1675);
    assert_eq!(crc, 0xb189_6744);
}
