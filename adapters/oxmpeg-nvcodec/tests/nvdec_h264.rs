//! End-to-end NVDEC H.264 decode test.
//!
//! Requires the `nvdec` feature and an NVIDIA GPU with its driver installed.
//! Without a GPU the test prints that it is skipping and passes: it must never
//! fail on machines that cannot run it.

#![cfg(feature = "nvdec")]

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::registry::find_decoder_by_name;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

/// 64x64, 3 frames, H.264 baseline, Annex B. Generated with:
///
/// ```sh
/// ffmpeg -f lavfi -i testsrc2=size=64x64:rate=25 -frames:v 3 \
///     -c:v libx264 -profile:v baseline -pix_fmt yuv420p \
///     -x264-params keyint=1 -f h264 tiny.h264
/// ```
const TINY_H264: &[u8] = include_bytes!("data/tiny.h264");

const FRAME_COUNT: usize = 3;

/// Returns `false` (and says so) when NVDEC cannot run on this machine.
fn nvdec_available() -> bool {
    if oxmpeg_nvcodec::probe().is_none() {
        eprintln!("skipping h264_nvdec test: no NVIDIA GPU or driver available");
        return false;
    }
    true
}

fn open_decoder() -> Box<dyn Decoder> {
    let factory = find_decoder_by_name("h264_nvdec").expect("h264_nvdec factory registered");
    let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
    params.width = 64;
    params.height = 64;
    params.pixel_format = PixelFormat::Yuv420p;
    params.time_base = Rational::new(1, 25);
    factory.create(params).expect("open NVDEC H.264 decoder")
}

fn decode_packet(decoder: &mut dyn Decoder, pts: i64) -> Vec<Frame> {
    let mut packet = Packet::from_slice(TINY_H264);
    packet.pts = pts;
    decoder.send_packet(Some(&packet)).expect("send packet");
    decoder.send_packet(None).expect("send end of stream");

    let mut frames = Vec::new();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Eof) => break,
            Err(Error::Again) => panic!("parser returned no frame after end of stream"),
            Err(err) => panic!("decode failed: {err}"),
        }
    }
    frames
}

#[test]
fn decodes_h264_to_yuv420p_planes() {
    if !nvdec_available() {
        return;
    }

    let mut decoder = open_decoder();
    let frames = decode_packet(&mut *decoder, 7);
    assert_eq!(frames.len(), FRAME_COUNT);

    // The parser derives per-frame timestamps at the coded frame rate
    // (25 fps) from the first packet timestamp: 7, 8, 9 in 1/25 s units.
    let timestamps: Vec<i64> = frames.iter().map(|frame| frame.pts).collect();
    assert_eq!(timestamps, [7, 8, 9]);
    for frame in &frames {
        let video = frame.video().expect("video frame");
        assert_eq!((video.width, video.height), (64, 64));
        assert_eq!(video.format, PixelFormat::Yuv420p);
        assert_eq!(video.planes.len(), 3);

        let expected_sizes = [64 * 64, 32 * 32, 32 * 32];
        for (plane, expected) in video.planes.iter().zip(expected_sizes) {
            assert_eq!(plane.buffer.size(), expected);
            assert!(plane.linesize >= 32);
        }

        // The test pattern is not a flat color, so at least the luma plane
        // must contain more than one value.
        let luma = video.planes[0].buffer.data();
        let first = luma[0];
        assert!(
            luma.iter().any(|&sample| sample != first),
            "luma plane should not be flat"
        );
    }

    // Every frame of an all-intra stream is a key frame with distinct content.
    let first_luma = frames[0].video().unwrap().planes[0].buffer.data().to_vec();
    let second_luma = frames[1].video().unwrap().planes[0].buffer.data().to_vec();
    assert_ne!(first_luma, second_luma, "frames should differ");
}

#[test]
fn flush_allows_redecoding() {
    if !nvdec_available() {
        return;
    }

    let mut decoder = open_decoder();
    let frames = decode_packet(&mut *decoder, 1);
    assert_eq!(frames.len(), FRAME_COUNT);

    decoder.flush();
    let frames = decode_packet(&mut *decoder, 2);
    assert_eq!(frames.len(), FRAME_COUNT);
    assert_eq!(frames[0].pts, 2);
}
