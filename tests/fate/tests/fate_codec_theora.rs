//! Conformance tests for the native Theora decoder.
//!
//! The committed `theora_sample.ogv` (64x64 yuv444p, 12 frames at 10 fps,
//! keyframes at 0, 4 and 8) is demuxed through the Ogg demuxer and decoded
//! with the native Theora decoder. `theora_sample_keyframe0.yuv` is FFmpeg's
//! native Theora decoder output for the first keyframe, so the assertion is
//! bit-exact against the reference decoder.
//!
//! Inter frames are out of scope for the current milestone: the decoder
//! reports them as unsupported (skipping them) instead of producing wrong
//! pixels, so only the intra keyframe path is asserted here.

mod common;

use common::TempDir;
use oxmpeg_codec::decoder::Decoder;
use oxmpeg_codec_theora::TheoraDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::Demuxer;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format_ogg::OggDemuxer;

/// 64x64 yuv444p Theora sample: 12 frames, keyframes at 0, 4 and 8.
/// The container fixture is owned by the Ogg format crate.
const THEORA_OGV: &[u8] =
    include_bytes!("../../../formats/oxmpeg-format-ogg/tests/data/theora_sample.ogv");
/// FFmpeg's decode of the first keyframe (64*64*3 bytes of yuv444p).
const KEYFRAME0_YUV: &[u8] = include_bytes!("../data/theora_sample_keyframe0.yuv");

const WIDTH: usize = 64;
const HEIGHT: usize = 64;

/// Demux `THEORA_OGV` and decode the first output frame.
fn decode_first_frame() -> oxmpeg_core::frame::Frame {
    let tmp = TempDir::new("theora_first_keyframe");
    let path = tmp.path("theora_sample.ogv");
    std::fs::write(&path, THEORA_OGV).unwrap();

    let mut io = BufferedIo::new(Box::new(FileIo::open(&path).unwrap()));
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    let params = header.streams[0].codec_params.clone();
    assert_eq!(params.codec_id, CodecId::Theora);
    assert_eq!(params.pixel_format, PixelFormat::Yuv444p);

    let mut decoder = TheoraDecoder::new(params).unwrap();
    while let Ok(pkt) = demuxer.read_packet(&mut io) {
        if pkt.stream_index != 0 {
            continue;
        }
        decoder.send_packet(Some(&pkt)).unwrap();
        if let Ok(frame) = decoder.receive_frame() {
            return frame;
        }
    }
    panic!("no frame decoded from the Theora sample");
}

#[test]
fn first_keyframe_matches_ffmpeg() {
    let frame = decode_first_frame();
    let video = frame.video().expect("video frame");
    assert_eq!(video.width as usize, WIDTH);
    assert_eq!(video.height as usize, HEIGHT);
    assert_eq!(video.format, PixelFormat::Yuv444p);

    let mut yuv = Vec::new();
    for plane in &video.planes {
        yuv.extend_from_slice(plane.buffer.data());
    }
    assert_eq!(yuv.len(), KEYFRAME0_YUV.len(), "packed yuv444p size");
    assert_eq!(
        yuv, KEYFRAME0_YUV,
        "first Theora keyframe differs from FFmpeg's decode"
    );
}
