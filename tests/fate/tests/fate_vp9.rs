//! FATE-style integration tests for the VP9 decode pipeline.
//!
//! These tests verify:
//! 1. Correct demuxing of IVF streams into per-frame packets
//! 2. Correct frame count, dimensions, and pixel format from the VP9 decoder
//! 3. End-to-end decode of a synthetic keyframe IVF file

// Ensure codec and format registrations are linked.
use oxmpeg_codec_vp9 as _;
use oxmpeg_format_ivf as _;
use oxmpeg_format_webm as _;

use oxmpeg_codec::registry;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;

#[test]
fn vp9_keyframe_decode_64x64() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join("vp9_keyframe_64x64.ivf");

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = input.streams[0].codec_params.clone();
    assert_eq!(params.codec_id, CodecId::Vp9);

    let mut decoder = registry::find_decoder(CodecId::Vp9)
        .expect("VP9 decoder not found")
        .create(params)
        .unwrap();

    let mut frames = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).unwrap();
                loop {
                    match decoder.receive_frame() {
                        Ok(frame) => frames.push(frame),
                        Err(Error::Again) => break,
                        Err(e) => panic!("receive_frame error: {e:?}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet error: {e:?}"),
        }
    }
    decoder.send_packet(None).unwrap();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Eof) => break,
            Err(e) => panic!("drain error: {e:?}"),
        }
    }

    assert_eq!(frames.len(), 1, "Expected exactly 1 decoded frame");
    if let FrameData::Video(v) = &frames[0].data {
        assert_eq!(v.width, 64, "Expected width 64");
        assert_eq!(v.height, 64, "Expected height 64");
        // This IVF file is VP9 Profile 1 with 4:4:4 chroma. FFmpeg reports
        // `gbrp` for it, but oxmpeg has no GBRP variant and the decoder stores
        // three equal-size planar samples, so `Yuv444p` labels the layout
        // correctly without changing the sample data.
        assert_eq!(v.format, PixelFormat::Yuv444p, "Expected YUV 4:4:4");
        assert_eq!(v.planes.len(), 3, "Expected 3 planes");
        for (index, plane) in v.planes.iter().enumerate() {
            assert_eq!(
                plane.linesize, v.width as usize,
                "plane {index} should have full luma width in 4:4:4"
            );
            assert_eq!(
                plane.buffer.size(),
                (v.width * v.height) as usize,
                "plane {index} should have full-size chroma samples"
            );
        }
    } else {
        panic!("Expected video frame");
    }
}
