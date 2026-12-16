//! Conformance tests for `oxmpeg-format-rawvideo`.
//!
//! Covers registration, option-driven demuxing (frame-sized packets, frame
//! timestamps), plane reconstruction and byte-identical muxing. FFmpeg's
//! rawvideo demuxer/muxer are pure passthrough, so "byte-identical to the
//! input" is also the reference ffmpeg result:
//! `ffmpeg -f rawvideo -pix_fmt yuv420p -s 16x16 -framerate 25 -i in.yuv \
//!      -f rawvideo out.yuv` reproduces `in.yuv` exactly.

mod common;

// Ensure the demuxer and muxer registrations are linked into the test binary.
use oxmpeg_format_rawvideo as _;

use common::TempDir;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{PROBE_SCORE_EXTENSION, ProbeData};
use oxmpeg_format::muxer::OutputFormatFlags;
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name};
use oxmpeg_format_rawvideo::{frame_size, plane_layouts};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
const FRAMES: usize = 3;

fn raw_options() -> [(&'static str, String); 3] {
    [
        ("pixel_format", "yuv420p".to_string()),
        ("video_size", format!("{WIDTH}x{HEIGHT}")),
        ("framerate", "25".to_string()),
    ]
}

/// Deterministic yuv420p frames: every byte depends on its offset.
fn test_input() -> Vec<u8> {
    let frame_size = frame_size(PixelFormat::Yuv420p, WIDTH, HEIGHT).unwrap();
    (0..frame_size * FRAMES)
        .map(|i| (i.wrapping_mul(13).wrapping_add(5) % 251) as u8)
        .collect()
}

#[test]
fn formats_are_registered() {
    let demuxer = find_demuxer_by_name("rawvideo").expect("rawvideo demuxer not registered");
    assert_eq!(demuxer.descriptor().name, "rawvideo");
    assert_eq!(demuxer.descriptor().long_name, "raw video");
    assert_eq!(demuxer.descriptor().extensions, "yuv,cif,qcif,rgb");
    assert!(demuxer.create().is_ok());

    let muxer = find_muxer_by_name("rawvideo").expect("rawvideo muxer not registered");
    assert_eq!(muxer.descriptor().name, "rawvideo");
    assert_eq!(muxer.descriptor().long_name, "raw video");
    assert_eq!(muxer.descriptor().extensions, "yuv,rgb");
    assert_eq!(muxer.descriptor().video_codec, CodecId::Rawvideo);
    assert_eq!(muxer.descriptor().audio_codec, CodecId::None);
    assert_eq!(muxer.descriptor().flags, OutputFormatFlags::NOTIMESTAMPS);
    assert!(muxer.create().is_ok());
}

#[test]
fn probe_matches_ffmpeg_extension_score() {
    let factory = find_demuxer_by_name("rawvideo").unwrap();
    for filename in ["clip.yuv", "clip.cif", "clip.qcif", "clip.rgb", "clip.YUV"] {
        assert_eq!(
            factory.probe(&ProbeData { filename, buf: &[] }),
            PROBE_SCORE_EXTENSION,
            "{filename}"
        );
    }
    assert_eq!(
        factory.probe(&ProbeData {
            filename: "clip.mp4",
            buf: &[],
        }),
        0
    );
}

#[test]
fn demux_file_and_reassemble_frames() {
    let tmp = TempDir::new("rawvideo_demux");
    let path = tmp.path("in.yuv");
    let input = test_input();
    std::fs::write(&path, &input).unwrap();

    let options = raw_options();
    let options: Vec<(&str, &str)> = options
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let mut ctx = InputContext::open_with_format(&path, "rawvideo", &options).unwrap();

    assert_eq!(ctx.streams.len(), 1);
    let params = &ctx.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::Rawvideo);
    assert_eq!(params.pixel_format, PixelFormat::Yuv420p);
    assert_eq!((params.width, params.height), (WIDTH, HEIGHT));
    assert_eq!(ctx.streams[0].nb_frames, FRAMES as i64);

    let layouts = plane_layouts(PixelFormat::Yuv420p, WIDTH, HEIGHT).unwrap();
    let frame_size = frame_size(PixelFormat::Yuv420p, WIDTH, HEIGHT).unwrap();
    let mut decoded = Vec::new();
    let mut packets = 0;
    while let Ok(packet) = ctx.read_packet() {
        assert_eq!(packet.data.size(), frame_size);
        assert_eq!(packet.pts, packets as i64);
        assert_eq!(packet.dts, packets as i64);
        assert_eq!(packet.duration, 1);
        assert_eq!(packet.stream_index, 0);
        for plane in oxmpeg_format_rawvideo::frame_planes(packet.data.data(), &layouts).unwrap() {
            decoded.extend_from_slice(plane.buffer.data());
        }
        packets += 1;
    }
    assert_eq!(packets, FRAMES);
    assert_eq!(decoded, input);
}

#[test]
fn mux_file_is_byte_identical_to_input() {
    let tmp = TempDir::new("rawvideo_mux");
    let in_path = tmp.path("in.yuv");
    let out_path = tmp.path("out.yuv");
    let input = test_input();
    std::fs::write(&in_path, &input).unwrap();

    let options = raw_options();
    let options: Vec<(&str, &str)> = options
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let mut demux = InputContext::open_with_format(&in_path, "rawvideo", &options).unwrap();
    let mut mux = OutputContext::create(&out_path, "rawvideo", &demux.streams).unwrap();
    while let Ok(packet) = demux.read_packet() {
        mux.write_packet(&packet).unwrap();
    }
    mux.finish().unwrap();

    assert_eq!(std::fs::read(&out_path).unwrap(), input);
}
