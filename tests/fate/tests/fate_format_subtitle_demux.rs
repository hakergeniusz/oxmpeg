//! Conformance tests for `oxmpeg-format-subtitle-demux`.
//!
//! Each demuxer parses the same small text files the muxer tests use and the
//! resulting packets are checked for the shape FFmpeg's matching demuxer
//! produces (payload, timestamps, side data, stream time base). Feeding the
//! packets back into the matching muxer must reproduce FFmpeg's
//! `ffmpeg -i in.X -c:s copy out.X` output byte for byte; when `ffmpeg` is on
//! PATH the golden bytes are regenerated live so a stale golden is caught
//! too.

mod common;

// Link the demuxer and muxer registrations into this test binary.
use oxmpeg_format_subtitle_demux as _;
use oxmpeg_format_subtitle_mux as _;

use std::process::Command;

use common::TempDir;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::registry::find_demuxer_by_name;

/// SubRip input, in the shape `srtdec.c` turns into two packets.
const SRT_INPUT: &str = "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n";

/// WebVTT input: a plain cue and a cue with an identifier and settings.
const VTT_INPUT: &str = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello\n\n\
cue-two\n00:00:04.500 --> 00:00:06.250 align:start position:10%\nWorld,\nline two\n";

/// ASS input with Script Info, a V4+ Styles section and two dialogues.
const ASS_INPUT: &str = "[Script Info]\n; A comment\nTitle: Test\nScriptType: v4.00+\n\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello\n\
Dialogue: 1,0:00:04.50,0:00:06.25,Default,Bob,0,0,0,,{\\i1}World{\\i0},\\Nline two\n";

/// `ffmpeg -i in.srt -c:s copy out.srt`
const SRT_GOLDEN: &[u8] = b"1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n\n";

/// `ffmpeg -i in.vtt -c:s copy out.vtt`
const VTT_GOLDEN: &[u8] = b"WEBVTT\n\n00:01.000 --> 00:03.000\nHello\n\n\
cue-two\n00:04.500 --> 00:06.250 align:start position:10%\nWorld,\nline two\n";

/// `ffmpeg -i in.ass -c:s copy out.ass` (the muxer reproduces the input).
const ASS_GOLDEN: &[u8] = ASS_INPUT.as_bytes();

fn read_all(input: &mut InputContext) -> Vec<Packet> {
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    packets
}

/// Demux `input` from `in.<ext>` and return the stream plus its packets.
fn demux(ext: &str, input: &[u8]) -> (oxmpeg_format::demuxer::Stream, Vec<Packet>) {
    let tmp = TempDir::new(&format!("subtitle_demux_{ext}"));
    let path = tmp.path(&format!("in.{ext}"));
    std::fs::write(&path, input).unwrap();
    let mut ctx = InputContext::open(&path).expect("open subtitle demuxer");
    assert_eq!(ctx.nb_streams(), 1);
    let stream = ctx.streams[0].clone();
    let packets = read_all(&mut ctx);
    (stream, packets)
}

/// Demux `input` and re-mux it with the matching raw subtitle muxer.
fn demux_mux(format: &str, ext: &str, input: &[u8]) -> Vec<u8> {
    let tmp = TempDir::new(&format!("subtitle_demux_mux_{format}"));
    let in_path = tmp.path(&format!("in.{ext}"));
    std::fs::write(&in_path, input).unwrap();
    let mut ctx = InputContext::open(&in_path).expect("open subtitle demuxer");
    let streams = ctx.streams.clone();
    let out_path = tmp.path(&format!("out.{ext}"));
    let mut out = OutputContext::create(&out_path, format, &streams).expect("create muxer");
    loop {
        match ctx.read_packet() {
            Ok(packet) => out.write_packet(&packet).expect("write packet"),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    out.finish().expect("finish muxer");
    std::fs::read(&out_path).unwrap()
}

/// Re-mux `input` with FFmpeg, or `None` when no ffmpeg is installed.
fn ffmpeg_remux(ext: &str, input: &[u8], format: &str) -> Option<Vec<u8>> {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return None;
    }
    let tmp = TempDir::new(&format!("subtitle_demux_ffmpeg_{ext}"));
    let in_path = tmp.path(&format!("in.{ext}"));
    let out_path = tmp.path(&format!("out.{ext}"));
    std::fs::write(&in_path, input).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&in_path)
        .args(["-c:s", "copy", "-f", format])
        .arg(&out_path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed for in.{ext}");
    Some(std::fs::read(&out_path).unwrap())
}

#[test]
fn demuxers_are_registered() {
    for (name, extension) in [
        ("srt", "srt"),
        ("webvtt", "vtt"),
        ("ass", "ass"),
        ("ass", "ssa"),
    ] {
        let factory = find_demuxer_by_name(name).unwrap_or_else(|| panic!("{name} demuxer"));
        assert!(
            factory
                .descriptor()
                .extensions
                .split(',')
                .any(|e| e == extension),
            "{name} demuxer handles .{extension}"
        );
    }
}

#[test]
fn srt_demuxer_shapes_packets_like_ffmpeg() {
    let (stream, packets) = demux("srt", SRT_INPUT.as_bytes());
    assert_eq!(stream.codec_params.codec_id, CodecId::SubSrt);
    assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
    assert_eq!(stream.time_base, Rational::new(1, 1000));
    assert_eq!(stream.codec_params.time_base, Rational::new(1, 1000));
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].pts, 1000);
    assert_eq!(packets[0].duration, 2000);
    assert_eq!(packets[0].data.data(), b"Hello");
    assert_eq!(packets[1].pts, 4500);
    assert_eq!(packets[1].duration, 1750);
    assert_eq!(packets[1].data.data(), b"World,\nline two");
}

#[test]
fn webvtt_demuxer_shapes_packets_like_ffmpeg() {
    let (stream, packets) = demux("vtt", VTT_INPUT.as_bytes());
    assert_eq!(stream.codec_params.codec_id, CodecId::SubWebvtt);
    assert_eq!(stream.time_base, Rational::new(1, 1000));
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].pts, 1000);
    assert_eq!(packets[0].duration, 2000);
    assert_eq!(packets[0].data.data(), b"Hello");
    assert!(packets[0].side_data.is_empty());
    assert_eq!(packets[1].pts, 4500);
    let id = packets[1]
        .side_data
        .iter()
        .find(|sd| sd.data_type == PacketSideDataType::WebvttIdentifier)
        .expect("identifier side data");
    assert_eq!(id.data, b"cue-two");
    let settings = packets[1]
        .side_data
        .iter()
        .find(|sd| sd.data_type == PacketSideDataType::WebvttSettings)
        .expect("settings side data");
    assert_eq!(settings.data, b"align:start position:10%");
}

#[test]
fn ass_demuxer_shapes_packets_like_ffmpeg() {
    let (stream, packets) = demux("ass", ASS_INPUT.as_bytes());
    assert_eq!(stream.codec_params.codec_id, CodecId::SubSsa);
    assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
    assert_eq!(stream.time_base, Rational::new(1, 100));
    // Every non-dialogue line is the header extradata.
    assert!(String::from_utf8_lossy(&stream.codec_params.extradata).contains("[Events]"));
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].pts, 100);
    assert_eq!(packets[0].duration, 200);
    assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,Hello");
    assert_eq!(packets[1].pts, 450);
    assert_eq!(
        packets[1].data.data(),
        b"1,1,Default,Bob,0,0,0,,{\\i1}World{\\i0},\\Nline two"
    );
}

#[test]
fn demux_mux_matches_ffmpeg_goldens() {
    for (format, ext, input, golden) in [
        ("srt", "srt", SRT_INPUT.as_bytes(), SRT_GOLDEN),
        ("webvtt", "vtt", VTT_INPUT.as_bytes(), VTT_GOLDEN),
        ("ass", "ass", ASS_INPUT.as_bytes(), ASS_GOLDEN),
    ] {
        let ours = demux_mux(format, ext, input);
        assert_eq!(ours, golden, "{format} demux -> mux output");
        if let Some(ffmpeg) = ffmpeg_remux(ext, input, format) {
            assert_eq!(golden, ffmpeg, "{format} golden is stale");
            assert_eq!(ours, ffmpeg, "{format} demux -> mux vs ffmpeg");
        }
    }
}
