//! Chapters and programs metadata tests.
//!
//! Covers the Matroska chapters path end to end (mux -> demux roundtrip,
//! including the SeekHead lookup used when Chapters sits after the clusters)
//! and the read-only MPEG-TS program list built from PAT/PMT.

mod common;

// Ensure the muxer and demuxer registrations are linked into this binary.
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_webm as _;

use std::path::Path;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{Chapter, Stream};

fn chapter(id: i64, start_ms: i64, end_ms: i64, title: &str) -> Chapter {
    let mut chapter = Chapter::new(id, Rational::new(1, 1000), start_ms, end_ms);
    chapter.set_title(title);
    chapter
}

#[test]
fn matroska_chapters_mux_demux_roundtrip() {
    let tmp = TempDir::new("chapters_roundtrip");
    let path = tmp.path("chapters.mkv");

    let mut params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    params.width = 64;
    params.height = 64;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);

    let mut out = OutputContext::create(&path, "matroska", &[stream]).unwrap();
    let expected = vec![
        chapter(1, 0, 4_000, "Intro"),
        chapter(2, 4_000, 8_000, "Middle Part"),
        chapter(3, 8_000, 10_000, "Outro"),
    ];
    out.set_chapters(&expected).unwrap();
    let mut packet = Packet::from_slice(b"frame");
    packet.pts = 0;
    packet.duration = 200;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        assert_eq!(got.id, want.id, "chapter id");
        // Matroska chapter times are nanoseconds (FFmpeg uses 1/1e9).
        assert_eq!(got.time_base, Rational::new(1, 1_000_000_000));
        assert_eq!(got.start, want.start * 1_000_000, "chapter start");
        assert_eq!(got.end, want.end * 1_000_000, "chapter end");
        assert_eq!(got.title(), want.title(), "chapter title");
    }
}

#[test]
fn matroska_chapters_are_found_after_the_clusters() {
    // The muxer writes Chapters in the trailer (after the Cluster), so a
    // successful demux proves the SeekHead lookup, not just linear parsing.
    let tmp = TempDir::new("chapters_seekhead");
    let path = tmp.path("chapters_seekhead.mkv");

    let mut params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    params.width = 64;
    params.height = 64;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);

    let mut out = OutputContext::create(&path, "matroska", &[stream]).unwrap();
    let mut packet = Packet::from_slice(b"frame");
    packet.pts = 0;
    packet.duration = 200;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.set_chapters(&[chapter(7, 0, 1_000, "After cluster")])
        .unwrap();
    out.finish().unwrap();

    // The Chapters element must appear after the first Cluster in the file.
    // (The SeekHead at the front also contains the Chapters ID as a reference,
    // so only search past the Cluster.)
    let bytes = std::fs::read(&path).unwrap();
    let chapters = [0x10, 0x43, 0xa7, 0x70];
    let cluster = [0x1f, 0x43, 0xb6, 0x75];
    let cluster_pos = bytes
        .windows(4)
        .position(|w| w == cluster)
        .expect("no Cluster element");
    let chapters_pos = bytes[cluster_pos..]
        .windows(4)
        .position(|w| w == chapters)
        .map(|p| p + cluster_pos)
        .expect("no Chapters element after the Cluster");
    assert!(
        chapters_pos > cluster_pos,
        "Chapters must follow the Cluster for this test to prove seekhead lookup"
    );

    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.chapters.len(), 1);
    assert_eq!(input.chapters[0].id, 7);
    assert_eq!(input.chapters[0].start, 0);
    assert_eq!(input.chapters[0].end, 1_000_000_000);
    assert_eq!(input.chapters[0].title(), Some("After cluster"));
}

#[test]
fn mpegts_programs_match_the_fate_sample() {
    let Some(suite) = std::env::var("FATE_SUITE").ok() else {
        return;
    };
    let path = Path::new(&suite).join("h264/h264_intra_first-small.ts");
    if !path.exists() {
        return;
    }
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.programs.len(), 1, "one program expected");
    let program = &input.programs[0];
    // ffprobe: program_id=41 pmt_pid=4780 pcr_pid=4789, three streams.
    assert_eq!(program.id, 41);
    assert_eq!(program.program_num, 41);
    assert_eq!(program.pmt_pid, 4780);
    assert_eq!(program.pcr_pid, 4789);
    assert_eq!(program.stream_indices.len(), 3);
    for &index in &program.stream_indices {
        assert!(
            index < input.streams.len(),
            "stream index {index} out of range"
        );
    }
}
