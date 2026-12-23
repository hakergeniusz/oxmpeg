//! Chapters and programs metadata tests.
//!
//! Covers the Matroska chapters path end to end (mux -> demux roundtrip,
//! including the SeekHead lookup used when Chapters sits after the clusters),
//! the MP4 `chpl` and QuickTime chapter track paths (verified against the
//! system ffmpeg/ffprobe when available), the ID3v2 `CHAP`/`CTOC` chapters of
//! MP3 files, and the read-only MPEG-TS program list built from PAT/PMT.

mod common;

// Ensure the muxer and demuxer registrations are linked into this binary.
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mp3_mux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_webm as _;
use oxmpeg_symphonia as _;

use std::path::Path;
use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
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

// ---------------------------------------------------------------------------
// MP4 chapters (chpl box + QuickTime chapter track)
// ---------------------------------------------------------------------------

/// Find a program on PATH; tests that need it skip when it is absent.
fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

/// Mux a short AAC MP4 carrying `chapters`.
fn mux_mp4_with_chapters(path: &str, chapters: &[Chapter]) {
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = 44100;
    params.channel_layout.nb_channels = 2;
    params.bits_per_coded_sample = 16;
    params.extradata = vec![0x12, 0x10]; // AAC-LC 44.1 kHz stereo
    let stream = Stream::new(0, params);

    let mut out = OutputContext::create(path, "mp4", &[stream]).unwrap();
    out.set_chapters(chapters).unwrap();
    for i in 0..3 {
        let mut pkt = Packet::from_slice(&[0u8; 128]);
        pkt.stream_index = 0;
        pkt.pts = i * 1024;
        pkt.dts = pkt.pts;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();
}

/// One chapter line of `ffprobe -show_chapters -of csv`:
/// `chapter,<id>,<time_base>,<start>,<start_time>,<end>,<end_time>,<title>`.
struct ProbedChapter {
    time_base: String,
    start: i64,
    end: i64,
    title: String,
}

fn ffprobe_chapters(ffprobe: &str, path: &str) -> Vec<ProbedChapter> {
    let output = Command::new(ffprobe)
        .args(["-v", "error", "-show_chapters", "-of", "csv", path])
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.starts_with("chapter,"))
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            ProbedChapter {
                time_base: fields[2].to_string(),
                start: fields[3].parse().unwrap(),
                end: fields
                    .get(5)
                    .and_then(|f| f.parse().ok())
                    .unwrap_or(NOPTS_VALUE),
                title: fields.last().unwrap().to_string(),
            }
        })
        .collect()
}

#[test]
fn mp4_chapters_mux_demux_roundtrip() {
    let tmp = TempDir::new("mp4_chapters_roundtrip");
    let path = tmp.path("chapters.mp4");

    let expected = vec![
        chapter(0, 0, 1_000, "Intro"),
        chapter(1, 1_000, 2_500, "Middle"),
        chapter(2, 2_500, 3_000, "Outro"),
    ];
    mux_mp4_with_chapters(&path, &expected);

    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        // chpl alone carries only starts; the QuickTime chapter text track
        // (also written by the muxer) carries the full span, and its values
        // win in the merged list, in the movie timescale.
        assert_eq!(got.id, want.id, "chapter id");
        assert_eq!(got.time_base, Rational::new(1, 1000));
        assert_eq!(got.start, want.start, "chapter start");
        assert_eq!(got.end, want.end, "chapter end");
        assert_eq!(got.title(), want.title(), "chapter title");
    }
}

#[test]
fn mp4_chapters_match_ffprobe() {
    let Some(ffprobe) = find_program("ffprobe") else {
        return;
    };
    let tmp = TempDir::new("mp4_chapters_ffprobe");
    let path = tmp.path("chapters.mp4");

    let expected = vec![
        chapter(0, 0, 1_000, "Intro"),
        chapter(1, 1_000, 2_500, "Middle"),
        chapter(2, 2_500, 3_000, "Outro"),
    ];
    mux_mp4_with_chapters(&path, &expected);

    let probed = ffprobe_chapters(&ffprobe, &path);
    assert_eq!(probed.len(), expected.len());
    for (got, want) in probed.iter().zip(&expected) {
        // ffprobe reports the QuickTime chapter track's movie-timescale
        // values, which carry start and end.
        assert_eq!(got.time_base, "1/1000");
        assert_eq!(got.start, want.start);
        assert_eq!(got.end, want.end);
        assert_eq!(got.title, want.title().unwrap());
    }
}

/// Write a 3-chapter m4a with FFmpeg. `movflags` selects which chapter
/// carriers FFmpeg emits: default writes udta/chpl plus a QuickTime chapter
/// text track, `+disable_chpl` writes only the chapter track.
fn generate_ffmpeg_chaptered(
    ffmpeg: &str,
    tmp: &TempDir,
    name: &str,
    movflags: Option<&str>,
) -> String {
    let meta_path = tmp.path("chapters.txt");
    std::fs::write(
        &meta_path,
        ";FFMETADATA1\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2500\ntitle=Middle\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=2500\nEND=3000\ntitle=Outro\n",
    )
    .unwrap();
    let path = tmp.path(name);

    let mut args = vec![
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=44100:cl=stereo",
        "-f",
        "ffmetadata",
        "-i",
        &meta_path,
        "-map",
        "0:a",
        "-map_chapters",
        "1",
        "-t",
        "3",
        "-c:a",
        "aac",
    ];
    if let Some(flags) = movflags {
        args.extend(["-movflags", flags]);
    }
    args.extend(["-f", "mp4", &path]);
    let status = Command::new(ffmpeg)
        .args(&args)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write chaptered MP4");
    path
}

/// Demux `path` with oxmpeg and compare every chapter against ffprobe.
fn assert_chapters_match_ffprobe(ffprobe: &str, path: &str) {
    // Ground truth from FFmpeg's own demuxer.
    let expected = ffprobe_chapters(ffprobe, path);
    assert!(!expected.is_empty());

    let input = InputContext::open(path).unwrap();
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        let (num, den) = want.time_base.split_once('/').unwrap();
        assert_eq!(
            got.time_base,
            Rational::new(num.parse().unwrap(), den.parse().unwrap())
        );
        assert_eq!(got.start, want.start, "chapter start");
        assert_eq!(got.end, want.end, "chapter end");
        assert_eq!(got.title(), Some(want.title.as_str()), "chapter title");
    }
}

#[test]
fn mp4_chapters_demux_ffmpeg_output() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let tmp = TempDir::new("mp4_chapters_ffmpeg");
    // FFmpeg writes both udta/chpl and a QuickTime chapter text track; the
    // chapter track wins on merge.
    let path = generate_ffmpeg_chaptered(&ffmpeg, &tmp, "ffmpeg_chapters.m4a", None);
    assert_chapters_match_ffprobe(&ffprobe, &path);
}

#[test]
fn mp4_chapters_demux_ffmpeg_chapter_track_only() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let tmp = TempDir::new("mp4_chapters_ffmpeg_track");
    // No chpl: the chapters come from the QuickTime chapter track alone.
    let path = generate_ffmpeg_chaptered(
        &ffmpeg,
        &tmp,
        "ffmpeg_chapter_track.m4a",
        Some("+disable_chpl"),
    );
    assert_chapters_match_ffprobe(&ffprobe, &path);
}

// ---------------------------------------------------------------------------
// ID3v2 chapters (CHAP/CTOC in MP3)
// ---------------------------------------------------------------------------

/// Write a 3-chapter MP3 with FFmpeg. FFmpeg's MP3 muxer stores the chapters
/// as `CTOC` + `CHAP` frames in an ID3v2.4 tag in front of the audio.
fn generate_ffmpeg_chaptered_mp3(ffmpeg: &str, tmp: &TempDir, name: &str) -> String {
    let meta_path = tmp.path("chapters.txt");
    std::fs::write(
        &meta_path,
        ";FFMETADATA1\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2500\ntitle=Middle\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=2500\nEND=3000\ntitle=Outro\n",
    )
    .unwrap();
    let path = tmp.path(name);
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-f",
            "ffmetadata",
            "-i",
            &meta_path,
            "-map",
            "0:a",
            "-map_chapters",
            "1",
            "-t",
            "3",
            "-c:a",
            "libmp3lame",
            "-f",
            "mp3",
            &path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write chaptered MP3");
    path
}

#[test]
fn id3_chapters_demux_ffmpeg_output() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let tmp = TempDir::new("id3_chapters_ffmpeg");
    let path = generate_ffmpeg_chaptered_mp3(&ffmpeg, &tmp, "ffmpeg_chapters.mp3");
    assert_chapters_match_ffprobe(&ffprobe, &path);
}

#[test]
fn id3_chapters_mux_demux_roundtrip() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        return;
    };
    let tmp = TempDir::new("id3_chapters_roundtrip");

    // Real MP3 frames: encode a short silent file and demux its packets.
    let src = tmp.path("plain.mp3");
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            "2",
            "-c:a",
            "libmp3lame",
            "-f",
            "mp3",
            &src,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write plain MP3");

    let mut input = InputContext::open(&src).unwrap();
    let mut packets = Vec::new();
    while let Ok(packet) = input.read_packet() {
        packets.push(packet);
    }
    assert!(!packets.is_empty(), "no MP3 packets demuxed");

    let expected = vec![
        chapter(0, 0, 1_000, "Intro"),
        chapter(1, 1_000, 2_500, "Middle"),
        chapter(2, 2_500, 3_000, "Outro"),
    ];
    let out_path = tmp.path("remuxed.mp3");
    let mut params = CodecParameters::new(CodecId::Mp3, MediaType::Audio);
    params.sample_rate = 44100;
    let stream = Stream::new(0, params);
    let mut out = OutputContext::create(&out_path, "mp3", &[stream]).unwrap();
    out.set_chapters(&expected).unwrap();
    for packet in &packets {
        out.write_packet(packet).unwrap();
    }
    out.finish().unwrap();

    let input = InputContext::open(&out_path).unwrap();
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        assert_eq!(got.time_base, Rational::new(1, 1000));
        assert_eq!(got.start, want.start, "chapter start");
        assert_eq!(got.end, want.end, "chapter end");
        assert_eq!(got.title(), want.title(), "chapter title");
    }
}

// ---------------------------------------------------------------------------
// Matroska tags (read back into the metadata dictionaries)
// ---------------------------------------------------------------------------

#[test]
fn matroska_tags_and_chapters_mux_demux_roundtrip() {
    let tmp = TempDir::new("mkv_tags_roundtrip");
    let path = tmp.path("tags.mkv");

    let mut params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    params.width = 64;
    params.height = 64;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);

    let mut out = OutputContext::create(&path, "matroska", &[stream]).unwrap();
    let expected = vec![chapter(1, 0, 400, "Intro"), chapter(2, 400, 800, "Outro")];
    out.set_chapters(&expected).unwrap();
    let mut packet = Packet::from_slice(b"frame");
    packet.pts = 0;
    packet.duration = 200;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    let input = InputContext::open(&path).unwrap();
    // The muxer writes a per-track DURATION SimpleTag; the demuxer matches
    // it through TrackUID and exposes it as stream metadata.
    assert_eq!(
        input.streams[0].metadata.get("DURATION"),
        Some("00:00:00.200000000")
    );
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        assert_eq!(got.id, want.id, "chapter id");
        assert_eq!(got.time_base, Rational::new(1, 1_000_000_000));
        assert_eq!(got.start, want.start * 1_000_000, "chapter start");
        assert_eq!(got.end, want.end * 1_000_000, "chapter end");
        assert_eq!(got.title(), want.title(), "chapter title");
    }

    if let Some(ffprobe) = find_program("ffprobe") {
        let probed = ffprobe_chapters(&ffprobe, &path);
        assert_eq!(probed.len(), expected.len());
        for (got, want) in probed.iter().zip(&expected) {
            assert_eq!(got.time_base, "1/1000000000");
            assert_eq!(got.start, want.start * 1_000_000);
            assert_eq!(got.end, want.end * 1_000_000);
            assert_eq!(got.title, want.title().unwrap());
        }
    }
}

#[test]
fn matroska_tags_and_chapters_demux_ffmpeg_output() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let tmp = TempDir::new("mkv_tags_ffmpeg");
    let meta_path = tmp.path("meta.txt");
    std::fs::write(
        &meta_path,
        ";FFMETADATA1\n\
         artist=Some Artist\n\
         comment=Verbatim comment\n\
         [CHAPTER]\n\
         TIMEBASE=1/1000\n\
         START=0\n\
         END=400\n\
         title=Intro\n\
         [CHAPTER]\n\
         TIMEBASE=1/1000\n\
         START=400\n\
         END=800\n\
         title=Outro\n",
    )
    .unwrap();
    let path = tmp.path("ffmpeg_tags.mkv");
    // FFmpeg writes the Tags in the header and the Chapters in the trailer,
    // so this also exercises the SeekHead lookup.
    let status = Command::new(&ffmpeg)
        .args([
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.025:sample_rate=8000",
            "-i",
            &meta_path,
            "-map",
            "0:a",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c:a",
            "pcm_s16le",
            &path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to mux tags and chapters");

    let input = InputContext::open(&path).unwrap();
    // Metadata keys are compared case-insensitively: FFmpeg's writer keeps
    // the case of the ffmetadata keys ("artist", "comment").
    assert_eq!(input.metadata.get("artist"), Some("Some Artist"));
    assert_eq!(input.metadata.get("comment"), Some("Verbatim comment"));
    assert!(
        input.streams[0].metadata.get("DURATION").is_some(),
        "per-track DURATION tag should reach the stream metadata"
    );
    assert_eq!(input.chapters.len(), 2);
    assert_eq!(input.chapters[0].start, 0);
    assert_eq!(input.chapters[0].end, 400_000_000);
    assert_eq!(input.chapters[0].title(), Some("Intro"));
    assert_eq!(input.chapters[1].start, 400_000_000);
    assert_eq!(input.chapters[1].end, 800_000_000);
    assert_eq!(input.chapters[1].title(), Some("Outro"));

    assert_chapters_match_ffprobe(&ffprobe, &path);
}
