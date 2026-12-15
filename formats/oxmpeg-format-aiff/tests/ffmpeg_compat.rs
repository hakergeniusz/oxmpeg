//! External compatibility checks for the AIFF muxer and demuxer.
//!
//! These shell out to the FFmpeg CLI and skip when it is not installed. The
//! Rust-only round-trips live in the crate's unit tests; the FATE suite has
//! the end-to-end version of these checks.

use std::path::PathBuf;
use std::process::Command;

// Link the inventory registrations of the crate under test.
use oxmpeg_format_aiff as _;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

const SAMPLE_RATE: u32 = 44100;
const CHANNELS: u32 = 2;
const FRAMES: usize = 1000;

/// Per-test temporary directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("oxmpeg-aiff-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic 16-bit stereo signal, little-endian.
fn pcm_s16() -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAMES * CHANNELS as usize * 2);
    for i in 0..FRAMES * CHANNELS as usize {
        let sample = ((i as i32 * 37) % 14_000 - 7_000) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn swap_s16(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for sample in out.chunks_exact_mut(2) {
        sample.swap(0, 1);
    }
    out
}

fn stream(codec_id: CodecId) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);
    params.sample_rate = SAMPLE_RATE;
    params.channel_layout = ChannelLayout::stereo();
    Stream::new(0, params)
}

fn has_tool(tool: &str) -> bool {
    Command::new(tool)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn run(cmd: &mut Command) -> Vec<u8> {
    let output = cmd.output().expect("failed to run command");
    assert!(
        output.status.success(),
        "command failed: {cmd:?}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn mux_file(path: &str, codec_id: CodecId, pcm: &[u8]) {
    let mut out = OutputContext::create(path, "aiff", &[stream(codec_id)]).unwrap();
    let mut packet = Packet::from_slice(pcm);
    packet.stream_index = 0;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();
}

fn demux_file(path: &str) -> Vec<u8> {
    let mut input = InputContext::open(path).unwrap();
    let mut data = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => data.extend_from_slice(packet.data.data()),
            Err(Error::Eof) => break,
            Err(e) => panic!("demux {path}: {e}"),
        }
    }
    data
}

fn ffmpeg_available() -> bool {
    if has_tool("ffmpeg") && has_tool("ffprobe") {
        true
    } else {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        false
    }
}

#[test]
fn ffmpeg_reads_muxed_aiff() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("mux");
    let pcm_le = pcm_s16();
    let path = dir.path("ours.aiff");
    mux_file(&path, CodecId::PcmS16be, &swap_s16(&pcm_le));

    let probe = run(Command::new("ffprobe").args([
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration_ts,time_base",
        "-of",
        "default=nw=1",
        path.as_str(),
    ]));
    let probe = String::from_utf8_lossy(&probe);
    for expected in [
        "codec_name=pcm_s16be",
        "sample_rate=44100",
        "channels=2",
        "duration_ts=1000",
        "time_base=1/44100",
    ] {
        assert!(
            probe.contains(expected),
            "ffprobe output missing {expected}:\n{probe}"
        );
    }

    let decoded =
        run(Command::new("ffmpeg").args(["-v", "error", "-i", path.as_str(), "-f", "s16le", "-"]));
    assert_eq!(decoded, pcm_le, "ffmpeg-decoded PCM differs");
}

#[test]
fn demuxer_reads_ffmpeg_aiff() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("demux");
    let pcm_le = pcm_s16();
    let raw = dir.path("raw.pcm");
    std::fs::write(&raw, &pcm_le).unwrap();
    let path = dir.path("ffmpeg.aiff");

    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-i",
            raw.as_str(),
            "-c:a",
            "pcm_s16be",
            path.as_str(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let expected = run(Command::new("ffmpeg").args([
        "-v",
        "error",
        "-i",
        path.as_str(),
        "-c:a",
        "copy",
        "-f",
        "s16be",
        "-",
    ]));
    assert_eq!(demux_file(&path), expected);
}

#[test]
fn ffmpeg_reads_sowt_aifc() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("sowt");
    let pcm = pcm_s16();
    let path = dir.path("sowt.aiff");
    mux_file(&path, CodecId::PcmS16le, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[8..12], b"AIFC");

    let probe = run(Command::new("ffprobe").args([
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels",
        "-of",
        "default=nw=1",
        path.as_str(),
    ]));
    let probe = String::from_utf8_lossy(&probe);
    assert!(probe.contains("codec_name=pcm_s16le"), "{probe}");

    let decoded =
        run(Command::new("ffmpeg").args(["-v", "error", "-i", path.as_str(), "-f", "s16le", "-"]));
    assert_eq!(decoded, pcm, "ffmpeg-decoded sowt PCM differs");
}
