//! External compatibility checks for the VOC muxer and demuxer.
//!
//! These shell out to the FFmpeg CLI and skip when it is not installed. The
//! Rust-only round-trips live in the crate's unit tests.

use std::path::PathBuf;
use std::process::Command;

// Link the inventory registrations of the crate under test.
use oxmpeg_format_voc as _;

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
        let dir = std::env::temp_dir().join(format!("oxmpeg-voc-{name}-{}", std::process::id()));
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

/// Deterministic 8-bit stereo signal.
fn pcm_u8() -> Vec<u8> {
    (0..FRAMES * CHANNELS as usize)
        .map(|i| ((i * 53) % 251) as u8)
        .collect()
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
    let mut out = OutputContext::create(path, "voc", &[stream(codec_id)]).unwrap();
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

/// Make a WAV from the given raw PCM so FFmpeg has a normal input.
fn make_wav(dir: &TempDir, sample_fmt: &str, pcm: &[u8]) -> String {
    let raw = dir.path("raw.pcm");
    std::fs::write(&raw, pcm).unwrap();
    let wav = dir.path("in.wav");
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            sample_fmt,
            "-ar",
            "44100",
            "-ac",
            "2",
            "-i",
            raw.as_str(),
            wav.as_str(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    wav
}

#[test]
fn ffmpeg_reads_muxed_voc_s16() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("mux-s16");
    let pcm = pcm_s16();
    let path = dir.path("ours-s16.voc");
    mux_file(&path, CodecId::PcmS16le, &pcm);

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
    for expected in ["codec_name=pcm_s16le", "sample_rate=44100", "channels=2"] {
        assert!(
            probe.contains(expected),
            "ffprobe output missing {expected}:\n{probe}"
        );
    }

    let decoded =
        run(Command::new("ffmpeg").args(["-v", "error", "-i", path.as_str(), "-f", "s16le", "-"]));
    assert_eq!(decoded, pcm, "ffmpeg-decoded PCM differs");
}

#[test]
fn ffmpeg_reads_muxed_voc_u8() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("mux-u8");
    let pcm = pcm_u8();
    let path = dir.path("ours-u8.voc");
    mux_file(&path, CodecId::PcmU8, &pcm);

    let probe = run(Command::new("ffprobe").args([
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,channels",
        "-of",
        "default=nw=1",
        path.as_str(),
    ]));
    let probe = String::from_utf8_lossy(&probe);
    for expected in ["codec_name=pcm_u8", "channels=2"] {
        assert!(
            probe.contains(expected),
            "ffprobe output missing {expected}:\n{probe}"
        );
    }

    let decoded =
        run(Command::new("ffmpeg").args(["-v", "error", "-i", path.as_str(), "-f", "u8", "-"]));
    assert_eq!(decoded, pcm, "ffmpeg-decoded PCM differs");
}

#[test]
fn demuxer_reads_ffmpeg_voc_s16() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("demux-s16");
    let wav = make_wav(&dir, "s16le", &pcm_s16());
    let path = dir.path("ffmpeg-s16.voc");
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i", wav.as_str(), path.as_str()])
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
        "s16le",
        "-",
    ]));
    assert_eq!(demux_file(&path), expected);
}

#[test]
fn demuxer_reads_ffmpeg_voc_u8() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new("demux-u8");
    let wav = make_wav(&dir, "u8", &pcm_u8());
    let path = dir.path("ffmpeg-u8.voc");
    // Force the type 1 (+ extended) path of the FFmpeg muxer.
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-i",
            wav.as_str(),
            "-c:a",
            "pcm_u8",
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
        "u8",
        "-",
    ]));
    assert_eq!(demux_file(&path), expected);
}
