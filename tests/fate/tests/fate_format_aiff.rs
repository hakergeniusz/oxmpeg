//! FATE-style tests for the native AIFF / AIFF-C demuxer and muxer.
//!
//! Covers registration, the FFmpeg-compatible chunk layout (verified with
//! ffprobe and decoded PCM md5), a mux/demux round-trip for the supported PCM
//! codecs, and demuxing an FFmpeg-generated AIFF.

mod common;

// Ensure the AIFF registrations (and the WAV ones used to build inputs) are
// linked into the test binary.
use oxmpeg_format_aiff as _;
use oxmpeg_format_wav as _;

use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name, guess_muxer_by_extension};

const SAMPLE_RATE: u32 = 44100;
const CHANNELS: u32 = 2;
const FRAMES: usize = 1000;

/// Deterministic 16-bit stereo test signal.
fn pcm_s16() -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAMES * CHANNELS as usize * 2);
    for i in 0..FRAMES * CHANNELS as usize {
        let sample = ((i as i32 * 37) % 14_000 - 7_000) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Swap every 16-bit sample between little and big endian.
fn swap_s16(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for sample in out.chunks_exact_mut(2) {
        sample.swap(0, 1);
    }
    out
}

fn audio_stream(codec_id: CodecId, sample_rate: u32, channels: u32) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);
    params.sample_rate = sample_rate;
    params.sample_format = match codec_id {
        CodecId::PcmS16be | CodecId::PcmS16le => oxmpeg_core::sample_format::SampleFormat::S16,
        CodecId::PcmS24be | CodecId::PcmS32be => oxmpeg_core::sample_format::SampleFormat::S32,
        _ => oxmpeg_core::sample_format::SampleFormat::None,
    };
    params.channel_layout = match channels {
        1 => ChannelLayout::mono(),
        _ => ChannelLayout::stereo(),
    };
    let mut stream = Stream::new(0, params);
    stream.time_base = oxmpeg_core::rational::Rational::new(1, sample_rate as i32);
    stream
}

/// Write an AIFF file with one PCM packet and return its path.
fn write_aiff(dir: &TempDir, name: &str, codec_id: CodecId, pcm: &[u8]) -> String {
    let path = dir.path(name);
    let stream = audio_stream(codec_id, SAMPLE_RATE, CHANNELS);
    let mut out = OutputContext::create(&path, "aiff", &[stream]).unwrap();
    let mut packet = Packet::from_slice(pcm);
    packet.stream_index = 0;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();
    path
}

/// Read every packet payload of the first stream, concatenated.
fn demux_payload(path: &str) -> (Vec<u8>, Stream, oxmpeg_core::metadata::Metadata) {
    let mut input = InputContext::open(path).unwrap();
    let mut data = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => data.extend_from_slice(packet.data.data()),
            Err(Error::Eof) => break,
            Err(e) => panic!("demux {path} failed: {e}"),
        }
    }
    let stream = input.stream(0).unwrap().clone();
    (data, stream, input.metadata.clone())
}

fn has_tool(tool: &str) -> bool {
    Command::new(tool)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn aiff_formats_are_registered() {
    let demuxer = find_demuxer_by_name("aiff").expect("aiff demuxer not registered");
    assert_eq!(demuxer.descriptor().name, "aiff");
    assert_eq!(demuxer.descriptor().long_name, "Audio IFF");
    assert_eq!(demuxer.descriptor().extensions, "aif,aiff,afc,aifc");
    assert_eq!(demuxer.descriptor().mime_types, "audio/aiff");

    let muxer = find_muxer_by_name("aiff").expect("aiff muxer not registered");
    let desc = muxer.descriptor();
    assert_eq!(desc.name, "aiff");
    assert_eq!(desc.audio_codec, CodecId::PcmS16be);
    assert_eq!(desc.video_codec, CodecId::None);
    assert_eq!(desc.extensions, "aif,aiff,afc,aifc");

    for ext in ["aif", "aiff", "afc", "aifc"] {
        assert_eq!(
            guess_muxer_by_extension(ext).map(|f| f.descriptor().name),
            Some("aiff"),
            "extension {ext}"
        );
    }
}

#[test]
fn mux_demux_roundtrip_s16be() {
    let dir = TempDir::new("aiff_mux_s16be");
    let pcm_le = pcm_s16();
    let pcm_be = swap_s16(&pcm_le);
    let path = write_aiff(&dir, "s16be.aiff", CodecId::PcmS16be, &pcm_be);

    let (data, stream, _) = demux_payload(&path);
    assert_eq!(data, pcm_be, "PCM payload must survive the round-trip");
    assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16be);
    assert_eq!(stream.codec_params.sample_rate, SAMPLE_RATE);
    assert_eq!(
        stream.codec_params.channel_layout.nb_channels,
        CHANNELS as i32
    );
    assert_eq!(stream.duration, FRAMES as i64);
    assert_eq!(
        stream.time_base,
        oxmpeg_core::rational::Rational::new(1, 44100)
    );
}

#[test]
fn mux_demux_roundtrip_sowt() {
    let dir = TempDir::new("aiff_mux_sowt");
    let pcm = pcm_s16();
    // 'sowt' is little-endian PCM inside an AIFF-C container.
    let path = write_aiff(&dir, "sowt.aiff", CodecId::PcmS16le, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[8..12], b"AIFC", "sowt must use the AIFF-C form");
    assert!(
        bytes.windows(4).any(|w| w == b"sowt"),
        "missing sowt compression tag"
    );

    let (data, stream, _) = demux_payload(&path);
    assert_eq!(data, pcm);
    assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16le);
}

#[test]
fn mux_demux_roundtrip_s24be_s32be() {
    let dir = TempDir::new("aiff_mux_bits");
    for (codec_id, name, bytes_per_sample) in [
        (CodecId::PcmS24be, "s24be.aiff", 3usize),
        (CodecId::PcmS32be, "s32be.aiff", 4usize),
    ] {
        let pcm: Vec<u8> = (0..FRAMES * CHANNELS as usize * bytes_per_sample)
            .map(|i| (i * 7 % 251) as u8)
            .collect();
        let path = write_aiff(&dir, name, codec_id, &pcm);
        let (data, stream, _) = demux_payload(&path);
        assert_eq!(data, pcm, "{name}");
        assert_eq!(stream.codec_params.codec_id, codec_id, "{name}");
        assert_eq!(
            stream.codec_params.bits_per_coded_sample,
            (bytes_per_sample * 8) as u32,
            "{name}"
        );
    }
}

#[test]
fn metadata_chunks_roundtrip() {
    let dir = TempDir::new("aiff_metadata");
    let path = dir.path("meta.aiff");
    let stream = audio_stream(CodecId::PcmS16be, SAMPLE_RATE, CHANNELS);
    let metadata = vec![
        ("title".to_string(), "Oxmpeg tone".to_string()),
        ("author".to_string(), "FATE".to_string()),
        ("copyright".to_string(), "(c) oxmpeg".to_string()),
        ("comment".to_string(), "AIFF metadata".to_string()),
    ];
    let mut out =
        OutputContext::create_with_options(&path, "aiff", &[stream], &[], &metadata).unwrap();
    let packet = Packet::from_slice(&swap_s16(&pcm_s16()));
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    let (_, _, meta) = demux_payload(&path);
    assert_eq!(meta.get("title"), Some("Oxmpeg tone"));
    assert_eq!(meta.get("author"), Some("FATE"));
    assert_eq!(meta.get("copyright"), Some("(c) oxmpeg"));
    assert_eq!(meta.get("comment"), Some("AIFF metadata"));
}

#[test]
fn remux_wav_to_aiff() {
    let dir = TempDir::new("aiff_remux_wav");
    let wav_path = dir.path("input.wav");
    let pcm = pcm_s16();

    // Build the WAV input with the native WAV muxer.
    let wav_stream = audio_stream(CodecId::PcmS16le, SAMPLE_RATE, CHANNELS);
    let mut wav_out = OutputContext::create(&wav_path, "wav", &[wav_stream]).unwrap();
    wav_out.write_packet(&Packet::from_slice(&pcm)).unwrap();
    wav_out.finish().unwrap();

    // Remux it to AIFF as AIFC 'sowt' (the codec stays little-endian PCM).
    let mut input = InputContext::open(&wav_path).unwrap();
    let params = input.stream(0).unwrap().codec_params.clone();
    let aiff_path = dir.path("remuxed.aiff");
    let mut out = OutputContext::create(&aiff_path, "aiff", &[Stream::new(0, params)]).unwrap();
    loop {
        match input.read_packet() {
            Ok(packet) => out.write_packet(&packet).unwrap(),
            Err(Error::Eof) => break,
            Err(e) => panic!("wav demux failed: {e}"),
        }
    }
    out.finish().unwrap();

    let (data, _, _) = demux_payload(&aiff_path);
    assert_eq!(data, pcm, "WAV -> AIFF remux must preserve the PCM bytes");
}

/// Cross-check against the FFmpeg CLI when it is installed.
#[test]
fn ffmpeg_cross_check() {
    if !has_tool("ffmpeg") || !has_tool("ffprobe") {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        return;
    }
    let dir = TempDir::new("aiff_ffmpeg");
    let pcm_le = pcm_s16();
    let pcm_be = swap_s16(&pcm_le);
    let ours = write_aiff(&dir, "ours.aiff", CodecId::PcmS16be, &pcm_be);

    // ffprobe must describe the same stream.
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration_ts,time_base",
            "-of",
            "default=nw=1",
            ours.as_str(),
        ])
        .output()
        .unwrap();
    assert!(probe.status.success());
    let probe = String::from_utf8_lossy(&probe.stdout);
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

    // Decoded PCM must match the original little-endian samples bit-exactly.
    let decoded = Command::new("ffmpeg")
        .args(["-v", "error", "-i", ours.as_str(), "-f", "s16le", "-"])
        .output()
        .unwrap();
    assert!(decoded.status.success());
    assert_eq!(
        decoded.stdout, pcm_le,
        "ffmpeg-decoded PCM differs from the source samples"
    );

    // Demux an FFmpeg-generated AIFF and compare with FFmpeg's own decode.
    let raw_path = dir.path("raw.pcm");
    std::fs::write(&raw_path, &pcm_le).unwrap();
    let ref_path = dir.path("ffmpeg.aiff");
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
            raw_path.as_str(),
            "-c:a",
            "pcm_s16be",
            ref_path.as_str(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let (data, stream, _) = demux_payload(&ref_path);
    assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16be);
    assert_eq!(stream.codec_params.sample_rate, SAMPLE_RATE);
    // `-c:a copy -f s16be` emits the raw SSND payload, the same bytes the
    // demuxer hands out (no decode, no endian conversion).
    let expected = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            ref_path.as_str(),
            "-c:a",
            "copy",
            "-f",
            "s16be",
            "-",
        ])
        .output()
        .unwrap();
    assert!(expected.status.success());
    assert_eq!(
        data, expected.stdout,
        "demuxed FFmpeg AIFF PCM differs from ffmpeg's raw payload"
    );
}
