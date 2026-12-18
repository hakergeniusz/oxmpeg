//! Round-trip tests for the WAV and Wave64 muxers, including RF64 output.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{DemuxerHeader, Stream};
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{DemuxerFactory, find_muxer_by_name, guess_muxer_by_extension};

use crate::demux::{
    W64_GUID_DATA, W64_GUID_FACT, W64_GUID_FMT, W64_GUID_RIFF, W64_GUID_WAVE, WavDemuxerFactory,
};
use crate::w64::W64Muxer;
use crate::{Rf64Mode, WavMuxer};

fn temp_path(name: &str) -> PathBuf {
    temp_path_ext(name, "wav")
}

fn temp_path_ext(name: &str, ext: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "oxmpeg_wav_mux_{name}_{}_{}.{ext}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn test_params() -> CodecParameters {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 48000;
    params.sample_format = SampleFormat::S16;
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = 16;
    params.block_align = 4;
    params
}

/// 8192 bytes of stereo s16le: 2048 samples.
fn test_pcm() -> Vec<u8> {
    (0..8192u32).map(|i| (i % 253) as u8).collect()
}

fn mux_to_file<M: Muxer>(muxer: &mut M, path: &Path, pcm: &[u8]) {
    let stream = Stream::new(0, test_params());
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

fn demux_file(path: &Path) -> (DemuxerHeader, Vec<u8>) {
    let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
    let mut demuxer = WavDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut pcm = Vec::new();
    while let Ok(p) = demuxer.read_packet(&mut io) {
        pcm.extend_from_slice(p.data.data());
    }
    (header, pcm)
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[test]
fn default_output_is_plain_riff() {
    let path = temp_path("riff");
    let pcm = test_pcm();
    mux_to_file(&mut WavMuxer::new(), &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32_at(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(u32_at(&bytes, 40) as usize, pcm.len());
    // No RF64 machinery in the default output.
    assert!(!bytes[..44].windows(4).any(|w| w == b"JUNK"));

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.sample_rate, 48000);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_always_writes_ds64() {
    let path = temp_path("rf64-always");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    assert_eq!(muxer.rf64, Rf64Mode::Always);
    assert_eq!(
        muxer.options(),
        [("rf64".to_string(), "always".to_string())]
    );
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(u32_at(&bytes, 4), u32::MAX);
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u32_at(&bytes, 16), 28);
    assert_eq!(u64_at(&bytes, 20), bytes.len() as u64 - 8); // riff size
    assert_eq!(u64_at(&bytes, 28), pcm.len() as u64); // data size
    assert_eq!(u64_at(&bytes, 36), pcm.len() as u64 / 4); // sample count
    assert_eq!(u32_at(&bytes, 44), 0); // table entries
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_auto_small_file_stays_riff() {
    let path = temp_path("rf64-auto-small");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "auto").unwrap();
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    // The reserved ds64 slot stays a JUNK chunk.
    assert_eq!(&bytes[36..40], b"JUNK");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(u32_at(&bytes, 76) as usize, pcm.len());

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_auto_converts_large_file() {
    // Fake a > 4 GiB data size: the conversion only depends on the
    // accumulated size and actually writing 4 GiB in a unit test is not an
    // option. The header rewrite itself is the RF64 always-mode layout.
    let path = temp_path("rf64-auto-large");
    let pcm = test_pcm();
    let stream = Stream::new(0, test_params());
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "auto").unwrap();
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.data_size = u64::from(u32::MAX) + 1;
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u64_at(&bytes, 28), u64::from(u32::MAX) + 1);
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);
    assert_eq!(&bytes[80..80 + pcm.len()], &pcm[..]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_option_rejects_unknown_value() {
    let mut muxer = WavMuxer::new();
    assert!(muxer.set_option("rf64", "sometimes").is_err());
    assert_eq!(muxer.rf64, Rf64Mode::Never);
    assert!(muxer.options().is_empty());
    // Unknown keys are ignored like the default Muxer::set_option().
    assert!(muxer.set_option("write_bext", "1").is_ok());
}

// --- Wave64 ---------------------------------------------------------------

fn w64_fmt_payload() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
    fmt.extend_from_slice(&2u16.to_le_bytes()); // channels
    fmt.extend_from_slice(&48000u32.to_le_bytes());
    fmt.extend_from_slice(&192000u32.to_le_bytes()); // byte rate
    fmt.extend_from_slice(&4u16.to_le_bytes()); // block align
    fmt.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    fmt
}

#[test]
fn w64_header_layout_and_round_trip() {
    let path = temp_path_ext("w64", "w64");
    let pcm = test_pcm();
    mux_to_file(&mut W64Muxer::new(), &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..16], &W64_GUID_RIFF);
    // FFmpeg patches the RIFF size field with the total file size.
    assert_eq!(u64_at(&bytes, 16), bytes.len() as u64);
    assert_eq!(&bytes[24..40], &W64_GUID_WAVE);
    assert_eq!(&bytes[40..56], &W64_GUID_FMT);
    // Wave64 chunk sizes include the 24-byte GUID + size header.
    assert_eq!(u64_at(&bytes, 56), 24 + 16);
    assert_eq!(&bytes[64..80], w64_fmt_payload().as_slice());
    assert_eq!(&bytes[80..96], &W64_GUID_DATA);
    assert_eq!(
        u64_at(&bytes, 96),
        (24 + pcm.len() as u64).next_multiple_of(8)
    );
    assert_eq!(&bytes[104..104 + pcm.len()], pcm.as_slice());
    assert_eq!(bytes.len() as u64, 104 + pcm.len() as u64);

    let (header, demuxed) = demux_file(&path);
    let params = &header.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::PcmS16le);
    assert_eq!(params.sample_rate, 48000);
    assert_eq!(params.channel_layout.nb_channels, 2);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn w64_fact_chunk_counts_samples_for_non_pcm() {
    let path = temp_path_ext("w64-fact", "w64");
    let mut params = CodecParameters::new(CodecId::PcmF32le, MediaType::Audio);
    params.sample_rate = 48000;
    params.sample_format = SampleFormat::Flt;
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = 32;
    params.block_align = 8;
    let mut stream = Stream::new(0, params);
    stream.time_base = oxmpeg_core::rational::Rational::new(1, 48000);

    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = W64Muxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&[0u8; 800]); // 100 stereo f32 samples
    pkt.pts = 0;
    pkt.duration = 100;
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    // fmt (40..80), fact (80..112), data (112..).
    assert_eq!(&bytes[80..96], &W64_GUID_FACT);
    assert_eq!(u64_at(&bytes, 96), 24 + 8);
    assert_eq!(u64_at(&bytes, 104), 100); // sample count
    assert_eq!(&bytes[112..128], &W64_GUID_DATA);

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].duration, 100);
    assert_eq!(demuxed, vec![0u8; 800]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn w64_muxer_is_registered() {
    assert!(find_muxer_by_name("w64").is_some());
    assert_eq!(
        guess_muxer_by_extension("w64").map(|f| f.descriptor().name),
        Some("w64")
    );
    let factory = find_muxer_by_name("w64").unwrap();
    let desc = factory.descriptor();
    assert_eq!(desc.long_name, "Sony Wave64");
    assert_eq!(desc.audio_codec, CodecId::PcmS16le);
    assert!(factory.create().is_ok());
}

/// Find a program on PATH; tests that need it skip when it is absent.
fn find_program(name: &str) -> Option<String> {
    let output = std::process::Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

#[test]
fn w64_matches_ffmpeg_and_ffprobe_accepts_it() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let pcm = test_pcm();
    let raw = temp_path_ext("w64-raw", "pcm");
    std::fs::write(&raw, &pcm).unwrap();

    let ours = temp_path_ext("w64-ours", "w64");
    mux_to_file(&mut W64Muxer::new(), &ours, &pcm);

    let theirs = temp_path_ext("w64-ffmpeg", "w64");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            raw.to_str().unwrap(),
            "-c:a",
            "pcm_s16le",
            theirs.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write Wave64");
    // The PCM writer is simple enough that the whole file is byte-identical.
    assert_eq!(
        std::fs::read(&ours).unwrap(),
        std::fs::read(&theirs).unwrap()
    );

    let output = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=nw=1",
            ours.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("codec_name=pcm_s16le"), "{stdout}");
    assert!(stdout.contains("sample_rate=48000"), "{stdout}");
    assert!(stdout.contains("channels=2"), "{stdout}");

    // And FFmpeg's decoder returns the exact PCM payload.
    let output = std::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            ours.to_str().unwrap(),
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .expect("run ffmpeg decode");
    assert!(output.status.success());
    assert_eq!(output.stdout, pcm);

    for path in [&raw, &ours, &theirs] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn w64_output_context_round_trip() {
    use oxmpeg_format::context::OutputContext;

    let path = temp_path_ext("w64-context", "w64");
    let pcm = test_pcm();
    {
        let stream = Stream::new(0, test_params());
        let mut out = OutputContext::create(path.to_str().unwrap(), "w64", &[stream]).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&pcm);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.sample_rate, 48000);
    assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 2);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}
