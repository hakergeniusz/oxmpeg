//! Round-trip tests for the WAV muxer, including RF64 output.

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
use oxmpeg_format::registry::DemuxerFactory;

use crate::demux::WavDemuxerFactory;
use crate::{Rf64Mode, WavMuxer};

fn temp_path(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "oxmpeg_wav_mux_{name}_{}_{}.wav",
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

fn mux_to_file(muxer: &mut WavMuxer, path: &Path, pcm: &[u8]) {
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
