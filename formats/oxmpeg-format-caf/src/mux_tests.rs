//! Round-trip tests for the CAF muxer and demuxer.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader, Stream};
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::muxer::Muxer;

use crate::CafMuxer;
use crate::demux::CafDemuxer;

fn temp_path(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "oxmpeg_caf_{name}_{}_{}.caf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn test_params(codec_id: CodecId, block_align: u32) -> CodecParameters {
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);
    params.sample_rate = 44100;
    params.sample_format = match codec_id {
        CodecId::PcmS16le => SampleFormat::S16,
        CodecId::PcmS32le => SampleFormat::S32,
        CodecId::PcmF32le => SampleFormat::Flt,
        _ => SampleFormat::None,
    };
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = block_align * 8 / 2;
    params.block_align = block_align;
    params
}

/// Deterministic payload, a multiple of every supported block align, longer
/// than one 4096-byte packet so framing is exercised.
fn test_pcm(block_align: usize) -> Vec<u8> {
    let len = 4096 * 3 + 512;
    assert_eq!(len % block_align, 0);
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn mux_to_file(muxer: &mut CafMuxer, path: &Path, params: CodecParameters, pcm: &[u8]) {
    let stream = Stream::new(0, params);
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::from_slice(pcm);
    pkt.stream_index = 0;
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

fn demux_file(path: &Path) -> (DemuxerHeader, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
    let mut demuxer = CafDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet(&mut io) {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    (header, packets)
}

fn collect_pcm(packets: &[Packet]) -> Vec<u8> {
    packets
        .iter()
        .flat_map(|p| p.data.data().to_vec())
        .collect()
}

fn check_roundtrip(codec_id: CodecId, block_align: u32) {
    let path = temp_path(codec_id.name());
    let pcm = test_pcm(block_align as usize);
    mux_to_file(
        &mut CafMuxer::new(),
        &path,
        test_params(codec_id, block_align),
        &pcm,
    );

    let (header, packets) = demux_file(&path);
    assert_eq!(header.streams.len(), 1);
    let params = &header.streams[0].codec_params;
    assert_eq!(params.codec_id, codec_id);
    assert_eq!(params.sample_rate, 44100);
    assert_eq!(params.channel_layout.nb_channels, 2);
    assert_eq!(params.block_align, block_align);
    assert_eq!(
        header.streams[0].duration,
        (pcm.len() / block_align as usize) as i64
    );
    // FFmpeg frames at most CAF_MAX_PKT_SIZE bytes per packet.
    assert!(packets.iter().all(|p| p.data.data().len() <= 4096));
    assert_eq!(collect_pcm(&packets), pcm);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn roundtrip_pcm_s16le() {
    check_roundtrip(CodecId::PcmS16le, 4);
}

#[test]
fn roundtrip_pcm_s32le() {
    check_roundtrip(CodecId::PcmS32le, 8);
}

#[test]
fn roundtrip_pcm_f32le() {
    check_roundtrip(CodecId::PcmF32le, 8);
}

fn u32_be_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_be_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_be_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[test]
fn header_layout_matches_ffmpeg() {
    let path = temp_path("layout");
    let pcm = test_pcm(4);
    mux_to_file(
        &mut CafMuxer::new(),
        &path,
        test_params(CodecId::PcmS16le, 4),
        &pcm,
    );
    let bytes = std::fs::read(&path).unwrap();

    assert_eq!(&bytes[0..4], b"caff");
    assert_eq!(&bytes[4..6], &1u16.to_be_bytes()); // version
    assert_eq!(&bytes[6..8], &0u16.to_be_bytes()); // flags

    assert_eq!(&bytes[8..12], b"desc");
    assert_eq!(u64_be_at(&bytes, 12), 32);
    assert_eq!(
        f64::from_bits(u64_be_at(&bytes, 20)),
        44100.0,
        "sample rate is a big-endian f64"
    );
    assert_eq!(&bytes[28..32], b"lpcm");
    assert_eq!(u32_be_at(&bytes, 32), 2, "little-endian integer flag");
    assert_eq!(u32_be_at(&bytes, 36), 4, "bytes per packet = block align");
    assert_eq!(u32_be_at(&bytes, 40), 1, "frames per packet");
    assert_eq!(u32_be_at(&bytes, 44), 2, "channels");
    assert_eq!(u32_be_at(&bytes, 48), 16, "bits per channel");

    // chan chunk: stereo layout tag, no bitmap, no descriptions.
    assert_eq!(&bytes[52..56], b"chan");
    assert_eq!(u64_be_at(&bytes, 56), 12);
    assert_eq!(u32_be_at(&bytes, 64), (101 << 16) | 2);
    assert_eq!(u32_be_at(&bytes, 68), 0);
    assert_eq!(u32_be_at(&bytes, 72), 0);

    // data chunk: patched size (payload + 4-byte edit count) and edit count.
    assert_eq!(&bytes[76..80], b"data");
    assert_eq!(u64_be_at(&bytes, 80), pcm.len() as u64 + 4);
    assert_eq!(u32_be_at(&bytes, 88), 0, "edit count");
    assert_eq!(&bytes[92..], &pcm[..]);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn float_header_uses_float_flag() {
    let path = temp_path("float-layout");
    mux_to_file(
        &mut CafMuxer::new(),
        &path,
        test_params(CodecId::PcmF32le, 8),
        &test_pcm(8),
    );
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(u32_be_at(&bytes, 32), 3, "float | little-endian");
    assert_eq!(u32_be_at(&bytes, 36), 8);
    assert_eq!(u32_be_at(&bytes, 48), 32);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn metadata_roundtrips_through_info_chunk() {
    let path = temp_path("metadata");
    let pcm = test_pcm(4);
    let mut muxer = CafMuxer::new();
    muxer.set_metadata("title", "Hello").unwrap();
    muxer.set_metadata("artist", "Oxmpeg").unwrap();
    mux_to_file(&mut muxer, &path, test_params(CodecId::PcmS16le, 4), &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.windows(4).any(|w| w == b"info"));

    let (header, packets) = demux_file(&path);
    assert_eq!(header.metadata.get("title"), Some("Hello"));
    assert_eq!(header.metadata.get("artist"), Some("Oxmpeg"));
    assert_eq!(collect_pcm(&packets), pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn unsupported_codec_is_rejected() {
    let path = temp_path("unsupported");
    let stream = Stream::new(0, CodecParameters::new(CodecId::PcmAlaw, MediaType::Audio));
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let err = CafMuxer::new()
        .write_header(&mut io, &[stream])
        .unwrap_err();
    assert_eq!(err, Error::InvalidArgument);
    let _ = std::fs::remove_file(&path);
}

/// Hand-build a CAF file with a `pakt` chunk after the data payload.
fn build_caf_with_pakt(pcm: &[u8], pakt: (u64, u64, u32, u32)) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"caff");
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(b"desc");
    out.extend_from_slice(&32u64.to_be_bytes());
    out.extend_from_slice(&44100f64.to_bits().to_be_bytes());
    out.extend_from_slice(b"lpcm");
    out.extend_from_slice(&2u32.to_be_bytes()); // little-endian integer
    out.extend_from_slice(&4u32.to_be_bytes()); // bytes per packet
    out.extend_from_slice(&1u32.to_be_bytes()); // frames per packet
    out.extend_from_slice(&2u32.to_be_bytes()); // channels
    out.extend_from_slice(&16u32.to_be_bytes()); // bits
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u64 + 4).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(pcm);
    out.extend_from_slice(b"pakt");
    out.extend_from_slice(&24u64.to_be_bytes());
    out.extend_from_slice(&pakt.0.to_be_bytes());
    out.extend_from_slice(&pakt.1.to_be_bytes());
    out.extend_from_slice(&pakt.2.to_be_bytes());
    out.extend_from_slice(&pakt.3.to_be_bytes());
    out
}

#[test]
fn pakt_sets_duration_and_priming() {
    let path = temp_path("pakt");
    let pcm = test_pcm(4);
    let frames = (pcm.len() / 4) as u64;
    let priming = 100u32;
    let file = build_caf_with_pakt(&pcm, (frames, frames - u64::from(priming), priming, 0));
    std::fs::write(&path, &file).unwrap();

    let (header, packets) = demux_file(&path);
    let stream = &header.streams[0];
    assert_eq!(stream.duration, (frames - u64::from(priming)) as i64);
    // The first packet starts before zero: priming is signalled, not trimmed.
    assert_eq!(packets[0].pts, -i64::from(priming));
    assert_eq!(collect_pcm(&packets), pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn unknown_chunks_are_skipped() {
    let path = temp_path("unknown");
    let pcm = test_pcm(4);
    let mut file = Vec::new();
    file.extend_from_slice(b"caff");
    file.extend_from_slice(&1u16.to_be_bytes());
    file.extend_from_slice(&0u16.to_be_bytes());
    file.extend_from_slice(b"desc");
    file.extend_from_slice(&32u64.to_be_bytes());
    file.extend_from_slice(&44100f64.to_bits().to_be_bytes());
    file.extend_from_slice(b"lpcm");
    file.extend_from_slice(&2u32.to_be_bytes());
    file.extend_from_slice(&4u32.to_be_bytes());
    file.extend_from_slice(&1u32.to_be_bytes());
    file.extend_from_slice(&2u32.to_be_bytes());
    file.extend_from_slice(&16u32.to_be_bytes());
    // Unknown chunk between desc and data.
    file.extend_from_slice(b"junk");
    file.extend_from_slice(&7u64.to_be_bytes());
    file.extend_from_slice(b"garbage");
    file.extend_from_slice(b"data");
    file.extend_from_slice(&(pcm.len() as u64 + 4).to_be_bytes());
    file.extend_from_slice(&0u32.to_be_bytes());
    file.extend_from_slice(&pcm);
    std::fs::write(&path, &file).unwrap();

    let (_, packets) = demux_file(&path);
    assert_eq!(collect_pcm(&packets), pcm);
    let _ = std::fs::remove_file(&path);
}
