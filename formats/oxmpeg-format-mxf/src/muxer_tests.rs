//! Unit tests for the OP1a MXF muxer: registration, partition layout and
//! PCM round trips through the crate's demuxer.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{DemuxerHeader, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name, guess_muxer_by_extension};

use crate::muxer::MxfMuxer;

/// In-memory seekable I/O, shared with the test through an `Arc`.
struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                shared: Arc::clone(&shared),
                pos: 0,
            },
            shared,
        )
    }

    fn from_bytes(data: Vec<u8>) -> Self {
        Self {
            shared: Arc::new(Mutex::new(data)),
            pos: 0,
        }
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let shared = self.shared.lock().unwrap();
        let remaining = shared.len().saturating_sub(self.pos);
        let n = buf.len().min(remaining);
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        let end = self.pos + buf.len();
        if end > shared.len() {
            shared.resize(end, 0);
        }
        shared[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        let new_pos = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(off) => shared.len() as i64 + off,
            SeekFrom::Current(off) => self.pos as i64 + off,
        };
        self.pos = new_pos.max(0) as usize;
        Ok(self.pos as u64)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

// --- helpers --------------------------------------------------------------

fn pcm_params(codec: CodecId, sample_rate: u32, channels: i32) -> CodecParameters {
    let mut params = CodecParameters::new(codec, MediaType::Audio);
    params.sample_rate = sample_rate;
    params.channel_layout = ChannelLayout::unspec(channels);
    params
}

fn write_mxf(params: CodecParameters, chunks: &[Vec<u8>]) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = MxfMuxer::new();
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    for (i, chunk) in chunks.iter().enumerate() {
        let mut packet = Packet::from_slice(chunk);
        packet.pts = i as i64;
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

fn demux_mxf(data: Vec<u8>) -> (DemuxerHeader, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(MemoryIo::from_bytes(data)));
    let factory = find_demuxer_by_name("mxf").expect("mxf demuxer");
    let mut demuxer = factory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        packets.push(packet);
    }
    (header, packets)
}

/// Walk top-level KLVs, returning `(offset, key, value length)`.
fn walk_klvs(data: &[u8]) -> Vec<(usize, [u8; 16], u64)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 17 <= data.len() {
        let key: [u8; 16] = data[pos..pos + 16].try_into().unwrap();
        let first = data[pos + 16];
        let (len, llen) = if first & 0x80 == 0 {
            (u64::from(first), 1usize)
        } else {
            let n = (first & 0x7f) as usize;
            let mut v = 0u64;
            for b in &data[pos + 17..pos + 17 + n] {
                v = (v << 8) | u64::from(*b);
            }
            (v, 1 + n)
        };
        let value = pos + 16 + llen;
        out.push((pos, key, len));
        pos = value + len as usize;
    }
    out
}

fn rip_footer_offset(data: &[u8]) -> u64 {
    let total = u32::from_be_bytes(data[data.len() - 4..].try_into().unwrap()) as usize;
    assert_eq!(total, 57, "one header, one body and one footer entry");
    let end = data.len() - 4;
    u64::from_be_bytes(data[end - 8..end].try_into().unwrap())
}

fn pcm_bytes(samples: usize, channels: usize, bytes_per_sample: usize) -> Vec<u8> {
    (0..samples * channels * bytes_per_sample)
        .map(|i| (i * 37 % 251) as u8)
        .collect()
}

// --- tests ----------------------------------------------------------------

#[test]
fn muxer_is_registered() {
    let factory = find_muxer_by_name("mxf").expect("mxf muxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "mxf");
    assert_eq!(desc.extensions, "mxf");
    assert_eq!(desc.mime_types, "application/mxf");
    assert_eq!(desc.audio_codec, CodecId::PcmS16le);
    assert!(factory.create().is_ok());
    assert_eq!(
        guess_muxer_by_extension("mxf").map(|f| f.descriptor().name),
        Some("mxf")
    );
}

#[test]
fn pcm_s16_roundtrip_through_demuxer() {
    let chunks: Vec<Vec<u8>> = vec![
        pcm_bytes(1024, 2, 2),
        pcm_bytes(1024, 2, 2),
        pcm_bytes(512, 2, 2),
    ];
    let expected: Vec<u8> = chunks.concat();
    let data = write_mxf(pcm_params(CodecId::PcmS16le, 48_000, 2), &chunks);

    let (header, packets) = demux_mxf(data);
    assert_eq!(header.streams.len(), 1);
    let stream = &header.streams[0];
    assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16le);
    assert_eq!(stream.codec_params.media_type, MediaType::Audio);
    assert_eq!(stream.codec_params.sample_rate, 48_000);
    assert_eq!(stream.codec_params.channel_layout.nb_channels, 2);
    assert_eq!(stream.duration, 2560);

    let got: Vec<u8> = packets
        .iter()
        .flat_map(|p| p.data.data().to_vec())
        .collect();
    assert_eq!(got, expected, "PCM payload must round-trip bit-exactly");
    let samples: i64 = packets.iter().map(|p| p.duration).sum();
    assert_eq!(samples, 2560);
}

#[test]
fn pcm_s24_and_s32_roundtrip() {
    for (codec, bps) in [(CodecId::PcmS24le, 3usize), (CodecId::PcmS32le, 4)] {
        let chunks = vec![pcm_bytes(320, 2, bps)];
        let expected: Vec<u8> = chunks.concat();
        let data = write_mxf(pcm_params(codec, 96_000, 2), &chunks);

        let (header, packets) = demux_mxf(data);
        assert_eq!(header.streams[0].codec_params.codec_id, codec);
        assert_eq!(header.streams[0].codec_params.sample_rate, 96_000);
        let got: Vec<u8> = packets
            .iter()
            .flat_map(|p| p.data.data().to_vec())
            .collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn header_is_rewritten_closed_and_partitions_agree() {
    let data = write_mxf(
        pcm_params(CodecId::PcmS16le, 48_000, 1),
        &[pcm_bytes(480, 1, 2)],
    );
    let klvs = walk_klvs(&data);

    let (header_off, header_key, _) = klvs[0];
    assert_eq!(header_off, 0);
    assert_eq!(header_key[13], 2, "header partition");
    assert_eq!(header_key[14], 4, "header partition is ClosedComplete");

    let body = klvs
        .iter()
        .find(|(_, key, _)| key[13] == 3)
        .expect("body partition");
    let footer = klvs
        .iter()
        .find(|(_, key, _)| key[13] == 4)
        .expect("footer partition");
    assert_eq!(body.0 % 512, 0);
    assert_eq!(footer.0 % 512, 0);

    let footer_offset = rip_footer_offset(&data);
    assert_eq!(footer_offset, footer.0 as u64);
    for off in [header_off as u64, body.0 as u64, footer.0 as u64] {
        let field = &data[off as usize + 44..off as usize + 52];
        let value = u64::from_be_bytes(field.try_into().unwrap());
        assert_eq!(value, footer_offset, "FooterPartition at {off}");
    }
    // ThisPartition must equal the partition offset (the demuxer enforces it).
    for off in [header_off as u64, body.0 as u64, footer.0 as u64] {
        let field = &data[off as usize + 28..off as usize + 36];
        assert_eq!(u64::from_be_bytes(field.try_into().unwrap()), off);
    }

    let rip = klvs.last().unwrap();
    assert_eq!(
        rip.1,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x11,
            0x01, 0x00
        ]
    );
    assert_eq!(rip.0 as u64 + 16 + 1 + rip.2, data.len() as u64);
}

#[test]
fn rejects_non_pcm_and_misaligned_packets() {
    let (io, _shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = MxfMuxer::new();
    let video = CodecParameters::new(CodecId::Mpeg2video, MediaType::Video);
    assert_eq!(
        muxer.write_header(&mut io, &[Stream::new(0, video)]).err(),
        Some(Error::InvalidArgument)
    );

    let mut muxer = MxfMuxer::new();
    muxer
        .write_header(
            &mut io,
            &[Stream::new(0, pcm_params(CodecId::PcmS16le, 48_000, 2))],
        )
        .unwrap();
    // 3 bytes is not a whole stereo 16-bit frame.
    assert_eq!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(&[1, 2, 3]))
            .err(),
        Some(Error::InvalidArgument)
    );
    muxer.write_trailer(&mut io).unwrap();
    // A second trailer call is a no-op.
    muxer.write_trailer(&mut io).unwrap();
}
