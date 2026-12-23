// Unit tests for the AVI muxer: RIFF layout, header fields, the idx1 index,
// trailer patches and the WAV/BMP stream format writers.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension};

use super::AviMuxer;

// ---------------------------------------------------------------------------
// In-memory seekable/streaming IO
// ---------------------------------------------------------------------------

struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
    seekable: bool,
}

impl MemoryIo {
    fn new(seekable: bool) -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                shared: Arc::clone(&shared),
                pos: 0,
                seekable,
            },
            shared,
        )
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
        if !self.seekable {
            return Err(Error::PatchwelcomeNotImplemented);
        }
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
        self.seekable
    }
}

// ---------------------------------------------------------------------------
// Stream and file builders
// ---------------------------------------------------------------------------

fn video_stream(
    codec_id: CodecId,
    codec_tag: u32,
    width: u32,
    height: u32,
    time_base: Rational,
) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Video);
    params.width = width;
    params.height = height;
    params.codec_tag = codec_tag;
    params.bits_per_coded_sample = 24;
    let mut stream = Stream::new(0, params);
    stream.time_base = time_base;
    stream
}

fn pcm_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 48000;
    params.channel_layout = ChannelLayout::unspec(2);
    params.block_align = 4;
    params.bit_rate = 48000 * 4 * 8;
    params.bits_per_coded_sample = 16;
    params.codec_tag = 1;
    let mut stream = Stream::new(1, params);
    stream.time_base = Rational::new(1, 48000);
    stream
}

fn mux_to_vec_with(streams: &[Stream], packets: &[Packet], seekable: bool) -> Vec<u8> {
    let (io, shared) = MemoryIo::new(seekable);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    muxer.write_header(&mut io, streams).unwrap();
    for packet in packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

fn mux_to_vec(streams: &[Stream], packets: &[Packet]) -> Vec<u8> {
    mux_to_vec_with(streams, packets, true)
}

/// Mux with muxer options applied before the header is written.
fn mux_to_vec_options(streams: &[Stream], packets: &[Packet], options: &[(&str, &str)]) -> Vec<u8> {
    let (io, shared) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    for (key, value) in options {
        muxer.set_option(key, value).unwrap();
    }
    muxer.write_header(&mut io, streams).unwrap();
    for packet in packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

fn packet(stream_index: usize, payload: &[u8], key: bool, dts: i64) -> Packet {
    let mut packet = Packet::from_slice(payload);
    packet.stream_index = stream_index;
    packet.dts = dts;
    packet.pts = dts;
    packet.duration = 1;
    if key {
        packet.flags |= PacketFlags::KEY;
    }
    packet
}

// ---------------------------------------------------------------------------
// RIFF chunk walking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Chunk {
    tag: [u8; 4],
    /// Offset of the chunk header.
    start: usize,
    size: u32,
    /// Offset of the chunk payload.
    payload: usize,
}

impl Chunk {
    fn end(&self) -> usize {
        self.payload + self.size as usize + (self.size as usize & 1)
    }
}

fn walk(bytes: &[u8], start: usize, end: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let tag = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        let payload = pos + 8;
        let chunk = Chunk {
            tag,
            start: pos,
            size,
            payload,
        };
        if chunk.end() > end {
            break;
        }
        chunks.push(chunk);
        pos = chunk.end();
    }
    chunks
}

fn find(chunks: &[Chunk], tag: &[u8; 4]) -> Option<Chunk> {
    chunks.iter().copied().find(|c| &c.tag == tag)
}

fn find_all(chunks: &[Chunk], tag: &[u8; 4]) -> Vec<Chunk> {
    chunks.iter().copied().filter(|c| &c.tag == tag).collect()
}

fn le_u16(bytes: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap())
}

fn le_u32(bytes: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
}

/// Walk the top level and return (hdrl contents, movi contents, idx1 chunk).
fn parse_top(bytes: &[u8]) -> (Vec<Chunk>, Vec<Chunk>, Chunk) {
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(le_u32(bytes, 4) as usize, bytes.len() - 8);
    assert_eq!(&bytes[8..12], b"AVI ");
    let top = walk(bytes, 12, bytes.len());
    let hdrl = top.iter().find(|c| c.tag == *b"LIST").copied().unwrap();
    assert_eq!(&bytes[hdrl.payload..hdrl.payload + 4], b"hdrl");
    let hdrl_chunks = walk(bytes, hdrl.payload + 4, hdrl.end());
    let movi = top
        .iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
        .copied()
        .unwrap();
    assert_eq!(&bytes[movi.payload..movi.payload + 4], b"movi");
    let movi_chunks = walk(bytes, movi.payload + 4, movi.end());
    let idx1 = find(&top, b"idx1").unwrap();
    (hdrl_chunks, movi_chunks, idx1)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn riff_layout_video_and_audio() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let packets = [
        packet(0, &[1, 2, 3, 4, 5], true, 0),
        packet(1, &[0u8; 16], false, 0),
        packet(0, &[6, 7, 8, 9], true, 1),
        packet(1, &[0u8; 8], false, 16),
    ];
    let bytes = mux_to_vec(&streams, &packets);
    let (hdrl, movi, idx1) = parse_top(&bytes);

    // hdrl: avih, two strl lists, the odml JUNK.
    assert!(find(&hdrl, b"avih").is_some());
    let strls = find_all(&hdrl, b"LIST");
    assert_eq!(strls.len(), 2);
    for strl in &strls {
        assert_eq!(&bytes[strl.payload..strl.payload + 4], b"strl");
        let inner = walk(&bytes, strl.payload + 4, strl.end());
        assert!(find(&inner, b"strh").is_some());
        assert!(find(&inner, b"strf").is_some());
        assert!(find(&inner, b"JUNK").is_some());
    }
    assert!(find(&hdrl, b"JUNK").is_some(), "odml placeholder");

    // movi holds four chunks: 00dc, 01wb, 00dc, 01wb.
    assert_eq!(movi.len(), 4);
    assert_eq!(&movi[0].tag, b"00dc");
    assert_eq!(movi[0].size, 5);
    assert_eq!(&movi[1].tag, b"01wb");
    assert_eq!(movi[1].size, 16);
    assert_eq!(&movi[2].tag, b"00dc");
    assert_eq!(&movi[3].tag, b"01wb");

    // idx1 has one 16-byte entry per chunk.
    assert_eq!(idx1.size, 4 * 16);
    // The movi LIST size covers 'movi' plus every chunk.
    let top = walk(&bytes, 12, bytes.len());
    let movi_list = top
        .iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
        .unwrap();
    assert_eq!(
        movi_list.size as usize,
        4 + movi
            .iter()
            .map(|c| 8 + c.size as usize + (c.size as usize & 1))
            .sum::<usize>()
    );
}

#[test]
fn avih_fields() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            32,
            24,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let packets = [
        packet(0, &[1, 2, 3, 4], true, 0),
        packet(0, &[5, 6, 7, 8], true, 1),
        packet(1, &[0u8; 4], false, 0),
    ];
    let bytes = mux_to_vec(&streams, &packets);
    let (hdrl, _, _) = parse_top(&bytes);
    let avih = find(&hdrl, b"avih").unwrap();
    assert_eq!(avih.size, 56);
    let p = avih.payload;
    assert_eq!(le_u32(&bytes, p), 40_000, "dwMicroSecPerFrame");
    // Video bit_rate 0 + audio 1.536 Mbit/s -> 192000 bytes/s.
    assert_eq!(le_u32(&bytes, p + 4), 192_000, "dwMaxBytesPerSec");
    assert_eq!(le_u32(&bytes, p + 8), 0, "dwPaddingGranularity");
    assert_eq!(le_u32(&bytes, p + 12), 0x910, "dwFlags");
    assert_eq!(le_u32(&bytes, p + 16), 2, "dwTotalFrames patched");
    assert_eq!(le_u32(&bytes, p + 20), 0, "dwInitialFrames");
    assert_eq!(le_u32(&bytes, p + 24), 2, "dwStreams");
    assert_eq!(le_u32(&bytes, p + 28), 1024 * 1024);
    assert_eq!(le_u32(&bytes, p + 32), 32, "width");
    assert_eq!(le_u32(&bytes, p + 36), 24, "height");
}

#[test]
fn strh_fields_and_counters() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let packets = [
        packet(0, &[1, 2, 3, 4, 5], true, 0),
        packet(1, &[0u8; 16], false, 0),
        packet(0, &[6, 7, 8], true, 1),
        packet(1, &[0u8; 12], false, 16),
    ];
    let bytes = mux_to_vec(&streams, &packets);
    let (hdrl, _, _) = parse_top(&bytes);
    let strls = find_all(&hdrl, b"LIST");
    let video_strh = {
        let inner = walk(&bytes, strls[0].payload + 4, strls[0].end());
        find(&inner, b"strh").unwrap()
    };
    let audio_strh = {
        let inner = walk(&bytes, strls[1].payload + 4, strls[1].end());
        find(&inner, b"strh").unwrap()
    };
    assert_eq!(video_strh.size, 56);
    let v = video_strh.payload;
    assert_eq!(&bytes[v..v + 4], b"vids");
    assert_eq!(le_u32(&bytes, v + 4), u32::from_le_bytes(*b"FMP4"));
    assert_eq!(le_u32(&bytes, v + 20), 1, "scale");
    assert_eq!(le_u32(&bytes, v + 24), 25, "rate");
    assert_eq!(le_u32(&bytes, v + 32), 2, "dwLength = packet count");
    assert_eq!(
        le_u32(&bytes, v + 36),
        5,
        "dwSuggestedBufferSize = max size"
    );
    assert_eq!(le_u32(&bytes, v + 40), u32::MAX, "quality -1");
    assert_eq!(le_u32(&bytes, v + 44), 0, "sample size");
    assert_eq!(le_u16(&bytes, v + 52), 16, "rcFrame right");
    assert_eq!(le_u16(&bytes, v + 54), 16, "rcFrame bottom");

    let a = audio_strh.payload;
    assert_eq!(&bytes[a..a + 4], b"auds");
    assert_eq!(le_u32(&bytes, a + 4), 1, "audio handler");
    assert_eq!(le_u32(&bytes, a + 20), 1, "scale");
    assert_eq!(le_u32(&bytes, a + 24), 48000, "rate");
    assert_eq!(le_u32(&bytes, a + 32), 7, "dwLength = bytes / block_align");
    assert_eq!(le_u32(&bytes, a + 44), 4, "sample size");
}

#[test]
fn vprp_video_properties_header() {
    let mut video = video_stream(
        CodecId::Rawvideo,
        u32::from_le_bytes(*b"I420"),
        16,
        16,
        Rational::new(1, 25),
    );
    video.sample_aspect_ratio = Rational::new(4, 3);
    let streams = [video, pcm_stream()];
    let packets = [packet(0, &[0u8; 384], true, 0)];
    let bytes = mux_to_vec(&streams, &packets);
    let (hdrl, _, _) = parse_top(&bytes);
    let strls = find_all(&hdrl, b"LIST");

    // Video stream: vprp after strf, strn and the odml JUNK placeholder.
    let video_inner = walk(&bytes, strls[0].payload + 4, strls[0].end());
    let vprp = find(&video_inner, b"vprp").expect("video vprp");
    assert_eq!(vprp.size, 68, "9 header words + 8 words per field");
    let p = vprp.payload;
    assert_eq!(le_u32(&bytes, p), 0, "video format unknown");
    assert_eq!(le_u32(&bytes, p + 4), 0, "video standard unknown");
    assert_eq!(le_u32(&bytes, p + 8), 25, "frame rate");
    assert_eq!(le_u32(&bytes, p + 12), 16, "frame width");
    assert_eq!(le_u32(&bytes, p + 16), 16, "frame height");
    assert_eq!(le_u16(&bytes, p + 20), 3, "aspect denominator");
    assert_eq!(le_u16(&bytes, p + 22), 4, "aspect numerator");
    assert_eq!(le_u32(&bytes, p + 24), 16, "active width");
    assert_eq!(le_u32(&bytes, p + 28), 16, "active height");
    assert_eq!(le_u32(&bytes, p + 32), 1, "fields per frame");
    assert_eq!(le_u32(&bytes, p + 36), 16, "compressed height");
    assert_eq!(le_u32(&bytes, p + 40), 16, "compressed width");
    assert_eq!(le_u32(&bytes, p + 44), 16, "valid height");
    assert_eq!(le_u32(&bytes, p + 48), 16, "valid width");
    for offset in [52, 56, 60, 64] {
        assert_eq!(le_u32(&bytes, p + offset), 0, "offset at {offset}");
    }

    // Audio streams never get a vprp.
    let audio_inner = walk(&bytes, strls[1].payload + 4, strls[1].end());
    assert!(find(&audio_inner, b"vprp").is_none());

    // Without a sample aspect ratio the chunk is omitted, like FFmpeg.
    let streams = [video_stream(
        CodecId::Rawvideo,
        u32::from_le_bytes(*b"I420"),
        16,
        16,
        Rational::new(1, 25),
    )];
    let bytes = mux_to_vec(&streams, &[packet(0, &[0u8; 384], true, 0)]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find(&hdrl, b"LIST").unwrap();
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    assert!(find(&inner, b"vprp").is_none());
}

#[test]
fn idx1_entries_follow_movi_order() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let packets = [
        packet(0, &[1, 2, 3], true, 0),
        packet(1, &[0u8; 8], false, 0),
        packet(0, &[4, 5], true, 1),
        packet(1, &[0u8; 6], false, 8),
    ];
    let bytes = mux_to_vec(&streams, &packets);
    let (_, movi, idx1) = parse_top(&bytes);
    let entries: Vec<(u32, u32, u32, u32)> = (0..4)
        .map(|i| {
            let p = idx1.payload + i * 16;
            (
                le_u32(&bytes, p),
                le_u32(&bytes, p + 4),
                le_u32(&bytes, p + 8),
                le_u32(&bytes, p + 12),
            )
        })
        .collect();
    assert_eq!(&entries[0].0.to_le_bytes(), b"00dc");
    assert_eq!(entries[0].1, 0x10, "keyframe flag");
    assert_eq!(entries[0].3, 3, "len");
    assert_eq!(&entries[1].0.to_le_bytes(), b"01wb");
    assert_eq!(entries[1].1, 0, "audio has no key flag");
    assert_eq!(entries[1].3, 8);
    assert_eq!(&entries[2].0.to_le_bytes(), b"00dc");
    assert_eq!(&entries[3].0.to_le_bytes(), b"01wb");
    // pos is relative to the 'movi' fourcc; the first chunk tag sits at +4.
    assert_eq!(entries[0].2, 4);
    for pair in entries.windows(2) {
        assert!(pair[0].2 < pair[1].2, "positions strictly increase");
    }
    // Entries point at the actual chunk headers inside movi: `pos` is relative
    // to the 'movi' fourcc.
    let top = walk(&bytes, 12, bytes.len());
    let movi_list = top
        .iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
        .unwrap();
    for (i, entry) in entries.iter().enumerate() {
        assert_eq!(
            u64::from(entry.2),
            movi[i].start as u64 - movi_list.payload as u64
        );
    }
}

#[test]
fn odd_sized_chunks_are_padded() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let bytes = mux_to_vec(
        &streams,
        &[packet(0, &[1, 2, 3], true, 0), packet(0, &[4, 5], true, 1)],
    );
    let (_, movi, idx1) = parse_top(&bytes);
    assert_eq!(movi[0].size, 3);
    // header + 3 bytes + 1 pad byte
    assert_eq!(movi[1].start, movi[0].start + 8 + 4);
    // the pad byte is zero
    assert_eq!(bytes[movi[0].payload + 3], 0);
    assert_eq!(idx1.size, 2 * 16);
}

// ---------------------------------------------------------------------------
// movi alignment (movi_alignment option)
// ---------------------------------------------------------------------------

#[test]
fn movi_alignment_pads_movi_and_idx1() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    // Odd and even payloads exercise the per-chunk pad byte too.
    let packets = [
        packet(0, &[1, 2, 3, 4, 5], true, 0),
        packet(1, &[0u8; 16], false, 0),
        packet(0, &[6, 7, 8], true, 1),
        packet(1, &[0u8; 8], false, 16),
    ];

    for alignment in [512usize, 2048, 4096] {
        let value = alignment.to_string();
        let bytes = mux_to_vec_options(&streams, &packets, &[("movi_alignment", value.as_str())]);
        assert_eq!(le_u32(&bytes, 4) as usize, bytes.len() - 8, "RIFF size");
        let top = walk(&bytes, 12, bytes.len());
        let movi_list = top
            .iter()
            .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
            .unwrap();
        assert_eq!(
            movi_list.start % alignment,
            0,
            "movi LIST at {} is not {alignment}-aligned",
            movi_list.start
        );
        let idx1 = find(&top, b"idx1").unwrap();
        assert_eq!(
            idx1.start % alignment,
            0,
            "idx1 at {} is not {alignment}-aligned",
            idx1.start
        );

        // A JUNK filler directly precedes movi and another one precedes idx1.
        let header_junk = find_all(&top, b"JUNK")
            .into_iter()
            .find(|c| c.payload + c.size as usize == movi_list.start)
            .expect("alignment JUNK directly before movi");
        assert!(header_junk.size > 0);
        let trailer_junk = top
            .iter()
            .find(|c| c.end() == idx1.start)
            .expect("a chunk directly before idx1");
        assert_eq!(trailer_junk.tag, *b"JUNK", "idx1 is preceded by JUNK");

        // Alignment does not disturb the payload chunks or the index.
        let movi = walk(&bytes, movi_list.payload + 4, movi_list.end());
        assert_eq!(movi.len(), packets.len());
        assert_eq!(idx1.size, packets.len() as u32 * 16);
    }
}

#[test]
fn movi_alignment_pads_when_only_the_junk_header_is_needed() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        u32::from_le_bytes(*b"FMP4"),
        16,
        16,
        Rational::new(1, 25),
    )];
    let packets = [packet(0, &[1, 2, 3], true, 0), packet(0, &[4, 5], true, 1)];

    // The header bytes do not depend on `movi_alignment`, so the movi LIST
    // offset of the unaligned output is exactly where the alignment JUNK
    // starts. With alignment = that offset + 8 the 8-byte JUNK header alone
    // reaches the boundary: `(pos + 8) % alignment == 0`, payload 0.
    let plain = mux_to_vec(&streams, &packets);
    let plain_top = walk(&plain, 12, plain.len());
    let plain_movi = plain_top
        .iter()
        .find(|c| c.tag == *b"LIST" && &plain[c.payload..c.payload + 4] == b"movi")
        .unwrap();
    let alignment = plain_movi.start + 8;
    assert_eq!(alignment % 2, 0, "JUNK chunks are even-sized");
    let value = alignment.to_string();

    let bytes = mux_to_vec_options(&streams, &packets, &[("movi_alignment", value.as_str())]);
    let top = walk(&bytes, 12, bytes.len());
    let movi = top
        .iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
        .unwrap();
    assert_eq!(
        movi.start % alignment,
        0,
        "movi LIST at {} is not {alignment}-aligned",
        movi.start
    );
    // The zero-payload JUNK that reaches the boundary is still written.
    let junk = find_all(&top, b"JUNK")
        .into_iter()
        .find(|c| c.payload + c.size as usize == movi.start)
        .expect("alignment JUNK directly before movi");
    assert_eq!(junk.size, 0);
    let idx1 = find(&top, b"idx1").unwrap();
    assert_eq!(
        idx1.start % alignment,
        0,
        "idx1 at {} is not {alignment}-aligned",
        idx1.start
    );
}

#[test]
fn movi_alignment_defaults_to_ffmpeg_behavior() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let packets = [packet(0, &[1, 2, 3], true, 0), packet(0, &[4, 5], true, 1)];

    let plain = mux_to_vec(&streams, &packets);
    let explicit = mux_to_vec_options(&streams, &packets, &[("movi_alignment", "0")]);
    assert_eq!(plain, explicit, "the default is no alignment");

    // Only FFmpeg's 1016-byte "padding for easier tag editing" JUNK is
    // written; no alignment filler.
    let top = walk(&plain, 12, plain.len());
    let junks = find_all(&top, b"JUNK");
    assert_eq!(junks.len(), 1);
    assert_eq!(junks[0].size, 1016);
}

#[test]
fn movi_alignment_option_is_validated() {
    let mut muxer = AviMuxer::new();
    assert_eq!(muxer.movi_alignment, 0);
    muxer.set_option("movi_alignment", "2048").unwrap();
    assert_eq!(muxer.movi_alignment, 2048);
    // JUNK chunks are even-sized, so odd boundaries are rejected.
    assert_eq!(
        muxer.set_option("movi_alignment", "3").err(),
        Some(Error::InvalidArgument)
    );
    assert_eq!(
        muxer.set_option("movi_alignment", "x").err(),
        Some(Error::InvalidArgument)
    );
    assert_eq!(muxer.movi_alignment, 2048, "a rejected value is not stored");
}

#[test]
fn zero_sized_packet_is_written() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let bytes = mux_to_vec(
        &streams,
        &[packet(0, &[], true, 0), packet(0, &[1], true, 1)],
    );
    let (_, movi, idx1) = parse_top(&bytes);
    assert_eq!(movi[0].size, 0);
    assert_eq!(movi[1].start, movi[0].start + 8);
    assert_eq!(idx1.size, 2 * 16);
}

#[test]
fn dts_gap_inserts_empty_chunks() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let bytes = mux_to_vec(
        &streams,
        &[packet(0, &[1, 2], true, 0), packet(0, &[3, 4], true, 3)],
    );
    let (_, movi, idx1) = parse_top(&bytes);
    // packet, empty, empty, packet
    assert_eq!(movi.len(), 4);
    assert_eq!(movi[1].size, 0);
    assert_eq!(movi[2].size, 0);
    assert_eq!(movi[3].size, 2);
    assert_eq!(idx1.size, 4 * 16);
    // The first chunk's dts never triggers skipping.
    let bytes2 = mux_to_vec(&streams, &[packet(0, &[1, 2], true, 0)]);
    let (_, movi2, _) = parse_top(&bytes2);
    assert_eq!(movi2.len(), 1);
}

#[test]
fn bmp_header_layout() {
    let mut params = CodecParameters::new(CodecId::Rawvideo, MediaType::Video);
    params.width = 8;
    params.height = 4;
    params.bits_per_coded_sample = 24;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 25);
    let bytes = mux_to_vec(&[stream], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strf = find(&inner, b"strf").unwrap();
    assert_eq!(strf.size, 40);
    let p = strf.payload;
    assert_eq!(le_u32(&bytes, p), 40, "biSize");
    assert_eq!(le_u32(&bytes, p + 4), 8, "biWidth");
    assert_eq!(le_u32(&bytes, p + 8) as i32, -4, "biHeight bottom-up");
    assert_eq!(le_u16(&bytes, p + 12), 1, "biPlanes");
    assert_eq!(le_u16(&bytes, p + 14), 24, "biBitCount");
    assert_eq!(le_u32(&bytes, p + 16), 0, "biCompression");
    assert_eq!(le_u32(&bytes, p + 20), 8 * 4 * 3, "biSizeImage");
}

#[test]
fn bmp_header_with_codec_tag_keeps_height_positive() {
    let stream = video_stream(
        CodecId::Mpeg4,
        u32::from_le_bytes(*b"FMP4"),
        8,
        4,
        Rational::new(1, 25),
    );
    let bytes = mux_to_vec(&[stream], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strf = find(&inner, b"strf").unwrap();
    assert_eq!(le_u32(&bytes, strf.payload + 8), 4, "biHeight top-down");
    assert_eq!(
        le_u32(&bytes, strf.payload + 16),
        u32::from_le_bytes(*b"FMP4")
    );
}

#[test]
fn wav_header_pcm_is_plain_pcmwaveformat() {
    let bytes = mux_to_vec(&[pcm_stream()], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strf = find(&inner, b"strf").unwrap();
    // PCMWAVEFORMAT: 16 bytes, no cbSize.
    assert_eq!(strf.size, 16);
    let p = strf.payload;
    assert_eq!(le_u16(&bytes, p), 1, "wFormatTag PCM");
    assert_eq!(le_u16(&bytes, p + 2), 2, "channels");
    assert_eq!(le_u32(&bytes, p + 4), 48000, "sample rate");
    assert_eq!(le_u32(&bytes, p + 8), 192000, "byte rate");
    assert_eq!(le_u16(&bytes, p + 12), 4, "block align");
    assert_eq!(le_u16(&bytes, p + 14), 16, "bits per sample");
}

#[test]
fn wav_header_mp3_writes_codec_private_data() {
    let mut params = CodecParameters::new(CodecId::Mp3, MediaType::Audio);
    params.sample_rate = 44100;
    params.channel_layout = ChannelLayout::unspec(2);
    params.codec_tag = 0x55;
    params.bit_rate = 128000;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 44100);
    let bytes = mux_to_vec(&[stream], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strf = find(&inner, b"strf").unwrap();
    let p = strf.payload;
    assert_eq!(le_u16(&bytes, p), 0x55, "wFormatTag");
    assert_eq!(le_u16(&bytes, p + 12), 1152, "block align");
    assert_eq!(le_u16(&bytes, p + 14), 0, "bits per sample");
    // WAVEFORMATEX with 12 bytes of MP3 private data.
    assert_eq!(le_u16(&bytes, p + 16), 12, "cbSize");
    assert_eq!(le_u16(&bytes, p + 18), 1, "wID");
    assert_eq!(le_u16(&bytes, p + 24), 1152, "nBlockSize");
    assert_eq!(strf.size, 16 + 2 + 12);
}

#[test]
fn wav_header_extensible_for_surround() {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 48000;
    params.channel_layout = ChannelLayout::from_wav_channel_mask(0x3f);
    params.block_align = 12;
    params.bit_rate = 48000 * 12 * 8;
    params.bits_per_coded_sample = 16;
    params.codec_tag = 1;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 48000);
    let bytes = mux_to_vec(&[stream], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strf = find(&inner, b"strf").unwrap();
    let p = strf.payload;
    assert_eq!(le_u16(&bytes, p), 0xfffe, "WAVE_FORMAT_EXTENSIBLE");
    assert_eq!(le_u16(&bytes, p + 16), 22, "cbSize");
    assert_eq!(le_u16(&bytes, p + 18), 16, "valid bits");
    assert_eq!(le_u32(&bytes, p + 20), 0x3f, "channel mask");
    assert_eq!(le_u32(&bytes, p + 24), 1, "sub format tag");
    assert_eq!(strf.size, 40);
}

#[test]
fn metadata_written_as_info_list() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let (io, shared) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    muxer.set_metadata("title", "Hello").unwrap();
    muxer.set_metadata("artist", "Someone").unwrap();
    muxer.set_metadata("not-a-riff-tag", "ignored").unwrap();
    muxer.write_header(&mut io, &streams).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let bytes = shared.lock().unwrap().clone();
    let top = walk(&bytes, 12, bytes.len());
    let info = find_all(&top, b"LIST")
        .into_iter()
        .find(|c| &bytes[c.payload..c.payload + 4] == b"INFO")
        .expect("INFO list");
    let inner = walk(&bytes, info.payload + 4, info.end());
    let inam = find(&inner, b"INAM").unwrap();
    assert_eq!(
        &bytes[inam.payload..inam.payload + inam.size as usize],
        b"Hello\0"
    );
    let iart = find(&inner, b"IART").unwrap();
    assert_eq!(
        &bytes[iart.payload..iart.payload + iart.size as usize],
        b"Someone\0"
    );
    assert_eq!(inner.len(), 2);
}

#[test]
fn no_metadata_output_unchanged() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let plain = mux_to_vec(&streams, &[]);

    // Metadata that maps to no RIFF INFO tag must leave the file untouched:
    // ff_riff_write_info() only emits a LIST when a valid tag is present.
    let (io, shared) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    muxer.set_metadata("not-a-riff-tag", "ignored").unwrap();
    muxer.write_header(&mut io, &streams).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let tagged = shared.lock().unwrap().clone();

    assert_eq!(plain, tagged, "unknown metadata must not change the output");
    assert!(!plain.windows(4).any(|w| w == b"INFO".as_slice()));
    assert!(!plain.windows(4).any(|w| w == b"strn".as_slice()));
}

#[test]
fn stream_title_written_as_strn() {
    let mut stream = video_stream(CodecId::Mpeg4, 0, 16, 16, Rational::new(1, 25));
    stream.metadata.set("title", "Camera");
    let bytes = mux_to_vec(&[stream], &[]);
    let (hdrl, _, _) = parse_top(&bytes);
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let strn = find(&inner, b"strn").unwrap();
    assert_eq!(&bytes[strn.payload..strn.payload + 6], b"Camera");
}

#[test]
fn non_seekable_output_is_rejected() {
    let (io, _) = MemoryIo::new(false);
    let mut io = BufferedIo::new(Box::new(io));
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    assert_eq!(
        AviMuxer::new().write_header(&mut io, &streams).err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn empty_stream_list_is_rejected() {
    let (io, _) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    assert_eq!(
        AviMuxer::new().write_header(&mut io, &[]).err(),
        Some(Error::StreamNotFound)
    );
}

#[test]
fn too_many_streams_is_rejected() {
    let streams: Vec<Stream> = (0..101)
        .map(|_| video_stream(CodecId::Mpeg4, 0, 16, 16, Rational::new(1, 25)))
        .collect();
    let (io, _) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    assert_eq!(
        AviMuxer::new().write_header(&mut io, &streams).err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn packet_for_unknown_stream_is_rejected() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let (io, _) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    muxer.write_header(&mut io, &streams).unwrap();
    assert_eq!(
        muxer.write_packet(&mut io, &packet(3, &[1], true, 0)).err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn factory_descriptor_and_registry() {
    let factory = find_muxer_by_name("avi").expect("avi muxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "avi");
    assert_eq!(desc.long_name, "AVI (Audio Video Interleaved)");
    assert_eq!(desc.extensions, "avi");
    assert_eq!(desc.mime_types, "video/x-msvideo");
    assert!(factory.create().is_ok());
    assert_eq!(
        guess_muxer_by_extension("avi").map(|f| f.descriptor().name),
        Some("avi")
    );
}

#[test]
fn options_are_recorded_and_applied() {
    let mut muxer = AviMuxer::new();
    assert_eq!(muxer.master_index_max_size, 256);
    muxer.set_option("write_channel_mask", "0").unwrap();
    muxer.set_option("reserve_index_space", "1024").unwrap();
    assert!(!muxer.write_channel_mask);
    assert_eq!(muxer.reserve_index_space, 1024);

    // With 1024 reserved bytes the master index holds (1024-32)/16 = 62 entries,
    // so the per-stream JUNK placeholder is 24 + 16*62 = 1016 bytes.
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let (io, shared) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    muxer.write_header(&mut io, &streams).unwrap();
    io.flush().unwrap();
    let bytes = shared.lock().unwrap();
    let top = walk(&bytes, 12, bytes.len());
    let hdrl_list = find(&top, b"LIST").unwrap();
    let hdrl = walk(&bytes, hdrl_list.payload + 4, hdrl_list.end());
    let strl = find_all(&hdrl, b"LIST")[0];
    let inner = walk(&bytes, strl.payload + 4, strl.end());
    let junk = find(&inner, b"JUNK").unwrap();
    assert_eq!(junk.size, 24 + 16 * 62);
    drop(bytes);

    muxer.set_option("unknown", "x").unwrap();
    assert_eq!(muxer.options().len(), 3);
    assert_eq!(
        muxer.set_option("write_channel_mask", "maybe").err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn stream2fourcc_names() {
    use super::riff::stream2fourcc;
    assert_eq!(stream2fourcc(0, MediaType::Video), *b"00dc");
    assert_eq!(stream2fourcc(1, MediaType::Audio), *b"01wb");
    assert_eq!(stream2fourcc(10, MediaType::Audio), *b"10wb");
    assert_eq!(stream2fourcc(2, MediaType::Subtitle), *b"02sb");
    assert_eq!(stream2fourcc(3, MediaType::Data), *b"03wb");
}

// ---------------------------------------------------------------------------
// OpenDML (multi-RIFF) output
// ---------------------------------------------------------------------------

fn le_u64(bytes: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())
}

/// Mux with a lowered RIFF size limit so the OpenDML path is reachable
/// without writing a real 1 GiB file. `reserve_index_space` is applied through
/// the public option when non-zero.
fn mux_to_vec_opendml(
    streams: &[Stream],
    packets: &[Packet],
    max_riff_size: u64,
    reserve_index_space: Option<u32>,
) -> Vec<u8> {
    mux_to_vec_opendml_options(streams, packets, max_riff_size, reserve_index_space, &[])
}

fn mux_to_vec_opendml_options(
    streams: &[Stream],
    packets: &[Packet],
    max_riff_size: u64,
    reserve_index_space: Option<u32>,
    options: &[(&str, &str)],
) -> Vec<u8> {
    let (io, shared) = MemoryIo::new(true);
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = AviMuxer::new();
    muxer.max_riff_size = max_riff_size;
    if let Some(reserve) = reserve_index_space {
        muxer
            .set_option("reserve_index_space", &reserve.to_string())
            .unwrap();
    }
    for (key, value) in options {
        muxer.set_option(key, value).unwrap();
    }
    muxer.write_header(&mut io, streams).unwrap();
    for packet in packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// A top-level RIFF chunk.
#[derive(Debug, Clone, Copy)]
struct Riff {
    /// 'AVI ' or 'AVIX'.
    tag: [u8; 4],
    /// Offset of the form type fourcc (after `RIFF` + size).
    payload: usize,
    end: usize,
}

fn riffs(bytes: &[u8]) -> Vec<Riff> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 12 <= bytes.len() {
        assert_eq!(&bytes[pos..pos + 4], b"RIFF");
        let size = le_u32(bytes, pos + 4) as usize;
        out.push(Riff {
            tag: [
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
            ],
            payload: pos + 8,
            end: pos + 8 + size + (size & 1),
        });
        pos += 8 + size + (size & 1);
    }
    out
}

/// Walk every chunk nested in a top-level RIFF, returning the chunks of each
/// `LIST` as flattened `Chunk`s (the list itself included).
fn all_chunks(bytes: &[u8], riff: &Riff) -> Vec<Chunk> {
    let mut out = Vec::new();
    let mut queue = walk(bytes, riff.payload + 4, riff.end);
    while let Some(chunk) = queue.pop() {
        if chunk.tag == *b"LIST" {
            queue.extend(walk(bytes, chunk.payload + 4, chunk.end()));
        }
        out.push(chunk);
    }
    out
}

fn movi_list(bytes: &[u8], riff: &Riff) -> Chunk {
    walk(bytes, riff.payload + 4, riff.end)
        .into_iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"movi")
        .unwrap()
}

#[test]
fn opendml_multi_riff_structure() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let mut packets = Vec::new();
    for i in 0..12 {
        packets.push(packet(0, &[i as u8; 30], true, i));
        packets.push(packet(1, &[0u8; 20], false, i));
    }
    // Every RIFF holds a couple of packets.
    let bytes = mux_to_vec_opendml(&streams, &packets, 100, None);
    let riffs = riffs(&bytes);
    assert!(
        riffs.len() > 2,
        "expected several RIFFs, got {}",
        riffs.len()
    );
    assert_eq!(riffs[0].tag, *b"AVI ");
    for riff in &riffs[1..] {
        assert_eq!(riff.tag, *b"AVIX");
    }

    // The first RIFF still ends with idx1; the AVIX ones have none.
    let first_top = walk(&bytes, riffs[0].payload + 4, riffs[0].end);
    assert!(find(&first_top, b"idx1").is_some());
    for riff in &riffs[1..] {
        let top = walk(&bytes, riff.payload + 4, riff.end);
        assert!(find(&top, b"idx1").is_none());
    }

    // hdrl dmlh was turned into a LIST and carries the total frame count.
    let hdrl = walk(&bytes, riffs[0].payload + 4, riffs[0].end)
        .into_iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"hdrl")
        .unwrap();
    let hdrl_chunks = walk(&bytes, hdrl.payload + 4, hdrl.end());
    let odml = hdrl_chunks
        .iter()
        .find(|c| c.tag == *b"LIST" && &bytes[c.payload..c.payload + 4] == b"odml")
        .expect("odml placeholder turned into LIST");
    assert_eq!(&bytes[odml.payload + 4..odml.payload + 8], b"dmlh");
    assert_eq!(le_u32(&bytes, odml.payload + 8), 248);
    assert_eq!(le_u32(&bytes, odml.payload + 12), 12, "dmlh total frames");

    // The per-stream master index (JUNK -> indx) has one entry per RIFF and
    // each points at the matching ix## leaf chunk.
    let chunk_map: Vec<(usize, [u8; 4], u32)> = riffs
        .iter()
        .flat_map(|riff| {
            let movi = movi_list(&bytes, riff);
            walk(&bytes, movi.payload + 4, movi.end())
                .into_iter()
                .map(|c| (c.start, c.tag, c.size))
                .collect::<Vec<_>>()
        })
        .collect();

    for stream_index in 0..streams.len() {
        let fourcc =
            super::riff::stream2fourcc(stream_index, streams[stream_index].codec_params.media_type);
        let indx = all_chunks(&bytes, &riffs[0])
            .into_iter()
            .find(|c| c.tag == *b"indx" && bytes[c.payload + 8..c.payload + 12] == fourcc)
            .expect("master index patched from JUNK to indx");
        assert_eq!(le_u16(&bytes, indx.payload), 4, "wLongsPerEntry");
        assert_eq!(bytes[indx.payload + 2], 0, "frame index");
        assert_eq!(bytes[indx.payload + 3], 0, "index of indexes");
        assert_eq!(
            le_u32(&bytes, indx.payload + 4) as usize,
            riffs.len(),
            "one master entry per RIFF"
        );
        for (j, _riff) in riffs.iter().enumerate() {
            let entry = indx.payload + 24 + j * 16;
            let offset = le_u64(&bytes, entry) as usize;
            let size = le_u32(&bytes, entry + 8);
            let duration = le_u32(&bytes, entry + 12);
            let ix_tag = [b'i', b'x', b'0', b'0'.wrapping_add(stream_index as u8)];
            assert_eq!(&bytes[offset..offset + 4], &ix_tag, "master -> ix chunk");
            assert_eq!(size as usize, 8 + le_u32(&bytes, offset + 4) as usize);
            let ix = walk(&bytes, offset, offset + size as usize)[0];
            // Leaf entries address real chunks inside the leaf RIFF.
            let base = le_u64(&bytes, ix.payload + 12) as usize;
            assert_eq!(base, movi_list(&bytes, &riffs[j]).payload);
            let count = le_u32(&bytes, ix.payload + 4);
            assert_eq!(
                duration,
                if streams[stream_index].codec_params.media_type == MediaType::Audio {
                    // 20 bytes per RIFF / block_align 4.
                    count * 5
                } else {
                    count
                },
                "dwDuration"
            );
            for k in 0..count as usize {
                let e = ix.payload + 24 + k * 8;
                let pos = base + le_u32(&bytes, e) as usize - 8;
                let len = le_u32(&bytes, e + 4) & 0x7fff_ffff;
                let (_, tag, size) = chunk_map
                    .iter()
                    .find(|(start, _, _)| *start == pos)
                    .unwrap_or_else(|| {
                        panic!("ix entry {k} of stream {stream_index} points nowhere")
                    });
                assert_eq!(*tag, fourcc);
                assert_eq!(*size, len);
            }
        }
    }
}

#[test]
fn opendml_movi_alignment_applies_to_first_riff() {
    let streams = [
        video_stream(
            CodecId::Mpeg4,
            u32::from_le_bytes(*b"FMP4"),
            16,
            16,
            Rational::new(1, 25),
        ),
        pcm_stream(),
    ];
    let mut packets = Vec::new();
    for i in 0..12 {
        packets.push(packet(0, &[i as u8; 30], true, i));
        packets.push(packet(1, &[0u8; 20], false, i));
    }
    let bytes =
        mux_to_vec_opendml_options(&streams, &packets, 100, None, &[("movi_alignment", "2048")]);
    let riffs = riffs(&bytes);
    assert!(riffs.len() > 2);

    // The movi list and the idx1 of the first RIFF are sector aligned.
    let movi = movi_list(&bytes, &riffs[0]);
    assert_eq!(movi.start % 2048, 0, "first movi LIST");
    let first_top = walk(&bytes, riffs[0].payload + 4, riffs[0].end);
    let idx1 = find(&first_top, b"idx1").expect("first RIFF keeps idx1");
    assert_eq!(idx1.start % 2048, 0, "first idx1");
    assert!(movi.end() <= idx1.start, "padding sits outside movi");

    // The alignment filler does not leak into the AVIX RIFFs.
    for riff in &riffs[1..] {
        assert_eq!(riff.tag, *b"AVIX");
        let m = movi_list(&bytes, riff);
        assert_eq!(&bytes[m.payload..m.payload + 4], b"movi");
    }
}

#[test]
fn opendml_master_index_grows() {
    let streams = [video_stream(
        CodecId::Mpeg4,
        0,
        16,
        16,
        Rational::new(1, 25),
    )];
    let packets: Vec<Packet> = (0..40)
        .map(|i| packet(0, &[i as u8; 20], true, i))
        .collect();
    // reserve_index_space = prefix (32) + 16 * 16 entries: the master index
    // overflows after 16 RIFFs and a second one is appended.
    let bytes = mux_to_vec_opendml(&streams, &packets, 60, Some(32 + 16 * 16));
    let riffs = riffs(&bytes);
    assert!(riffs.len() > 16, "need > 16 RIFFs, got {}", riffs.len());

    let indexes: Vec<Chunk> = (0..riffs.len())
        .flat_map(|r| all_chunks(&bytes, &riffs[r]))
        .filter(|c| c.tag == *b"indx")
        .collect();
    assert_eq!(indexes.len(), 2, "master index chain");

    let first = indexes[0];
    assert_eq!(le_u32(&bytes, first.payload + 4), 16, "first master full");
    // The last entry of the first master points at the second master.
    let last = first.payload + 24 + 15 * 16;
    assert_eq!(le_u64(&bytes, last) as usize, indexes[1].start);
    assert_eq!(
        le_u32(&bytes, last + 8) as usize,
        8 + indexes[1].size as usize
    );
    // The second master covers the remaining RIFFs.
    assert_eq!(
        le_u32(&bytes, indexes[1].payload + 4) as usize,
        riffs.len() - 15
    );
}
