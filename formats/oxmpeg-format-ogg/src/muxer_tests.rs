//! Unit tests for the Ogg muxer: page layout, CRC, granule positions and
//! round trips through the crate's demuxer.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::{Muxer, OutputFormatFlags};
use oxmpeg_format::registry::{
    DemuxerFactory, MuxerFactory, find_muxer_by_name, guess_muxer_by_extension, muxers,
};

use crate::crc::{ogg_crc_reference, page_crc};
use crate::demuxer::OggDemuxerFactory;
use crate::muxer::{OggMuxer, OggMuxerFactory, opus_headers, speex_headers, vorbis_headers};
use crate::page::{PAGE_FLAG_BOS, PAGE_FLAG_CONT, PAGE_FLAG_EOS};
use crate::vorbis_parser::VorbisParser;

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

// --- fixtures -------------------------------------------------------------

fn vorbis_id_header() -> Vec<u8> {
    let mut p = vec![1u8];
    p.extend_from_slice(b"vorbis");
    p.extend_from_slice(&0u32.to_le_bytes()); // version
    p.push(2); // channels
    p.extend_from_slice(&44_100u32.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // max bitrate
    p.extend_from_slice(&128_000u32.to_le_bytes()); // nominal bitrate
    p.extend_from_slice(&0u32.to_le_bytes()); // min bitrate
    p.push(0xb8); // block sizes: 256 and 2048
    p.push(1); // framing flag
    assert_eq!(p.len(), 30);
    p
}

fn vorbis_comment_header() -> Vec<u8> {
    let mut p = vec![3u8];
    p.extend_from_slice(b"vorbis");
    let vendor = b"oxmpeg";
    p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    p.extend_from_slice(vendor);
    p.extend_from_slice(&0u32.to_le_bytes());
    p
}

/// Minimal setup header that initializes `VorbisParser` with one short block
/// mode. The parser scans the packet backwards for the framing bit and one
/// mode entry; see `parse_setup_header()` in `vorbis_parser.rs`.
fn vorbis_setup_header() -> Vec<u8> {
    let mut p = vec![5u8];
    p.extend_from_slice(b"vorbis");
    p.extend_from_slice(&[0x01, 0, 0, 0, 0, 0, 0x80]);
    p
}

fn xiph_headers(packets: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![2u8];
    for p in packets.iter().take(2) {
        let mut len = p.len();
        while len >= 255 {
            out.push(255);
            len -= 255;
        }
        out.push(len as u8);
    }
    for p in packets {
        out.extend_from_slice(p);
    }
    out
}

fn vorbis_extradata() -> Vec<u8> {
    xiph_headers(&[
        vorbis_id_header(),
        vorbis_comment_header(),
        vorbis_setup_header(),
    ])
}

fn opus_head() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"OpusHead");
    p.push(1); // version
    p.push(2); // channels
    p.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
    p.extend_from_slice(&48_000u32.to_le_bytes());
    p.extend_from_slice(&0i16.to_le_bytes()); // gain
    p.push(0); // mapping family
    p
}

fn opus_tags() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"OpusTags");
    let vendor = b"oxmpeg";
    p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    p.extend_from_slice(vendor);
    p.extend_from_slice(&0u32.to_le_bytes());
    p
}

fn stream(codec: CodecId, extradata: Vec<u8>, sample_rate: u32) -> Stream {
    let mut params = CodecParameters::new(codec, MediaType::Audio);
    params.extradata = extradata;
    params.sample_rate = sample_rate;
    params.channel_layout = ChannelLayout::unspec(2);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, sample_rate.max(1) as i32);
    stream
}

fn write_ogg(
    codec: CodecId,
    extradata: Vec<u8>,
    sample_rate: u32,
    packets: &[Vec<u8>],
    serial: u32,
) -> Vec<u8> {
    write_ogg_chapters(codec, extradata, sample_rate, packets, serial, &[])
}

fn write_ogg_chapters(
    codec: CodecId,
    extradata: Vec<u8>,
    sample_rate: u32,
    packets: &[Vec<u8>],
    serial: u32,
    chapters: &[Chapter],
) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", &serial.to_string()).unwrap();
    muxer.set_chapters(chapters).unwrap();
    muxer
        .write_header(&mut io, &[stream(codec, extradata, sample_rate)])
        .unwrap();
    for (i, data) in packets.iter().enumerate() {
        let mut packet = Packet::from_slice(data);
        packet.pts = i as i64 * 1024;
        packet.duration = 1024;
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

#[derive(Debug)]
struct ParsedPage {
    flags: u8,
    granule: u64,
    serial: u32,
    sequence: u32,
    segments: Vec<u8>,
    body: Vec<u8>,
}

fn parse_pages(data: &[u8]) -> Vec<ParsedPage> {
    let mut pages = Vec::new();
    let mut at = 0usize;
    while at < data.len() {
        assert_eq!(&data[at..at + 4], b"OggS", "capture pattern at {at}");
        assert_eq!(data[at + 4], 0, "version at {at}");
        let flags = data[at + 5];
        let granule = u64::from_le_bytes(data[at + 6..at + 14].try_into().unwrap());
        let serial = u32::from_le_bytes(data[at + 14..at + 18].try_into().unwrap());
        let sequence = u32::from_le_bytes(data[at + 18..at + 22].try_into().unwrap());
        let crc = u32::from_be_bytes(data[at + 22..at + 26].try_into().unwrap());
        let nsegs = data[at + 26] as usize;
        let segments = data[at + 27..at + 27 + nsegs].to_vec();
        let body_len: usize = segments.iter().map(|&v| usize::from(v)).sum();
        let body = data[at + 27 + nsegs..at + 27 + nsegs + body_len].to_vec();

        let mut raw = data[at..at + 27 + nsegs + body_len].to_vec();
        raw[22..26].fill(0);
        // FFmpeg interprets the four CRC bytes big-endian, while the Ogg
        // specification stores the standard CRC little-endian. Both must
        // hold; the second check uses a bit-by-bit implementation written
        // from the specification rather than this crate's table.
        assert_eq!(page_crc(&raw), crc, "CRC mismatch on page {sequence}");
        let stored_le = u32::from_le_bytes(data[at + 22..at + 26].try_into().unwrap());
        assert_eq!(
            ogg_crc_reference(&raw),
            stored_le,
            "spec CRC mismatch on page {sequence}"
        );

        pages.push(ParsedPage {
            flags,
            granule,
            serial,
            sequence,
            segments,
            body,
        });
        at += 27 + nsegs + body_len;
    }
    pages
}

fn packets_in_page(page: &ParsedPage) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    let mut current = Vec::new();
    let mut at = 0usize;
    for &seg in &page.segments {
        let n = usize::from(seg);
        current.extend_from_slice(&page.body[at..at + n]);
        at += n;
        if seg < 255 {
            packets.push(std::mem::take(&mut current));
        }
    }
    packets
}

fn demux_stream(data: Vec<u8>) -> (oxmpeg_format::demuxer::DemuxerHeader, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(MemoryIo::from_bytes(data)));
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        packets.push(packet);
    }
    (header, packets)
}

// --- tests ----------------------------------------------------------------

#[test]
fn vorbis_header_pages_layout_crc_and_granule() {
    let data = vec![b'B', b'B', b'B']; // even first byte: audio packet, not a header
    let bytes = write_ogg(
        CodecId::Vorbis,
        vorbis_extradata(),
        44_100,
        std::slice::from_ref(&data),
        0x1234_5678,
    );
    let pages = parse_pages(&bytes);
    assert_eq!(pages.len(), 3);

    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[0].granule, 0);
    assert_eq!(pages[0].serial, 0x1234_5678);
    assert_eq!(pages[0].sequence, 0);
    assert_eq!(packets_in_page(&pages[0]), vec![vorbis_id_header()]);

    assert_eq!(pages[1].flags, 0);
    assert_eq!(pages[1].granule, 0);
    assert_eq!(pages[1].sequence, 1);
    assert_eq!(
        packets_in_page(&pages[1]),
        vec![vorbis_comment_header(), vorbis_setup_header()]
    );

    assert_eq!(pages[2].flags, PAGE_FLAG_EOS);
    assert_eq!(pages[2].sequence, 2);
    // FFmpeg granule = pts + duration (stream tb is 1/sample_rate here).
    assert_eq!(pages[2].granule, 1024);
    assert_eq!(packets_in_page(&pages[2]), vec![data]);
}

#[test]
fn vorbis_granule_accumulates_across_packets() {
    let packets = vec![vec![0u8], vec![2u8], vec![4u8]]; // even first bytes: audio packets
    let bytes = write_ogg(CodecId::Vorbis, vorbis_extradata(), 44_100, &packets, 99);
    let pages = parse_pages(&bytes);
    assert_eq!(pages.len(), 3);
    let last = pages.last().unwrap();
    assert_eq!(last.flags, PAGE_FLAG_EOS);
    // granule = pts + duration of the last packet (2*1024 + 1024).
    assert_eq!(last.granule, 3 * 1024);
    assert_eq!(packets_in_page(last), packets);
}

#[test]
fn opus_headers_and_granule() {
    let mut extradata = opus_head();
    extradata.extend_from_slice(&opus_tags());
    let packet = vec![0x78, 0x00, 0x00]; // 960-sample Opus frame
    let bytes = write_ogg(
        CodecId::Opus,
        extradata,
        48_000,
        std::slice::from_ref(&packet),
        7,
    );
    let pages = parse_pages(&bytes);
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[0].granule, 0);
    assert_eq!(packets_in_page(&pages[0]), vec![opus_head()]);
    assert_eq!(pages[1].flags, 0);
    assert_eq!(packets_in_page(&pages[1]), vec![opus_tags()]);
    assert_eq!(pages[2].flags, PAGE_FLAG_EOS);
    // granule = pts + duration (decoded sample count): the OpusHead pre-skip
    // is part of the decoded stream and is only added to the final granule.
    assert_eq!(pages[2].granule, 1024);
    assert_eq!(packets_in_page(&pages[2]), vec![packet]);
}

#[test]
fn opus_eos_granule_is_capped_at_stream_duration() {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "3").unwrap();
    let mut s = stream(CodecId::Opus, opus_head(), 48_000);
    // 960 samples of real audio: the encoder then emits padding packets to
    // flush its lookahead, which must not stretch the stream duration.
    s.duration = 960;
    muxer.write_header(&mut io, &[s]).unwrap();
    for i in 0..3 {
        let mut packet = Packet::from_slice(&[0x78, 0, 0]);
        packet.pts = i * 960;
        packet.duration = 960;
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();

    let bytes = shared.lock().unwrap().clone();
    let pages = parse_pages(&bytes);
    let last = pages.last().unwrap();
    assert_eq!(last.flags, PAGE_FLAG_EOS);
    // The packet-derived granule would be 3*960 + 312; the known duration
    // caps it at 960 + 312, exactly like FFmpeg's oggenc.
    assert_eq!(last.granule, 960 + 312);
    assert_eq!(packets_in_page(last).len(), 3);
}

#[test]
fn opus_headers_are_synthesized_without_extradata() {
    let headers = opus_headers(&[], 44_100, 1).unwrap();
    assert_eq!(headers.len(), 2);
    assert_eq!(&headers[0][..8], b"OpusHead");
    assert_eq!(headers[0][9], 1);
    assert_eq!(
        u32::from_le_bytes(headers[0][12..16].try_into().unwrap()),
        44_100
    );
    assert_eq!(&headers[1][..8], b"OpusTags");
    assert!(vorbis_headers(&[]).is_err());
}

#[test]
fn vorbis_extradata_with_be_lengths_is_accepted() {
    let (id, comment, setup) = (
        vorbis_id_header(),
        vorbis_comment_header(),
        vorbis_setup_header(),
    );
    let mut extradata = Vec::new();
    for p in [&id, &comment, &setup] {
        extradata.extend_from_slice(&(p.len() as u16).to_be_bytes());
        extradata.extend_from_slice(p);
    }
    assert_eq!(
        vorbis_headers(&extradata).unwrap(),
        vec![id, comment, setup]
    );
}

#[test]
fn valid_synthetic_setup_header_initializes_the_vorbis_parser() {
    let parser = VorbisParser::new(&vorbis_extradata()).unwrap();
    let mut parser = parser;
    assert_eq!(parser.frame(&[0u8]).unwrap(), 128);
}

#[test]
fn large_packet_is_split_with_continuation_flag() {
    let packet = vec![0x5au8; 70_000];
    let bytes = write_ogg(
        CodecId::Vorbis,
        vorbis_extradata(),
        44_100,
        std::slice::from_ref(&packet),
        42,
    );
    let pages = parse_pages(&bytes);
    assert_eq!(pages.len(), 4);
    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[1].flags, 0);

    assert_eq!(pages[2].flags, 0, "page ending mid-packet has no CONT flag");
    assert_eq!(pages[2].segments.len(), 255);
    assert_eq!(pages[2].body.len(), 255 * 255);
    assert_eq!(pages[2].granule, u64::MAX, "no packet ends on this page");

    assert_eq!(pages[3].flags, PAGE_FLAG_CONT | PAGE_FLAG_EOS);
    assert_eq!(pages[3].granule, 1024);
    let assembled: Vec<u8> = pages[2]
        .body
        .iter()
        .chain(pages[3].body.iter())
        .copied()
        .collect();
    assert_eq!(assembled, packet);
}

#[test]
fn vorbis_round_trip_through_demuxer() {
    let payloads = vec![vec![0u8], vec![2u8], vec![4u8]];
    let bytes = write_ogg(
        CodecId::Vorbis,
        vorbis_extradata(),
        44_100,
        &payloads,
        0xdead_beef,
    );
    let (header, packets) = demux_stream(bytes);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Vorbis);
    assert_eq!(header.streams[0].codec_params.sample_rate, 44_100);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        payloads
    );
    assert!(packets.iter().all(|p| p.duration == 128));
}

#[test]
fn opus_round_trip_through_demuxer() {
    let payloads = vec![vec![0x78u8; 8], vec![0x78u8; 8]];
    let bytes = write_ogg(CodecId::Opus, opus_head(), 48_000, &payloads, 11);
    let (header, packets) = demux_stream(bytes);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Opus);
    assert_eq!(header.streams[0].codec_params.sample_rate, 48_000);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        payloads
    );
    assert!(packets.iter().all(|p| p.duration == 960));
}

/// A Vorbis-comment payload: vendor string followed by `entries`.
fn comment_payload(entries: &[&str]) -> Vec<u8> {
    let vendor = b"oxmpeg";
    let mut p = Vec::new();
    p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    p.extend_from_slice(vendor);
    p.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        p.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        p.extend_from_slice(entry.as_bytes());
    }
    p
}

fn chapter(id: i64, start_ms: i64, end_ms: i64, title: &str) -> Chapter {
    let mut chapter = Chapter::new(id, Rational::new(1, 1000), start_ms, end_ms);
    chapter.set_title(title);
    chapter
}

#[test]
fn vorbis_chapters_round_trip() {
    let chapters = vec![
        chapter(0, 0, 1000, "Intro"),
        chapter(1, 1000, 2400, "Middle"),
        chapter(2, 2400, 3000, "Outro"),
    ];
    let bytes = write_ogg_chapters(
        CodecId::Vorbis,
        vorbis_extradata(),
        44_100,
        &[vec![0u8], vec![2u8]],
        21,
        &chapters,
    );
    let (header, _) = demux_stream(bytes);
    assert_eq!(header.chapters.len(), 3);
    for (got, want) in header.chapters.iter().zip(&chapters) {
        assert_eq!(got.id, want.id);
        assert_eq!(got.time_base, Rational::new(1, 1000));
        assert_eq!(got.start, want.start);
        assert_eq!(got.title(), want.title());
    }
    // Derived ends: the next start, and nothing for the last chapter.
    assert_eq!(header.chapters[0].end, 1000);
    assert_eq!(header.chapters[1].end, 2400);
    assert_eq!(header.chapters[2].end, NOPTS_VALUE);
}

#[test]
fn opus_chapters_round_trip() {
    let chapters = vec![chapter(0, 0, 1400, "One"), chapter(1, 1400, 3000, "Two")];
    let mut extradata = opus_head();
    extradata.extend_from_slice(&opus_tags());
    let bytes = write_ogg_chapters(
        CodecId::Opus,
        extradata,
        48_000,
        &[vec![0x78u8, 0, 0]],
        22,
        &chapters,
    );
    let (header, _) = demux_stream(bytes);
    assert_eq!(header.chapters.len(), 2);
    assert_eq!(header.chapters[0].start, 0);
    assert_eq!(header.chapters[0].title(), Some("One"));
    assert_eq!(header.chapters[1].start, 1400);
    assert_eq!(header.chapters[1].title(), Some("Two"));
    assert_eq!(header.chapters[0].end, 1400);
    assert_eq!(header.chapters[1].end, NOPTS_VALUE);
}

#[test]
fn chapter_second_rounding_matches_ffmpeg() {
    // FFmpeg's writer rounds the seconds and rescales the milliseconds
    // separately, so 2.5 s is written as CHAPTER000=00:00:03.500 (verified
    // against ffmpeg -c:a libopus output) and reads back as 3.5 s.
    let chapters = vec![chapter(0, 2500, 3000, "Half")];
    let bytes = write_ogg_chapters(
        CodecId::Vorbis,
        vorbis_extradata(),
        44_100,
        &[vec![0u8]],
        24,
        &chapters,
    );
    let (header, _) = demux_stream(bytes);
    assert_eq!(header.chapters[0].start, 3500);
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
fn ffmpeg_chaptered_ogg_matches_ffprobe() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-ogg-chapters-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let meta = dir.join("chapters.txt");
    std::fs::write(
        &meta,
        ";FFMETADATA1\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1200\ntitle=Intro\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=1200\nEND=3000\ntitle=Outro\n",
    )
    .unwrap();
    let ogg = dir.join("chapters.ogg");
    // FFmpeg's Ogg muxer writes chapters into the OpusTags comment header.
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-f",
            "ffmetadata",
            "-i",
            meta.to_str().unwrap(),
            "-map",
            "0:a",
            "-map_chapters",
            "1",
            "-t",
            "3",
            "-c:a",
            "libopus",
            ogg.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write chaptered Ogg");

    // Ground truth from FFmpeg's own Ogg demuxer, one CSV line per chapter:
    // chapter,<id>,<time_base>,<start>,<start_time>,<end>,<end_time>,<title>
    let output = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_chapters",
            "-of",
            "csv",
            ogg.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe");
    assert!(output.status.success());
    let expected: Vec<(i64, String)> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.starts_with("chapter,"))
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            (fields[3].parse().unwrap(), fields[7].to_string())
        })
        .collect();
    assert_eq!(expected.len(), 2);

    let input = oxmpeg_format::context::InputContext::open(ogg.to_str().unwrap()).unwrap();
    assert_eq!(input.chapters.len(), expected.len());
    for (got, want) in input.chapters.iter().zip(&expected) {
        assert_eq!(got.time_base, Rational::new(1, 1000));
        assert_eq!(got.start, want.0, "chapter start");
        assert_eq!(got.title(), Some(want.1.as_str()), "chapter title");
    }
    // FFmpeg derives the last end from the file duration in
    // avformat_find_stream_info(); this demuxer does not estimate the Ogg
    // duration, so only the next-start end is known.
    assert_eq!(input.chapters[0].end, expected[1].0);
    assert_eq!(input.chapters[1].end, NOPTS_VALUE);
}
#[test]
fn stale_chapter_comments_are_replaced_when_chapters_are_set() {
    // The comment header already carries a chapter, as it does after
    // demuxing a chaptered file: set_chapters() must rewrite, not append.
    let mut comment = vec![3u8];
    comment.extend_from_slice(b"vorbis");
    comment.extend_from_slice(&comment_payload(&[
        "CHAPTER009=00:00:09.000",
        "ARTIST=Someone",
    ]));
    let extradata = xiph_headers(&[vorbis_id_header(), comment, vorbis_setup_header()]);

    let chapters = vec![chapter(0, 400, 900, "New")];
    let bytes = write_ogg_chapters(
        CodecId::Vorbis,
        extradata,
        44_100,
        &[vec![0u8]],
        23,
        &chapters,
    );
    let (header, _) = demux_stream(bytes);
    assert_eq!(header.chapters.len(), 1);
    assert_eq!(header.chapters[0].start, 400);
    assert_eq!(header.chapters[0].title(), Some("New"));
    // Unrelated comments survive the rewrite; the stale chapter is gone.
    assert_eq!(header.streams[0].metadata.get("artist"), Some("Someone"));
    assert_eq!(header.streams[0].metadata.get("chapter009"), None);
}
// --- FLAC ------------------------------------------------------------------

/// STREAMINFO for 44.1 kHz mono 16-bit audio, 44100 samples.
fn flac_streaminfo() -> Vec<u8> {
    let mut si = vec![0u8; 34];
    si[0..2].copy_from_slice(&4096u16.to_be_bytes());
    si[2..4].copy_from_slice(&4096u16.to_be_bytes());
    let packed = ((44_100u64) << 44) | ((16u64 - 1) << 36) | 44_100;
    si[10..18].copy_from_slice(&packed.to_be_bytes());
    si
}

#[test]
fn flac_header_pages_layout_crc_and_granule() {
    let si = flac_streaminfo();
    let frame = vec![0xff, 0xf8, 0x69, 0x08, 0x00, 0x00];
    let bytes = write_ogg(
        CodecId::Flac,
        si.clone(),
        44_100,
        std::slice::from_ref(&frame),
        0x0ff1_ce00,
    );
    let pages = parse_pages(&bytes);
    assert_eq!(pages.len(), 3);

    // The mapping header: magic, versions, header count 1, fLaC marker and
    // the STREAMINFO block.
    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[0].granule, 0);
    let headers = packets_in_page(&pages[0]);
    assert_eq!(headers.len(), 1);
    let head = &headers[0];
    assert_eq!(&head[..9], b"\x7fFLAC\x01\x00\x00\x01");
    assert_eq!(&head[9..13], b"fLaC");
    assert_eq!(&head[13..17], &[0x00, 0x00, 0x00, 34]);
    assert_eq!(&head[17..], si.as_slice());

    // The comment packet: last-metadata flag, VORBIS_COMMENT type.
    assert_eq!(pages[1].flags, 0);
    assert_eq!(pages[1].granule, 0);
    let comments = packets_in_page(&pages[1]);
    assert_eq!(comments.len(), 1);
    assert_eq!(comments[0][0], 0x84);
    let len = u32::from_be_bytes([0, comments[0][1], comments[0][2], comments[0][3]]) as usize;
    assert_eq!(len, comments[0].len() - 4);

    assert_eq!(pages[2].flags, PAGE_FLAG_EOS);
    assert_eq!(pages[2].granule, 1024);
    assert_eq!(packets_in_page(&pages[2]), vec![frame]);
}

#[test]
fn flac_round_trip_through_demuxer() {
    let si = flac_streaminfo();
    let payloads = vec![
        vec![0xff, 0xf8, 0x69, 0x08, 0x00, 0x11],
        vec![0xff, 0xf8, 0x69, 0x08, 0x00, 0x22],
    ];
    let bytes = write_ogg(CodecId::Flac, si.clone(), 44_100, &payloads, 12);
    let (header, packets) = demux_stream(bytes);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);
    assert_eq!(header.streams[0].codec_params.sample_rate, 44_100);
    assert_eq!(header.streams[0].codec_params.extradata, si);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        payloads
    );
}

#[test]
fn flac_granule_accumulates_from_frame_headers_without_pts() {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "5").unwrap();
    muxer
        .write_header(&mut io, &[stream(CodecId::Flac, flac_streaminfo(), 44_100)])
        .unwrap();
    // `ff f8 a9 18 00` is a fixed-block 1024-sample frame header.
    for _ in 0..3 {
        let mut packet = Packet::from_slice(&[0xff, 0xf8, 0xa9, 0x18, 0x00, 0x42]);
        packet.pts = i64::MIN;
        packet.duration = 0;
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let pages = parse_pages(&shared.lock().unwrap().clone());
    assert_eq!(pages.last().unwrap().granule, 3 * 1024);
}

/// Extradata in the Ogg FLAC mapping form (`\x7fFLAC` preamble) is accepted.
#[test]
fn flac_mapping_header_extradata_is_accepted() {
    let si = flac_streaminfo();
    let mut extradata = b"\x7fFLAC\x01\x00\x00\x01fLaC".to_vec();
    extradata.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
    extradata.extend_from_slice(&si);
    let bytes = write_ogg(
        CodecId::Flac,
        extradata,
        44_100,
        &[vec![0xff, 0xf8, 0x69, 0x08]],
        27,
    );
    let pages = parse_pages(&bytes);
    let head = &packets_in_page(&pages[0])[0];
    assert_eq!(&head[17..], si.as_slice());
}

#[test]
fn flac_chapters_round_trip() {
    // Whole-second starts: FFmpeg's chapter writer rounds the seconds and the
    // milliseconds separately, so sub-second starts come back shifted (see
    // `chapter_second_rounding_matches_ffmpeg`).
    let chapters = vec![chapter(0, 0, 1000, "A"), chapter(1, 1000, 2000, "B")];
    let bytes = write_ogg_chapters(
        CodecId::Flac,
        flac_streaminfo(),
        44_100,
        &[vec![0xff, 0xf8, 0x69, 0x08]],
        25,
        &chapters,
    );
    let (header, _) = demux_stream(bytes);
    assert_eq!(header.chapters.len(), 2);
    assert_eq!(header.chapters[0].start, 0);
    assert_eq!(header.chapters[0].title(), Some("A"));
    assert_eq!(header.chapters[1].start, 1000);
    assert_eq!(header.chapters[1].title(), Some("B"));
}

/// A STREAMINFO-wrapped extradata (`fLaC` + STREAMINFO block) is accepted too.
#[test]
fn flac_full_header_extradata_is_accepted() {
    let si = flac_streaminfo();
    let mut extradata = b"fLaC".to_vec();
    extradata.extend_from_slice(&[0x80, 0x00, 0x00, 34]); // last, STREAMINFO
    extradata.extend_from_slice(&si);
    let bytes = write_ogg(
        CodecId::Flac,
        extradata,
        44_100,
        &[vec![0xff, 0xf8, 0x69, 0x08]],
        26,
    );
    let pages = parse_pages(&bytes);
    let head = &packets_in_page(&pages[0])[0];
    assert_eq!(&head[17..], si.as_slice());
}

/// End-to-end: a real Ogg FLAC file made by ffmpeg is demuxed, remuxed by our
/// muxer, and the result is read back by ffprobe/ffmpeg with the same
/// duration, sample rate and decoded PCM.
#[test]
fn ffmpeg_flac_remux_round_trip() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-ogg-flac-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input_ogg = dir.join("input.oga");
    let output_ogg = dir.join("output.oga");

    // Ogg FLAC input: this test binary only links the Ogg demuxer, so the
    // reference is generated in the same container it is remuxed into.
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=1.5",
            "-c:a",
            "flac",
            "-f",
            "ogg",
            input_ogg.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the FLAC input");

    // Demux with our demuxer and remux with our muxer.
    let (header, packets) = demux_stream(std::fs::read(&input_ogg).unwrap());
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);
    assert_eq!(header.streams[0].codec_params.sample_rate, 44_100);
    assert!(!packets.is_empty());
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "33").unwrap();
    muxer.write_header(&mut io, &header.streams).unwrap();
    for packet in &packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let bytes = shared.lock().unwrap().clone();
    std::fs::write(&output_ogg, &bytes).unwrap();

    // ffmpeg accepts the Ogg pages and decodes them without errors.
    let output = std::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            output_ogg.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg could not read the Ogg FLAC output"
    );
    assert_eq!(String::from_utf8_lossy(&output.stderr).trim(), "");

    let probe = |path: &std::path::Path| {
        let out = std::process::Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels,duration",
                "-of",
                "default=noprint_wrappers=1",
                path.to_str().unwrap(),
            ])
            .output()
            .expect("run ffprobe");
        assert!(out.status.success(), "ffprobe failed on {}", path.display());
        let text = String::from_utf8_lossy(&out.stdout);
        let mut rate = 0u32;
        let mut channels = 0u32;
        let mut duration = 0f64;
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key {
                "sample_rate" => rate = value.parse().unwrap(),
                "channels" => channels = value.parse().unwrap(),
                "duration" => duration = value.parse().unwrap(),
                _ => {}
            }
        }
        (rate, channels, duration)
    };
    let before = probe(&input_ogg);
    let after = probe(&output_ogg);
    assert_eq!(before.0, after.0, "sample rate");
    assert_eq!(before.1, after.1, "channels");
    assert!(
        (before.2 - after.2).abs() < 1e-6,
        "duration {} vs {}",
        before.2,
        after.2
    );
    assert!((after.2 - 1.5).abs() < 1e-6, "duration {}", after.2);

    // FLAC is lossless: the decoded PCM of the remux must be identical.
    let decode = |path: &std::path::Path| {
        let out = std::process::Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-i",
                path.to_str().unwrap(),
                "-f",
                "s16le",
                "-",
            ])
            .output()
            .expect("run ffmpeg");
        assert!(out.status.success());
        out.stdout
    };
    let pcm_in = decode(&input_ogg);
    let pcm_out = decode(&output_ogg);
    assert_eq!(pcm_in.len(), pcm_out.len(), "decoded byte count");
    assert_eq!(pcm_in, pcm_out, "decoded PCM differs");

    // Sample count: the EOS granule is 1.5 s at 44.1 kHz, and our demuxer
    // reads back the same packets.
    let pages = parse_pages(&bytes);
    assert_eq!(pages.last().unwrap().granule, 66_150);
    let (_, remuxed) = demux_stream(bytes);
    assert_eq!(
        remuxed
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>()
    );
}
/// Pull every available encoded packet out of `encoder`.
fn drain_encoder(encoder: &mut dyn oxmpeg_codec::encoder::Encoder, packets: &mut Vec<Packet>) {
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("encoder error: {e}"),
        }
    }
}

/// End-to-end FLAC in Ogg: a WAV file is demuxed to raw PCM, re-encoded with
/// the native FLAC encoder and muxed into Ogg FLAC (RFC 5334 mapping).
/// The result is demuxed again and the FLAC payload decoded with the native
/// FLAC decoder; the PCM must be bit-identical to the WAV source. ffmpeg is
/// asked to decode the same file as an independent reference.
#[test]
fn flac_wav_to_ogg_native_e2e() {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_codec::encoder::EncoderBuilder;
    use oxmpeg_codec::registry::find_encoder;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::{Frame, FramePlane};
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_format::context::InputContext;
    // Link the registrations this pipeline needs.
    use oxmpeg_codec_flac_native as _;
    use oxmpeg_encoder_flac as _;
    use oxmpeg_format_wav as _;

    const RATE: u32 = 44_100;
    const CHANNELS: usize = 2;
    const FRAMES: usize = RATE as usize / 2; // 0.5 s

    // Deterministic stereo signal: 440 Hz plus a quieter 1.2 kHz harmonic on
    // the left, 660 Hz on the right.
    let mut samples = Vec::with_capacity(FRAMES * CHANNELS);
    for i in 0..FRAMES {
        let t = i as f64 / RATE as f64;
        let left = 0.6 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
            + 0.2 * (2.0 * std::f64::consts::PI * 1200.0 * t).sin();
        let right = 0.5 * (2.0 * std::f64::consts::PI * 660.0 * t).sin();
        samples.push((left * 32767.0) as i16);
        samples.push((right * 32767.0) as i16);
    }

    let dir = std::env::temp_dir().join(format!("oxmpeg-ogg-flac-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("source.wav");
    let ogg = dir.join("encoded.oga");

    // 16-bit stereo WAV: header plus the little-endian samples.
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * CHANNELS as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&((CHANNELS as u16) * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for s in &samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(&wav, &bytes).unwrap();

    // WAV demux -> native FLAC encode. The WAV demuxer hands out the raw
    // 16-bit PCM packets, so they are wrapped as audio frames directly.
    let mut input = InputContext::open(wav.to_str().unwrap()).unwrap();
    let in_params = input.streams[0].codec_params.clone();
    assert_eq!(in_params.codec_id, CodecId::PcmS16le);

    let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = in_params.channel_layout.clone();
    builder.sample_format = SampleFormat::S16;
    builder.time_base = Rational::new(1, RATE as i32);
    let mut encoder = find_encoder(CodecId::Flac)
        .expect("FLAC encoder registered")
        .create(builder)
        .expect("FLAC encoder opens");

    let mut packets: Vec<Packet> = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                let data = pkt.data.data();
                let nb_samples = (data.len() / (CHANNELS * 2)) as u32;
                let mut frame = Frame::new_audio(
                    nb_samples,
                    SampleFormat::S16,
                    RATE,
                    in_params.channel_layout.clone(),
                );
                frame.pts = pkt.pts;
                frame.time_base = Rational::new(1, RATE as i32);
                frame.audio_mut().unwrap().planes.push(FramePlane {
                    buffer: Buffer::from_slice(data),
                    offset: 0,
                    linesize: data.len(),
                });
                encoder.send_frame(Some(&frame)).unwrap();
                drain_encoder(&mut *encoder, &mut packets);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("wav demux error: {e}"),
        }
    }
    encoder.send_frame(None).unwrap();
    drain_encoder(&mut *encoder, &mut packets);
    assert!(!packets.is_empty(), "FLAC encoder emitted no packets");

    // Mux the FLAC packets into Ogg.
    let extradata = encoder.extradata().expect("FLAC STREAMINFO extradata");
    let mut params = CodecParameters::new(CodecId::Flac, MediaType::Audio);
    params.extradata = extradata;
    params.sample_rate = RATE;
    params.channel_layout = in_params.channel_layout.clone();
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, RATE as i32);
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "21").unwrap();
    muxer.write_header(&mut io, &[stream]).unwrap();
    for pkt in &packets {
        muxer.write_packet(&mut io, pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let ogg_bytes = shared.lock().unwrap().clone();
    std::fs::write(&ogg, &ogg_bytes).unwrap();

    // Demux the Ogg stream back into FLAC packets.
    let (header, demuxed) = demux_stream(ogg_bytes);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);
    assert_eq!(header.streams[0].codec_params.sample_rate, RATE);
    assert_eq!(header.streams[0].codec_params.extradata.len(), 34);
    assert_eq!(
        demuxed.len(),
        packets.len(),
        "Ogg mux/demux changed the packet count"
    );
    for (i, (a, b)) in demuxed.iter().zip(packets.iter()).enumerate() {
        assert_eq!(
            a.data.data(),
            b.data.data(),
            "Ogg mux/demux changed FLAC packet {i}"
        );
    }

    // Native FLAC decode of the demuxed payload.
    let mut decoder = DecoderBuilder::new(header.streams[0].codec_params.clone())
        .open()
        .unwrap();
    assert_eq!(decoder.descriptor().name, "flac");
    let mut decoded: Vec<u8> = Vec::new();
    let collect = |decoder: &mut dyn oxmpeg_codec::decoder::Decoder, out: &mut Vec<u8>| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let audio = frame
                    .audio()
                    .expect("FLAC decoder produced a non-audio frame");
                assert_eq!(audio.format, SampleFormat::S16);
                for plane in &audio.planes {
                    out.extend_from_slice(&plane.buffer.data()[plane.offset..]);
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("flac decode error: {e}"),
        }
    };
    for pkt in &demuxed {
        decoder.send_packet(Some(pkt)).unwrap();
        collect(&mut *decoder, &mut decoded);
    }
    decoder.send_packet(None).unwrap();
    collect(&mut *decoder, &mut decoded);

    let source_pcm: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(decoded.len(), source_pcm.len(), "decoded PCM length");
    assert_eq!(
        decoded, source_pcm,
        "decoded PCM differs from the WAV source"
    );

    // Independent reference: ffmpeg decodes our Ogg FLAC to the same PCM.
    let mut ffmpeg_checked = false;
    if let Some(ffmpeg) = find_program("ffmpeg") {
        ffmpeg_checked = true;
        let out = std::process::Command::new(ffmpeg)
            .args([
                "-v",
                "error",
                "-i",
                ogg.to_str().unwrap(),
                "-f",
                "s16le",
                "-",
            ])
            .output()
            .expect("run ffmpeg");
        assert!(
            out.status.success(),
            "ffmpeg could not decode our Ogg FLAC: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout.len(), source_pcm.len(), "ffmpeg PCM length");
        assert_eq!(
            out.stdout, source_pcm,
            "ffmpeg decoded PCM differs from the WAV source"
        );
    }
    eprintln!(
        "flac_wav_to_ogg_native_e2e: {} frames, {} FLAC packets, {} PCM bytes, \
         native decode == source, ffmpeg reference checked: {ffmpeg_checked}",
        FRAMES,
        packets.len(),
        source_pcm.len()
    );
}

// --- Theora ----------------------------------------------------------------

/// Identification header carrying the fields the muxer reads: version 3.2.1,
/// 10 fps and a 6-bit keyframe granule shift. Same layout as the demuxer
/// tests' `theora_id_header()` in `tests.rs`.
fn theora_id_header() -> Vec<u8> {
    let mut p = vec![0u8; 42];
    p[..7].copy_from_slice(b"\x80theora");
    p[7..10].copy_from_slice(&[3, 2, 1]);
    p[22..26].copy_from_slice(&10u32.to_be_bytes()); // frame rate denominator
    p[26..30].copy_from_slice(&1u32.to_be_bytes()); // frame rate numerator
    let kfgshift = 6u32;
    p[40] = ((kfgshift >> 3) & 3) as u8;
    p[41] = ((kfgshift & 7) << 5) as u8;
    p
}

fn theora_comment_header() -> Vec<u8> {
    let mut p = vec![0x81];
    p.extend_from_slice(b"theora");
    p.extend_from_slice(&comment_payload(&["TITLE=Sample"]));
    p
}

fn theora_setup_header() -> Vec<u8> {
    let mut p = vec![0x82];
    p.extend_from_slice(b"theora");
    p.extend_from_slice(&[0xaa; 16]);
    p
}

fn theora_extradata() -> Vec<u8> {
    xiph_headers(&[
        theora_id_header(),
        theora_comment_header(),
        theora_setup_header(),
    ])
}

fn video_stream(codec: CodecId, extradata: Vec<u8>, time_base: Rational) -> Stream {
    let mut params = CodecParameters::new(codec, MediaType::Video);
    params.extradata = extradata;
    params.width = 64;
    params.height = 64;
    let mut stream = Stream::new(0, params);
    stream.time_base = time_base;
    stream
}

/// Mux `frames` (`(payload, keyframe)`) at one frame per tick, 10 fps.
fn write_theora(frames: &[(Vec<u8>, bool)], serial: u32) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", &serial.to_string()).unwrap();
    let stream = video_stream(CodecId::Theora, theora_extradata(), Rational::new(1, 10));
    muxer.write_header(&mut io, &[stream]).unwrap();
    for (i, (data, key)) in frames.iter().enumerate() {
        let mut packet = Packet::from_slice(data);
        packet.pts = i as i64;
        packet.duration = 1;
        if *key {
            packet.flags = PacketFlags::KEY;
        }
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// A Theora data packet: bit 0x40 clear marks a keyframe.
fn theora_frame(i: u8, key: bool) -> Vec<u8> {
    vec![if key { 0x00 } else { 0x40 }, i]
}

#[test]
fn theora_header_pages_and_keyframe_granules() {
    // Nine frames so the last one is a keyframe: it must stay pending until
    // the trailer, which flushes it as the EOS page.
    let frames: Vec<(Vec<u8>, bool)> = (0..9u8)
        .map(|i| (theora_frame(i, i % 4 == 0), i % 4 == 0))
        .collect();
    let bytes = write_theora(&frames, 0x7e);
    let pages = parse_pages(&bytes);
    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[0].granule, 0);
    assert_eq!(packets_in_page(&pages[0]), vec![theora_id_header()]);
    assert_eq!(pages[1].flags, 0);
    assert_eq!(
        packets_in_page(&pages[1]),
        vec![theora_comment_header(), theora_setup_header()]
    );

    // Every keyframe opens its own timestamped page; the granule is
    // `(frame index of the keyframe) << kfgshift | frames since it`. The
    // first keyframe ends at frame 1 (pts 0 plus one frame duration), so its
    // granule is 1 << 6, exactly what libtheora writes (see the .ogv fixture).
    let data: Vec<&ParsedPage> = pages[2..].iter().collect();
    assert_eq!(data.len(), 5);
    assert_eq!(data[0].granule, 1 << 6);
    assert_eq!(data[1].granule, (1 << 6) | 3);
    assert_eq!(data[2].granule, 5 << 6);
    assert_eq!(data[3].granule, (5 << 6) | 3);
    assert_eq!(data[4].granule, 9 << 6);
    assert_eq!(data[4].flags, PAGE_FLAG_EOS);
    assert_eq!(packets_in_page(data[4]), vec![theora_frame(8, true)]);

    // Round trip: the demuxer recovers the same payloads and keyframe flags.
    let (_, packets) = demux_stream(bytes);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        frames
            .iter()
            .map(|(data, _)| data.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        packets
            .iter()
            .map(|p| p.flags.contains(PacketFlags::KEY))
            .collect::<Vec<_>>(),
        frames.iter().map(|(_, key)| *key).collect::<Vec<_>>()
    );
}

/// A real libtheora stream: 64x64, 10 fps, 12 frames, keyframe interval 4.
const THEORA_SAMPLE: &[u8] = include_bytes!("../tests/data/theora_sample.ogv");

/// Demux the fixture, remux it through the Ogg muxer, demux again: every
/// packet payload and keyframe flag must be identical.
#[test]
fn theora_remux_round_trip_through_demuxer() {
    let (header, packets) = demux_stream(THEORA_SAMPLE.to_vec());
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Theora);
    assert!(packets.len() >= 12);
    let time_base = header.streams[0].time_base;
    assert_eq!(time_base, Rational::new(1, 10));

    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "1234").unwrap();
    muxer.write_header(&mut io, &header.streams).unwrap();
    for packet in &packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let remuxed = shared.lock().unwrap().clone();

    let (header2, packets2) = demux_stream(remuxed);
    assert_eq!(header2.streams[0].codec_params.codec_id, CodecId::Theora);
    assert_eq!(header2.streams[0].time_base, time_base);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        packets2
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        "packet payloads must survive the remux unchanged"
    );
    assert_eq!(
        packets
            .iter()
            .map(|p| p.flags.contains(PacketFlags::KEY))
            .collect::<Vec<_>>(),
        packets2
            .iter()
            .map(|p| p.flags.contains(PacketFlags::KEY))
            .collect::<Vec<_>>(),
        "keyframe flags must survive the remux unchanged"
    );
}

/// ffmpeg must read the remuxed file cleanly and report the same duration.
#[test]
fn ffmpeg_reads_remuxed_theora() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let (header, packets) = demux_stream(THEORA_SAMPLE.to_vec());
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "77").unwrap();
    muxer.write_header(&mut io, &header.streams).unwrap();
    for packet in &packets {
        muxer.write_packet(&mut io, packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();

    let dir = std::env::temp_dir().join(format!("oxmpeg-ogg-theora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.ogv");
    std::fs::write(&out, shared.lock().unwrap().clone()).unwrap();

    let output = std::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            out.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg could not decode the remuxed Theora: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stderr).trim(),
        "",
        "ffmpeg reported errors for the remuxed Theora"
    );

    let probe_duration = |path: &std::path::Path| -> f64 {
        let out = std::process::Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path.to_str().unwrap(),
            ])
            .output()
            .expect("run ffprobe");
        assert!(out.status.success(), "ffprobe failed on {}", path.display());
        String::from_utf8_lossy(&out.stdout).trim().parse().unwrap()
    };
    let input = dir.join("input.ogv");
    std::fs::write(&input, THEORA_SAMPLE).unwrap();
    let before = probe_duration(&input);
    let after = probe_duration(&out);
    assert!(
        (before - after).abs() < 1e-6,
        "duration changed: {before} vs {after}"
    );
    assert!((after - 1.2).abs() < 1e-6, "duration {after}");
}

#[test]
fn rejects_bad_streams_and_bad_extradata() {
    let (io, _) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    assert_eq!(
        muxer.write_header(&mut io, &[]).err(),
        Some(Error::StreamNotFound)
    );
    assert_eq!(
        muxer
            .write_header(&mut io, &[stream(CodecId::Vorbis, Vec::new(), 44_100)])
            .err(),
        Some(Error::InvalidData)
    );
    assert_eq!(
        muxer
            .write_header(&mut io, &[stream(CodecId::H264, Vec::new(), 44_100)])
            .err(),
        Some(Error::InvalidArgument)
    );
    let packet = Packet::from_slice(b"x");
    assert_eq!(
        muxer.write_packet(&mut io, &packet).err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn factory_descriptor_and_registration() {
    let factory = OggMuxerFactory;
    let desc = factory.descriptor();
    assert_eq!(desc.name, "ogg");
    assert_eq!(desc.long_name, "Ogg");
    assert_eq!(desc.extensions, "ogg");
    assert_eq!(desc.mime_types, "application/ogg");
    assert!(desc.flags.contains(OutputFormatFlags::GLOBALHEADER));
    assert_eq!(desc.audio_codec, CodecId::Vorbis);
    assert_eq!(desc.video_codec, CodecId::Theora);
    assert!(factory.create().is_ok());

    assert!(find_muxer_by_name("ogg").is_some());
    assert_eq!(
        guess_muxer_by_extension("ogg").map(|f| f.descriptor().name),
        Some("ogg")
    );
    assert!(muxers().any(|f| f.descriptor().name == "ogg"));

    // The `spx` alias selects the same Ogg muxer for Speex streams.
    assert_eq!(
        guess_muxer_by_extension("spx").map(|f| f.descriptor().name),
        Some("spx")
    );
    assert_eq!(
        find_muxer_by_name("spx").map(|f| f.descriptor().audio_codec),
        Some(CodecId::Speex)
    );
}

#[test]
fn speex_headers_are_synthesized_and_round_trip() {
    let metadata = oxmpeg_core::metadata::Metadata::new();
    let (headers, rate, packet_size) = speex_headers(&[], 8000, 1, 15_000, &metadata).unwrap();
    assert_eq!(rate, 8000);
    assert_eq!(packet_size, 160);
    assert_eq!(headers.len(), 2);
    assert_eq!(&headers[0][..8], b"Speex   ");
    assert_eq!(
        u32::from_le_bytes(headers[0][36..40].try_into().unwrap()),
        8000
    );
    // extra_headers is forced to zero.
    assert_eq!(
        u32::from_le_bytes(headers[0][68..72].try_into().unwrap()),
        0
    );

    // An existing head is preserved; only extra_headers is cleared, and
    // whatever follows the 80-byte head is reused as the tag packet.
    let mut ext = headers[0].clone();
    ext[68..72].copy_from_slice(&7u32.to_le_bytes());
    ext.extend_from_slice(b"tags");
    let (h2, _, _) = speex_headers(&ext, 8000, 1, 0, &metadata).unwrap();
    assert_eq!(h2[0], headers[0]);
    assert_eq!(h2[1], b"tags");

    let payloads = [vec![1u8; 38], vec![2u8; 38]];
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = OggMuxer::new();
    muxer.set_option("serial", "77").unwrap();
    muxer
        .write_header(&mut io, &[stream(CodecId::Speex, headers[0].clone(), 8000)])
        .unwrap();
    for (i, data) in payloads.iter().enumerate() {
        let mut packet = Packet::from_slice(data);
        packet.pts = i as i64 * 160;
        packet.duration = 160;
        muxer.write_packet(&mut io, &packet).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    let bytes = shared.lock().unwrap().clone();

    let pages = parse_pages(&bytes);
    assert_eq!(pages[0].flags, PAGE_FLAG_BOS);
    assert_eq!(pages[1].granule, 0);
    let last = pages.last().unwrap();
    assert_eq!(last.flags, PAGE_FLAG_EOS);
    // Two 160-sample packets at 8 kHz: granule counts decoded samples.
    assert_eq!(last.granule, 320);

    let (header, packets) = demux_stream(bytes);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Speex);
    assert_eq!(header.streams[0].codec_params.sample_rate, 8000);
    assert_eq!(
        packets
            .iter()
            .map(|p| p.data.data().to_vec())
            .collect::<Vec<_>>(),
        payloads
    );
    assert!(packets.iter().all(|p| p.duration == 160));
}
