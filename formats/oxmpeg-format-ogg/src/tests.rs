//! Unit tests using synthetic Ogg pages.

use std::io::SeekFrom;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{PROBE_SCORE_MAX, ProbeData};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::DemuxerFactory;

use crate::crc::page_crc;
use crate::demuxer::OggDemuxerFactory;

/// In-memory I/O context for synthetic streams.
struct MemIo {
    data: Vec<u8>,
    pos: usize,
    /// `false` models a pipe: no seeking, like a non-seekable AVIOContext.
    seekable: bool,
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = (self.data.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        if !self.seekable {
            return Err(Error::InvalidArgument);
        }
        self.pos = match pos {
            SeekFrom::Start(p) => p as usize,
            SeekFrom::Current(p) => (self.pos as i64 + p).max(0) as usize,
            SeekFrom::End(p) => (self.data.len() as i64 + p).max(0) as usize,
        };
        Ok(self.pos as u64)
    }
    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }
    fn size(&mut self) -> Result<u64> {
        Ok(self.data.len() as u64)
    }
    fn is_seekable(&self) -> bool {
        self.seekable
    }
}

/// Build a complete Ogg page with a valid CRC.
fn make_page(
    version: u8,
    flags: u8,
    granule: u64,
    serial: u32,
    seq: u32,
    payload: &[u8],
) -> Vec<u8> {
    // Split the payload into 255-byte segments terminated by a short segment.
    let mut segments = Vec::new();
    let mut remaining = payload.len();
    let mut off = 0;
    while remaining > 0 {
        let n = remaining.min(255);
        segments.push(n as u8);
        off += n;
        remaining -= n;
    }
    if segments.is_empty() {
        segments.push(0);
    }

    let mut page = Vec::new();
    page.extend_from_slice(b"OggS");
    page.push(version);
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
    page.push(segments.len() as u8);
    page.extend_from_slice(&segments);
    page.extend_from_slice(&payload[..off]);

    let crc = page_crc(&page);
    page[22..26].copy_from_slice(&crc.to_be_bytes());
    page
}

/// A synthetic FLAC STREAMINFO header packet (51 bytes).
fn flac_streaminfo() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"\x7fFLAC");
    p.push(1); // major version
    p.push(0); // minor version
    p.extend_from_slice(&1u16.to_be_bytes()); // header count
    p.extend_from_slice(b"fLaC");
    p.extend_from_slice(&34u32.to_be_bytes()); // METADATA_BLOCK_HEADER length
    let mut si = vec![0u8; 34];
    // STREAMINFO: min/max blocksize, min/max framesize, then 20 bits of
    // sample rate (44.1 kHz), channels, bps and total samples.
    si[10] = 0x0a;
    si[11] = 0xc4;
    si[12] = 0x40; // 44100 << 4
    p.extend_from_slice(&si);
    p
}

fn buffered_io(data: Vec<u8>) -> BufferedIo {
    BufferedIo::new(Box::new(MemIo {
        data,
        pos: 0,
        seekable: true,
    }))
}

/// Like [`buffered_io`], but the source refuses to seek, like a pipe.
fn pipe_io(data: Vec<u8>) -> BufferedIo {
    BufferedIo::new(Box::new(MemIo {
        data,
        pos: 0,
        seekable: false,
    }))
}

fn vorbis_id_header() -> Vec<u8> {
    let mut p = vec![1u8];
    p.extend_from_slice(b"vorbis");
    p.extend_from_slice(&0u32.to_le_bytes()); // version
    p.push(2); // channels
    p.extend_from_slice(&44100u32.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // max bitrate
    p.extend_from_slice(&128000u32.to_le_bytes()); // nominal bitrate
    p.extend_from_slice(&0u32.to_le_bytes()); // min bitrate
    p.push(0xb8); // bs0=8, bs1=11
    p.push(1); // framing flag
    p
}

#[test]
fn crc_and_page_layout() {
    let payload = flac_streaminfo();
    let mut page = make_page(0, 2, 0, 0x1234_5678, 0, &payload);
    assert_eq!(&page[0..4], b"OggS");
    assert_eq!(page[4], 0); // version
    assert_eq!(page[5], 2); // BOS flag
    assert_eq!(u64::from_le_bytes(page[6..14].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(page[14..18].try_into().unwrap()),
        0x1234_5678
    );
    assert_eq!(u32::from_le_bytes(page[18..22].try_into().unwrap()), 0);
    let stored = u32::from_be_bytes(page[22..26].try_into().unwrap());
    page[22..26].copy_from_slice(&[0, 0, 0, 0]);
    assert_eq!(page_crc(&page), stored);
}

#[test]
fn probe_detects_ogg() {
    let factory = OggDemuxerFactory;
    let good = ProbeData {
        filename: "x.ogg",
        buf: b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00",
    };
    assert_eq!(factory.probe(&good), PROBE_SCORE_MAX);
    let bad_version = ProbeData {
        filename: "x.ogg",
        buf: b"OggS\x09\x02\x00\x00\x00\x00\x00\x00\x00\x00",
    };
    assert_eq!(factory.probe(&bad_version), 0);
    assert!(factory.create().is_ok());
}

#[test]
fn vorbis_identification_header_parsing() {
    let id = vorbis_id_header();
    assert_eq!(id.len(), 30);
    assert_eq!(&id[1..7], b"vorbis");
    // blocksize byte and framing flag live at bytes 28 and 29.
    assert_eq!(id[28], 0xb8);
    assert_eq!(id[29], 1);
}

#[test]
fn synthetic_flac_stream_demux() {
    let serial = 0xabcd_1234;
    let mut data = Vec::new();
    data.extend(make_page(0, 2, 0, serial, 0, &flac_streaminfo()));
    data.extend(make_page(0, 0, 0, serial, 1, b"\x04comment"));

    // One data page with a synthetic FLAC frame (sync 0xfff8, blocksize 256).
    let frame = [0xff, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    data.extend(make_page(0, 4, 256, serial, 2, &frame));

    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);
    assert_eq!(header.streams[0].codec_params.sample_rate, 44_100);
    assert_eq!(header.streams[0].codec_params.extradata.len(), 34);

    let pkt = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(pkt.stream_index, 0);
    assert_eq!(pkt.data.data(), &frame);
    assert!(matches!(demuxer.read_packet(&mut io), Err(Error::Eof)));
}

#[test]
fn packet_assembly_across_pages() {
    // A 300-byte packet split into a 255-byte segment on the first page and a
    // 45-byte continuation on the second (flagged CONT).
    let mut first = vec![0u8; 255];
    // 0xff makes the FLAC mapping treat this as a data packet.
    first[0] = 0xff;
    let second = vec![0x42u8; 45];
    let serial = 7;
    let mut data = Vec::new();
    data.extend(make_page(0, 2, 0, serial, 0, &flac_streaminfo()));
    data.extend(make_page(0, 0, 0, serial, 1, b"\x04comment"));
    // Explicitly build the two continuation pages (255 lacing value then 45).
    data.extend(make_continuation_page(serial, 2, 0, &[255], &first));
    data.extend(make_continuation_page(serial, 3, 0, &[45], &second));

    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    demuxer.read_header(&mut io).unwrap();
    let pkt = demuxer.read_packet(&mut io).unwrap();
    let expected: Vec<u8> = first.iter().chain(second.iter()).copied().collect();
    assert_eq!(pkt.data.data(), expected.as_slice());
}

/// Build a page with explicit lacing values (for continuation tests).
fn make_continuation_page(
    serial: u32,
    seq: u32,
    flags: u8,
    lacing: &[u8],
    payload: &[u8],
) -> Vec<u8> {
    let mut page = Vec::new();
    page.extend_from_slice(b"OggS");
    page.push(0); // version
    page.push(flags);
    page.extend_from_slice(&0u64.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&[0, 0, 0, 0]);
    page.push(lacing.len() as u8);
    page.extend_from_slice(lacing);
    page.extend_from_slice(payload);
    let crc = page_crc(&page);
    page[22..26].copy_from_slice(&crc.to_be_bytes());
    page
}

/// A Vorbis-comment payload: vendor string followed by `entries`.
fn vorbis_comments(entries: &[&str]) -> Vec<u8> {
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

/// Demux a FLAC-in-Ogg stream whose Vorbis-comment metadata block carries
/// `entries` and return the parsed header.
fn demux_flac_with_comments(entries: &[&str]) -> oxmpeg_format::demuxer::DemuxerHeader {
    let serial = 0x1234;
    let mut comment = vec![4u8, 0, 0, 0]; // VORBIS_COMMENT block; length unused by the parser
    comment.extend_from_slice(&vorbis_comments(entries));

    let mut data = Vec::new();
    data.extend(make_page(0, 2, 0, serial, 0, &flac_streaminfo()));
    data.extend(make_page(0, 0, 0, serial, 1, &comment));
    // A FLAC frame (sync 0xfff8) ends the header packets.
    data.extend(make_page(
        0,
        4,
        256,
        serial,
        2,
        &[0xff, 0xf8, 0, 0, 0, 0, 0, 0, 0, 0],
    ));

    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    demuxer.read_header(&mut io).unwrap()
}

#[test]
fn flac_comment_chapters_are_parsed() {
    let header = demux_flac_with_comments(&[
        "CHAPTER001=00:00:00.000",
        "CHAPTER001NAME=Intro",
        "CHAPTER002=00:00:01.200",
        "CHAPTER002NAME=Outro",
    ]);
    assert_eq!(header.chapters.len(), 2);
    assert_eq!(header.chapters[0].id, 1);
    assert_eq!(header.chapters[0].time_base, Rational::new(1, 1000));
    assert_eq!(header.chapters[0].start, 0);
    assert_eq!(header.chapters[0].title(), Some("Intro"));
    assert_eq!(header.chapters[1].id, 2);
    assert_eq!(header.chapters[1].start, 1200);
    assert_eq!(header.chapters[1].title(), Some("Outro"));
    // Each chapter ends where the next starts; the last end is unknown
    // because the Ogg duration is not estimated.
    assert_eq!(header.chapters[0].end, 1200);
    assert_eq!(header.chapters[1].end, NOPTS_VALUE);
    // Chapter comments are consumed, not duplicated into metadata.
    assert_eq!(header.streams[0].metadata.get("chapter001"), None);
    assert_eq!(header.streams[0].metadata.get("chapter001name"), None);
}

#[test]
fn chapter_comments_follow_ffmpeg_scan_semantics() {
    let header = demux_flac_with_comments(&[
        // No chapter 2 exists yet, so this NAME stays ordinary metadata.
        "CHAPTER002NAME=Outro",
        "CHAPTER001=00:00:01.000",
        "CHAPTER002=00:00:02.000",
        "CHAPTER001NAME=Intro",
        // Invalid timestamp: not a chapter either.
        "CHAPTER003=notatime",
        // Case-insensitive key, lenient field widths.
        "chapter004=0:0:3.500",
    ]);
    let ids: Vec<i64> = header.chapters.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![1, 2, 4]);
    assert_eq!(header.chapters[0].start, 1000);
    assert_eq!(header.chapters[0].title(), Some("Intro"));
    assert_eq!(header.chapters[1].start, 2000);
    assert_eq!(header.chapters[1].title(), None);
    assert_eq!(header.chapters[2].start, 3500);
    assert_eq!(header.chapters[0].end, 2000);
    assert_eq!(header.chapters[1].end, 3500);
    assert_eq!(header.chapters[2].end, NOPTS_VALUE);

    let metadata = &header.streams[0].metadata;
    assert_eq!(metadata.get("chapter002name"), Some("Outro"));
    assert_eq!(metadata.get("chapter003"), Some("notatime"));
}

#[test]
fn duplicate_chapter_time_entry_updates_in_place_and_clears_title() {
    let header = demux_flac_with_comments(&[
        "CHAPTER001=00:00:01.000",
        "CHAPTER001NAME=First",
        // avpriv_new_chapter() updates the id in place and av_dict_set() with
        // a NULL title removes the earlier NAME.
        "CHAPTER001=00:00:02.000",
    ]);
    assert_eq!(header.chapters.len(), 1);
    assert_eq!(header.chapters[0].id, 1);
    assert_eq!(header.chapters[0].start, 2000);
    assert_eq!(header.chapters[0].title(), None);
}
#[test]
fn invalid_crc_page_is_rejected() {
    let mut page = make_page(0, 2, 0, 1, 0, &flac_streaminfo());
    page[22] ^= 0xff; // corrupt the stored CRC
    let mut io = buffered_io(page);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    // No valid page can be assembled, so header parsing must fail.
    assert!(demuxer.read_header(&mut io).is_err());
}

#[test]
fn corrupted_payload_byte_is_rejected() {
    // Keep the stored CRC field intact and corrupt the body instead: the
    // recomputed CRC must disagree with the stored one.
    let mut page = make_page(0, 2, 0, 1, 0, &flac_streaminfo());
    let body = 27 + 1; // header + one lacing value
    page[body] ^= 0xff;
    let mut io = buffered_io(page);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    assert!(demuxer.read_header(&mut io).is_err());
}

#[test]
fn large_corrupted_page_in_a_pipe_is_skipped() {
    // The page is larger than BufferedIo's 32 KiB read buffer, so a
    // non-seekable source cannot rewind to it unless the page tail is pushed
    // back into the buffer (FFmpeg's ffio_ensure_seekback + avio_seek).
    let serial = 0x99;
    let mut data = Vec::new();
    let mut bad = make_page(0, 2, 0, serial, 0, &vec![0x55u8; 40_000]);
    bad[22] ^= 0xff; // corrupt the stored CRC
    data.extend(bad);
    // The valid stream that follows must still be demuxed.
    data.extend(make_page(0, 2, 0, serial, 0, &flac_streaminfo()));
    data.extend(make_page(0, 0, 0, serial, 1, b"\x04comment"));
    data.extend(make_page(
        0,
        4,
        256,
        serial,
        2,
        &[0xff, 0xf8, 0, 0, 0, 0, 0, 0, 0, 0],
    ));

    let mut io = pipe_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);
}

// ---------------------------------------------------------------------------
// Chained streams (concatenated Ogg files: a new serial and BOS after EOS)
// ---------------------------------------------------------------------------

/// Append one complete FLAC-in-Ogg link: the BOS/STREAMINFO pages of every
/// stream first (as the Ogg spec requires), then the comment pages, then one
/// data page per granule and stream. The last data page of each stream is EOS.
fn append_flac_link(data: &mut Vec<u8>, serials: &[u32], granules: &[u64]) {
    for &serial in serials {
        data.extend(make_page(0, 2, 0, serial, 0, &flac_streaminfo()));
    }
    for &serial in serials {
        data.extend(make_page(0, 0, 0, serial, 1, b"\x04comment"));
    }
    for (i, &granule) in granules.iter().enumerate() {
        for &serial in serials {
            let flags = if i + 1 == granules.len() { 4 } else { 0 };
            // 0xfff8 plus bs_code 8: a 256-sample FLAC frame header.
            let frame = [0xff, 0xf8, 0x80, i as u8, 0, 0, 0, 0, 0, 0];
            data.extend(make_page(0, flags, granule, serial, 2 + i as u32, &frame));
        }
    }
}

fn demux_all(
    data: Vec<u8>,
) -> (
    oxmpeg_format::demuxer::DemuxerHeader,
    Vec<oxmpeg_core::packet::Packet>,
) {
    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        packets.push(packet);
    }
    (header, packets)
}

#[test]
fn chained_link_continues_the_timeline() {
    let mut single = Vec::new();
    append_flac_link(&mut single, &[7], &[256, 512]);
    let (_, single_packets) = demux_all(single);

    let mut data = Vec::new();
    append_flac_link(&mut data, &[7], &[256, 512]);
    append_flac_link(&mut data, &[8], &[256, 512]);

    let (header, packets) = demux_all(data);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(packets.len(), 2 * single_packets.len());
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert!(
        pts.windows(2).all(|w| w[0] <= w[1]),
        "timestamps regressed: {pts:?}"
    );
    assert!(
        pts[2] >= pts[1],
        "second link restarted its timeline: {pts:?}"
    );
    // The demuxed span covers both links, unlike ffprobe's duration for a
    // chained file, which only reports the last link.
    let span = |packets: &[oxmpeg_core::packet::Packet]| {
        let last = packets.last().unwrap();
        last.pts + last.duration - packets[0].pts
    };
    assert_eq!(span(&packets), 2 * span(&single_packets));
}

#[test]
fn chained_multistream_link_reuses_the_stream_slots() {
    let mut data = Vec::new();
    append_flac_link(&mut data, &[10, 20], &[256, 512]);
    append_flac_link(&mut data, &[11, 21], &[256, 512]);

    let (header, packets) = demux_all(data);
    // The second link replaces the first link's streams in place.
    assert_eq!(header.streams.len(), 2);
    assert_eq!(packets.len(), 8);
    for idx in 0..2 {
        let pts: Vec<i64> = packets
            .iter()
            .filter(|p| p.stream_index == idx)
            .map(|p| p.pts)
            .collect();
        assert_eq!(pts.len(), 4, "stream {idx}: {pts:?}");
        assert!(
            pts.windows(2).all(|w| w[0] <= w[1]),
            "stream {idx} timestamps regressed: {pts:?}"
        );
        assert!(
            pts[2] >= pts[1],
            "stream {idx} restarted its timeline: {pts:?}"
        );
    }
}

#[test]
fn new_link_with_a_different_codec_is_rejected() {
    let mut data = Vec::new();
    append_flac_link(&mut data, &[7], &[256, 512]);
    // A BOS page for a new link whose codec differs from the open stream:
    // the stream parameters cannot change mid-file, so demuxing stops.
    data.extend(make_page(0, 2, 0, 8, 0, b"OpusHead"));

    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    demuxer.read_header(&mut io).unwrap();
    assert!(demuxer.read_packet(&mut io).is_ok());
    assert!(demuxer.read_packet(&mut io).is_ok());
    assert!(matches!(
        demuxer.read_packet(&mut io),
        Err(Error::InvalidData)
    ));
}

/// Minimal MSB-first bit writer for the Theora identification header.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit: u32,
}

impl BitWriter {
    fn put(&mut self, value: u64, count: u32) {
        for i in (0..count).rev() {
            if self.bit == 0 {
                self.bytes.push(0);
            }
            let bit = ((value >> i) & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.bit);
            self.bit = (self.bit + 1) % 8;
        }
    }
}

fn theora_id_header() -> Vec<u8> {
    let mut w = BitWriter::default();
    for &b in b"\x80theora" {
        w.put(b as u64, 8);
    }
    w.put(0x0003_0201, 24); // version
    w.put(4, 16); // width >> 4
    w.put(4, 16); // height >> 4
    w.put(64, 24); // width
    w.put(64, 24); // height
    w.put(0, 16);
    w.put(10, 32); // time base denominator
    w.put(1, 32); // time base numerator
    w.put(1, 24); // sample aspect ratio numerator
    w.put(1, 24); // sample aspect ratio denominator
    w.put(0, 38);
    w.put(6, 5); // granule shift
    assert_eq!(w.bytes.len(), 42);
    w.bytes
}

fn theora_comment_header() -> Vec<u8> {
    let mut p = vec![0x81];
    p.extend_from_slice(b"theora");
    p.extend_from_slice(&vorbis_comments(&[]));
    p
}

fn theora_setup_header() -> Vec<u8> {
    let mut p = vec![0x82];
    p.extend_from_slice(b"theora");
    p.extend_from_slice(&[0xaa; 16]);
    p
}

/// Append a Theora link with `frames` one-packet data pages. Granule positions
/// restart at zero for every link, like real chained files.
fn append_theora_link(data: &mut Vec<u8>, serial: u32, frames: u64) {
    data.extend(make_page(0, 2, 0, serial, 0, &theora_id_header()));
    data.extend(make_page(0, 0, 0, serial, 1, &theora_comment_header()));
    data.extend(make_page(0, 0, 0, serial, 2, &theora_setup_header()));
    for i in 0..frames {
        let granule = i << 6; // iframe = i, pframe = 0
        let payload = [0u8, i as u8, 0, 0];
        data.extend(make_page(0, 0, granule, serial, 3 + i as u32, &payload));
    }
}

#[test]
fn chained_theora_link_keeps_the_timeline_monotonic() {
    let mut data = Vec::new();
    append_theora_link(&mut data, 30, 3);
    append_theora_link(&mut data, 31, 3);

    let (header, packets) = demux_all(data);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(packets.len(), 6);
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert!(
        pts.windows(2).all(|w| w[0] <= w[1]),
        "timestamps regressed across the link: {pts:?}"
    );
    assert_eq!(
        pts[3],
        pts[2] + 1,
        "second link does not continue the first: {pts:?}"
    );
}

/// A Speex identification header (Ogg mapping, 80 bytes).
fn speex_header(
    rate: u32,
    mode: u32,
    channels: u32,
    frame_size: u32,
    frames_per_packet: u32,
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"Speex   ");
    p.extend_from_slice(b"1.2.0");
    p.resize(28, 0); // version string is 20 bytes
    p.extend_from_slice(&1u32.to_le_bytes()); // speex_version_id
    p.extend_from_slice(&80u32.to_le_bytes()); // header_size
    p.extend_from_slice(&rate.to_le_bytes());
    p.extend_from_slice(&mode.to_le_bytes());
    p.extend_from_slice(&4u32.to_le_bytes()); // bitstream version
    p.extend_from_slice(&channels.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // bitrate
    p.extend_from_slice(&frame_size.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // vbr
    p.extend_from_slice(&frames_per_packet.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // extra_headers
    p.extend_from_slice(&0u32.to_le_bytes()); // reserved1
    p.extend_from_slice(&0u32.to_le_bytes()); // reserved2
    assert_eq!(p.len(), 80);
    p
}

#[test]
fn synthetic_speex_stream_demux() {
    let serial = 0x5150_5358;
    let header = speex_header(16_000, 1, 2, 320, 1);
    let mut data = Vec::new();
    data.extend(make_page(0, 2, 0, serial, 0, &header));
    data.extend(make_page(
        0,
        0,
        0,
        serial,
        1,
        &vorbis_comments(&["TITLE=speex"]),
    ));
    data.extend(make_page(0, 0, 320, serial, 2, &[0x11; 20]));
    data.extend(make_page(0, 4, 640, serial, 3, &[0x22; 20]));

    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxerFactory.create().unwrap();
    let h = demuxer.read_header(&mut io).unwrap();
    assert_eq!(h.streams.len(), 1);
    assert_eq!(h.streams[0].codec_params.codec_id, CodecId::Speex);
    assert_eq!(h.streams[0].codec_params.sample_rate, 16_000);
    assert_eq!(h.streams[0].codec_params.channel_layout.nb_channels, 2);
    assert_eq!(h.streams[0].codec_params.extradata, header);
    assert_eq!(h.streams[0].time_base, Rational::new(1, 16_000));

    // packet_size = frame_size * frames_per_packet = 320.
    let p1 = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(p1.pts, 0);
    assert_eq!(p1.duration, 320);
    let p2 = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(p2.pts, 320);
    assert_eq!(p2.duration, 320);
}
