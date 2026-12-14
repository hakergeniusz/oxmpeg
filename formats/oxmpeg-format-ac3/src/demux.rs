#![forbid(unsafe_code)]
//! Raw AC-3 / E-AC-3 demuxer.
//!
//! Follows FFmpeg's raw audio demuxers (libavformat/ac3dec.c for `ac3` and
//! `eac3`, libavformat/rawdec.c for the generic raw packet reader), except
//! that packets are split on syncframe boundaries using the frame size in the
//! header instead of being read as fixed 1024-byte chunks and re-split by the
//! AC-3 parser: oxmpeg has no separate parser layer, so the demuxer does the
//! splitting itself. Each packet is one complete AC-3 syncframe, or one
//! E-AC-3 frame set: an independent substream (`strmtyp` 0) followed by its
//! dependent substreams (`strmtyp` 1), exactly the packetization of FFmpeg's
//! AC-3 parser (`ac3_sync()` in libavcodec/ac3_parser.c, which only starts a
//! new packet on a non-dependent frame). This is what the AC-3 decoder
//! consumes anyway.
//!
//! The probe ports `ac3_eac3_probe()`: it walks syncframes from every sync
//! candidate, rejects frames whose CRC-16/ANSI over `frame[2..frame_size]`
//! is nonzero, and derives the codec id from `bsid`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{info, trace};

use crate::header::{
    AC3_HEADER_SIZE, EAC3_FRAME_TYPE_DEPENDENT, channel_layout, crc16_ansi, find_sync, parse_header,
};

/// Initial read size for probing/header parsing.
const INITIAL_READ_SIZE: usize = 64 * 1024;
/// Chunk size used while waiting for the rest of a frame.
const READ_CHUNK_SIZE: usize = 32 * 1024;

/// Raw AC-3 or E-AC-3 file demuxer.
///
/// One demuxer handles both codecs: the syncframe header decides whether a
/// packet belongs to AC-3 or E-AC-3, exactly like FFmpeg's AC-3 parser
/// switches the codec id when `bsid > 10`.
#[derive(Default)]
pub struct Ac3Demuxer {
    pending: Vec<u8>,
    eof: bool,
    next_pts: i64,
}

impl Ac3Demuxer {
    /// Create a new demuxer.
    pub fn new() -> Self {
        Self::default()
    }

    fn fill(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        let chunk = io.read_up_to(READ_CHUNK_SIZE)?;
        if chunk.is_empty() {
            self.eof = true;
        } else {
            self.pending.extend_from_slice(&chunk);
        }
        Ok(())
    }

    /// Append the dependent substreams that follow the frame just taken.
    ///
    /// FFmpeg's AC-3 parser only starts a new packet on a non-dependent frame
    /// (`ac3_sync()`: `new_frame_start = frame_type != EAC3_FRAME_TYPE_DEPENDENT`),
    /// so an E-AC-3 independent substream carries its following dependent
    /// substreams in the same packet. `substreamid` does not take part in
    /// that decision: the parser groups strictly by `strmtyp`, and the
    /// decoder consumes the dependents that belong to the independent frame.
    fn append_dependent_substreams(
        &mut self,
        io: &mut BufferedIo,
        frame: &mut Vec<u8>,
    ) -> Result<()> {
        loop {
            while self.pending.len() < AC3_HEADER_SIZE && !self.eof {
                self.fill(io)?;
            }
            if self.pending.len() < AC3_HEADER_SIZE {
                return Ok(());
            }
            let Ok(hdr) = parse_header(&self.pending) else {
                return Ok(());
            };
            if !hdr.is_eac3() || hdr.frame_type != EAC3_FRAME_TYPE_DEPENDENT {
                return Ok(());
            }
            while self.pending.len() < hdr.frame_size && !self.eof {
                self.fill(io)?;
            }
            if self.pending.len() < hdr.frame_size {
                // Truncated trailing substream; the EOF path reports it.
                return Ok(());
            }
            trace!(
                frame_size = hdr.frame_size,
                substream_id = hdr.substream_id,
                "merging E-AC-3 dependent substream"
            );
            frame.extend(self.pending.drain(..hdr.frame_size));
        }
    }
}

/// Find the first offset that starts a complete, CRC-valid, primary syncframe.
fn find_start(data: &[u8]) -> Option<usize> {
    let mut from = 0;
    while let Some(rel) = find_sync(&data[from..]) {
        let pos = from + rel;
        if let Ok(hdr) = parse_header(&data[pos..])
            && hdr.is_primary()
            && data.len() >= pos + hdr.frame_size
            && crc16_ansi(&data[pos + 2..pos + hdr.frame_size]) == 0
        {
            return Some(pos);
        }
        from = pos + 1;
    }
    None
}

impl Demuxer for Ac3Demuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut data = io.read_up_to(INITIAL_READ_SIZE)?;
        if data.is_empty() {
            return Err(Error::InvalidData);
        }

        let start = loop {
            if let Some(pos) = find_start(&data) {
                break pos;
            }
            let more = io.read_up_to(READ_CHUNK_SIZE)?;
            if more.is_empty() {
                return Err(Error::InvalidData);
            }
            data.extend_from_slice(&more);
        };

        let hdr = parse_header(&data[start..]).map_err(|_| Error::InvalidData)?;
        let mut params = CodecParameters::new(hdr.codec_id(), MediaType::Audio);
        params.sample_rate = hdr.sample_rate;
        params.channel_layout = channel_layout(hdr.channel_mode, hdr.lfe_on);
        params.bit_rate = i64::from(hdr.bit_rate);

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, hdr.sample_rate.max(1) as i32);

        info!(
            codec = ?hdr.codec_id(),
            sample_rate = hdr.sample_rate,
            channels = hdr.channels,
            bit_rate = hdr.bit_rate,
            frame_size = hdr.frame_size,
            "AC-3 stream opened"
        );

        if io.is_seekable() {
            io.seek(start as u64)?;
        } else {
            self.pending = data[start..].to_vec();
        }

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: oxmpeg_core::metadata::Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if self.pending.len() < AC3_HEADER_SIZE && !self.eof {
                self.fill(io)?;
            }
            if self.pending.len() < 2 {
                return Err(Error::Eof);
            }

            // Resynchronize on the next syncword, dropping garbage.
            if self.pending[0..2] != [0x0b, 0x77] {
                match find_sync(&self.pending) {
                    Some(pos) => {
                        trace!(dropped = pos, "AC-3 resync");
                        self.pending.drain(..pos);
                    }
                    None => {
                        // Keep the last byte: it may be the 0x0B half of a
                        // syncword split across reads.
                        let keep = self.pending.len() - 1;
                        self.pending.drain(..keep);
                        if self.eof {
                            return Err(Error::Eof);
                        }
                        self.fill(io)?;
                        continue;
                    }
                }
            }

            if self.pending.len() < AC3_HEADER_SIZE {
                if self.eof {
                    return Err(Error::Eof);
                }
                self.fill(io)?;
                continue;
            }

            let hdr = match parse_header(&self.pending) {
                Ok(hdr) => hdr,
                Err(err) => {
                    trace!(?err, "invalid AC-3 header, resyncing");
                    self.pending.drain(..1);
                    continue;
                }
            };

            if self.pending.len() < hdr.frame_size {
                if self.eof {
                    return Err(Error::Eof);
                }
                self.fill(io)?;
                continue;
            }

            let mut frame: Vec<u8> = self.pending.drain(..hdr.frame_size).collect();
            self.append_dependent_substreams(io, &mut frame)?;
            let mut packet = Packet::from_slice(&frame);
            packet.pts = self.next_pts;
            packet.dts = self.next_pts;
            // A frame set lasts as long as its first (independent) frame;
            // dependent substreams cover the same time span.
            packet.duration = i64::from(hdr.samples());
            packet.stream_index = 0;
            self.next_pts += i64::from(hdr.samples());
            return Ok(packet);
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            self.pending.clear();
            self.eof = false;
            return Ok(());
        }
        Err(Error::PatchwelcomeNotImplemented)
    }
}

/// Probe a buffer as raw AC-3 or E-AC-3, like FFmpeg's `ac3_eac3_probe()`.
///
/// `expected` is the codec id of the demuxer being probed: AC-3 data scores 0
/// for the E-AC-3 demuxer and vice versa, matching FFmpeg's two separate
/// input formats.
pub fn probe(buf: &[u8], expected: CodecId) -> i32 {
    use oxmpeg_format::demuxer::PROBE_SCORE_EXTENSION;

    let mut max_frames = 0usize;
    let mut first_frames = 0usize;
    let mut codec_id = CodecId::Ac3;

    let mut buf_pos = 0;
    while buf_pos < buf.len() {
        let has_sync = buf_pos + 1 < buf.len() && buf[buf_pos] == 0x0b && buf[buf_pos + 1] == 0x77;
        if buf_pos > 0 && !has_sync {
            buf_pos += 1;
            continue;
        }

        let mut pos = buf_pos;
        let mut frames = 0usize;
        while pos < buf.len() {
            // FFmpeg's probe skips a 16-byte 0x01 0x10 block before a frame.
            if buf[pos..].starts_with(&[0x01, 0x10]) {
                if pos + 16 > buf.len() {
                    break;
                }
                pos += 16;
            }
            let Ok(hdr) = parse_header(&buf[pos..]) else {
                break;
            };
            if pos + hdr.frame_size > buf.len() {
                break;
            }
            if crc16_ansi(&buf[pos + 2..pos + hdr.frame_size]) != 0 {
                break;
            }
            if hdr.is_eac3() {
                codec_id = CodecId::Eac3;
            }
            pos += hdr.frame_size;
            frames += 1;
        }

        max_frames = max_frames.max(frames);
        if buf_pos == 0 {
            first_frames = frames;
        }
        buf_pos += 1;
    }

    if codec_id != expected {
        return 0;
    }
    if first_frames >= 7 {
        PROBE_SCORE_EXTENSION + 2
    } else if max_frames > 200 {
        PROBE_SCORE_EXTENSION
    } else if max_frames >= 4 {
        PROBE_SCORE_EXTENSION / 2
    } else if max_frames >= 1 {
        1
    } else {
        0
    }
}

/// Raw AC-3 demuxer factory (FFmpeg's `ff_ac3_demuxer`).
struct Ac3DemuxerFactory;

impl DemuxerFactory for Ac3DemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "ac3",
            long_name: "raw AC-3",
            extensions: "ac3",
            mime_types: "audio/x-ac3",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        probe(data.buf, CodecId::Ac3)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Ac3Demuxer::new()))
    }
}

inventory::submit!(&Ac3DemuxerFactory as &dyn DemuxerFactory);

/// Raw E-AC-3 demuxer factory (FFmpeg's `ff_eac3_demuxer`).
struct Eac3DemuxerFactory;

impl DemuxerFactory for Eac3DemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "eac3",
            long_name: "raw E-AC-3",
            extensions: "eac3,ec3",
            mime_types: "audio/x-eac3",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        probe(data.buf, CodecId::Eac3)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Ac3Demuxer::new()))
    }
}

inventory::submit!(&Eac3DemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

    /// In-memory `IoContext` so the tests do not touch the filesystem.
    struct MemIo {
        data: Vec<u8>,
        pos: usize,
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
            self.pos = match pos {
                SeekFrom::Start(p) => p as usize,
                SeekFrom::Current(_) | SeekFrom::End(_) => return Err(Error::InvalidData),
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
            true
        }
    }

    /// Encode bits MSB-first into bytes.
    fn bits_to_bytes(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, bit) in bits.iter().enumerate() {
            if *bit {
                out[i / 8] |= 1 << (7 - i % 8);
            }
        }
        out
    }

    fn push(bits: &mut Vec<bool>, value: u32, n: u32) {
        for shift in (0..n).rev() {
            bits.push((value >> shift) & 1 != 0);
        }
    }

    /// A synthetic AC-3 syncframe with a CRC-16/ANSI valid trailer.
    ///
    /// `frmsizecod` 0 at 48 kHz is a 128-byte frame, enough room for the
    /// header plus a payload and `crc2`.
    fn synthetic_ac3_frame(tag: u8) -> Vec<u8> {
        let mut bits = Vec::new();
        push(&mut bits, 0x0b77, 16);
        push(&mut bits, 0, 16); // crc1
        push(&mut bits, 0, 2); // fscod 48 kHz
        push(&mut bits, 0, 6); // frmsizecod -> 64 words
        push(&mut bits, 8, 5); // bsid
        push(&mut bits, 0, 3); // bsmod
        push(&mut bits, 2, 3); // acmod stereo
        push(&mut bits, 0, 2); // dsurmod
        push(&mut bits, 0, 1); // lfeon
        let mut frame = bits_to_bytes(&bits);
        frame.resize(128 - 2, tag);
        let crc = crc16_ansi(&frame[2..]);
        frame.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(crc16_ansi(&frame[2..]), 0, "synthetic CRC must verify");
        frame
    }

    /// A synthetic E-AC-3 syncframe with a CRC-16/ANSI valid trailer.
    ///
    /// `frame_type` is `strmtyp` (0 independent, 1 dependent) and
    /// `substream_id` is `substreamid`.
    fn synthetic_eac3_substream(tag: u8, frame_type: u32, substream_id: u32) -> Vec<u8> {
        let mut bits = Vec::new();
        push(&mut bits, 0x0b77, 16);
        push(&mut bits, frame_type, 2); // strmtyp
        push(&mut bits, substream_id, 3); // substreamid
        push(&mut bits, 63, 11); // frmsiz -> 64 words = 128 bytes
        push(&mut bits, 0, 2); // fscod 48 kHz
        push(&mut bits, 3, 2); // numblkscod 6 blocks
        push(&mut bits, 2, 3); // acmod stereo
        push(&mut bits, 0, 1); // lfeon
        push(&mut bits, 16, 5); // bsid
        let mut frame = bits_to_bytes(&bits);
        frame.resize(128 - 2, tag);
        let crc = crc16_ansi(&frame[2..]);
        frame.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(crc16_ansi(&frame[2..]), 0, "synthetic CRC must verify");
        frame
    }

    fn synthetic_eac3_frame(tag: u8) -> Vec<u8> {
        synthetic_eac3_substream(tag, 0, 0)
    }

    #[test]
    fn merges_eac3_dependent_substreams_into_the_independent_packet() {
        let ind1 = synthetic_eac3_substream(0x10, 0, 0);
        let dep1 = synthetic_eac3_substream(0x11, 1, 1);
        let ind2 = synthetic_eac3_substream(0x20, 0, 0);
        let dep2 = synthetic_eac3_substream(0x21, 1, 1);
        let dep3 = synthetic_eac3_substream(0x22, 1, 2);

        let mut data = ind1.clone();
        for frame in [&dep1, &ind2, &dep2, &dep3] {
            data.extend_from_slice(frame);
        }

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();

        // One packet per independent substream, dependents included.
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), [ind1, dep1].concat());
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 1536);

        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data(), [ind2, dep2, dep3].concat());
        assert_eq!(p2.pts, 1536);
        assert_eq!(p2.duration, 1536);

        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn does_not_merge_dependent_substreams_across_garbage() {
        let ind = synthetic_eac3_substream(0x30, 0, 0);
        let dep = synthetic_eac3_substream(0x31, 1, 1);

        let mut data = ind.clone();
        data.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        data.extend_from_slice(&dep);

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();

        // The garbage stops the merge; the dependent is resynced into its
        // own packet on the next call.
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), ind.as_slice());
        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data(), dep.as_slice());
    }

    #[test]
    fn truncated_trailing_dependent_substream_is_not_merged() {
        let ind = synthetic_eac3_substream(0x40, 0, 0);
        let dep = synthetic_eac3_substream(0x41, 1, 1);

        let mut data = ind.clone();
        data.extend_from_slice(&dep[..dep.len() - 4]);

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();

        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), ind.as_slice());
        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    fn io_with(data: Vec<u8>) -> BufferedIo {
        BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
    }

    #[test]
    fn demuxes_ac3_frames() {
        let f1 = synthetic_ac3_frame(0x11);
        let f2 = synthetic_ac3_frame(0x22);
        let mut data = f1.clone();
        data.extend_from_slice(&f2);

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::Ac3);
        assert_eq!(params.sample_rate, 48_000);
        assert_eq!(params.channel_layout.nb_channels, 2);
        assert_eq!(params.bit_rate, 32_000);
        assert_eq!(header.streams[0].time_base, Rational::new(1, 48_000));

        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), f1.as_slice());
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 1536);

        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data(), f2.as_slice());
        assert_eq!(p2.pts, 1536);

        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn demuxes_eac3_frames() {
        let f1 = synthetic_eac3_frame(0x33);
        let mut data = f1.clone();
        data.extend_from_slice(&synthetic_eac3_frame(0x44));

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::Eac3);
        assert_eq!(params.sample_rate, 48_000);
        assert_eq!(params.channel_layout.nb_channels, 2);

        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), f1.as_slice());
        assert_eq!(p1.duration, 1536);
    }

    #[test]
    fn resyncs_after_garbage_between_frames() {
        let first = synthetic_ac3_frame(0x55);
        let second = synthetic_ac3_frame(0x66);

        let mut data = first.clone();
        data.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        data.extend_from_slice(&second);

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();

        // read_header stopped on the first frame; the garbage between the two
        // frames is dropped by read_packet's resync.
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), first.as_slice());
        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data(), second.as_slice());
        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn read_header_skips_a_bad_crc_frame() {
        let mut bad = synthetic_ac3_frame(0x66);
        let last = bad.len() - 1;
        bad[last] ^= 0xff; // break crc2
        let good = synthetic_ac3_frame(0x55);

        let mut data = bad;
        data.extend_from_slice(&good);

        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();
        let packet = dmx.read_packet(&mut io).unwrap();
        assert_eq!(packet.data.data(), good.as_slice());
    }

    #[test]
    fn read_header_rejects_non_ac3() {
        let mut io = io_with(vec![0u8; 512]);
        let mut dmx = Ac3Demuxer::new();
        assert!(matches!(dmx.read_header(&mut io), Err(Error::InvalidData)));
    }

    #[test]
    fn read_header_skips_garbage_prefix() {
        let frame = synthetic_ac3_frame(0x77);
        let mut data = vec![0u8; 100];
        data.extend_from_slice(&frame);
        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();
        let packet = dmx.read_packet(&mut io).unwrap();
        assert_eq!(packet.data.data(), frame.as_slice());
    }

    #[test]
    fn byte_seek_is_supported() {
        let f1 = synthetic_ac3_frame(0x01);
        let f2 = synthetic_ac3_frame(0x02);
        let mut data = f1.clone();
        data.extend_from_slice(&f2);
        let mut io = io_with(data);
        let mut dmx = Ac3Demuxer::new();
        dmx.read_header(&mut io).unwrap();
        dmx.seek(&mut io, 0, 128, SeekFlags::BYTE).unwrap();
        let packet = dmx.read_packet(&mut io).unwrap();
        assert_eq!(packet.data.data(), f2.as_slice());
    }

    #[test]
    fn probe_scores_ac3_and_eac3_separately() {
        let mut ac3 = Vec::new();
        for _ in 0..8 {
            ac3.extend_from_slice(&synthetic_ac3_frame(0));
        }
        assert!(probe(&ac3, CodecId::Ac3) > 0);
        assert_eq!(probe(&ac3, CodecId::Eac3), 0);

        let mut eac3 = Vec::new();
        for _ in 0..8 {
            eac3.extend_from_slice(&synthetic_eac3_frame(0));
        }
        assert!(probe(&eac3, CodecId::Eac3) > 0);
        assert_eq!(probe(&eac3, CodecId::Ac3), 0);

        assert_eq!(probe(&[0u8; 64], CodecId::Ac3), 0);
    }

    #[test]
    fn probe_score_matches_ffmpeg_thresholds() {
        use oxmpeg_format::demuxer::PROBE_SCORE_EXTENSION;

        let one = synthetic_ac3_frame(0);
        assert_eq!(probe(&one, CodecId::Ac3), 1);
        let four: Vec<u8> = (0..4).flat_map(|_| synthetic_ac3_frame(0)).collect();
        assert_eq!(probe(&four, CodecId::Ac3), PROBE_SCORE_EXTENSION / 2);
        let seven: Vec<u8> = (0..7).flat_map(|_| synthetic_ac3_frame(0)).collect();
        assert_eq!(probe(&seven, CodecId::Ac3), PROBE_SCORE_EXTENSION + 2);
    }
}
