#![forbid(unsafe_code)]
//! MP2/MP3 (MPEG audio) demuxer, following FFmpeg's
//! `libavformat/mp3dec.c`.
//!
//! FFmpeg's demuxer hands 1024-byte chunks to the MPEG audio parser
//! (`AVSTREAM_PARSE_FULL_RAW`), which splits them into frames. This demuxer
//! emits one packet per MPEG audio frame directly, with the PTS counted from
//! the frame count at the stream time base `1/14112000` (the lcm of every
//! MPEG audio sample rate, `avpriv_set_pts_info(st, 64, 1, 14112000)`).
//!
//! ID3v2 tags at the start are read through [`oxmpeg_format::id3v2`] (text
//! metadata and `CHAP` chapters) and skipped; an ID3v1 tag at the end is
//! skipped. Xing/Info and VBRI headers describe the stream (frame count, byte
//! size, encoder delay/padding) and are metadata, not audio: the frame that
//! carries them is not emitted as a packet.
//!
//! Reference: FFmpeg `libavformat/mp3dec.c`,
//! `libavcodec/mpegaudiodecheader.c`.

pub mod mpa;
mod xing;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags,
    PROBE_SCORE_EXTENSION, PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::id3v2;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{info, trace};

/// Initial read size for probing/header parsing.
const INITIAL_READ_SIZE: usize = 64 * 1024;
/// Chunk size used while reading frame data.
const READ_CHUNK_SIZE: usize = 32 * 1024;
/// Search window for two consecutive frames (`mp3_read_header`).
const SYNC_SEARCH_SIZE: usize = 64 * 1024;
/// `MPA_MAX_CODED_FRAME_SIZE` from `mpegaudio.h`.
const MPA_MAX_CODED_FRAME_SIZE: usize = 1792;
/// Size of an ID3v1 tag (`ID3v1_TAG_SIZE`).
const ID3V1_TAG_SIZE: u64 = 128;

/// Stream time base: the lcm of all MPEG audio sample rates
/// (`avpriv_set_pts_info(st, 64, 1, 14112000)`).
pub const TIME_BASE: Rational = Rational::new(1, 14_112_000);

fn be32(data: &[u8]) -> u32 {
    u32::from_be_bytes([data[0], data[1], data[2], data[3]])
}

/// MPEG audio demuxer state.
#[derive(Default)]
pub struct Mp3Demuxer {
    pending: Vec<u8>,
    /// File offset of `pending[0]`.
    pending_pos: u64,
    eof: bool,
    /// End of the audio data (file size minus a trailing ID3v1 tag).
    data_end: Option<u64>,
    next_pts: i64,
    /// Frame duration in [`TIME_BASE`] units.
    frame_duration: i64,
    /// Samples to trim from the first decoded frame (encoder delay plus
    /// decoder delay), from the LAME tag.
    trim_start: u32,
    /// Samples to trim from the last decoded frame, from the LAME tag.
    trim_end: u32,
    /// Total number of audio frames from the Xing/Info tag.
    total_frames: Option<u32>,
    /// Frames emitted so far.
    emitted: u32,
    /// Byte position of each frame read so far, for seeking.
    index: Vec<(i64, u64)>,
}

impl Mp3Demuxer {
    /// Create a new demuxer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read ID3v2 tags (metadata and chapters) at the front of the input,
    /// growing `data` as needed. Returns the tags' total length.
    fn read_id3v2(
        io: &mut BufferedIo,
        data: &mut Vec<u8>,
    ) -> Result<(Metadata, Vec<Chapter>, usize)> {
        let mut metadata = Metadata::new();
        let mut tags = Vec::new();
        let mut id3_len = 0usize;
        loop {
            while data.len() < id3_len + id3v2::ID3V2_HEADER_SIZE {
                let more = io.read_up_to(id3v2::ID3V2_HEADER_SIZE)?;
                if more.is_empty() {
                    break;
                }
                data.extend_from_slice(&more);
            }
            if data.len() < id3_len + id3v2::ID3V2_HEADER_SIZE
                || !data[id3_len..].starts_with(b"ID3")
            {
                break;
            }
            let header = &data[id3_len..];
            let size = id3v2::syncsafe(&header[6..10]) as usize;
            let footer = if header[3] == 4 && header[5] & 0x10 != 0 {
                id3v2::ID3V2_HEADER_SIZE
            } else {
                0
            };
            let total = id3v2::ID3V2_HEADER_SIZE + size + footer;
            while data.len() < id3_len + total {
                let want = id3_len + total - data.len();
                let more = io.read_up_to(want)?;
                if more.is_empty() {
                    break;
                }
                data.extend_from_slice(&more);
            }
            if data.len() < id3_len + total {
                break;
            }
            match id3v2::parse_tag(&data[id3_len..]) {
                Ok(Some((tag, len))) => {
                    for (key, value) in tag.metadata.iter() {
                        if metadata.get(key).is_none() {
                            metadata.set(key, value);
                        }
                    }
                    tags.push(tag);
                    id3_len += len;
                }
                _ => break,
            }
        }
        Ok((metadata, id3v2::chapters(&tags), id3_len))
    }

    /// End of the audio data: a trailing ID3v1 tag is not audio.
    fn find_data_end(io: &mut BufferedIo) -> Option<u64> {
        if !io.is_seekable() {
            return None;
        }
        let size = io.size().ok()?;
        if size < ID3V1_TAG_SIZE {
            return Some(size);
        }
        io.seek(size - ID3V1_TAG_SIZE).ok()?;
        let mut tag = [0u8; 3];
        let id3v1 = if io.read_exact(&mut tag).is_ok() && &tag == b"TAG" {
            ID3V1_TAG_SIZE
        } else {
            0
        };
        Some(size - id3v1)
    }

    /// Read more data into `pending`, honoring the known data end.
    fn fill(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        let want = match self.data_end {
            Some(end) => {
                let read_end = self.pending_pos + self.pending.len() as u64;
                if read_end >= end {
                    self.eof = true;
                    return Ok(());
                }
                ((end - read_end) as usize).min(READ_CHUNK_SIZE)
            }
            None => READ_CHUNK_SIZE,
        };
        let chunk = io.read_up_to(want)?;
        if chunk.is_empty() {
            self.eof = true;
        } else {
            self.pending.extend_from_slice(&chunk);
        }
        Ok(())
    }

    /// Next position in `pending` that starts a frame confirmed by the
    /// header of the following frame (or by EOF inside the following frame).
    fn find_sync(&self) -> Option<usize> {
        let len = self.pending.len();
        (1..len.saturating_sub(3)).find(|&p| {
            let raw = be32(&self.pending[p..]);
            let h = match mpa::decode_header(raw) {
                Some(h) if h.frame_size > 0 => h,
                _ => return false,
            };
            let next = p + h.frame_size as usize;
            if next + 4 <= len {
                let raw2 = be32(&self.pending[next..]);
                mpa::decode_header(raw2).is_some()
                    && (raw & mpa::MP3_MASK) == (raw2 & mpa::MP3_MASK)
            } else {
                self.eof
            }
        })
    }
}

impl Demuxer for Mp3Demuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut data = io.read_up_to(INITIAL_READ_SIZE)?;
        if data.is_empty() {
            return Err(Error::InvalidData);
        }

        // ID3v2 tags are consumed before the MPEG audio parser, like
        // FFmpeg's generic ID3v2 path (FF_INFMT_FLAG_ID3V2_AUTO).
        let (metadata, chapters, id3_len) = Self::read_id3v2(io, &mut data)?;

        self.trim_start = 0;
        self.trim_end = 0;
        self.total_frames = None;
        self.emitted = 0;

        // Xing/Info or VBRI tag in the first frame: metadata, not audio.
        let mut pos = id3_len;
        let mut vbr = None;
        if data.len() >= pos + 4
            && let Some(h) = mpa::decode_header(be32(&data[pos..]))
            && h.frame_size > 0
        {
            let frame = &data[pos..];
            let mut info = xing::parse_xing(frame, &h);
            if let Some(vbri) = xing::parse_vbri(frame) {
                match &mut info {
                    Some(info) => {
                        info.frames = vbri.frames;
                        info.bytes = vbri.bytes;
                    }
                    None => info = Some(vbri),
                }
            }
            if let Some(info) = info
                && (info.frames > 0 || info.bytes > 0)
            {
                pos += h.frame_size as usize;
                vbr = Some(info);
            }
        }

        // `ffio_ensure_seekback(s->pb, 64 * 1024 + MPA_MAX_CODED_FRAME_SIZE + 4)`.
        let want = pos + SYNC_SEARCH_SIZE + MPA_MAX_CODED_FRAME_SIZE + 4;
        while data.len() < want {
            let more = io.read_up_to(want - data.len())?;
            if more.is_empty() {
                break;
            }
            data.extend_from_slice(&more);
        }

        // Find two consecutive MPEG audio frames, skipping junk.
        let short_input = data.len() < want;
        let mut start = pos;
        let mut single = None;
        let mut found = None;
        for i in 0..SYNC_SEARCH_SIZE {
            let p = pos + i;
            if p + 4 > data.len() {
                break;
            }
            let raw = be32(&data[p..]);
            let Some(h) = mpa::decode_header(raw) else {
                continue;
            };
            if h.frame_size == 0 {
                continue;
            }
            if single.is_none() {
                single = Some((p, h));
            }
            let next = p + h.frame_size as usize;
            if next + 4 <= data.len() {
                let raw2 = be32(&data[next..]);
                if mpa::decode_header(raw2).is_some()
                    && (raw & mpa::MP3_MASK) == (raw2 & mpa::MP3_MASK)
                {
                    found = Some((p, h));
                    break;
                }
            } else if short_input && next >= data.len() {
                // The second frame lies past the end of a short input.
                found = Some((p, h));
                break;
            }
        }
        if let Some((p, h)) = found {
            start = p;
            single = Some((p, h));
            trace!(start = p, "MPEG audio sync found");
        }
        let hdr = match single {
            Some((_, h)) => h,
            None => return Err(Error::InvalidData),
        };

        let spf = mpa::samples_per_frame(hdr.layer, hdr.lsf);
        let frame_duration = rescale_q(
            spf as i64,
            Rational::new(1, hdr.sample_rate as i32),
            TIME_BASE,
        );
        self.frame_duration = frame_duration;
        self.next_pts = 0;

        let codec_id = match hdr.layer {
            1 => CodecId::Mp1,
            2 => CodecId::Mp2,
            _ => CodecId::Mp3,
        };
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = hdr.sample_rate;
        params.channel_layout = if hdr.nb_channels == 1 {
            ChannelLayout::mono()
        } else {
            ChannelLayout::stereo()
        };
        params.bit_rate = hdr.bit_rate as i64;

        let mut stream = Stream::new(0, params);
        stream.time_base = TIME_BASE;
        let mut duration = 0i64;
        if let Some(info) = &vbr {
            if info.frames > 0 {
                let full = info.frames as i64 * spf as i64;
                let played = (full - info.start_pad as i64 - info.end_pad as i64).max(0);
                stream.duration =
                    rescale_q(played, Rational::new(1, hdr.sample_rate as i32), TIME_BASE);
                stream.nb_frames = info.frames as i64;
                duration = rescale_q(stream.duration, TIME_BASE, Rational::new(1, 1_000_000));
                if info.bytes > 0 && !info.is_cbr {
                    stream.codec_params.bit_rate =
                        (info.bytes as i128 * 8 * hdr.sample_rate as i128 / full as i128) as i64;
                }
            }
            if let Some(encoder) = &info.encoder {
                stream.metadata.set("encoder", encoder.clone());
            }
            // FFmpeg's start_skip_samples/first_discard_sample/
            // last_discard_sample: the decoder delay is 528 + 1 samples.
            self.trim_start = info.start_pad + 528 + 1;
            self.trim_end = info.end_pad.saturating_sub(528 + 1);
            self.total_frames = (info.frames > 0).then_some(info.frames);
        }

        info!(
            sample_rate = hdr.sample_rate,
            channels = hdr.nb_channels,
            layer = hdr.layer,
            id3_len,
            vbr = vbr.is_some(),
            "MPEG audio stream opened"
        );

        self.data_end = Self::find_data_end(io);

        // FFmpeg exposes the encoder delay as the stream start time.
        let start_time = if self.trim_start > 0 {
            rescale_q(
                self.trim_start as i64,
                Rational::new(1, hdr.sample_rate as i32),
                Rational::new(1, 1_000_000),
            )
        } else {
            0
        };

        self.pending_pos = start as u64;
        if io.is_seekable() {
            io.seek(start as u64)?;
            self.pending.clear();
        } else {
            self.pending = data.split_off(start);
        }
        self.eof = false;
        self.index.clear();

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if self.pending.len() < 4 {
                if self.eof {
                    return Err(Error::Eof);
                }
                self.fill(io)?;
                continue;
            }
            let header = mpa::decode_header(be32(&self.pending));
            match header {
                Some(h) if h.frame_size > 0 => {
                    let size = h.frame_size as usize;
                    if self.pending.len() < size {
                        if self.eof {
                            return Err(Error::Eof);
                        }
                        self.fill(io)?;
                        continue;
                    }
                    let frame: Vec<u8> = self.pending.drain(..size).collect();
                    let pts = self.next_pts;
                    let mut pkt = Packet::from_slice(&frame);
                    pkt.pts = pts;
                    pkt.dts = pts;
                    pkt.duration = self.frame_duration;
                    pkt.stream_index = 0;
                    pkt.pos = self.pending_pos as i64;
                    pkt.flags = PacketFlags::KEY;
                    if self.emitted == 0 {
                        pkt.trim_start = self.trim_start;
                    }
                    self.emitted += 1;
                    if self.total_frames == Some(self.emitted) {
                        pkt.trim_end = self.trim_end;
                    }
                    self.pending_pos += size as u64;
                    self.next_pts += self.frame_duration;
                    if self.index.last().is_none_or(|&(last, _)| last < pts) {
                        self.index.push((pts, pkt.pos as u64));
                    }
                    return Ok(pkt);
                }
                _ => match self.find_sync() {
                    Some(p) => {
                        trace!(dropped = p, "MPEG audio resync");
                        self.pending.drain(..p);
                        self.pending_pos += p as u64;
                    }
                    None => {
                        // Keep the last three bytes: a sync word may straddle
                        // the next read.
                        let keep = self.pending.len().min(3);
                        let drop = self.pending.len() - keep;
                        self.pending.drain(..drop);
                        self.pending_pos += drop as u64;
                        if self.eof {
                            return Err(Error::Eof);
                        }
                        self.fill(io)?;
                    }
                },
            }
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 {
            return Err(Error::StreamNotFound);
        }
        if self.index.is_empty() {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        // Nearest frame at or before the target; the first one if the target
        // precedes everything read so far.
        let mut best = 0;
        for (i, &(pts, _)) in self.index.iter().enumerate() {
            if pts <= timestamp {
                best = i;
            } else {
                break;
            }
        }
        let (pts, pos) = self.index[best];
        self.index.truncate(best + 1);
        self.emitted = best as u32;
        io.seek(pos)?;
        self.pending.clear();
        self.pending_pos = pos;
        self.eof = false;
        self.next_pts = pts;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DemuxerFactory
// ---------------------------------------------------------------------------

struct Mp3DemuxerFactory;

impl DemuxerFactory for Mp3DemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mp3",
            long_name: "MP2/3 (MPEG audio layer 2/3)",
            extensions: "mp2,mp3,m2a,mpa,mp1",
            mime_types: "audio/mpeg",
            flags: InputFormatFlags::empty(),
            // The symphonia adapter also handles MP3 at priority 50; keep the
            // native demuxer below it so it only wins on a stronger probe.
            priority: 40,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        let extension = {
            let name = data.filename.to_lowercase();
            [".mp3", ".mp2", ".mp1", ".mpa", ".m2a"]
                .iter()
                .any(|ext| name.ends_with(ext))
        };
        // Skip leading zero padding, like mp3_read_probe.
        let mut pos = 0;
        while pos < buf.len() && buf[pos] == 0 {
            pos += 1;
        }
        // Skip ID3v2 tags to reach the audio.
        let mut audio = pos;
        while audio + id3v2::ID3V2_HEADER_SIZE <= buf.len() && buf[audio..].starts_with(b"ID3") {
            let size = id3v2::syncsafe(&buf[audio + 6..audio + 10]) as usize;
            let footer = if buf[audio + 3] == 4 && buf[audio + 5] & 0x10 != 0 {
                id3v2::ID3V2_HEADER_SIZE
            } else {
                0
            };
            audio += id3v2::ID3V2_HEADER_SIZE + size + footer;
        }
        let mut frames = 0usize;
        let mut p = audio;
        while p + 4 <= buf.len() {
            let Some(h) = mpa::decode_header(be32(&buf[p..])) else {
                break;
            };
            if h.frame_size == 0 || p + h.frame_size as usize > buf.len() {
                break;
            }
            frames += 1;
            p += h.frame_size as usize;
        }
        if frames >= 2 {
            return PROBE_SCORE_MAX - 1;
        }
        if audio > pos {
            // ID3v2 found but no confirmed frame chain: let the adapter try.
            return PROBE_SCORE_EXTENSION - 20;
        }
        if extension { PROBE_SCORE_EXTENSION } else { 0 }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Mp3Demuxer::new()))
    }
}

inventory::submit!(&Mp3DemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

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

    fn buffered(data: Vec<u8>) -> BufferedIo {
        BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
    }

    /// MPEG1 Layer III, 128 kbit/s, 44100 Hz, stereo frame.
    fn audio_frame(padding: u8, seed: u8) -> Vec<u8> {
        let raw = 0xFFFB_9000u32 | (u32::from(padding) << 9);
        let size = mpa::decode_header(raw).unwrap().frame_size as usize;
        let mut frame = vec![seed; size];
        frame[..4].copy_from_slice(&raw.to_be_bytes());
        frame
    }

    /// A Xing/Info frame with frame and byte counts.
    fn xing_frame(frames: u32, bytes: u32) -> Vec<u8> {
        let mut frame = audio_frame(0, 0x22);
        let off = 4 + 32;
        frame[off..off + 4].copy_from_slice(b"Xing");
        frame[off + 4..off + 8].copy_from_slice(&3u32.to_be_bytes());
        frame[off + 8..off + 12].copy_from_slice(&frames.to_be_bytes());
        frame[off + 12..off + 16].copy_from_slice(&bytes.to_be_bytes());
        frame
    }

    #[test]
    fn splits_frames_with_pts_and_durations() {
        let f1 = audio_frame(0, 0x11);
        let f2 = audio_frame(1, 0x11);
        let mut data = f1.clone();
        data.extend(&f2);
        data.extend(&f1);
        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        let stream = &header.streams[0];
        assert_eq!(stream.codec_params.codec_id, CodecId::Mp3);
        assert_eq!(stream.codec_params.sample_rate, 44100);
        assert_eq!(stream.codec_params.channel_layout.nb_channels, 2);
        assert_eq!(stream.time_base, TIME_BASE);

        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), f1.as_slice());
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 368640);
        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data(), f2.as_slice());
        assert_eq!(p2.pts, 368640);
        assert_eq!(p2.pos, f1.len() as i64);
        let p3 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p3.pts, 2 * 368640);
        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn skips_id3v2_and_reads_chapters() {
        use oxmpeg_format::id3v2::Id3v2Writer;

        let mut writer = Id3v2Writer::new(4).unwrap();
        let mut chapter = Chapter::new(0, Rational::new(1, 1000), 0, 500);
        chapter.set_title("Intro");
        writer.write_chapters(&[chapter]).unwrap();
        let mut data = writer.finish(10);
        let tag_len = data.len();
        let f = audio_frame(0, 0x11);
        data.extend(&f);
        data.extend(&f);

        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        let pkt = dmx.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pos, tag_len as i64);
        assert_eq!(pkt.pts, 0);
    }

    #[test]
    fn xing_frame_is_metadata_not_audio() {
        let f1 = audio_frame(0, 0x11);
        let f2 = audio_frame(0, 0x11);
        let mut data = xing_frame(4, 1700);
        data.extend(&f1);
        data.extend(&f2);
        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        // From the Xing tag: 4 frames of 1152 samples.
        assert_eq!(header.streams[0].nb_frames, 4);
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), f1.as_slice());
        assert_eq!(p1.pts, 0);
    }

    #[test]
    fn id3v1_tag_is_not_audio() {
        let f = audio_frame(0, 0x11);
        let mut data = f.clone();
        data.extend(&f);
        let mut tag = vec![0u8; ID3V1_TAG_SIZE as usize];
        tag[..3].copy_from_slice(b"TAG");
        tag[3..].fill(0x55);
        data.extend(&tag);
        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        dmx.read_header(&mut io).unwrap();
        assert_eq!(dmx.read_packet(&mut io).unwrap().size(), f.len());
        assert_eq!(dmx.read_packet(&mut io).unwrap().size(), f.len());
        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn resyncs_after_garbage() {
        let f = audio_frame(0, 0x11);
        let mut data = vec![0x00u8; 100];
        data.extend(&f);
        data.extend(&f);
        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        assert_eq!(header.streams[0].codec_params.sample_rate, 44100);
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data(), f.as_slice());
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.pos, 100);
    }

    #[test]
    fn seek_moves_back_to_an_indexed_frame() {
        let f = audio_frame(0, 0x11);
        let mut data = Vec::new();
        for _ in 0..10 {
            data.extend(&f);
        }
        let mut io = buffered(data);
        let mut dmx = Mp3Demuxer::new();
        dmx.read_header(&mut io).unwrap();
        for _ in 0..5 {
            dmx.read_packet(&mut io).unwrap();
        }
        dmx.seek(&mut io, 0, 368640, SeekFlags::BACKWARD).unwrap();
        let pkt = dmx.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 368640);
        assert_eq!(pkt.pos, f.len() as i64);
    }

    #[test]
    fn probe_prefers_validated_frame_chain() {
        let f = audio_frame(0, 0x11);
        let mut chain = f.clone();
        chain.extend(&f);
        let data = ProbeData {
            filename: "x.bin",
            buf: &chain,
        };
        assert_eq!(Mp3DemuxerFactory.probe(&data), PROBE_SCORE_MAX - 1);

        let id3_only = ProbeData {
            filename: "x.mp3",
            buf: b"ID3\x04\x00\x00\x00\x00\x00\x0a",
        };
        assert!(Mp3DemuxerFactory.probe(&id3_only) < 50);

        let extension_only = ProbeData {
            filename: "x.mp3",
            buf: &[0u8; 16],
        };
        assert_eq!(
            Mp3DemuxerFactory.probe(&extension_only),
            PROBE_SCORE_EXTENSION
        );

        let garbage = ProbeData {
            filename: "x.bin",
            buf: &[0u8; 16],
        };
        assert_eq!(Mp3DemuxerFactory.probe(&garbage), 0);
    }
}
