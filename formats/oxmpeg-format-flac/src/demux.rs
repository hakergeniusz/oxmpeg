//! Native FLAC demuxer, ported from FFmpeg `libavformat/flacdec.c`.
//!
//! The header parses the `fLaC` marker, an optional leading ID3v2 tag and
//! the metadata blocks; packets are whole FLAC frames split out of the frame
//! stream by `crate::frame` (the job FFmpeg delegates to the FLAC parser via
//! `AVSTREAM_PARSE_FULL_RAW`).

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec_flac_native::StreamInfo;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::id3v2;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace};

use crate::frame;
use crate::metadata;

/// Chunk size while waiting for more frame data.
const READ_CHUNK_SIZE: usize = 64 * 1024;

/// FLAC demuxer state.
#[derive(Default)]
pub struct FlacDemuxer {
    /// Offset of the first audio frame, where a seek to the start goes.
    metadata_end: u64,
    /// Buffered bytes not yet consumed; `base` is their file offset.
    buf: Vec<u8>,
    base: u64,
    eof: bool,
    /// Sample position of the next frame (packet pts).
    next_sample: u64,
    /// Drop frames until this sample position is reached (after a seek).
    seek_target: Option<u64>,
    /// SEEKTABLE entries as `(sample, absolute byte offset)`, sorted by sample.
    seektable: Vec<(u64, u64)>,
    /// `(sample, byte offset)` pairs of frames read so far.
    index: Vec<(u64, u64)>,
}

impl FlacDemuxer {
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
            self.buf.extend_from_slice(&chunk);
        }
        Ok(())
    }

    fn drop_front(&mut self, n: usize) {
        self.buf.drain(..n);
        self.base += n as u64;
    }

    /// The last SEEKTABLE entry at or before `target`.
    ///
    /// The seek points are kept sorted by sample number, so this is a binary
    /// search - FFmpeg's `av_index_search_timestamp()` with
    /// `AVSEEK_FLAG_BACKWARD` over the index built from the seektable.
    fn index_entry(&self, target: u64) -> Option<(u64, u64)> {
        let count = self
            .seektable
            .partition_point(|(sample, _)| *sample <= target);
        count.checked_sub(1).map(|i| self.seektable[i])
    }

    /// Read from `io` until `data` holds `want` bytes or EOF.
    fn ensure(io: &mut BufferedIo, data: &mut Vec<u8>, want: usize) -> Result<()> {
        while data.len() < want {
            let more = io.read_up_to(READ_CHUNK_SIZE)?;
            if more.is_empty() {
                break;
            }
            data.extend_from_slice(&more);
        }
        Ok(())
    }

    /// Parse leading ID3v2 tags (FFmpeg's `FF_INFMT_FLAG_ID3V2_AUTO`).
    /// Returns the tags and their total size.
    fn parse_id3_tags(
        io: &mut BufferedIo,
        data: &mut Vec<u8>,
    ) -> Result<(Vec<id3v2::Id3v2Tag>, usize)> {
        let mut tags = Vec::new();
        let mut len = 0usize;
        loop {
            Self::ensure(io, data, len + id3v2::ID3V2_HEADER_SIZE)?;
            let header = &data[len..];
            if header.len() < id3v2::ID3V2_HEADER_SIZE || &header[..3] != b"ID3" {
                break;
            }
            let size = id3v2::syncsafe(&header[6..10]) as usize;
            let footer = if header[3] == 4 && header[5] & 0x10 != 0 {
                id3v2::ID3V2_HEADER_SIZE
            } else {
                0
            };
            let total = id3v2::ID3V2_HEADER_SIZE + size + footer;
            Self::ensure(io, data, len + total)?;
            if data.len() < len + total {
                break;
            }
            match id3v2::parse_tag(&data[len..]) {
                Ok(Some((tag, used))) => {
                    tags.push(tag);
                    len += used;
                }
                _ => break,
            }
        }
        Ok((tags, len))
    }

    /// Headerless (raw) FLAC input: no metadata blocks, parameters come from
    /// the first frame header. Mirrors the marker-less path of flacdec.c.
    fn open_raw(
        &mut self,
        io: &mut BufferedIo,
        data: Vec<u8>,
        start: usize,
        metadata: Metadata,
        chapters: Vec<oxmpeg_format::demuxer::Chapter>,
    ) -> Result<DemuxerHeader> {
        self.metadata_end = start as u64;
        self.base = start as u64;
        self.buf = data[start..].to_vec();
        loop {
            if let Some(pos) = frame::find_frame_start(&self.buf, 0) {
                let info = frame::header_at(&self.buf, pos).ok_or(Error::InvalidData)?;
                if pos > 0 {
                    debug!(dropped = pos, "flac: dropped junk before first frame");
                    self.drop_front(pos);
                }
                let mut params = CodecParameters::new(CodecId::Flac, MediaType::Audio);
                params.sample_rate = info.samplerate;
                params.channel_layout = channel_layout(info.channels);
                params.sample_format = if info.bps > 16 {
                    SampleFormat::S32
                } else {
                    SampleFormat::S16
                };
                params.bits_per_raw_sample = info.bps;
                let time_base = Rational::new(1, info.samplerate.max(1) as i32);
                params.time_base = time_base;
                let mut stream = Stream::new(0, params);
                stream.time_base = time_base;
                return Ok(DemuxerHeader {
                    streams: vec![stream],
                    metadata,
                    duration: 0,
                    start_time: 0,
                    chapters,
                    programs: Vec::new(),
                });
            }
            let more = io.read_up_to(READ_CHUNK_SIZE)?;
            if more.is_empty() {
                return Err(Error::InvalidData);
            }
            self.buf.extend_from_slice(&more);
        }
    }
}

/// Map a FLAC channel count to a channel layout
/// (`ff_flac_get_ch_layout` order for the common counts).
fn channel_layout(channels: u32) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

impl Demuxer for FlacDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut data = Vec::new();
        Self::ensure(io, &mut data, 4)?;
        if data.len() < 4 {
            return Err(Error::InvalidData);
        }

        let (tags, id3_len) = Self::parse_id3_tags(io, &mut data)?;
        let mut metadata = Metadata::new();
        for tag in &tags {
            for (key, value) in tag.metadata.iter() {
                if metadata.get(key).is_none() {
                    metadata.set(key, value);
                }
            }
        }
        let chapters = id3v2::chapters(&tags);

        Self::ensure(io, &mut data, id3_len + 4)?;
        if data.len() < id3_len + 4 {
            return Err(Error::InvalidData);
        }
        if &data[id3_len..id3_len + 4] != b"fLaC" {
            // No stream marker: headerless FLAC frames.
            return self.open_raw(io, data, id3_len, metadata, chapters);
        }

        let mut pos = id3_len + 4;
        let mut streaminfo: Option<StreamInfo> = None;
        let mut streaminfo_bytes: Option<Vec<u8>> = None;
        let mut seektable: Vec<(u64, u64)> = Vec::new();
        loop {
            Self::ensure(io, &mut data, pos + 4)?;
            if data.len() < pos + 4 {
                return Err(Error::InvalidData);
            }
            let header = metadata::parse_block_header(&data[pos..]).ok_or(Error::InvalidData)?;
            let payload_end = pos + 4 + header.size;
            Self::ensure(io, &mut data, payload_end)?;
            if data.len() < payload_end {
                return Err(Error::InvalidData);
            }
            let payload = &data[pos + 4..payload_end];
            match header.kind {
                metadata::METADATA_TYPE_STREAMINFO => {
                    // STREAMINFO can only occur once, as the first block.
                    if streaminfo.is_some() || pos != id3_len + 4 {
                        return Err(Error::InvalidData);
                    }
                    if header.size != metadata::STREAMINFO_SIZE {
                        return Err(Error::InvalidData);
                    }
                    streaminfo = Some(StreamInfo::parse(payload)?);
                    streaminfo_bytes = Some(payload.to_vec());
                }
                metadata::METADATA_TYPE_VORBIS_COMMENT => {
                    if streaminfo.is_none() {
                        return Err(Error::InvalidData);
                    }
                    metadata::parse_vorbis_comment(payload, &mut metadata);
                }
                metadata::METADATA_TYPE_SEEKTABLE => {
                    for entry in payload.chunks_exact(metadata::SEEKPOINT_SIZE) {
                        let sample = u64::from_be_bytes(entry[0..8].try_into().unwrap());
                        let offset = u64::from_be_bytes(entry[8..16].try_into().unwrap());
                        // Placeholder points use the all-ones sample number.
                        if sample != u64::MAX {
                            seektable.push((sample, offset));
                        }
                    }
                }
                metadata::METADATA_TYPE_INVALID => return Err(Error::InvalidData),
                metadata::METADATA_TYPE_PADDING | metadata::METADATA_TYPE_APPLICATION => {
                    trace!(
                        kind = header.kind,
                        size = header.size,
                        "flac: skipping block"
                    );
                }
                metadata::METADATA_TYPE_CUESHEET | metadata::METADATA_TYPE_PICTURE => {
                    debug!(
                        kind = header.kind,
                        size = header.size,
                        "flac: ignoring block"
                    );
                }
                other => {
                    debug!(
                        kind = other,
                        size = header.size,
                        "flac: ignoring metadata block"
                    );
                }
            }
            pos = payload_end;
            if header.last {
                break;
            }
        }

        let streaminfo = streaminfo.ok_or(Error::InvalidData)?;
        let streaminfo_bytes = streaminfo_bytes.ok_or(Error::InvalidData)?;
        self.metadata_end = pos as u64;
        self.base = pos as u64;
        self.buf = data.split_off(pos);
        // SEEKTABLE offsets are relative to the first frame. The spec requires
        // ascending sample numbers; sort anyway so the seek binary search is
        // valid even for a malformed table.
        self.seektable = seektable
            .into_iter()
            .map(|(s, o)| (s, o + self.metadata_end))
            .collect();
        self.seektable.sort_unstable_by_key(|&(sample, _)| sample);

        let mut params = CodecParameters::new(CodecId::Flac, MediaType::Audio);
        params.sample_rate = streaminfo.samplerate;
        params.channel_layout = channel_layout(streaminfo.channels);
        params.sample_format = if streaminfo.bps > 16 {
            SampleFormat::S32
        } else {
            SampleFormat::S16
        };
        params.bits_per_raw_sample = streaminfo.bps;
        params.bits_per_coded_sample = streaminfo.bps;
        params.extradata = streaminfo_bytes;
        let time_base = Rational::new(1, streaminfo.samplerate.max(1) as i32);
        params.time_base = time_base;

        let mut stream = Stream::new(0, params);
        stream.time_base = time_base;
        stream.duration = streaminfo.samples as i64;

        let duration = if streaminfo.samplerate > 0 && streaminfo.samples > 0 {
            (streaminfo.samples as i64) * 1_000_000 / streaminfo.samplerate as i64
        } else {
            0
        };

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if self.buf.len() >= 2 {
                if let Some(start) = frame::find_frame_start(&self.buf, 0) {
                    if start > 0 {
                        debug!(dropped = start, "flac: resynchronised on frame sync");
                        self.drop_front(start);
                    }
                } else if self.eof {
                    return Err(Error::Eof);
                } else {
                    // Keep the last byte: it may be the first half of a sync.
                    let keep = self.buf.len().saturating_sub(1);
                    if keep > 0 {
                        self.drop_front(keep);
                    }
                    self.fill(io)?;
                    continue;
                }
            } else if self.eof {
                return Err(Error::Eof);
            } else {
                self.fill(io)?;
                continue;
            }

            match frame::scan_frame(&self.buf, 0, self.eof)? {
                Some(scanned) => {
                    if scanned.len == 0 {
                        self.drop_front(1);
                        continue;
                    }
                    let pts = self.next_sample as i64;
                    let pos = self.base as i64;
                    let data = self.buf[..scanned.len].to_vec();
                    self.next_sample += scanned.info.blocksize as u64;
                    self.index.push((pts as u64, self.base));
                    self.drop_front(scanned.len);

                    if let Some(target) = self.seek_target {
                        if (pts as u64).saturating_add(scanned.info.blocksize as u64) <= target {
                            continue;
                        }
                        self.seek_target = None;
                    }

                    let mut packet = Packet::from_slice(&data);
                    packet.pts = pts;
                    packet.dts = pts;
                    packet.duration = scanned.info.blocksize as i64;
                    packet.stream_index = 0;
                    packet.pos = pos;
                    return Ok(packet);
                }
                None => self.fill(io)?,
            }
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
            let pos = timestamp.max(0) as u64;
            io.seek(pos)?;
            self.buf.clear();
            self.base = pos;
            self.eof = false;
            self.seek_target = None;
            self.next_sample = self
                .seektable
                .iter()
                .chain(self.index.iter())
                .filter(|(_, offset)| *offset <= pos)
                .max_by_key(|(_, offset)| *offset)
                .map(|(sample, _)| *sample)
                .unwrap_or(0);
            return Ok(());
        }

        let target = timestamp.max(0) as u64;
        if target < self.next_sample || self.buf.is_empty() {
            // Jump as close as possible to the target using the SEEKTABLE
            // index, then resynchronise on the next frame sync. Falls back to
            // the start of the frame stream when there is no seek point.
            if let Some((sample, offset)) = self.index_entry(target) {
                io.seek(offset)?;
                self.buf.clear();
                self.base = offset;
                self.eof = false;
                self.next_sample = sample;
            } else {
                io.seek(self.metadata_end)?;
                self.buf.clear();
                self.base = self.metadata_end;
                self.eof = false;
                self.next_sample = 0;
            }
        }
        self.seek_target = Some(target);
        Ok(())
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Probe / factory registration
// ---------------------------------------------------------------------------

/// `raw_flac_probe()` from flacdec.c: sanity-check the fixed header fields.
fn raw_flac_probe(buf: &[u8]) -> i32 {
    if buf.len() < 4 {
        return 0;
    }
    if buf[2] & 0xf0 == 0 {
        return 0; // blocksize code invalid
    }
    if buf[2] & 0x0f == 0x0f {
        return 0; // sample rate code invalid
    }
    if buf[3] & 0xf0 >= (8 + 4) << 4 {
        return 0; // channel mode invalid (FLAC_MAX_CHANNELS + MID_SIDE)
    }
    if buf[3] & 0x06 == 0x06 {
        return 0; // bits per sample code invalid
    }
    if buf[3] & 0x01 == 0x01 {
        return 0; // reserved bit set
    }
    PROBE_SCORE_EXTENSION / 4 + 1
}

/// `flac_probe()` from flacdec.c.
fn flac_probe(buf: &[u8]) -> i32 {
    if buf.len() >= 2 && (u16::from_be_bytes([buf[0], buf[1]]) & 0xfffe) == 0xfff8 {
        return raw_flac_probe(buf);
    }
    if buf.len() >= 4 + 4 + 13 {
        let kind = buf[4] & 0x7f;
        let size = ((buf[5] as usize) << 16) | ((buf[6] as usize) << 8) | buf[7] as usize;
        let min_block_size = u16::from_be_bytes([buf[8], buf[9]]);
        let max_block_size = u16::from_be_bytes([buf[10], buf[11]]);
        let sample_rate =
            (((buf[18] as u32) << 16) | ((buf[19] as u32) << 8) | buf[20] as u32) >> 4;

        if &buf[..4] != b"fLaC" {
            return 0;
        }
        if kind == metadata::METADATA_TYPE_STREAMINFO
            && size == metadata::STREAMINFO_SIZE
            && min_block_size >= 16
            && max_block_size >= min_block_size
            && sample_rate > 0
            && sample_rate <= 655350
        {
            return PROBE_SCORE_MAX;
        }
        return PROBE_SCORE_EXTENSION;
    }
    0
}

struct FlacDemuxerFactory;

impl DemuxerFactory for FlacDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "flac",
            long_name: "raw FLAC",
            extensions: "flac",
            mime_types: "audio/x-flac",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        // Skip a leading ID3v2 tag, as FFmpeg's generic probe does.
        if buf.len() >= id3v2::ID3V2_HEADER_SIZE && &buf[..3] == b"ID3" {
            let size = id3v2::syncsafe(&buf[6..10]) as usize;
            let footer = if buf[3] == 4 && buf[5] & 0x10 != 0 {
                id3v2::ID3V2_HEADER_SIZE
            } else {
                0
            };
            let off = id3v2::ID3V2_HEADER_SIZE + size + footer;
            return match buf.get(off..) {
                Some(rest) => flac_probe(rest),
                None => 0,
            };
        }
        flac_probe(buf)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(FlacDemuxer::new()))
    }
}

inventory::submit!(&FlacDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_codec_flac_native::crc::{crc8_atm, crc16_ansi};
    use oxmpeg_format::io::IoContext;

    use super::*;
    use crate::metadata::{pack_streaminfo, write_vorbis_comment};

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
                SeekFrom::End(off) => (self.data.len() as i64 + off) as usize,
                SeekFrom::Current(off) => (self.pos as i64 + off) as usize,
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

    /// Build a valid mono FLAC frame: 44100 Hz, 16 bps, blocksize code 8.
    fn frame(fill: u8) -> Vec<u8> {
        let mut header = vec![0xff, 0xf8, 0x89, 0x08, 0x00];
        header.push(crc8_atm(&header));
        let mut data = header;
        data.extend(std::iter::repeat_n(fill, 64));
        let crc = crc16_ansi(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        data
    }

    fn flac_file() -> Vec<u8> {
        let si = StreamInfo {
            min_blocksize: 256,
            max_blocksize: 256,
            min_framesize: 0,
            max_framesize: 0,
            samplerate: 44100,
            channels: 1,
            bps: 16,
            samples: 512,
            md5: [0; 16],
        };
        let mut data = b"fLaC".to_vec();
        data.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
        data.extend_from_slice(&pack_streaminfo(&si));
        let comment = write_vorbis_comment(
            "test",
            &[
                ("ARTIST".to_string(), "Someone".to_string()),
                ("TITLE".to_string(), "Song".to_string()),
            ],
        )
        .unwrap();
        data.push(0x84);
        data.extend_from_slice(&(comment.len() as u32).to_be_bytes()[1..]);
        data.extend_from_slice(&comment);
        data.extend_from_slice(&frame(0x55));
        data.extend_from_slice(&frame(0x33));
        data
    }

    /// Four 256-sample frames preceded by a SEEKTABLE pointing at frames 0
    /// and 2. Returns the file and the absolute offset of frame 2.
    fn flac_file_with_seektable() -> (Vec<u8>, u64) {
        let si = StreamInfo {
            min_blocksize: 256,
            max_blocksize: 256,
            min_framesize: 0,
            max_framesize: 0,
            samplerate: 44100,
            channels: 1,
            bps: 16,
            samples: 1024,
            md5: [0; 16],
        };
        let frame0 = frame(0x11);
        let frame1 = frame(0x22);
        let frame2 = frame(0x33);
        let frame3 = frame(0x44);
        let mut data = b"fLaC".to_vec();
        data.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
        data.extend_from_slice(&pack_streaminfo(&si));
        // SEEKTABLE (type 3, last): samples 0 and 512, offsets relative to
        // the first frame.
        data.extend_from_slice(&[0x83, 0x00, 0x00, 36]);
        for (sample, offset) in [(0u64, 0u64), (512, (frame0.len() + frame1.len()) as u64)] {
            data.extend_from_slice(&sample.to_be_bytes());
            data.extend_from_slice(&offset.to_be_bytes());
            data.extend_from_slice(&256u16.to_be_bytes());
        }
        let first_frame = data.len() as u64;
        data.extend_from_slice(&frame0);
        data.extend_from_slice(&frame1);
        let frame2_offset = data.len() as u64;
        data.extend_from_slice(&frame2);
        data.extend_from_slice(&frame3);
        debug_assert_eq!(
            frame2_offset - first_frame,
            (frame0.len() + frame1.len()) as u64
        );
        (data, frame2_offset)
    }

    #[test]
    fn seek_uses_the_seektable() {
        let (data, frame2_offset) = flac_file_with_seektable();
        let (mut demuxer, mut io, _header) = open(data);
        for _ in 0..3 {
            demuxer.read_packet(&mut io).unwrap();
        }

        // Target inside the third frame, behind the read position: the
        // demuxer must jump to the seek point for sample 512 instead of
        // scanning from the start.
        demuxer.seek(&mut io, 0, 600, SeekFlags::BACKWARD).unwrap();
        assert_eq!(io.tell().unwrap(), frame2_offset);
        let packet = demuxer.read_packet(&mut io).unwrap();
        assert!(packet.pts <= 600);
        assert_eq!(packet.pts, 512);
        assert_eq!(packet.duration, 256);
    }

    #[test]
    fn seek_before_first_seekpoint_starts_at_zero() {
        let (data, _) = flac_file_with_seektable();
        let (mut demuxer, mut io, _header) = open(data);
        demuxer.read_packet(&mut io).unwrap();
        demuxer.read_packet(&mut io).unwrap();
        demuxer.seek(&mut io, 0, 100, SeekFlags::BACKWARD).unwrap();
        let packet = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(packet.pts, 0);
    }

    #[test]
    fn seek_past_last_seekpoint_uses_last_entry() {
        let (data, frame2_offset) = flac_file_with_seektable();
        let (mut demuxer, mut io, _header) = open(data);
        for _ in 0..4 {
            demuxer.read_packet(&mut io).unwrap();
        }
        demuxer.seek(&mut io, 0, 1000, SeekFlags::BACKWARD).unwrap();
        assert_eq!(io.tell().unwrap(), frame2_offset);
        // Frames 2 (512..768) and 3 (768..1024) follow the last seek point;
        // the frame covering sample 1000 is the last one.
        let packet = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(packet.pts, 768);
    }

    fn open(data: Vec<u8>) -> (FlacDemuxer, BufferedIo, DemuxerHeader) {
        let io = BufferedIo::new(Box::new(MemIo { data, pos: 0 }));
        let mut demuxer = FlacDemuxer::new();
        let mut io = io;
        let header = demuxer.read_header(&mut io).unwrap();
        (demuxer, io, header)
    }

    #[test]
    fn reads_header_and_frames() {
        let (mut demuxer, mut io, header) = open(flac_file());
        assert_eq!(header.streams.len(), 1);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::Flac);
        assert_eq!(params.sample_rate, 44100);
        assert_eq!(params.extradata.len(), 34);
        assert_eq!(header.duration, 512 * 1_000_000 / 44100);
        assert_eq!(header.metadata.get("ARTIST"), Some("Someone"));
        assert_eq!(header.metadata.get("TITLE"), Some("Song"));

        let first = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(first.pts, 0);
        assert_eq!(first.duration, 256);
        assert_eq!(first.data.size(), frame(0x55).len());
        let second = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(second.pts, 256);
        assert_eq!(second.duration, 256);
        assert_eq!(second.data.data(), &frame(0x33)[..]);
        assert_eq!(demuxer.read_packet(&mut io).unwrap_err(), Error::Eof);
    }

    #[test]
    fn seek_restarts_from_the_beginning() {
        let (mut demuxer, mut io, _header) = open(flac_file());
        demuxer.read_packet(&mut io).unwrap();
        demuxer.seek(&mut io, 0, 100, SeekFlags::BACKWARD).unwrap();
        let packet = demuxer.read_packet(&mut io).unwrap();
        // Frame 1 covers samples 0..256, so it is the frame around sample 100.
        assert_eq!(packet.pts, 0);
    }

    #[test]
    fn probe_scores_flac_marker() {
        let data = flac_file();
        let factory = FlacDemuxerFactory;
        let probe = ProbeData {
            filename: "x.flac",
            buf: &data,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);
    }

    #[test]
    fn raw_stream_without_marker_is_accepted() {
        let mut data = vec![0u8; 5];
        data.extend_from_slice(&frame(0x11));
        let (mut demuxer, mut io, header) = open(data);
        assert_eq!(header.streams[0].codec_params.sample_rate, 44100);
        let packet = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(packet.pts, 0);
    }
}
