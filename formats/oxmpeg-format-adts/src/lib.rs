#![forbid(unsafe_code)]
//! ADTS (AAC) raw bitstream demuxer.
//!
//! Reads a stream of ADTS-framed AAC access units and returns each complete
//! ADTS frame as a packet (header included), exactly like FFmpeg's
//! `libavformat/aacdec.c` (`adts_aac_read_header`, `adts_aac_read_packet`).
//! The AAC decoder itself parses the in-band ADTS header.
//!
//! Reference: FFmpeg `libavformat/aacdec.c`, `libavcodec/adts_header.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec_aac::adts::{ADTS_HEADER_SIZE, AdtsHeader, parse_adts_header_buf};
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
use tracing::{info, trace};

/// Initial read size for probing/header parsing.
const INITIAL_READ_SIZE: usize = 64 * 1024;
/// Chunk size used while waiting for the rest of a frame.
const READ_CHUNK_SIZE: usize = 32 * 1024;

/// Find the next ADTS sync word (`0xFFF` sync plus a zero layer field).
fn find_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(1)).find(|&i| data[i] == 0xff && data[i + 1] & 0xf6 == 0xf0)
}

/// Map an ADTS channel_configuration to a channel layout.
fn layout_for(chan_config: u8) -> ChannelLayout {
    match chan_config {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        0 => ChannelLayout::unspec(0),
        n => ChannelLayout::unspec(n as i32),
    }
}

/// ADTS demuxer state.
#[derive(Default)]
pub struct AdtsDemuxer {
    pending: Vec<u8>,
    eof: bool,
    next_pts: i64,
    data_offset: usize,
}

impl AdtsDemuxer {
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

    /// Header at the front of `pending`, if a full one is available.
    fn pending_header(&self) -> Option<AdtsHeader> {
        if self.pending.len() < ADTS_HEADER_SIZE {
            return None;
        }
        parse_adts_header_buf(&self.pending)
    }
}

impl Demuxer for AdtsDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut data = io.read_up_to(INITIAL_READ_SIZE)?;
        if data.is_empty() {
            return Err(Error::InvalidData);
        }

        // Parse the ID3v2 tag (or consecutive tags) FFmpeg's generic demuxer
        // path reads before the AAC/ADTS parser: text metadata plus
        // `CHAP` chapters. The tag bytes are skipped afterwards.
        let mut metadata = Metadata::new();
        let mut tags = Vec::new();
        let mut id3_len = 0usize;
        while data[id3_len..].starts_with(b"ID3") {
            let header = &data[id3_len..];
            if header.len() < id3v2::ID3V2_HEADER_SIZE {
                break;
            }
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
        let chapters = id3v2::chapters(&tags);
        let audio = &data[id3_len..];

        let sync = find_sync(audio).ok_or(Error::InvalidData)?;
        let hdr = parse_adts_header_buf(&audio[sync..]).ok_or(Error::InvalidData)?;
        if hdr.object_type != 2 && hdr.object_type != 1 && hdr.object_type != 4 {
            return Err(Error::PatchwelcomeNotImplemented);
        }

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = hdr.sample_rate;
        params.sample_format = SampleFormat::Fltp;
        params.channel_layout = layout_for(hdr.chan_config);
        params.bit_rate = hdr.bit_rate as i64;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, hdr.sample_rate as i32);

        info!(
            sample_rate = hdr.sample_rate,
            chan_config = hdr.chan_config,
            object_type = hdr.object_type,
            id3_len,
            "ADTS stream opened"
        );

        self.data_offset = id3_len;
        if io.is_seekable() {
            io.seek(id3_len as u64)?;
        } else {
            self.pending = data;
        }

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration: 0,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if self.pending.len() < ADTS_HEADER_SIZE && !self.eof {
                self.fill(io)?;
            }
            if self.pending.is_empty() {
                return Err(Error::Eof);
            }
            // Resynchronize on the next sync word, dropping garbage.
            if self.pending.len() >= 2
                && !(self.pending[0] == 0xff && self.pending[1] & 0xf6 == 0xf0)
            {
                match find_sync(&self.pending) {
                    Some(pos) => {
                        trace!(dropped = pos, "ADTS resync");
                        self.pending.drain(..pos);
                    }
                    None => {
                        let keep = self.pending.len().saturating_sub(1);
                        self.pending.drain(..keep);
                        if self.eof {
                            return Err(Error::Eof);
                        }
                        self.fill(io)?;
                        continue;
                    }
                }
            }

            let hdr = match self.pending_header() {
                Some(h) => h,
                None => {
                    if self.eof {
                        return Err(Error::Eof);
                    }
                    self.fill(io)?;
                    continue;
                }
            };

            if self.pending.len() < hdr.frame_length {
                if self.eof {
                    return Err(Error::Eof);
                }
                self.fill(io)?;
                continue;
            }

            let frame: Vec<u8> = self.pending.drain(..hdr.frame_length).collect();
            let mut pkt = Packet::from_slice(&frame);
            pkt.pts = self.next_pts;
            pkt.dts = self.next_pts;
            pkt.duration = hdr.samples as i64;
            pkt.stream_index = 0;
            self.next_pts += hdr.samples as i64;
            return Ok(pkt);
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        let backward = flags.contains(SeekFlags::BACKWARD);
        let target = timestamp.max(0);
        io.seek(self.data_offset as u64)?;
        self.pending.clear();
        self.eof = false;
        let mut cumulative: i64 = 0;
        let mut cand_pos: u64 = self.data_offset as u64;
        let mut cand_pts: i64 = 0;
        loop {
            let pos = io.tell()? as usize;
            let mut hdr_buf = [0u8; ADTS_HEADER_SIZE];
            match io.read_exact(&mut hdr_buf) {
                Ok(()) => {}
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
            match parse_adts_header_buf(&hdr_buf) {
                Some(h) => {
                    if backward {
                        if cumulative <= target {
                            cand_pos = pos as u64;
                            cand_pts = cumulative;
                        } else {
                            break;
                        }
                    } else if cumulative >= target {
                        cand_pos = pos as u64;
                        cand_pts = cumulative;
                        break;
                    } else {
                        cand_pos = pos as u64;
                        cand_pts = cumulative;
                    }
                    let fl = h.frame_length;
                    if fl == 0 {
                        break;
                    }
                    io.seek((pos + fl) as u64)?;
                    cumulative += h.samples as i64;
                }
                None => break,
            }
        }
        io.seek(cand_pos)?;
        self.next_pts = cand_pts;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DemuxerFactory
// ---------------------------------------------------------------------------

struct AdtsDemuxerFactory;

impl DemuxerFactory for AdtsDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "aac",
            long_name: "raw ADTS AAC (Advanced Audio Coding)",
            extensions: "aac,adts",
            mime_types: "audio/aac,audio/aacp",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        let ext = {
            let name = data.filename.to_lowercase();
            name.ends_with(".aac") || name.ends_with(".adts")
        };
        let mut score = if ext { PROBE_SCORE_EXTENSION } else { 0 };
        if buf.len() >= 2 && buf[0] == 0xff && buf[1] & 0xf6 == 0xf0 {
            // A second sync word right after the first frame is a strong match.
            if let Some(hdr) = parse_adts_header_buf(buf)
                && buf.len() > hdr.frame_length + 1
                && buf[hdr.frame_length] == 0xff
                && buf[hdr.frame_length + 1] & 0xf6 == 0xf0
            {
                return PROBE_SCORE_MAX - 1;
            }
            score = score.max(PROBE_SCORE_EXTENSION);
        }
        score
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AdtsDemuxer::new()))
    }
}

inventory::submit!(&AdtsDemuxerFactory as &dyn DemuxerFactory);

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

    fn adts_frame(payload_len: usize, chan: u32) -> Vec<u8> {
        let mut bits = String::new();
        bits.push_str("111111111111");
        bits.push('0');
        bits.push_str("00");
        bits.push('1');
        bits.push_str("01"); // LC
        bits.push_str("0100"); // 44100
        bits.push('0');
        bits.push_str(&format!("{chan:03b}"));
        bits.push_str("0000");
        bits.push_str(&format!("{:013b}", 7 + payload_len));
        bits.push_str("11111111111");
        bits.push_str("00");
        let mut out: Vec<u8> = (0..7)
            .map(|i| u8::from_str_radix(&bits[i * 8..i * 8 + 8], 2).unwrap())
            .collect();
        out.extend(std::iter::repeat_n(0xAAu8, payload_len));
        out
    }

    #[test]
    fn probes_adts() {
        let f = AdtsDemuxerFactory;
        let mut two = adts_frame(64, 2);
        two.extend(adts_frame(64, 2));
        let data = ProbeData {
            filename: "x.aac",
            buf: &two,
        };
        assert_eq!(f.probe(&data), PROBE_SCORE_MAX - 1);
        let one = adts_frame(64, 2);
        let data = ProbeData {
            filename: "x.aac",
            buf: &one,
        };
        assert_eq!(f.probe(&data), PROBE_SCORE_EXTENSION);
        let not_adts = ProbeData {
            filename: "x.bin",
            buf: &[0, 1, 2, 3],
        };
        assert_eq!(f.probe(&not_adts), 0);
    }

    #[test]
    fn splits_frames() {
        let mut data = adts_frame(10, 1);
        data.extend(adts_frame(20, 1));
        let mut dmx = AdtsDemuxer {
            pending: data,
            eof: true,
            next_pts: 0,
            data_offset: 0,
        };
        // Drive read_packet through a seekable in-memory IO context.
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: Vec::new(),
            pos: 0,
        }));
        let p1 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p1.data.data().len(), 17);
        assert_eq!(p1.duration, 1024);
        let p2 = dmx.read_packet(&mut io).unwrap();
        assert_eq!(p2.data.data().len(), 27);
        assert_eq!(p2.pts, 1024);
        assert_eq!(dmx.read_packet(&mut io).err(), Some(Error::Eof));
    }

    #[test]
    fn reads_id3_chapters_before_adts_frames() {
        use oxmpeg_format::demuxer::Chapter;
        use oxmpeg_format::id3v2::Id3v2Writer;

        let mut writer = Id3v2Writer::new(4).unwrap();
        let mut chapter = Chapter::new(0, Rational::new(1, 1000), 0, 500);
        chapter.set_title("Intro");
        writer.write_chapters(&[chapter]).unwrap();
        let mut data = writer.finish(10);
        data.extend(adts_frame(10, 2));

        let mut io = BufferedIo::new(Box::new(MemIo { data, pos: 0 }));
        let mut dmx = AdtsDemuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        assert_eq!(header.chapters[0].start, 0);
        assert_eq!(header.chapters[0].end, 500);
        // The ADTS frame after the tag is still demuxed normally.
        let packet = dmx.read_packet(&mut io).unwrap();
        assert_eq!(packet.data.data().len(), 17);
    }
}
