#![forbid(unsafe_code)]
//! MP3 muxer, following FFmpeg's `libavformat/mp3enc.c`.
//!
//! The output is an ID3v2 tag carrying the container metadata and the
//! `CTOC`/`CHAP` chapter frames, followed by the MPEG audio packets verbatim.
//! Like FFmpeg's muxer defaults, the tag is ID3v2.4 and ID3v1 is not written.
//! The Xing/Info header is not written either: this muxer is a packet
//! passthrough, so duration and bitrate already live in the source frames.
//!
//! The ID3v2 tag itself is written lazily, before the first packet (or in the
//! trailer for an empty stream). [`OutputContext::create()`] writes the header
//! eagerly while chapters are forwarded afterwards, so a header-time tag would
//! never see them; FFmpeg's own muxer defers the tag the same way for
//! non-seekable output.
//!
//! [`OutputContext::create()`]: oxmpeg_format::context::OutputContext::create

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::id3v2::Id3v2Writer;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{trace, warn};

/// Default ID3v2 version written by FFmpeg's MP3 muxer (the `id3v2_version`
/// AVOption defaults to 4).
pub const DEFAULT_ID3V2_VERSION: u8 = 4;

/// Padding appended after the ID3v2 frames (`metadata_header_padding`
/// default in FFmpeg).
pub const DEFAULT_ID3V2_PADDING: usize = 10;

/// MP3 (MPEG audio) muxer state.
#[derive(Debug)]
pub struct Mp3Muxer {
    metadata: Metadata,
    chapters: Vec<Chapter>,
    id3v2_version: u8,
    header_written: bool,
    id3_written: bool,
}

impl Default for Mp3Muxer {
    fn default() -> Self {
        Self {
            metadata: Metadata::new(),
            chapters: Vec::new(),
            id3v2_version: DEFAULT_ID3V2_VERSION,
            header_written: false,
            id3_written: false,
        }
    }
}

impl Mp3Muxer {
    /// Create an MP3 muxer writing an ID3v2.4 tag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Emit the ID3v2 tag once, before the first packet. Metadata and chapters
    /// are only read here, so they can still be set after the header was
    /// written (the ordering `OutputContext` imposes).
    fn write_id3_tag(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.id3_written {
            return Ok(());
        }
        self.id3_written = true;
        // `id3v2_version == 0` disables the ID3v2 tag in FFmpeg.
        if self.id3v2_version == 0 {
            return Ok(());
        }
        let mut writer = Id3v2Writer::new(self.id3v2_version)?;
        writer.write_metadata(&self.metadata)?;
        writer.write_chapters(&self.chapters)?;
        let tag = writer.finish(DEFAULT_ID3V2_PADDING);
        io.write_all(&tag)?;
        trace!(
            version = self.id3v2_version,
            chapters = self.chapters.len(),
            tag_len = tag.len(),
            "wrote ID3v2 tag"
        );
        Ok(())
    }
}

impl Muxer for Mp3Muxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if !matches!(
            stream.codec_params.codec_id,
            CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3
        ) {
            return Err(Error::InvalidArgument);
        }

        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        self.write_id3_tag(io)?;
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        io.write_all(data)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        // An empty stream still gets its tag.
        self.write_id3_tag(io)?;
        // FFmpeg only appends an ID3v1 tag when `write_id3v1` is enabled,
        // and that option defaults to off.
        io.flush()
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "id3v2_version" => {
                self.id3v2_version = value.parse().map_err(|_| Error::InvalidArgument)?;
                Ok(())
            }
            _ => {
                warn!(key, "unknown MP3 muxer option");
                Ok(())
            }
        }
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        if self.id3_written {
            // The tag is already on disk; later chapters cannot be added.
            warn!("chapters set after the ID3v2 tag was written; ignored");
            return Ok(());
        }
        self.chapters = chapters.to_vec();
        Ok(())
    }
}

/// Muxer factory registration, following the pattern of the other muxers.
struct Mp3MuxerFactory;

impl MuxerFactory for Mp3MuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "mp3",
            long_name: "MP3 (MPEG audio layer 3)",
            extensions: "mp3",
            mime_types: "audio/mpeg",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::Mp3,
            video_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Mp3Muxer::new()))
    }
}

inventory::submit!(&Mp3MuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::id3v2;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

    /// In-memory `IoContext` so the tests do not touch the filesystem.
    #[derive(Default)]
    struct VecIo {
        data: Vec<u8>,
        pos: u64,
    }

    impl IoContext for VecIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let start = (self.pos as usize).min(self.data.len());
            let available = &self.data[start..];
            let n = available.len().min(buf.len());
            buf[..n].copy_from_slice(&available[..n]);
            self.pos += n as u64;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let start = self.pos as usize;
            if self.data.len() < start + buf.len() {
                self.data.resize(start + buf.len(), 0);
            }
            self.data[start..start + buf.len()].copy_from_slice(buf);
            self.pos += buf.len() as u64;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let end = self.data.len() as i64;
            let next = match pos {
                SeekFrom::Start(offset) => offset as i64,
                SeekFrom::Current(offset) => self.pos as i64 + offset,
                SeekFrom::End(offset) => end + offset,
            };
            self.pos = next.max(0) as u64;
            Ok(self.pos)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn chapter(start: i64, end: i64, title: &str) -> Chapter {
        let mut chapter = Chapter::new(0, Rational::new(1, 1000), start, end);
        chapter.set_title(title);
        chapter
    }

    fn mux_to_vec(muxer: &mut Mp3Muxer, packets: &[&[u8]]) -> Vec<u8> {
        let mut io = BufferedIo::new(Box::new(VecIo::default()));
        let mut params = CodecParameters::new(CodecId::Mp3, MediaType::Audio);
        params.sample_rate = 44100;
        let stream = Stream::new(0, params);
        muxer.write_header(&mut io, &[stream]).unwrap();
        for data in packets {
            let mut packet = Packet::from_slice(data);
            packet.stream_index = 0;
            muxer.write_packet(&mut io, &packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.seek(0).unwrap();
        read_all(&mut io)
    }

    fn read_all(io: &mut BufferedIo) -> Vec<u8> {
        let mut all = Vec::new();
        loop {
            let chunk = io.read_up_to(4096).unwrap();
            if chunk.is_empty() {
                break;
            }
            all.extend_from_slice(&chunk);
        }
        all
    }

    #[test]
    fn mux_writes_id3_chapters_before_packets() {
        let chapters = [chapter(0, 1_000, "Intro"), chapter(1_000, 2_000, "Outro")];
        let audio = [0xff, 0xfb, 0x90, 0x00];
        let mut muxer = Mp3Muxer::new();
        muxer.set_chapters(&chapters).unwrap();
        let data = mux_to_vec(&mut muxer, &[&audio]);

        let (tag, tag_len) = id3v2::parse_tag(&data).unwrap().unwrap();
        assert_eq!(tag.version, 4);
        let parsed = id3v2::chapters(&[tag]);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].title(), Some("Intro"));
        assert_eq!(parsed[0].start, 0);
        assert_eq!(parsed[0].end, 1_000);
        assert_eq!(parsed[1].title(), Some("Outro"));
        assert_eq!(parsed[1].start, 1_000);
        assert_eq!(parsed[1].end, 2_000);
        // The audio packets follow the tag untouched.
        assert_eq!(&data[tag_len..], &audio);
    }

    #[test]
    fn id3v2_version_option_selects_the_tag_version() {
        let mut muxer = Mp3Muxer::new();
        muxer.set_option("id3v2_version", "3").unwrap();
        muxer.set_chapters(&[chapter(0, 500, "Only")]).unwrap();
        let data = mux_to_vec(&mut muxer, &[]);
        let (tag, _) = id3v2::parse_tag(&data).unwrap().unwrap();
        assert_eq!(tag.version, 3);
        assert_eq!(id3v2::chapters(&[tag])[0].title(), Some("Only"));
    }

    #[test]
    fn zero_id3v2_version_disables_the_tag() {
        let mut muxer = Mp3Muxer::new();
        muxer.set_option("id3v2_version", "0").unwrap();
        let audio = [0xff, 0xfb, 0x90, 0x00];
        let data = mux_to_vec(&mut muxer, &[&audio]);
        assert_eq!(data, audio);
    }

    #[test]
    fn rejects_non_mpeg_audio_streams() {
        let mut io = BufferedIo::new(Box::new(VecIo::default()));
        let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        let stream = Stream::new(0, params);
        assert!(matches!(
            Mp3Muxer::new().write_header(&mut io, &[stream]),
            Err(Error::InvalidArgument)
        ));
    }

    #[test]
    fn chapters_set_after_header_still_land_in_the_tag() {
        // OutputContext::create() writes the header eagerly and chapters are
        // forwarded afterwards, so the tag must be deferred to the first
        // packet.
        let mut io = BufferedIo::new(Box::new(VecIo::default()));
        let params = CodecParameters::new(CodecId::Mp3, MediaType::Audio);
        let stream = Stream::new(0, params);
        let mut muxer = Mp3Muxer::new();
        muxer.write_header(&mut io, &[stream]).unwrap();
        muxer.set_chapters(&[chapter(0, 500, "Late")]).unwrap();
        let mut packet = Packet::from_slice(&[0xff, 0xfb, 0x90, 0x00]);
        packet.stream_index = 0;
        muxer.write_packet(&mut io, &packet).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.seek(0).unwrap();
        let data = read_all(&mut io);
        let (tag, _) = id3v2::parse_tag(&data).unwrap().unwrap();
        let parsed = id3v2::chapters(&[tag]);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].title(), Some("Late"));
    }

    #[test]
    fn metadata_is_written_before_chapters() {
        let mut muxer = Mp3Muxer::new();
        muxer.set_metadata("title", "Song").unwrap();
        muxer.set_metadata("artist", "Someone").unwrap();
        muxer.set_chapters(&[chapter(0, 100, "Chapter")]).unwrap();
        let data = mux_to_vec(&mut muxer, &[]);
        let (tag, _) = id3v2::parse_tag(&data).unwrap().unwrap();
        assert_eq!(tag.metadata.get("title"), Some("Song"));
        assert_eq!(tag.metadata.get("artist"), Some("Someone"));
        assert_eq!(tag.chapters.len(), 1);
    }
}
