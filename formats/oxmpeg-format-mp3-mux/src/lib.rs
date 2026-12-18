#![forbid(unsafe_code)]
//! MP3 muxer, following FFmpeg's `libavformat/mp3enc.c`.
//!
//! The output is an ID3v2 tag carrying the container metadata and the
//! `CTOC`/`CHAP` chapter frames, followed by a Xing/Info VBR header frame and
//! the MPEG audio packets verbatim. Like FFmpeg's muxer defaults, the tag is
//! ID3v2.4, ID3v1 is not written, and the Xing header is enabled
//! (`write_xing` defaults to 1).
//!
//! The Xing frame carries the frame count, the stream byte size, a seek TOC,
//! the VBR quality field and the LAME extension (encoder string, encoder
//! delay/padding, music length and CRCs), so players can probe the duration
//! and seek without scanning the whole stream. FFmpeg reserves the frame at
//! header time and rewrites it in the trailer by seeking back; this muxer does
//! the same when the output is seekable, and buffers the audio until the
//! trailer when it is not, because the Xing frame has to precede the audio.
//!
//! The ID3v2 tag itself is written lazily, before the first packet (or in the
//! trailer for an empty stream). [`OutputContext::create()`] writes the header
//! eagerly while chapters are forwarded afterwards, so a header-time tag would
//! never see them; FFmpeg's own muxer defers the tag the same way for
//! non-seekable output.
//!
//! [`OutputContext::create()`]: oxmpeg_format::context::OutputContext::create

mod xing;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::id3v2::Id3v2Writer;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{trace, warn};

use crate::xing::XingState;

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
    /// `write_xing` AVOption, on by default like FFmpeg.
    write_xing: bool,
    xing: Option<XingState>,
    /// Audio held back on non-seekable output until the Xing frame is final.
    pending_audio: Vec<u8>,
}

impl Default for Mp3Muxer {
    fn default() -> Self {
        Self {
            metadata: Metadata::new(),
            chapters: Vec::new(),
            id3v2_version: DEFAULT_ID3V2_VERSION,
            header_written: false,
            id3_written: false,
            write_xing: true,
            xing: None,
            pending_audio: Vec::new(),
        }
    }
}

impl Mp3Muxer {
    /// Create an MP3 muxer writing an ID3v2.4 tag and a Xing/Info header.
    pub fn new() -> Self {
        Self::default()
    }

    /// Emit the ID3v2 tag (and, on seekable output, the Xing placeholder)
    /// once, before the first packet. Metadata and chapters are only read
    /// here, so they can still be set after the header was written (the
    /// ordering `OutputContext` imposes).
    fn write_preamble(&mut self, io: &mut BufferedIo) -> Result<()> {
        self.write_id3_tag(io)?;
        if let Some(xing) = &mut self.xing {
            // On non-seekable output the frame cannot be rewritten, so it is
            // held back until the trailer, after the audio has been measured.
            if !xing.reserved && io.is_seekable() {
                xing.frame_offset = io.tell()?;
                io.write_all(&xing.frame)?;
                xing.reserved = true;
            }
        }
        Ok(())
    }

    /// Emit the ID3v2 tag once.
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

    /// Account an audio packet in the Xing frame (`mp3_write_audio_packet`).
    fn update_xing(&mut self, packet: &Packet, data: &[u8]) -> Result<()> {
        let Some(xing) = &mut self.xing else {
            return Ok(());
        };
        // FFmpeg only inspects packets of at least 4 bytes.
        if data.len() < 4 {
            return Ok(());
        }
        let word = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        if let Some(header) = xing::mpa_decode_header(word) {
            xing.observe_header(&header)?;
        }
        xing.add_packet(data);
        let skip_samples = packet
            .side_data
            .iter()
            .find(|sd| sd.data_type == PacketSideDataType::SkipSamples && sd.data.len() >= 10);
        match skip_samples {
            Some(sd) => {
                let skip = u32::from_le_bytes([sd.data[0], sd.data[1], sd.data[2], sd.data[3]]);
                let discard = u32::from_le_bytes([sd.data[4], sd.data[5], sd.data[6], sd.data[7]]);
                xing.set_skip_samples(skip, discard);
            }
            None => xing.clear_padding(),
        }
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
        if self.write_xing {
            let encoder = stream.metadata.get("encoder");
            let layer = match stream.codec_params.codec_id {
                CodecId::Mp1 => 1,
                CodecId::Mp2 => 2,
                _ => 3,
            };
            self.xing = XingState::new(
                stream.codec_params.sample_rate,
                stream.codec_params.channel_layout.nb_channels,
                stream.codec_params.bit_rate,
                layer,
                encoder,
            );
        }
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        self.write_preamble(io)?;
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        self.update_xing(packet, data)?;
        if self.xing.is_some() && !io.is_seekable() {
            self.pending_audio.extend_from_slice(data);
            return Ok(());
        }
        io.write_all(data)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        // An empty stream still gets its tag and Xing frame.
        self.write_preamble(io)?;
        if let Some(mut xing) = self.xing.take() {
            xing.finalize();
            if io.is_seekable() {
                let end = io.tell()?;
                if xing.reserved {
                    io.seek(xing.frame_offset)?;
                    io.write_all(&xing.frame)?;
                    io.seek(end)?;
                } else {
                    io.write_all(&xing.frame)?;
                }
            } else {
                io.write_all(&xing.frame)?;
                io.write_all(&self.pending_audio)?;
                self.pending_audio.clear();
            }
        }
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
            "write_xing" => {
                self.write_xing = value.parse::<i64>().map_err(|_| Error::InvalidArgument)? != 0;
                // Once the placeholder is on disk it has to be rewritten in
                // the trailer; only a not-yet-reserved frame can be dropped.
                if !self.write_xing && self.xing.as_ref().is_some_and(|xing| !xing.reserved) {
                    self.xing = None;
                }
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
            subtitle_codec: CodecId::None,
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
    use crate::xing::mpa_decode_header;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::PacketSideData;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::id3v2;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// In-memory `IoContext` so the tests do not touch the filesystem.
    ///
    /// The bytes live behind a shared handle so a test can inspect the
    /// output even when the `IoContext` reported itself non-seekable:
    /// rewinding through `BufferedIo::seek` is (correctly) refused for
    /// such a source, exactly as it would be on a real pipe.
    struct VecIo {
        data: Arc<Mutex<Vec<u8>>>,
        pos: u64,
        seekable: bool,
    }

    impl VecIo {
        fn new(seekable: bool) -> Self {
            Self {
                data: Arc::new(Mutex::new(Vec::new())),
                pos: 0,
                seekable,
            }
        }
    }

    impl IoContext for VecIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let data = self.data.lock().unwrap();
            let start = (self.pos as usize).min(data.len());
            let available = &data[start..];
            let n = available.len().min(buf.len());
            buf[..n].copy_from_slice(&available[..n]);
            self.pos += n as u64;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut data = self.data.lock().unwrap();
            let start = self.pos as usize;
            if data.len() < start + buf.len() {
                data.resize(start + buf.len(), 0);
            }
            data[start..start + buf.len()].copy_from_slice(buf);
            self.pos += buf.len() as u64;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let end = self.data.lock().unwrap().len() as i64;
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
            Ok(self.data.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }
    }

    fn chapter(start: i64, end: i64, title: &str) -> Chapter {
        let mut chapter = Chapter::new(0, Rational::new(1, 1000), start, end);
        chapter.set_title(title);
        chapter
    }

    /// A valid MPEG1 layer III frame at 44100 Hz: header plus zero payload.
    fn mpeg_frame(bitrate_index: u8, mode: u32) -> Vec<u8> {
        let word = 0xfffb_0000 | (u32::from(bitrate_index) << 12) | (mode << 6);
        let header = mpa_decode_header(word).expect("valid synthetic header");
        let mut frame = vec![0u8; header.frame_size as usize];
        frame[..4].copy_from_slice(&word.to_be_bytes());
        frame
    }

    fn stereo_stream(sample_rate: u32) -> Stream {
        let mut params = CodecParameters::new(CodecId::Mp3, MediaType::Audio);
        params.sample_rate = sample_rate;
        params.channel_layout = ChannelLayout::stereo();
        params.bit_rate = 128_000;
        Stream::new(0, params)
    }

    fn mux_with(
        muxer: &mut Mp3Muxer,
        stream: Stream,
        packets: &[Packet],
        seekable: bool,
    ) -> Vec<u8> {
        let vec_io = VecIo::new(seekable);
        // Keep a handle on the same storage: on a non-seekable source the
        // bytes cannot be read back by seeking (a real pipe has no rewind),
        // so inspect the in-memory buffer directly instead.
        let storage = Arc::clone(&vec_io.data);
        let mut io = BufferedIo::new(Box::new(vec_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for packet in packets {
            muxer.write_packet(&mut io, packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        storage.lock().unwrap().clone()
    }

    fn mux_to_vec(muxer: &mut Mp3Muxer, packets: &[&[u8]]) -> Vec<u8> {
        let packets: Vec<Packet> = packets
            .iter()
            .map(|data| Packet::from_slice(data))
            .collect();
        mux_with(muxer, stereo_stream(44100), &packets, true)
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

    /// CRC-16/ARC, an independent bitwise implementation used to check the
    /// CRCs written in the LAME extension.
    fn crc16_arc(mut crc: u16, data: &[u8]) -> u16 {
        for &byte in data {
            crc ^= u16::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xA001
                } else {
                    crc >> 1
                };
            }
        }
        crc
    }

    fn be32(data: &[u8], at: usize) -> u32 {
        u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
    }

    struct XingView {
        tag_len: usize,
        frame_len: usize,
        /// Absolute offset of the first byte of the Xing tag.
        tag_off: usize,
    }

    fn xing_view(data: &[u8]) -> XingView {
        let (_, tag_len) = id3v2::parse_tag(data).unwrap().expect("id3 tag");
        let header = mpa_decode_header(be32(data, tag_len)).expect("xing frame header");
        let xing_offset = if header.lsf == 1 {
            if header.nb_channels == 1 { 13 } else { 21 }
        } else if header.nb_channels == 1 {
            21
        } else {
            36
        };
        XingView {
            tag_len,
            frame_len: header.frame_size as usize,
            tag_off: tag_len + xing_offset,
        }
    }

    #[test]
    fn mux_writes_id3_chapters_before_packets() {
        let chapters = [chapter(0, 1_000, "Intro"), chapter(1_000, 2_000, "Outro")];
        let audio = mpeg_frame(4, 0);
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
        // The audio packet follows the tag and the Xing frame untouched.
        assert!(data.ends_with(&audio));
        assert!(data.len() > tag_len + audio.len());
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
        let audio = mpeg_frame(4, 0);
        let data = mux_to_vec(&mut muxer, &[&audio]);
        // No ID3v2 tag, but the Xing frame is still written (FFmpeg keeps the
        // two options independent).
        assert!(!data.starts_with(b"ID3"));
        assert!(data.ends_with(&audio));
    }

    #[test]
    fn rejects_non_mpeg_audio_streams() {
        let mut io = BufferedIo::new(Box::new(VecIo::new(true)));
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
        let mut io = BufferedIo::new(Box::new(VecIo::new(true)));
        let stream = stereo_stream(44100);
        let mut muxer = Mp3Muxer::new();
        muxer.write_header(&mut io, &[stream]).unwrap();
        muxer.set_chapters(&[chapter(0, 500, "Late")]).unwrap();
        muxer
            .write_packet(&mut io, &Packet::from_slice(&mpeg_frame(4, 0)))
            .unwrap();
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

    #[test]
    fn xing_frame_is_written_by_default() {
        // Bitrate index 9 is 128 kbit/s at 44100 Hz: 417-byte frames.
        let packets: Vec<Vec<u8>> = (0..3).map(|_| mpeg_frame(9, 0)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);

        let view = xing_view(&data);
        assert_eq!(view.frame_len, 417);
        assert_eq!(&data[view.tag_off..view.tag_off + 4], b"Info");
        assert_eq!(be32(&data, view.tag_off + 4), 0x0f);
        assert_eq!(be32(&data, view.tag_off + 8), 3, "frames");
        assert_eq!(
            be32(&data, view.tag_off + 12),
            (417 + 3 * 417) as u32,
            "bytes"
        );
        // Quality field stays 0.
        assert_eq!(be32(&data, view.tag_off + 116), 0);
        // Encoder short version string, then the zeroed LAME fields.
        assert_eq!(
            &data[view.tag_off + 120..view.tag_off + 129],
            b"Lavf\0\0\0\0\0"
        );
        // Music length and music CRC cover the audio packets.
        assert_eq!(be32(&data, view.tag_off + 148), (417 + 3 * 417) as u32);
        let audio = &data[view.tag_len + view.frame_len..];
        let music_crc = u16::from_be_bytes([data[view.tag_off + 152], data[view.tag_off + 153]]);
        assert_eq!(music_crc, crc16_arc(0, audio));
        // Tag CRC covers the frame up to the CRC field itself.
        let tag_crc = u16::from_be_bytes([data[view.tag_off + 154], data[view.tag_off + 155]]);
        assert_eq!(
            tag_crc,
            crc16_arc(0, &data[view.tag_len..view.tag_len + 190])
        );
    }

    #[test]
    fn cbr_stream_uses_info_tag() {
        let packets: Vec<Vec<u8>> = (0..4).map(|_| mpeg_frame(4, 0)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);
        let view = xing_view(&data);
        assert_eq!(&data[view.tag_off..view.tag_off + 4], b"Info");
    }

    #[test]
    fn vbr_stream_uses_xing_tag() {
        let packets = [mpeg_frame(4, 0), mpeg_frame(8, 0), mpeg_frame(4, 0)];
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);
        let view = xing_view(&data);
        assert_eq!(&data[view.tag_off..view.tag_off + 4], b"Xing");
    }

    #[test]
    fn write_xing_option_disables_the_header() {
        let mut muxer = Mp3Muxer::new();
        muxer.set_option("write_xing", "0").unwrap();
        let audio = mpeg_frame(4, 0);
        let data = mux_to_vec(&mut muxer, &[&audio]);
        let (_, tag_len) = id3v2::parse_tag(&data).unwrap().unwrap();
        assert_eq!(&data[tag_len..], &audio[..]);
    }

    #[test]
    fn non_seekable_output_matches_seekable_output() {
        let packets: Vec<Packet> = [mpeg_frame(4, 0), mpeg_frame(8, 0), mpeg_frame(4, 0)]
            .iter()
            .map(|data| Packet::from_slice(data))
            .collect();
        let seekable = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, true);
        let streamed = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, false);
        assert_eq!(seekable, streamed);
        // Both modes patch the frame count: the seekable path by rewriting the
        // reserved frame in the trailer, the non-seekable one before writing it.
        for data in [&seekable, &streamed] {
            let view = xing_view(data);
            assert_eq!(be32(data, view.tag_off + 8), 3, "Xing frame count");
        }
    }

    #[test]
    fn file_io_receives_the_final_xing_frame() {
        // Regression: the Xing placeholder is reserved in the preamble and
        // patched in the trailer by seeking back. On a real file the patched
        // bytes must actually land on disk, not just in the write buffer.
        let frames: Vec<Vec<u8>> = (0..100).map(|_| mpeg_frame(9, 0)).collect();
        let packets: Vec<Packet> = frames.iter().map(|f| Packet::from_slice(f)).collect();
        // In-memory reference: the VecIo tests already cover this path.
        let expected = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, true);

        let dir = Scratch::new("fileio");
        let path = dir.path("out.mp3");
        let stream = stereo_stream(44100);
        let mut output =
            oxmpeg_format::context::OutputContext::create(&path, "mp3", &[stream]).unwrap();
        for packet in &packets {
            output.write_packet(packet).unwrap();
        }
        output.finish().unwrap();

        let data = std::fs::read(&path).unwrap();
        assert_eq!(
            data, expected,
            "FileIo output must match the in-memory output"
        );
        let view = xing_view(&data);
        assert_eq!(
            be32(&data, view.tag_off + 8),
            100,
            "Xing frame count must be the final value, not the zero placeholder"
        );
        assert_eq!(
            be32(&data, view.tag_off + 12),
            (417 + 100 * 417) as u32,
            "Xing byte size must be the final value"
        );
    }

    #[cfg(unix)]
    #[test]
    fn fifo_output_receives_the_final_xing_frame() {
        // A FIFO is a real file path that cannot seek. FileIo must say so,
        // otherwise the muxer reserves the Xing placeholder and then fails to
        // rewrite it; with truthful seekability it buffers the audio and
        // writes the final frame before it, like any other pipe.
        let dir = Scratch::new("fifo");
        let path = dir.path("out.fifo");
        // No std API creates FIFOs; skip on filesystems without support.
        let Ok(status) = std::process::Command::new("mkfifo").arg(&path).status() else {
            return;
        };
        if !status.success() {
            return;
        }

        let packets: Vec<Packet> = (0..3)
            .map(|_| Packet::from_slice(&mpeg_frame(9, 0)))
            .collect();
        let expected = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, true);

        // Opened read+write so neither end blocks; the bytes stay in the pipe.
        let file_io = oxmpeg_format::io::FileIo::create(&path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let mut muxer = Mp3Muxer::new();
        muxer
            .write_header(&mut io, &[stereo_stream(44100)])
            .unwrap();
        for packet in &packets {
            muxer.write_packet(&mut io, packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();

        // The only open handle is this test's own O_RDWR one, so the FIFO
        // never reports EOF. A plain read_exact would block the whole shard
        // forever if the muxer wrote even one byte less than expected; read on
        // a worker and bound the wait so a short write fails with a message
        // instead of hanging CI.
        let length = expected.len();
        let (tx, rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let mut data = vec![0u8; length];
            let result = io.read_exact(&mut data);
            let _ = tx.send((result, data));
        });
        let (result, data) = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("reading the FIFO timed out: the muxer wrote fewer bytes than expected");
        result.unwrap();
        reader.join().unwrap();
        assert_eq!(
            data, expected,
            "FIFO output must match the in-memory output"
        );
        let view = xing_view(&data);
        assert_eq!(be32(&data, view.tag_off + 8), 3, "Xing frame count");
        assert_eq!(be32(&data, view.tag_off + 12), (417 + 3 * 417) as u32);
    }

    #[test]
    fn empty_stream_still_gets_a_xing_frame() {
        let data = mux_to_vec(&mut Mp3Muxer::new(), &[]);
        let view = xing_view(&data);
        assert_eq!(&data[view.tag_off..view.tag_off + 4], b"Info");
        assert_eq!(be32(&data, view.tag_off + 8), 0, "frames");
        assert_eq!(be32(&data, view.tag_off + 12), 417, "bytes");
        assert_eq!(data.len(), view.tag_len + view.frame_len);
    }

    #[test]
    fn skip_samples_side_data_sets_delay_and_padding() {
        let mut packet = Packet::from_slice(&mpeg_frame(4, 0));
        let mut side_data = Vec::new();
        side_data.extend_from_slice(&1_000u32.to_le_bytes()); // skip samples
        side_data.extend_from_slice(&100u32.to_le_bytes()); // discard padding
        side_data.extend_from_slice(&[0, 0]); // padding field
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data: side_data,
        });
        let data = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &[packet], true);
        let view = xing_view(&data);
        let raw = (u32::from(data[view.tag_off + 141]) << 16)
            | (u32::from(data[view.tag_off + 142]) << 8)
            | u32::from(data[view.tag_off + 143]);
        let delay = raw >> 12;
        let padding = raw & 0xfff;
        assert_eq!(delay, 1_000 - 528 - 1);
        assert_eq!(padding, 100 + 528 + 1);
    }

    #[test]
    fn unsupported_sample_rate_writes_no_xing() {
        let stream = stereo_stream(12_345);
        let audio = mpeg_frame(4, 0);
        let packets = [Packet::from_slice(&audio)];
        let data = mux_with(&mut Mp3Muxer::new(), stream, &packets, true);
        let (_, tag_len) = id3v2::parse_tag(&data).unwrap().unwrap();
        assert_eq!(&data[tag_len..], &audio[..]);
    }

    #[test]
    fn toc_is_monotonic() {
        let packets: Vec<Vec<u8>> = (0..250).map(|_| mpeg_frame(4, 0)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);
        let view = xing_view(&data);
        let toc = &data[view.tag_off + 16..view.tag_off + 116];
        assert_eq!(toc[0], 0);
        for pair in toc.windows(2) {
            assert!(pair[0] <= pair[1], "TOC must be non-decreasing: {toc:?}");
        }
        assert!(
            toc[99] > 200,
            "TOC should approach the end of the stream: {toc:?}"
        );
    }

    #[test]
    fn toc_matches_hand_computed_values() {
        // 10 equal 417-byte frames behind a 417-byte Xing frame. With one bag
        // per frame, bag[j] = 417 * (j + 2) and size = 417 * 11, so decile i
        // maps to bag[i] and toc[i] = min(256 * (i + 2) / 11, 255).
        let packets: Vec<Vec<u8>> = (0..10).map(|_| mpeg_frame(9, 0)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);
        let view = xing_view(&data);
        let toc = &data[view.tag_off + 16..view.tag_off + 116];
        let expected: [u8; 10] = [46, 69, 93, 116, 139, 162, 186, 209, 232, 255];
        for (decile, &value) in expected.iter().enumerate() {
            for i in decile * 10..(decile + 1) * 10 {
                if i == 0 {
                    assert_eq!(toc[i], 0);
                } else {
                    assert_eq!(toc[i], value, "TOC entry {i}");
                }
            }
        }
    }

    #[test]
    fn toc_shrinks_the_bag_table_after_400_frames() {
        // More than XING_NUM_BAGS frames exercises the bag-halving path.
        let packets: Vec<Vec<u8>> = (0..500).map(|_| mpeg_frame(4, 0)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let data = mux_to_vec(&mut Mp3Muxer::new(), &refs);
        let view = xing_view(&data);
        let toc = &data[view.tag_off + 16..view.tag_off + 116];
        assert_eq!(toc[0], 0);
        for pair in toc.windows(2) {
            assert!(pair[0] <= pair[1], "TOC must be non-decreasing: {toc:?}");
        }
        assert_eq!(be32(&data, view.tag_off + 8), 500, "frames");
    }

    // --- Roundtrip through oxmpeg's own demuxer ------------------------------

    #[test]
    fn our_demuxer_parses_the_xing_frame_as_metadata() {
        // Link the symphonia adapter's demuxer registrations into this binary.
        use oxmpeg_format::context::InputContext;
        use oxmpeg_symphonia as _;

        let frames = [
            mpeg_frame(9, 0),
            mpeg_frame(4, 0),
            mpeg_frame(9, 0),
            mpeg_frame(4, 0),
        ];
        let packets: Vec<Packet> = frames.iter().map(|f| Packet::from_slice(f)).collect();
        let data = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, true);
        let view = xing_view(&data);
        assert_eq!(be32(&data, view.tag_off + 8), 4, "Xing frame count");

        let dir = Scratch::new("roundtrip");
        let path = dir.path("xing.mp3");
        std::fs::write(&path, &data).unwrap();
        let mut input = InputContext::open(&path).unwrap();
        let mut count = 0;
        while input.read_packet().is_ok() {
            count += 1;
        }
        // The Xing frame is metadata: only the four audio frames come back.
        assert_eq!(count, frames.len());
    }

    // --- Reference demuxer (ffmpeg/ffprobe) validation -----------------------

    /// A unique scratch directory under `TMPDIR`, removed on drop.
    ///
    /// The name cannot rely on the process id alone: PIDs repeat over time and
    /// across container namespaces, and `create_dir_all` would silently reuse
    /// a stale directory left by a crashed run. Create exclusively and retry
    /// with the next sequence number, so each test owns exactly the directory
    /// it created (and its `Drop` never deletes another process's files).
    struct Scratch(std::path::PathBuf);

    static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

    impl Scratch {
        fn new(name: &str) -> Self {
            let base = std::env::temp_dir();
            std::fs::create_dir_all(&base).unwrap();
            loop {
                let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
                let dir = base.join(format!(
                    "oxmpeg-mp3-xing-{name}-{}-{seq}",
                    std::process::id()
                ));
                match std::fs::create_dir(&dir) {
                    Ok(()) => return Self(dir),
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(err) => {
                        panic!("cannot create scratch directory {}: {err}", dir.display())
                    }
                }
            }
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().into_owned()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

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

    fn syncsafe(data: &[u8], at: usize) -> usize {
        ((data[at] as usize & 0x7f) << 21)
            | ((data[at + 1] as usize & 0x7f) << 14)
            | ((data[at + 2] as usize & 0x7f) << 7)
            | (data[at + 3] as usize & 0x7f)
    }

    /// Whether a frame carries a Xing/Info/VBRI metadata tag instead of audio.
    fn is_metadata_frame(frame: &[u8]) -> bool {
        let Some(header) = mpa_decode_header(be32(frame, 0)) else {
            return false;
        };
        let base = 4 + if header.lsf == 1 {
            if header.nb_channels == 1 { 9 } else { 17 }
        } else if header.nb_channels == 1 {
            17
        } else {
            32
        };
        base + 4 <= frame.len()
            && (&frame[base..base + 4] == b"Xing"
                || &frame[base..base + 4] == b"Info"
                || (&frame[base..base + 4] == b"VBRI"))
    }

    /// Split a real MP3 file into MPEG audio frames, dropping the leading
    /// Xing/Info metadata frame and any trailing tag.
    fn split_mp3_frames(data: &[u8]) -> Vec<Vec<u8>> {
        let mut pos = if data.starts_with(b"ID3") {
            10 + syncsafe(data, 6)
        } else {
            0
        };
        let mut frames = Vec::new();
        while pos + 4 <= data.len() {
            let Some(header) = mpa_decode_header(be32(data, pos)) else {
                break;
            };
            let size = header.frame_size as usize;
            if size == 0 || pos + size > data.len() {
                break;
            }
            frames.push(data[pos..pos + size].to_vec());
            pos += size;
        }
        if frames.first().is_some_and(|frame| is_metadata_frame(frame)) {
            frames.remove(0);
        }
        frames
    }

    fn ffprobe_duration(ffprobe: &str, path: &str) -> f64 {
        let output = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                path,
            ])
            .output()
            .expect("run ffprobe");
        assert!(output.status.success(), "ffprobe failed on {path}");
        String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .expect("duration")
    }

    #[test]
    fn ffprobe_reports_the_muxed_duration_and_seeks() {
        let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe"))
        else {
            return;
        };
        // The source is encoded with libmp3lame. A runner whose FFmpeg has no
        // such encoder (distro builds can differ) must skip, not fail.
        let Ok(encoders) = std::process::Command::new(&ffmpeg)
            .args(["-hide_banner", "-encoders"])
            .output()
        else {
            return;
        };
        if !String::from_utf8_lossy(&encoders.stdout).contains("libmp3lame") {
            return;
        }
        let dir = Scratch::new("ffprobe");
        let src = dir.path("source.mp3");
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=3",
                "-ac",
                "2",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "4",
                &src,
            ])
            .status()
            .expect("run ffmpeg");
        assert!(status.success(), "ffmpeg failed to write the source MP3");

        let source = std::fs::read(&src).unwrap();
        let frames = split_mp3_frames(&source);
        assert!(
            frames.len() > 10,
            "expected real MP3 frames, got {}",
            frames.len()
        );

        // Mux in memory, in both output modes, so the byte-level checks never
        // depend on filesystem write-back: the trailer patches the Xing frame
        // by seeking back over the file, and network filesystems (this suite
        // may run with TMPDIR on an sshfs mount) can reorder that small write
        // behind the streamed audio and lose it.
        let packets: Vec<Packet> = frames.iter().map(|f| Packet::from_slice(f)).collect();
        let muxed = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, true);
        let buffered = mux_with(&mut Mp3Muxer::new(), stereo_stream(44100), &packets, false);
        assert_eq!(muxed, buffered, "seekable and buffered output must agree");

        let view = xing_view(&muxed);
        assert_eq!(
            be32(&muxed, view.tag_off + 8) as usize,
            frames.len(),
            "Xing frame count"
        );
        assert_eq!(
            &muxed[view.tag_off..view.tag_off + 4],
            b"Xing",
            "VBR source should keep the Xing tag"
        );

        let out = dir.path("muxed.mp3");
        std::fs::write(&out, &muxed).unwrap();

        let source_duration = ffprobe_duration(&ffprobe, &src);
        let muxed_duration = ffprobe_duration(&ffprobe, &out);
        let frame_duration = 1152.0 / 44100.0;
        // The Xing header carries the frame count, so the reference demuxer
        // reports exactly frames * frame_duration for the muxed file (measured
        // with FFmpeg 8.0.1 and 9.1). Assert that directly: it is the property
        // this muxer owns, independent of encoder delay heuristics in the
        // source's own LAME header.
        assert!(
            (muxed_duration - frames.len() as f64 * frame_duration).abs() <= frame_duration / 2.0,
            "muxed duration {muxed_duration:.4}s does not match {} frames ({:.4}s)",
            frames.len(),
            frames.len() as f64 * frame_duration
        );
        // The source and the remux must stay within two frames of each other:
        // we copy every audio frame and only drop/rebuild the metadata frame.
        assert!(
            (source_duration - muxed_duration).abs() <= 2.0 * frame_duration,
            "duration drifted: source {source_duration:.4}s, muxed {muxed_duration:.4}s"
        );

        // The reference demuxer skips the Xing frame: one packet per frame.
        let output = std::process::Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "default=nw=1:nk=1",
                &out,
            ])
            .output()
            .expect("run ffprobe");
        let packets: usize = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .unwrap();
        assert_eq!(
            packets,
            frames.len(),
            "Xing frame must not be demuxed as audio"
        );

        // Seeking through the Xing TOC decodes successfully.
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-v", "error", "-ss", "1.5", "-i", &out, "-t", "0.5", "-f", "null", "-",
            ])
            .status()
            .expect("run ffmpeg seek");
        assert!(status.success(), "seeking in the muxed MP3 failed");
    }
}
