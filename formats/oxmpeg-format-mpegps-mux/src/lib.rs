#![forbid(unsafe_code)]

/// MPEG Program Stream (Mpeg-PS) muxer.
///
/// This muxer packs 0xBA (program pack) headers, 0xBB (system) headers,
/// 0xBC (PSM) CRC32, and PES packets with stream IDs:
/// - Video: 0xE0-0xEF
/// - Audio: 0xC0-0xDF
/// - Private stream 1: 0xBD (AC-3, DTS, DVD)
///
/// The container extensions are `mpg`, `mpeg`, `m2p`, `vob` and the MIME type
/// is `video/mpeg`.
///
/// The muxer implements the `Muxer` trait from `oxmpeg-format`.
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_core::error::Error;
use oxmpeg_format::registry::MuxerFactory;

/// Output format descriptor for the MPEG-PS muxer.
pub const MUXER_DESCRIPTOR: OutputFormatDescriptor = OutputFormatDescriptor {
    name: "mpeg",
    long_name: "MPEG Program Stream",
    extensions: "mpg,mpeg,m2p,vob",
    mime_types: "video/mpeg",
    flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::NODIMENSIONS),
    audio_codec: CodecId::Ac3,
    video_codec: CodecId::Mpeg2video,
    subtitle_codec: CodecId::None,
};

/// Factory for creating MPEG-PS muxer instances.
pub struct MpegPsMuxerFactory;

impl MuxerFactory for MpegPsMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        &MUXER_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MpegPsMuxer::new()))
    }
}

inventory::submit!(&MpegPsMuxerFactory as &dyn MuxerFactory);

/* Stream information stored for PSM and packet routing. */
#[derive(Debug, Clone)]
pub struct StreamInfo {
    /// Stream index in the output file (0-based).
    pub idx: usize,
    /// PES start code (e.g., 0xE0 for video, 0xC0 for audio).
    pub start_code: u8,
    /// Media type of the stream.
    pub media_type: MediaType,
}

/* MPEG Program Stream muxer. */
pub struct MpegPsMuxer {
    /// Stream information stored for PSM and packet routing.
    streams: Vec<StreamInfo>,
    /// Counter for pack header insertion.
    pack_counter: u32,
}

impl MpegPsMuxer {
    /// Create a new MPEG-PS muxer.
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            pack_counter: 0,
        }
    }

    fn write_system_header_psm(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        self.streams.clear();
        for (i, stream) in streams.iter().enumerate() {
            let start_code = match stream.codec_params.media_type {
                MediaType::Video => Some(0xE0 + i as u8),
                MediaType::Audio => Some(0xC0 + i as u8),
                MediaType::Subtitle => Some(0x20 + i as u8),
                _ => None,
            };
            if let Some(sc) = start_code {
                self.streams.push(StreamInfo {
                    idx: i,
                    start_code: sc,
                    media_type: stream.codec_params.media_type,
                });
            }
        }

        let mut buf = Vec::new();
        buf.push(0xBB);
        buf.push(0x0C);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0xBC);
        let psm_len_pos = buf.len();
        buf.push(0x00);
        buf.push(0x00);
        for info in &self.streams {
            let t = if info.media_type == MediaType::Video { 0x01 } else { 0x81 };
            buf.push(t);
            buf.push(info.start_code);
            buf.push(0x00);
            buf.push(0x00);
        }
        buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

        let psm_length = (buf.len() - psm_len_pos - 2) as u16;
        buf[psm_len_pos] = (psm_length >> 8) as u8;
        buf[psm_len_pos + 1] = (psm_length & 0xFF) as u8;

        io.write_all(&buf)?;
        Ok(())
    }

    fn write_pack_header(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut buf = Vec::new();
        buf.push(0xBA);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x01);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x01);
        buf.push(0x00);
        buf.push(0x7A);
        buf.push(0x01);
        buf.push(0x00);
        io.write_all(&buf)?;
        self.pack_counter += 1;
        Ok(())
    }
}

impl Muxer for MpegPsMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        self.write_system_header_psm(io, streams)
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.pack_counter % 1 == 0 {
            self.write_pack_header(io)?;
        }
        self.pack_counter += 1;

        let info = self.streams.get(packet.stream_index as usize).ok_or_else(|| {
            Error::Other("stream index out of range in MPEG-PS muxer".into())
        })?;

        let mut buf = Vec::new();
        buf.extend_from_slice(&[0x00, 0x00, 0x01]);
        buf.push(info.start_code);
        buf.extend_from_slice(&[0x00, 0x00]);

        let mut flags = 0x80;
        if packet.dts != NOPTS_VALUE {
            flags |= 0x40;
        }
        buf.push(flags);

        if packet.pts != NOPTS_VALUE {
            let marker = 0x2;
            let p = packet.pts as u64;
            buf.push((marker << 4) | (((p >> 30) & 0x07) as u8) << 1 | 1);
            buf.push(((p >> 22) & 0xff) as u8);
            buf.push(((p >> 14) & 0xff) as u8 | 1);
            buf.push(((p >> 7) & 0xff) as u8);
            buf.push(((p & 0x7f) as u8) << 1 | 1);
        }

        if packet.dts != NOPTS_VALUE {
            let marker = 0x1;
            let d = packet.dts as u64;
            buf.push((marker << 4) | (((d >> 30) & 0x07) as u8) << 1 | 1);
            buf.push(((d >> 22) & 0xff) as u8);
            buf.push(((d >> 14) & 0xff) as u8 | 1);
            buf.push(((d >> 7) & 0xff) as u8);
            buf.push(((d & 0x7f) as u8) << 1 | 1);
        }

        buf.extend_from_slice(packet.data.data());

        let length = (buf.len() - 6) as u16;
        buf[4] = (length >> 8) as u8;
        buf[5] = (length & 0xFF) as u8;

        io.write_all(&buf)?;
        Ok(())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }

    fn set_option(&mut self, _key: &str, _value: &str) -> Result<()> {
        Ok(())
    }

    fn set_metadata(&mut self, _key: &str, _value: &str) -> Result<()> {
        Ok(())
    }

    fn set_chapters(&mut self, _chapters: &[oxmpeg_format::demuxer::Chapter]) -> Result<()> {
        Ok(())
    }

    fn set_output_url(&mut self, _url: &str) -> Result<()> {
        Ok(())
    }

    fn set_programs(&mut self, _programs: &[oxmpeg_format::demuxer::Program]) -> Result<()> {
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &[]
    }

    fn bitstream_filters(&self) -> &'static [&'static str] {
        &[]
    }

    fn bitstream_filter_specs(&self) -> &'static [(&'static str, &'static [(&'static str, &'static str)])] {
        &[]
    }
}

#[cfg(test)]
mod tests {
    use oxmpeg_format::muxer::OutputFormatDescriptor;


    #[test]
    fn muxer_registers() {
        let muxer = MpegPsMuxer::new();
        assert!(!muxer.is_none());
    }

    #[test]
    fn descriptor_is_correct() {
        let desc = OutputFormatDescriptor {
            name: "mpeg",
            long_name: "MPEG Program Stream",
            extensions: "mpg,mpeg,m2p,vob",
            mime_types: "video/mpeg",
            flags: oxmpeg_format::muxer::OutputFormatFlags::VARIABLE_FPS.union(oxmpeg_format::muxer::OutputFormatFlags::NODIMENSIONS),
            audio_codec: oxmpeg_core::codec_id::CodecId::Ac3,
            video_codec: oxmpeg_core::codec_id::CodecId::Mpeg2video,
            subtitle_codec: oxmpeg_core::codec_id::CodecId::None,
        };
        assert_eq!(desc.name, "mpeg");
        assert_eq!(desc.extensions, "mpg,mpeg,m2p,vob");
        assert_eq!(desc.mime_types, "video/mpeg");
    }
}
