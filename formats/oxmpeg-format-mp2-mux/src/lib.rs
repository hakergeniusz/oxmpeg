#![forbid(unsafe_code)]
//! Raw MP2 (MPEG audio layer II) muxer, following FFmpeg's
//! `libavformat/rawenc.c` (`ff_mp2_muxer`).
//!
//! The MPEG audio frames are written verbatim: unlike the MP3-family muxer in
//! `oxmpeg-format-mp3-mux`, no ID3v2 tag and no Xing/Info header are added,
//! which is exactly what FFmpeg's raw muxer does (it has no metadata or
//! seeking support at all).

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// Raw MPEG audio muxer (MPEG-1/2 Layer I-III frames pass through).
#[derive(Debug, Default)]
pub struct Mp2Muxer;

impl Mp2Muxer {
    pub fn new() -> Self {
        Self
    }
}

impl Muxer for Mp2Muxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if !matches!(
            stream.codec_params.codec_id,
            CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3
        ) {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        io.write_all(packet.data.data())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

struct Mp2MuxerFactory;

impl MuxerFactory for Mp2MuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "mp2",
            long_name: "MP2 (MPEG audio layer 2)",
            extensions: "mp2,m2a,mpa",
            mime_types: "audio/mpeg",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::Mp2,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Mp2Muxer::new()))
    }
}

inventory::submit!(&Mp2MuxerFactory as &dyn MuxerFactory);
