//! Raw video muxer, translated from FFmpeg's libavformat/rawenc.c
//! (`ff_rawvideo_muxer`).
//!
//! The muxer is the inverse of the demuxer: packets are written to the output
//! unchanged, with no header, index or trailer. It is the `rawvideo` output
//! format (`-f rawvideo`), used both to dump decoded frames and for stream
//! copy of any video codec.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// Raw video muxer state.
#[derive(Default)]
pub struct RawVideoMuxer {
    header_written: bool,
}

impl RawVideoMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Muxer for RawVideoMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        // FFmpeg's rawvideo muxer declares video_codec = RAWVIDEO and
        // audio/subtitle codec NONE. Any video codec is accepted (stream
        // copy of H.264 into rawvideo works), audio and subtitles are not.
        if streams
            .iter()
            .any(|stream| stream.codec_params.media_type != MediaType::Video)
        {
            return Err(Error::InvalidArgument);
        }
        // No header bytes: FFmpeg's rawvideo muxer only sets write_packet.
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidData);
        }
        // ff_raw_write_packet(): avio_write(s->pb, pkt->data, pkt->size).
        io.write_all(packet.data.data())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        // No trailer bytes; OutputContext::finish() flushes the buffered I/O.
        Ok(())
    }
}

/// MuxerFactory registration for `rawvideo`.
pub struct RawVideoMuxerFactory;

impl MuxerFactory for RawVideoMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "rawvideo",
            long_name: "raw video",
            extensions: "yuv,rgb",
            mime_types: "",
            // AVFMT_NOTIMESTAMPS: the raw muxer stores no timestamps.
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::None,
            video_codec: CodecId::Rawvideo,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(RawVideoMuxer::new()))
    }
}

inventory::submit!(&RawVideoMuxerFactory as &dyn MuxerFactory);
