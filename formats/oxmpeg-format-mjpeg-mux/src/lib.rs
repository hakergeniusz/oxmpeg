#![forbid(unsafe_code)]
//! Raw MJPEG / JPEG still-image muxer.
//!
//! One packet is one complete JPEG image (SOI..EOI), written verbatim:
//! the mjpeg encoder already emits whole files, and a JPEG file needs no
//! container framing around the entropy-coded data. This mirrors
//! FFmpeg's `ff_mjpeg_muxer` (`libavformat/rawenc.c`, whose
//! `write_packet` is `ff_raw_write_packet`) together with the
//! single-image behaviour of the `image2` muxer FFmpeg uses for `.jpg`
//! output. Only the still-image case is implemented here: a second
//! packet is an error instead of a concatenated multi-image file.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// Muxer for raw JPEG stills: writes the single complete image packet.
pub struct MjpegMuxer {
    written: bool,
}

impl MjpegMuxer {
    pub fn new() -> Self {
        Self { written: false }
    }
}

impl Default for MjpegMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Muxer for MjpegMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if stream.codec_params.codec_id != CodecId::Mjpeg {
            return Err(Error::InvalidArgument.with_context(
                "mjpeg: muxer requires the mjpeg codec (re-encode, no stream copy)",
            ));
        }
        // No file header: the packet already is a complete JPEG file.
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.written {
            return Err(Error::InvalidArgument
                .with_context("mjpeg: muxer writes a single image; got a second packet"));
        }
        self.written = true;
        io.write_bytes(packet.data.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()
    }
}

struct MjpegMuxerFactory;

impl MuxerFactory for MjpegMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "mjpeg",
            long_name: "raw MJPEG/JPEG image",
            extensions: "mjpg,mjpeg,mpo,jpg,jpeg",
            mime_types: "image/jpeg,video/mjpeg",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::None,
            video_codec: CodecId::Mjpeg,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MjpegMuxer::new()))
    }
}

inventory::submit!(&MjpegMuxerFactory as &dyn MuxerFactory);
