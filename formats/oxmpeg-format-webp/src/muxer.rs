// WebP still-image muxer.
//!
//! Simplified from FFmpeg's libavformat/webpenc.c for the still-image
//! case: the single packet is buffered and the complete RIFF/WEBP
//! file (RIFF header, VP8L chunk, even-size pad) is written by the
//! trailer, so no seeking is needed on non-seekable output. Packets
//! holding a raw VP8L payload (this project's encoder), a framed
//! chunk, or a whole RIFF/WEBP file (stream copy) are accepted; a
//! VP8X header in a copied file is dropped, as in FFmpeg's muxer.
//! Animation (multiple frames) is a later milestone.
//! LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// WebP muxer state: the buffered inner chunk bytes of the one frame.
#[derive(Default)]
pub struct WebpMuxer {
    inner: Option<Vec<u8>>,
}

impl WebpMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Reduce a packet to the bytes that follow the RIFF/WEBP header.
fn inner_bytes(packet: &[u8]) -> Result<Vec<u8>> {
    if packet.len() >= 12 && &packet[0..4] == b"RIFF" {
        if &packet[8..12] != b"WEBP" {
            return Err(Error::InvalidData.with_context("webp muxer: missing WEBP tag"));
        }
        let mut offset = 12usize;
        // Skip a single leading VP8X chunk, as FFmpeg's muxer does.
        if packet.len() >= offset + 8 && &packet[offset..offset + 4] == b"VP8X" {
            let size = u32::from_le_bytes([
                packet[offset + 4],
                packet[offset + 5],
                packet[offset + 6],
                packet[offset + 7],
            ]) as usize;
            offset += 8 + size + (size & 1);
            if offset > packet.len() {
                return Err(Error::InvalidData.with_context("webp muxer: truncated VP8X chunk"));
            }
        }
        return Ok(packet[offset..].to_vec());
    }
    if packet.len() >= 4 && (&packet[0..4] == b"VP8L" || &packet[0..4] == b"VP8 ") {
        return Ok(packet.to_vec());
    }
    // Raw VP8L payload (starts with the 0x2F signature byte).
    let mut chunk = Vec::with_capacity(packet.len() + 9);
    chunk.extend_from_slice(b"VP8L");
    chunk.extend_from_slice(&(packet.len() as u32).to_le_bytes());
    chunk.extend_from_slice(packet);
    if packet.len() % 2 == 1 {
        chunk.push(0);
    }
    Ok(chunk)
}

impl Muxer for WebpMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if stream.codec_params.codec_id != CodecId::Webp {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    fn write_packet(&mut self, _io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        if self.inner.is_some() {
            return Err(Error::InvalidArgument
                .with_context("webp muxer: animated WebP is not supported yet"));
        }
        self.inner = Some(inner_bytes(data)?);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        let Some(inner) = self.inner.take() else {
            return Err(Error::InvalidArgument.with_context("webp muxer: no frame written"));
        };
        let riff_size = (inner.len() + 4) as u32;
        io.write_bytes(b"RIFF")?;
        io.write_u32le(riff_size)?;
        io.write_bytes(b"WEBP")?;
        io.write_bytes(&inner)?;
        Ok(())
    }
}

/// Muxer factory registration.
struct WebpMuxerFactory;

impl MuxerFactory for WebpMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "webp",
            long_name: "WebP image",
            extensions: "webp",
            mime_types: "image/webp",
            flags: OutputFormatFlags::VARIABLE_FPS,
            audio_codec: CodecId::None,
            video_codec: CodecId::Webp,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WebpMuxer::new()))
    }
}

inventory::submit!(&WebpMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_bytes_wraps_raw_vp8l() {
        let inner = inner_bytes(&[0x2f, 1, 2]).unwrap();
        assert_eq!(&inner[0..4], b"VP8L");
        assert_eq!(
            u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]),
            3
        );
        assert_eq!(&inner[8..11], &[0x2f, 1, 2]);
        assert_eq!(inner[11], 0);
    }

    #[test]
    fn inner_bytes_passes_framed_vp8_through() {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(b"VP8 ");
        chunk.extend_from_slice(&3u32.to_le_bytes());
        chunk.extend_from_slice(&[1, 2, 3]);
        chunk.push(0);
        assert_eq!(inner_bytes(&chunk).unwrap(), chunk);
    }

    #[test]
    fn inner_bytes_strips_riff_and_vp8x() {
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(b"WEBP");
        file.extend_from_slice(b"VP8X");
        file.extend_from_slice(&10u32.to_le_bytes());
        file.extend_from_slice(&[0x10, 0, 0, 0, 1, 0, 0, 2, 0, 0]);
        file.extend_from_slice(b"VP8L");
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&[0x2f, 9, 9]);
        file.push(0);
        let inner = inner_bytes(&file).unwrap();
        assert_eq!(&inner[0..4], b"VP8L");
        assert_eq!(inner.len(), 12);
    }
}
