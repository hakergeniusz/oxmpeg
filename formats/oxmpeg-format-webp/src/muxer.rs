// WebP still-image and animated-image muxer.
//!
//! Simplified from FFmpeg's libavformat/webpenc.c: still images are
//! buffered and the complete RIFF/WEBP file (RIFF header, VP8L chunk,
//! even-size pad) is written by the trailer, so no seeking is needed
//! on non-seekable output. Packets holding a raw VP8L payload (this
//! project's encoder), a framed chunk, or a whole RIFF/WEBP file
//! (stream copy) are accepted; a VP8X header in a copied still file is
//! dropped, as in FFmpeg's muxer. Complete animated files (VP8X
//! animation flag) are passed through verbatim, mirroring FFmpeg's
//! `using_webp_anim_encoder` path: the animated encoder emits the whole
//! animation as one RIFF/WEBP packet.
//! LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

use crate::VP8X_FLAG_ANIMATION;

/// WebP muxer state: the buffered inner chunk bytes of the one frame,
/// or the complete animated file when the encoder produced one.
#[derive(Default)]
pub struct WebpMuxer {
    inner: Option<Vec<u8>>,
    /// Complete animated RIFF/WEBP file, written verbatim.
    animated: Option<Vec<u8>>,
}

impl WebpMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

/// True for a complete animated WebP file: RIFF/WEBP with a VP8X chunk
/// whose animation flag is set (FFmpeg `is_animated_webp_packet`).
fn is_animated_file(data: &[u8]) -> bool {
    data.len() >= 12 + 8 + 5
        && &data[0..4] == b"RIFF"
        && &data[8..12] == b"WEBP"
        && &data[12..16] == b"VP8X"
        && data[20] & VP8X_FLAG_ANIMATION != 0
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
        if !matches!(
            stream.codec_params.codec_id,
            CodecId::Webp | CodecId::WebpAnim
        ) {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    fn write_packet(&mut self, _io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        if is_animated_file(data) {
            if self.animated.is_some() || self.inner.is_some() {
                return Err(Error::InvalidArgument
                    .with_context("webp muxer: only one animated WebP file is supported"));
            }
            self.animated = Some(data.to_vec());
            return Ok(());
        }
        if self.animated.is_some() || self.inner.is_some() {
            return Err(Error::InvalidArgument
                .with_context("webp muxer: a second image packet is not supported"));
        }
        self.inner = Some(inner_bytes(data)?);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if let Some(file) = self.animated.take() {
            io.write_bytes(&file)?;
            return Ok(());
        }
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
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct MemIo {
        data: Arc<Mutex<Vec<u8>>>,
        pos: Arc<Mutex<u64>>,
    }

    impl MemIo {
        fn contents(&self) -> Vec<u8> {
            self.data.lock().unwrap().clone()
        }
    }

    impl IoContext for MemIo {
        fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
            Ok(0)
        }
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut data = self.data.lock().unwrap();
            let mut pos = self.pos.lock().unwrap();
            let start = *pos as usize;
            let end = start + buf.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[start..end].copy_from_slice(buf);
            *pos = end as u64;
            Ok(buf.len())
        }
        fn seek(&mut self, p: SeekFrom) -> Result<u64> {
            let mut pos = self.pos.lock().unwrap();
            *pos = match p {
                SeekFrom::Start(x) => x,
                SeekFrom::Current(d) => (*pos as i64 + d).max(0) as u64,
                SeekFrom::End(_) => self.data.lock().unwrap().len() as u64,
            };
            Ok(*pos)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(*self.pos.lock().unwrap())
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn mux_to_vec(codec: CodecId, packets: &[Packet]) -> Result<Vec<u8>> {
        let mem = MemIo::default();
        let mut io = BufferedIo::new(Box::new(mem.clone()));
        let mut mux = WebpMuxer::new();
        let stream = Stream::new(0, CodecParameters::new(codec, MediaType::Video));
        mux.write_header(&mut io, &[stream])?;
        for packet in packets {
            mux.write_packet(&mut io, packet)?;
        }
        mux.write_trailer(&mut io)?;
        io.flush()?;
        Ok(mem.contents())
    }

    /// Minimal animated WebP: VP8X (animation flag, 3x2 canvas), ANIM
    /// and one ANMF with a header-only payload.
    fn sample_animated_file() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&10u32.to_le_bytes());
        body.extend_from_slice(&[VP8X_FLAG_ANIMATION, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
        body.extend_from_slice(b"ANIM");
        body.extend_from_slice(&6u32.to_le_bytes());
        body.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        body.extend_from_slice(b"ANMF");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&[0; 16]);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn animated_file_passes_through_verbatim() {
        let file = sample_animated_file();
        let out = mux_to_vec(CodecId::WebpAnim, &[Packet::from_slice(&file)]).unwrap();
        assert_eq!(out, file);
        // A second animated packet is rejected.
        let packets = [Packet::from_slice(&file), Packet::from_slice(&file)];
        assert!(mux_to_vec(CodecId::WebpAnim, &packets).is_err());
    }

    #[test]
    fn still_image_still_muxes_through_the_animated_capable_muxer() {
        let packet = Packet::from_slice(&[0x2f, 1, 2]);
        let out = mux_to_vec(CodecId::Webp, &[packet]).unwrap();
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WEBP");
        assert_eq!(&out[12..16], b"VP8L");
    }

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
