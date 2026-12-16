#![forbid(unsafe_code)]
pub mod muxer;
// WebP container demuxer for oxmpeg.
//
// A WebP file is a single still image, so this demuxer emits the whole
// file as one packet tagged with `CodecId::Webp`; the WebP decoder
// (oxmpeg-codec-webp) parses the RIFF chunks, mirroring FFmpeg's
// webp_pipe demuxer feeding the native WebP decoder. The header scan
// here only extracts canvas/image dimensions and the pixel format for
// stream parameters.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

struct WebpDemuxer {
    data: Vec<u8>,
    emitted: bool,
}

impl WebpDemuxer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            emitted: false,
        }
    }
}

fn le24(data: &[u8]) -> u32 {
    u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16)
}

/// LSB-first field reader used only for the two VP8L dimension fields.
fn vp8l_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 5 || payload[0] != 0x2F {
        return None;
    }
    let mut bits: u64 = 0;
    for (i, byte) in payload[1..5].iter().enumerate() {
        bits |= u64::from(*byte) << (i * 8);
    }
    let width = (bits & 0x3FFF) as u32 + 1;
    let height = ((bits >> 14) & 0x3FFF) as u32 + 1;
    Some((width, height))
}

/// Dimensions from a VP8 keyframe chunk payload (frame tag, magic,
/// then 14-bit width/height with scale bits).
fn vp8_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 10 || payload[0] & 1 != 0 {
        return None;
    }
    if payload[3..6] != [0x9D, 0x01, 0x2A] {
        return None;
    }
    let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
    let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
    Some((width, height))
}

struct HeaderInfo {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
}

fn scan_header(data: &[u8]) -> Result<HeaderInfo> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(Error::InvalidData.with_context("webp: missing RIFF/WEBP header"));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let limit = riff_size.saturating_add(8).min(data.len());

    let mut canvas: Option<(u32, u32)> = None;
    let mut image_dims: Option<(u32, u32)> = None;
    let mut lossless = false;
    let mut alpha_supported = false;

    let mut offset = 12usize;
    while offset + 8 <= limit {
        let chunk_type = &data[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as usize;
        let start = offset + 8;
        let end = start.saturating_add(chunk_size).min(limit);
        let payload = &data[start..end];
        match chunk_type {
            b"VP8X" if payload.len() >= 10 => {
                canvas = Some((le24(&payload[4..7]) + 1, le24(&payload[7..10]) + 1));
            }
            b"VP8 " if image_dims.is_none() => {
                image_dims = vp8_dimensions(payload);
            }
            b"VP8L" if image_dims.is_none() => {
                lossless = true;
                image_dims = vp8l_dimensions(payload);
            }
            b"VP8L" => {
                lossless = true;
            }
            b"ALPH" if !payload.is_empty() => {
                alpha_supported = payload[0] & 0x03 <= 1;
            }
            _ => {}
        }
        offset = end + (chunk_size & 1);
        if end < start + chunk_size {
            break;
        }
    }

    let (width, height) = canvas.or(image_dims).ok_or(Error::InvalidData)?;
    let pixel_format = if lossless {
        PixelFormat::Argb
    } else if alpha_supported {
        PixelFormat::Yuva420p
    } else {
        PixelFormat::Yuv420p
    };
    Ok(HeaderInfo {
        width,
        height,
        pixel_format,
    })
}

impl Demuxer for WebpDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // A still image is one packet: read the whole input up front.
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            self.data.extend_from_slice(&chunk);
        }
        let info = scan_header(&self.data)?;

        let mut params = CodecParameters::new(CodecId::Webp, MediaType::Video);
        params.width = info.width;
        params.height = info.height;
        params.pixel_format = info.pixel_format;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 25);

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        if self.emitted || self.data.is_empty() {
            return Err(Error::Eof);
        }
        self.emitted = true;
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&self.data);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        Err(Error::PatchwelcomeNotImplemented)
    }
}

struct WebpDemuxerFactory;

impl DemuxerFactory for WebpDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "webp",
            long_name: "WebP image",
            extensions: "webp",
            mime_types: "image/webp",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 12 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WebpDemuxer::new()))
    }
}

inventory::submit!(&WebpDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (kind, payload) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn vp8_dims_from_keyframe_header() {
        // tag(3) magic(3) width=64 height=48, scale bits zero.
        let payload = [0x10, 0, 0, 0x9D, 0x01, 0x2A, 64, 0, 48, 0];
        assert_eq!(vp8_dimensions(&payload), Some((64, 48)));
        // Interframe tag bit set: no dimensions.
        let mut inter = payload;
        inter[0] |= 1;
        assert_eq!(vp8_dimensions(&inter), None);
    }

    #[test]
    fn scan_header_uses_vp8x_canvas() {
        let mut vp8x = vec![0x10u8, 0, 0, 0];
        vp8x.extend_from_slice(&639u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&479u32.to_le_bytes()[..3]);
        let data = riff(&[(b"VP8X", &vp8x), (b"ALPH", &[0x01, 1, 2])]);
        let info = scan_header(&data).unwrap();
        assert_eq!((info.width, info.height), (640, 480));
        assert_eq!(info.pixel_format, PixelFormat::Yuva420p);
    }
}
