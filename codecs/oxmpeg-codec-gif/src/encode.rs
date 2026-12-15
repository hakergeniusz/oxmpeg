//! GIF encoder (FFmpeg `libavcodec/gif.c`), simplified for M1.
//!
//! Input is `Pal8` frames whose second plane carries the 256-entry
//! palette as little-endian `0xAARRGGBB` words (FFmpeg's pal8
//! layout). Each frame becomes one packet mirroring FFmpeg's GIF
//! encoder packets: the first packet starts with the `GIF89a`
//! header (global color table when the `global_palette` option is
//! on, which is the FFmpeg default), later packets start with a
//! Graphic Control Extension. The image data uses the literal-only
//! LZW writer in [`crate::lzw`] with a minimum code size of 8 and a
//! full 256-entry local color table whenever the frame palette
//! differs from the global one.
//!
//! Deliberate M1 simplifications versus FFmpeg's encoder: no
//! translucent/opaque cropping or offsetting, no transparency
//! differencing against the previous frame, and no palette
//! shrinking/remapping. All frames are written full-size with
//! disposal method 1 (leave in place); transparent pixels keep
//! their usual "do not draw" meaning, so the decoded result is
//! identical, only less compact.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use tracing::trace;

use crate::lzw::encode_gif_lzw;

/// FFmpeg encoder's default background/transparency placeholder
/// index when the palette has no transparent entry.
const DEFAULT_TRANSPARENCY_INDEX: u8 = 0x1f;

/// Index of the palette entry with the smallest alpha below 128,
/// or -1 (FFmpeg `get_palette_transparency_index`).
fn palette_transparency_index(palette: &[u32; 256]) -> i32 {
    let mut best: i32 = -1;
    let mut smallest_alpha = 0xffu32;
    for (i, &v) in palette.iter().enumerate() {
        let a = v >> 24;
        if a < smallest_alpha {
            smallest_alpha = a;
            best = i as i32;
        }
    }
    if smallest_alpha < 128 { best } else { -1 }
}

fn frame_delay_cs(frame: &Frame) -> u16 {
    let raw = frame.duration;
    let cs = if raw > 0 && frame.time_base.num > 0 && frame.time_base.den > 0 {
        rescale_q(raw, frame.time_base, Rational::new(1, 100))
    } else if raw > 0 {
        raw
    } else {
        5 // FFmpeg encoder's placeholder; the muxer rewrites it.
    };
    cs.clamp(0, u16::MAX as i64) as u16
}

fn frame_pts_cs(frame: &Frame) -> i64 {
    if frame.time_base.num > 0 && frame.time_base.den > 0 {
        rescale_q(frame.pts, frame.time_base, Rational::new(1, 100))
    } else {
        frame.pts
    }
}

/// Read the 256-entry palette from a pal8 frame's second plane.
fn frame_palette(frame: &Frame) -> Result<[u32; 256]> {
    let FrameData::Video(video) = &frame.data else {
        return Err(Error::InvalidData);
    };
    let plane = video.planes.get(1).ok_or(Error::InvalidData)?;
    let data = plane.buffer.data();
    if data.len() < 1024 {
        return Err(Error::InvalidData.with_context("pal8 frame palette plane too small"));
    }
    let mut palette = [0u32; 256];
    for (i, slot) in palette.iter_mut().enumerate() {
        *slot = u32::from_le_bytes([
            data[i * 4],
            data[i * 4 + 1],
            data[i * 4 + 2],
            data[i * 4 + 3],
        ]);
    }
    Ok(palette)
}

/// GIF encoder state.
pub struct GifEncoder {
    width: u32,
    height: u32,
    use_global_palette: bool,
    pending: VecDeque<Packet>,
    drained: bool,
    first_frame: bool,
    global_palette: Option<[u32; 256]>,
}

impl GifEncoder {
    fn new(builder: &EncoderBuilder) -> Result<Self> {
        if builder.width > 65535 || builder.height > 65535 {
            return Err(Error::InvalidArgument
                .with_context("GIF does not support resolutions above 65535x65535"));
        }
        if builder.pixel_format != PixelFormat::None && builder.pixel_format != PixelFormat::Pal8 {
            return Err(Error::InvalidArgument.with_context("GIF encoder accepts pal8 frames only"));
        }
        let use_global_palette = builder
            .options
            .get("global_palette")
            .is_none_or(|v| v != "0");
        Ok(Self {
            width: builder.width,
            height: builder.height,
            use_global_palette,
            pending: VecDeque::new(),
            drained: false,
            first_frame: true,
            global_palette: None,
        })
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        let palette = frame_palette(frame)?;
        let FrameData::Video(video) = &frame.data else {
            return Err(Error::InvalidData);
        };
        let width = if self.width != 0 {
            self.width
        } else {
            video.width
        };
        let height = if self.height != 0 {
            self.height
        } else {
            video.height
        };
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(Error::InvalidArgument);
        }
        let plane = video.planes.first().ok_or(Error::InvalidData)?;
        let linesize = plane.linesize;
        let data = plane.buffer.data();
        let need = (height as usize).saturating_mul(linesize);
        if data.len() < need {
            // Tolerate packed planes whose linesize field is unset
            // (0) by falling back to width-as-linesize.
            if linesize != width as usize {
                return Err(Error::InvalidData.with_context("pal8 frame plane too small"));
            }
        }
        let mut indices: Vec<u8> = Vec::with_capacity(width as usize * height as usize);
        let stride = if linesize == 0 {
            width as usize
        } else {
            linesize
        };
        for y in 0..height as usize {
            let row = y * stride;
            let Some(chunk) = data.get(row..row + width as usize) else {
                return Err(Error::InvalidData.with_context("pal8 frame plane too small"));
            };
            indices.extend_from_slice(chunk);
        }

        let trans = palette_transparency_index(&palette);
        let write_global = self.first_frame && self.use_global_palette;
        let palette_changed = match self.global_palette {
            None => true,
            Some(g) => g != palette,
        };
        // Effective rule: local table when the frame palette is not
        // already available from the global table just written.
        let write_local = if write_global {
            false
        } else if self.use_global_palette {
            palette_changed
        } else {
            true
        };
        if self.first_frame && self.global_palette.is_none() {
            self.global_palette = Some(palette);
        }

        let delay = frame_delay_cs(frame);
        let mut out: Vec<u8> = Vec::new();
        if self.first_frame {
            out.extend_from_slice(b"GIF89a");
            out.extend_from_slice(&(width as u16).to_le_bytes());
            out.extend_from_slice(&(height as u16).to_le_bytes());
            out.push(if self.use_global_palette {
                0x80 | 0x70 | 7
            } else {
                0x70
            });
            out.push(if trans >= 0 {
                trans as u8
            } else {
                DEFAULT_TRANSPARENCY_INDEX
            });
            out.push(0); // aspect byte
            if self.use_global_palette {
                for &v in &palette {
                    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
                }
            }
        }
        // Graphic Control Extension: disposal 1 (leave in place).
        out.extend_from_slice(&[0x21, 0xf9, 4]);
        out.push((1 << 2) | u8::from(trans >= 0));
        out.extend_from_slice(&delay.to_le_bytes());
        out.push(if trans >= 0 {
            trans as u8
        } else {
            DEFAULT_TRANSPARENCY_INDEX
        });
        out.push(0);
        // Image descriptor.
        out.push(0x2c);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(width as u16).to_le_bytes());
        out.extend_from_slice(&(height as u16).to_le_bytes());
        if write_local {
            out.push(0x80 | 7); // local table, 256 entries
            for &v in &palette {
                out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
            }
        } else {
            out.push(0);
        }
        out.extend_from_slice(&encode_gif_lzw(&indices, 8));

        trace!(width, height, delay, "encoded GIF frame");
        self.first_frame = false;
        let mut pkt = Packet::from_slice(&out);
        pkt.pts = frame_pts_cs(frame);
        pkt.dts = pkt.pts;
        pkt.duration = delay as i64;
        if pkt.pts == oxmpeg_core::timestamp::NOPTS_VALUE {
            pkt.pts = 0;
            pkt.dts = 0;
        }
        pkt.flags |= PacketFlags::KEY;
        Ok(pkt)
    }
}

impl Encoder for GifEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(f) => {
                let pkt = self.encode_frame(f)?;
                self.pending.push_back(pkt);
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.drained = false;
        self.first_frame = true;
        self.global_palette = None;
    }
}

struct GifEncoderFactory;

impl EncoderFactory for GifEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Gif,
            name: "gif",
            long_name: "GIF (Graphics Interchange Format)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Pal8],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        let _ = CodecParameters::new(CodecId::Gif, MediaType::Video);
        Ok(Box::new(GifEncoder::new(&builder)?))
    }
}

inventory::submit!(&GifEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod encode_tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;
    use oxmpeg_core::rational::Rational as Q;

    fn pal8_frame(w: u32, h: u32, indices: &[u8], palette: [u32; 256]) -> Frame {
        let mut frames = Frame::new_video(w, h, PixelFormat::Pal8);
        let mut pal_bytes = Vec::with_capacity(1024);
        for v in palette {
            pal_bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let FrameData::Video(v) = &mut frames.data {
            v.planes.push(FramePlane {
                buffer: Buffer::from_slice(indices),
                offset: 0,
                linesize: w as usize,
            });
            v.planes.push(FramePlane {
                buffer: Buffer::from_slice(&pal_bytes),
                offset: 0,
                linesize: 1024,
            });
        }
        frames.duration = 10;
        frames.time_base = Q::new(1, 100);
        frames
    }

    fn encode_one(frame: &Frame) -> Packet {
        let mut b = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
        b.width = frame.video().unwrap().width;
        b.height = frame.video().unwrap().height;
        b.pixel_format = PixelFormat::Pal8;
        let mut enc = GifEncoder::new(&b).unwrap();
        enc.send_frame(Some(frame)).unwrap();
        enc.receive_packet().unwrap()
    }

    #[test]
    fn first_packet_has_header_and_lzw_round_trips() {
        let mut palette = [0u32; 256];
        palette[0] = 0xff00_0000; // transparent-ish placeholder entry 0 = black opaque? use red below
        palette[0] = 0xffff_0000;
        palette[1] = 0xff00_ff00;
        let frame = pal8_frame(2, 2, &[0, 1, 1, 0], palette);
        let pkt = encode_one(&frame);
        let data = pkt.data.data();
        assert!(data.starts_with(b"GIF89a"));
        // Our decoder must read it back.
        let mut dec = crate::GifDecoder::new(&CodecParameters::new(CodecId::Gif, MediaType::Video));
        use oxmpeg_codec::decoder::Decoder as _;
        dec.send_packet(Some(&pkt)).unwrap();
        let out = dec.receive_frame().unwrap();
        let bytes = out.video().unwrap().planes[0].buffer.data().to_vec();
        assert_eq!(&bytes[0..4], &[0, 0, 255, 255]); // red BGRA
        assert_eq!(&bytes[4..8], &[0, 255, 0, 255]); // green BGRA
    }

    #[test]
    fn rejects_non_pal8_pixel_format() {
        let mut b = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
        b.pixel_format = PixelFormat::Bgra;
        assert!(GifEncoder::new(&b).is_err());
    }
}
