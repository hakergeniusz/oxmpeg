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
//! transparency differencing against the previous frame and no
//! palette shrinking/remapping. Opaque frames are written full-size
//! with disposal method 1 (leave in place): skipping FFmpeg's
//! `gif_crop_opaque` only costs bytes, because the skipped border
//! pixels equal the previous frame's canvas and disposal 1 never
//! clears. Translucent frames (a transparent palette entry that is
//! actually used) select disposal method 2 (restore to background)
//! and are cropped to the non-transparent bounding box exactly like
//! FFmpeg's `gif_crop_translucent` (offsetting is on by default):
//! with background disposal the decoder clears the previous frame's
//! rectangle before drawing the next image, so the disposal value
//! and rectangle change decoded pixels, not just the compressed
//! size.
//!
//! Packet timestamps: pts/duration are emitted in the time base
//! configured on the `EncoderBuilder` (`time_base`), rescaled from
//! the frame's own base, so a downstream muxer can convert them via
//! the stream time base like any other oxmpeg encoder. With the
//! builder default (1/1) or an unset base the centisecond values
//! are passed through unchanged, matching the GIF file format's
//! 1/100 delay units.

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

/// GCE disposal methods (`GCE_DISPOSAL_*` in FFmpeg `gif.h`).
const GCE_DISPOSAL_INPLACE: u8 = 1;
const GCE_DISPOSAL_BACKGROUND: u8 = 2;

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
    /// Time base packet pts/duration are emitted in: the builder's
    /// `time_base`, or centiseconds (1/100, the GIF delay unit) for
    /// the 1/1 builder default and invalid bases.
    out_time_base: Rational,
    /// Next synthetic pts (centiseconds) for frames fed without
    /// timestamps: the running sum of the GCE delays, so the muxer's
    /// pts-difference rewrite reproduces the intended delays.
    next_pts_cs: i64,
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
        let tb = builder.time_base;
        let out_time_base = if tb.num > 0 && tb.den > 0 && (tb.num != 1 || tb.den != 1) {
            tb
        } else {
            Rational::new(1, 100)
        };
        Ok(Self {
            width: builder.width,
            height: builder.height,
            use_global_palette,
            pending: VecDeque::new(),
            drained: false,
            first_frame: true,
            global_palette: None,
            out_time_base,
            next_pts_cs: 0,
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
        // FFmpeg `is_image_translucent`: the frame is translucent
        // when the transparent index is set and actually used by at
        // least one pixel.
        let translucent = trans >= 0 && indices.iter().any(|&i| i as i32 == trans);
        // Crop rectangle, mirroring `gif_crop_translucent` (the
        // `offsetting` gifflag is on by default): trim border rows
        // and columns that are entirely transparent. Row checks scan
        // the full width; column checks scan the already-cropped row
        // range, exactly as the C does.
        let mut x_start = 0usize;
        let mut y_start = 0usize;
        let mut img_w = width as usize;
        let mut img_h = height as usize;
        if translucent {
            let stride = width as usize;
            let t = trans;
            let mut x_end = img_w - 1;
            let mut y_end = img_h - 1;
            while y_start < y_end {
                if (0..img_w).any(|x| indices[y_start * stride + x] as i32 != t) {
                    break;
                }
                y_start += 1;
            }
            while y_end > y_start {
                if (0..img_w).any(|x| indices[y_end * stride + x] as i32 != t) {
                    break;
                }
                y_end -= 1;
            }
            img_h = y_end + 1 - y_start;
            // The C scans rows `y_start..y_end`, excluding the last
            // row of the cropped rectangle (gif_crop_translucent).
            while x_start < x_end {
                if (y_start..y_end).any(|y| indices[y * stride + x_start] as i32 != t) {
                    break;
                }
                x_start += 1;
            }
            while x_end > x_start {
                if (y_start..y_end).any(|y| indices[y * stride + x_end] as i32 != t) {
                    break;
                }
                x_end -= 1;
            }
            img_w = x_end + 1 - x_start;
        }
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
        // Graphic Control Extension: background disposal for
        // translucent images, leave in place otherwise (FFmpeg
        // `gif_image_write_image`).
        let disposal = if translucent {
            GCE_DISPOSAL_BACKGROUND
        } else {
            GCE_DISPOSAL_INPLACE
        };
        out.extend_from_slice(&[0x21, 0xf9, 4]);
        out.push((disposal << 2) | u8::from(trans >= 0));
        out.extend_from_slice(&delay.to_le_bytes());
        out.push(if trans >= 0 {
            trans as u8
        } else {
            DEFAULT_TRANSPARENCY_INDEX
        });
        out.push(0);
        // Image descriptor at the cropped rectangle.
        out.push(0x2c);
        out.extend_from_slice(&(x_start as u16).to_le_bytes());
        out.extend_from_slice(&(y_start as u16).to_le_bytes());
        out.extend_from_slice(&(img_w as u16).to_le_bytes());
        out.extend_from_slice(&(img_h as u16).to_le_bytes());
        if write_local {
            out.push(0x80 | 7); // local table, 256 entries
            for &v in &palette {
                out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
            }
        } else {
            out.push(0);
        }
        // LZW input is the cropped sub-image (full frames pass
        // through unchanged when x_start/y_start are 0).
        let mut sub = Vec::with_capacity(img_w * img_h);
        for y in y_start..y_start + img_h {
            let base = y * width as usize + x_start;
            sub.extend_from_slice(&indices[base..base + img_w]);
        }
        out.extend_from_slice(&encode_gif_lzw(&sub, 8));

        trace!(width, height, delay, "encoded GIF frame");
        self.first_frame = false;
        let mut pkt = Packet::from_slice(&out);
        // Packet timestamps follow the builder's time base; the
        // centisecond GCE delay stays inside the bitstream. With the
        // 1/1 default base the centisecond values pass through
        // unchanged (see `out_time_base`). Frames without timestamps
        // get the running GCE-delay sum so consecutive packets keep
        // monotonically increasing pts (FFmpeg's muxer rewrites the
        // delays from pts differences).
        let cs = Rational::new(1, 100);
        let pts_cs = if frame.pts == oxmpeg_core::timestamp::NOPTS_VALUE {
            self.next_pts_cs
        } else {
            frame_pts_cs(frame)
        };
        self.next_pts_cs = pts_cs + delay as i64;
        pkt.pts = rescale_q(pts_cs, cs, self.out_time_base);
        pkt.dts = pkt.pts;
        pkt.duration = rescale_q(delay as i64, cs, self.out_time_base);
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
        self.next_pts_cs = 0;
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

    fn gce_flags(pkt: &Packet, has_header: bool) -> u8 {
        // GCE flags byte: first packet = 13 header bytes + 768 global
        // palette entries, later packets start at the GCE itself.
        let off = if has_header { 13 + 768 } else { 0 };
        pkt.data.data()[off + 3]
    }

    #[test]
    fn translucent_frames_select_background_disposal() {
        // Three 1x1 frames: red, transparency, transparency. FFmpeg's
        // encoder picks background disposal for the translucent
        // frames, so the decoder clears the second frame before the
        // third is drawn (CodeRabbit #4936863367).
        let mut palette = [0u32; 256];
        palette[0] = 0xffff_0000; // opaque red
        palette[1] = 0x0000_ff00; // fully transparent entry
        let mut b = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
        b.width = 1;
        b.height = 1;
        b.pixel_format = PixelFormat::Pal8;
        let mut enc = GifEncoder::new(&b).unwrap();
        enc.send_frame(Some(&pal8_frame(1, 1, &[0], palette)))
            .unwrap();
        let p1 = enc.receive_packet().unwrap();
        enc.send_frame(Some(&pal8_frame(1, 1, &[1], palette)))
            .unwrap();
        let p2 = enc.receive_packet().unwrap();
        enc.send_frame(Some(&pal8_frame(1, 1, &[1], palette)))
            .unwrap();
        let p3 = enc.receive_packet().unwrap();
        // Opaque frame: disposal 1 + transparency flag (the palette
        // has a transparent entry). Translucent frames: disposal 2.
        assert_eq!(gce_flags(&p1, true), 0x04 | 1);
        assert_eq!(gce_flags(&p2, false), 0x08 | 1);
        assert_eq!(gce_flags(&p3, false), 0x08 | 1);

        // Decoding the three packets must clear the canvas before
        // the third frame: it shows the transparent background, not
        // the first frame's red.
        let mut dec = crate::GifDecoder::new(&CodecParameters::new(CodecId::Gif, MediaType::Video));
        use oxmpeg_codec::decoder::Decoder as _;
        dec.send_packet(Some(&p1)).unwrap();
        let f1 = dec.receive_frame().unwrap();
        dec.send_packet(Some(&p2)).unwrap();
        let f2 = dec.receive_frame().unwrap();
        dec.send_packet(Some(&p3)).unwrap();
        let f3 = dec.receive_frame().unwrap();
        let px = |f: &Frame| f.video().unwrap().planes[0].buffer.data()[0..4].to_vec();
        assert_eq!(px(&f1), [0, 0, 255, 255]); // red
        assert_eq!(px(&f2), [0, 0, 255, 255]); // red retained (disposal applies before the next draw)
        assert_eq!(px(&f3), [255, 255, 255, 0]); // cleared to transparent
    }

    #[test]
    fn translucent_image_is_cropped_to_content() {
        // 2x2 with only (1,0) drawn: the fully transparent left
        // column and bottom row are trimmed like FFmpeg's
        // gif_crop_translucent, and the image descriptor moves to
        // (1,0) 1x1.
        let mut palette = [0u32; 256];
        palette[0] = 0xffff_0000;
        palette[1] = 0x0000_ff00;
        let frame = pal8_frame(2, 2, &[1, 0, 1, 1], palette);
        let pkt = encode_one(&frame);
        let d = pkt.data.data();
        assert_eq!(gce_flags(&pkt, true), 0x08 | 1);
        let desc = &d[13 + 768 + 8..];
        assert_eq!(&desc[..10], &[0x2c, 1, 0, 0, 0, 1, 0, 1, 0, 0]);
    }

    #[test]
    fn packet_timestamps_follow_builder_time_base() {
        // With builder time base 1/1000, centisecond pts/duration are
        // rescaled (30 cs -> 300, 10 cs -> 100).
        let mut palette = [0u32; 256];
        palette[0] = 0xffff_0000;
        let mut frame = pal8_frame(1, 1, &[0], palette);
        frame.pts = 30; // centiseconds; frame time_base is 1/100
        let mut b = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
        b.width = 1;
        b.height = 1;
        b.pixel_format = PixelFormat::Pal8;
        b.time_base = Q::new(1, 1000);
        let mut enc = GifEncoder::new(&b).unwrap();
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.pts, 300);
        assert_eq!(pkt.duration, 100);
    }

    #[test]
    fn frames_without_pts_get_synthetic_running_pts() {
        // Frame pts defaults to NOPTS: packets must still carry
        // increasing pts (the GCE-delay sum) so the muxer's
        // pts-difference rewrite reproduces the delays.
        let mut palette = [0u32; 256];
        palette[0] = 0xffff_0000;
        let mut b = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
        b.width = 1;
        b.height = 1;
        b.pixel_format = PixelFormat::Pal8;
        let mut enc = GifEncoder::new(&b).unwrap();
        enc.send_frame(Some(&pal8_frame(1, 1, &[0], palette)))
            .unwrap();
        let p1 = enc.receive_packet().unwrap();
        enc.send_frame(Some(&pal8_frame(1, 1, &[0], palette)))
            .unwrap();
        let p2 = enc.receive_packet().unwrap();
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 10); // pal8_frame duration 10 cs
        assert_eq!(p2.pts, 10);
        assert_eq!(p2.duration, 10);
    }
}
