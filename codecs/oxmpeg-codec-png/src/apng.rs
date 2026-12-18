// APNG decoder: stateful frame compositing on top of the PNG still decoder.
//
// Translated from the APNG half of FFmpeg's libavcodec/pngdec.c
// (decode_frame_apng, decode_fctl_chunk, handle_p_frame_apng,
// apng_reset_background) plus the packet layout produced by
// libavformat/apngdec.c: extradata holds every chunk up to the first
// fcTL, and each packet is one fcTL followed by the frame's IDAT/fdAT
// chunks. The frame's image data is a complete zlib stream that is
// decoded by the still-image PNG decoder as a cur_w x cur_h image, then
// placed at (x_offset, y_offset) on the canvas with the APNG dispose and
// blend operations.
//
// Semantics replicated from FFmpeg:
// - The canvas keeps the state left by the previous frame's dispose
//   operation: NONE keeps the composed frame, BACKGROUND clears the frame
//   rectangle to transparent black, PREVIOUS restores the canvas from
//   before the frame.
// - APNG_BLEND_OP_OVER alpha-blends the frame over the canvas (RGBA and
//   YA8 only); APNG_BLEND_OP_SOURCE overwrites it. OVER degrades to SOURCE
//   for the opaque non-alpha formats, exactly as FFmpeg does.
// - The first frame must cover the canvas; a PREVIOUS dispose on it is
//   treated as BACKGROUND because there is nothing to restore.
// - Palette APNGs decode to RGBA (FFmpeg's APNG branch), not PAL8.
//
// Known gaps: interlaced frames smaller than the canvas are rejected
// (APNG frames are not supposed to be interlaced); blending in the 16-bit
// alpha formats is not implemented, matching FFmpeg's PATCHWELCOME.
// 1-bit gray APNGs are decoded as gray8 where FFmpeg reports them as
// unsupported.
//
// LGPL-2.1-or-later, same as FFmpeg.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace, Frame, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use tracing::debug;

use crate::{COLOR_GRAY, COLOR_PALETTE, Ihdr, PNG_SIGNATURE, decode_png, invalid, write_chunk};

/// APNG dispose operations (apng.h: APNG_DISPOSE_OP_*).
const DISPOSE_OP_BACKGROUND: u8 = 1;
const DISPOSE_OP_PREVIOUS: u8 = 2;

/// APNG blend operations (apng.h: APNG_BLEND_OP_*).
const BLEND_OP_SOURCE: u8 = 0;
const BLEND_OP_OVER: u8 = 1;

const FCTL_LEN: usize = 26;

/// Header chunks shared by every frame of an APNG.
#[derive(Debug, Clone)]
struct ApngHeader {
    ihdr: Ihdr,
    palette: Vec<u8>,
    trns: Vec<u8>,
    gamma: Option<u32>,
}

impl ApngHeader {
    fn has_trns(&self) -> bool {
        !self.trns.is_empty()
    }
}

fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// Walk a chunk stream without a PNG signature and call `f` for each chunk.
fn split_chunks(data: &[u8], mut f: impl FnMut([u8; 4], &[u8]) -> Result<()>) -> Result<()> {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let len = be32(data, pos) as usize;
        let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let start = pos + 8;
        let end = start
            .checked_add(len)
            .ok_or_else(|| invalid("chunk too long"))?;
        if end + 4 > data.len() {
            return Err(invalid("truncated chunk"));
        }
        f(kind, &data[start..end])?;
        pos = end + 4;
    }
    Ok(())
}

/// APNG output pixel format, mirroring FFmpeg's APNG branches in
/// decode_idat_chunk and the tRNS promotion that follows it.
fn apng_output_format(ihdr: &Ihdr, has_trns: bool) -> PixelFormat {
    match (ihdr.color_type, ihdr.bit_depth) {
        (COLOR_PALETTE, _) => PixelFormat::Rgba,
        // FFmpeg reports 1-bit gray APNG as unsupported; expand to gray8
        // instead of failing so all PNG bit depths decode.
        (COLOR_GRAY, 1) => PixelFormat::Gray8,
        (COLOR_GRAY, 2..=8) => {
            if has_trns {
                PixelFormat::Ya8
            } else {
                PixelFormat::Gray8
            }
        }
        (COLOR_GRAY, 16) => {
            if has_trns {
                PixelFormat::Ya16be
            } else {
                PixelFormat::Gray16be
            }
        }
        (2, 8) => {
            if has_trns {
                PixelFormat::Rgba
            } else {
                PixelFormat::Rgb24
            }
        }
        (2, 16) => {
            if has_trns {
                PixelFormat::Rgba64be
            } else {
                PixelFormat::Rgb48be
            }
        }
        (4, 8) => PixelFormat::Ya8,
        (4, 16) => PixelFormat::Ya16be,
        (6, 8) => PixelFormat::Rgba,
        (6, 16) => PixelFormat::Rgba64be,
        _ => PixelFormat::None,
    }
}

fn bytes_per_pixel(format: PixelFormat) -> Option<usize> {
    match format {
        PixelFormat::Gray8 => Some(1),
        PixelFormat::Ya8 | PixelFormat::Gray16be => Some(2),
        PixelFormat::Rgb24 => Some(3),
        PixelFormat::Rgba | PixelFormat::Ya16be => Some(4),
        PixelFormat::Rgb48be => Some(6),
        PixelFormat::Rgba64be => Some(8),
        _ => None,
    }
}

/// Bytes in one decoded row, including the packed formats the still
/// decoder produces for palette and 1-bit gray images.
fn row_bytes(format: PixelFormat, width: u32) -> Option<usize> {
    match format {
        PixelFormat::MonoBlack => Some((width as usize).div_ceil(8)),
        PixelFormat::Pal8 => Some(width as usize),
        other => bytes_per_pixel(other).map(|bpp| bpp * width as usize),
    }
}

/// One parsed fcTL chunk.
#[derive(Debug, Clone, Copy)]
struct Fctl {
    sequence: u32,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    dispose: u8,
    blend: u8,
}

fn parse_fctl(payload: &[u8]) -> Result<Fctl> {
    if payload.len() != FCTL_LEN {
        return Err(invalid("fcTL length is not 26"));
    }
    Ok(Fctl {
        sequence: be32(payload, 0),
        width: be32(payload, 4),
        height: be32(payload, 8),
        x: be32(payload, 12),
        y: be32(payload, 16),
        dispose: payload[24],
        blend: payload[25],
    })
}

/// APNG decoder: decodes one fcTL-led packet into one composited frame.
pub struct ApngDecoder {
    params: CodecParameters,
    header: ApngHeader,
    canvas_width: u32,
    canvas_height: u32,
    format: PixelFormat,
    bpp: usize,
    canvas: Option<Vec<u8>>,
    pending: VecDeque<Frame>,
    drained: bool,
    descriptor: CodecDescriptor,
}

impl ApngDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        let mut ihdr: Option<Ihdr> = None;
        let mut palette = Vec::new();
        let mut trns = Vec::new();
        let mut gamma = None;
        // FFmpeg's apng demuxer extradata starts at the IHDR chunk, but
        // accept a full PNG signature prefix from other sources too.
        let extradata = params
            .extradata
            .strip_prefix(&PNG_SIGNATURE[..])
            .unwrap_or(&params.extradata);
        split_chunks(extradata, |kind, payload| {
            match &kind {
                b"IHDR" => {
                    if ihdr.is_some() {
                        return Err(invalid("duplicate IHDR"));
                    }
                    if payload.len() != 13 {
                        return Err(invalid("IHDR length is not 13"));
                    }
                    let width = be32(payload, 0);
                    let height = be32(payload, 4);
                    if width == 0 || height == 0 {
                        return Err(invalid("zero width or height"));
                    }
                    ihdr = Some(Ihdr {
                        width,
                        height,
                        bit_depth: u32::from(payload[8]),
                        color_type: payload[9],
                        interlace: payload[12],
                    });
                }
                b"PLTE" => palette = payload.to_vec(),
                b"tRNS" => trns = payload.to_vec(),
                b"gAMA" if payload.len() == 4 => gamma = Some(be32(payload, 0)),
                _ => {}
            }
            Ok(())
        })?;
        let ihdr = ihdr.ok_or_else(|| invalid("missing IHDR in APNG extradata"))?;
        let header = ApngHeader {
            ihdr,
            palette,
            trns,
            gamma,
        };
        let format = apng_output_format(&header.ihdr, header.has_trns());
        let bpp = bytes_per_pixel(format).ok_or_else(|| {
            invalid(&format!(
                "unsupported APNG pixel format {format:?} (bit depth {} color type {})",
                header.ihdr.bit_depth, header.ihdr.color_type
            ))
        })?;
        Ok(Self {
            canvas_width: header.ihdr.width,
            canvas_height: header.ihdr.height,
            params,
            header,
            format,
            bpp,
            canvas: None,
            pending: VecDeque::new(),
            drained: false,
            descriptor: CodecDescriptor {
                id: CodecId::Apng,
                media_type: MediaType::Video,
                name: "apng",
                long_name: "APNG (Animated Portable Network Graphics) image",
                properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
                profiles: &[],
            },
        })
    }

    fn time_base(&self) -> Rational {
        if self.params.time_base.num != 0 {
            self.params.time_base
        } else {
            Rational::new(1, 100_000)
        }
    }

    /// Rebuild a complete PNG file for one frame image so the still decoder
    /// can decode it: the shared IHDR fields, the frame's own dimensions,
    /// the global palette/tRNS/gAMA and the frame's zlib stream.
    fn build_frame_png(&self, width: u32, height: u32, idat: &[u8]) -> Result<Vec<u8>> {
        if self.header.ihdr.interlace != 0
            && (width != self.canvas_width || height != self.canvas_height)
        {
            return Err(Error::PatchwelcomeNotImplemented
                .with_context("apng: interlaced sub-frames are not supported"));
        }
        let mut out = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(self.header.ihdr.bit_depth as u8);
        ihdr.push(self.header.ihdr.color_type);
        ihdr.extend_from_slice(&[0, 0, self.header.ihdr.interlace]);
        write_chunk(&mut out, b"IHDR", &ihdr);
        if !self.header.palette.is_empty() {
            write_chunk(&mut out, b"PLTE", &self.header.palette);
        }
        if !self.header.trns.is_empty() {
            write_chunk(&mut out, b"tRNS", &self.header.trns);
        }
        if let Some(gamma) = self.header.gamma {
            write_chunk(&mut out, b"gAMA", &gamma.to_be_bytes());
        }
        write_chunk(&mut out, b"IDAT", idat);
        write_chunk(&mut out, b"IEND", &[]);
        Ok(out)
    }

    /// Decode one frame image into canvas-format pixels (tightly packed).
    fn decode_sub(&self, fctl: &Fctl, idat: &[u8]) -> Result<Vec<u8>> {
        let png = self.build_frame_png(fctl.width, fctl.height, idat)?;
        let frame = decode_png(&png)?;
        let video = frame.video().ok_or(Error::Bug)?;
        let plane = video.planes.first().ok_or(Error::Bug)?;
        let row_size = row_bytes(video.format, fctl.width)
            .ok_or_else(|| invalid("unknown decoded APNG frame format"))?;
        let mut tight = Vec::with_capacity(row_size * fctl.height as usize);
        let data = plane.buffer.data();
        for row in 0..fctl.height as usize {
            let start = plane.offset + row * plane.linesize;
            let end = start + row_size;
            tight.extend_from_slice(
                data.get(start..end)
                    .ok_or_else(|| invalid("frame plane too small"))?,
            );
        }
        match (video.format, self.format) {
            (a, b) if a == b => Ok(tight),
            (PixelFormat::Pal8, PixelFormat::Rgba) => expand_palette(video, &tight),
            (PixelFormat::MonoBlack, PixelFormat::Gray8) => Ok(unpack_monobit(&tight, fctl.width)),
            (a, b) => Err(invalid(&format!(
                "cannot map decoded {a:?} APNG frame to {b:?}"
            ))),
        }
    }

    /// Composite one decoded frame onto the canvas and return the output
    /// pixels plus the canvas state for the next frame.
    fn compose(&self, fctl: &Fctl, pixels: &[u8]) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        let width = self.canvas_width as usize;
        let height = self.canvas_height as usize;
        let stride = width * self.bpp;
        let mut out = match &self.canvas {
            Some(canvas) => canvas.clone(),
            None => vec![0u8; stride * height],
        };

        let mut blend = fctl.blend;
        if blend == BLEND_OP_OVER
            && !self.header.has_trns()
            && matches!(
                self.format,
                PixelFormat::Rgb24
                    | PixelFormat::Rgb48be
                    | PixelFormat::Gray8
                    | PixelFormat::Gray16be
            )
        {
            blend = BLEND_OP_SOURCE;
        }
        if blend == BLEND_OP_OVER && !matches!(self.format, PixelFormat::Rgba | PixelFormat::Ya8) {
            return Err(Error::PatchwelcomeNotImplemented.with_context(format!(
                "apng: blending with pixel format {:?} is not supported",
                self.format
            )));
        }

        let (x, y) = (fctl.x as usize, fctl.y as usize);
        let (fw, fh) = (fctl.width as usize, fctl.height as usize);
        let sub_stride = fw * self.bpp;
        for row in 0..fh {
            let dst_start = (y + row) * stride + x * self.bpp;
            let dst = &mut out[dst_start..dst_start + sub_stride];
            let src = &pixels[row * sub_stride..(row + 1) * sub_stride];
            if blend == BLEND_OP_OVER && self.canvas.is_some() {
                // FFmpeg's foreground is the new frame, the background is
                // the previous canvas; blend_pixel writes in place, so swap
                // the two through a small stack buffer.
                let mut fg = [0u8; 8];
                for (canvas_px, src_px) in dst
                    .chunks_exact_mut(self.bpp)
                    .zip(src.chunks_exact(self.bpp))
                {
                    fg[..self.bpp].copy_from_slice(src_px);
                    blend_pixel(&mut fg[..self.bpp], canvas_px);
                    canvas_px.copy_from_slice(&fg[..self.bpp]);
                }
            } else {
                dst.copy_from_slice(src);
            }
        }

        let next_canvas = match fctl.dispose {
            DISPOSE_OP_PREVIOUS => self.canvas.clone(),
            DISPOSE_OP_BACKGROUND => {
                let mut canvas = out.clone();
                for row in 0..fh {
                    let start = (y + row) * stride + x * self.bpp;
                    canvas[start..start + sub_stride].fill(0);
                }
                Some(canvas)
            }
            _ => Some(out.clone()),
        };
        Ok((out, next_canvas))
    }

    fn decode_packet(&mut self, packet: &Packet) -> Result<Frame> {
        let data = packet.data.data();
        let mut fctl: Option<Fctl> = None;
        let mut idat: Vec<u8> = Vec::new();
        let mut saw_data = false;
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let len = be32(data, pos) as usize;
            let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
            let start = pos + 8;
            let end = start.saturating_add(len);
            if end + 4 > data.len() {
                return Err(invalid("truncated chunk in APNG packet"));
            }
            let payload = &data[start..end];
            match &kind {
                b"fcTL" => {
                    if fctl.is_some() || saw_data {
                        return Err(invalid("fcTL after image data"));
                    }
                    fctl = Some(parse_fctl(payload)?);
                }
                b"IDAT" => {
                    // The default image is not part of the animation.
                    if fctl.is_none() {
                        pos = end + 4;
                        continue;
                    }
                    idat.extend_from_slice(payload);
                    saw_data = true;
                }
                b"fdAT" => {
                    if fctl.is_none() || payload.len() < 4 {
                        return Err(invalid("fdAT without fcTL"));
                    }
                    idat.extend_from_slice(&payload[4..]);
                    saw_data = true;
                }
                b"PLTE" if !saw_data => self.header.palette = payload.to_vec(),
                b"tRNS" if !saw_data => self.header.trns = payload.to_vec(),
                b"gAMA" if !saw_data && payload.len() == 4 => {
                    self.header.gamma = Some(be32(payload, 0));
                }
                b"IEND" => break,
                _ => {}
            }
            pos = end + 4;
        }
        let fctl = fctl.ok_or_else(|| invalid("APNG packet without fcTL"))?;
        if !saw_data {
            return Err(invalid("APNG frame without image data"));
        }
        // A tRNS chunk may legally sit after the first fcTL but before IDAT:
        // like FFmpeg, which decides the pixel format at the first IDAT,
        // re-derive it until a frame has been decoded.
        if self.canvas.is_none() {
            let format = apng_output_format(&self.header.ihdr, self.header.has_trns());
            if format != self.format {
                self.bpp = bytes_per_pixel(format)
                    .ok_or_else(|| invalid(&format!("unsupported APNG pixel format {format:?}")))?;
                self.format = format;
            }
        }

        let (cw, ch, x, y) = (fctl.width, fctl.height, fctl.x, fctl.y);
        if cw == 0 || ch == 0 || x >= self.canvas_width || cw > self.canvas_width - x {
            return Err(invalid("APNG frame outside the canvas"));
        }
        if y >= self.canvas_height || ch > self.canvas_height - y {
            return Err(invalid("APNG frame outside the canvas"));
        }
        if fctl.sequence == 0
            && (cw != self.canvas_width || ch != self.canvas_height || x != 0 || y != 0)
        {
            return Err(invalid("first APNG frame is not the full canvas"));
        }
        if fctl.blend != BLEND_OP_SOURCE && fctl.blend != BLEND_OP_OVER {
            return Err(invalid("invalid APNG blend_op"));
        }
        let mut fctl = fctl;
        if (fctl.sequence == 0 || self.canvas.is_none()) && fctl.dispose == DISPOSE_OP_PREVIOUS {
            // Nothing to restore for the first frame: treat as BACKGROUND.
            fctl.dispose = DISPOSE_OP_BACKGROUND;
        }

        let pixels = self.decode_sub(&fctl, &idat)?;
        let (out, next_canvas) = self.compose(&fctl, &pixels)?;
        self.canvas = next_canvas;

        let mut frame = Frame::new_video(self.canvas_width, self.canvas_height, self.format);
        {
            let video = frame.video_mut().ok_or(Error::Bug)?;
            video.color_space = ColorSpace::Rgb;
            video.color_range = ColorRange::Jpeg;
            video.picture_type = PictureType::I;
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&out),
                offset: 0,
                linesize: self.canvas_width as usize * self.bpp,
            });
        }
        frame.pts = packet.pts;
        frame.pkt_dts = packet.dts;
        frame.best_effort_timestamp = packet.pts;
        frame.duration = packet.duration;
        frame.time_base = self.time_base();
        frame.flags |= FrameFlags::KEY;
        if let Some(gamma) = self.header.gamma {
            frame.metadata.set(
                "gamma",
                format!("{}.{:05}", gamma / 100_000, gamma % 100_000),
            );
        }
        debug!(
            width = self.canvas_width,
            height = self.canvas_height,
            ?self.format,
            "apng: decoded frame"
        );
        Ok(frame)
    }
}

/// Expand a pal8 plane (plane 1 holds 0xAARRGGBB little-endian words) to RGBA.
fn expand_palette(video: &oxmpeg_core::frame::VideoFrameData, indices: &[u8]) -> Result<Vec<u8>> {
    let palette = video
        .planes
        .get(1)
        .ok_or_else(|| invalid("palette APNG frame without palette plane"))?;
    let pal = palette.buffer.data();
    let mut out = Vec::with_capacity(indices.len() * 4);
    for &idx in indices {
        let at = palette.offset + usize::from(idx) * 4;
        let word = u32::from_le_bytes(
            pal.get(at..at + 4)
                .ok_or_else(|| invalid("palette plane too small"))?
                .try_into()
                .map_err(|_| Error::Bug)?,
        );
        out.extend_from_slice(&[
            (word >> 16) as u8,
            (word >> 8) as u8,
            word as u8,
            (word >> 24) as u8,
        ]);
    }
    Ok(out)
}

/// Expand packed monobit rows to one byte per pixel (set bit = 255).
fn unpack_monobit(packed: &[u8], width: u32) -> Vec<u8> {
    let row_bytes = (width as usize).div_ceil(8);
    let rows = packed.len().checked_div(row_bytes).unwrap_or(0);
    let mut out = Vec::with_capacity(width as usize * rows);
    for row in 0..rows {
        let bytes = &packed[row * row_bytes..(row + 1) * row_bytes];
        for x in 0..width as usize {
            let bit = bytes[x >> 3] & (0x80 >> (x & 7));
            out.push(if bit != 0 { 255 } else { 0 });
        }
    }
    out
}

/// FFmpeg's FAST_DIV255: divide by 255, rounding to nearest.
fn fast_div255(x: u32) -> u8 {
    (((x + 128) * 257) >> 16) as u8
}

/// Alpha-blend one foreground pixel over a background pixel in place,
/// with the alpha byte last (RGBA: bpp 4, YA8: bpp 2). Translated from
/// handle_p_frame_apng's blending loop.
fn blend_pixel(fg: &mut [u8], bg: &[u8]) {
    let bpp = fg.len();
    let fg_alpha = fg[bpp - 1];
    if fg_alpha == 255 {
        return;
    }
    let bg_alpha = bg[bpp - 1];
    if fg_alpha == 0 {
        fg.copy_from_slice(bg);
        return;
    }
    let out_alpha = u32::from(fg_alpha)
        + u32::from(fast_div255(u32::from(255 - fg_alpha) * u32::from(bg_alpha)));
    for b in 0..bpp - 1 {
        fg[b] = if out_alpha == 0 {
            0
        } else if bg_alpha == 255 {
            fast_div255(
                u32::from(fg_alpha) * u32::from(fg[b])
                    + u32::from(255 - fg_alpha) * u32::from(bg[b]),
            )
        } else {
            ((255 * u32::from(fg_alpha) * u32::from(fg[b])
                + u32::from(255 - fg_alpha) * u32::from(bg_alpha) * u32::from(bg[b]))
                / (255 * out_alpha)) as u8
        };
    }
    fg[bpp - 1] = out_alpha as u8;
}

impl Decoder for ApngDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let frame = self.decode_packet(pkt)?;
                self.pending.push_back(frame);
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.pop_front() {
            Ok(frame)
        } else if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.canvas = None;
        self.drained = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

struct ApngDecoderFactory;

impl DecoderFactory for ApngDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Apng,
            name: "apng",
            long_name: "APNG (Animated Portable Network Graphics) image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(ApngDecoder::new(params)?))
    }
}

inventory::submit!(&ApngDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FilterChoice, encode_png};
    use oxmpeg_core::frame::Frame;
    use oxmpeg_core::packet::PacketFlags;

    const PREVIOUS: u8 = DISPOSE_OP_PREVIOUS;
    const BACKGROUND: u8 = DISPOSE_OP_BACKGROUND;
    const NONE: u8 = 0;
    const SOURCE: u8 = BLEND_OP_SOURCE;
    const OVER: u8 = BLEND_OP_OVER;

    fn rgba_frame(w: u32, h: u32, pixels: &[u8]) -> Frame {
        let mut f = Frame::new_video(w, h, PixelFormat::Rgba);
        f.video_mut().unwrap().planes.push(FramePlane {
            buffer: Buffer::from_slice(pixels),
            offset: 0,
            linesize: w as usize * 4,
        });
        f
    }

    fn pal8_frame(w: u32, h: u32, indices: &[u8], palette: &[u8; 1024]) -> Frame {
        let mut f = Frame::new_video(w, h, PixelFormat::Pal8);
        let v = f.video_mut().unwrap();
        v.planes.push(FramePlane {
            buffer: Buffer::from_slice(indices),
            offset: 0,
            linesize: w as usize,
        });
        v.planes.push(FramePlane {
            buffer: Buffer::from_slice(palette),
            offset: 0,
            linesize: 1024,
        });
        f
    }

    fn chunk_payload(png: &[u8], kind: &[u8; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut pos = PNG_SIGNATURE.len();
        while pos + 8 <= png.len() {
            let len =
                u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
            if &png[pos + 4..pos + 8] == kind {
                out.extend_from_slice(&png[pos + 8..pos + 8 + len]);
            }
            pos += 12 + len;
        }
        out
    }

    fn rgba_idat(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
        let png = encode_png(&rgba_frame(w, h, pixels), 6, FilterChoice::Heuristic).unwrap();
        chunk_payload(&png, b"IDAT")
    }

    fn ihdr_bytes(w: u32, h: u32, depth: u8, color: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[depth, color, 0, 0, 0]);
        v
    }

    struct AFrame {
        w: u32,
        h: u32,
        x: u32,
        y: u32,
        delay_num: u16,
        delay_den: u16,
        dispose: u8,
        blend: u8,
        data: Vec<u8>,
    }

    fn frame(w: u32, h: u32, x: u32, y: u32, dispose: u8, blend: u8, data: Vec<u8>) -> AFrame {
        AFrame {
            w,
            h,
            x,
            y,
            delay_num: 1,
            delay_den: 10,
            dispose,
            blend,
            data,
        }
    }

    /// Assemble an APNG. The shared header chunks (ihdr, plte, trns) come
    /// first; the first frame carries IDAT, later frames fdAT.
    fn build_apng(ihdr: &[u8], plte: &[u8], trns: &[u8], frames: &[AFrame]) -> Vec<u8> {
        let mut out = PNG_SIGNATURE.to_vec();
        write_chunk(&mut out, b"IHDR", ihdr);
        let mut actl = Vec::new();
        actl.extend_from_slice(&(frames.len() as u32).to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        write_chunk(&mut out, b"acTL", &actl);
        if !plte.is_empty() {
            write_chunk(&mut out, b"PLTE", plte);
        }
        if !trns.is_empty() {
            write_chunk(&mut out, b"tRNS", trns);
        }
        let mut seq = 0u32;
        for (i, f) in frames.iter().enumerate() {
            let mut fctl = Vec::new();
            fctl.extend_from_slice(&seq.to_be_bytes());
            seq += 1;
            fctl.extend_from_slice(&f.w.to_be_bytes());
            fctl.extend_from_slice(&f.h.to_be_bytes());
            fctl.extend_from_slice(&f.x.to_be_bytes());
            fctl.extend_from_slice(&f.y.to_be_bytes());
            fctl.extend_from_slice(&f.delay_num.to_be_bytes());
            fctl.extend_from_slice(&f.delay_den.to_be_bytes());
            fctl.push(f.dispose);
            fctl.push(f.blend);
            write_chunk(&mut out, b"fcTL", &fctl);
            if i == 0 {
                write_chunk(&mut out, b"IDAT", &f.data);
            } else {
                let mut fdat = Vec::new();
                fdat.extend_from_slice(&seq.to_be_bytes());
                seq += 1;
                fdat.extend_from_slice(&f.data);
                write_chunk(&mut out, b"fdAT", &fdat);
            }
        }
        write_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Split an APNG into extradata and per-frame packets exactly like the
    /// png demuxer: header chunks up to the first fcTL, then
    /// fcTL..next-fcTL/IEND slices.
    fn split(bytes: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut fctl = Vec::new();
        let mut iend = bytes.len();
        let mut pos = PNG_SIGNATURE.len();
        while pos + 8 <= bytes.len() {
            let len =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            match &bytes[pos + 4..pos + 8] {
                b"fcTL" => fctl.push(pos),
                b"IEND" => {
                    iend = pos;
                    break;
                }
                _ => {}
            }
            pos += 12 + len;
        }
        let extradata = bytes[PNG_SIGNATURE.len()..fctl[0]].to_vec();
        let packets = fctl
            .iter()
            .enumerate()
            .map(|(i, &start)| {
                let end = fctl.get(i + 1).copied().unwrap_or(iend);
                bytes[start..end].to_vec()
            })
            .collect();
        (extradata, packets)
    }

    fn decoder_for(bytes: &[u8]) -> (ApngDecoder, Vec<Vec<u8>>) {
        let (extradata, packets) = split(bytes);
        let mut params = CodecParameters::new(CodecId::Apng, MediaType::Video);
        params.extradata = extradata;
        params.time_base = Rational::new(1, 100_000);
        (ApngDecoder::new(params).unwrap(), packets)
    }

    fn decode_all(bytes: &[u8]) -> Vec<Frame> {
        let (mut dec, packets) = decoder_for(bytes);
        let mut frames = Vec::new();
        for (i, p) in packets.iter().enumerate() {
            let mut pkt = Packet::from_slice(p);
            pkt.pts = i as i64;
            pkt.duration = 2;
            if i == 0 {
                pkt.flags |= PacketFlags::KEY;
            }
            dec.send_packet(Some(&pkt)).unwrap();
            frames.push(dec.receive_frame().unwrap());
        }
        frames
    }

    fn plane(frame: &Frame) -> Vec<u8> {
        let v = frame.video().unwrap();
        let p = &v.planes[0];
        p.buffer.data()[p.offset..p.offset + v.width as usize * v.height as usize * 4].to_vec()
    }

    #[test]
    fn full_canvas_frames_replace_the_canvas() {
        let a = vec![1u8, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
        let b = vec![
            20u8, 21, 22, 255, 23, 24, 25, 255, 26, 27, 28, 255, 29, 30, 31, 255,
        ];
        let ihdr = ihdr_bytes(2, 2, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(2, 2, 0, 0, NONE, SOURCE, rgba_idat(2, 2, &a)),
                frame(2, 2, 0, 0, NONE, SOURCE, rgba_idat(2, 2, &b)),
            ],
        );
        let frames = decode_all(&bytes);
        assert_eq!(frames.len(), 2);
        assert_eq!(plane(&frames[0]), a);
        assert_eq!(plane(&frames[1]), b);
        assert_eq!(frames[1].pts, 1);
        assert_eq!(frames[1].duration, 2);
    }

    #[test]
    fn sub_frame_source_places_the_rectangle() {
        let base: Vec<u8> = (0..4 * 3 * 4).map(|i| (i % 251) as u8).collect();
        let sub = vec![200u8, 1, 2, 255, 201, 3, 4, 255];
        let ihdr = ihdr_bytes(4, 3, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(4, 3, 0, 0, NONE, SOURCE, rgba_idat(4, 3, &base)),
                frame(2, 1, 1, 1, NONE, SOURCE, rgba_idat(2, 1, &sub)),
            ],
        );
        let frames = decode_all(&bytes);
        let mut expect = base.clone();
        // Row 1 starts at 4*4; pixels 1 and 2 are replaced.
        expect[16 + 4..16 + 12].copy_from_slice(&sub);
        assert_eq!(plane(&frames[1]), expect);
    }

    #[test]
    fn sub_frame_over_blends_alpha() {
        let base = vec![255u8, 0, 0, 255, 10, 20, 30, 255];
        let sub = vec![0u8, 255, 0, 128];
        let ihdr = ihdr_bytes(2, 1, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(2, 1, 0, 0, NONE, SOURCE, rgba_idat(2, 1, &base)),
                frame(1, 1, 0, 0, NONE, OVER, rgba_idat(1, 1, &sub)),
            ],
        );
        let frames = decode_all(&bytes);
        assert_eq!(plane(&frames[1]), vec![127u8, 128, 0, 255, 10, 20, 30, 255]);
    }

    #[test]
    fn dispose_background_clears_the_rectangle() {
        let red = vec![255u8, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255];
        let blue = vec![0u8, 0, 255, 255];
        let clear = vec![0u8, 0, 0, 0];
        let ihdr = ihdr_bytes(3, 1, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(3, 1, 0, 0, NONE, SOURCE, rgba_idat(3, 1, &red)),
                frame(1, 1, 0, 0, BACKGROUND, SOURCE, rgba_idat(1, 1, &blue)),
                frame(1, 1, 0, 0, NONE, OVER, rgba_idat(1, 1, &clear)),
            ],
        );
        let frames = decode_all(&bytes);
        // The third frame blends a fully transparent pixel over the canvas:
        // dispose BACKGROUND left it transparent black, the rest untouched.
        assert_eq!(
            plane(&frames[2]),
            vec![0u8, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255]
        );
    }

    #[test]
    fn dispose_previous_restores_the_canvas() {
        let red = vec![255u8, 0, 0, 255, 255, 0, 0, 255];
        let blue = vec![0u8, 0, 255, 255];
        let clear = vec![0u8, 0, 0, 0];
        let ihdr = ihdr_bytes(2, 1, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(2, 1, 0, 0, NONE, SOURCE, rgba_idat(2, 1, &red)),
                frame(1, 1, 0, 0, PREVIOUS, SOURCE, rgba_idat(1, 1, &blue)),
                frame(1, 1, 0, 0, NONE, OVER, rgba_idat(1, 1, &clear)),
            ],
        );
        let frames = decode_all(&bytes);
        // PREVIOUS keeps the pre-frame canvas: the third frame sees red,
        // not the blue of the second frame.
        assert_eq!(plane(&frames[2]), red);
    }

    #[test]
    fn first_frame_previous_disposes_as_background() {
        let red = vec![255u8, 0, 0, 255];
        let clear = vec![0u8, 0, 0, 0];
        let ihdr = ihdr_bytes(1, 1, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(1, 1, 0, 0, PREVIOUS, SOURCE, rgba_idat(1, 1, &red)),
                frame(1, 1, 0, 0, NONE, OVER, rgba_idat(1, 1, &clear)),
            ],
        );
        let frames = decode_all(&bytes);
        assert_eq!(plane(&frames[1]), vec![0u8, 0, 0, 0]);
    }

    #[test]
    fn palette_frames_expand_to_rgba() {
        let mut palette = [0u8; 1024];
        for i in 0..4usize {
            let word = (0xffu32 << 24)
                | ((i as u32 * 10 + 1) << 16)
                | ((i as u32 * 10 + 2) << 8)
                | (i as u32 * 10 + 3);
            palette[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let first = encode_png(
            &pal8_frame(3, 1, &[0, 1, 2], &palette),
            6,
            FilterChoice::Heuristic,
        )
        .unwrap();
        let second = encode_png(
            &pal8_frame(1, 1, &[2], &palette),
            6,
            FilterChoice::Heuristic,
        )
        .unwrap();
        let plte = chunk_payload(&first, b"PLTE");
        let ihdr = ihdr_bytes(3, 1, 8, 3);
        let bytes = build_apng(
            &ihdr,
            &plte,
            &[],
            &[
                frame(3, 1, 0, 0, NONE, SOURCE, chunk_payload(&first, b"IDAT")),
                frame(1, 1, 2, 0, NONE, SOURCE, chunk_payload(&second, b"IDAT")),
            ],
        );
        let frames = decode_all(&bytes);
        let expected = vec![1u8, 2, 3, 255, 11, 12, 13, 255, 21, 22, 23, 255];
        assert_eq!(plane(&frames[0]), expected);
        // The second frame re-places index 2 at x=2: same colour again.
        assert_eq!(plane(&frames[1]), expected);
    }

    #[test]
    fn rejects_invalid_fctl() {
        let ihdr = ihdr_bytes(2, 2, 8, 6);
        let full = rgba_idat(2, 2, &[0u8; 16]);
        let sub = rgba_idat(1, 1, &[0u8; 4]);

        // Invalid blend op.
        let bytes = build_apng(&ihdr, &[], &[], &[frame(2, 2, 0, 0, NONE, 2, full.clone())]);
        let (mut dec, packets) = decoder_for(&bytes);
        assert!(
            dec.send_packet(Some(&Packet::from_slice(&packets[0])))
                .is_err()
        );

        // Frame outside the canvas.
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(2, 2, 0, 0, NONE, SOURCE, full.clone()),
                frame(1, 1, 2, 0, NONE, SOURCE, sub.clone()),
            ],
        );
        let (mut dec, packets) = decoder_for(&bytes);
        dec.send_packet(Some(&Packet::from_slice(&packets[0])))
            .unwrap();
        assert!(
            dec.send_packet(Some(&Packet::from_slice(&packets[1])))
                .is_err()
        );

        // The first frame must cover the canvas.
        let bytes = build_apng(&ihdr, &[], &[], &[frame(1, 1, 0, 0, NONE, SOURCE, sub)]);
        let (mut dec, packets) = decoder_for(&bytes);
        assert!(
            dec.send_packet(Some(&Packet::from_slice(&packets[0])))
                .is_err()
        );
    }

    #[test]
    fn registry_opens_apng_decoder() {
        use oxmpeg_codec::registry::find_decoder;
        let factory = find_decoder(CodecId::Apng).expect("apng decoder registered");
        assert_eq!(factory.descriptor().name, "apng");
        assert_eq!(factory.descriptor().codec_id, CodecId::Apng);
    }

    #[test]
    fn flush_restarts_the_animation() {
        let a = vec![9u8; 16];
        let ihdr = ihdr_bytes(2, 2, 8, 6);
        let bytes = build_apng(
            &ihdr,
            &[],
            &[],
            &[
                frame(2, 2, 0, 0, NONE, SOURCE, rgba_idat(2, 2, &a)),
                frame(2, 2, 0, 0, NONE, SOURCE, rgba_idat(2, 2, &a)),
            ],
        );
        let (mut dec, packets) = decoder_for(&bytes);
        dec.send_packet(Some(&Packet::from_slice(&packets[0])))
            .unwrap();
        dec.receive_frame().unwrap();
        dec.flush();
        dec.send_packet(Some(&Packet::from_slice(&packets[0])))
            .unwrap();
        assert_eq!(plane(&dec.receive_frame().unwrap()), a);
    }
}
