// Animated WebP decoder: ANMF frame compositing onto a full-canvas
// buffer, translated from the animated half of FFmpeg libavcodec/webp.c
// (AnimatedWebPContext, webp_anim_decode_frame and its blend helpers).
//
// Semantics replicated from FFmpeg, including its quirks:
// - The canvas starts filled with the background colour. That colour
//   comes from codec extradata (the demuxer writes the ANIM chunk's
//   BGRA there) or, for a whole-file packet, from the file's own ANIM
//   chunk; it is transparent black only when neither provides one.
// - A frame whose predecessor had the dispose flag first restores
//   its rectangle to the background colour; a keyframe packet, or a
//   no-blend frame covering the whole canvas, clears the canvas.
// - No-blend frames (flag set, or stills without alpha) overwrite
//   their rectangle; other frames alpha-blend. Lossy frames blend
//   in YUVA space, lossless frames in ARGB space, and a lossless
//   frame after lossy frames upgrades the YUVA canvas to ARGB
//   through the same CCIR YUV-to-RGB conversion FFmpeg uses.
// LGPL-2.1-or-later, same as FFmpeg.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{
    ColorRange, ColorSpace, Frame, FrameData, FrameFlags, FramePlane, PictureType,
};
use oxmpeg_core::frame_side_data::{FrameSideData, FrameSideDataType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;

use crate::container::{
    self, ANMF_FLAG_DISPOSE, ANMF_FLAG_NO_BLEND, AlphaChunk, AnmfFrame, AnmfSubChunk,
};
use crate::decoder::SubframeDecoder;
use crate::vp8l;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImgFormat {
    Yuv420p,
    Yuva420p,
    Argb,
}

fn plane_dims(format: ImgFormat, width: u32, height: u32) -> Vec<(usize, usize)> {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    match format {
        ImgFormat::Yuv420p => vec![(w, h), (cw, ch), (cw, ch)],
        ImgFormat::Yuva420p => vec![(w, h), (cw, ch), (cw, ch), (w, h)],
        ImgFormat::Argb => vec![(w * 4, h)],
    }
}

fn ceil_rshift(value: i32, shift: u32) -> i32 {
    if shift == 0 {
        value
    } else {
        (value + (1 << shift) - 1) >> shift
    }
}

fn fill_plane(
    plane: &mut [u8],
    plane_width: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    value: u8,
) {
    if plane_width == 0 {
        return;
    }
    let x_end = (x + w).min(plane_width);
    let y_end = (y + h).min(plane.len() / plane_width);
    for row in y..y_end {
        let start = row * plane_width + x;
        plane[start..row * plane_width + x_end].fill(value);
    }
}

fn fix(x: f64) -> i32 {
    (x * 1024.0 + 0.5) as i32
}

fn argb_to_yuva(argb: [u8; 4]) -> [u8; 4] {
    let r = i32::from(argb[1]);
    let g = i32::from(argb[2]);
    let b = i32::from(argb[3]);
    let y = ((fix(0.29900 * 219.0 / 255.0) * r
        + fix(0.58700 * 219.0 / 255.0) * g
        + fix(0.11400 * 219.0 / 255.0) * b
        + (512 + (16 << 10)))
        >> 10) as u8;
    let u = (((-fix(0.16874 * 224.0 / 255.0) * r - fix(0.33126 * 224.0 / 255.0) * g
        + fix(0.50000 * 224.0 / 255.0) * b
        + 512
        - 1)
        >> 10)
        + 128) as u8;
    let v = (((fix(0.50000 * 224.0 / 255.0) * r
        - fix(0.41869 * 224.0 / 255.0) * g
        - fix(0.08131 * 224.0 / 255.0) * b
        + 512
        - 1)
        >> 10)
        + 128) as u8;
    [y, u, v, argb[0]]
}

fn yuva_to_argb(y: u8, u: u8, v: u8, a: u8) -> [u8; 4] {
    let cb = i32::from(u) - 128;
    let cr = i32::from(v) - 128;
    let r_add = fix(1.40200 * 255.0 / 224.0) * cr + 512;
    let g_add = -fix(0.34414 * 255.0 / 224.0) * cb - fix(0.71414 * 255.0 / 224.0) * cr + 512;
    let b_add = fix(1.77200 * 255.0 / 224.0) * cb + 512;
    let yy = (i32::from(y) - 16) * fix(255.0 / 219.0);
    let conv = |add: i32| ((yy + add) >> 10).clamp(0, 255) as u8;
    [a, conv(r_add), conv(g_add), conv(b_add)]
}

fn blend_params(src_alpha: i32, dst_alpha: i32) -> (i32, u32) {
    let tmp_alpha = (dst_alpha * (256 - src_alpha)) >> 8;
    let blend_alpha = src_alpha + tmp_alpha;
    (tmp_alpha, (1u32 << 24) / blend_alpha as u32)
}

fn blend_channel(src: u8, dst: u8, src_alpha: i32, tmp_alpha: i32, scale: u32) -> u8 {
    (((u32::from(src) * src_alpha as u32 + u32::from(dst) * tmp_alpha as u32) * scale) >> 24) as u8
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SubFrame {
    format: ImgFormat,
    width: u32,
    height: u32,
    planes: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Canvas {
    format: ImgFormat,
    width: u32,
    height: u32,
    planes: Vec<Vec<u8>>,
}

impl Canvas {
    fn new(format: ImgFormat, width: u32, height: u32, bg_argb: [u8; 4], bg_yuva: [u8; 4]) -> Self {
        let planes = plane_dims(format, width, height)
            .iter()
            .map(|(pw, ph)| vec![0u8; pw * ph])
            .collect();
        let mut canvas = Self {
            format,
            width,
            height,
            planes,
        };
        canvas.fill_rect(0, 0, width, height, bg_argb, bg_yuva);
        canvas
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, bg_argb: [u8; 4], bg_yuva: [u8; 4]) {
        let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
        match self.format {
            ImgFormat::Argb => {
                let cw = self.width as usize;
                let x_end = (x + w).min(cw);
                let y_end = (y + h).min(self.height as usize);
                for row in y..y_end {
                    for col in x..x_end {
                        let at = (row * cw + col) * 4;
                        self.planes[0][at..at + 4].copy_from_slice(&bg_argb);
                    }
                }
            }
            ImgFormat::Yuva420p => {
                let dims = plane_dims(self.format, self.width, self.height);
                fill_plane(&mut self.planes[0], dims[0].0, x, y, w, h, bg_yuva[0]);
                let (cx, cy) = (x >> 1, y >> 1);
                let (cw2, ch2) = (w.div_ceil(2), h.div_ceil(2));
                fill_plane(&mut self.planes[1], dims[1].0, cx, cy, cw2, ch2, bg_yuva[1]);
                fill_plane(&mut self.planes[2], dims[2].0, cx, cy, cw2, ch2, bg_yuva[2]);
                fill_plane(&mut self.planes[3], dims[3].0, x, y, w, h, bg_yuva[3]);
            }
            ImgFormat::Yuv420p => {}
        }
    }

    fn to_frame(&self, color: Option<(ColorRange, ColorSpace)>) -> Frame {
        let format = match self.format {
            ImgFormat::Yuv420p => PixelFormat::Yuv420p,
            ImgFormat::Yuva420p => PixelFormat::Yuva420p,
            ImgFormat::Argb => PixelFormat::Argb,
        };
        let mut frame = Frame::new_video(self.width, self.height, format);
        let dims = plane_dims(self.format, self.width, self.height);
        if let FrameData::Video(video) = &mut frame.data {
            for (plane, (linesize, _)) in self.planes.iter().zip(dims.iter()) {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(plane),
                    offset: 0,
                    linesize: *linesize,
                });
            }
            if let Some((range, space)) = color {
                video.color_range = range;
                video.color_space = space;
            }
        }
        frame
    }
}

fn copy_yuva_planes_to_argb(
    canvas: &mut Canvas,
    src_planes: &[Vec<u8>],
    src_w: u32,
    src_h: u32,
    has_alpha: bool,
    pos_x: u32,
    pos_y: u32,
) {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let scw = sw.div_ceil(2);
    let (cw, px, py) = (canvas.width as usize, pos_x as usize, pos_y as usize);
    for row in 0..sh {
        for col in 0..sw {
            let yv = src_planes[0][row * sw + col];
            let uv = src_planes[1][(row / 2) * scw + col / 2];
            let vv = src_planes[2][(row / 2) * scw + col / 2];
            let av = if has_alpha {
                src_planes[3][row * sw + col]
            } else {
                255
            };
            let at = ((py + row) * cw + px + col) * 4;
            canvas.planes[0][at..at + 4].copy_from_slice(&yuva_to_argb(yv, uv, vv, av));
        }
    }
}

fn overwrite_canvas(canvas: &mut Canvas, sub: &SubFrame, pos_x: u32, pos_y: u32) -> Result<()> {
    match (canvas.format, sub.format) {
        (ImgFormat::Argb, ImgFormat::Argb) => {
            let row_bytes = sub.width as usize * 4;
            let cw = canvas.width as usize * 4;
            for row in 0..sub.height as usize {
                let src_at = row * row_bytes;
                let dst_at = (pos_y as usize + row) * cw + pos_x as usize * 4;
                canvas.planes[0][dst_at..dst_at + row_bytes]
                    .copy_from_slice(&sub.planes[0][src_at..src_at + row_bytes]);
            }
            Ok(())
        }
        (ImgFormat::Argb, _) => {
            copy_yuva_planes_to_argb(
                canvas,
                &sub.planes,
                sub.width,
                sub.height,
                sub.format == ImgFormat::Yuva420p,
                pos_x,
                pos_y,
            );
            Ok(())
        }
        (ImgFormat::Yuva420p, ImgFormat::Yuv420p) | (ImgFormat::Yuva420p, ImgFormat::Yuva420p) => {
            let sub_dims = plane_dims(sub.format, sub.width, sub.height);
            let can_dims = plane_dims(canvas.format, canvas.width, canvas.height);
            for comp in 0..sub.planes.len() {
                let shift = if comp == 1 || comp == 2 { 1 } else { 0 };
                let (sw, sh) = sub_dims[comp];
                let dx = (pos_x as usize) >> shift;
                let dy = (pos_y as usize) >> shift;
                let dst_pw = can_dims[comp].0;
                for row in 0..sh {
                    let src_at = row * sw;
                    let dst_at = (dy + row) * dst_pw + dx;
                    canvas.planes[comp][dst_at..dst_at + sw]
                        .copy_from_slice(&sub.planes[comp][src_at..src_at + sw]);
                }
            }
            if sub.format == ImgFormat::Yuv420p {
                fill_plane(
                    &mut canvas.planes[3],
                    canvas.width as usize,
                    pos_x as usize,
                    pos_y as usize,
                    sub.width as usize,
                    sub.height as usize,
                    255,
                );
            }
            Ok(())
        }
        _ => Err(Error::InvalidData
            .with_context("webp_anim: cannot overwrite YUV canvas with ARGB frame")),
    }
}

fn blend_argb(canvas: &mut Canvas, sub: &SubFrame, pos_x: u32, pos_y: u32) {
    let (sw, cw) = (sub.width as usize, canvas.width as usize);
    for row in 0..sub.height as usize {
        for col in 0..sw {
            let src_at = (row * sw + col) * 4;
            let dst_at = ((pos_y as usize + row) * cw + pos_x as usize + col) * 4;
            let src_alpha = i32::from(sub.planes[0][src_at]);
            if src_alpha == 255 {
                let px: [u8; 4] = sub.planes[0][src_at..src_at + 4].try_into().unwrap();
                canvas.planes[0][dst_at..dst_at + 4].copy_from_slice(&px);
            } else if src_alpha != 0 {
                let dst_alpha = i32::from(canvas.planes[0][dst_at]);
                let (tmp_alpha, scale) = blend_params(src_alpha, dst_alpha);
                canvas.planes[0][dst_at] = (src_alpha + tmp_alpha) as u8;
                for c in 1..4 {
                    let src_c = sub.planes[0][src_at + c];
                    let dst_c = canvas.planes[0][dst_at + c];
                    canvas.planes[0][dst_at + c] =
                        blend_channel(src_c, dst_c, src_alpha, tmp_alpha, scale);
                }
            }
        }
    }
}

fn blend_yuva_to_argb(canvas: &mut Canvas, sub: &SubFrame, pos_x: u32, pos_y: u32) {
    let (sw, sh) = (sub.width as usize, sub.height as usize);
    let scw = sw.div_ceil(2);
    let cw = canvas.width as usize;
    for row in 0..sh {
        for col in 0..sw {
            let src_alpha = i32::from(sub.planes[3][row * sw + col]);
            if src_alpha == 0 {
                continue;
            }
            let yv = sub.planes[0][row * sw + col];
            let uv = sub.planes[1][(row / 2) * scw + col / 2];
            let vv = sub.planes[2][(row / 2) * scw + col / 2];
            let dst_at = ((pos_y as usize + row) * cw + pos_x as usize + col) * 4;
            if src_alpha == 255 {
                let px = yuva_to_argb(yv, uv, vv, 255);
                canvas.planes[0][dst_at..dst_at + 4].copy_from_slice(&px);
            } else {
                let dst_alpha = i32::from(canvas.planes[0][dst_at]);
                let (tmp_alpha, scale) = blend_params(src_alpha, dst_alpha);
                let tmp = yuva_to_argb(yv, uv, vv, src_alpha as u8);
                canvas.planes[0][dst_at] = (src_alpha + tmp_alpha) as u8;
                for c in 1..4 {
                    let dst_c = canvas.planes[0][dst_at + c];
                    canvas.planes[0][dst_at + c] =
                        blend_channel(tmp[c], dst_c, src_alpha, tmp_alpha, scale);
                }
            }
        }
    }
}

fn blend_yuva(canvas: &mut Canvas, sub: &SubFrame, pos_x: u32, pos_y: u32) {
    let (sw, sh) = (sub.width as usize, sub.height as usize);
    let (scw, sch) = (sw.div_ceil(2), sh.div_ceil(2));
    let (cw, ch) = (canvas.width as usize, canvas.height as usize);
    let ccw = cw.div_ceil(2);
    let (dx0, dy0) = ((pos_x as usize) >> 1, (pos_y as usize) >> 1);
    for cy in 0..sch {
        let tile_h = (sh - cy * 2).min(2);
        for cx in 0..scw {
            let tile_w = (sw - cx * 2).min(2);
            let (mut src_sum, mut dst_sum) = (0i32, 0i32);
            for yy in 0..tile_h {
                for xx in 0..tile_w {
                    src_sum += i32::from(sub.planes[3][(cy * 2 + yy) * sw + cx * 2 + xx]);
                    let dy = (dy0 + cy) * 2 + yy;
                    let dx = (dx0 + cx) * 2 + xx;
                    if dx < cw && dy < ch {
                        dst_sum += i32::from(canvas.planes[3][dy * cw + dx]);
                    }
                }
            }
            let shift = u32::from(tile_h == 2) + u32::from(tile_w == 2);
            let src_alpha = ceil_rshift(src_sum, shift);
            let dst_alpha = ceil_rshift(dst_sum, shift);
            let src_at = cy * scw + cx;
            let dst_at = (dy0 + cy) * ccw + dx0 + cx;
            if src_alpha == 255 {
                canvas.planes[1][dst_at] = sub.planes[1][src_at];
                canvas.planes[2][dst_at] = sub.planes[2][src_at];
            } else if src_alpha != 0 {
                let (tmp_alpha, scale) = blend_params(src_alpha, dst_alpha);
                for comp in 1..3 {
                    let dst_c = canvas.planes[comp][dst_at];
                    canvas.planes[comp][dst_at] =
                        blend_channel(sub.planes[comp][src_at], dst_c, src_alpha, tmp_alpha, scale);
                }
            }
        }
    }
    for row in 0..sh {
        for col in 0..sw {
            let src_at = row * sw + col;
            let dst_at = (pos_y as usize + row) * cw + pos_x as usize + col;
            let src_alpha = i32::from(sub.planes[3][src_at]);
            if src_alpha == 255 {
                canvas.planes[0][dst_at] = sub.planes[0][src_at];
                canvas.planes[3][dst_at] = 255;
            } else if src_alpha != 0 {
                let dst_alpha = i32::from(canvas.planes[3][dst_at]);
                let (tmp_alpha, scale) = blend_params(src_alpha, dst_alpha);
                let dst_y = canvas.planes[0][dst_at];
                canvas.planes[0][dst_at] =
                    blend_channel(sub.planes[0][src_at], dst_y, src_alpha, tmp_alpha, scale);
                canvas.planes[3][dst_at] = (src_alpha + tmp_alpha) as u8;
            }
        }
    }
}

fn blend_canvas(canvas: &mut Canvas, sub: &SubFrame, pos_x: u32, pos_y: u32) -> Result<()> {
    match (canvas.format, sub.format) {
        (ImgFormat::Argb, ImgFormat::Argb) => blend_argb(canvas, sub, pos_x, pos_y),
        (ImgFormat::Argb, ImgFormat::Yuva420p) => blend_yuva_to_argb(canvas, sub, pos_x, pos_y),
        (ImgFormat::Yuva420p, ImgFormat::Yuva420p) => blend_yuva(canvas, sub, pos_x, pos_y),
        _ => {
            return Err(Error::InvalidData.with_context("webp_anim: unsupported blend combination"));
        }
    }
    Ok(())
}

fn clamped_duration_ms(raw: u32) -> i64 {
    if raw <= 10 { 100 } else { i64::from(raw) }
}

pub struct WebpAnimDecoder {
    params: CodecParameters,
    output_queue: VecDeque<Frame>,
    draining: bool,
    codec_descriptor: CodecDescriptor,
    sub: SubframeDecoder,
    canvas_width: u32,
    canvas_height: u32,
    canvas: Option<Canvas>,
    background_argb: [u8; 4],
    background_yuva: [u8; 4],
    prev_flags: u8,
    prev_x: u32,
    prev_y: u32,
    prev_width: u32,
    prev_height: u32,
    lossy_color: Option<(ColorRange, ColorSpace)>,
}

impl WebpAnimDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        let mut background_argb = [0u8; 4];
        if params.extradata.len() >= 4 {
            let e = &params.extradata;
            background_argb = [e[3], e[2], e[1], e[0]];
        }
        let background_yuva = argb_to_yuva(background_argb);
        Ok(Self {
            canvas_width: params.width,
            canvas_height: params.height,
            sub: SubframeDecoder::new(&params),
            params,
            output_queue: VecDeque::new(),
            draining: false,
            codec_descriptor: CodecDescriptor {
                id: CodecId::WebpAnim,
                media_type: MediaType::Video,
                name: "webp_anim",
                long_name: "Animated WebP image",
                properties: CodecProperties::INTRA_ONLY | CodecProperties::LOSSY,
                profiles: &[],
            },
            canvas: None,
            background_argb,
            background_yuva,
            prev_flags: 0,
            prev_x: 0,
            prev_y: 0,
            prev_width: 0,
            prev_height: 0,
            lossy_color: None,
        })
    }

    /// Set the canvas background from an ARGB colour, keeping the YUVA
    /// conversion used by the lossy canvas in sync.
    fn set_background_argb(&mut self, argb: [u8; 4]) {
        self.background_argb = argb;
        self.background_yuva = argb_to_yuva(argb);
    }

    fn time_base(&self) -> Rational {
        if self.params.time_base.num != 0 {
            self.params.time_base
        } else {
            Rational::new(1, 1000)
        }
    }

    fn decode_lossy_sub(
        &mut self,
        data: &[u8],
        alpha: Option<AlphaChunk<'_>>,
        pts: i64,
    ) -> Result<SubFrame> {
        let frame = self.sub.decode_lossy(data, pts)?;
        let video = frame
            .video()
            .ok_or(Error::InvalidData.with_context("webp_anim: lossy frame has no video"))?;
        let (w, h) = (video.width, video.height);
        let color = (video.color_range, video.color_space);
        let dims = [
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ];
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(4);
        for (idx, (pw, ph)) in dims.iter().enumerate() {
            let plane = video
                .planes
                .get(idx)
                .ok_or(Error::InvalidData.with_context("webp_anim: missing VP8 plane"))?;
            let bytes = plane.buffer.data();
            let mut tight = Vec::with_capacity(*pw as usize * *ph as usize);
            for row in 0..*ph as usize {
                let start = plane.offset + row * plane.linesize;
                let row_data = bytes
                    .get(start..start + *pw as usize)
                    .ok_or(Error::InvalidData.with_context("webp_anim: VP8 plane too small"))?;
                tight.extend_from_slice(row_data);
            }
            planes.push(tight);
        }
        self.lossy_color = Some(color);
        let format = match alpha.filter(|a| a.is_supported()) {
            Some(alpha) => {
                planes.push(SubframeDecoder::decode_alpha_plane(&alpha, w, h)?);
                ImgFormat::Yuva420p
            }
            None => ImgFormat::Yuv420p,
        };
        Ok(SubFrame {
            format,
            width: w,
            height: h,
            planes,
        })
    }

    fn prepare_canvas(&mut self, key_frame: bool, sub: &SubFrame, frame: &AnmfFrame<'_>) {
        let clear = key_frame
            || (frame.flags & ANMF_FLAG_NO_BLEND != 0
                && frame.x == 0
                && frame.x + sub.width == self.canvas_width
                && frame.y == 0
                && frame.y + sub.height == self.canvas_height);
        if clear {
            self.canvas = None;
        }
        if self.canvas.is_none() {
            let format = if sub.format == ImgFormat::Argb {
                ImgFormat::Argb
            } else {
                ImgFormat::Yuva420p
            };
            self.canvas = Some(Canvas::new(
                format,
                self.canvas_width,
                self.canvas_height,
                self.background_argb,
                self.background_yuva,
            ));
            return;
        }
        let mut canvas = self.canvas.take().expect("canvas just checked");
        if sub.format == ImgFormat::Argb && canvas.format == ImgFormat::Yuva420p {
            let mut upgraded = Canvas::new(
                ImgFormat::Argb,
                self.canvas_width,
                self.canvas_height,
                self.background_argb,
                self.background_yuva,
            );
            copy_yuva_planes_to_argb(
                &mut upgraded,
                &canvas.planes,
                canvas.width,
                canvas.height,
                true,
                0,
                0,
            );
            canvas = upgraded;
        }
        if self.prev_flags & ANMF_FLAG_DISPOSE != 0 {
            canvas.fill_rect(
                self.prev_x,
                self.prev_y,
                self.prev_width,
                self.prev_height,
                self.background_argb,
                self.background_yuva,
            );
        }
        self.canvas = Some(canvas);
    }

    fn decode_anmf(
        &mut self,
        frame: &AnmfFrame<'_>,
        pts: i64,
        key_frame: bool,
        side_data: &[PacketSideData],
    ) -> Result<Frame> {
        let mut pending_alpha: Option<AlphaChunk<'_>> = None;
        let mut sub: Option<SubFrame> = None;
        for chunk in &frame.subchunks {
            match chunk {
                AnmfSubChunk::Alpha(alpha) => {
                    if sub.is_none() && alpha.is_supported() {
                        pending_alpha = Some(*alpha);
                    }
                }
                AnmfSubChunk::Vp8(data) => {
                    if sub.is_none() {
                        sub = Some(self.decode_lossy_sub(data, pending_alpha, pts)?);
                    }
                }
                AnmfSubChunk::Vp8l(data) => {
                    if sub.is_none() {
                        let image = vp8l::decode_lossless(data)?;
                        sub = Some(SubFrame {
                            format: ImgFormat::Argb,
                            width: image.width,
                            height: image.height,
                            planes: vec![image.argb],
                        });
                    }
                }
            }
        }
        let sub = sub.ok_or(Error::InvalidData.with_context("webp_anim: image data not found"))?;
        if self.canvas_width == 0 || self.canvas_height == 0 {
            return Err(
                Error::InvalidData.with_context("webp_anim: canvas size not set by demuxer")
            );
        }
        let fits = frame
            .x
            .checked_add(sub.width)
            .is_some_and(|x_end| x_end <= self.canvas_width)
            && frame
                .y
                .checked_add(sub.height)
                .is_some_and(|y_end| y_end <= self.canvas_height);
        if !fits {
            return Err(
                Error::InvalidData.with_context("webp_anim: frame does not fit into canvas")
            );
        }
        self.prepare_canvas(key_frame, &sub, frame);
        {
            let canvas = self.canvas.as_mut().expect("canvas prepared");
            if frame.flags & ANMF_FLAG_NO_BLEND != 0 || sub.format == ImgFormat::Yuv420p {
                overwrite_canvas(canvas, &sub, frame.x, frame.y)?;
            } else {
                blend_canvas(canvas, &sub, frame.x, frame.y)?;
            }
        }
        let canvas = self.canvas.as_ref().expect("canvas prepared");
        let mut out = canvas.to_frame(self.lossy_color);
        out.pts = pts;
        out.best_effort_timestamp = pts;
        out.duration = i64::from(frame.duration);
        out.time_base = self.time_base();
        out.flags = if key_frame {
            FrameFlags::KEY
        } else {
            FrameFlags::empty()
        };
        if let FrameData::Video(video) = &mut out.data {
            video.picture_type = if key_frame {
                PictureType::I
            } else {
                PictureType::P
            };
        }
        for sd in side_data {
            let data_type = match sd.data_type {
                PacketSideDataType::IccProfile => FrameSideDataType::IccProfile,
                PacketSideDataType::Exif => FrameSideDataType::Exif,
                _ => continue,
            };
            out.side_data.push(FrameSideData {
                data_type,
                data: sd.data.clone(),
            });
        }
        self.prev_flags = frame.flags;
        self.prev_width = sub.width;
        self.prev_height = sub.height;
        self.prev_x = frame.x;
        self.prev_y = frame.y;
        Ok(out)
    }

    fn decode_packet_frames(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let data = packet.data.data();
        if data.len() >= 4 && &data[0..4] == b"RIFF" {
            let parsed = container::parse(data)?;
            if !parsed.animated {
                return Err(Error::InvalidData
                    .with_context("webp_anim: still image packet for animated decoder"));
            }
            if self.canvas_width == 0
                && let Some(vp8x) = parsed.vp8x
            {
                self.canvas_width = vp8x.width;
                self.canvas_height = vp8x.height;
            }
            // A whole-file packet carries its own ANIM chunk. Honour its
            // background colour (BGRA file order) unless the caller gave
            // explicit extradata, which stays authoritative.
            if let Some(anim) = parsed.anim
                && self.params.extradata.len() < 4
            {
                let [b, g, r, a] = anim.background_bgra;
                self.set_background_argb([a, r, g, b]);
            }
            let mut pts = if packet.pts == NOPTS_VALUE {
                0
            } else {
                packet.pts
            };
            let mut frames = Vec::with_capacity(parsed.frames.len());
            for (idx, frame) in parsed.frames.iter().enumerate() {
                let sd: &[PacketSideData] = if idx == 0 { &packet.side_data } else { &[] };
                let out = self.decode_anmf(frame, pts, idx == 0, sd)?;
                pts += clamped_duration_ms(frame.duration);
                frames.push(out);
            }
            return Ok(frames);
        }
        let frame = container::parse_anmf(data)?;
        let key_frame = packet.flags.contains(PacketFlags::KEY);
        Ok(vec![self.decode_anmf(
            &frame,
            packet.pts,
            key_frame,
            &packet.side_data,
        )?])
    }
}

impl Decoder for WebpAnimDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            None => {
                self.draining = true;
                Ok(())
            }
            Some(pkt) => {
                let frames = self.decode_packet_frames(pkt)?;
                self.output_queue.extend(frames);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.output_queue.clear();
        self.draining = false;
        self.sub.reset();
        self.canvas = None;
        self.prev_flags = 0;
        self.prev_x = 0;
        self.prev_y = 0;
        self.prev_width = 0;
        self.prev_height = 0;
        self.lossy_color = None;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

struct WebpAnimDecoderFactory;

impl DecoderFactory for WebpAnimDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::WebpAnim,
            name: "webp_anim",
            long_name: "Animated WebP image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(WebpAnimDecoder::new(params)?))
    }
}

inventory::submit!(&WebpAnimDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    // `frame` is [x, y, width, height, duration] in pixels/ms, as in
    // the ANMF header layout (x/y are halved when stored).
    fn anmf(frame: [u32; 5], flags: u8, kind: &[u8], data: &[u8]) -> Vec<u8> {
        let [x, y, w, h, dur] = frame;
        let mut payload = Vec::new();
        for v in [x / 2, y / 2, w - 1, h - 1, dur] {
            payload.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        payload.push(flags);
        payload.extend_from_slice(kind);
        payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
        payload.extend_from_slice(data);
        if data.len() % 2 == 1 {
            payload.push(0);
        }
        payload
    }

    fn anim_decoder() -> WebpAnimDecoder {
        let mut params = CodecParameters::new(CodecId::WebpAnim, MediaType::Video);
        params.width = 4;
        params.height = 4;
        params.time_base = Rational::new(1, 1000);
        WebpAnimDecoder::new(params).unwrap()
    }

    fn decode_one(decoder: &mut WebpAnimDecoder, payload: &[u8], pts: i64, key: bool) -> Frame {
        let mut packet = Packet::from_slice(payload);
        packet.pts = pts;
        packet.dts = pts;
        if key {
            packet.flags = PacketFlags::KEY;
        }
        decoder.send_packet(Some(&packet)).unwrap();
        decoder.receive_frame().unwrap()
    }

    fn argb_pixel(frame: &Frame, x: usize, y: usize) -> [u8; 4] {
        let video = frame.video().unwrap();
        let plane = &video.planes[0];
        let at = plane.offset + y * plane.linesize + x * 4;
        plane.buffer.data()[at..at + 4].try_into().unwrap()
    }

    #[test]
    fn ccir_conversions_match_ffmpeg_macros() {
        assert_eq!(argb_to_yuva([0, 0, 0, 0]), [16, 128, 128, 0]);
        assert_eq!(argb_to_yuva([255, 255, 255, 255]), [235, 128, 128, 255]);
        assert_eq!(argb_to_yuva([255, 255, 0, 0]), [81, 90, 240, 255]);
        assert_eq!(yuva_to_argb(16, 128, 128, 255), [255, 0, 0, 0]);
        assert_eq!(yuva_to_argb(235, 128, 128, 255), [255, 255, 255, 255]);
        assert_eq!(yuva_to_argb(81, 90, 240, 255), [255, 254, 0, 0]);
    }

    #[test]
    fn blend_alpha_argb_formula() {
        let mut canvas = Canvas::new(ImgFormat::Argb, 1, 1, [0, 0, 0, 0], [16, 128, 128, 0]);
        canvas.planes[0].copy_from_slice(&[255, 75, 85, 95]);
        let sub = SubFrame {
            format: ImgFormat::Argb,
            width: 1,
            height: 1,
            planes: vec![vec![128, 255, 0, 0]],
        };
        blend_argb(&mut canvas, &sub, 0, 0);
        assert_eq!(canvas.planes[0], [255, 165, 42, 47]);
    }

    #[test]
    fn blend_yuva_uses_tile_averaged_alpha_for_chroma() {
        let mut canvas = Canvas::new(ImgFormat::Yuva420p, 2, 2, [0, 0, 0, 0], [16, 128, 128, 0]);
        canvas.planes[1][0] = 100;
        canvas.planes[2][0] = 100;
        canvas.planes[3].fill(255);
        let sub = SubFrame {
            format: ImgFormat::Yuva420p,
            width: 2,
            height: 2,
            planes: vec![
                vec![10, 20, 30, 40],
                vec![200],
                vec![200],
                vec![255, 0, 0, 0],
            ],
        };
        blend_yuva(&mut canvas, &sub, 0, 0);
        // src alpha tile sum 255, ceil/4 = 64; dst 255; tmp 191;
        // U = ((200*64 + 100*191) * 65793) >> 24 = 125.
        assert_eq!(canvas.planes[1][0], 125);
        assert_eq!(canvas.planes[2][0], 125);
        // Luma blends per pixel: alpha 255 copies, alpha 0 leaves the
        // background luma (16) untouched.
        assert_eq!(canvas.planes[0], [10, 16, 16, 16]);
        assert_eq!(canvas.planes[3], [255, 255, 255, 255]);
    }

    #[test]
    fn lossless_frames_blend_then_dispose_to_background() {
        let f1 = hex_bytes(
            "2f03c000007fa0a66d03e62a83cd9f6b31a869db800d5de96250356d1bb0f80a88cef92798a4a9b663b807d8e53f00080220562c78b2e0c982270b3e22fa1f5046f7",
        );
        let f2 = hex_bytes("2f014000100710fd8f020622a2ff01");
        let f3 = hex_bytes("2f0140000007d0ff88fe0722a2ff01");
        let mut decoder = anim_decoder();
        let frame1 = decode_one(
            &mut decoder,
            &anmf([0, 0, 4, 4, 100], 2, b"VP8L", &f1),
            0,
            true,
        );
        assert_eq!(frame1.video().unwrap().format, PixelFormat::Argb);
        assert_eq!(argb_pixel(&frame1, 0, 0), [255, 10, 20, 30]);
        assert_eq!(frame1.duration, 100);
        // Semi-transparent red over pixel (2,2) = (75,85,95), dispose set.
        let frame2 = decode_one(
            &mut decoder,
            &anmf([2, 2, 2, 2, 150], 1, b"VP8L", &f2),
            100,
            false,
        );
        assert_eq!(argb_pixel(&frame2, 2, 2), [255, 165, 42, 47]);
        assert_eq!(argb_pixel(&frame2, 0, 0), [255, 10, 20, 30]);
        assert_eq!(frame2.video().unwrap().picture_type, PictureType::P);
        // Previous frame had dispose: its rect is back to transparent
        // black before this opaque frame lands at (0,0).
        let frame3 = decode_one(
            &mut decoder,
            &anmf([0, 0, 2, 2, 80], 2, b"VP8L", &f3),
            250,
            false,
        );
        assert_eq!(argb_pixel(&frame3, 0, 0), [255, 0, 255, 0]);
        assert_eq!(argb_pixel(&frame3, 2, 2), [0, 0, 0, 0]);
    }

    #[test]
    fn background_from_extradata_fills_new_canvas() {
        let mut params = CodecParameters::new(CodecId::WebpAnim, MediaType::Video);
        params.width = 4;
        params.height = 4;
        params.time_base = Rational::new(1, 1000);
        // Extradata file order B,G,R,A = 0x30,0x20,0x10,0xFF.
        params.extradata = vec![0x30, 0x20, 0x10, 0xFF];
        let mut decoder = WebpAnimDecoder::new(params).unwrap();
        let f2 = hex_bytes("2f014000100710fd8f020622a2ff01");
        let frame = decode_one(
            &mut decoder,
            &anmf([2, 2, 2, 2, 100], 0, b"VP8L", &f2),
            0,
            true,
        );
        assert_eq!(argb_pixel(&frame, 0, 0), [0xFF, 0x10, 0x20, 0x30]);
    }

    /// Build a whole-file animation packet: a RIFF container with an ANIM
    /// background and ANMF frames given as (flags, [x, y, w, h, duration],
    /// VP8L payload).
    fn riff_animation(background_bgra: [u8; 4], frames: &[(u8, [u32; 5], &[u8])]) -> Vec<u8> {
        let mut chunks = Vec::new();
        for (flags, rect, data) in frames {
            let payload = anmf(*rect, *flags, b"VP8L", data);
            let mut chunk = Vec::new();
            container::push_chunk(&mut chunk, b"ANMF", &payload);
            chunks.push(chunk);
        }
        container::write_animated(4, 4, true, background_bgra, 0, &chunks).unwrap()
    }

    fn decode_file(file: &[u8]) -> Vec<Frame> {
        let mut decoder = anim_decoder();
        let mut packet = Packet::from_slice(file);
        packet.flags = PacketFlags::KEY;
        decoder.send_packet(Some(&packet)).unwrap();
        let mut frames = Vec::new();
        while let Ok(frame) = decoder.receive_frame() {
            frames.push(frame);
        }
        frames
    }

    #[test]
    fn anim_background_fills_canvas_and_dispose_rect() {
        let f1 = hex_bytes(
            "2f03c000007fa0a66d03e62a83cd9f6b31a869db800d5de96250356d1bb0f80a88cef92798a4a9b663b807d8e53f00080220562c78b2e0c982270b3e22fa1f5046f7",
        );
        let f3 = hex_bytes("2f0140000007d0ff88fe0722a2ff01");
        let file = riff_animation(
            // ANIM background BGRA 30 20 10 FF.
            [0x30, 0x20, 0x10, 0xFF],
            &[
                // Full-canvas opaque frame that disposes afterwards.
                (
                    ANMF_FLAG_NO_BLEND | ANMF_FLAG_DISPOSE,
                    [0, 0, 4, 4, 100],
                    f1.as_slice(),
                ),
                // Partial opaque frame: the rest stays disposed background.
                (ANMF_FLAG_NO_BLEND, [2, 2, 2, 2, 100], f3.as_slice()),
            ],
        );
        let frames = decode_file(&file);
        assert_eq!(frames.len(), 2);
        assert_eq!(argb_pixel(&frames[0], 0, 0), [255, 10, 20, 30]);
        // BGRA 30 20 10 FF is ARGB FF 10 20 30, not transparent black.
        assert_eq!(argb_pixel(&frames[1], 0, 0), [0xFF, 0x10, 0x20, 0x30]);
        assert_eq!(argb_pixel(&frames[1], 1, 3), [0xFF, 0x10, 0x20, 0x30]);
        assert_eq!(argb_pixel(&frames[1], 2, 2), [255, 0, 255, 0]);
    }

    #[test]
    fn rejects_frame_outside_canvas() {
        let f2 = hex_bytes("2f014000100710fd8f020622a2ff01");
        let mut decoder = anim_decoder();
        let mut packet = Packet::from_slice(&anmf([4, 0, 2, 2, 100], 2, b"VP8L", &f2));
        packet.flags = PacketFlags::KEY;
        assert!(decoder.send_packet(Some(&packet)).is_err());
    }
}
