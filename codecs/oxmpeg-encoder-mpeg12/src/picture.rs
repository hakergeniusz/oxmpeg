//! Padded YUV picture buffers used as encoder source, reconstruction and
//! reference frames.
//!
//! Each plane carries a [`BORDER`]-pixel replicated border on every side so
//! that half-pel motion compensation and the motion search can address
//! samples just outside the visible picture without bounds checks
//! (FFmpeg's `edge_emu_buffer` plays the same role).

use oxmpeg_core::frame::Frame;
use oxmpeg_core::pixel_format::PixelFormat;

/// Replicated border width around every plane.
pub const BORDER: usize = 16;

/// A padded YUV420P/YUV422P picture.
#[derive(Debug, Clone)]
pub struct YuvPicture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    /// Luma row stride (coded width + 2 * BORDER).
    pub stride: usize,
    /// Chroma row stride.
    pub uv_stride: usize,
    /// Coded (macroblock-aligned) luma width and height.
    pub width: usize,
    pub height: usize,
    /// Coded chroma width and height.
    pub cw: usize,
    pub ch: usize,
    /// True for 4:2:0 (chroma height halved), false for 4:2:2/4:4:4.
    pub chroma_y_shift: bool,
}

impl YuvPicture {
    pub fn new(width: usize, height: usize, chroma_y_shift: bool) -> Self {
        let stride = width + 2 * BORDER;
        let uv_stride = stride; // chroma rows are padded like luma rows
        let (cw, ch) = chroma_dims(width, height, chroma_y_shift);
        Self {
            y: vec![0; stride * (height + 2 * BORDER)],
            u: vec![0; uv_stride * (ch + 2 * BORDER)],
            v: vec![0; uv_stride * (ch + 2 * BORDER)],
            stride,
            uv_stride,
            width,
            height,
            cw,
            ch,
            chroma_y_shift,
        }
    }

    /// Copy an input frame's planes into a padded picture, replicating the
    /// edges outwards. The frame must be `yuv420p`/`yuvj420p` or
    /// `yuv422p`/`yuvj422p`: the macroblock layout has no 4:4:4 chroma
    /// siting, so `yuv444p` is rejected rather than misread as 4:2:2.
    pub fn from_frame(frame: &Frame, width: usize, height: usize) -> Option<Self> {
        let video = frame.video()?;
        if video.planes.len() < 3 {
            return None;
        }
        let chroma_y_shift = match video.format {
            PixelFormat::Yuv420p | PixelFormat::Yuvj420p => true,
            PixelFormat::Yuv422p | PixelFormat::Yuvj422p => false,
            _ => return None,
        };
        let stride = width + 2 * BORDER;
        let uv_stride = stride;
        let (cw, ch) = chroma_dims(width, height, chroma_y_shift);
        let mut pic = Self::new(width, height, chroma_y_shift);
        // Visible dimensions come from the frame; the coded dimensions may be
        // larger (macroblock padding).
        let vis_w = (video.width as usize).min(width);
        let vis_h = (video.height as usize).min(height);
        let (vis_cw, vis_ch) = chroma_dims(vis_w, vis_h, chroma_y_shift);

        copy_plane(
            &mut pic.y,
            pic.stride,
            &video.planes[0],
            vis_w,
            vis_h,
            width,
            height,
        );
        copy_plane(
            &mut pic.u,
            uv_stride,
            &video.planes[1],
            vis_cw,
            vis_ch,
            cw,
            ch,
        );
        copy_plane(
            &mut pic.v,
            uv_stride,
            &video.planes[2],
            vis_cw,
            vis_ch,
            cw,
            ch,
        );
        pic.pad_edges();
        Some(pic)
    }

    /// Replicate the coded area into the border on all four sides.
    pub fn pad_edges(&mut self) {
        let (w, h) = (self.width, self.height);
        pad_plane(&mut self.y, self.stride, w, h);
        let (cw, ch) = (self.cw, self.ch);
        pad_plane(&mut self.u, self.uv_stride, cw, ch);
        pad_plane(&mut self.v, self.uv_stride, cw, ch);
    }

    /// Sample a luma pixel at signed coordinates (border included).
    #[inline]
    pub fn y_at(&self, x: isize, y: isize) -> u8 {
        let xi = (x + BORDER as isize).clamp(0, self.stride as isize - 1) as usize;
        let yi = (y + BORDER as isize).clamp(0, (self.height + 2 * BORDER) as isize - 1) as usize;
        self.y[yi * self.stride + xi]
    }

    /// Write a luma pixel at signed coordinates (border included).
    #[inline]
    pub fn set_y(&mut self, x: isize, y: isize, val: u8) {
        let xi = (x + BORDER as isize) as usize;
        let yi = (y + BORDER as isize) as usize;
        self.y[yi * self.stride + xi] = val;
    }

    /// Byte offset of `(x, y)` in the luma plane, border included.
    #[inline]
    pub fn y_index(&self, x: isize, y: isize) -> usize {
        (y + BORDER as isize) as usize * self.stride + (x + BORDER as isize) as usize
    }

    /// Row stride of `plane` (0 = luma, 1 = U, 2 = V).
    #[inline]
    pub fn plane_stride(&self, plane: usize) -> usize {
        if plane == 0 {
            self.stride
        } else {
            self.uv_stride
        }
    }

    /// Byte offset of picture coordinate `(x, y)` in `plane`, border included.
    #[inline]
    pub fn plane_index(&self, plane: usize, x: usize, y: usize) -> usize {
        (y + BORDER) * self.plane_stride(plane) + x + BORDER
    }
}

/// Coded luma dimensions for a visible size (macroblock aligned).
pub fn coded_dims(width: usize, height: usize) -> (usize, usize) {
    ((width + 15) & !15, (height + 15) & !15)
}

fn chroma_dims(width: usize, height: usize, chroma_y_shift: bool) -> (usize, usize) {
    if chroma_y_shift {
        (width.div_ceil(2), height.div_ceil(2))
    } else {
        (width.div_ceil(2), height)
    }
}

fn copy_plane(
    dst: &mut [u8],
    stride: usize,
    plane: &oxmpeg_core::frame::FramePlane,
    vis_w: usize,
    vis_h: usize,
    coded_w: usize,
    coded_h: usize,
) {
    let data = plane.buffer.data();
    for row in 0..coded_h {
        // Rows past the visible height replicate the last visible row.
        let srow = row.min(vis_h.saturating_sub(1));
        let src = plane.offset + srow * plane.linesize;
        let dst_row = BORDER * stride + BORDER + row * stride;
        for x in 0..coded_w {
            // Columns past the visible width replicate the last visible sample.
            let sx = x.min(vis_w.saturating_sub(1));
            dst[dst_row + x] = if src + sx < data.len() && sx < plane.linesize {
                data[src + sx]
            } else {
                0
            };
        }
    }
}

fn pad_plane(plane: &mut [u8], stride: usize, w: usize, h: usize) {
    let rows = plane.len() / stride;
    // Left/right borders for every real row.
    for y in 0..h {
        let row = BORDER + y;
        let base = row * stride;
        let first = plane[base + BORDER];
        for x in 0..BORDER {
            plane[base + x] = first;
        }
        let last = plane[base + BORDER + w - 1];
        for x in 0..BORDER {
            plane[base + BORDER + w + x] = last;
        }
    }
    // Top/bottom borders by copying whole rows.
    for y in 0..BORDER {
        let src = (BORDER) * stride;
        let dst = y * stride;
        plane.copy_within(src..src + stride, dst);
    }
    for y in 0..BORDER {
        let src = (BORDER + h - 1) * stride;
        let dst = (BORDER + h + y) * stride;
        if dst + stride <= rows * stride {
            plane.copy_within(src..src + stride, dst);
        }
    }
}
