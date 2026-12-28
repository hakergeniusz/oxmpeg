#![forbid(unsafe_code)]
// oxmpeg-scale: Pixel format conversion (libswscale equivalent).
//
// Wraps dcv-color-primitives to convert between YUV planar formats and packed
// RGB/BGRA formats.  No spatial scaling yet — dimensions must match exactly.

use dcv_color_primitives as dcp;

use oxmpeg_core::Frame;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace, FrameData, FramePlane, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

// ---------------------------------------------------------------------------
// Mapping helpers
// ---------------------------------------------------------------------------

/// Map a oxmpeg `PixelFormat` to the corresponding `dcp::PixelFormat`.
fn to_dcp_pixel_format(pf: PixelFormat) -> Option<dcp::PixelFormat> {
    match pf {
        PixelFormat::Yuv420p | PixelFormat::Yuvj420p => Some(dcp::PixelFormat::I420),
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => Some(dcp::PixelFormat::I422),
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => Some(dcp::PixelFormat::I444),
        PixelFormat::Nv12 => Some(dcp::PixelFormat::Nv12),
        PixelFormat::Rgb24 => Some(dcp::PixelFormat::Rgb),
        PixelFormat::Bgr24 => Some(dcp::PixelFormat::Bgr),
        PixelFormat::Rgba => Some(dcp::PixelFormat::Rgba),
        PixelFormat::Bgra => Some(dcp::PixelFormat::Bgra),
        PixelFormat::Argb => Some(dcp::PixelFormat::Argb),
        _ => None,
    }
}

/// Number of planes expected by dcp for a given pixel format.
fn dcp_num_planes(pf: dcp::PixelFormat) -> u32 {
    match pf {
        dcp::PixelFormat::I420 | dcp::PixelFormat::I444 | dcp::PixelFormat::I422 => 3,
        dcp::PixelFormat::Nv12 => 2,
        dcp::PixelFormat::Argb
        | dcp::PixelFormat::Bgra
        | dcp::PixelFormat::Bgr
        | dcp::PixelFormat::Rgba
        | dcp::PixelFormat::Rgb => 1,
    }
}

/// Determine the `dcp::ColorSpace` to use for a conversion.
///
/// RGB pixel formats always use `dcp::ColorSpace::Rgb`.
/// YUV pixel formats choose between BT.601 / BT.709 (full / limited range)
/// based on the oxmpeg `ColorSpace` and `ColorRange` carried in the frame.
fn dcp_color_space(
    dcp_pf: dcp::PixelFormat,
    color_space: ColorSpace,
    color_range: ColorRange,
) -> dcp::ColorSpace {
    match dcp_pf {
        // Packed RGB formats are always in the RGB color model.
        dcp::PixelFormat::Argb
        | dcp::PixelFormat::Bgra
        | dcp::PixelFormat::Bgr
        | dcp::PixelFormat::Rgba
        | dcp::PixelFormat::Rgb => dcp::ColorSpace::Rgb,

        // YUV formats — pick BT.601/709 + range.
        _ => {
            let full_range = matches!(color_range, ColorRange::Jpeg);
            match (color_space, full_range) {
                (ColorSpace::Bt709, false) => dcp::ColorSpace::Bt709,
                (ColorSpace::Bt709, true) => dcp::ColorSpace::Bt709FR,
                // Default to BT.601 for anything not explicitly BT.709.
                (_, false) => dcp::ColorSpace::Bt601,
                (_, true) => dcp::ColorSpace::Bt601FR,
            }
        }
    }
}

/// Check whether a conversion between two dcp pixel formats is supported.
fn is_conversion_supported(src: dcp::PixelFormat, dst: dcp::PixelFormat) -> bool {
    use dcp::PixelFormat::*;
    matches!(
        (src, dst),
        // YUV → packed RGB
        (I420, Rgb) | (I420, Bgr) | (I420, Rgba) | (I420, Bgra)
        | (I444, Rgb) | (I444, Bgr) | (I444, Rgba) | (I444, Bgra)
        // Planar YUV chroma resampling (nearest-neighbour site duplication or
        // decimation, handled by custom Converter arms, not dcp). 4:2:2 has no
        // dcv RGB converter; duplicate chroma horizontally to 4:4:4 first,
        // then let dcv convert to RGB. These edges change sample layout only;
        // color_range metadata is carried over unchanged.
        | (I422, I444)
        | (I420, I422) | (I420, I444) | (I444, I422)
        | (Nv12, Rgb) | (Nv12, Bgr) | (Nv12, Rgba) | (Nv12, Bgra)
        // packed RGB → YUV (I422 is handled by a custom two-stage arm going
        // through I444 rather than 4:2:0, so chroma is subsampled only
        // horizontally and odd dimensions are not rejected).
        // The YUV matrix/range comes from dcp_color_space using the frame's
        // own color_range, matching existing Bgr24 -> Yuv420p behaviour.
        | (Argb, I420) | (Argb, I422) | (Argb, I444) | (Argb, Nv12) | (Argb, Rgb)
        | (Bgra, I420) | (Bgra, I422) | (Bgra, I444) | (Bgra, Nv12) | (Bgra, Rgb)
        | (Bgr, I420)  | (Bgr, I422)  | (Bgr, I444)  | (Bgr, Nv12)  | (Bgr, Rgb)
        | (Rgb, Bgra)
    )
}

/// Whether a conversion between two pixel formats is supported.
///
/// Same-format frames are always accepted for the formats dcv understands
/// (they pass through unchanged); everything else follows the dcp conversion
/// table used by [`Converter::new`].
pub fn is_supported(src: PixelFormat, dst: PixelFormat) -> bool {
    match (to_dcp_pixel_format(src), to_dcp_pixel_format(dst)) {
        (Some(src_dcp), Some(dst_dcp)) => {
            src_dcp as i32 == dst_dcp as i32 || is_conversion_supported(src_dcp, dst_dcp)
        }
        _ => false,
    }
}

/// Pixel formats representable by the dcv backend.
const DCP_PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuvj420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuvj422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuvj444p,
    PixelFormat::Nv12,
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
];

/// Shortest chain of pixel formats converting `src` to `dst`, including both
/// ends.
///
/// dcv supports only some direct conversions (it has RGB -> BGRA and BGRA ->
/// I420, but no RGB -> I420), so a requested conversion may need intermediate
/// formats. Breadth-first search over the formats the backend understands;
/// `None` when no chain exists.
pub fn conversion_path(src: PixelFormat, dst: PixelFormat) -> Option<Vec<PixelFormat>> {
    use std::collections::{HashMap, HashSet, VecDeque};

    if to_dcp_pixel_format(src).is_none() || to_dcp_pixel_format(dst).is_none() {
        return None;
    }
    if src == dst {
        return Some(vec![dst]);
    }
    let mut parents: HashMap<PixelFormat, PixelFormat> = HashMap::new();
    let mut seen: HashSet<PixelFormat> = HashSet::from([src]);
    let mut queue = VecDeque::from([src]);
    while let Some(current) = queue.pop_front() {
        for &next in DCP_PIXEL_FORMATS {
            if seen.contains(&next) || !is_supported(current, next) {
                continue;
            }
            seen.insert(next);
            parents.insert(next, current);
            if next == dst {
                let mut path = vec![dst];
                let mut node = dst;
                while let Some(&parent) = parents.get(&node) {
                    path.push(parent);
                    node = parent;
                }
                path.reverse();
                return Some(path);
            }
            queue.push_back(next);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Converter
// ---------------------------------------------------------------------------

/// Pixel format converter backed by `dcv-color-primitives`.
///
/// Converts video frames between YUV planar formats (I420 / NV12) and packed
/// RGB-family formats (RGB24, BGR24, RGBA, BGRA, ARGB) without rescaling.
pub struct Converter {
    src_format: PixelFormat,
    dst_format: PixelFormat,
    width: u32,
    height: u32,
    src_dcp: dcp::PixelFormat,
    dst_dcp: dcp::PixelFormat,
}

impl Converter {
    /// Create a new converter for the given format pair and dimensions.
    ///
    /// Returns `Error::InvalidArgument` if the conversion is not supported or
    /// if the dimensions are not valid for the source/destination formats
    /// (YUV 4:2:0 requires even width and height).
    pub fn new(src: PixelFormat, dst: PixelFormat, w: u32, h: u32) -> Result<Self> {
        let src_dcp = to_dcp_pixel_format(src).ok_or(Error::InvalidArgument)?;
        let dst_dcp = to_dcp_pixel_format(dst).ok_or(Error::InvalidArgument)?;

        // Same pixel format or same dcp layout is always allowed (noop).
        // Yuvj420p and Yuv420p share the I420 layout (same for other J-format
        // aliases mapped to the same dcp format); conversion is a format-tag
        // change, not a pixel rescale, because dcp_color_space() uses the
        // frame's own color_range for both sides.
        if src_dcp as i32 != dst_dcp as i32 && !is_conversion_supported(src_dcp, dst_dcp) {
            return Err(Error::InvalidArgument);
        }

        // YUV 4:2:0 needs even dimensions.
        let needs_even = matches!(src_dcp, dcp::PixelFormat::I420 | dcp::PixelFormat::Nv12)
            || matches!(dst_dcp, dcp::PixelFormat::I420 | dcp::PixelFormat::Nv12);
        if needs_even && (!w.is_multiple_of(2) || !h.is_multiple_of(2)) {
            return Err(Error::InvalidArgument);
        }

        if w == 0 || h == 0 {
            return Err(Error::InvalidArgument);
        }

        Ok(Self {
            src_format: src,
            dst_format: dst,
            width: w,
            height: h,
            src_dcp,
            dst_dcp,
        })
    }

    /// Returns `true` when source and destination formats are the same (no
    /// conversion needed).
    pub fn is_noop(&self) -> bool {
        self.src_dcp as i32 == self.dst_dcp as i32
    }

    /// Convert a source video `Frame` to the destination pixel format.
    ///
    /// All frame metadata (pts, duration, time_base, flags, side_data, etc.)
    /// is preserved.  The video-specific fields (picture_type, color_range,
    /// color_space, sample_aspect_ratio, crop) are copied from the source.
    ///
    /// Returns `Error::InvalidData` if the frame dimensions do not match the
    /// converter or if the frame is not a video frame.
    pub fn convert(&self, src: &Frame) -> Result<Frame> {
        let video = src.video().ok_or(Error::InvalidData)?;

        if video.width != self.width || video.height != self.height {
            return Err(Error::InvalidData);
        }
        if video.format as i32 != self.src_format as i32 {
            return Err(Error::InvalidData);
        }

        // Noop fast path — just clone. Also handles formats sharing one dcp
        // layout (yuvj420p -> yuv420p): the range lives in the frame metadata,
        // so copying planes preserves full-range pixel values.
        if self.is_noop() || self.src_dcp as i32 == self.dst_dcp as i32 {
            let mut out = src.clone();
            if let Some(v) = out.video_mut() {
                v.format = self.dst_format;
            }
            return Ok(out);
        }

        if matches!(
            (self.src_dcp, self.dst_dcp),
            (dcp::PixelFormat::I422, dcp::PixelFormat::I444)
        ) {
            return self.convert_i422_to_i444(video, src);
        }

        if matches!(
            (self.src_dcp, self.dst_dcp),
            (
                dcp::PixelFormat::I420,
                dcp::PixelFormat::I422 | dcp::PixelFormat::I444
            ) | (dcp::PixelFormat::I444, dcp::PixelFormat::I422)
        ) {
            return self.convert_yuv_planar_chroma(video, src);
        }

        if self.dst_dcp as i32 == dcp::PixelFormat::I422 as i32
            && matches!(
                self.src_dcp,
                dcp::PixelFormat::Bgr | dcp::PixelFormat::Bgra | dcp::PixelFormat::Argb
            )
        {
            return self.convert_rgb_to_i422(src);
        }

        // Build dcp ImageFormats.
        let src_cs = dcp_color_space(self.src_dcp, video.color_space, video.color_range);
        let dst_cs = dcp_color_space(self.dst_dcp, video.color_space, video.color_range);

        let src_img_fmt = dcp::ImageFormat {
            pixel_format: self.src_dcp,
            color_space: src_cs,
            num_planes: dcp_num_planes(self.src_dcp),
        };

        let dst_img_fmt = dcp::ImageFormat {
            pixel_format: self.dst_dcp,
            color_space: dst_cs,
            num_planes: dcp_num_planes(self.dst_dcp),
        };

        // Collect source plane byte slices.
        let expected_planes = dcp_num_planes(self.src_dcp) as usize;
        let src_refs = self.extract_src_planes(video)?;

        // Collect source strides (only for the planes we actually use).
        let src_strides: Vec<usize> = video.planes[..expected_planes]
            .iter()
            .map(|p| p.linesize)
            .collect();

        // Allocate destination buffers.
        let dst_num_planes = dcp_num_planes(self.dst_dcp) as usize;
        let mut dst_sizes = vec![0usize; dst_num_planes];
        dcp::get_buffers_size(self.width, self.height, &dst_img_fmt, None, &mut dst_sizes)
            .map_err(|_| Error::InvalidArgument)?;

        let mut dst_bufs: Vec<Vec<u8>> = dst_sizes.iter().map(|&sz| vec![0u8; sz]).collect();

        // Build mutable slice references for dcp.
        let mut dst_slices: Vec<&mut [u8]> =
            dst_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();

        dcp::convert_image(
            self.width,
            self.height,
            &src_img_fmt,
            Some(&src_strides),
            &src_refs,
            &dst_img_fmt,
            None,
            &mut dst_slices,
        )
        .map_err(|e| Error::Other(format!("dcp convert_image failed: {e}")))?;

        // Build output frame.
        let dst_planes: Vec<FramePlane> = dst_bufs
            .into_iter()
            .enumerate()
            .map(|(i, buf)| {
                let linesize = self.compute_dst_linesize(i);
                FramePlane {
                    buffer: Buffer::from_slice(&buf),
                    offset: 0,
                    linesize,
                }
            })
            .collect();

        let dst_video = VideoFrameData {
            planes: dst_planes,
            width: self.width,
            height: self.height,
            format: self.dst_format,
            picture_type: video.picture_type,
            color_range: video.color_range,
            color_space: video.color_space,
            color_primaries: video.color_primaries,
            color_trc: video.color_trc,
            chroma_location: video.chroma_location,
            sample_aspect_ratio: video.sample_aspect_ratio,
            crop_top: video.crop_top,
            crop_bottom: video.crop_bottom,
            crop_left: video.crop_left,
            crop_right: video.crop_right,
        };

        Ok(Frame {
            data: FrameData::Video(dst_video),
            pts: src.pts,
            pkt_dts: src.pkt_dts,
            best_effort_timestamp: src.best_effort_timestamp,
            duration: src.duration,
            time_base: src.time_base,
            flags: src.flags,
            repeat_pict: src.repeat_pict,
            metadata: src.metadata.clone(),
            side_data: src.side_data.clone(),
        })
    }

    /// Horizontal chroma duplication from 4:2:2 to 4:4:4.
    ///
    /// dcv has no I422 RGB converters, so 4:2:2 input reaches RGB through
    /// 4:4:4: luma is copied unchanged and each chroma sample is repeated
    /// twice on its row (nearest-neighbour site replication, matching
    /// libswscale's `sws_doChromaInputFilter` for chroma upsampling).
    /// Odd-width 4:2:2 keeps the last chroma sample for the final unpaired
    /// luma column instead of rejecting the frame.
    fn convert_i422_to_i444(&self, video: &VideoFrameData, src: &Frame) -> Result<Frame> {
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let w = self.width as usize;
        let chroma_w = w.div_ceil(2);
        let h = self.height as usize;
        let mut planes = Vec::with_capacity(3);
        for (idx, plane) in video.planes[..3].iter().enumerate() {
            let data = plane.buffer.data();
            if plane.offset >= data.len() {
                return Err(Error::InvalidData);
            }
            let src_data = &data[plane.offset..];
            let linesize = plane.linesize;
            if idx == 0 {
                let y_size = linesize * h;
                if src_data.len() < y_size {
                    return Err(Error::InvalidData);
                }
                planes.push(FramePlane {
                    buffer: Buffer::from_slice(&src_data[..y_size]),
                    offset: 0,
                    linesize,
                });
            } else {
                let needed = (h - 1) * linesize + chroma_w;
                if src_data.len() < needed {
                    return Err(Error::InvalidData);
                }
                let mut out = vec![0u8; w * h];
                for row in 0..h {
                    let src_row = &src_data[row * linesize..row * linesize + chroma_w];
                    for (col, &sample) in src_row.iter().enumerate() {
                        let x0 = col * 2;
                        out[row * w + x0] = sample;
                        let x1 = x0 + 1;
                        if x1 < w {
                            out[row * w + x1] = sample;
                        }
                    }
                }
                planes.push(FramePlane {
                    buffer: Buffer::from_slice(&out),
                    offset: 0,
                    linesize: w,
                });
            }
        }
        let dst_video = VideoFrameData {
            planes,
            width: self.width,
            height: self.height,
            format: self.dst_format,
            picture_type: video.picture_type,
            color_range: video.color_range,
            color_space: video.color_space,
            color_primaries: video.color_primaries,
            color_trc: video.color_trc,
            chroma_location: video.chroma_location,
            sample_aspect_ratio: video.sample_aspect_ratio,
            crop_top: video.crop_top,
            crop_bottom: video.crop_bottom,
            crop_left: video.crop_left,
            crop_right: video.crop_right,
        };
        Ok(Frame {
            data: FrameData::Video(dst_video),
            pts: src.pts,
            pkt_dts: src.pkt_dts,
            best_effort_timestamp: src.best_effort_timestamp,
            duration: src.duration,
            time_base: src.time_base,
            flags: src.flags,
            repeat_pict: src.repeat_pict,
            metadata: src.metadata.clone(),
            side_data: src.side_data.clone(),
        })
    }

    /// RGB (Bgr/Bgra/Argb) to I422 via dcv's native RGB -> I444 conversion
    /// followed by planar horizontal chroma decimation.
    ///
    /// Avoids a 4:2:0 intermediate so chroma is subsampled once (horizontally)
    /// instead of twice and odd frame dimensions are accepted. The RGB->YUV
    /// matrix and range follow `dcp_color_space` for the input frame's
    /// `color_range`, identical to `Bgr24 -> Yuvj444p`.
    fn convert_rgb_to_i422(&self, src: &Frame) -> Result<Frame> {
        let to_444 = Self {
            src_format: self.src_format,
            dst_format: PixelFormat::Yuvj444p,
            width: self.width,
            height: self.height,
            src_dcp: self.src_dcp,
            dst_dcp: dcp::PixelFormat::I444,
        };
        let intermediate = to_444.convert(src)?;
        let to_422 = Self {
            src_format: PixelFormat::Yuvj444p,
            dst_format: self.dst_format,
            width: self.width,
            height: self.height,
            src_dcp: dcp::PixelFormat::I444,
            dst_dcp: dcp::PixelFormat::I422,
        };
        to_422.convert(&intermediate)
    }

    /// Planar chroma resampling between I420, I422 and I444 without an RGB
    /// round trip.
    ///
    /// Luma is copied unchanged into a tightly packed `w*h` plane. Chroma is
    /// resampled by nearest-neighbour site mapping: row/column duplication for
    /// upsampling (`I420 -> I422`, `I420 -> I444`) and even-column decimation
    /// for downsampling (`I444 -> I422`). Like the `I422 -> I444` path and
    /// `Yuv420p <-> Yuvj420p` relabelling, this converts layout only: sample
    /// values and `color_range` metadata are not rescaled between limited and
    /// full JPEG range.
    fn convert_yuv_planar_chroma(&self, video: &VideoFrameData, src: &Frame) -> Result<Frame> {
        use dcp::PixelFormat::{I420, I422, I444};

        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let (src_cw, src_ch) = match self.src_dcp {
            I420 => (w.div_ceil(2), h.div_ceil(2)),
            I444 => (w, h),
            _ => return Err(Error::InvalidArgument),
        };
        let (dst_cw, dst_ch) = match self.dst_dcp {
            I422 => (w.div_ceil(2), h),
            I444 => (w, h),
            _ => return Err(Error::InvalidArgument),
        };

        // Copy luma rows into a tightly packed plane.
        let luma_plane = &video.planes[0];
        let luma_data = luma_plane.buffer.data();
        let src_stride0 = luma_plane.linesize;
        if src_stride0 < w || luma_plane.offset > luma_data.len() {
            return Err(Error::InvalidData);
        }
        let luma_src = &luma_data[luma_plane.offset..];
        if luma_src.len() < (h - 1) * src_stride0 + w {
            return Err(Error::InvalidData);
        }
        let mut y_out = vec![0u8; w * h];
        for row in 0..h {
            y_out[row * w..(row + 1) * w]
                .copy_from_slice(&luma_src[row * src_stride0..row * src_stride0 + w]);
        }

        let mut planes = vec![FramePlane {
            buffer: Buffer::from_slice(&y_out),
            offset: 0,
            linesize: w,
        }];

        for idx in 1..3 {
            let plane = &video.planes[idx];
            let data = plane.buffer.data();
            if plane.linesize < src_cw || plane.offset > data.len() {
                return Err(Error::InvalidData);
            }
            let src_data = &data[plane.offset..];
            if src_data.len() < (src_ch - 1) * plane.linesize + src_cw {
                return Err(Error::InvalidData);
            }
            let mut out = vec![0u8; dst_cw * dst_ch];
            for y in 0..dst_ch {
                let sy = match (self.src_dcp, self.dst_dcp) {
                    (I420, I422 | I444) => y / 2,
                    _ => y,
                }
                .min(src_ch - 1);
                for x in 0..dst_cw {
                    let sx = match (self.src_dcp, self.dst_dcp) {
                        (I420, I444) => x / 2,
                        (I444, I422) => x * 2,
                        _ => x,
                    };
                    out[y * dst_cw + x] = src_data[sy * plane.linesize + sx];
                }
            }
            planes.push(FramePlane {
                buffer: Buffer::from_slice(&out),
                offset: 0,
                linesize: dst_cw,
            });
        }

        let dst_video = VideoFrameData {
            planes,
            width: self.width,
            height: self.height,
            format: self.dst_format,
            picture_type: video.picture_type,
            color_range: video.color_range,
            color_space: video.color_space,
            color_primaries: video.color_primaries,
            color_trc: video.color_trc,
            chroma_location: video.chroma_location,
            sample_aspect_ratio: video.sample_aspect_ratio,
            crop_top: video.crop_top,
            crop_bottom: video.crop_bottom,
            crop_left: video.crop_left,
            crop_right: video.crop_right,
        };
        Ok(Frame {
            data: FrameData::Video(dst_video),
            pts: src.pts,
            pkt_dts: src.pkt_dts,
            best_effort_timestamp: src.best_effort_timestamp,
            duration: src.duration,
            time_base: src.time_base,
            flags: src.flags,
            repeat_pict: src.repeat_pict,
            metadata: src.metadata.clone(),
            side_data: src.side_data.clone(),
        })
    }

    /// Extract source plane byte slices from frame planes, honoring the
    /// `offset` field.
    fn extract_src_planes<'a>(&self, video: &'a VideoFrameData) -> Result<Vec<&'a [u8]>> {
        let expected = dcp_num_planes(self.src_dcp) as usize;
        if video.planes.len() < expected {
            return Err(Error::InvalidData);
        }

        let mut out = Vec::with_capacity(expected);
        for plane in &video.planes[..expected] {
            let data = plane.buffer.data();
            if plane.offset > data.len() {
                return Err(Error::InvalidData);
            }
            out.push(&data[plane.offset..]);
        }
        Ok(out)
    }

    /// Compute the expected linesize for a destination plane.
    fn compute_dst_linesize(&self, plane_idx: usize) -> usize {
        let w = self.width as usize;
        match self.dst_dcp {
            dcp::PixelFormat::Argb | dcp::PixelFormat::Bgra | dcp::PixelFormat::Rgba => w * 4,
            dcp::PixelFormat::Rgb | dcp::PixelFormat::Bgr => w * 3,
            dcp::PixelFormat::I420 | dcp::PixelFormat::I444 | dcp::PixelFormat::I422 => {
                if plane_idx == 0 {
                    w
                } else {
                    // Chroma width: same as luma for I444, half for I422/I420.
                    match self.dst_dcp {
                        dcp::PixelFormat::I444 => w,
                        _ => w.div_ceil(2),
                    }
                }
            }
            dcp::PixelFormat::Nv12 => {
                if plane_idx == 0 {
                    w
                } else {
                    // Interleaved UV, same width as luma in bytes.
                    w
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience function
// ---------------------------------------------------------------------------

/// One-shot conversion: finds a conversion chain and converts a single frame.
///
/// The chain has a single step when the backend supports the pair directly and
/// goes through intermediate formats (e.g. RGB -> BGRA -> I420) otherwise.
pub fn convert_frame(src: &Frame, dst_format: PixelFormat) -> Result<Frame> {
    let video = src.video().ok_or(Error::InvalidData)?;
    let path = conversion_path(video.format, dst_format).ok_or(Error::InvalidArgument)?;
    let mut frame = src.clone();
    for step in path.into_iter().skip(1) {
        let video = frame.video().ok_or(Error::InvalidData)?;
        let conv = Converter::new(video.format, step, video.width, video.height)?;
        frame = conv.convert(&frame)?;
    }
    Ok(frame)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::frame::{ColorRange, ColorSpace, FrameFlags, PictureType};
    use oxmpeg_core::metadata::Metadata;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_core::timestamp::NOPTS_VALUE;

    /// Helper: build a minimal I420 frame with solid-color Y/U/V data.
    fn make_i420_frame(w: u32, h: u32, y_val: u8, u_val: u8, v_val: u8) -> Frame {
        let y_size = (w as usize) * (h as usize);
        let uv_w = (w as usize).div_ceil(2);
        let uv_h = (h as usize).div_ceil(2);
        let uv_size = uv_w * uv_h;

        let y_buf = Buffer::from_slice(&vec![y_val; y_size]);
        let u_buf = Buffer::from_slice(&vec![u_val; uv_size]);
        let v_buf = Buffer::from_slice(&vec![v_val; uv_size]);

        let planes = vec![
            FramePlane {
                buffer: y_buf,
                offset: 0,
                linesize: w as usize,
            },
            FramePlane {
                buffer: u_buf,
                offset: 0,
                linesize: uv_w,
            },
            FramePlane {
                buffer: v_buf,
                offset: 0,
                linesize: uv_w,
            },
        ];

        Frame {
            data: FrameData::Video(VideoFrameData {
                planes,
                width: w,
                height: h,
                format: PixelFormat::Yuv420p,
                picture_type: PictureType::I,
                color_range: ColorRange::Mpeg,
                color_space: ColorSpace::Bt709,
                color_primaries: oxmpeg_core::ColorPrimaries::default(),
                color_trc: oxmpeg_core::ColorTransferCharacteristic::default(),
                chroma_location: oxmpeg_core::ChromaLocation::default(),
                sample_aspect_ratio: Rational::new(1, 1),
                crop_top: 0,
                crop_bottom: 0,
                crop_left: 0,
                crop_right: 0,
            }),
            pts: 42,
            pkt_dts: NOPTS_VALUE,
            best_effort_timestamp: NOPTS_VALUE,
            duration: 1024,
            time_base: Rational::new(1, 44100),
            flags: FrameFlags::KEY,
            repeat_pict: 0,
            metadata: Metadata::new(),
            side_data: Vec::new(),
        }
    }

    #[test]
    fn noop_same_format() {
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Yuv420p, 4, 2).unwrap();
        assert!(conv.is_noop());
    }

    #[test]
    fn noop_different_format() {
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 4, 2).unwrap();
        assert!(!conv.is_noop());
    }

    #[test]
    fn unsupported_format_pair() {
        // Gray8 is not mappable to a dcp pixel format.
        let result = Converter::new(PixelFormat::Gray8, PixelFormat::Rgb24, 4, 2);
        assert!(result.is_err());
    }

    #[test]
    fn odd_dimensions_rejected_for_yuv420() {
        let result = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 3, 2);
        assert!(result.is_err());
        let result = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 4, 3);
        assert!(result.is_err());
    }

    #[test]
    fn zero_dimensions_rejected() {
        let result = Converter::new(PixelFormat::Rgb24, PixelFormat::Bgra, 0, 4);
        assert!(result.is_err());
    }

    #[test]
    fn i420_to_rgb24_4x2() {
        // BT.601 limited range:
        // Y=16 U=128 V=128 → R=0 G=0 B=0 (black)
        let src = make_i420_frame(4, 2, 16, 128, 128);
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 4, 2).unwrap();
        let dst = conv.convert(&src).unwrap();

        let video = dst.video().unwrap();
        assert_eq!(video.format, PixelFormat::Rgb24);
        assert_eq!(video.width, 4);
        assert_eq!(video.height, 2);
        assert_eq!(video.planes.len(), 1);

        // All RGB pixels should be near-black.
        let data = video.planes[0].buffer.data();
        let expected_size = 4 * 2 * 3; // w * h * 3 bytes per pixel
        assert!(data.len() >= expected_size);
        for (i, &byte) in data.iter().enumerate().take(expected_size) {
            // Allow small rounding tolerance (dcp uses integer approximation).
            assert!(byte <= 2, "pixel byte {i} = {byte}, expected near 0",);
        }
    }

    #[test]
    fn i420_to_rgb24_white() {
        // BT.601 limited range:
        // Y=235 U=128 V=128 → R=255 G=255 B=255 (white)
        let src = make_i420_frame(4, 2, 235, 128, 128);

        // Use BT.601 instead of BT.709 for this test — the make_i420_frame
        // helper sets Bt709 but we can override.
        let mut src = src;
        if let Some(v) = src.video_mut() {
            v.color_space = ColorSpace::Smpte170m; // BT.601
        }

        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 4, 2).unwrap();
        let dst = conv.convert(&src).unwrap();
        let video = dst.video().unwrap();
        let data = video.planes[0].buffer.data();

        for (i, &byte) in data.iter().enumerate().take(4 * 2 * 3) {
            assert!(byte >= 253, "pixel byte {i} = {byte}, expected near 255",);
        }
    }

    #[test]
    fn metadata_preserved() {
        let src = make_i420_frame(4, 2, 16, 128, 128);
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 4, 2).unwrap();
        let dst = conv.convert(&src).unwrap();

        assert_eq!(dst.pts, 42);
        assert_eq!(dst.duration, 1024);
        assert_eq!(dst.time_base, Rational::new(1, 44100));
        assert_eq!(dst.flags, FrameFlags::KEY);

        let video = dst.video().unwrap();
        assert_eq!(video.picture_type, PictureType::I);
        assert_eq!(video.color_range, ColorRange::Mpeg);
        assert_eq!(video.color_space, ColorSpace::Bt709);
        assert_eq!(video.sample_aspect_ratio, Rational::new(1, 1));
    }

    #[test]
    fn dimension_mismatch_rejected() {
        let src = make_i420_frame(4, 2, 16, 128, 128);
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Rgb24, 8, 4).unwrap();
        let result = conv.convert(&src);
        assert!(result.is_err());
    }

    #[test]
    fn convert_frame_convenience() {
        let src = make_i420_frame(4, 2, 16, 128, 128);
        let dst = convert_frame(&src, PixelFormat::Rgba).unwrap();
        let video = dst.video().unwrap();
        assert_eq!(video.format, PixelFormat::Rgba);
        // RGBA: 4 bytes per pixel, single plane.
        assert_eq!(video.planes.len(), 1);
        assert!(video.planes[0].buffer.data().len() >= 4 * 2 * 4);
    }

    #[test]
    fn noop_convert_preserves_data() {
        let src = make_i420_frame(4, 2, 100, 50, 200);
        let conv = Converter::new(PixelFormat::Yuv420p, PixelFormat::Yuv420p, 4, 2).unwrap();
        let dst = conv.convert(&src).unwrap();

        let sv = src.video().unwrap();
        let dv = dst.video().unwrap();
        assert_eq!(sv.planes.len(), dv.planes.len());
        for (sp, dp) in sv.planes.iter().zip(dv.planes.iter()) {
            assert_eq!(
                &sp.buffer.data()[sp.offset..],
                &dp.buffer.data()[dp.offset..]
            );
        }
    }

    #[test]
    fn conversion_path_prefers_direct_conversions() {
        assert_eq!(
            conversion_path(PixelFormat::Yuv420p, PixelFormat::Rgb24),
            Some(vec![PixelFormat::Yuv420p, PixelFormat::Rgb24])
        );
        assert_eq!(
            conversion_path(PixelFormat::Bgr24, PixelFormat::Yuv420p),
            Some(vec![PixelFormat::Bgr24, PixelFormat::Yuv420p])
        );
        assert_eq!(
            conversion_path(PixelFormat::Nv12, PixelFormat::Nv12),
            Some(vec![PixelFormat::Nv12])
        );
    }

    #[test]
    fn conversion_path_chains_unsupported_pairs() {
        // dcv has no RGB -> I420, but RGB -> BGRA -> I420 works.
        let path = conversion_path(PixelFormat::Rgb24, PixelFormat::Yuv420p).expect("path");
        assert_eq!(path.first(), Some(&PixelFormat::Rgb24));
        assert_eq!(path.last(), Some(&PixelFormat::Yuv420p));
        assert!(path.len() >= 3, "{path:?}");
        assert_eq!(path[1], PixelFormat::Bgra);
    }

    #[test]
    fn full_range_jpeg_yuv_converts_to_rgba() {
        // Full-range JPEG YUV uses the I420 layout with ColorRange::Jpeg;
        // dcv's Bt601FR color space converts it straight to packed RGBA.
        assert_eq!(
            conversion_path(PixelFormat::Yuvj420p, PixelFormat::Rgba),
            Some(vec![PixelFormat::Yuvj420p, PixelFormat::Rgba])
        );
        let w = 4u32;
        let h = 2u32;
        let mut frame = make_i420_frame(w, h, 255, 128, 128);
        let video = frame.video_mut().unwrap();
        video.format = PixelFormat::Yuvj420p;
        video.color_range = ColorRange::Jpeg;
        let dst = convert_frame(&frame, PixelFormat::Rgba).unwrap();
        let dv = dst.video().unwrap();
        assert_eq!(dv.format, PixelFormat::Rgba);
        let data = dv.planes[0].buffer.data();
        assert!(
            data[0..3].iter().all(|&b| b >= 250),
            "full-range white: {data:?}"
        );
        assert_eq!(data[3], 255, "opaque alpha");
    }

    #[test]
    fn full_range_jpeg_422_converts_to_rgba() {
        assert!(conversion_path(PixelFormat::Yuvj422p, PixelFormat::Rgba).is_some());
        let w = 4u32;
        let h = 2u32;
        let mut frame = make_i420_frame(w, h, 255, 128, 128);
        let video = frame.video_mut().unwrap();
        video.format = PixelFormat::Yuvj422p;
        video.color_range = ColorRange::Jpeg;
        // 4:2:2 has full-height chroma planes at half luma width.
        video.planes[1] = FramePlane {
            buffer: Buffer::from_slice(&vec![128u8; (w / 2) as usize * h as usize]),
            offset: 0,
            linesize: (w / 2) as usize,
        };
        video.planes[2] = FramePlane {
            buffer: Buffer::from_slice(&vec![128u8; (w / 2) as usize * h as usize]),
            offset: 0,
            linesize: (w / 2) as usize,
        };
        let dst = convert_frame(&frame, PixelFormat::Rgba).unwrap();
        let dv = dst.video().unwrap();
        assert_eq!(dv.format, PixelFormat::Rgba);
        let data = dv.planes[0].buffer.data();
        assert!(data[0..3].iter().all(|&b| b >= 250), "white: {data:?}");
    }

    #[test]
    fn odd_width_jpeg_422_converts_to_rgba() {
        // Odd-width 4:2:2 comes from JPEGs with odd dimensions; the last
        // chroma sample covers the unpaired luma column.
        assert!(conversion_path(PixelFormat::Yuvj422p, PixelFormat::Rgba).is_some());
        let w = 5u32;
        let h = 2u32;
        let chroma_w = w.div_ceil(2) as usize; // 3
        let mut frame = make_i420_frame(6, h, 255, 128, 128);
        let video = frame.video_mut().unwrap();
        video.width = w;
        video.format = PixelFormat::Yuvj422p;
        video.color_range = ColorRange::Jpeg;
        video.planes[0] = FramePlane {
            buffer: Buffer::from_slice(&vec![255u8; w as usize * h as usize]),
            offset: 0,
            linesize: w as usize,
        };
        video.planes[1] = FramePlane {
            buffer: Buffer::from_slice(&vec![128u8; chroma_w * h as usize]),
            offset: 0,
            linesize: chroma_w,
        };
        video.planes[2] = FramePlane {
            buffer: Buffer::from_slice(&vec![128u8; chroma_w * h as usize]),
            offset: 0,
            linesize: chroma_w,
        };
        let dst = convert_frame(&frame, PixelFormat::Rgba).unwrap();
        let dv = dst.video().unwrap();
        assert_eq!(dv.format, PixelFormat::Rgba);
        assert_eq!((dv.width, dv.height), (w, h));
        let data = dv.planes[0].buffer.data();
        // Full-range white stays white, including the last (odd) column.
        for px in 0..(w as usize * h as usize) {
            let off = px * 4;
            assert!(
                data[off..off + 3].iter().all(|&b| b >= 250),
                "pixel {px}: {:?}",
                &data[off..off + 4]
            );
            assert_eq!(data[off + 3], 255, "alpha pixel {px}");
        }
    }

    #[test]
    fn conversion_path_rejects_unknown_formats() {
        assert_eq!(
            conversion_path(PixelFormat::Gray8, PixelFormat::Rgb24),
            None
        );
        assert_eq!(
            conversion_path(PixelFormat::Rgb24, PixelFormat::Gray8),
            None
        );
    }

    #[test]
    fn convert_frame_chains_to_yuv420p() {
        // A solid RGB frame converts to YUV 4:2:0 through an intermediate
        // format; the result must have the I420 plane layout.
        let w = 4u32;
        let h = 2u32;
        let data = vec![255u8; (w * h * 3) as usize];
        let mut frame = make_i420_frame(w, h, 0, 0, 0);
        {
            let video = frame.video_mut().unwrap();
            video.format = PixelFormat::Rgb24;
            video.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: (w * 3) as usize,
            }];
        }
        let dst = convert_frame(&frame, PixelFormat::Yuv420p).unwrap();
        let video = dst.video().unwrap();
        assert_eq!(video.format, PixelFormat::Yuv420p);
        assert_eq!(video.planes.len(), 3);
        assert_eq!((video.width, video.height), (w, h));
    }

    #[test]
    fn convert_frame_yuvj420p_to_yuv420p_is_format_tag_noop() {
        // Yuvj420p and Yuv420p share the same I420 layout. The converter must
        // not reject this pair (conversion_path reports it) and must preserve
        // the full-range sample values instead of rescaling.
        let mut src = make_i420_frame(4, 4, 200, 100, 150);
        src.video_mut().unwrap().format = PixelFormat::Yuvj420p;
        src.video_mut().unwrap().color_range = ColorRange::Jpeg;
        let dst = convert_frame(&src, PixelFormat::Yuv420p).unwrap();
        let v = dst.video().unwrap();
        assert_eq!(v.format, PixelFormat::Yuv420p);
        assert_eq!(v.color_range, ColorRange::Jpeg);
        assert_eq!(&v.planes[0].buffer.data()[..4], &[200, 200, 200, 200]);
        assert_eq!(&v.planes[1].buffer.data()[..4], &[100, 100, 100, 100]);
        assert_eq!(&v.planes[2].buffer.data()[..4], &[150, 150, 150, 150]);
    }

    #[test]
    fn convert_frame_yuv420p_to_yuvj420p_is_format_tag_noop() {
        let src = make_i420_frame(4, 4, 16, 128, 128);
        let dst = convert_frame(&src, PixelFormat::Yuvj420p).unwrap();
        let v = dst.video().unwrap();
        assert_eq!(v.format, PixelFormat::Yuvj420p);
        assert_eq!(v.color_range, ColorRange::Mpeg);
        assert_eq!(&v.planes[0].buffer.data()[..4], &[16, 16, 16, 16]);
    }

    /// Build a 3-plane planar YUV frame with tightly packed rows and a
    /// deterministic gradient in Y, U and V.
    fn make_planar_yuv_frame(format: PixelFormat, w: u32, h: u32, range: ColorRange) -> Frame {
        let (cw, ch) = match format {
            PixelFormat::Yuv420p | PixelFormat::Yuvj420p => (w.div_ceil(2), h.div_ceil(2)),
            PixelFormat::Yuv422p | PixelFormat::Yuvj422p => (w.div_ceil(2), h),
            PixelFormat::Yuv444p | PixelFormat::Yuvj444p => (w, h),
            _ => unreachable!("not planar YUV"),
        };
        let (w, h) = (w as usize, h as usize);
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; cw as usize * ch as usize];
        let mut v = vec![0u8; cw as usize * ch as usize];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = ((row * 7 + col * 3 + 16) % 220) as u8;
            }
        }
        for row in 0..ch as usize {
            for col in 0..cw as usize {
                u[row * cw as usize + col] = ((row * 11 + col * 5 + 40) % 200) as u8;
                v[row * cw as usize + col] = ((row * 13 + col * 9 + 60) % 180) as u8;
            }
        }
        let planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw as usize,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw as usize,
            },
        ];
        let mut frame = make_i420_frame(4, 2, 0, 128, 128);
        frame.data = FrameData::Video(VideoFrameData {
            planes,
            width: w as u32,
            height: h as u32,
            format,
            picture_type: PictureType::I,
            color_range: range,
            color_space: ColorSpace::Smpte170m,
            color_primaries: oxmpeg_core::ColorPrimaries::default(),
            color_trc: oxmpeg_core::ColorTransferCharacteristic::default(),
            chroma_location: oxmpeg_core::ChromaLocation::default(),
            sample_aspect_ratio: Rational::new(1, 1),
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
        });
        frame
    }

    fn make_rgb_pattern_frame(w: u32, h: u32, range: ColorRange) -> Frame {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 17 + y * 5 + 20) % 256) as u8);
                rgb.push(((x * 7 + y * 19 + 60) % 256) as u8);
                rgb.push(((x * 11 + y * 13 + 100) % 256) as u8);
            }
        }
        let mut frame = make_i420_frame(4, 2, 0, 128, 128);
        frame.data = FrameData::Video(VideoFrameData {
            planes: vec![FramePlane {
                buffer: Buffer::from_slice(&rgb),
                offset: 0,
                linesize: (w * 3) as usize,
            }],
            width: w,
            height: h,
            format: PixelFormat::Rgb24,
            picture_type: PictureType::I,
            color_range: range,
            color_space: ColorSpace::Smpte170m,
            color_primaries: oxmpeg_core::ColorPrimaries::default(),
            color_trc: oxmpeg_core::ColorTransferCharacteristic::default(),
            chroma_location: oxmpeg_core::ChromaLocation::default(),
            sample_aspect_ratio: Rational::new(1, 1),
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
        });
        frame
    }

    #[test]
    fn conversion_paths_into_yuvj422p_and_yuvj444p_exist() {
        for src in [
            PixelFormat::Yuv420p,
            PixelFormat::Yuvj420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuvj422p,
            PixelFormat::Yuv444p,
            PixelFormat::Yuvj444p,
            PixelFormat::Rgb24,
            PixelFormat::Bgr24,
            PixelFormat::Bgra,
            PixelFormat::Argb,
        ] {
            for dst in [PixelFormat::Yuvj422p, PixelFormat::Yuvj444p] {
                assert!(
                    conversion_path(src, dst).is_some(),
                    "missing path {src:?} -> {dst:?}"
                );
            }
        }
        assert_eq!(
            conversion_path(PixelFormat::Yuv420p, PixelFormat::Yuvj422p),
            Some(vec![PixelFormat::Yuv420p, PixelFormat::Yuvj422p])
        );
        assert_eq!(
            conversion_path(PixelFormat::Yuvj444p, PixelFormat::Yuvj422p),
            Some(vec![PixelFormat::Yuvj444p, PixelFormat::Yuvj422p])
        );
        assert_eq!(
            conversion_path(PixelFormat::Bgr24, PixelFormat::Yuvj422p),
            Some(vec![PixelFormat::Bgr24, PixelFormat::Yuvj422p])
        );
        assert_eq!(
            conversion_path(PixelFormat::Bgr24, PixelFormat::Yuvj444p),
            Some(vec![PixelFormat::Bgr24, PixelFormat::Yuvj444p])
        );
    }

    #[test]
    fn convert_yuv420p_to_yuvj422p_and_yuvj444p_even_dims() {
        let src = make_planar_yuv_frame(PixelFormat::Yuv420p, 6, 4, ColorRange::Mpeg);
        let dst422 = convert_frame(&src, PixelFormat::Yuvj422p).unwrap();
        let v422 = dst422.video().unwrap();
        assert_eq!(v422.format, PixelFormat::Yuvj422p);
        assert_eq!(v422.planes.len(), 3);
        assert_eq!(v422.planes[0].buffer.data().len(), 24);
        assert_eq!(v422.planes[1].buffer.data().len(), 12);
        assert_eq!(v422.planes[2].buffer.data().len(), 12);
        assert_eq!(v422.planes[1].linesize, 3);
        let sv = src.video().unwrap();
        assert_eq!(
            v422.planes[0].buffer.data(),
            sv.planes[0].buffer.data(),
            "luma unchanged"
        );
        // 4:2:0 -> 4:2:2 duplicates each chroma row twice.
        let u_out = v422.planes[1].buffer.data();
        let u_in = sv.planes[1].buffer.data();
        for y in 0..4 {
            assert_eq!(
                &u_out[y * 3..(y + 1) * 3],
                &u_in[(y / 2) * 3..(y / 2 + 1) * 3]
            );
        }

        let dst444 = convert_frame(&src, PixelFormat::Yuvj444p).unwrap();
        let v444 = dst444.video().unwrap();
        assert_eq!(v444.format, PixelFormat::Yuvj444p);
        assert_eq!(v444.planes.len(), 3);
        for p in &v444.planes {
            assert_eq!(p.buffer.data().len(), 24);
        }
        let u444 = v444.planes[1].buffer.data();
        assert_eq!(u444[0], u444[1], "horizontal chroma duplicated");
        assert_eq!(&u444[0..6], &u444[6..12], "vertical chroma row duplicated");
    }

    #[test]
    fn convert_yuvj444p_and_rgb_to_yuvj422p_odd_dims() {
        for (w, h) in [(5u32, 3u32), (4, 2)] {
            let cw = (w.div_ceil(2)) as usize;
            let (wi, hi) = (w as usize, h as usize);

            let src444 = make_planar_yuv_frame(PixelFormat::Yuvj444p, w, h, ColorRange::Jpeg);
            let dst422 = convert_frame(&src444, PixelFormat::Yuvj422p).unwrap();
            let v422 = dst422.video().unwrap();
            assert_eq!(v422.format, PixelFormat::Yuvj422p);
            assert_eq!(v422.planes[0].buffer.data().len(), wi * hi);
            assert_eq!(v422.planes[1].buffer.data().len(), cw * hi);
            assert_eq!(v422.planes[2].buffer.data().len(), cw * hi);
            assert_eq!(v422.planes[1].linesize, cw);
            let u_in = &src444.video().unwrap().planes[1].buffer.data();
            let u_out = v422.planes[1].buffer.data();
            for y in 0..hi {
                for x in 0..cw {
                    assert_eq!(u_out[y * cw + x], u_in[y * wi + 2 * x]);
                }
            }

            let dst444_noop = convert_frame(&src444, PixelFormat::Yuvj444p).unwrap();
            assert_eq!(dst444_noop.video().unwrap().format, PixelFormat::Yuvj444p);

            for src in [make_rgb_pattern_frame(w, h, ColorRange::Jpeg), {
                let mut f = make_rgb_pattern_frame(w, h, ColorRange::Jpeg);
                f.video_mut().unwrap().format = PixelFormat::Bgr24;
                f.video_mut().unwrap().planes[0].buffer =
                    Buffer::from_slice(&rgb_to_bgr_bytes(w, h));
                f
            }] {
                let d422 = convert_frame(&src, PixelFormat::Yuvj422p).unwrap();
                let dv = d422.video().unwrap();
                assert_eq!(dv.format, PixelFormat::Yuvj422p);
                assert_eq!(dv.planes[0].buffer.data().len(), wi * hi);
                assert_eq!(dv.planes[1].buffer.data().len(), cw * hi);
                assert_eq!(dv.planes[2].buffer.data().len(), cw * hi);

                let d444 = convert_frame(&src, PixelFormat::Yuvj444p).unwrap();
                let dv = d444.video().unwrap();
                assert_eq!(dv.format, PixelFormat::Yuvj444p);
                for p in &dv.planes {
                    assert_eq!(p.buffer.data().len(), wi * hi);
                }
            }
        }
    }

    fn rgb_to_bgr_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let b = ((x * 11 + y * 13 + 100) % 256) as u8;
                let g = ((x * 7 + y * 19 + 60) % 256) as u8;
                let r = ((x * 17 + y * 5 + 20) % 256) as u8;
                out.extend_from_slice(&[b, g, r]);
            }
        }
        out
    }

    #[test]
    fn yuvj422p_matches_host_ffmpeg_structure_and_reports_diff() {
        use std::path::Path;
        use std::process::Command;

        let ffmpeg = Path::new("/usr/bin/ffmpeg");
        if !ffmpeg.exists() {
            eprintln!("skipping FFmpeg cross-check: /usr/bin/ffmpeg not found");
            return;
        }

        let (w, h) = (16u32, 16u32);
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-scale-yuvj-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let src = make_rgb_pattern_frame(w, h, ColorRange::Jpeg);
        let rgb_bytes = src.video().unwrap().planes[0].buffer.data();
        let rgb_path = dir.join("pat.rgb");
        std::fs::write(&rgb_path, rgb_bytes).unwrap();

        for (fmt_name, pf, cw, ch) in [
            ("yuvj422p", PixelFormat::Yuvj422p, 8usize, 16usize),
            ("yuvj444p", PixelFormat::Yuvj444p, 16usize, 16usize),
        ] {
            let out_path = dir.join(format!("out_{fmt_name}.yuv"));
            let status = Command::new(ffmpeg)
                .args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                ])
                .arg("-s")
                .arg(format!("{w}x{h}"))
                .arg("-i")
                .arg(&rgb_path)
                .args([
                    "-vf",
                    "scale=in_color_matrix=bt601:out_color_matrix=bt601",
                    "-pix_fmt",
                    fmt_name,
                    "-f",
                    "rawvideo",
                ])
                .arg(&out_path)
                .status()
                .expect("run ffmpeg");
            assert!(status.success(), "ffmpeg failed for {fmt_name}");

            let ff = std::fs::read(&out_path).unwrap();
            let (wi, hi) = (w as usize, h as usize);
            let expected_len = wi * hi + 2 * cw * ch;
            assert_eq!(
                ff.len(),
                expected_len,
                "ffmpeg rawvideo must be tightly packed"
            );

            let dst = convert_frame(&src, pf).unwrap();
            let dv = dst.video().unwrap();
            assert_eq!(dv.format, pf);
            assert_eq!(dv.planes[0].buffer.data().len(), wi * hi);
            assert_eq!(dv.planes[1].buffer.data().len(), cw * ch);
            assert_eq!(dv.planes[2].buffer.data().len(), cw * ch);
            assert_eq!(dv.planes[0].linesize, wi);
            assert_eq!(dv.planes[1].linesize, cw);
            assert_eq!(dv.planes[2].linesize, cw);

            let y_min = ff[..wi * hi].iter().min().copied().unwrap();
            let y_max = ff[..wi * hi].iter().max().copied().unwrap();
            assert!(
                y_min >= 16 && y_max > 100,
                "Y range sanity: {y_min}..{y_max}"
            );

            let mut summary = Vec::new();
            for (plane, (off, len)) in [
                (0usize, (0usize, wi * hi)),
                (1, (wi * hi, cw * ch)),
                (2, (wi * hi + cw * ch, cw * ch)),
            ] {
                let a = dv.planes[plane].buffer.data();
                let b = &ff[off..off + len];
                let mut max_diff = 0i32;
                let mut sum_diff = 0u64;
                for (x, y) in a.iter().zip(b.iter()) {
                    let d = (*x as i32 - *y as i32).abs();
                    max_diff = max_diff.max(d);
                    sum_diff += d as u64;
                }
                let mean = sum_diff as f64 / len as f64;
                summary.push(format!("plane{plane}: max={max_diff} mean={mean:.4}"));
            }
            eprintln!("{fmt_name} vs ffmpeg n9.1: {}", summary.join(", "));
            // Both use the full-range BT.601 matrix; luma must agree closely.
            let luma_sum: u64 = dv.planes[0].buffer.data()[..wi * hi]
                .iter()
                .zip(&ff[..wi * hi])
                .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as u64)
                .sum();
            assert!(
                (luma_sum as f64 / (wi * hi) as f64) < 2.0,
                "luma mean diff too large for {fmt_name}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn limited_422p_444p_conversion_paths_and_noop() {
        // Yuv420p -> Yuv422p / Yuv444p: path must exist and convert_frame must work.
        for dst in [PixelFormat::Yuv422p, PixelFormat::Yuv444p] {
            let path = conversion_path(PixelFormat::Yuv420p, dst).expect("path");
            assert_eq!(*path.first().unwrap(), PixelFormat::Yuv420p);
            assert_eq!(*path.last().unwrap(), dst);

            let src = make_i420_frame(4, 2, 16, 128, 128);
            let out = convert_frame(&src, dst).expect("convert");
            let v = out.video().unwrap();
            assert_eq!(v.format, dst);
            assert_eq!((v.width, v.height), (4, 2));
            assert_eq!(v.planes.len(), 3);
            // Chroma plane sizes follow destination layout.
            let chroma_w = if dst == PixelFormat::Yuv422p { 2 } else { 4 };
            let chroma_h = 2usize;
            assert!(v.planes[0].buffer.data().len() >= 4 * 2);
            assert!(v.planes[1].buffer.data().len() >= chroma_w * chroma_h);
            assert!(v.planes[2].buffer.data().len() >= chroma_w * chroma_h);
            // Black limited-range luma/chroma stays near neutral/black.
            assert!(v.planes[0].buffer.data()[0] <= 18);
            let u = v.planes[1].buffer.data()[0];
            let vv = v.planes[2].buffer.data()[0];
            assert!((126..=130).contains(&u), "U={u}");
            assert!((126..=130).contains(&vv), "V={vv}");
        }

        // Bgra -> Yuv422p must be reachable via conversion_path/convert_frame.
        let mut bgra_pixels = Vec::with_capacity(4 * 2 * 4);
        for _ in 0..(4 * 2) {
            bgra_pixels.extend_from_slice(&[40, 60, 200, 255]); // B,G,R,A
        }
        let mut bgra = Frame::new_video(4, 2, PixelFormat::Bgra);
        if let Some(video) = bgra.video_mut() {
            video.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&bgra_pixels),
                offset: 0,
                linesize: 4 * 4,
            }];
        }
        let path =
            conversion_path(PixelFormat::Bgra, PixelFormat::Yuv422p).expect("bgra->422p path");
        assert_eq!(*path.last().unwrap(), PixelFormat::Yuv422p);
        let out = convert_frame(&bgra, PixelFormat::Yuv422p).expect("bgra->422p convert");
        let v = out.video().unwrap();
        assert_eq!(v.format, PixelFormat::Yuv422p);
        assert_eq!((v.width, v.height), (4, 2));
        assert_eq!(v.planes.len(), 3);
        assert!(v.planes[1].buffer.data().len() >= 2 * 2);

        // Yuv422p -> Yuvj422p is a same-dcp layout/tag noop: must succeed and
        // preserve planes/values while changing the format tag.
        let src422 = make_planar_yuv_frame(PixelFormat::Yuv422p, 4, 2, ColorRange::Mpeg);
        let path =
            conversion_path(PixelFormat::Yuv422p, PixelFormat::Yuvj422p).expect("422p->j422p path");
        assert_eq!(path, vec![PixelFormat::Yuv422p, PixelFormat::Yuvj422p]);
        let out = convert_frame(&src422, PixelFormat::Yuvj422p).expect("422p->j422p convert");
        let v = out.video().unwrap();
        assert_eq!(v.format, PixelFormat::Yuvj422p);
        assert_eq!((v.width, v.height), (4, 2));
        assert_eq!(v.planes.len(), 3);
        let src_v = src422.video().unwrap();
        for i in 0..3 {
            assert_eq!(
                v.planes[i].buffer.data(),
                src_v.planes[i].buffer.data(),
                "plane {i} changed"
            );
            assert_eq!(
                v.planes[i].linesize, src_v.planes[i].linesize,
                "plane {i} linesize"
            );
        }
    }
}
