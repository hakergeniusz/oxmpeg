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
        PixelFormat::Yuvj422p => Some(dcp::PixelFormat::I422),
        PixelFormat::Yuvj444p => Some(dcp::PixelFormat::I444),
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
        // 4:2:2 has no dcv RGB converter; duplicate chroma horizontally to
        // 4:4:4 first, then let dcv convert to RGB.
        | (I422, I444)
        | (Nv12, Rgb) | (Nv12, Bgr) | (Nv12, Rgba) | (Nv12, Bgra)
        // packed RGB → YUV
        | (Argb, I420) | (Argb, Nv12) | (Argb, Rgb)
        | (Bgra, I420) | (Bgra, Nv12) | (Bgra, Rgb)
        | (Bgr, I420)  | (Bgr, Nv12)  | (Bgr, Rgb)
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
    PixelFormat::Yuvj422p,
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
}
