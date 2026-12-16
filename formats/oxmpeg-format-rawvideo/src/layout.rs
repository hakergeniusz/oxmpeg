//! Tightly packed plane geometry for raw video frames.
//!
//! Mirrors FFmpeg's `av_image_fill_linesizes()` and
//! `av_image_fill_plane_sizes()` (libavutil/imgutils.c) with an alignment of
//! 1: raw video stores planes back to back and rows without padding. Chroma
//! dimensions use FFmpeg's `AV_CEIL_RSHIFT`, so odd sizes keep the last chroma
//! column and row.

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::FramePlane;
use oxmpeg_core::pixel_format::PixelFormat;

/// Geometry of one plane in a tightly packed raw video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneLayout {
    /// Bytes per row (FFmpeg's plane `linesize`).
    pub linesize: usize,
    /// Number of rows in the plane.
    pub height: usize,
    /// Bytes per sample: 1 for 8-bit formats, 2 for >8-bit formats.
    pub bytes_per_sample: usize,
}

impl PlaneLayout {
    /// Total bytes of the plane: `linesize * height`.
    pub fn size(&self) -> usize {
        self.linesize * self.height
    }
}

fn plane(linesize: usize, height: usize, bytes_per_sample: usize) -> PlaneLayout {
    PlaneLayout {
        linesize,
        height,
        bytes_per_sample,
    }
}

fn pixel_plane(width: u32, height: u32, bytes_per_sample: usize) -> PlaneLayout {
    plane(
        width as usize * bytes_per_sample,
        height as usize,
        bytes_per_sample,
    )
}

fn ceil_shift(value: u32, log2: u32) -> u32 {
    (value as usize).div_ceil(1usize << log2) as u32
}

fn yuv_planes(
    width: u32,
    height: u32,
    log2_chroma_w: u32,
    log2_chroma_h: u32,
    bytes_per_sample: usize,
) -> Vec<PlaneLayout> {
    let chroma = pixel_plane(
        ceil_shift(width, log2_chroma_w),
        ceil_shift(height, log2_chroma_h),
        bytes_per_sample,
    );
    vec![pixel_plane(width, height, bytes_per_sample), chroma, chroma]
}

/// Plane layout of `pixel_format` at `width` x `height`, in plane order.
///
/// Returns `None` for formats this crate cannot lay out (bit-packed mono,
/// exotic packed formats). Planar YUV/gray, chroma-interleaved NV12/NV21 and
/// the common packed RGB formats are supported.
pub fn plane_layouts(
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
) -> Option<Vec<PlaneLayout>> {
    let planes = match pixel_format {
        // Planar 4:2:0, 8-bit (JPEG variants differ only in color range).
        PixelFormat::Yuv420p | PixelFormat::Yuvj420p => yuv_planes(width, height, 1, 1, 1),
        // 4:2:0 with a full-resolution alpha plane.
        PixelFormat::Yuva420p => {
            let mut planes = yuv_planes(width, height, 1, 1, 1);
            planes.push(pixel_plane(width, height, 1));
            planes
        }
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => yuv_planes(width, height, 1, 0, 1),
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => yuv_planes(width, height, 0, 0, 1),
        PixelFormat::Yuv440p => yuv_planes(width, height, 0, 1, 1),
        PixelFormat::Yuv410p => yuv_planes(width, height, 2, 2, 1),
        PixelFormat::Yuv411p => yuv_planes(width, height, 2, 0, 1),
        // >8-bit planar YUV: FFmpeg's rawvideo writes 16-bit containers.
        PixelFormat::Yuv420p9le
        | PixelFormat::Yuv420p10le
        | PixelFormat::Yuv420p10be
        | PixelFormat::Yuv420p12le
        | PixelFormat::Yuv420p12be
        | PixelFormat::Yuv420p16le
        | PixelFormat::Yuv420p16be => yuv_planes(width, height, 1, 1, 2),
        PixelFormat::Yuv422p9le
        | PixelFormat::Yuv422p10le
        | PixelFormat::Yuv422p10be
        | PixelFormat::Yuv422p12le
        | PixelFormat::Yuv422p12be => yuv_planes(width, height, 1, 0, 2),
        PixelFormat::Yuv444p9le
        | PixelFormat::Yuv444p10le
        | PixelFormat::Yuv444p10be
        | PixelFormat::Yuv444p12le
        | PixelFormat::Yuv444p12be => yuv_planes(width, height, 0, 0, 2),
        PixelFormat::Yuv440p10le
        | PixelFormat::Yuv440p10be
        | PixelFormat::Yuv440p12le
        | PixelFormat::Yuv440p12be => yuv_planes(width, height, 0, 1, 2),
        // Single-plane gray. Pal8 is not laid out: FFmpeg's packet size for
        // it includes the 1024-byte palette, which is not a frame plane.
        PixelFormat::Gray8 => vec![pixel_plane(width, height, 1)],
        PixelFormat::Gray9le
        | PixelFormat::Gray10le
        | PixelFormat::Gray12le
        | PixelFormat::Gray16le
        | PixelFormat::Gray16be => {
            vec![pixel_plane(width, height, 2)]
        }
        // Semi-planar: interleaved chroma in a second plane. Its line size
        // is the width rounded up to a whole chroma pair (FFmpeg's
        // max_step * AV_CEIL_RSHIFT(width, log2_chroma_w)).
        PixelFormat::Nv12 | PixelFormat::Nv21 => vec![
            pixel_plane(width, height, 1),
            plane(
                2 * ceil_shift(width, 1) as usize,
                ceil_shift(height, 1) as usize,
                1,
            ),
        ],
        // Packed RGB(A) and 4:2:2.
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
            vec![plane(width as usize * 3, height as usize, 1)]
        }
        PixelFormat::Rgba | PixelFormat::Argb | PixelFormat::Abgr | PixelFormat::Bgra => {
            vec![plane(width as usize * 4, height as usize, 1)]
        }
        PixelFormat::Rgb48le | PixelFormat::Rgb48be => {
            vec![plane(width as usize * 6, height as usize, 2)]
        }
        // Packed 4:2:2: two pixels share one chroma pair, so the line
        // holds a whole 4-byte pixel group per chroma pair
        // (FFmpeg: max_step(4) * AV_CEIL_RSHIFT(width, log2_chroma_w)).
        PixelFormat::Yuyv422 | PixelFormat::Uyvy422 => {
            vec![plane(4 * ceil_shift(width, 1) as usize, height as usize, 1)]
        }
        _ => return None,
    };
    Some(planes)
}

/// Total size in bytes of one tightly packed frame, or `None` when the
/// pixel format is not supported by [`plane_layouts`].
pub fn frame_size(pixel_format: PixelFormat, width: u32, height: u32) -> Option<usize> {
    plane_layouts(pixel_format, width, height)
        .map(|planes| planes.iter().map(PlaneLayout::size).sum())
}

/// Split one raw frame into frame planes, copying each plane into its own
/// buffer with the tightly packed line size.
///
/// Returns `None` when `data` is shorter than the frame described by
/// `layouts`.
pub fn frame_planes(data: &[u8], layouts: &[PlaneLayout]) -> Option<Vec<FramePlane>> {
    let mut offset = 0usize;
    let mut planes = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let end = offset.checked_add(layout.size())?;
        let slice = data.get(offset..end)?;
        planes.push(FramePlane {
            buffer: Buffer::from_slice(slice),
            offset: 0,
            linesize: layout.linesize,
        });
        offset = end;
    }
    Some(planes)
}
