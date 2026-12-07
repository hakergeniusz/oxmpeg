//! Padded picture planes and the source/reconstruction pair used by the
//! closed-loop intra encoder.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{FramePlane, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

/// Samples per chroma block edge (4:2:0).
pub const CHROMA_BLOCK: usize = 8;

/// A YUV 4:2:0 picture, padded to whole macroblocks by edge replication.
#[derive(Debug, Clone)]
pub struct PaddedPlanes {
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

impl PaddedPlanes {
    /// Copy the visible area of `video` into macroblock-padded planes.
    ///
    /// Samples outside the visible area are only needed because the coded
    /// picture is a whole number of macroblocks; they are cropped away by the
    /// decoder, so replicating the last row/column keeps them plausible.
    pub fn from_frame(video: &VideoFrameData, mb_width: u32, mb_height: u32) -> Result<Self> {
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let luma = pad_plane(
            &video.planes[0],
            video.width,
            video.height,
            mb_width as usize * 16,
            mb_height as usize * 16,
        )?;
        let chroma_width = video.width.div_ceil(2);
        let chroma_height = video.height.div_ceil(2);
        let cb = pad_plane(
            &video.planes[1],
            chroma_width,
            chroma_height,
            mb_width as usize * CHROMA_BLOCK,
            mb_height as usize * CHROMA_BLOCK,
        )?;
        let cr = pad_plane(
            &video.planes[2],
            chroma_width,
            chroma_height,
            mb_width as usize * CHROMA_BLOCK,
            mb_height as usize * CHROMA_BLOCK,
        )?;
        Ok(Self { luma, cb, cr })
    }
}

/// Copy one plane's visible area into a padded buffer of `dst_width` x
/// `dst_height`.
fn pad_plane(
    plane: &FramePlane,
    width: u32,
    height: u32,
    dst_width: usize,
    dst_height: usize,
) -> Result<Vec<u8>> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 || width > dst_width || height > dst_height {
        return Err(Error::InvalidData);
    }
    if plane.linesize < width {
        return Err(Error::InvalidData);
    }
    let src = plane.buffer.data();
    let start = plane.offset;
    let needed = (height - 1) * plane.linesize + width;
    if start + needed > src.len() {
        return Err(Error::InvalidData);
    }

    let mut dst = vec![0u8; dst_width * dst_height];
    for y in 0..height {
        let src_row = &src[start + y * plane.linesize..start + y * plane.linesize + width];
        let dst_row = &mut dst[y * dst_width..y * dst_width + width];
        dst_row.copy_from_slice(src_row);
        // Replicate the last visible column into the padding.
        let last = src_row[width - 1];
        dst[y * dst_width + width..(y + 1) * dst_width].fill(last);
    }
    // Replicate the last visible row into the padding.
    for y in height..dst_height {
        let (before, after) = dst.split_at_mut(y * dst_width);
        let last_row = &before[(height - 1) * dst_width..height * dst_width];
        after[..dst_width].copy_from_slice(last_row);
    }
    Ok(dst)
}
