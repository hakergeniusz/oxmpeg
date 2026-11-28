//! Pure-Rust port of libswscale's planar 8-bit YUV bicubic scaler.
//!
//! Reference: FFmpeg `libswscale/utils.c` (`initFilter`), `swscale.c`
//! (`hScale8To15_c`) and `output.c` (`yuv2planeX_8_c`). The reference FFmpeg
//! build uses `--disable-asm`, so filter positions/coefficients and the final
//! rounding are exactly those of the C paths ported here. `SWS_ACCURATE_RND`
//! and `SWS_BITEXACT` are deliberately *not* emulated: the CLI's default
//! `SWS_BICUBIC` path does not set them.
//!
//! LGPL-2.1-or-later - same licence as FFmpeg.

#![forbid(unsafe_code)]

use oxmpeg_core::Frame;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{FrameData, FramePlane, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

/// FFmpeg's `av_log2(0) == 0`; only used for the `fone` shift.
#[inline]
fn av_log2(mut v: u32) -> u32 {
    if v == 0 {
        return 0;
    }
    let mut n = 0;
    while v > 1 {
        v >>= 1;
        n += 1;
    }
    n
}

/// FFmpeg's ROUNDED_DIV: round away from zero.
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// One horizontal or vertical filter, matching `initFilter`'s outputs.
#[derive(Clone, Debug)]
struct Filter {
    /// Filter start position for each destination sample.
    pos: Vec<i32>,
    /// Filter coefficients, `size` per destination sample.
    coeff: Vec<i16>,
    size: usize,
}

impl Filter {
    /// Port of `initFilter()` for `SWS_BICUBIC`, no src/dst filter, no dither
    /// and no SIMD filter shuffling. `one` is `1 << 14` for horizontal filters
    /// and `1 << 12` for vertical filters.
    // `xx` mirrors FFmpeg's initFilter loop counter exactly; rewriting it as
    // an iterator would obscure the C integer semantics being reproduced.
    #[allow(clippy::explicit_counter_loop)]
    fn new(x_inc: i64, src_w: usize, dst_w: usize, one: i64, src_pos: i32, dst_pos: i32) -> Self {
        let fone = 1i64 << (54 - av_log2((src_w / dst_w) as u32).min(8));
        let cutoff = 0.002 * fone as f64;

        // SWS_BICUBIC has size_factor = 4. For upscaling (xInc <= 1<<16) the
        // filter has 1 + size_factor taps.
        let mut filter_size = if x_inc <= 1 << 16 {
            1 + 4
        } else {
            1 + (4 * src_w as i64 + dst_w as i64 - 1) / dst_w as i64
        };
        filter_size = filter_size.min(src_w as i64 - 2).max(1);
        let filter_size = filter_size as usize;

        let mut pos = vec![0i32; dst_w + 3];
        let mut filter = vec![0i64; dst_w * filter_size];

        // B = 0, C = 0.6, both scaled by 1<<24, as in initFilter().
        let b = 0i64;
        let c = (0.6f64 * ((1u64 << 24) as f64)) as i64;
        let mut x_dst_in_src = ((dst_pos as i64 * x_inc) >> 7) - ((src_pos as i64 * 0x10000) >> 7);

        for i in 0..dst_w {
            let mut xx = (x_dst_in_src - (filter_size as i64 - 2) * (1 << 16)) / (1 << 17);
            pos[i] = xx as i32;
            for j in 0..filter_size {
                let mut d = ((xx * (1 << 17) - x_dst_in_src).abs()) << 13;
                if x_inc > 1 << 16 {
                    d = d * dst_w as i64 / src_w as i64;
                }
                let coeff = if d >= 1i64 << 31 {
                    0
                } else {
                    let dd = (d * d) >> 30;
                    let ddd = (dd * d) >> 30;
                    if d < 1i64 << 30 {
                        (12 * (1i64 << 24) - 9 * b - 6 * c) * ddd
                            + (-18 * (1i64 << 24) + 12 * b + 6 * c) * dd
                            + (6 * (1i64 << 24) - 2 * b) * (1i64 << 30)
                    } else {
                        (-b - 6 * c) * ddd
                            + (6 * b + 30 * c) * dd
                            + (-12 * b - 48 * c) * d
                            + (8 * b + 24 * c) * (1i64 << 30)
                    }
                };
                filter[i * filter_size + j] = coeff / ((1i64 << 54) / fone);
                xx += 1;
            }
            x_dst_in_src += 2 * x_inc;
        }

        // With no srcFilter/dstFilter, filter2Size == filterSize. The C code
        // always inspects coefficient 0 in the left-trim loop; keep that quirk.
        let filter2_size = filter_size;
        let mut min_filter_size = 0usize;
        for i in (0..dst_w).rev() {
            let mut min = filter2_size;
            let mut cut_off = 0f64;
            for _ in 0..filter2_size {
                cut_off += filter[i * filter2_size].unsigned_abs() as f64;
                if cut_off > cutoff {
                    break;
                }
                if i < dst_w - 1 && pos[i] >= pos[i + 1] {
                    break;
                }
                for k in 1..filter2_size {
                    filter[i * filter2_size + k - 1] = filter[i * filter2_size + k];
                }
                filter[i * filter2_size + filter2_size - 1] = 0;
                pos[i] += 1;
            }
            let mut cut_off = 0f64;
            for j in (1..filter2_size).rev() {
                cut_off += filter[i * filter2_size + j].unsigned_abs() as f64;
                if cut_off > cutoff {
                    break;
                }
                min -= 1;
            }
            if min > min_filter_size {
                min_filter_size = min;
            }
        }

        debug_assert!(min_filter_size > 0);
        let size = min_filter_size;

        // FFmpeg reallocates the coefficient array with the reduced stride.
        // Without this copy the later border fix reads the wrong samples.
        let mut reduced = vec![0i64; dst_w * size];
        for i in 0..dst_w {
            for j in 0..size {
                reduced[i * size + j] = filter[i * filter2_size + j];
            }
        }
        let mut filter = reduced;

        // Fix borders. Negative positions shift coefficients left; positions
        // past the right edge fold the tail coefficients into the last tap.
        for i in 0..dst_w {
            if pos[i] < 0 {
                for j in 1..size {
                    let left = (j as i32 + pos[i]).max(0) as usize;
                    filter[i * size + left] += filter[i * size + j];
                    filter[i * size + j] = 0;
                }
                pos[i] = 0;
            }
            if pos[i] + size as i32 > src_w as i32 {
                let shift = pos[i] + (size as i32 - src_w as i32).min(0);
                let mut acc = 0i64;
                for j in (0..size).rev() {
                    if pos[i] + j as i32 >= src_w as i32 {
                        acc += filter[i * size + j];
                        filter[i * size + j] = 0;
                    }
                }
                for j in (0..size).rev() {
                    if (j as i32) < shift {
                        filter[i * size + j] = 0;
                    } else {
                        filter[i * size + j] = filter[i * size + j - shift as usize];
                    }
                }
                pos[i] -= shift;
                let idx = src_w as i32 - 1 - pos[i];
                filter[i * size + idx as usize] += acc;
            }
            debug_assert!(pos[i] >= 0 && (pos[i] as usize) < src_w);
        }

        // `outFilterSize = FFMIN(filterSize, FFALIGN(srcW, filterAlign))`;
        // filterAlign is 1 for the C-only build.
        let out_size = size.min(src_w);
        // FFmpeg allocates (dstW + 3) rows so the SIMD scalers may read over
        // the end; keep the same layout.
        let mut out = vec![0i16; (dst_w + 3) * out_size];
        for i in 0..dst_w {
            let mut error = 0i64;
            let mut sum = 0i64;
            for j in 0..size {
                sum += filter[i * size + j];
            }
            sum = (sum + one / 2) / one;
            if sum == 0 {
                sum = 1;
            }
            for j in 0..out_size {
                let v = filter[i * size + j] + error;
                let int_v = rounded_div(v, sum);
                out[i * out_size + j] = int_v as i16;
                error = v - int_v * sum;
            }
        }

        // The SIMD paths read over the end; the C path does not, but keep
        // FFmpeg's layout so the filter data is identical.
        for k in 0..3 {
            pos[dst_w + k] = pos[dst_w - 1];
        }
        if out_size > 0 {
            let last = (dst_w - 1) * out_size;
            for k in 1..4 {
                for j in 0..out_size {
                    out[last + k * out_size + j] = out[last + j];
                }
            }
        }

        Self {
            pos,
            coeff: out,
            size: out_size,
        }
    }

    /// `hScale8To15_c`: multiply 8-bit samples by 14-bit coefficients,
    /// shift by 7 and clamp to 15 bits.
    #[inline]
    fn hscale(&self, dst: &mut [i16], src: &[u8]) {
        for i in 0..dst.len() {
            let src_pos = self.pos[i] as usize;
            let mut val = 0i32;
            for j in 0..self.size {
                val = val.wrapping_add(
                    (src[src_pos + j] as i32).wrapping_mul(self.coeff[i * self.size + j] as i32),
                );
            }
            dst[i] = (val >> 7).min((1 << 15) - 1) as i16;
        }
    }

    /// `yuv2planeX_8_c` with FFmpeg's `sws_pb_64` dither table (all 64),
    /// which adds `64 << 12` to the accumulator before the final `>> 19`.
    #[inline]
    fn yuv2plane_x(&self, dst: &mut [u8], src: &[&[i16]], row: usize) {
        for i in 0..dst.len() {
            let mut val = 64i64 << 12;
            for (j, plane) in src.iter().enumerate().take(self.size) {
                val += (plane[i] as i64) * (self.coeff[row * self.size + j] as i64);
            }
            dst[i] = (val >> 19).clamp(0, 255) as u8;
        }
    }
}

/// `sws_init_context()` computes these increments from the frame geometry.
#[inline]
fn increment(src: usize, dst: usize) -> i64 {
    (((src as i64) << 16) + (dst as i64 / 2)) / dst as i64
}

/// A scaler configured for one source/destination geometry. Can be reused
/// across frames with the same dimensions.
pub struct Scaler {
    lum_x: Filter,
    chr_x: Filter,
    lum_y: Filter,
    chr_y: Filter,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
}

impl Scaler {
    /// Create a bicubic scaler for 8-bit planar YUV 4:2:0.
    pub fn new(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<Self> {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(Error::InvalidArgument);
        }
        let src_w = src_w as usize;
        let src_h = src_h as usize;
        let dst_w = dst_w as usize;
        let dst_h = dst_h as usize;
        let chr_src_w = src_w.div_ceil(2);
        let chr_src_h = src_h.div_ceil(2);
        let chr_dst_w = dst_w.div_ceil(2);
        let chr_dst_h = dst_h.div_ceil(2);
        if chr_dst_w == 0 || chr_dst_h == 0 {
            return Err(Error::InvalidArgument);
        }

        // `get_local_pos` returns 128 for all four filters with the CLI's
        // default chroma positions (-513).
        Ok(Self {
            lum_x: Filter::new(increment(src_w, dst_w), src_w, dst_w, 1 << 14, 128, 128),
            chr_x: Filter::new(
                increment(chr_src_w, chr_dst_w),
                chr_src_w,
                chr_dst_w,
                1 << 14,
                128,
                128,
            ),
            lum_y: Filter::new(increment(src_h, dst_h), src_h, dst_h, 1 << 12, 128, 128),
            chr_y: Filter::new(
                increment(chr_src_h, chr_dst_h),
                chr_src_h,
                chr_dst_h,
                1 << 12,
                128,
                128,
            ),
            src_w,
            src_h,
            dst_w,
            dst_h,
        })
    }

    /// Print filter geometry/coefficients for ground-truth comparison.
    pub fn debug_filters(&self) {
        for (name, f) in [
            ("hLum", &self.lum_x),
            ("hChr", &self.chr_x),
            ("vLum", &self.lum_y),
            ("vChr", &self.chr_y),
        ] {
            let rows = f.coeff.len() / f.size;
            println!(
                "{name} size={} pos0={} poslast={}",
                f.size,
                f.pos[0],
                f.pos[rows - 1]
            );
            print!("  coeff0=[");
            for j in 0..f.size {
                print!("{},", f.coeff[j]);
            }
            println!("]");
            print!("  coefflast=[");
            for j in 0..f.size {
                print!("{},", f.coeff[(rows - 1) * f.size + j]);
            }
            println!("]");
        }
    }

    /// Scale three packed planes (row stride == plane width) into tightly
    /// packed Y/U/V destination planes.
    pub fn scale(&self, y: &[u8], u: &[u8], v: &[u8]) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let chr_src_w = self.src_w.div_ceil(2);
        let chr_src_h = self.src_h.div_ceil(2);
        let chr_dst_w = self.dst_w.div_ceil(2);
        let chr_dst_h = self.dst_h.div_ceil(2);
        if y.len() < self.src_w * self.src_h
            || u.len() < chr_src_w * chr_src_h
            || v.len() < chr_src_w * chr_src_h
        {
            return Err(Error::InvalidData);
        }

        // Horizontal pass: one 15-bit intermediate line per source line.
        let mut hy = vec![0i16; self.src_h * self.dst_w];
        for row in 0..self.src_h {
            self.lum_x.hscale(
                &mut hy[row * self.dst_w..(row + 1) * self.dst_w],
                &y[row * self.src_w..],
            );
        }
        let mut hu = vec![0i16; chr_src_h * chr_dst_w];
        let mut hv = vec![0i16; chr_src_h * chr_dst_w];
        for row in 0..chr_src_h {
            self.chr_x.hscale(
                &mut hu[row * chr_dst_w..(row + 1) * chr_dst_w],
                &u[row * chr_src_w..],
            );
            self.chr_x.hscale(
                &mut hv[row * chr_dst_w..(row + 1) * chr_dst_w],
                &v[row * chr_src_w..],
            );
        }

        // Vertical pass: gather filter_size consecutive intermediate lines.
        let mut dy = vec![0u8; self.dst_w * self.dst_h];
        let mut du = vec![0u8; chr_dst_w * chr_dst_h];
        let mut dv = vec![0u8; chr_dst_w * chr_dst_h];
        for row in 0..self.dst_h {
            let first = self.lum_y.pos[row];
            let lines: Vec<&[i16]> = (0..self.lum_y.size)
                .map(|j| {
                    let src_row = (first + j as i32) as usize;
                    &hy[src_row * self.dst_w..(src_row + 1) * self.dst_w]
                })
                .collect();
            self.lum_y.yuv2plane_x(
                &mut dy[row * self.dst_w..(row + 1) * self.dst_w],
                &lines,
                row,
            );
        }
        for row in 0..chr_dst_h {
            let first = self.chr_y.pos[row];
            let u_lines: Vec<&[i16]> = (0..self.chr_y.size)
                .map(|j| {
                    let src_row = (first + j as i32) as usize;
                    &hu[src_row * chr_dst_w..(src_row + 1) * chr_dst_w]
                })
                .collect();
            let v_lines: Vec<&[i16]> = (0..self.chr_y.size)
                .map(|j| {
                    let src_row = (first + j as i32) as usize;
                    &hv[src_row * chr_dst_w..(src_row + 1) * chr_dst_w]
                })
                .collect();
            self.chr_y.yuv2plane_x(
                &mut du[row * chr_dst_w..(row + 1) * chr_dst_w],
                &u_lines,
                row,
            );
            self.chr_y.yuv2plane_x(
                &mut dv[row * chr_dst_w..(row + 1) * chr_dst_w],
                &v_lines,
                row,
            );
        }

        Ok((dy, du, dv))
    }
}

/// Scale a video `Frame` to the configured display dimensions using the
/// same path as FFmpeg's automatic `scaler_out` filter. Non-video frames and
/// frames already at the target size are returned unchanged.
pub fn scale_frame(frame: &Frame, dst_w: u32, dst_h: u32) -> Result<Frame> {
    let video = match frame.video() {
        Some(v) => v,
        None => return Ok(frame.clone()),
    };
    if video.format != PixelFormat::Yuv420p {
        return Ok(frame.clone());
    }
    if video.width == dst_w && video.height == dst_h {
        return Ok(frame.clone());
    }
    let scaler = Scaler::new(video.width, video.height, dst_w, dst_h)?;
    let chr_src_w = (video.width as usize).div_ceil(2);
    let chr_src_h = (video.height as usize).div_ceil(2);
    if video.planes.len() < 3 {
        return Err(Error::InvalidData);
    }
    let pack = |plane: &FramePlane, w: usize, h: usize| -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(w * h);
        let data = plane.buffer.data();
        for row in 0..h {
            let row_offset = row.checked_mul(plane.linesize).ok_or(Error::InvalidData)?;
            let start = plane
                .offset
                .checked_add(row_offset)
                .ok_or(Error::InvalidData)?;
            let end = start.checked_add(w).ok_or(Error::InvalidData)?;
            out.extend_from_slice(data.get(start..end).ok_or(Error::InvalidData)?);
        }
        Ok(out)
    };
    let y = pack(
        &video.planes[0],
        video.width as usize,
        video.height as usize,
    )?;
    let u = pack(&video.planes[1], chr_src_w, chr_src_h)?;
    let v = pack(&video.planes[2], chr_src_w, chr_src_h)?;
    let (dy, du, dv) = scaler.scale(&y, &u, &v)?;

    let dst_chr_w = (dst_w as usize).div_ceil(2);
    let plane = |buf: Vec<u8>, w: usize| FramePlane {
        buffer: Buffer::from_slice(&buf),
        offset: 0,
        linesize: w,
    };
    let mut out = frame.clone();
    let dst_video = VideoFrameData {
        planes: vec![
            plane(dy, dst_w as usize),
            plane(du, dst_chr_w),
            plane(dv, dst_chr_w),
        ],
        width: dst_w,
        height: dst_h,
        format: PixelFormat::Yuv420p,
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
    out.data = FrameData::Video(dst_video);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn increments_match_ffmpeg() {
        assert_eq!(increment(282, 352), 52503);
        assert_eq!(increment(141, 176), 52503);
        assert_eq!(increment(173, 288), 39367);
        assert_eq!(increment(87, 144), 39595);
    }

    #[test]
    fn scaler_shape() {
        let s = Scaler::new(282, 173, 352, 288).unwrap();
        assert_eq!(s.lum_x.size, 4);
        assert_eq!(s.lum_y.size, 4);
        let y = vec![128u8; 282 * 173];
        let u = vec![128u8; 141 * 87];
        let v = vec![128u8; 141 * 87];
        let (dy, du, dv) = s.scale(&y, &u, &v).unwrap();
        assert_eq!(dy.len(), 352 * 288);
        assert_eq!(du.len(), 176 * 144);
        assert_eq!(dv.len(), 176 * 144);
        assert!(dy.iter().all(|&p| p == 128));
        assert!(du.iter().all(|&p| p == 128));
    }
}
