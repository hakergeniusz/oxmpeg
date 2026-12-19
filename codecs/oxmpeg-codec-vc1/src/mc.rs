//! Motion compensation for progressive P pictures: 1MV and 4MV luma
//! (quarter-pel bicubic or half-pel), bilinear chroma, edge emulation,
//! range reduction and intensity compensation. Port of `vc1_mc.c`
//! (`ff_vc1_mc_1mv`, `ff_vc1_mc_4mv_luma`, `ff_vc1_mc_4mv_chroma`),
//! `videodsp_template.c:emulated_edge_mc`, `vc1dsp.c` mspel filters and
//! `h264chroma`. Field/interlaced paths are not part of this module.

use oxmpeg_core::error::{Error, Result};

use crate::dsp::{put_chroma_at, put_pixels_at, put_vc1_mspel_at};

/// Stride used for the scratch edge-emulation windows (>= 21 for luma).
const EDGE_STRIDE: usize = 32;
/// Margin in the scratch buffer before the emulated window (rows/cols).
const EDGE_MARGIN: usize = 2;

/// Reference picture planes (padded to MB size), read-only.
pub struct RefPlanes<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub stride_y: usize,
    pub stride_uv: usize,
}

/// Per-picture MC state shared by every macroblock.
pub struct McCtx {
    pub mb_w: usize,
    pub mb_h: usize,
    pub h_edge_pos: usize,
    pub v_edge_pos: usize,
    pub mspel: bool,
    pub rnd: bool,
    pub fastuvmc: bool,
    pub advanced: bool,
    pub rangeredfrm: bool,
    pub use_ic: bool,
    pub luty: [[u8; 256]; 2],
    pub lutuv: [[u8; 256]; 2],
}

fn invalid() -> Error {
    Error::InvalidData
}

/// `emulated_edge_mc` (`videodsp`): copy a `block_w` x `block_h` window
/// from the source plane, replicating edge pixels where `(src_x, src_y)`
/// leaves the `w` x `h` visible area. Per-pixel clamping is equivalent to
/// the C pointer dance for every in-bounds call.
#[allow(clippy::too_many_arguments)]
fn emulated_edge(
    out: &mut [u8],
    out_stride: usize,
    out_x: usize,
    out_y: usize,
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: isize,
    src_y: isize,
    w: usize,
    h: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    for y in 0..block_h {
        let sy = (src_y + y as isize).clamp(0, h as isize - 1) as usize;
        for x in 0..block_w {
            let sx = (src_x + x as isize).clamp(0, w as isize - 1) as usize;
            out[(out_y + y) * out_stride + out_x + x] = src[sy * src_stride + sx];
        }
    }
}

/// `vc1_scale_luma`: range reduction on the emulated window.
fn scale_luma(buf: &mut [u8], stride: usize, x0: usize, y0: usize, k: usize) {
    for j in 0..k {
        for i in 0..k {
            let p = &mut buf[(y0 + j) * stride + x0 + i];
            *p = (((*p as i32 - 128) >> 1) + 128) as u8;
        }
    }
}

fn scale_chroma(u: &mut [u8], v: &mut [u8], stride: usize, x0: usize, y0: usize, k: usize) {
    for j in 0..k {
        for i in 0..k {
            let pu = &mut u[(y0 + j) * stride + x0 + i];
            *pu = (((*pu as i32 - 128) >> 1) + 128) as u8;
            let pv = &mut v[(y0 + j) * stride + x0 + i];
            *pv = (((*pv as i32 - 128) >> 1) + 128) as u8;
        }
    }
}

/// `vc1_lut_scale_luma`: intensity compensation (even rows `lut1`, odd `lut2`).
fn lut_scale_luma(
    buf: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    k: usize,
    lut1: &[u8; 256],
    lut2: &[u8; 256],
) {
    for j in 0..k {
        let lut = if j % 2 == 0 { lut1 } else { lut2 };
        for i in 0..k {
            let p = &mut buf[(y0 + j) * stride + x0 + i];
            *p = lut[*p as usize];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lut_scale_chroma(
    u: &mut [u8],
    v: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    k: usize,
    lut1: &[u8; 256],
    lut2: &[u8; 256],
) {
    for j in 0..k {
        let lut = if j % 2 == 0 { lut1 } else { lut2 };
        for i in 0..k {
            u[(y0 + j) * stride + x0 + i] = lut[u[(y0 + j) * stride + x0 + i] as usize];
            v[(y0 + j) * stride + x0 + i] = lut[v[(y0 + j) * stride + x0 + i] as usize];
        }
    }
}

/// `mid_pred` (`mathops.h`).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

/// `median4` (`vc1_pred.c`).
#[inline]
fn median4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let (min, max) = (a.min(b).min(c).min(d), a.max(b).max(c).max(d));
    (a + b + c + d - min - max) / 2
}

const POPCOUNT4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

impl McCtx {
    fn clip_luma(&self, x: i32, y: i32) -> (i32, i32) {
        if !self.advanced {
            (
                x.clamp(-16, (self.mb_w * 16) as i32),
                y.clamp(-16, (self.mb_h * 16) as i32),
            )
        } else {
            (
                x.clamp(-17, self.h_edge_pos as i32),
                y.clamp(-18, self.v_edge_pos as i32 + 1),
            )
        }
    }

    fn clip_chroma(&self, x: i32, y: i32) -> (i32, i32) {
        if !self.advanced {
            (
                x.clamp(-8, (self.mb_w * 8) as i32),
                y.clamp(-8, (self.mb_h * 8) as i32),
            )
        } else {
            (
                x.clamp(-8, (self.h_edge_pos >> 1) as i32),
                y.clamp(-8, (self.v_edge_pos >> 1) as i32),
            )
        }
    }

    /// Prepare the luma edge window for a `w` x `h` block at plane
    /// position `(src_x, src_y)`, applying range reduction / intensity
    /// compensation when the picture uses them. Returns the scratch.
    fn luma_window(
        &self,
        src: &RefPlanes<'_>,
        src_x: i32,
        src_y: i32,
        w: usize,
        h: usize,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; EDGE_STRIDE * (h + 2 * EDGE_MARGIN)];
        emulated_edge(
            &mut buf,
            EDGE_STRIDE,
            EDGE_MARGIN,
            EDGE_MARGIN,
            src.y,
            src.stride_y,
            w,
            h,
            src_x as isize,
            src_y as isize,
            self.h_edge_pos,
            self.v_edge_pos,
        );
        if self.rangeredfrm {
            scale_luma(&mut buf, EDGE_STRIDE, EDGE_MARGIN, EDGE_MARGIN, w);
        }
        if self.use_ic {
            let l0 = (src_y & 1) as usize;
            let l1 = ((1 + src_y) & 1) as usize;
            lut_scale_luma(
                &mut buf,
                EDGE_STRIDE,
                EDGE_MARGIN,
                EDGE_MARGIN,
                w,
                &self.luty[l0],
                &self.luty[l1],
            );
        }
        buf
    }

    /// Prepare both chroma edge windows (U, V) for an 8x8 block.
    fn chroma_window(&self, src: &RefPlanes<'_>, src_x: i32, src_y: i32) -> (Vec<u8>, Vec<u8>) {
        let w = 9usize;
        let mut u = vec![0u8; EDGE_STRIDE * (w + 2 * EDGE_MARGIN)];
        let mut v = vec![0u8; EDGE_STRIDE * (w + 2 * EDGE_MARGIN)];
        emulated_edge(
            &mut u,
            EDGE_STRIDE,
            EDGE_MARGIN,
            EDGE_MARGIN,
            src.u,
            src.stride_uv,
            w,
            w,
            src_x as isize,
            src_y as isize,
            self.h_edge_pos >> 1,
            self.v_edge_pos >> 1,
        );
        emulated_edge(
            &mut v,
            EDGE_STRIDE,
            EDGE_MARGIN,
            EDGE_MARGIN,
            src.v,
            src.stride_uv,
            w,
            w,
            src_x as isize,
            src_y as isize,
            self.h_edge_pos >> 1,
            self.v_edge_pos >> 1,
        );
        if self.rangeredfrm {
            scale_chroma(&mut u, &mut v, EDGE_STRIDE, EDGE_MARGIN, EDGE_MARGIN, w);
        }
        if self.use_ic {
            let l0 = (src_y & 1) as usize;
            let l1 = ((1 + src_y) & 1) as usize;
            lut_scale_chroma(
                &mut u,
                &mut v,
                EDGE_STRIDE,
                EDGE_MARGIN,
                EDGE_MARGIN,
                w,
                &self.lutuv[l0],
                &self.lutuv[l1],
            );
        }
        (u, v)
    }

    /// `ff_vc1_mc_1mv` (progressive): full-MB luma + chroma.
    #[allow(clippy::too_many_arguments)]
    pub fn mc_1mv(
        &self,
        src: &RefPlanes<'_>,
        dst_y: &mut [u8],
        dst_u: &mut [u8],
        dst_v: &mut [u8],
        dst_stride_y: usize,
        dst_stride_uv: usize,
        mb_x: usize,
        mb_y: usize,
        mx: i32,
        my: i32,
    ) -> Result<()> {
        let mut uvmx = (mx + i32::from((mx & 3) == 3)) >> 1;
        let mut uvmy = (my + i32::from((my & 3) == 3)) >> 1;
        if self.fastuvmc {
            uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
            uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
        }
        let (src_x, src_y) =
            self.clip_luma(mb_x as i32 * 16 + (mx >> 2), mb_y as i32 * 16 + (my >> 2));
        let (uvsrc_x, uvsrc_y) =
            self.clip_chroma(mb_x as i32 * 8 + (uvmx >> 2), mb_y as i32 * 8 + (uvmy >> 2));

        let k = 17 + 2 * usize::from(self.mspel);
        let scratch = self.luma_window(
            src,
            src_x - i32::from(self.mspel),
            src_y - i32::from(self.mspel),
            k,
            k,
        );
        let off = mb_y * 16 * dst_stride_y + mb_x * 16;
        let hmode = (mx & 3) as usize;
        let vmode = (my & 3) as usize;
        if self.mspel {
            put_vc1_mspel_at(
                &mut dst_y[off..],
                dst_stride_y,
                &scratch,
                EDGE_STRIDE,
                EDGE_MARGIN as isize + isize::from(self.mspel),
                EDGE_MARGIN as isize + isize::from(self.mspel),
                16,
                16,
                hmode,
                vmode,
                self.rnd,
            );
        } else {
            let dxy = (((my & 2) | ((mx & 2) >> 1)) & 3) as usize;
            put_pixels_at(
                &mut dst_y[off..],
                dst_stride_y,
                &scratch,
                EDGE_STRIDE,
                EDGE_MARGIN as isize,
                EDGE_MARGIN as isize,
                16,
                16,
                dxy,
                self.rnd,
            );
        }

        let (u_e, v_e) = self.chroma_window(src, uvsrc_x, uvsrc_y);
        let uvmx = ((uvmx & 3) << 1) as usize;
        let uvmy = ((uvmy & 3) << 1) as usize;
        let uoff = mb_y * 8 * dst_stride_uv + mb_x * 8;
        put_chroma_at(
            &mut dst_u[uoff..],
            dst_stride_uv,
            &u_e,
            EDGE_STRIDE,
            EDGE_MARGIN as isize,
            EDGE_MARGIN as isize,
            8,
            8,
            uvmx,
            uvmy,
            self.rnd,
        );
        put_chroma_at(
            &mut dst_v[uoff..],
            dst_stride_uv,
            &v_e,
            EDGE_STRIDE,
            EDGE_MARGIN as isize,
            EDGE_MARGIN as isize,
            8,
            8,
            uvmx,
            uvmy,
            self.rnd,
        );
        Ok(())
    }

    /// `ff_vc1_mc_4mv_luma`: one 8x8 luma block of a 4MV macroblock.
    #[allow(clippy::too_many_arguments)]
    pub fn mc_4mv_luma(
        &self,
        src: &RefPlanes<'_>,
        dst_y: &mut [u8],
        dst_stride_y: usize,
        mb_x: usize,
        mb_y: usize,
        n: usize,
        mx: i32,
        my: i32,
    ) -> Result<()> {
        let (src_x, src_y) = self.clip_luma(
            mb_x as i32 * 16 + (n as i32 & 1) * 8 + (mx >> 2),
            mb_y as i32 * 16 + (n as i32 & 2) * 4 + (my >> 2),
        );
        let k = 9 + 2 * usize::from(self.mspel);
        let scratch = self.luma_window(
            src,
            src_x - i32::from(self.mspel),
            src_y - i32::from(self.mspel),
            k,
            k,
        );
        let off = mb_y * 16 * dst_stride_y + mb_x * 16 + (n & 2) * 4 * dst_stride_y + (n & 1) * 8;
        let hmode = (mx & 3) as usize;
        let vmode = (my & 3) as usize;
        if self.mspel {
            put_vc1_mspel_at(
                &mut dst_y[off..],
                dst_stride_y,
                &scratch,
                EDGE_STRIDE,
                EDGE_MARGIN as isize + isize::from(self.mspel),
                EDGE_MARGIN as isize + isize::from(self.mspel),
                8,
                8,
                hmode,
                vmode,
                self.rnd,
            );
        } else {
            let dxy = (((my & 2) | ((mx & 2) >> 1)) & 3) as usize;
            put_pixels_at(
                &mut dst_y[off..],
                dst_stride_y,
                &scratch,
                EDGE_STRIDE,
                EDGE_MARGIN as isize,
                EDGE_MARGIN as isize,
                8,
                8,
                dxy,
                self.rnd,
            );
        }
        Ok(())
    }

    /// `ff_vc1_mc_4mv_chroma`: chroma vector derived from the four luma
    /// MVs and block intra flags (`get_chroma_mv`).
    #[allow(clippy::too_many_arguments)]
    pub fn mc_4mv_chroma(
        &self,
        src: &RefPlanes<'_>,
        dst_u: &mut [u8],
        dst_v: &mut [u8],
        dst_stride_uv: usize,
        mb_x: usize,
        mb_y: usize,
        mv: &[[i16; 2]; 4],
        is_intra: &[bool; 4],
    ) -> Result<()> {
        let idx = u8::from(!is_intra[0])
            | (u8::from(!is_intra[1]) << 1)
            | (u8::from(!is_intra[2]) << 2)
            | (u8::from(!is_intra[3]) << 3);
        let index2: [u8; 16] = [
            0, 0, 0, 0x01, 0, 0x02, 0x12, 0, 0, 0x03, 0x13, 0, 0x23, 0, 0, 0,
        ];
        let valid_count = POPCOUNT4[idx as usize];
        let (tx, ty): (i32, i32) = match valid_count {
            4 => (
                median4(
                    mv[0][0] as i32,
                    mv[1][0] as i32,
                    mv[2][0] as i32,
                    mv[3][0] as i32,
                ),
                median4(
                    mv[0][1] as i32,
                    mv[1][1] as i32,
                    mv[2][1] as i32,
                    mv[3][1] as i32,
                ),
            ),
            3 => {
                let sel = |base: usize, lo: u8| mv[base + usize::from(idx > lo)];
                (
                    mid_pred(
                        sel(0, 0xd)[0] as i32,
                        sel(1, 0xb)[0] as i32,
                        sel(2, 0x7)[0] as i32,
                    ),
                    mid_pred(
                        sel(0, 0xd)[1] as i32,
                        sel(1, 0xb)[1] as i32,
                        sel(2, 0x7)[1] as i32,
                    ),
                )
            }
            2 => {
                let pair = index2[idx as usize];
                (
                    (mv[(pair >> 4) as usize][0] as i32 + mv[(pair & 0xf) as usize][0] as i32) / 2,
                    (mv[(pair >> 4) as usize][1] as i32 + mv[(pair & 0xf) as usize][1] as i32) / 2,
                )
            }
            _ => return Ok(()), // no need to do MC for intra blocks
        };
        let mut uvmx = (tx + i32::from((tx & 3) == 3)) >> 1;
        let mut uvmy = (ty + i32::from((ty & 3) == 3)) >> 1;
        if self.fastuvmc {
            uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
            uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
        }
        let (uvsrc_x, uvsrc_y) =
            self.clip_chroma(mb_x as i32 * 8 + (uvmx >> 2), mb_y as i32 * 8 + (uvmy >> 2));
        let (u_e, v_e) = self.chroma_window(src, uvsrc_x, uvsrc_y);
        let uvmx = ((uvmx & 3) << 1) as usize;
        let uvmy = ((uvmy & 3) << 1) as usize;
        let uoff = mb_y * 8 * dst_stride_uv + mb_x * 8;
        put_chroma_at(
            &mut dst_u[uoff..],
            dst_stride_uv,
            &u_e,
            EDGE_STRIDE,
            EDGE_MARGIN as isize,
            EDGE_MARGIN as isize,
            8,
            8,
            uvmx,
            uvmy,
            self.rnd,
        );
        put_chroma_at(
            &mut dst_v[uoff..],
            dst_stride_uv,
            &v_e,
            EDGE_STRIDE,
            EDGE_MARGIN as isize,
            EDGE_MARGIN as isize,
            8,
            8,
            uvmx,
            uvmy,
            self.rnd,
        );
        Ok(())
    }
}

impl RefPlanes<'_> {
    /// Length check helper for callers building planes.
    pub fn validate(&self) -> Result<()> {
        if self.y.is_empty() || self.u.len() != self.v.len() {
            return Err(invalid());
        }
        Ok(())
    }
}
