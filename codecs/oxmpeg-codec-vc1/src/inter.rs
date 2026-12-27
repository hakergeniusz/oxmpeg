//! P-picture decoding for progressive frames: picture-level MV mode /
//! bitplane state, the macroblock layer (skipped, 1MV, 4MV, intra blocks
//! inside P macroblocks), motion-vector prediction, motion compensation
//! and residual blocks with 8x8/8x4/4x8/4x4 transforms. Port of
//! `vc1_decode_p_mb`, `vc1_decode_p_block`, `vc1_decode_intra_block` and
//! `ff_vc1_pred_mv` from FFmpeg `vc1_block.c` / `vc1_pred.c`, restricted
//! to progressive frame pictures (field/interlaced paths are rejected by
//! the decoder layer).

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane, PictureType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

use crate::bitplane::Bitplane;
use crate::bitreader::BitReader;
use crate::dsp::{
    add_pixels_clamped, inv_trans_4x4, inv_trans_4x4_dc, inv_trans_4x8, inv_trans_4x8_dc,
    inv_trans_8x4, inv_trans_8x4_dc, inv_trans_8x8, inv_trans_8x8_dc, put_signed_pixels_clamped,
};
use crate::headers::{
    FrameContext, FrameHeader, MV_PMODE_INTENSITY_COMP, Profile, SequenceHeader, TT_4X4, TT_4X8,
    TT_4X8_LEFT, TT_4X8_RIGHT, TT_8X4, TT_8X4_BOTTOM, TT_8X4_TOP, TT_8X8,
};
use crate::intertables::{
    ADV_PROGRESSIVE_4X8_ZZ, ADV_PROGRESSIVE_8X4_ZZ, SIMPLE_PROGRESSIVE_4X4_ZZ, TTBLK_TO_TT,
    WMV2_SCANTABLE_A, WMV2_SCANTABLE_B,
};
use crate::intra::ZZ_8X8;
use crate::mc::{McCtx, RefPlanes};
use crate::vlc::{
    decode_ac, decode_cbpcy_p, decode_dc, decode_mv_diff, decode_subblkpat, decode_ttblk,
    decode_ttmb,
};
use crate::vlctables::{
    AC_SIZES, DELTA_LEVEL_TABLE, DELTA_RUN_TABLE, DQSCALE_TABLE, INDEX_DECODE_TABLE,
    LAST_DECODE_TABLE, LAST_DELTA_LEVEL_TABLE, LAST_DELTA_RUN_TABLE, WMV3_DC_SCALE_TABLE,
};

fn invalid() -> Error {
    Error::InvalidData
}

/// Coding-set indices (`enum CodingSet` in `vc1.h`).
const CS_HIGH_MOT_INTRA: usize = 0;
const CS_HIGH_MOT_INTER: usize = 1;
const CS_LOW_MOT_INTRA: usize = 2;
const CS_LOW_MOT_INTER: usize = 3;
const CS_MID_RATE_INTRA: usize = 4;
const CS_MID_RATE_INTER: usize = 5;
const CS_HIGH_RATE_INTRA: usize = 6;
const CS_HIGH_RATE_INTER: usize = 7;

/// Reference picture kept between frames: padded planes plus the stream
/// edge positions used by motion compensation.
#[derive(Debug)]
pub struct RefFrame {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub stride_y: usize,
    pub stride_uv: usize,
    pub mb_w: usize,
    pub mb_h: usize,
    pub h_edge_pos: usize,
    pub v_edge_pos: usize,
}

/// One decoded P picture: tight output frame plus the padded planes that
/// become the next reference.
pub struct InterOutput {
    pub frame: Frame,
    pub padded: RefFrame,
}

/// Intensity-compensation LUT chain (`rotate_luts` in `vc1.c`).
#[derive(Clone, Debug)]
pub struct IntensityState {
    last_luty: [[u8; 256]; 2],
    last_lutuv: [[u8; 256]; 2],
    last_use_ic: bool,
    next_luty: [[u8; 256]; 2],
    next_lutuv: [[u8; 256]; 2],
    next_use_ic: bool,
}

impl Default for IntensityState {
    fn default() -> Self {
        Self {
            last_luty: [[0; 256]; 2],
            last_lutuv: [[0; 256]; 2],
            last_use_ic: false,
            next_luty: [[0; 256]; 2],
            next_lutuv: [[0; 256]; 2],
            next_use_ic: false,
        }
    }
}

/// `INIT_LUT` (`vc1.c`).
fn init_lut(lumscale: u8, lumshift: u8, luty: &mut [u8; 256], lutuv: &mut [u8; 256], chain: bool) {
    let (scale, shift) = if lumscale == 0 {
        let mut shift = (255 - lumshift as i32 * 2) * 64;
        if lumshift > 31 {
            shift += 128 << 6;
        }
        (-64, shift)
    } else {
        let scale = lumscale as i32 + 32;
        let shift = if lumshift > 31 {
            (lumshift as i32 - 64) * 64
        } else {
            lumshift as i32 * 64
        };
        (scale, shift)
    };
    for i in 0..256 {
        let iy = if chain { luty[i] as i32 } else { i as i32 };
        let iu = if chain { lutuv[i] as i32 } else { i as i32 };
        luty[i] = ((scale * iy + shift + 32) >> 6).clamp(0, 255) as u8;
        lutuv[i] = ((scale * (iu - 128) + 128 * 64 + 32) >> 6).clamp(0, 255) as u8;
    }
}

impl IntensityState {
    /// `rotate_luts` for a non-B picture: swap last/next and reset the
    /// current (= next) LUTs to identity. B pictures do not touch the
    /// last/next chain, so skipping them is equivalent.
    pub fn rotate_for_reference_picture(&mut self) {
        std::mem::swap(&mut self.last_luty, &mut self.next_luty);
        std::mem::swap(&mut self.last_lutuv, &mut self.next_lutuv);
        std::mem::swap(&mut self.last_use_ic, &mut self.next_use_ic);
        // curr_luty is next_luty in C: reset it (identity), use_ic = 0.
        init_lut(
            32,
            0,
            &mut self.next_luty[0],
            &mut self.next_lutuv[0],
            false,
        );
        init_lut(
            32,
            0,
            &mut self.next_luty[1],
            &mut self.next_lutuv[1],
            false,
        );
        self.next_use_ic = false;
    }

    /// Fill the chained last LUTs for an intensity-compensated P picture.
    pub fn apply_p_intensity(&mut self, lumscale: u8, lumshift: u8, lumscale2: u8, lumshift2: u8) {
        init_lut(
            lumscale,
            lumshift,
            &mut self.last_luty[0],
            &mut self.last_lutuv[0],
            true,
        );
        init_lut(
            lumscale2,
            lumshift2,
            &mut self.last_luty[1],
            &mut self.last_lutuv[1],
            true,
        );
        self.last_use_ic = true;
    }

    pub fn luty(&self) -> &[[u8; 256]; 2] {
        &self.last_luty
    }

    pub fn lutuv(&self) -> &[[u8; 256]; 2] {
        &self.last_lutuv
    }

    pub fn use_ic(&self) -> bool {
        self.last_use_ic
    }
}

struct CurPlanes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    stride_y: usize,
    stride_uv: usize,
}

fn plane_of(n: usize) -> usize {
    if n < 4 { 0 } else { n - 3 }
}

fn block_dst(i: usize, cur: &mut CurPlanes, mb_x: usize, mb_y: usize) -> (&mut [u8], usize) {
    if i < 4 {
        let stride = cur.stride_y;
        let off = mb_y * 16 * stride + mb_x * 16 + (i & 1) * 8 + (i & 2) * 4 * stride;
        (&mut cur.y[off..], stride)
    } else if i == 4 {
        let stride = cur.stride_uv;
        let off = mb_y * 8 * stride + mb_x * 8;
        (&mut cur.u[off..], stride)
    } else {
        let stride = cur.stride_uv;
        let off = mb_y * 8 * stride + mb_x * 8;
        (&mut cur.v[off..], stride)
    }
}

struct PFrame {
    advanced: bool,
    mb_w: usize,
    mb_h: usize,
    mb_stride: usize,
    b8_stride: usize,
    res_rtm_flag: bool,
    pq: i32,
    halfpq: bool,
    pquantizer: bool,
    dc_table_index: u32,
    codingset: usize,
    codingset2: usize,
    mv_table_index: usize,
    cbptab: usize,
    k_x: u32,
    k_y: u32,
    range_x: i32,
    range_y: i32,
    quarter_sample: bool,
    ttmbf: bool,
    ttfrm: u8,
    tt_index: usize,
    dquantfrm: bool,
    dqprofile: u32,
    dqsbedge: u32,
    dqbilevel: bool,
    altpq: i32,
    esc3_level_length: u32,
    esc3_run_length: u32,
    overlap: bool,
    rangeredfrm: bool,
    mv_type_plane: Option<Bitplane>,
    mv_type_is_raw: bool,
    skip_plane: Bitplane,
    skip_is_raw: bool,
    // per-frame grids
    qscale: Vec<i32>,
    mb_type: [Vec<u8>; 3],
    dc: [Vec<i32>; 3],
    ac: [Vec<[i32; 16]>; 3],
    mv: Vec<[i16; 2]>,
    blocks: [Vec<[i32; 64]>; 3],
    /// Blocks decoded as intra and still awaiting the deferred put
    /// (`vc1_put_blocks_clamped`). Separate from `mb_type` because a slice
    /// start clears the row-above `mb_type` prediction base while those
    /// pixels still have to be written.
    put_pending: [Vec<bool>; 3],
    // per-MB state
    mb_x: usize,
    mb_y: usize,
    first_slice_line: bool,
    mb_intra: bool,
    mb_has_coeffs: bool,
    ac_pred: bool,
}

impl PFrame {
    fn block_wrap(&self, n: usize) -> usize {
        if n < 4 {
            self.b8_stride
        } else {
            self.mb_stride
        }
    }

    fn block_index(&self, n: usize) -> usize {
        if n < 4 {
            (2 * self.mb_y + (n >> 1)) * self.b8_stride + 2 * self.mb_x + (n & 1)
        } else {
            (self.mb_y + 1) * self.mb_stride + self.mb_x
        }
    }

    /// `vc1_decode_ac_coeff`: returns (last, skip, value).
    fn decode_ac_coeff(
        &mut self,
        br: &mut BitReader<'_>,
        codingset: usize,
    ) -> Result<(bool, i32, i32)> {
        let size = AC_SIZES[codingset] as i32;
        let mut index = decode_ac(br, codingset)?;
        let (mut run, mut level, lst);
        let sign: bool;
        if index != size - 1 {
            let (r, l) = INDEX_DECODE_TABLE[codingset][index as usize];
            run = r as i32;
            level = l as i32;
            lst = index >= LAST_DECODE_TABLE[codingset];
            sign = br.read_flag()?;
        } else {
            let escape = br.decode210()?;
            if escape != 2 {
                index = decode_ac(br, codingset)?;
                if index >= size - 1 {
                    return Err(invalid());
                }
                let (r, l) = INDEX_DECODE_TABLE[codingset][index as usize];
                run = r as i32;
                level = l as i32;
                lst = index >= LAST_DECODE_TABLE[codingset];
                if escape == 0 {
                    if lst {
                        if run < 0 || run as usize >= 44 {
                            return Err(invalid());
                        }
                        level += LAST_DELTA_LEVEL_TABLE[codingset][run as usize] as i32;
                    } else {
                        if run < 0 || run as usize >= 31 {
                            return Err(invalid());
                        }
                        level += DELTA_LEVEL_TABLE[codingset][run as usize] as i32;
                    }
                } else {
                    if lst {
                        if level < 0 || level as usize >= 10 {
                            return Err(invalid());
                        }
                        run += LAST_DELTA_RUN_TABLE[codingset][level as usize] as i32 + 1;
                    } else {
                        if level < 0 || level as usize >= 57 {
                            return Err(invalid());
                        }
                        run += DELTA_RUN_TABLE[codingset][level as usize] as i32 + 1;
                    }
                }
                sign = br.read_flag()?;
            } else {
                lst = br.read_flag()?;
                if self.esc3_level_length == 0 {
                    if self.pq < 8 || self.dquantfrm {
                        self.esc3_level_length = br.read_bits(3)?;
                        if self.esc3_level_length == 0 {
                            self.esc3_level_length = br.read_bits(2)? + 8;
                        }
                    } else {
                        self.esc3_level_length = br.read_unary(true, 6)? + 2;
                    }
                    self.esc3_run_length = 3 + br.read_bits(2)?;
                }
                run = br.read_bits(self.esc3_run_length as usize)? as i32;
                sign = br.read_flag()?;
                level = br.read_bits(self.esc3_level_length as usize)? as i32;
            }
        }
        let s = sign as i32;
        let value = (level ^ -s) + s;
        Ok((lst, run, value))
    }

    /// `GET_MQUANT` (`vc1_block.c`).
    fn get_mquant(&mut self, br: &mut BitReader<'_>) -> Result<i32> {
        let mut mquant = self.pq;
        if self.dquantfrm {
            let mut edges = 0i32;
            if self.dqprofile == 3 {
                if self.dqbilevel {
                    mquant = if br.read_flag()? {
                        -self.altpq
                    } else {
                        self.pq
                    };
                } else {
                    let mqdiff = br.read_bits(3)? as i32;
                    mquant = if mqdiff != 7 {
                        -self.pq - mqdiff
                    } else {
                        -(br.read_bits(5)? as i32)
                    };
                }
            }
            match self.dqprofile {
                2 => edges = 1 << self.dqsbedge,
                1 => edges = (3 << self.dqsbedge) % 15,
                0 => edges = 15,
                _ => {}
            }
            if edges & 1 != 0 && self.mb_x == 0 {
                mquant = -self.altpq;
            }
            if edges & 2 != 0 && self.mb_y == 0 {
                mquant = -self.altpq;
            }
            if edges & 4 != 0 && self.mb_x == self.mb_w.saturating_sub(1) {
                mquant = -self.altpq;
            }
            if edges & 8 != 0 && self.mb_y == self.mb_h.saturating_sub(1) {
                mquant = -self.altpq;
            }
            if mquant == 0 || !(-31..=31).contains(&mquant) {
                mquant = 1;
            }
        }
        Ok(mquant)
    }

    /// `GET_MVDATA` (`vc1_block.c`): returns the differential MV and sets
    /// `mb_intra` / `mb_has_coeffs`.
    fn get_mvdata(&mut self, br: &mut BitReader<'_>) -> Result<(i32, i32)> {
        const OFFSET: [i32; 9] = [0, 1, 3, 7, 15, 31, 63, 127, 255];
        const SIZE: [i32; 6] = [0, 2, 3, 4, 5, 8];
        let mut index = 1 + decode_mv_diff(br, self.mv_table_index)?;
        if index > 36 {
            self.mb_has_coeffs = true;
            index -= 37;
        } else {
            self.mb_has_coeffs = false;
        }
        self.mb_intra = false;
        let (mut dmv_x, mut dmv_y) = (0i32, 0i32);
        if index == 0 {
            // zero MV
        } else if index == 35 {
            dmv_x = br.read_bits(self.k_x as usize - 1 + usize::from(self.quarter_sample))? as i32;
            dmv_y = br.read_bits(self.k_y as usize - 1 + usize::from(self.quarter_sample))? as i32;
        } else if index == 36 {
            self.mb_intra = true;
        } else {
            let index1 = (index % 6) as usize;
            dmv_x = OFFSET[index1];
            let mut val = SIZE[index1] - i32::from(!self.quarter_sample && index1 == 5);
            if val > 0 {
                val = br.read_bits(val as usize)? as i32;
                let sign = -(val & 1);
                dmv_x = (sign ^ ((val >> 1) + dmv_x)) - sign;
            }
            let index1 = (index / 6) as usize;
            dmv_y = OFFSET[index1];
            let mut val = SIZE[index1] - i32::from(!self.quarter_sample && index1 == 5);
            if val > 0 {
                val = br.read_bits(val as usize)? as i32;
                let sign = -(val & 1);
                dmv_y = (sign ^ ((val >> 1) + dmv_y)) - sign;
            }
        }
        Ok((dmv_x, dmv_y))
    }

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

    /// `ff_vc1_pred_mv` restricted to progressive frame pictures (dir 0).
    fn pred_mv(
        &mut self,
        br: &mut BitReader<'_>,
        n: usize,
        dmv_x: i32,
        dmv_y: i32,
        mv1: bool,
    ) -> Result<()> {
        let (mut dmv_x, mut dmv_y) = (dmv_x, dmv_y);
        if !self.quarter_sample {
            dmv_x *= 2;
            dmv_y *= 2;
        }
        let xy = self.block_index(n);
        let wrap = self.b8_stride;
        if self.mb_intra {
            self.mv[xy] = [0, 0];
            if mv1 {
                for o in [1, wrap, wrap + 1] {
                    self.mv[xy + o] = [0, 0];
                }
            }
            return Ok(());
        }
        let a_valid = !self.first_slice_line || (n == 2 || n == 3);
        let mut b_valid = a_valid;
        let c_valid = self.mb_x > 0 || (n == 1 || n == 3);
        let off: isize;
        if mv1 {
            off = if self.mb_x == self.mb_w - 1 { -1 } else { 2 };
            b_valid = b_valid && self.mb_w > 1;
        } else {
            off = match n {
                0 => {
                    if self.res_rtm_flag {
                        if self.mb_x > 0 { -1 } else { 1 }
                    } else if self.mb_x > 0 {
                        -1
                    } else {
                        (2 * self.mb_w) as isize - self.b8_stride as isize - 1
                    }
                }
                1 => {
                    if self.mb_x == self.mb_w - 1 {
                        -1
                    } else {
                        1
                    }
                }
                2 => 1,
                _ => -1,
            };
        }
        let get = |grid: &Vec<[i16; 2]>, i: isize| -> [i16; 2] {
            if i < 0 {
                [0, 0]
            } else {
                grid.get(i as usize).copied().unwrap_or([0, 0])
            }
        };
        let a = if a_valid {
            get(&self.mv, xy as isize - wrap as isize)
        } else {
            [0, 0]
        };
        let b = if b_valid {
            get(&self.mv, xy as isize - wrap as isize + off)
        } else {
            [0, 0]
        };
        let c = if c_valid {
            get(&self.mv, xy as isize - 1)
        } else {
            [0, 0]
        };
        let num_samefield = usize::from(a_valid) + usize::from(b_valid) + usize::from(c_valid);
        let (mut px, mut py);
        if a_valid {
            px = a[0] as i32;
            py = a[1] as i32;
        } else if c_valid {
            px = c[0] as i32;
            py = c[1] as i32;
        } else if b_valid {
            px = b[0] as i32;
            py = b[1] as i32;
        } else {
            px = 0;
            py = 0;
        }
        if num_samefield > 1 {
            px = Self::mid_pred(a[0] as i32, b[0] as i32, c[0] as i32);
            py = Self::mid_pred(a[1] as i32, b[1] as i32, c[1] as i32);
        }
        // Pullback MV (8.3.5.3.4).
        let mv_pull = if mv1 { -60 } else { -28 };
        let qx = (self.mb_x << 6) as i32 + if n == 1 || n == 3 { 32 } else { 0 };
        let qy = (self.mb_y << 6) as i32 + if n == 2 || n == 3 { 32 } else { 0 };
        let x_max = (self.mb_w << 6) as i32 - 4;
        let y_max = (self.mb_h << 6) as i32 - 4;
        if qx + px < mv_pull {
            px = mv_pull - qx;
        }
        if qy + py < mv_pull {
            py = mv_pull - qy;
        }
        if qx + px > x_max {
            px = x_max - qx;
        }
        if qy + py > y_max {
            py = y_max - qy;
        }
        // Hybrid prediction (8.3.5.3.5).
        let hybridmv_thresh = 32;
        if a_valid && c_valid {
            let sum = if self.mb_type[0].get(xy - wrap).copied().unwrap_or(0) != 0 {
                px.abs() + py.abs()
            } else {
                (px - a[0] as i32).abs() + (py - a[1] as i32).abs()
            };
            if sum > hybridmv_thresh {
                if br.read_flag()? {
                    px = a[0] as i32;
                    py = a[1] as i32;
                } else {
                    px = c[0] as i32;
                    py = c[1] as i32;
                }
            } else {
                let sum = if self.mb_type[0].get(xy - 1).copied().unwrap_or(0) != 0 {
                    px.abs() + py.abs()
                } else {
                    (px - c[0] as i32).abs() + (py - c[1] as i32).abs()
                };
                if sum > hybridmv_thresh {
                    if br.read_flag()? {
                        px = a[0] as i32;
                        py = a[1] as i32;
                    } else {
                        px = c[0] as i32;
                        py = c[1] as i32;
                    }
                }
            }
        }
        let rx = self.range_x;
        let ry = self.range_y;
        let vx = ((px + dmv_x + rx) & ((rx << 1) - 1)) - rx;
        let vy = ((py + dmv_y + ry) & ((ry << 1) - 1)) - ry;
        self.mv[xy] = [vx as i16, vy as i16];
        if mv1 {
            for o in [1, wrap, wrap + 1] {
                self.mv[xy + o] = self.mv[xy];
            }
        }
        Ok(())
    }
}

impl PFrame {
    fn block_index_coord(&self, mb_x: usize, mb_y: usize, n: usize) -> usize {
        if n < 4 {
            (2 * mb_y + (n >> 1)) * self.b8_stride + 2 * mb_x + (n & 1)
        } else {
            (mb_y + 1) * self.mb_stride + mb_x
        }
    }

    fn scale_dc(v: i32, q2: i32, dqscale_index: usize) -> i32 {
        let t = WMV3_DC_SCALE_TABLE[q2.clamp(0, 31) as usize] as i32;
        v.wrapping_mul(t)
            .wrapping_mul(DQSCALE_TABLE[dqscale_index])
            .wrapping_add(0x20000)
            >> 18
    }

    /// `ff_vc1_pred_dc` for intra blocks inside P pictures: returns
    /// (prediction, prediction-direction-is-left).
    fn pred_dc(&self, n: usize, a_avail: bool, c_avail: bool) -> (i32, bool) {
        let mb_pos = self.mb_y * self.mb_stride + self.mb_x;
        let q1 = self.qscale[mb_pos].abs();
        let dqscale_index = WMV3_DC_SCALE_TABLE[q1.clamp(0, 31) as usize] as i32 - 1;
        if dqscale_index < 0 {
            return (0, false);
        }
        let dqidx = dqscale_index as usize;
        let idx = self.block_index_coord(self.mb_x, self.mb_y, n);
        let wrap = self.block_wrap(n);
        let plane = plane_of(n);
        let dc = &self.dc[plane];
        let read = |i: isize| -> i32 {
            if i < 0 {
                0
            } else {
                dc.get(i as usize).copied().unwrap_or(0)
            }
        };
        let mut c = read(idx as isize - 1);
        let mut b = read(idx as isize - 1 - wrap as isize);
        let mut a = read(idx as isize - wrap as isize);
        if c_avail && n != 1 && n != 3 {
            let q2 = self.qscale[mb_pos - 1].abs();
            if q2 != 0 && q2 != q1 {
                c = Self::scale_dc(c, q2, dqidx);
            }
        }
        if a_avail && n != 2 && n != 3 {
            let q2 = self.qscale[mb_pos - self.mb_stride].abs();
            if q2 != 0 && q2 != q1 {
                a = Self::scale_dc(a, q2, dqidx);
            }
        }
        if a_avail && c_avail && n != 3 {
            let mut off = mb_pos as isize;
            if n != 1 {
                off -= 1;
            }
            if n != 2 {
                off -= self.mb_stride as isize;
            }
            if off >= 0 {
                let q2 = self.qscale[off as usize].abs();
                if q2 != 0 && q2 != q1 {
                    b = Self::scale_dc(b, q2, dqidx);
                }
            }
        }
        if c_avail && (!a_avail || (a - b).abs() <= (b - c).abs()) {
            (c, true)
        } else if a_avail {
            (a, false)
        } else {
            (0, true)
        }
    }

    /// `vc1_decode_intra_block`: decode one intra block inside a P MB
    /// (DC prediction via ff_vc1_pred_dc, AC prediction, dequant).
    #[allow(clippy::too_many_arguments)]
    fn decode_intra_block(
        &mut self,
        br: &mut BitReader<'_>,
        n: usize,
        coded: bool,
        mquant: i32,
        codingset: usize,
        a_avail: bool,
        c_avail: bool,
    ) -> Result<[i32; 64]> {
        let mut block = [0i32; 64];
        let quant = mquant.abs().clamp(0, 31);
        let dc_scale = WMV3_DC_SCALE_TABLE[quant as usize] as i32;
        let mut dcdiff = decode_dc(br, self.dc_table_index, n >= 4)?;
        if dcdiff != 0 {
            let m = if quant == 1 || quant == 2 {
                (3 - quant) as usize
            } else {
                0
            };
            if dcdiff == 119 {
                dcdiff = br.read_bits(8 + m)? as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + br.read_bits(m)? as i32 - ((1 << m) - 1);
            }
            if br.read_flag()? {
                dcdiff = -dcdiff;
            }
        }
        let (pred, mut dc_pred_dir) = self.pred_dc(n, a_avail, c_avail);
        dcdiff += pred;
        let plane = plane_of(n);
        let idx = self.block_index_coord(self.mb_x, self.mb_y, n);
        self.dc[plane][idx] = dcdiff;
        block[0] = dcdiff * dc_scale;

        let mut use_pred = self.ac_pred;
        if !a_avail {
            dc_pred_dir = true;
        }
        if !c_avail {
            dc_pred_dir = false;
        }
        if !a_avail && !c_avail {
            use_pred = false;
        }
        let mb_pos = self.mb_y * self.mb_stride + self.mb_x;
        let q1 = self.qscale[mb_pos];
        let mut q2 = 0i32;
        if dc_pred_dir && c_avail && mb_pos > 0 {
            q2 = self.qscale[mb_pos - 1];
        }
        if !dc_pred_dir && a_avail && mb_pos >= self.mb_stride {
            q2 = self.qscale[mb_pos - self.mb_stride];
        }
        if dc_pred_dir && n == 1 {
            q2 = q1;
        }
        if !dc_pred_dir && n == 2 {
            q2 = q1;
        }
        if n == 3 {
            q2 = q1;
        }
        let src_idx = if dc_pred_dir {
            idx as isize - 1
        } else {
            idx as isize - self.block_wrap(n) as isize
        };
        let src_ac = if src_idx < 0 {
            [0i32; 16]
        } else {
            self.ac[plane]
                .get(src_idx as usize)
                .copied()
                .unwrap_or([0; 16])
        };
        let scale = quant * 2
            + if mquant < 0 {
                0
            } else {
                i32::from(self.halfpq)
            };

        if coded {
            let mut last = false;
            let mut i = 1i32;
            while !last {
                let (l, skip, value) = self.decode_ac_coeff(br, codingset)?;
                last = l;
                i += skip;
                if i > 63 {
                    break;
                }
                block[ZZ_8X8[0][i as usize] as usize] = value;
                i += 1;
            }
            if use_pred {
                let q1t = q1.abs() * 2 + if q1 < 0 { 0 } else { i32::from(self.halfpq) } - 1;
                if q1t < 1 {
                    return Err(invalid());
                }
                let q2t = if q2 != 0 {
                    q2.abs() * 2 + if q2 < 0 { 0 } else { i32::from(self.halfpq) } - 1
                } else {
                    0
                };
                if q2t != 0 && q1t != q2t {
                    let dq = DQSCALE_TABLE[(q1t - 1) as usize];
                    if dc_pred_dir {
                        for k in 1..8 {
                            block[k] = block[k].wrapping_add(
                                (src_ac[k])
                                    .wrapping_mul(q2t)
                                    .wrapping_mul(dq)
                                    .wrapping_add(0x20000)
                                    >> 18,
                            );
                        }
                    } else {
                        for k in 1..8 {
                            block[k << 3] = block[k << 3].wrapping_add(
                                (src_ac[k + 8])
                                    .wrapping_mul(q2t)
                                    .wrapping_mul(dq)
                                    .wrapping_add(0x20000)
                                    >> 18,
                            );
                        }
                    }
                } else if dc_pred_dir {
                    for k in 1..8 {
                        block[k] += src_ac[k];
                    }
                } else {
                    for k in 1..8 {
                        block[k << 3] += src_ac[k + 8];
                    }
                }
            }
            let mut ac_cur = [0i32; 16];
            for k in 1..8 {
                ac_cur[k] = block[k];
                ac_cur[k + 8] = block[k << 3];
            }
            self.ac[plane][idx] = ac_cur;
            for k in 1..64 {
                if block[k] != 0 {
                    block[k] *= scale;
                    if !self.pquantizer {
                        block[k] += if block[k] < 0 { -quant } else { quant };
                    }
                }
            }
        } else {
            let mut ac_cur = [0i32; 16];
            if use_pred {
                if dc_pred_dir {
                    ac_cur[..8].copy_from_slice(&src_ac[..8]);
                    let q1t = q1.abs() * 2 + if q1 < 0 { 0 } else { i32::from(self.halfpq) } - 1;
                    if q1t < 1 {
                        return Err(invalid());
                    }
                    let q2t = if q2 != 0 {
                        q2.abs() * 2 + if q2 < 0 { 0 } else { i32::from(self.halfpq) } - 1
                    } else {
                        0
                    };
                    if q2t != 0 && q1t != q2t {
                        let dq = DQSCALE_TABLE[(q1t - 1) as usize];
                        for k in 1..8 {
                            ac_cur[k] = ((ac_cur[k] as i64 * q2t as i64 * dq as i64 + 0x20000)
                                >> 18) as i32;
                        }
                    }
                } else {
                    ac_cur[8..16].copy_from_slice(&src_ac[8..16]);
                    let q1t = q1.abs() * 2 + if q1 < 0 { 0 } else { i32::from(self.halfpq) } - 1;
                    if q1t < 1 {
                        return Err(invalid());
                    }
                    let q2t = if q2 != 0 {
                        q2.abs() * 2 + if q2 < 0 { 0 } else { i32::from(self.halfpq) } - 1
                    } else {
                        0
                    };
                    if q2t != 0 && q1t != q2t {
                        let dq = DQSCALE_TABLE[(q1t - 1) as usize];
                        for k in 1..8 {
                            ac_cur[k + 8] = ((ac_cur[k + 8] as i64 * q2t as i64 * dq as i64
                                + 0x20000)
                                >> 18) as i32;
                        }
                    }
                }
            }
            self.ac[plane][idx] = ac_cur;
            if use_pred {
                if dc_pred_dir {
                    for k in 1..8 {
                        block[k] = ac_cur[k] * scale;
                        if !self.pquantizer && block[k] != 0 {
                            block[k] += if block[k] < 0 { -quant } else { quant };
                        }
                    }
                } else {
                    for k in 1..8 {
                        block[k << 3] = ac_cur[k + 8] * scale;
                        if !self.pquantizer && block[k << 3] != 0 {
                            block[k << 3] += if block[k << 3] < 0 { -quant } else { quant };
                        }
                    }
                }
            }
        }
        Ok(block)
    }

    /// `vc1_decode_p_block`: AC decode + inverse transform of a coded
    /// inter block straight into the destination plane.
    #[allow(clippy::too_many_arguments)]
    fn decode_p_block(
        &mut self,
        br: &mut BitReader<'_>,
        mquant: i32,
        ttmb_in: i32,
        first_block: bool,
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<u32> {
        let mut block = [0i32; 64];
        let mut subblkpat = 0i32;
        let ttmb = ttmb_in;
        let mut ttblk = (ttmb & 7) as usize;
        let quant = mquant.abs();
        let scale = quant * 2
            + if mquant < 0 {
                0
            } else {
                i32::from(self.halfpq)
            };
        let pat: u32;
        if ttmb == -1 {
            ttblk = TTBLK_TO_TT[self.tt_index][decode_ttblk(br, self.tt_index)? as usize] as usize;
        }
        if ttblk == TT_4X4 as usize {
            subblkpat = !(decode_subblkpat(br, self.tt_index)? + 1);
        }
        if ttblk != TT_8X8 as usize
            && ttblk != TT_4X4 as usize
            && (self.ttmbf
                || (ttmb != -1 && (ttmb & 8) != 0 && !first_block)
                || (!self.res_rtm_flag && !first_block))
        {
            subblkpat = br.decode012()? as i32;
            if subblkpat != 0 {
                subblkpat ^= 3;
            }
            if ttblk == TT_8X4_TOP as usize || ttblk == TT_8X4_BOTTOM as usize {
                ttblk = TT_8X4 as usize;
            }
            if ttblk == TT_4X8_RIGHT as usize || ttblk == TT_4X8_LEFT as usize {
                ttblk = TT_4X8 as usize;
            }
        }
        if ttblk == TT_8X4_TOP as usize || ttblk == TT_8X4_BOTTOM as usize {
            subblkpat = 2 - i32::from(ttblk == TT_8X4_TOP as usize);
            ttblk = TT_8X4 as usize;
        }
        if ttblk == TT_4X8_RIGHT as usize || ttblk == TT_4X8_LEFT as usize {
            subblkpat = 2 - i32::from(ttblk == TT_4X8_LEFT as usize);
            ttblk = TT_4X8 as usize;
        }
        match ttblk {
            x if x == TT_8X8 as usize => {
                pat = 0xF;
                let mut i = 0i32;
                let mut last = false;
                while !last {
                    let (l, skip, value) = self.decode_ac_coeff(br, self.codingset2)?;
                    last = l;
                    i += skip;
                    if i > 63 {
                        break;
                    }
                    let idx = ZZ_8X8[0][i as usize] as usize;
                    i += 1;
                    block[idx] = value * scale;
                    if !self.pquantizer {
                        block[idx] += if block[idx] < 0 { -quant } else { quant };
                    }
                }
                if i == 1 {
                    inv_trans_8x8_dc(dst, dst_stride, &block);
                } else {
                    inv_trans_8x8(&mut block);
                    add_pixels_clamped(&block, dst, dst_stride);
                }
            }
            x if x == TT_4X4 as usize => {
                pat = (!subblkpat & 0xF) as u32;
                for j in 0..4usize {
                    let mut last = subblkpat & (1 << (3 - j)) != 0;
                    let mut i = 0i32;
                    let off = (j & 1) * 4 + (j & 2) * 16;
                    while !last {
                        let (l, skip, value) = self.decode_ac_coeff(br, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 15 {
                            break;
                        }
                        let idx = SIMPLE_PROGRESSIVE_4X4_ZZ[i as usize] as usize;
                        i += 1;
                        block[idx + off] = value * scale;
                        if !self.pquantizer {
                            block[idx + off] += if block[idx + off] < 0 { -quant } else { quant };
                        }
                    }
                    if subblkpat & (1 << (3 - j)) == 0 {
                        let pos = (j & 1) * 4 + (j & 2) * 2 * dst_stride;
                        if i == 1 {
                            inv_trans_4x4_dc(&mut dst[pos..], dst_stride, &block[off..]);
                        } else {
                            inv_trans_4x4(&mut dst[pos..], dst_stride, &mut block[off..]);
                        }
                    }
                }
            }
            x if x == TT_8X4 as usize => {
                pat = (!((subblkpat & 2) * 6 + (subblkpat & 1) * 3) & 0xF) as u32;
                for j in 0..2usize {
                    let mut last = subblkpat & (1 << (1 - j)) != 0;
                    let mut i = 0i32;
                    let off = j * 32;
                    while !last {
                        let (l, skip, value) = self.decode_ac_coeff(br, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 31 {
                            break;
                        }
                        let zz: &[u8] = if self.advanced {
                            &ADV_PROGRESSIVE_8X4_ZZ
                        } else {
                            &WMV2_SCANTABLE_A
                        };
                        let idx = zz[i as usize] as usize + off;
                        i += 1;
                        block[idx] = value * scale;
                        if !self.pquantizer {
                            block[idx] += if block[idx] < 0 { -quant } else { quant };
                        }
                    }
                    if subblkpat & (1 << (1 - j)) == 0 {
                        let pos = j * 4 * dst_stride;
                        if i == 1 {
                            inv_trans_8x4_dc(&mut dst[pos..], dst_stride, &block[off..]);
                        } else {
                            inv_trans_8x4(&mut dst[pos..], dst_stride, &mut block[off..]);
                        }
                    }
                }
            }
            _ => {
                pat = (!(subblkpat * 5) & 0xF) as u32;
                for j in 0..2usize {
                    let mut last = subblkpat & (1 << (1 - j)) != 0;
                    let mut i = 0i32;
                    let off = j * 4;
                    while !last {
                        let (l, skip, value) = self.decode_ac_coeff(br, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 31 {
                            break;
                        }
                        let zz: &[u8] = if self.advanced {
                            &ADV_PROGRESSIVE_4X8_ZZ
                        } else {
                            &WMV2_SCANTABLE_B
                        };
                        let idx = zz[i as usize] as usize + off;
                        i += 1;
                        block[idx] = value * scale;
                        if !self.pquantizer {
                            block[idx] += if block[idx] < 0 { -quant } else { quant };
                        }
                    }
                    if subblkpat & (1 << (1 - j)) == 0 {
                        let pos = j * 4;
                        if i == 1 {
                            inv_trans_4x8_dc(&mut dst[pos..], dst_stride, &block[off..]);
                        } else {
                            inv_trans_4x8(&mut dst[pos..], dst_stride, &mut block[off..]);
                        }
                    }
                }
            }
        }
        Ok(pat)
    }

    fn decode_p_mb(
        &mut self,
        br: &mut BitReader<'_>,
        cur: &mut CurPlanes,
        mc: &McCtx,
        refp: &RefPlanes<'_>,
    ) -> Result<()> {
        let mb_pos = self.mb_y * self.mb_stride + self.mb_x;
        let plane_pos = self.mb_y * self.mb_w + self.mb_x;
        let mut ttmb = self.ttfrm as i32;
        let mut first_block = true;
        let mut block_cbp = 0u32;
        let mut block_intra = 0u32;
        let fourmv = if self.mv_type_is_raw {
            br.read_flag()?
        } else {
            self.mv_type_plane
                .as_ref()
                .map(|p| p.bits[plane_pos] != 0)
                .unwrap_or(false)
        };
        let skipped = if self.skip_is_raw {
            br.read_flag()?
        } else {
            self.skip_plane.bits[plane_pos] != 0
        };
        if !fourmv {
            if !skipped {
                let (dmv_x, dmv_y) = self.get_mvdata(br)?;
                let mb_has_coeffs = self.mb_has_coeffs;
                self.pred_mv(br, 0, dmv_x, dmv_y, true)?;
                let mut cbp = 0u32;
                let mquant = if self.mb_intra && !mb_has_coeffs {
                    let m = self.get_mquant(br)?;
                    self.ac_pred = br.read_flag()?;
                    m
                } else if mb_has_coeffs {
                    if self.mb_intra {
                        self.ac_pred = br.read_flag()?;
                    }
                    cbp = decode_cbpcy_p(br, self.cbptab)? as u32;
                    self.get_mquant(br)?
                } else {
                    self.pq
                };
                self.qscale[mb_pos] = mquant;
                if !self.ttmbf && !self.mb_intra && mb_has_coeffs {
                    ttmb = decode_ttmb(br, self.tt_index)?;
                }
                if !self.mb_intra {
                    let mv = self.mv[self.block_index(0)];
                    mc.mc_1mv(
                        refp,
                        &mut cur.y,
                        &mut cur.u,
                        &mut cur.v,
                        cur.stride_y,
                        cur.stride_uv,
                        self.mb_x,
                        self.mb_y,
                        mv[0] as i32,
                        mv[1] as i32,
                    )?;
                }
                for i in 0..6usize {
                    let idx = self.block_index(i);
                    let plane = plane_of(i);
                    self.dc[plane][idx] = 0;
                    let val = (cbp >> (5 - i)) & 1;
                    self.mb_type[plane][idx] = u8::from(self.mb_intra);
                    if self.mb_intra {
                        let wrap = self.block_wrap(i);
                        let a_avail = (i == 2 || i == 3 || !self.first_slice_line)
                            && self.mb_type[plane][idx - wrap] != 0;
                        let c_avail = (i == 1 || i == 3 || self.mb_x > 0)
                            && self.mb_type[plane][idx - 1] != 0;
                        let mut block = self.decode_intra_block(
                            br,
                            i,
                            val != 0,
                            mquant,
                            if i < 4 {
                                self.codingset
                            } else {
                                self.codingset2
                            },
                            a_avail,
                            c_avail,
                        )?;
                        inv_trans_8x8(&mut block);
                        if self.rangeredfrm {
                            for j in 0..64 {
                                block[j] *= 2;
                            }
                        }
                        self.blocks[plane][idx] = block;
                        self.put_pending[plane][idx] = true;
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if val != 0 {
                        let (dst, stride) = block_dst(i, cur, self.mb_x, self.mb_y);
                        let pat =
                            self.decode_p_block(br, mquant, ttmb, first_block, dst, stride)?;
                        block_cbp |= pat << (i << 2);
                        if !self.ttmbf && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            } else {
                self.mb_intra = false;
                for i in 0..6usize {
                    let idx = self.block_index(i);
                    let plane = plane_of(i);
                    self.mb_type[plane][idx] = 0;
                    self.dc[plane][idx] = 0;
                }
                self.qscale[mb_pos] = 0;
                self.pred_mv(br, 0, 0, 0, true)?;
                let mv = self.mv[self.block_index(0)];
                mc.mc_1mv(
                    refp,
                    &mut cur.y,
                    &mut cur.u,
                    &mut cur.v,
                    cur.stride_y,
                    cur.stride_uv,
                    self.mb_x,
                    self.mb_y,
                    mv[0] as i32,
                    mv[1] as i32,
                )?;
            }
        } else if !skipped {
            let mut intra_count = 0i32;
            let mut coded_inter = false;
            let mut is_intra = [false; 6];
            let mut is_coded = [false; 6];
            let cbp = decode_cbpcy_p(br, self.cbptab)? as u32;
            for i in 0..6usize {
                let val = (cbp >> (5 - i)) & 1;
                let idx = self.block_index(i);
                let plane = plane_of(i);
                self.dc[plane][idx] = 0;
                self.mb_intra = false;
                if i < 4 {
                    let (mut dmv_x, mut dmv_y) = (0i32, 0i32);
                    self.mb_has_coeffs = false;
                    if val != 0 {
                        let r = self.get_mvdata(br)?;
                        dmv_x = r.0;
                        dmv_y = r.1;
                    }
                    self.pred_mv(br, i, dmv_x, dmv_y, false)?;
                    if !self.mb_intra {
                        let mv = self.mv[idx];
                        mc.mc_4mv_luma(
                            refp,
                            &mut cur.y,
                            cur.stride_y,
                            self.mb_x,
                            self.mb_y,
                            i,
                            mv[0] as i32,
                            mv[1] as i32,
                        )?;
                    }
                    intra_count += i32::from(self.mb_intra);
                    is_intra[i] = self.mb_intra;
                    is_coded[i] = self.mb_has_coeffs;
                }
                if i & 4 != 0 {
                    is_intra[i] = intra_count >= 3;
                    is_coded[i] = val != 0;
                }
                if i == 4 {
                    let base = self.block_index(0);
                    let wrap = self.b8_stride;
                    let mvs = [
                        self.mv[base],
                        self.mv[base + 1],
                        self.mv[base + wrap],
                        self.mv[base + wrap + 1],
                    ];
                    let is4 = [is_intra[0], is_intra[1], is_intra[2], is_intra[3]];
                    mc.mc_4mv_chroma(
                        refp,
                        &mut cur.u,
                        &mut cur.v,
                        cur.stride_uv,
                        self.mb_x,
                        self.mb_y,
                        &mvs,
                        &is4,
                    )?;
                }
                self.mb_type[plane][idx] = u8::from(is_intra[i]);
                if !coded_inter {
                    coded_inter = !is_intra[i] && is_coded[i];
                }
            }
            if intra_count > 0 || coded_inter {
                let mquant = self.get_mquant(br)?;
                self.qscale[mb_pos] = mquant;
                let mut intrapred = false;
                for i in 0..6usize {
                    if is_intra[i] {
                        let idx = self.block_index(i);
                        let wrap = self.block_wrap(i);
                        let plane = plane_of(i);
                        if ((!self.first_slice_line || i == 2 || i == 3)
                            && self.mb_type[plane][idx - wrap] != 0)
                            || ((self.mb_x > 0 || i == 1 || i == 3)
                                && self.mb_type[plane][idx - 1] != 0)
                        {
                            intrapred = true;
                            break;
                        }
                    }
                }
                self.ac_pred = if intrapred { br.read_flag()? } else { false };
                if !self.ttmbf && coded_inter {
                    ttmb = decode_ttmb(br, self.tt_index)?;
                }
                for i in 0..6usize {
                    self.mb_intra = is_intra[i];
                    if is_intra[i] {
                        let idx = self.block_index(i);
                        let plane = plane_of(i);
                        let wrap = self.block_wrap(i);
                        let a_avail = (i == 2 || i == 3 || !self.first_slice_line)
                            && self.mb_type[plane][idx - wrap] != 0;
                        let c_avail = (i == 1 || i == 3 || self.mb_x > 0)
                            && self.mb_type[plane][idx - 1] != 0;
                        let mut block = self.decode_intra_block(
                            br,
                            i,
                            is_coded[i],
                            mquant,
                            if i < 4 {
                                self.codingset
                            } else {
                                self.codingset2
                            },
                            a_avail,
                            c_avail,
                        )?;
                        inv_trans_8x8(&mut block);
                        if self.rangeredfrm {
                            for j in 0..64 {
                                block[j] *= 2;
                            }
                        }
                        self.blocks[plane][idx] = block;
                        self.put_pending[plane][idx] = true;
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if is_coded[i] {
                        let (dst, stride) = block_dst(i, cur, self.mb_x, self.mb_y);
                        let pat =
                            self.decode_p_block(br, mquant, ttmb, first_block, dst, stride)?;
                        block_cbp |= pat << (i << 2);
                        if !self.ttmbf && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            }
        } else {
            self.mb_intra = false;
            self.qscale[mb_pos] = 0;
            for i in 0..6usize {
                let idx = self.block_index(i);
                let plane = plane_of(i);
                self.mb_type[plane][idx] = 0;
                self.dc[plane][idx] = 0;
            }
            for i in 0..4usize {
                self.pred_mv(br, i, 0, 0, false)?;
                let mv = self.mv[self.block_index(i)];
                mc.mc_4mv_luma(
                    refp,
                    &mut cur.y,
                    cur.stride_y,
                    self.mb_x,
                    self.mb_y,
                    i,
                    mv[0] as i32,
                    mv[1] as i32,
                )?;
            }
            let base = self.block_index(0);
            let wrap = self.b8_stride;
            let mvs = [
                self.mv[base],
                self.mv[base + 1],
                self.mv[base + wrap],
                self.mv[base + wrap + 1],
            ];
            mc.mc_4mv_chroma(
                refp,
                &mut cur.u,
                &mut cur.v,
                cur.stride_uv,
                self.mb_x,
                self.mb_y,
                &mvs,
                &[false; 4],
            )?;
        }
        let _ = (block_cbp, block_intra);
        if self.overlap && self.pq >= 9 {
            self.p_overlap_filter();
        }
        Ok(())
    }
}

impl PFrame {
    fn get_luma_block(&self, mb_x: isize, mb_y: isize, c: usize) -> [i32; 64] {
        let bx = 2 * mb_x + (c & 1) as isize;
        let by = 2 * mb_y + (c >> 1) as isize;
        if bx < 0 || by < 0 || bx >= (self.mb_w * 2) as isize || by >= (self.mb_h * 2) as isize {
            return [0; 64];
        }
        self.blocks[0][by as usize * self.b8_stride + bx as usize]
    }

    fn put_luma_block(&mut self, mb_x: isize, mb_y: isize, c: usize, b: [i32; 64]) {
        let bx = 2 * mb_x + (c & 1) as isize;
        let by = 2 * mb_y + (c >> 1) as isize;
        if bx < 0 || by < 0 || bx >= (self.mb_w * 2) as isize || by >= (self.mb_h * 2) as isize {
            return;
        }
        self.blocks[0][by as usize * self.b8_stride + bx as usize] = b;
    }

    fn get_chroma_block(&self, plane: usize, mb_x: isize, mb_y: isize) -> [i32; 64] {
        if mb_x < 0 || mb_y < 0 || mb_x >= self.mb_w as isize || mb_y >= self.mb_h as isize {
            return [0; 64];
        }
        self.blocks[1 + plane][(mb_y as usize + 1) * self.mb_stride + mb_x as usize]
    }

    fn put_chroma_block(&mut self, plane: usize, mb_x: isize, mb_y: isize, b: [i32; 64]) {
        if mb_x < 0 || mb_y < 0 || mb_x >= self.mb_w as isize || mb_y >= self.mb_h as isize {
            return;
        }
        self.blocks[1 + plane][(mb_y as usize + 1) * self.mb_stride + mb_x as usize] = b;
    }

    fn h_overlap_pair(&mut self, left: Option<(isize, isize)>, right: (isize, isize), i: usize) {
        let (lmb, rmb) = (left.unwrap_or(right), right);
        let one = 1i32;
        match i {
            0 => {
                let mut a = self.get_luma_block(lmb.0, lmb.1, 1);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 0);
                crate::dsp::h_s_overlap(&mut a, &mut b, one);
                self.put_luma_block(lmb.0, lmb.1, 1, a);
                self.put_luma_block(rmb.0, rmb.1, 0, b);
            }
            1 => {
                let mut a = self.get_luma_block(rmb.0, rmb.1, 0);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 1);
                crate::dsp::h_s_overlap(&mut a, &mut b, one);
                self.put_luma_block(rmb.0, rmb.1, 0, a);
                self.put_luma_block(rmb.0, rmb.1, 1, b);
            }
            2 => {
                let mut a = self.get_luma_block(lmb.0, lmb.1, 3);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 2);
                crate::dsp::h_s_overlap(&mut a, &mut b, one);
                self.put_luma_block(lmb.0, lmb.1, 3, a);
                self.put_luma_block(rmb.0, rmb.1, 2, b);
            }
            3 => {
                let mut a = self.get_luma_block(rmb.0, rmb.1, 2);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 3);
                crate::dsp::h_s_overlap(&mut a, &mut b, one);
                self.put_luma_block(rmb.0, rmb.1, 2, a);
                self.put_luma_block(rmb.0, rmb.1, 3, b);
            }
            4 | 5 => {
                let p = i - 4;
                let mut a = self.get_chroma_block(p, lmb.0, lmb.1);
                let mut b = self.get_chroma_block(p, rmb.0, rmb.1);
                crate::dsp::h_s_overlap(&mut a, &mut b, one);
                self.put_chroma_block(p, lmb.0, lmb.1, a);
                self.put_chroma_block(p, rmb.0, rmb.1, b);
            }
            _ => {}
        }
    }

    fn v_overlap_pair(&mut self, top: (isize, isize), bottom: (isize, isize), i: usize) {
        match i {
            0 => {
                let mut a = self.get_luma_block(top.0, top.1, 2);
                let mut b = self.get_luma_block(bottom.0, bottom.1, 0);
                crate::dsp::v_s_overlap(&mut a, &mut b);
                self.put_luma_block(top.0, top.1, 2, a);
                self.put_luma_block(bottom.0, bottom.1, 0, b);
            }
            1 => {
                let mut a = self.get_luma_block(top.0, top.1, 3);
                let mut b = self.get_luma_block(bottom.0, bottom.1, 1);
                crate::dsp::v_s_overlap(&mut a, &mut b);
                self.put_luma_block(top.0, top.1, 3, a);
                self.put_luma_block(bottom.0, bottom.1, 1, b);
            }
            2 => {
                let mut a = self.get_luma_block(bottom.0, bottom.1, 0);
                let mut b = self.get_luma_block(bottom.0, bottom.1, 2);
                crate::dsp::v_s_overlap(&mut a, &mut b);
                self.put_luma_block(bottom.0, bottom.1, 0, a);
                self.put_luma_block(bottom.0, bottom.1, 2, b);
            }
            3 => {
                let mut a = self.get_luma_block(bottom.0, bottom.1, 1);
                let mut b = self.get_luma_block(bottom.0, bottom.1, 3);
                crate::dsp::v_s_overlap(&mut a, &mut b);
                self.put_luma_block(bottom.0, bottom.1, 1, a);
                self.put_luma_block(bottom.0, bottom.1, 3, b);
            }
            4 | 5 => {
                let p = i - 4;
                let mut a = self.get_chroma_block(p, top.0, top.1);
                let mut b = self.get_chroma_block(p, bottom.0, bottom.1);
                crate::dsp::v_s_overlap(&mut a, &mut b);
                self.put_chroma_block(p, top.0, top.1, a);
                self.put_chroma_block(p, bottom.0, bottom.1, b);
            }
            _ => {}
        }
    }

    /// `ff_vc1_p_overlap_filter` (progressive): smooths borders between
    /// neighbouring intra blocks.
    fn p_overlap_filter(&mut self) {
        for i in 0..6usize {
            if self.mb_x == 0 && (i & 5) != 1 {
                continue;
            }
            let idx = self.block_index(i);
            let plane = plane_of(i);
            if self.mb_type[plane][idx] != 0 && self.mb_type[plane][idx - 1] != 0 {
                let left = if self.mb_x > 0 {
                    Some((self.mb_x as isize - 1, self.mb_y as isize))
                } else {
                    None
                };
                self.h_overlap_pair(left, (self.mb_x as isize, self.mb_y as isize), i);
            }
        }
        for i in 0..6usize {
            if self.first_slice_line && (i & 2) == 0 {
                continue;
            }
            if self.mb_x > 0 {
                let idx = self.block_index(i);
                let plane = plane_of(i);
                let extra = usize::from(i > 3);
                if self.mb_type[plane][idx - 2 + extra] != 0
                    && self.mb_type[plane][idx - self.block_wrap(i) - 2 + extra] != 0
                {
                    let bottom = (self.mb_x as isize - 1, self.mb_y as isize);
                    let top = if self.first_slice_line {
                        bottom
                    } else {
                        (self.mb_x as isize - 1, self.mb_y as isize - 1)
                    };
                    self.v_overlap_pair(top, bottom, i);
                }
            }
            if self.mb_x == self.mb_w - 1 {
                let idx = self.block_index(i);
                let plane = plane_of(i);
                if self.mb_type[plane][idx] != 0
                    && self.mb_type[plane][idx - self.block_wrap(i)] != 0
                {
                    let bottom = (self.mb_x as isize, self.mb_y as isize);
                    let top = if self.first_slice_line {
                        bottom
                    } else {
                        (self.mb_x as isize, self.mb_y as isize - 1)
                    };
                    self.v_overlap_pair(top, bottom, i);
                }
            }
        }
    }

    /// Write every stored intra block into the picture (the C
    /// `vc1_put_blocks_clamped` pass with `put_signed = 1`, delayed to the
    /// end of the picture; equivalent because overlap filtering is the
    /// only later writer and it has finished by then).
    fn put_intra_blocks(&self, cur: &mut CurPlanes) {
        for mb_y in 0..self.mb_h {
            for mb_x in 0..self.mb_w {
                for n in 0..6usize {
                    let idx = self.block_index_coord(mb_x, mb_y, n);
                    let plane = plane_of(n);
                    if !self.put_pending[plane][idx] {
                        continue;
                    }
                    let blk = self.blocks[plane][idx];
                    let (dst, stride) = if n < 4 {
                        let off = mb_y * 16 * cur.stride_y
                            + mb_x * 16
                            + (n & 1) * 8
                            + (n >> 1) * 8 * cur.stride_y;
                        (&mut cur.y[off..], cur.stride_y)
                    } else if n == 4 {
                        let off = mb_y * 8 * cur.stride_uv + mb_x * 8;
                        (&mut cur.u[off..], cur.stride_uv)
                    } else {
                        let off = mb_y * 8 * cur.stride_uv + mb_x * 8;
                        (&mut cur.v[off..], cur.stride_uv)
                    };
                    put_signed_pixels_clamped(&blk, dst, stride);
                }
            }
        }
    }
}

/// Build a padded reference from a tight decoded frame (used for I/BI
/// pictures). Padding is edge-replicated; every FATE VC-1 sample is
/// MB-aligned, so this matches FFmpeg's decoded padded planes exactly.
pub fn ref_from_frame(
    frame: &Frame,
    mb_w: usize,
    mb_h: usize,
    h_edge_pos: usize,
    v_edge_pos: usize,
) -> Result<RefFrame> {
    let FrameData::Video(v) = &frame.data else {
        return Err(invalid());
    };
    let w = v.width as usize;
    let h = v.height as usize;
    if w == 0 || h == 0 || v.planes.len() < 3 {
        return Err(invalid());
    }
    let stride_y = mb_w * 16;
    let stride_uv = mb_w * 8;
    let mut y = vec![0u8; stride_y * mb_h * 16];
    for row in 0..h {
        let plane = &v.planes[0];
        let src = &plane.buffer.data()[plane.offset + row * plane.linesize..][..w];
        y[row * stride_y..][..w].copy_from_slice(src);
        for x in w..stride_y {
            y[row * stride_y + x] = y[row * stride_y + w - 1];
        }
    }
    for row in h..mb_h * 16 {
        y.copy_within((h - 1) * stride_y..h * stride_y, row * stride_y);
    }
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut planes = [
        vec![0u8; stride_uv * mb_h * 8],
        vec![0u8; stride_uv * mb_h * 8],
    ];
    for (pi, out) in planes.iter_mut().enumerate() {
        for row in 0..ch {
            let plane = &v.planes[pi + 1];
            let src = &plane.buffer.data()[plane.offset + row * plane.linesize..][..cw];
            out[row * stride_uv..][..cw].copy_from_slice(src);
            for x in cw..stride_uv {
                out[row * stride_uv + x] = out[row * stride_uv + cw - 1];
            }
        }
        for row in ch..mb_h * 8 {
            out.copy_within((ch - 1) * stride_uv..ch * stride_uv, row * stride_uv);
        }
    }
    let [u, v2] = planes;
    Ok(RefFrame {
        y,
        u,
        v: v2,
        stride_y,
        stride_uv,
        mb_w,
        mb_h,
        h_edge_pos,
        v_edge_pos,
    })
}

/// Copy the visible area of the padded planes into a tight output frame.
fn assemble_frame(
    cur: &CurPlanes,
    width: usize,
    height: usize,
    header: &FrameHeader,
    seq: &SequenceHeader,
) -> Frame {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut y_plane = vec![0u8; width * height];
    let mut u_plane = vec![0u8; cw * ch];
    let mut v_plane = vec![0u8; cw * ch];
    for row in 0..height {
        y_plane[row * width..][..width].copy_from_slice(&cur.y[row * cur.stride_y..][..width]);
    }
    for row in 0..ch {
        u_plane[row * cw..][..cw].copy_from_slice(&cur.u[row * cur.stride_uv..][..cw]);
        v_plane[row * cw..][..cw].copy_from_slice(&cur.v[row * cur.stride_uv..][..cw]);
    }
    let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Yuv420p);
    if let FrameData::Video(video) = &mut frame.data {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y_plane),
                offset: 0,
                linesize: width,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u_plane),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v_plane),
                offset: 0,
                linesize: cw,
            },
        ];
        video.picture_type = header.picture_type;
        video.chroma_location = oxmpeg_core::ChromaLocation::Left;
        if let Some(sar) = seq.sample_aspect_ratio {
            video.sample_aspect_ratio = sar;
        }
    }
    frame.time_base = Rational::new(0, 1);
    frame
}

/// A progressive P picture in progress. The MB state survives slice
/// boundaries, and a slice header may re-parse header fields mid-picture
/// ([`Self::update_header`]), mirroring `vc1_decode_p_blocks`
/// (`vc1_block.c`) driven per slice by `vc1_decode_frame()` (`vc1dec.c`).
pub(crate) struct PPicture<'a> {
    f: PFrame,
    cur: CurPlanes,
    mc: McCtx,
    refp: RefPlanes<'a>,
}

impl<'a> PPicture<'a> {
    /// Set up the MB state from a frame header and the reference picture.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        header: &FrameHeader,
        ctx: &FrameContext,
        seq: &SequenceHeader,
        reference: &'a RefFrame,
        width: u32,
        height: u32,
        rnd: bool,
        ic: &mut IntensityState,
    ) -> Result<Self> {
        let mb_w = width.div_ceil(16) as usize;
        let mb_h = height.div_ceil(16) as usize;
        if mb_w == 0 || mb_h == 0 {
            return Err(invalid());
        }
        let advanced = ctx.profile == Profile::Advanced;
        if advanced
            && (header.field_mode || header.fcm != crate::headers::FrameCodingMode::Progressive)
        {
            return Err(invalid());
        }
        if header.mv_mode == Some(MV_PMODE_INTENSITY_COMP) {
            ic.apply_p_intensity(
                header.lumscale,
                header.lumshift,
                header.lumscale2,
                header.lumshift2,
            );
        }
        let c_ac = header.c_ac_table_index.ok_or_else(invalid)?;
        let (codingset, codingset2) = match c_ac {
            0 => {
                if header.pqindex <= 8 {
                    (CS_HIGH_RATE_INTRA, CS_HIGH_RATE_INTER)
                } else {
                    (CS_LOW_MOT_INTRA, CS_LOW_MOT_INTER)
                }
            }
            1 => (CS_HIGH_MOT_INTRA, CS_HIGH_MOT_INTER),
            2 => (CS_MID_RATE_INTRA, CS_MID_RATE_INTER),
            _ => return Err(invalid()),
        };
        let skip_plane = header.mbskip_plane.clone().ok_or_else(invalid)?;
        let (h_edge_pos, v_edge_pos) = if advanced {
            (width as usize, height as usize)
        } else {
            (mb_w * 16, mb_h * 16)
        };
        let mc = McCtx {
            mb_w,
            mb_h,
            h_edge_pos,
            v_edge_pos,
            mspel: header.mspel,
            rnd,
            fastuvmc: ctx.fastuvmc,
            advanced,
            rangeredfrm: header.rangeredfrm,
            use_ic: ic.use_ic(),
            luty: *ic.luty(),
            lutuv: *ic.lutuv(),
        };
        let b8_stride = 2 * mb_w + 1;
        let mb_stride = mb_w + 1;
        let y_blocks = (2 * mb_h + 1) * b8_stride;
        let c_blocks = (mb_h + 2) * mb_stride;
        let f = PFrame {
            advanced,
            mb_w,
            mb_h,
            mb_stride,
            b8_stride,
            res_rtm_flag: seq.res_rtm_flag,
            pq: header.pq as i32,
            halfpq: header.halfpq,
            pquantizer: header.pquantizer,
            dc_table_index: header.dc_table_index.ok_or_else(invalid)?,
            codingset,
            codingset2,
            mv_table_index: header.mv_table_index.ok_or_else(invalid)? as usize,
            cbptab: header.cbptab.ok_or_else(invalid)? as usize,
            k_x: header.k_x.ok_or_else(invalid)?,
            k_y: header.k_y.ok_or_else(invalid)?,
            range_x: header.range_x.ok_or_else(invalid)? as i32,
            range_y: header.range_y.ok_or_else(invalid)? as i32,
            quarter_sample: header.quarter_sample,
            ttmbf: header.ttmbf,
            ttfrm: header.ttfrm,
            tt_index: header.tt_index.ok_or_else(invalid)?,
            dquantfrm: header.dquantfrm,
            dqprofile: header.dqprofile,
            dqsbedge: header.dqsbedge,
            dqbilevel: header.dqbilevel,
            altpq: header.altpq as i32,
            esc3_level_length: 0,
            esc3_run_length: 0,
            overlap: ctx.overlap,
            rangeredfrm: header.rangeredfrm,
            mv_type_plane: header.mv_type_mb_plane.clone(),
            mv_type_is_raw: header.mv_type_is_raw,
            skip_plane,
            skip_is_raw: header.skip_is_raw,
            qscale: vec![0; mb_stride * mb_h],
            mb_type: [vec![0; y_blocks], vec![0; c_blocks], vec![0; c_blocks]],
            dc: [vec![0; y_blocks], vec![0; c_blocks], vec![0; c_blocks]],
            ac: [
                vec![[0; 16]; y_blocks],
                vec![[0; 16]; c_blocks],
                vec![[0; 16]; c_blocks],
            ],
            mv: vec![[0, 0]; y_blocks],
            blocks: [
                vec![[0; 64]; y_blocks],
                vec![[0; 64]; c_blocks],
                vec![[0; 64]; c_blocks],
            ],
            put_pending: [
                vec![false; y_blocks],
                vec![false; c_blocks],
                vec![false; c_blocks],
            ],
            mb_x: 0,
            mb_y: 0,
            first_slice_line: true,
            mb_intra: false,
            mb_has_coeffs: false,
            ac_pred: false,
        };
        let cur = CurPlanes {
            y: vec![0; mb_w * 16 * mb_h * 16],
            u: vec![0; mb_w * 8 * mb_h * 8],
            v: vec![0; mb_w * 8 * mb_h * 8],
            stride_y: mb_w * 16,
            stride_uv: mb_w * 8,
        };
        let refp = RefPlanes {
            y: &reference.y,
            u: &reference.u,
            v: &reference.v,
            stride_y: reference.stride_y,
            stride_uv: reference.stride_uv,
        };
        Ok(Self { f, cur, mc, refp })
    }

    /// Decode MB rows `[start_row, end_row)` from `br`. The first row of
    /// each slice is `first_slice_line`, and the row-above prediction
    /// bases are cleared at a non-zero slice start, as
    /// `vc1_decode_p_blocks` does.
    pub(crate) fn decode_rows(
        &mut self,
        br: &mut BitReader<'_>,
        start_row: usize,
        end_row: usize,
    ) -> Result<()> {
        let Self { f, cur, mc, refp } = self;
        let mb_w = f.mb_w;
        let mb_h = f.mb_h;
        if start_row >= end_row || end_row > mb_h {
            return Ok(());
        }
        // ff_vc1_decode_blocks resets the ESC3 level length per slice.
        f.esc3_level_length = 0;
        if start_row > 0 {
            // vc1_decode_p_blocks zeroes the row-above bases
            // (cbp_base/ttblk_base/is_intra_base/luma_mv_base).
            let b8_stride = f.b8_stride;
            let mb_stride = f.mb_stride;
            let lrow = 2 * start_row - 1;
            f.mb_type[0][lrow * b8_stride..][..b8_stride].fill(0);
            f.mv[lrow * b8_stride..][..b8_stride].fill([0, 0]);
            for plane in f.mb_type.iter_mut().skip(1) {
                plane[start_row * mb_stride..][..mb_stride].fill(0);
            }
        }
        for mb_y in start_row..end_row {
            f.first_slice_line = mb_y == start_row;
            for mb_x in 0..mb_w {
                f.mb_x = mb_x;
                f.mb_y = mb_y;
                f.decode_p_mb(br, cur, mc, refp)?;
            }
        }
        Ok(())
    }

    /// Apply a re-parsed slice header (`pic_header_flag` set): the C
    /// `ff_vc1_parse_frame_header_adv` overwrites the live context fields.
    pub(crate) fn update_header(
        &mut self,
        header: &FrameHeader,
        ic: &mut IntensityState,
    ) -> Result<()> {
        let c_ac = header.c_ac_table_index.ok_or_else(invalid)?;
        let (codingset, codingset2) = match c_ac {
            0 => {
                if header.pqindex <= 8 {
                    (CS_HIGH_RATE_INTRA, CS_HIGH_RATE_INTER)
                } else {
                    (CS_LOW_MOT_INTRA, CS_LOW_MOT_INTER)
                }
            }
            1 => (CS_HIGH_MOT_INTRA, CS_HIGH_MOT_INTER),
            2 => (CS_MID_RATE_INTRA, CS_MID_RATE_INTER),
            _ => return Err(invalid()),
        };
        self.f.pq = header.pq as i32;
        self.f.halfpq = header.halfpq;
        self.f.pquantizer = header.pquantizer;
        self.f.dc_table_index = header.dc_table_index.ok_or_else(invalid)?;
        self.f.codingset = codingset;
        self.f.codingset2 = codingset2;
        self.f.mv_table_index = header.mv_table_index.ok_or_else(invalid)? as usize;
        self.f.cbptab = header.cbptab.ok_or_else(invalid)? as usize;
        self.f.k_x = header.k_x.ok_or_else(invalid)?;
        self.f.k_y = header.k_y.ok_or_else(invalid)?;
        self.f.range_x = header.range_x.ok_or_else(invalid)? as i32;
        self.f.range_y = header.range_y.ok_or_else(invalid)? as i32;
        self.f.quarter_sample = header.quarter_sample;
        self.f.ttmbf = header.ttmbf;
        self.f.ttfrm = header.ttfrm;
        self.f.tt_index = header.tt_index.ok_or_else(invalid)?;
        self.f.dquantfrm = header.dquantfrm;
        self.f.dqprofile = header.dqprofile;
        self.f.dqsbedge = header.dqsbedge;
        self.f.dqbilevel = header.dqbilevel;
        self.f.altpq = header.altpq as i32;
        self.f.mv_type_plane = header.mv_type_mb_plane.clone();
        self.f.mv_type_is_raw = header.mv_type_is_raw;
        self.f.skip_plane = header.mbskip_plane.clone().ok_or_else(invalid)?;
        self.f.skip_is_raw = header.skip_is_raw;
        self.mc.mspel = header.mspel;
        // FFmpeg vc1_parse_frame_header_adv() always re-reads RND for
        // non-skipped pictures; vc1dec.c reapplies the parsed header on a
        // sliced picture with pic_header_flag set, so MC must use the
        // reparsed rounding.
        self.mc.rnd = header.rnd.unwrap_or(false);
        if header.mv_mode == Some(MV_PMODE_INTENSITY_COMP) {
            // The C slice header re-runs INIT_LUT on the last LUTs
            // (chained); rotate_luts stays suppressed for non-first
            // headers.
            ic.apply_p_intensity(
                header.lumscale,
                header.lumshift,
                header.lumscale2,
                header.lumshift2,
            );
            self.mc.use_ic = ic.use_ic();
            self.mc.luty = *ic.luty();
            self.mc.lutuv = *ic.lutuv();
        }
        Ok(())
    }

    /// Assemble the output frame and the padded reference planes.
    pub(crate) fn finish(
        self,
        header: &FrameHeader,
        seq: &SequenceHeader,
        width: u32,
        height: u32,
    ) -> InterOutput {
        let Self {
            f,
            mut cur,
            mc: _mc,
            refp: _refp,
        } = self;
        f.put_intra_blocks(&mut cur);
        let (h_edge_pos, v_edge_pos) = if f.advanced {
            (width as usize, height as usize)
        } else {
            (f.mb_w * 16, f.mb_h * 16)
        };
        let frame = assemble_frame(&cur, width as usize, height as usize, header, seq);
        let padded = RefFrame {
            y: cur.y,
            u: cur.u,
            v: cur.v,
            stride_y: cur.stride_y,
            stride_uv: cur.stride_uv,
            mb_w: f.mb_w,
            mb_h: f.mb_h,
            h_edge_pos,
            v_edge_pos,
        };
        InterOutput { frame, padded }
    }
}

/// Decode one progressive P picture and return the tight output frame
/// plus the padded planes that become the next reference.
#[allow(clippy::too_many_arguments)]
pub fn decode_p_frame(
    br: &mut BitReader<'_>,
    header: &FrameHeader,
    ctx: &FrameContext,
    seq: &SequenceHeader,
    reference: &RefFrame,
    width: u32,
    height: u32,
    rnd: bool,
    ic: &mut IntensityState,
) -> Result<InterOutput> {
    let mut pic = PPicture::new(header, ctx, seq, reference, width, height, rnd, ic)?;
    let mb_h = pic.f.mb_h;
    pic.decode_rows(br, 0, mb_h)?;
    Ok(pic.finish(header, seq, width, height))
}

/// Tight output frame copied from a padded reference (skipped P pictures,
/// the C `vc1_decode_skip_blocks` copy path).
pub fn tight_from_ref(r: &RefFrame, width: u32, height: u32) -> Frame {
    let width = width as usize;
    let height = height as usize;
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut y_plane = vec![0u8; width * height];
    let mut u_plane = vec![0u8; cw * ch];
    let mut v_plane = vec![0u8; cw * ch];
    for row in 0..height {
        y_plane[row * width..][..width].copy_from_slice(&r.y[row * r.stride_y..][..width]);
    }
    for row in 0..ch {
        u_plane[row * cw..][..cw].copy_from_slice(&r.u[row * r.stride_uv..][..cw]);
        v_plane[row * cw..][..cw].copy_from_slice(&r.v[row * r.stride_uv..][..cw]);
    }
    let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Yuv420p);
    if let FrameData::Video(video) = &mut frame.data {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y_plane),
                offset: 0,
                linesize: width,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u_plane),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v_plane),
                offset: 0,
                linesize: cw,
            },
        ];
        video.picture_type = PictureType::P;
        video.chroma_location = oxmpeg_core::ChromaLocation::Left;
    }
    frame.time_base = Rational::new(0, 1);
    frame
}
