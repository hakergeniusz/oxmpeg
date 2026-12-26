//! Intra (I/BI) picture decoding for progressive pictures: MB CBP VLC,
//! DC/AC prediction, AC coefficient VLC, 8x8 inverse transform, overlap
//! smoothing, in-loop deblocking (when `loop_filter` is set) and frame
//! assembly. Port of `vc1_decode_i_block` /
//! `vc1_decode_i_block_adv`, `vc1_decode_i_blocks{,_adv}`,
//! `ff_vc1_i_overlap_filter` and `ff_vc1_i_loop_filter` from FFmpeg
//! `vc1_block.c` / `vc1_loopfilter.c`, restricted to the paths the M2
//! and loop-filter samples take:
//! progressive frames, transposed scan tables + VC-1 integer transform
//! (Advanced always; Simple/Main with RES_FASTTX=1, which both committed
//! Main samples use). Other combinations are rejected by the decoder
//! layer with `PatchwelcomeNotImplemented`, never silently misdecoded.

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FrameFlags, FramePlane};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

use crate::bitplane::Bitplane;
use crate::bitreader::BitReader;
use crate::dsp::{h_s_overlap, i_loop_filter_planes, inv_trans_8x8, v_s_overlap};
use crate::headers::{EntryPoint, FrameContext, FrameHeader, SequenceHeader};
use crate::vlc::{decode_ac, decode_dc, decode_mb_i_cbp};
use crate::vlctables::*;

fn invalid() -> Error {
    Error::InvalidData
}

/// DC predictor defaults (`dcpred[]` in `vc1_i_pred_dc`).
const DC_PRED_TABLE: [i32; 32] = [
    -1, 1024, 512, 341, 256, 205, 171, 146, 128, 114, 102, 93, 85, 79, 73, 68, 64, 60, 57, 54, 51,
    49, 47, 45, 43, 41, 39, 38, 37, 35, 34, 33,
];

/// Transposed 8x8 scan tables (`ff_vc1_init_transposed_scantables`).
const fn transposed_scantables() -> [[u8; 64]; 4] {
    let mut out = [[0u8; 64]; 4];
    let mut t = 0;
    while t < 4 {
        let mut i = 0;
        while i < 64 {
            let x = WMV1_SCAN_TABLE[t][i] as u32;
            out[t][i] = ((x >> 3) | ((x & 7) << 3)) as u8;
            i += 1;
        }
        t += 1;
    }
    out
}
pub const ZZ_8X8: [[u8; 64]; 4] = transposed_scantables();

/// Coding-set indices (`enum CodingSet` in `vc1.h`).
const CS_HIGH_MOT_INTRA: usize = 0;
const CS_HIGH_MOT_INTER: usize = 1;
const CS_LOW_MOT_INTRA: usize = 2;
const CS_LOW_MOT_INTER: usize = 3;
const CS_MID_RATE_INTRA: usize = 4;
const CS_MID_RATE_INTER: usize = 5;
const CS_HIGH_RATE_INTRA: usize = 6;
const CS_HIGH_RATE_INTER: usize = 7;

fn codingsets(pqindex: u32, y_ac: u32, c_ac: u32) -> (usize, usize) {
    let luma = match y_ac {
        0 => {
            if pqindex <= 8 {
                CS_HIGH_RATE_INTRA
            } else {
                CS_LOW_MOT_INTRA
            }
        }
        1 => CS_HIGH_MOT_INTRA,
        _ => CS_MID_RATE_INTRA,
    };
    let chroma = match c_ac {
        0 => {
            if pqindex <= 8 {
                CS_HIGH_RATE_INTER
            } else {
                CS_LOW_MOT_INTER
            }
        }
        1 => CS_HIGH_MOT_INTER,
        _ => CS_MID_RATE_INTER,
    };
    (luma, chroma)
}

struct IntraCtx {
    mb_w: usize,
    mb_h: usize,
    advanced: bool,
    pq: i32,
    halfpq: bool,
    pquantizer: bool,
    dc_table_index: u32,
    overlap: bool,
    condover: u32,
    // DQuant (Advanced only; zeroed for Simple/Main)
    dquantfrm: bool,
    dqprofile: u32,
    dqsbedge: u32,
    dqbilevel: bool,
    altpq: i32,
    esc3_level_length: u32,
    esc3_run_length: u32,
    qscale: Vec<i32>,
    // prediction grids
    luma_dc: Vec<i32>,
    chroma_dc: [Vec<i32>; 2],
    luma_ac: Vec<[i32; 16]>,
    chroma_ac: [Vec<[i32; 16]>; 2],
    coded_block: Vec<u8>,
    // decoded pixel blocks (post-IDCT, pre-overlap/put)
    luma_blocks: Vec<[i32; 64]>,
    chroma_blocks: [Vec<[i32; 64]>; 2],
    over_bits: Vec<u8>,
}

impl IntraCtx {
    fn luma_idx(&self, bx: i32, by: i32) -> Option<usize> {
        let bw = (self.mb_w * 2) as i32;
        let bh = (self.mb_h * 2) as i32;
        if bx < 0 || by < 0 || bx >= bw || by >= bh {
            return None;
        }
        Some(by as usize * self.mb_w * 2 + bx as usize)
    }
    fn chroma_idx(&self, bx: i32, by: i32) -> Option<usize> {
        if bx < 0 || by < 0 || bx as usize >= self.mb_w || by as usize >= self.mb_h {
            return None;
        }
        Some(by as usize * self.mb_w + bx as usize)
    }
    /// Block grid coordinates for C block order n (0..3 luma, 4/5 chroma).
    fn block_coords(&self, n: usize, mb_x: usize, mb_y: usize) -> (i32, i32) {
        if n < 4 {
            ((2 * mb_x + (n & 1)) as i32, (2 * mb_y + (n >> 1)) as i32)
        } else {
            (mb_x as i32, mb_y as i32)
        }
    }
    fn dc_at(&self, n: usize, bx: i32, by: i32) -> i32 {
        if n < 4 {
            self.luma_idx(bx, by).map_or(1024, |i| self.luma_dc[i])
        } else {
            self.chroma_idx(bx, by)
                .map_or(1024, |i| self.chroma_dc[n - 4][i])
        }
    }
    fn ac_at(&self, n: usize, bx: i32, by: i32) -> [i32; 16] {
        if n < 4 {
            self.luma_idx(bx, by).map_or([0; 16], |i| self.luma_ac[i])
        } else {
            self.chroma_idx(bx, by)
                .map_or([0; 16], |i| self.chroma_ac[n - 4][i])
        }
    }
    fn dc_store(&mut self, n: usize, bx: i32, by: i32, v: i32) {
        if n < 4 {
            if let Some(i) = self.luma_idx(bx, by) {
                self.luma_dc[i] = v;
            }
        } else if let Some(i) = self.chroma_idx(bx, by) {
            self.chroma_dc[n - 4][i] = v;
        }
    }
    fn ac_store(&mut self, n: usize, bx: i32, by: i32, v: [i32; 16]) {
        if n < 4 {
            if let Some(i) = self.luma_idx(bx, by) {
                self.luma_ac[i] = v;
            }
        } else if let Some(i) = self.chroma_idx(bx, by) {
            self.chroma_ac[n - 4][i] = v;
        }
    }

    /// `vc1_i_pred_dc` (Simple/Main): returns (pred, dir_is_left).
    fn pred_dc_simple(&self, n: usize, mb_x: usize, mb_y: usize, first_slice: bool) -> (i32, bool) {
        let (bx, by) = self.block_coords(n, mb_x, mb_y);
        let mut a = self.dc_at(n, bx, by - 1);
        let mut b = self.dc_at(n, bx - 1, by - 1);
        let mut c = self.dc_at(n, bx - 1, by);
        let scale = WMV3_DC_SCALE_TABLE[self.pq.clamp(0, 31) as usize] as i32;
        let edge = if self.pq < 9 || !self.overlap {
            DC_PRED_TABLE[scale.clamp(0, 31) as usize]
        } else {
            0
        };
        if first_slice && n != 2 && n != 3 {
            a = edge;
            b = edge;
        }
        if mb_x == 0 && n != 1 && n != 3 {
            b = edge;
            c = edge;
        }
        if (a - b).abs() <= (b - c).abs() {
            (c, true)
        } else {
            (a, false)
        }
    }

    fn scale_dc_pred(v: i32, q2: i32, dqscale_index: usize) -> i32 {
        let t = WMV3_DC_SCALE_TABLE[q2.clamp(0, 31) as usize] as i32;
        v.wrapping_mul(t)
            .wrapping_mul(DQSCALE_TABLE[dqscale_index])
            .wrapping_add(0x20000)
            >> 18
    }

    /// `ff_vc1_pred_dc` (Advanced): returns (pred, dir_is_left).
    fn pred_dc_adv(
        &self,
        n: usize,
        mb_x: usize,
        mb_y: usize,
        a_avail: bool,
        c_avail: bool,
    ) -> (i32, bool) {
        let mb_pos = mb_y * self.mb_w + mb_x;
        let q1 = self.qscale[mb_pos].abs();
        let dqscale_index = WMV3_DC_SCALE_TABLE[q1.clamp(0, 31) as usize] as i32 - 1;
        if dqscale_index < 0 {
            return (0, false);
        }
        let dqidx = dqscale_index as usize;
        let (bx, by) = self.block_coords(n, mb_x, mb_y);
        let mut a = self.dc_at(n, bx, by - 1);
        let mut b = self.dc_at(n, bx - 1, by - 1);
        let mut c = self.dc_at(n, bx - 1, by);
        if c_avail && n != 1 && n != 3 && mb_x > 0 {
            let q2 = self.qscale[mb_pos - 1].abs();
            if q2 != 0 && q2 != q1 {
                c = Self::scale_dc_pred(c, q2, dqidx);
            }
        }
        if a_avail && n != 2 && n != 3 && mb_y > 0 {
            let q2 = self.qscale[mb_pos - self.mb_w].abs();
            if q2 != 0 && q2 != q1 {
                a = Self::scale_dc_pred(a, q2, dqidx);
            }
        }
        if a_avail && c_avail && n != 3 {
            let mut off = mb_pos as i32;
            if n != 1 {
                off -= 1;
            }
            if n != 2 {
                off -= self.mb_w as i32;
            }
            if off >= 0 {
                let q2 = self.qscale[off as usize].abs();
                if q2 != 0 && q2 != q1 {
                    b = Self::scale_dc_pred(b, q2, dqidx);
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

    /// `vc1_coded_block_pred` for luma blocks (diff is the CBP bit).
    fn coded_block_pred(&mut self, n: usize, mb_x: usize, mb_y: usize, diff: u8) -> u8 {
        let (bx, by) = self.block_coords(n, mb_x, mb_y);
        let bw = (self.mb_w * 2) as i32;
        let get = |grid: &Vec<u8>, x: i32, y: i32| -> u8 {
            if x < 0 || y < 0 || x >= bw || y as usize >= grid.len() / self.mb_w.max(1) / 2 {
                0
            } else {
                grid[y as usize * self.mb_w * 2 + x as usize]
            }
        };
        let a = get(&self.coded_block, bx - 1, by);
        let b = get(&self.coded_block, bx - 1, by - 1);
        let c = get(&self.coded_block, bx, by - 1);
        let pred = if b == c { a } else { c };
        let v = pred ^ diff;
        if let Some(i) = self.luma_idx(bx, by) {
            self.coded_block[i] = v;
        }
        v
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

    fn transformed_q(&self, q: i32) -> i32 {
        q.abs() * 2 + if q < 0 { 0 } else { i32::from(self.halfpq) } - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        br: &mut BitReader<'_>,
        n: usize,
        coded: bool,
        codingset: usize,
        mquant: i32,
        mb_x: usize,
        mb_y: usize,
        ac_pred_flag: bool,
        a_avail: bool,
        c_avail: bool,
        first_slice: bool,
    ) -> Result<()> {
        let mut block = [0i32; 64];
        let quant = mquant.abs();
        let dc_scale = WMV3_DC_SCALE_TABLE[quant.clamp(0, 31) as usize] as i32;
        // DC differential
        let mut dcdiff = decode_dc(br, self.dc_table_index, n >= 4)?;
        if dcdiff != 0 {
            let m: u32 = if quant == 1 || quant == 2 {
                (3 - quant) as u32
            } else {
                0
            };
            if dcdiff == 119 {
                dcdiff = br.read_bits((8 + m) as usize)? as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + br.read_bits(m as usize)? as i32 - ((1i32 << m) - 1);
            }
            if br.read_flag()? {
                dcdiff = -dcdiff;
            }
        }
        let (pred, dir_left) = if self.advanced {
            self.pred_dc_adv(n, mb_x, mb_y, a_avail, c_avail)
        } else {
            self.pred_dc_simple(n, mb_x, mb_y, first_slice)
        };
        dcdiff += pred;
        let (bx, by) = self.block_coords(n, mb_x, mb_y);
        self.dc_store(n, bx, by, dcdiff);
        block[0] = dcdiff * dc_scale;

        let mut use_pred = ac_pred_flag;
        if self.advanced && !a_avail && !c_avail {
            use_pred = false;
        }
        let scale = quant * 2
            + if self.advanced && mquant < 0 {
                0
            } else {
                i32::from(self.halfpq)
            };
        // AC prediction source entries (k=1..7)
        let (src_nx, src_ny) = if dir_left { (bx - 1, by) } else { (bx, by - 1) };
        let src_ac = self.ac_at(n, src_nx, src_ny);
        let src = |k: usize| if dir_left { src_ac[k] } else { src_ac[k + 8] };
        // Q-scaling context (Advanced only; all zero/equal for Simple)
        let mb_pos = mb_y * self.mb_w + mb_x;
        let (q1t, q2t, q2_raw) = if self.advanced {
            let q1 = self.qscale[mb_pos];
            let q2 = if n == 3 {
                q1
            } else if dir_left {
                if n == 1 {
                    q1
                } else if c_avail && mb_pos > 0 {
                    self.qscale[mb_pos - 1]
                } else {
                    0
                }
            } else if n == 2 {
                q1
            } else if a_avail && mb_y > 0 {
                self.qscale[mb_pos - self.mb_w]
            } else {
                0
            };
            (
                self.transformed_q(q1),
                if q2 != 0 { self.transformed_q(q2) } else { 0 },
                q2,
            )
        } else {
            (0, 0, 0)
        };
        let scale_pred = |v: i32, this: &Self| -> Result<i32> {
            if this.advanced && use_pred && q2_raw != 0 && q1t != q2t {
                if q1t < 1 {
                    return Err(invalid());
                }
                let dq = DQSCALE_TABLE[(q1t - 1) as usize];
                Ok(v.wrapping_mul(q2t).wrapping_mul(dq).wrapping_add(0x20000) >> 18)
            } else {
                Ok(v)
            }
        };
        let dest = |k: usize| if dir_left { k } else { k << 3 };

        let mut ac_cur = [0i32; 16];
        if coded {
            let zz: &[u8; 64] = if ac_pred_flag {
                if dir_left { &ZZ_8X8[3] } else { &ZZ_8X8[2] }
            } else {
                &ZZ_8X8[1]
            };
            let mut last = false;
            let mut i: i32 = 1;
            while !last {
                let (lst, skip, value) = self.decode_ac_coeff(br, codingset)?;
                last = lst;
                i += skip;
                if i > 63 {
                    break;
                }
                if i >= 1 {
                    block[zz[i as usize] as usize] = value;
                }
                i += 1;
            }
            if use_pred {
                for k in 1..8 {
                    let pv = scale_pred(src(k), self)?;
                    block[dest(k)] += pv;
                }
            }
            for k in 1..8 {
                ac_cur[k] = block[k];
                ac_cur[k + 8] = block[k << 3];
            }
            self.ac_store(n, bx, by, ac_cur);
            for k in 1..64 {
                if block[k] != 0 {
                    block[k] *= scale;
                    if !self.pquantizer {
                        block[k] += if block[k] < 0 { -quant } else { quant };
                    }
                }
            }
        } else {
            if use_pred {
                if self.advanced && q1t < 1 && q2_raw != 0 {
                    // C validates q1 only when scaling predictors; mirror
                    // the check in the scaled branch below via scale_pred.
                }
                for k in 1..8 {
                    let pv = scale_pred(src(k), self)?;
                    if dir_left {
                        ac_cur[k] = pv;
                    } else {
                        ac_cur[k + 8] = pv;
                    }
                }
                for k in 1..8 {
                    let v = if dir_left { ac_cur[k] } else { ac_cur[k + 8] };
                    let mut bv = v * scale;
                    if !self.pquantizer && bv != 0 {
                        bv += if bv < 0 { -quant } else { quant };
                    }
                    block[dest(k)] = bv;
                }
            }
            self.ac_store(n, bx, by, ac_cur);
        }
        inv_trans_8x8(&mut block);
        if n < 4 {
            if let Some(i) = self.luma_idx(bx, by) {
                self.luma_blocks[i] = block;
            }
        } else if let Some(i) = self.chroma_idx(bx, by) {
            self.chroma_blocks[n - 4][i] = block;
        }
        Ok(())
    }

    fn get_luma_block(&self, mb_x: i32, mb_y: i32, c: usize) -> [i32; 64] {
        let bx = 2 * mb_x + (c & 1) as i32;
        let by = 2 * mb_y + (c >> 1) as i32;
        self.luma_idx(bx, by)
            .map_or([0; 64], |i| self.luma_blocks[i])
    }
    fn put_luma_block(&mut self, mb_x: i32, mb_y: i32, c: usize, b: [i32; 64]) {
        let bx = 2 * mb_x + (c & 1) as i32;
        let by = 2 * mb_y + (c >> 1) as i32;
        if let Some(i) = self.luma_idx(bx, by) {
            self.luma_blocks[i] = b;
        }
    }
    fn get_chroma_block(&self, plane: usize, mb_x: i32, mb_y: i32) -> [i32; 64] {
        self.chroma_idx(mb_x, mb_y)
            .map_or([0; 64], |i| self.chroma_blocks[plane][i])
    }
    fn put_chroma_block(&mut self, plane: usize, mb_x: i32, mb_y: i32, b: [i32; 64]) {
        if let Some(i) = self.chroma_idx(mb_x, mb_y) {
            self.chroma_blocks[plane][i] = b;
        }
    }

    fn h_overlap_pair(&mut self, left_mb: Option<(i32, i32)>, right_mb: (i32, i32), i: usize) {
        // C block order i -> (left C-block, right C-block) pairs following
        // the internal block_map translation in vc1_h_overlap_filter.
        let (lmb, rmb) = (left_mb.unwrap_or(right_mb), right_mb);
        match i {
            0 => {
                let a = self.get_luma_block(lmb.0, lmb.1, 1);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 0);
                let mut a = a;
                h_s_overlap(&mut a, &mut b, 1);
                self.put_luma_block(lmb.0, lmb.1, 1, a);
                self.put_luma_block(rmb.0, rmb.1, 0, b);
            }
            1 => {
                let mut a = self.get_luma_block(rmb.0, rmb.1, 0);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 1);
                h_s_overlap(&mut a, &mut b, 1);
                self.put_luma_block(rmb.0, rmb.1, 0, a);
                self.put_luma_block(rmb.0, rmb.1, 1, b);
            }
            2 => {
                let mut a = self.get_luma_block(lmb.0, lmb.1, 3);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 2);
                h_s_overlap(&mut a, &mut b, 1);
                self.put_luma_block(lmb.0, lmb.1, 3, a);
                self.put_luma_block(rmb.0, rmb.1, 2, b);
            }
            3 => {
                let mut a = self.get_luma_block(rmb.0, rmb.1, 2);
                let mut b = self.get_luma_block(rmb.0, rmb.1, 3);
                h_s_overlap(&mut a, &mut b, 1);
                self.put_luma_block(rmb.0, rmb.1, 2, a);
                self.put_luma_block(rmb.0, rmb.1, 3, b);
            }
            4 | 5 => {
                let p = i - 4;
                let mut a = self.get_chroma_block(p, lmb.0, lmb.1);
                let mut b = self.get_chroma_block(p, rmb.0, rmb.1);
                h_s_overlap(&mut a, &mut b, 1);
                self.put_chroma_block(p, lmb.0, lmb.1, a);
                self.put_chroma_block(p, rmb.0, rmb.1, b);
            }
            _ => {}
        }
    }

    fn v_overlap_pair(&mut self, top_mb: (i32, i32), bottom_mb: (i32, i32), i: usize) {
        let (tmb, bmb) = (top_mb, bottom_mb);
        match i {
            0 => {
                let mut a = self.get_luma_block(tmb.0, tmb.1, 2);
                let mut b = self.get_luma_block(bmb.0, bmb.1, 0);
                v_s_overlap(&mut a, &mut b);
                self.put_luma_block(tmb.0, tmb.1, 2, a);
                self.put_luma_block(bmb.0, bmb.1, 0, b);
            }
            1 => {
                let mut a = self.get_luma_block(tmb.0, tmb.1, 3);
                let mut b = self.get_luma_block(bmb.0, bmb.1, 1);
                v_s_overlap(&mut a, &mut b);
                self.put_luma_block(tmb.0, tmb.1, 3, a);
                self.put_luma_block(bmb.0, bmb.1, 1, b);
            }
            // C cases 2/3 use transposed block indices (C array
            // [0]=TL,[1]=BL,[2]=TR,[3]=BR): internal pairs are
            // (TL,BL) and (TR,BR) in decode order.
            2 => {
                let mut a = self.get_luma_block(bmb.0, bmb.1, 0);
                let mut b = self.get_luma_block(bmb.0, bmb.1, 2);
                v_s_overlap(&mut a, &mut b);
                self.put_luma_block(bmb.0, bmb.1, 0, a);
                self.put_luma_block(bmb.0, bmb.1, 2, b);
            }
            3 => {
                let mut a = self.get_luma_block(bmb.0, bmb.1, 1);
                let mut b = self.get_luma_block(bmb.0, bmb.1, 3);
                v_s_overlap(&mut a, &mut b);
                self.put_luma_block(bmb.0, bmb.1, 1, a);
                self.put_luma_block(bmb.0, bmb.1, 3, b);
            }
            4 | 5 => {
                let p = i - 4;
                let mut a = self.get_chroma_block(p, tmb.0, tmb.1);
                let mut b = self.get_chroma_block(p, bmb.0, bmb.1);
                v_s_overlap(&mut a, &mut b);
                self.put_chroma_block(p, tmb.0, tmb.1, a);
                self.put_chroma_block(p, bmb.0, bmb.1, b);
            }
            _ => {}
        }
    }

    fn overlap_filter_mb(&mut self, mb_x: usize, mb_y: usize, first_slice: bool) {
        let mb_pos = mb_y * self.mb_w + mb_x;
        let over = |this: &Self, pos: usize| this.over_bits.get(pos).copied().unwrap_or(0) != 0;
        // Horizontal: left/internal vertical borders of current MB.
        for i in 0..6usize {
            if mb_x == 0 && (i & 5) != 1 {
                continue;
            }
            let cond = if self.advanced {
                self.pq >= 9
                    || self.condover == 1
                    || (self.condover == 2
                        && over(self, mb_pos)
                        && ((i & 5) == 1 || (mb_x > 0 && over(self, mb_pos - 1))))
            } else {
                self.pq >= 9
            };
            if cond {
                let left = if mb_x > 0 {
                    Some((mb_x as i32 - 1, mb_y as i32))
                } else {
                    None
                };
                self.h_overlap_pair(left, (mb_x as i32, mb_y as i32), i);
            }
        }
        // Vertical: trailing by one column (left MB) and last-column flush.
        for i in 0..6usize {
            if first_slice && (i & 2) == 0 {
                continue;
            }
            if mb_x > 0 {
                let cond = if self.advanced {
                    self.pq >= 9
                        || self.condover == 1
                        || (self.condover == 2
                            && over(self, mb_pos - 1)
                            && ((i & 2) != 0 || (mb_y > 0 && over(self, mb_pos - 1 - self.mb_w))))
                } else {
                    self.pq >= 9
                };
                if cond {
                    let bottom = (mb_x as i32 - 1, mb_y as i32);
                    let top = if first_slice {
                        bottom
                    } else {
                        (mb_x as i32 - 1, mb_y as i32 - 1)
                    };
                    self.v_overlap_pair(top, bottom, i);
                }
            }
            if mb_x == self.mb_w.saturating_sub(1) && self.mb_w > 0 {
                let cond = if self.advanced {
                    self.pq >= 9
                        || self.condover == 1
                        || (self.condover == 2
                            && over(self, mb_pos)
                            && ((i & 2) != 0 || (mb_y > 0 && over(self, mb_pos - self.mb_w))))
                } else {
                    self.pq >= 9
                };
                if cond {
                    let bottom = (mb_x as i32, mb_y as i32);
                    let top = if first_slice {
                        bottom
                    } else {
                        (mb_x as i32, mb_y as i32 - 1)
                    };
                    self.v_overlap_pair(top, bottom, i);
                }
            }
        }
    }

    fn get_mquant(&mut self, br: &mut BitReader<'_>, mb_x: usize, mb_y: usize) -> Result<i32> {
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
            if self.dqprofile == 2 {
                edges = 1 << self.dqsbedge;
            } else if self.dqprofile == 1 {
                edges = (3 << self.dqsbedge) % 15;
            } else if self.dqprofile == 0 {
                edges = 15;
            }
            if edges & 1 != 0 && mb_x == 0 {
                mquant = -self.altpq;
            }
            if edges & 2 != 0 && mb_y == 0 {
                mquant = -self.altpq;
            }
            if edges & 4 != 0 && mb_x == self.mb_w.saturating_sub(1) {
                mquant = -self.altpq;
            }
            if edges & 8 != 0 && mb_y == self.mb_h.saturating_sub(1) {
                mquant = -self.altpq;
            }
            if mquant == 0 || !(-31..=31).contains(&mquant) {
                mquant = 1;
            }
        }
        Ok(mquant)
    }
}

/// A progressive I/BI picture in progress. The MB state (prediction
/// grids, qscale, overlap flags) survives slice boundaries, and a slice
/// header may re-parse header fields mid-picture ([`Self::update_header`]),
/// mirroring `vc1_decode_i_blocks_adv` (`vc1_block.c`) driven per slice by
/// `vc1_decode_frame()` (`vc1dec.c`).
pub(crate) struct IntraPicture {
    c: IntraCtx,
    acpred_plane: Option<Bitplane>,
    over_raw: bool,
    codingset: usize,
    codingset2: usize,
}

impl IntraPicture {
    /// Set up the MB state from a frame header.
    pub(crate) fn new(
        header: &FrameHeader,
        ctx: &FrameContext,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let advanced = ctx.profile == crate::headers::Profile::Advanced;
        let mb_w = (width.div_ceil(16)) as usize;
        let mb_h = (height.div_ceil(16)) as usize;
        if mb_w == 0 || mb_h == 0 || mb_w > 4096 || mb_h > 4096 {
            return Err(invalid());
        }
        let (codingset, codingset2) = codingsets(
            header.pqindex,
            header.y_ac_table_index.ok_or_else(invalid)?,
            header.c_ac_table_index.ok_or_else(invalid)?,
        );
        let pq_i = header.pq as i32;
        let c = IntraCtx {
            mb_w,
            mb_h,
            advanced,
            pq: pq_i,
            halfpq: header.halfpq,
            pquantizer: header.pquantizer,
            dc_table_index: header.dc_table_index.ok_or_else(invalid)?,
            overlap: ctx.overlap,
            condover: header.condover,
            dquantfrm: header.dquantfrm,
            dqprofile: header.dqprofile,
            dqsbedge: header.dqsbedge,
            dqbilevel: header.dqbilevel,
            altpq: header.altpq as i32,
            esc3_level_length: 0,
            esc3_run_length: 0,
            qscale: vec![pq_i; mb_w * mb_h],
            luma_dc: vec![1024; (2 * mb_w) * (2 * mb_h)],
            chroma_dc: [vec![1024; mb_w * mb_h], vec![1024; mb_w * mb_h]],
            luma_ac: vec![[0; 16]; (2 * mb_w) * (2 * mb_h)],
            chroma_ac: [vec![[0; 16]; mb_w * mb_h], vec![[0; 16]; mb_w * mb_h]],
            coded_block: vec![0; (2 * mb_w) * (2 * mb_h)],
            luma_blocks: vec![[0; 64]; (2 * mb_w) * (2 * mb_h)],
            chroma_blocks: [vec![[0; 64]; mb_w * mb_h], vec![[0; 64]; mb_w * mb_h]],
            over_bits: header
                .over_flags_plane
                .as_ref()
                .map(|p| p.bits.clone())
                .unwrap_or_else(|| vec![0; mb_w * mb_h]),
        };
        Ok(Self {
            acpred_plane: header.acpred_plane.clone(),
            over_raw: header
                .over_flags_plane
                .as_ref()
                .map(|p| p.raw)
                .unwrap_or(false),
            codingset,
            codingset2,
            c,
        })
    }

    /// Decode MB rows `[start_row, end_row)` from `br`. The first row of
    /// each slice is `first_slice`, and the luma coded-block row above a
    /// non-zero slice start is cleared, as `vc1_decode_i_blocks_adv` does.
    pub(crate) fn decode_rows(
        &mut self,
        br: &mut BitReader<'_>,
        start_row: usize,
        end_row: usize,
    ) -> Result<()> {
        let Self {
            c,
            acpred_plane,
            over_raw,
            codingset,
            codingset2,
        } = self;
        let advanced = c.advanced;
        let mb_w = c.mb_w;
        let mb_h = c.mb_h;
        let acpred_plane: &Option<Bitplane> = acpred_plane;
        let over_raw = *over_raw;
        let codingset = *codingset;
        let codingset2 = *codingset2;
        if start_row >= end_row || end_row > mb_h {
            return Ok(());
        }
        // ff_vc1_decode_blocks resets the ESC3 level length per slice.
        c.esc3_level_length = 0;
        if start_row > 0 {
            let off = (2 * start_row - 1) * 2 * mb_w;
            c.coded_block[off..off + 2 * mb_w].fill(0);
        }
        for mb_y in start_row..end_row {
            let first_slice = mb_y == start_row;
            for mb_x in 0..mb_w {
                let mb_pos = mb_y * mb_w + mb_x;
                let cbp = if advanced {
                    if br.bits_left() <= 1 {
                        return Err(invalid());
                    }
                    let cbp_v = decode_mb_i_cbp(br)? as u32;
                    let ac_pred = match acpred_plane {
                        Some(p) if p.raw => br.read_flag()?,
                        Some(p) => p.bits.get(mb_pos).copied().unwrap_or(0) != 0,
                        None => return Err(invalid()),
                    };
                    if c.condover == 2 && over_raw {
                        let b = u8::from(br.read_flag()?);
                        c.over_bits[mb_pos] = b;
                    }
                    let mquant = c.get_mquant(br, mb_x, mb_y)?;
                    c.qscale[mb_pos] = mquant;
                    for k in 0..6usize {
                        let val_bit = ((cbp_v >> (5 - k)) & 1) as u8;
                        let val = if k < 4 {
                            c.coded_block_pred(k, mb_x, mb_y, val_bit)
                        } else {
                            val_bit
                        };
                        let a_avail = !first_slice || k == 2 || k == 3;
                        let c_avail = mb_x > 0 || k == 1 || k == 3;
                        c.decode_block(
                            br,
                            k,
                            val != 0,
                            if k < 4 { codingset } else { codingset2 },
                            mquant,
                            mb_x,
                            mb_y,
                            ac_pred,
                            a_avail,
                            c_avail,
                            first_slice,
                        )?;
                    }
                    if c.overlap && (c.pq >= 9 || c.condover != 0) {
                        c.overlap_filter_mb(mb_x, mb_y, first_slice);
                    }
                    cbp_v
                } else {
                    let cbp_v = decode_mb_i_cbp(br)? as u32;
                    let ac_pred = br.read_flag()?;
                    c.qscale[mb_pos] = c.pq;
                    for k in 0..6usize {
                        let val_bit = ((cbp_v >> (5 - k)) & 1) as u8;
                        let val = if k < 4 {
                            c.coded_block_pred(k, mb_x, mb_y, val_bit)
                        } else {
                            val_bit
                        };
                        c.decode_block(
                            br,
                            k,
                            val != 0,
                            if k < 4 { codingset } else { codingset2 },
                            c.pq,
                            mb_x,
                            mb_y,
                            ac_pred,
                            false,
                            false,
                            first_slice,
                        )?;
                    }
                    if c.overlap && c.pq >= 9 {
                        c.overlap_filter_mb(mb_x, mb_y, first_slice);
                    }
                    cbp_v
                };
                let _ = cbp;
                if br.bits_left() < 0 {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }

    /// Apply a re-parsed slice header (`pic_header_flag` set): the C
    /// `ff_vc1_parse_frame_header_adv` overwrites the live context fields.
    pub(crate) fn update_header(&mut self, header: &FrameHeader) -> Result<()> {
        let (codingset, codingset2) = codingsets(
            header.pqindex,
            header.y_ac_table_index.ok_or_else(invalid)?,
            header.c_ac_table_index.ok_or_else(invalid)?,
        );
        self.codingset = codingset;
        self.codingset2 = codingset2;
        self.c.pq = header.pq as i32;
        self.c.halfpq = header.halfpq;
        self.c.pquantizer = header.pquantizer;
        self.c.dc_table_index = header.dc_table_index.ok_or_else(invalid)?;
        self.c.condover = header.condover;
        self.c.dquantfrm = header.dquantfrm;
        self.c.dqprofile = header.dqprofile;
        self.c.dqsbedge = header.dqsbedge;
        self.c.dqbilevel = header.dqbilevel;
        self.c.altpq = header.altpq as i32;
        self.acpred_plane = header.acpred_plane.clone();
        if let Some(p) = &header.over_flags_plane {
            self.c.over_bits = p.bits.clone();
            self.over_raw = p.raw;
        }
        Ok(())
    }

    /// Assemble the output frame from the decoded MB state.
    pub(crate) fn finish(
        self,
        header: &FrameHeader,
        ctx: &FrameContext,
        seq: &SequenceHeader,
        width: u32,
        height: u32,
    ) -> Result<Frame> {
        let c = self.c;
        let advanced = c.advanced;
        let mb_w = c.mb_w;
        let mb_h = c.mb_h;
        let pq_i = c.pq;
        // Assemble planes; put_signed mirrors vc1_put_blocks_clamped.
        // With loop_filter=1 the planes are assembled MB-padded (as
        // FFmpeg's frame buffer is), filtered there, then cropped: filter
        // windows near the picture edge read the padded MB pixels FFmpeg
        // wrote via its delayed put_pixels loop.
        let put_signed = advanced || (ctx.overlap && pq_i >= 9);
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let loop_filter = ctx.loop_filter;
        let (asm_w, asm_h, asm_cw, asm_ch) = if loop_filter {
            (mb_w * 16, mb_h * 16, mb_w * 8, mb_h * 8)
        } else {
            (width as usize, height as usize, cw, ch)
        };
        let mut y_plane = vec![0u8; asm_w * asm_h];
        let mut u_plane = vec![0u8; asm_cw * asm_ch];
        let mut v_plane = vec![0u8; asm_cw * asm_ch];
        let put_val = |mut v: i32, c: &IntraCtx| -> u8 {
            let _ = c;
            if !advanced && header.rangeredfrm {
                if put_signed {
                    v *= 2;
                } else {
                    v = (v - 64) * 2;
                }
            }
            if put_signed {
                if v < -128 {
                    0
                } else if v > 127 {
                    255
                } else {
                    (v + 128) as u8
                }
            } else {
                v.clamp(0, 255) as u8
            }
        };
        for by in 0..(2 * mb_h) {
            for bx in 0..(2 * mb_w) {
                let blk = c.luma_blocks[by * 2 * mb_w + bx];
                for y in 0..8 {
                    let py = by * 8 + y;
                    if py >= asm_h {
                        continue;
                    }
                    for x in 0..8 {
                        let px = bx * 8 + x;
                        if px >= asm_w {
                            continue;
                        }
                        y_plane[py * asm_w + px] = put_val(blk[y * 8 + x], &c);
                    }
                }
            }
        }
        for (plane_idx, plane) in [&mut u_plane, &mut v_plane].into_iter().enumerate() {
            for by in 0..mb_h {
                for bx in 0..mb_w {
                    let blk = c.chroma_blocks[plane_idx][by * mb_w + bx];
                    for y in 0..8 {
                        let py = by * 8 + y;
                        if py >= asm_ch {
                            continue;
                        }
                        for x in 0..8 {
                            let px = bx * 8 + x;
                            if px >= asm_cw {
                                continue;
                            }
                            plane[py * asm_cw + px] = put_val(blk[y * 8 + x], &c);
                        }
                    }
                }
            }
        }
        if loop_filter {
            // ff_vc1_i_loop_filter on the put pixels, strength = frame pq.
            i_loop_filter_planes(&mut y_plane, &mut u_plane, &mut v_plane, mb_w, mb_h, pq_i);
            let crop = |src: &[u8], src_w: usize, w: usize, h: usize| -> Vec<u8> {
                let mut out = vec![0u8; w * h];
                for row in 0..h {
                    out[row * w..(row + 1) * w].copy_from_slice(&src[row * src_w..row * src_w + w]);
                }
                out
            };
            y_plane = crop(&y_plane, asm_w, width as usize, height as usize);
            u_plane = crop(&u_plane, asm_cw, cw, ch);
            v_plane = crop(&v_plane, asm_cw, cw, ch);
        }
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        frame.flags |= FrameFlags::KEY;
        if let FrameData::Video(video) = &mut frame.data {
            video.planes = vec![
                FramePlane {
                    buffer: Buffer::from_slice(&y_plane),
                    offset: 0,
                    linesize: width as usize,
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
        Ok(frame)
    }
}

/// Decode a progressive I/BI picture and assemble the output frame.
/// The caller (decoder layer) has already rejected unsupported picture
/// kinds and set `ctx.mb_width/mb_height`.
pub fn decode_intra_frame(
    br: &mut BitReader<'_>,
    header: &FrameHeader,
    ctx: &FrameContext,
    seq: &SequenceHeader,
    _entry: Option<&EntryPoint>,
    width: u32,
    height: u32,
) -> Result<Frame> {
    let mut pic = IntraPicture::new(header, ctx, width, height)?;
    let mb_h = pic.c.mb_h;
    pic.decode_rows(br, 0, mb_h)?;
    pic.finish(header, ctx, seq, width, height)
}
