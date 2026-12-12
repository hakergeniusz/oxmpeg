//! Intra prediction, mode decision support and MPM derivation for the HEVC
//! intra encoder.
//!
//! Prediction reuses the decoder's DSP kernels
//! (`oxmpeg_codec_hevc_dsp::intra`), and neighbour availability mirrors
//! `oxmpeg-codec-hevc`'s `intra_predict_tu` for the case this encoder emits:
//! one slice, all-intra, no constrained intra prediction, no tiles.

use oxmpeg_codec_hevc_dsp::intra::{
    IntraFilterOptions, IntraNeighbors, IntraPredMode, intra_predict_with_neighbors,
};
use oxmpeg_codec_hevc_ps::Sps;
use oxmpeg_codec_hevc_refs::RefGeometry;

/// Reconstructed picture of the encoder's prediction loop. Planes hold 8-bit
/// samples in `u16`, initialised to mid-grey like the decoder's `Picture`.
#[derive(Clone)]
pub struct Picture {
    pub planes: [Vec<u16>; 3],
    pub widths: [usize; 3],
    pub heights: [usize; 3],
}

impl Picture {
    pub fn new(width: usize, height: usize) -> Self {
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        Self {
            planes: [
                vec![128u16; width * height],
                vec![128u16; cw * ch],
                vec![128u16; cw * ch],
            ],
            widths: [width, cw, cw],
            heights: [height, ch, ch],
        }
    }

    #[inline]
    pub fn sample(&self, c_idx: usize, x: usize, y: usize) -> u16 {
        self.planes[c_idx][y * self.widths[c_idx] + x]
    }

    #[inline]
    pub fn set_sample(&mut self, c_idx: usize, x: usize, y: usize, v: u16) {
        self.planes[c_idx][y * self.widths[c_idx] + x] = v;
    }

    /// The three planes as 8-bit samples (test diagnostics).
    #[cfg(test)]
    pub fn to_u8_planes(&self) -> [Vec<u8>; 3] {
        [
            self.planes[0].iter().map(|&v| v as u8).collect(),
            self.planes[1].iter().map(|&v| v as u8).collect(),
            self.planes[2].iter().map(|&v| v as u8).collect(),
        ]
    }

    /// Copy a predicted-plus-residual block into the picture, clipping to the
    /// 8-bit range.
    pub fn store_block(&mut self, c_idx: usize, x: usize, y: usize, size: usize, block: &[u16]) {
        for j in 0..size {
            for i in 0..size {
                self.set_sample(c_idx, x + i, y + j, block[j * size + i].min(255));
            }
        }
    }
}

/// Predict one transform block with the decoder's kernels.
///
/// `x0`/`y0` are luma coordinates; chroma blocks are derived with the 4:2:0
/// shifts. `log2_size` is the luma transform size. Availability mirrors
/// `oxmpeg-codec-hevc`'s `intra_predict_tu` (and FFmpeg's `pred_template.c`),
/// including the z-scan order checks that make the bottom-left / top-right
/// neighbours of a split TU unavailable when they are decoded later.
#[allow(clippy::too_many_arguments)] // mirrors the decoder's prediction call
pub fn predict_tu(
    pic: &Picture,
    sps: &Sps,
    geo: &RefGeometry,
    c_idx: usize,
    x0: usize,
    y0: usize,
    log2_size: u32,
    mode: u8,
) -> Vec<u16> {
    let shift = usize::from(c_idx > 0);
    let size = 1usize << log2_size >> shift;
    let log2 = log2_size - shift as u32;
    let x = x0 >> shift;
    let y = y0 >> shift;
    let width = pic.widths[c_idx];
    let height = pic.heights[c_idx];

    let ctb = crate::params::CTB_SIZE as usize;
    let luma_size = 1usize << log2_size;
    let end_of_tiles_x = pic.widths[0];
    let end_of_tiles_y = ((y0 / ctb) * ctb + ctb).min(pic.heights[0]);
    let x_ctb = x0 / ctb;
    let y_ctb = y0 / ctb;
    let x0b = x0 % ctb;
    let y0b = y0 % ctb;
    let up = y0 >= ctb || y0b != 0;
    let left = x0 >= ctb || x0b != 0;
    // set_neighbour_available(): up-right within the CTB follows the CTB
    // flag; crossing the CTB boundary rightwards needs the up-right CTB
    // (which z-scan order only guarantees when the TU touches the CTB top).
    let ctb_width = pic.widths[0].div_ceil(ctb);
    let rs = y_ctb * ctb_width + x_ctb;
    let ctb_up_right_flag = y_ctb > 0 && rs + 1 >= ctb_width;
    let up_right_sap = if x0b + luma_size == ctb {
        ctb_up_right_flag && y0b == 0
    } else {
        up
    };
    let up_left = if x0b != 0 || y0b != 0 {
        left && up
    } else {
        x0 >= ctb && y0 >= ctb
    };
    let mut up_right = up_right_sap && x0 + luma_size < end_of_tiles_x;
    let mut bottom_left = left && y0 + luma_size < end_of_tiles_y;

    // pred_template.c: the top-right / bottom-left samples must also precede
    // the current block in z-scan order (they belong to TUs of this CTB that
    // a split may decode later).
    let hshift = if c_idx == 0 { 0 } else { sps.hshift[1] };
    let vshift = if c_idx == 0 { 0 } else { sps.vshift[1] };
    let x_tb = ((x0 as u32) >> sps.log2_min_tb_size) & sps.tb_mask;
    let y_tb = ((y0 as u32) >> sps.log2_min_tb_size) & sps.tb_mask;
    let size_in_tbs_h = (size << hshift as usize) >> sps.log2_min_tb_size;
    let size_in_tbs_v = (size << vshift as usize) >> sps.log2_min_tb_size;
    let spin = c_idx != 0 && size_in_tbs_v == 0 && ((2 * y0) & (1 << sps.log2_min_tb_size)) != 0;
    let cur_tb = min_tb_addr_zs(geo, x_tb as i32, y_tb as i32);
    up_right = up_right
        && !spin
        && cur_tb
            > min_tb_addr_zs(
                geo,
                (x_tb as i32 + size_in_tbs_h as i32) & sps.tb_mask as i32,
                y_tb as i32 - 1,
            );
    bottom_left = bottom_left
        && cur_tb
            > min_tb_addr_zs(
                geo,
                x_tb as i32 - 1,
                (y_tb as i32 + size_in_tbs_v as i32 + spin as i32) & sps.tb_mask as i32,
            );

    let top: Vec<u16> = if up {
        (0..size).map(|i| pic.sample(c_idx, x + i, y - 1)).collect()
    } else {
        Vec::new()
    };
    let left_buf: Vec<u16> = if left {
        (0..size).map(|i| pic.sample(c_idx, x - 1, y + i)).collect()
    } else {
        Vec::new()
    };
    let top_right: Vec<u16> = if up_right {
        let n = (width.min(x + 2 * size) - (x + size)).min(size);
        (0..n)
            .map(|i| pic.sample(c_idx, x + size + i, y - 1))
            .collect()
    } else {
        Vec::new()
    };
    let bottom_left_buf: Vec<u16> = if bottom_left {
        let n = (height.min(y + 2 * size) - (y + size)).min(size);
        (0..n)
            .map(|i| pic.sample(c_idx, x - 1, y + size + i))
            .collect()
    } else {
        Vec::new()
    };

    let neighbors = IntraNeighbors {
        top_left: up_left.then(|| pic.sample(c_idx, x - 1, y - 1)),
        top: up.then_some(top.as_slice()),
        top_right: (!top_right.is_empty()).then_some(top_right.as_slice()),
        left: left.then_some(left_buf.as_slice()),
        bottom_left: (!bottom_left_buf.is_empty()).then_some(bottom_left_buf.as_slice()),
    };
    let options = IntraFilterOptions {
        smoothing_disabled: false,
        strong_smoothing: false,
        chroma_format_idc: 1,
    };
    let mut dst = vec![0u16; size * size];
    let pred_mode = IntraPredMode::try_from(mode).unwrap_or(IntraPredMode::DC);
    intra_predict_with_neighbors(
        &mut dst, size, log2 as u8, pred_mode, c_idx, 8, neighbors, options,
    )
    .expect("valid block geometry");
    dst
}

/// FFmpeg's `MIN_TB_ADDR_ZS` with signed neighbours: negative coordinates
/// land on the -1 sentinel border of the z-scan table.
fn min_tb_addr_zs(geo: &RefGeometry, x: i32, y: i32) -> i32 {
    let side = geo.tb_mask as usize + 2;
    let (x, y) = (x + 1, y + 1);
    if x < 0 || y < 0 {
        -1
    } else {
        geo.min_tb_addr_zs_tab
            .get(y as usize * side + x as usize)
            .copied()
            .unwrap_or(-1)
    }
}

/// Sum of absolute differences between a source block and a prediction.
pub fn sad(src: &[u8], src_stride: usize, pred: &[u16], size: usize) -> u32 {
    let mut sum = 0u32;
    for y in 0..size {
        for x in 0..size {
            sum += u32::from(src[y * src_stride + x].abs_diff(pred[y * size + x] as u8));
        }
    }
    sum
}

/// Sum of squared differences between source and reconstructed blocks.
pub fn sse(src: &[u8], src_stride: usize, recon: &[u16], size: usize) -> u64 {
    let mut sum = 0u64;
    for y in 0..size {
        for x in 0..size {
            let e = i64::from(src[y * src_stride + x]) - i64::from(recon[y * size + x]);
            sum += (e * e) as u64;
        }
    }
    sum
}

/// Luma intra prediction mode candidates (8.4.2.3) for the PU at
/// `(x0, y0)`, mirroring `oxmpeg-codec-hevc`'s `luma_intra_pred_mode`.
pub fn mpm_candidates(
    tab_ipm: &[u8],
    min_pu_width: usize,
    x0: usize,
    y0: usize,
    ctb_up: bool,
    ctb_left: bool,
) -> [u8; 3] {
    const PLANAR: u8 = 0;
    const DC: u8 = 1;
    const ANG26: u8 = 26;
    let x_pu = x0 >> 3;
    let y_pu = y0 >> 3;
    let tab = |x: usize, y: usize| -> u8 { tab_ipm[y * min_pu_width + x] };
    let mut cand_up = if ctb_up { tab(x_pu, y_pu - 1) } else { DC };
    let cand_left = if ctb_left { tab(x_pu - 1, y_pu) } else { DC };
    let y_ctb = y0 & !15;
    if y0.saturating_sub(1) < y_ctb {
        cand_up = DC;
    }
    if cand_left == cand_up {
        if cand_left < 2 {
            [PLANAR, DC, ANG26]
        } else {
            [
                cand_left,
                (i32::from(cand_left) - 3).rem_euclid(32) as u8 + 2,
                2 + ((i32::from(cand_left) - 2 + 1) & 31) as u8,
            ]
        }
    } else {
        let third = if cand_left != PLANAR && cand_up != PLANAR {
            PLANAR
        } else if cand_left != DC && cand_up != DC {
            DC
        } else {
            ANG26
        };
        [cand_left, cand_up, third]
    }
}

/// Fill the mode map for a coded PU, like the decoder's `luma_intra_pred_mode`.
pub fn update_ipm(tab_ipm: &mut [u8], min_pu_width: usize, x0: usize, y0: usize, mode: u8) {
    let x_pu = x0 >> 3;
    let y_pu = y0 >> 3;
    for j in 0..2 {
        for i in 0..2 {
            let idx = (y_pu + j) * min_pu_width + x_pu + i;
            if let Some(v) = tab_ipm.get_mut(idx) {
                *v = mode;
            }
        }
    }
}

/// `intra_chroma_table` (8.4.1.2.1): the four explicitly signalled chroma modes.
pub const INTRA_CHROMA_TABLE: [u8; 4] = [0, 26, 10, 1];

/// Actual chroma prediction mode for a signalled `intra_chroma_pred_mode`
/// value (4 = derived from luma), mirroring the decoder's `mapped_mode`.
pub fn chroma_mode_from_idx(luma_mode: u8, idx: u8) -> u8 {
    if idx == 4 {
        luma_mode
    } else if luma_mode == INTRA_CHROMA_TABLE[idx as usize] {
        34
    } else {
        INTRA_CHROMA_TABLE[idx as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_picture_predicts_flat() {
        let params = crate::params::EncoderParams::new(32, 32).unwrap();
        let sps = oxmpeg_codec_hevc_ps::parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = oxmpeg_codec_hevc_ps::parse_pps(&params.pps_rbsp(), &sps).unwrap();
        let geo = RefGeometry::from_ps(&sps, &pps);
        let pic = Picture::new(32, 32);
        for mode in 0..35u8 {
            let pred = predict_tu(&pic, &sps, &geo, 0, 16, 16, 4, mode);
            assert!(pred.iter().all(|&v| v == 128), "mode {mode}");
        }
    }

    #[test]
    fn chroma_mode_mapping_matches_decoder() {
        // luma 10: idx 2 (table 10) derives 34; idx 4 derives luma.
        assert_eq!(chroma_mode_from_idx(10, 2), 34);
        assert_eq!(chroma_mode_from_idx(10, 4), 10);
        assert_eq!(chroma_mode_from_idx(5, 0), 0);
        assert_eq!(chroma_mode_from_idx(5, 4), 5);
    }

    #[test]
    fn mpm_candidates_at_picture_origin_are_planar_dc_26() {
        let tab = vec![1u8; 4 * 4];
        assert_eq!(mpm_candidates(&tab, 4, 0, 0, false, false), [0, 1, 26]);
    }
}
