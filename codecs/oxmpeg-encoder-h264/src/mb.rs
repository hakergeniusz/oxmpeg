//! I_16x16 macroblock coding (H.264 7.3.4, 8.3.2): intra prediction mode
//! decision, forward transform, quantization, reconstruction and CAVLC
//! residual syntax. I_PCM stays available as a fallback.

use oxmpeg_codec_h264::deblock::MbDeblockInfo;
use oxmpeg_codec_h264::dequant::{self, Dequant4Table};
use oxmpeg_codec_h264::idct;
use oxmpeg_codec_h264::intra_pred;
use oxmpeg_codec_h264::mc::{
    McScratch, mc_chroma, mc_luma, mv_to_ref_pos_chroma, mv_to_ref_pos_luma,
};
use oxmpeg_codec_h264::mvpred::{self, MvContext};
use oxmpeg_codec_h264::tables::ZIGZAG_SCAN_4X4;

use crate::bitwriter::{BitWriter, BitWriterCheckpoint};
use crate::cavlc::{write_cbp_inter, write_residual_block};
use crate::me::MotionEstimator;
use crate::picture::PaddedPlanes;
use crate::transform::{forward_4x4, hadamard_2x2, hadamard_4x4, quantize, quantize_ac};

/// Macroblock type `I_PCM` in an I slice (H.264 Table 7-11). In a P slice
/// every intra type is offset by 5 (Table 7-13), so `I_PCM` becomes 30.
const MB_TYPE_I_PCM: u32 = 25;

/// Intra macroblock types are offset by this much in a P slice (H.264
/// Table 7-13).
const P_SLICE_INTRA_OFFSET: u32 = 5;

/// Macroblock type `P_L0_16x16` in a P slice (H.264 Table 7-13).
const MB_TYPE_P_L0_16X16: u32 = 0;

/// Macroblock type `P_8x8` in a P slice (H.264 Table 7-13): four 8x8
/// sub-macroblock partitions, each with its own `sub_mb_type` and MV.
const MB_TYPE_P_8X8: u32 = 3;

/// H.264 block scan order (`i8x8 * 4 + i4x4`) mapped to the raster index
/// (`i4x4_y * 4 + i4x4_x`) of the 4x4 luma block (H.264 6.4.3).
const SCAN_TO_RASTER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

// `luma_dc_dequant_idct` scatters its output to FFmpeg's block indices with
// `BLOCK_MAP = [0,1,4,5, 2,3,6,7, 8,9,12,13, 10,11,14,15]` (h264 x_offset),
// which is exactly the 8x8-group scan order above and is its own inverse, so
// re-indexing a raster block is the same lookup.

/// Chroma QP for a luma QP with `chroma_qp_index_offset` 0 (H.264 Table 8-15).
fn chroma_qp(qp: u8) -> u8 {
    const ABOVE_30: [u8; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    if qp < 30 {
        qp
    } else {
        ABOVE_30[(qp - 30) as usize]
    }
}

/// Gathers the `N` top samples, `N` left samples and the top-left sample for
/// intra prediction, using 128 (`Pixel::MID`) for unavailable neighbours,
/// exactly like the decoder's `gather_top`/`gather_left`/`gather_top_left`.
fn gather<const N: usize>(
    plane: &[u8],
    stride: usize,
    x: usize,
    y: usize,
    has_top: bool,
    has_left: bool,
) -> ([u8; N], [u8; N], u8) {
    let mut top = [128u8; N];
    let mut left = [128u8; N];
    let mut top_left = 128u8;
    if has_top {
        let row = (y - 1) * stride + x;
        top.copy_from_slice(&plane[row..row + N]);
    }
    if has_left {
        for (i, sample) in left.iter_mut().enumerate() {
            *sample = plane[y * stride + x - 1 + i * stride];
        }
    }
    if has_top && has_left {
        top_left = plane[(y - 1) * stride + x - 1];
    }
    (top, left, top_left)
}

/// Sum of absolute differences between a source block and a prediction.
fn sad_block(src: &[u8], stride: usize, x: usize, y: usize, pred: &[u8], n: usize) -> u32 {
    let mut sum = 0u32;
    for j in 0..n {
        for i in 0..n {
            sum += u32::from(src[(y + j) * stride + x + i].abs_diff(pred[j * n + i]));
        }
    }
    sum
}

/// Merges the left and top neighbour non-zero counts into nC (H.264 9.2.1).
fn merge_nc(left: Option<u8>, top: Option<u8>) -> i32 {
    match (left, top) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(a), None) => i32::from(a),
        (None, Some(b)) => i32::from(b),
        (None, None) => 0,
    }
}

/// Whether an Intra_16x16 luma prediction mode may be signalled here.
///
/// The mode numbering is the bitstream's (H.264 8.3.2.2): 0 = vertical,
/// 1 = horizontal, 2 = DC, 3 = plane. Vertical needs the row above, horizontal
/// the column to the left and plane both; DC is always available. Decoders
/// reject (or silently remap, changing the reconstruction) the others.
fn luma_mode_available(mode: u8, has_top: bool, has_left: bool) -> bool {
    match mode {
        0 => has_top,
        1 => has_left,
        2 => true,
        _ => has_top && has_left,
    }
}

/// Whether an Intra chroma prediction mode may be signalled here.
///
/// The chroma mode numbering (H.264 8.3.2.3) differs from luma's: 0 = DC,
/// 1 = horizontal, 2 = vertical, 3 = plane.
fn chroma_mode_available(mode: u8, has_top: bool, has_left: bool) -> bool {
    match mode {
        0 => true,
        1 => has_left,
        2 => has_top,
        _ => has_top && has_left,
    }
}

/// How I_PCM may be used for a macroblock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmMode {
    /// Code I_PCM unconditionally.
    Force,
    /// Code I_16x16 and switch to I_PCM when it wins the rate-distortion
    /// comparison.
    Fallback,
    /// Never code I_PCM.
    Off,
}

/// Saved encoder state around a trial macroblock encoding, so the
/// rate-distortion comparison can try several modes and keep one.
struct MbState {
    bw: BitWriterCheckpoint,
    luma: [u8; 256],
    cb: [u8; 64],
    cr: [u8; 64],
    nnz_luma: [u8; 16],
    nnz_cb: [u8; 4],
    nnz_cr: [u8; 4],
    /// Motion vectors and reference indices of the sixteen 4x4 blocks.
    mv: [[i16; 2]; 16],
    ref_idx: [i8; 16],
    last_qp: i32,
}

/// Quantized chroma residual of one macroblock, ready to be written.
struct ChromaCoding {
    dc_levels: [[i32; 4]; 2],
    ac_levels: [[[i32; 15]; 4]; 2],
    cbp: u32,
}

/// Per-macroblock encoder state: quantization parameters, the dequantization
/// table, the non-zero-count context used for CAVLC `coeff_token` selection
/// and the motion-vector context used for P-slice prediction.
pub struct MbCoder {
    qp: u8,
    chroma_qp: [u8; 2],
    dequant: Dequant4Table,
    last_qp: i32,
    mb_width: usize,
    nnz_luma: Vec<u8>,
    nnz_cb: Vec<u8>,
    nnz_cr: Vec<u8>,
    /// Motion vectors and reference indices of the picture being coded.
    mv_ctx: MvContext,
    /// Scratch buffers for motion compensation.
    mc_scratch: McScratch,
    /// Luma motion estimator for P macroblocks.
    me: MotionEstimator,
    /// Luma stride of the padded picture (`mb_width * 16`).
    luma_stride: usize,
    /// Chroma stride of the padded picture (`mb_width * 8`).
    chroma_stride: usize,
    /// Padded picture dimensions, which is what the decoder clamps MC to.
    pic_width: u32,
    pic_height: u32,
    /// `lambda^2` of the rate-distortion cost `bits + ssd / lambda^2`.
    lambda2: f64,
    /// Whether P_8x8 partitions are considered for P macroblocks.
    p8x8: bool,
    /// Whether a P_8x8 macroblock was selected since the coder was created.
    used_p8x8: bool,
    /// Whether each macroblock (raster order) was coded intra. The in-loop
    /// deblocking filter needs it for the boundary strength of MB edges.
    is_intra: Vec<bool>,
}

impl MbCoder {
    pub fn new(mb_width: usize, mb_height: usize, qp: u8, p8x8: bool) -> Self {
        let cqp = chroma_qp(qp);
        let lambda = 0.85 * 2f64.powf((f64::from(qp) - 12.0) / 6.0);
        Self {
            qp,
            chroma_qp: [cqp, cqp],
            // The stream signals no scaling lists, so the decoder uses the flat
            // default (all 16) at 8-bit.
            dequant: Dequant4Table::new(&[[16u8; 16]; 6], 8, false),
            last_qp: i32::from(qp),
            mb_width,
            nnz_luma: vec![0; mb_width * 4 * mb_height * 4],
            nnz_cb: vec![0; mb_width * 2 * mb_height * 2],
            nnz_cr: vec![0; mb_width * 2 * mb_height * 2],
            mv_ctx: MvContext::new(mb_width as u32, mb_height as u32),
            mc_scratch: McScratch::new(),
            me: MotionEstimator::new(),
            luma_stride: mb_width * 16,
            chroma_stride: mb_width * 8,
            pic_width: (mb_width * 16) as u32,
            pic_height: (mb_height * 16) as u32,
            lambda2: lambda * lambda,
            p8x8,
            used_p8x8: false,
            is_intra: vec![false; mb_width * mb_height],
        }
    }

    /// Whether any macroblock so far was coded as P_8x8.
    pub fn used_p8x8(&self) -> bool {
        self.used_p8x8
    }

    /// Per-macroblock information for the in-loop deblocking filter, in
    /// raster order (H.264 8.7).
    ///
    /// Mirrors the decoder's `store_deblock_info`: the non-zero counts come
    /// from the same CAVLC totals the bitstream carries, and inter blocks
    /// report their motion vector and reference picture. There is one
    /// reference picture, so every valid reference index maps to DPB index 0
    /// (the decoder compares DPB indices for equality, so the value itself
    /// only has to be consistent within the picture).
    pub fn deblock_info(&self) -> Vec<MbDeblockInfo> {
        let mb_count = self.is_intra.len();
        let mut infos = Vec::with_capacity(mb_count);
        for mb_idx in 0..mb_count {
            let mb_x = mb_idx % self.mb_width;
            let mb_y = mb_idx / self.mb_width;
            let is_intra = self.is_intra[mb_idx];
            let mut info = MbDeblockInfo {
                is_intra,
                qp: self.qp,
                list_count: 1,
                ..MbDeblockInfo::default()
            };
            for y4 in 0..4 {
                for x4 in 0..4 {
                    let blk = y4 * 4 + x4;
                    info.non_zero_count[blk] =
                        self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4];
                    if !is_intra {
                        let (mv, ref_idx) = self.mv_ctx.get(mb_x as u32, mb_y as u32, blk);
                        info.mv[blk] = mv;
                        info.ref_poc[blk] = if ref_idx >= 0 { 0 } else { i32::MIN };
                    }
                }
            }
            for y2 in 0..2 {
                for x2 in 0..2 {
                    let blk = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                    info.non_zero_count[16 + y2 * 2 + x2] = self.nnz_cb[blk];
                    info.non_zero_count[20 + y2 * 2 + x2] = self.nnz_cr[blk];
                }
            }
            infos.push(info);
        }
        infos
    }

    /// Non-zero count of the 4x4 luma block to the left of / above `(x4, y4)`.
    fn nc_luma(&self, x4: usize, y4: usize) -> i32 {
        let width = self.mb_width * 4;
        let left = if x4 > 0 {
            Some(self.nnz_luma[y4 * width + x4 - 1])
        } else {
            None
        };
        let top = if y4 > 0 {
            Some(self.nnz_luma[(y4 - 1) * width + x4])
        } else {
            None
        };
        merge_nc(left, top)
    }

    /// Non-zero count of the chroma 4x4 block to the left of / above `(x2, y2)`.
    fn nc_chroma(&self, plane: usize, x2: usize, y2: usize) -> i32 {
        let width = self.mb_width * 2;
        let nz = if plane == 0 {
            &self.nnz_cb
        } else {
            &self.nnz_cr
        };
        let left = if x2 > 0 {
            Some(nz[y2 * width + x2 - 1])
        } else {
            None
        };
        let top = if y2 > 0 {
            Some(nz[(y2 - 1) * width + x2])
        } else {
            None
        };
        merge_nc(left, top)
    }

    /// Marks every block of an I_PCM macroblock as fully non-zero, matching
    /// the decoder's neighbour context for PCM.
    fn set_nnz_pcm(&mut self, mb_x: usize, mb_y: usize) {
        let luma_width = self.mb_width * 4;
        for y in 0..4 {
            for x in 0..4 {
                self.nnz_luma[(mb_y * 4 + y) * luma_width + mb_x * 4 + x] = 16;
            }
        }
        let chroma_width = self.mb_width * 2;
        for y in 0..2 {
            for x in 0..2 {
                let idx = (mb_y * 2 + y) * chroma_width + mb_x * 2 + x;
                self.nnz_cb[idx] = 16;
                self.nnz_cr[idx] = 16;
            }
        }
    }

    fn clear_nnz(&mut self, mb_x: usize, mb_y: usize) {
        let luma_width = self.mb_width * 4;
        for y in 0..4 {
            for x in 0..4 {
                self.nnz_luma[(mb_y * 4 + y) * luma_width + mb_x * 4 + x] = 0;
            }
        }
        let chroma_width = self.mb_width * 2;
        for y in 0..2 {
            for x in 0..2 {
                let idx = (mb_y * 2 + y) * chroma_width + mb_x * 2 + x;
                self.nnz_cb[idx] = 0;
                self.nnz_cr[idx] = 0;
            }
        }
    }

    /// Encodes one macroblock, choosing between I_16x16 and I_PCM.
    pub fn encode_mb(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
    ) {
        // An I slice has no inter macroblock types.
        self.is_intra[mb_y * self.mb_width + mb_x] = true;
        if pcm == PcmMode::Force {
            self.write_pcm(bw, source, recon, mb_x, mb_y, 0);
            return;
        }
        let checkpoint = bw.checkpoint();
        let start = bw.bits_written();
        let ssd = self.write_i16x16(bw, source, recon, mb_x, mb_y, 0);
        let bits = bw.bits_written() - start;

        if pcm == PcmMode::Fallback && self.prefer_pcm(bits, ssd) {
            bw.rollback(checkpoint);
            self.write_pcm(bw, source, recon, mb_x, mb_y, 0);
        }
    }

    /// Rate-distortion choice of I_PCM over I_16x16: PCM costs 3072 raw bits
    /// plus a header but has zero distortion.
    fn prefer_pcm(&self, bits: usize, ssd: u64) -> bool {
        const PCM_BITS: f64 = 3081.0; // ue(25) + alignment + 3072 sample bits
        bits as f64 + ssd as f64 / self.lambda2 > PCM_BITS
    }

    /// Transforms, quantizes and reconstructs the chroma residual of the
    /// macroblock whose prediction is already in `recon`, returning the coded
    /// levels and the chroma coded_block_pattern. Shared by the intra and
    /// inter macroblock coders.
    fn code_chroma(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> ChromaCoding {
        let chroma_stride = self.chroma_stride;
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        let mut ac_levels = [[[0i32; 15]; 4]; 2];
        let mut dc_levels = [[0i32; 4]; 2];
        let mut has_ac = false;
        let mut has_dc = false;
        for plane in 0..2 {
            let cqp = self.chroma_qp[plane] as usize;
            let mut dc_values = [0i32; 4];
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let idx = (cy + by * 4 + j) * chroma_stride + cx + bx * 4 + i;
                        let (s, p) = if plane == 0 {
                            (source.cb[idx], recon.cb[idx])
                        } else {
                            (source.cr[idx], recon.cr[idx])
                        };
                        residual[j * 4 + i] = i32::from(s) - i32::from(p);
                    }
                }
                let coeffs = forward_4x4(&residual);
                dc_values[blk] = coeffs[0];
                let dequant = &self.dequant.coeffs[1 + plane][cqp];
                for k in 1..16 {
                    let raster = ZIGZAG_SCAN_4X4[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant[raster], raster);
                    ac_levels[plane][blk][k - 1] = level;
                    has_ac |= level != 0;
                }
            }
            let hadamard = hadamard_2x2(&dc_values);
            let dc_scale =
                dequant::dc_dequant_scale(&self.dequant, 1 + plane, self.chroma_qp[plane]);
            for i in 0..4 {
                dc_levels[plane][i] = quantize(hadamard[i], dc_scale as u32, 7);
                has_dc |= dc_levels[plane][i] != 0;
            }
        }
        let cbp = if has_ac {
            2u32
        } else if has_dc {
            1
        } else {
            0
        };

        // Reconstruction, reading the prediction that is already in recon.
        for plane in 0..2 {
            let cqp = self.chroma_qp[plane] as usize;
            let dc_scale =
                dequant::dc_dequant_scale(&self.dequant, 1 + plane, self.chroma_qp[plane]);
            let mut dc_in = [0i16; 4];
            for (dst, &src) in dc_in.iter_mut().zip(dc_levels[plane].iter()) {
                *dst = src as i16;
            }
            let mut dc_out = [0i32; 4];
            idct::chroma_dc_dequant_idct(&mut dc_out, &dc_in, dc_scale);
            let plane_data: &mut [u8] = if plane == 0 {
                &mut recon.cb
            } else {
                &mut recon.cr
            };
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let offset = (cy + by * 4) * chroma_stride + cx + bx * 4;
                if cbp >= 2 {
                    let mut coeffs = [0i16; 16];
                    for k in 1..16 {
                        coeffs[ZIGZAG_SCAN_4X4[k] as usize] = ac_levels[plane][blk][k - 1] as i16;
                    }
                    coeffs[0] = dc_out[blk] as i16;
                    dequant::dequant_4x4(&mut coeffs, &self.dequant.coeffs[1 + plane][cqp]);
                    coeffs[0] = dc_out[blk] as i16;
                    idct::idct4x4_add(&mut plane_data[offset..], chroma_stride, &mut coeffs);
                } else if cbp == 1 {
                    let dc_add = (dc_out[blk] + 32) >> 6;
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = offset + j * chroma_stride + i;
                            plane_data[idx] =
                                (i32::from(plane_data[idx]) + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        ChromaCoding {
            dc_levels,
            ac_levels,
            cbp,
        }
    }

    /// Writes the chroma residual syntax (DC with nC = -1, then AC blocks) and
    /// updates the chroma non-zero-count context.
    fn write_chroma(
        &mut self,
        bw: &mut BitWriter,
        mb_x: usize,
        mb_y: usize,
        chroma: &ChromaCoding,
    ) {
        if chroma.cbp > 0 {
            for plane in 0..2 {
                write_residual_block(bw, &chroma.dc_levels[plane], 4, -1);
            }
        }
        let width = self.mb_width * 2;
        for plane in 0..2 {
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let idx = (mb_y * 2 + by) * width + mb_x * 2 + bx;
                let nz = if chroma.cbp == 2 {
                    let nc = self.nc_chroma(plane, mb_x * 2 + bx, mb_y * 2 + by);
                    write_residual_block(bw, &chroma.ac_levels[plane][blk], 15, nc)
                } else {
                    0
                };
                if plane == 0 {
                    self.nnz_cb[idx] = nz;
                } else {
                    self.nnz_cr[idx] = nz;
                }
            }
        }
    }

    /// Codes one I_16x16 macroblock and returns the squared reconstruction
    /// error (luma and chroma).
    fn write_i16x16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) -> u64 {
        let luma_stride = self.mb_width * 16;
        let chroma_stride = self.mb_width * 8;
        let has_top = mb_y > 0;
        let has_left = mb_x > 0;
        let x = mb_x * 16;
        let y = mb_y * 16;

        // --- Luma 16x16 prediction: SAD over V/H/DC/plane. ---
        let (top, left, top_left) = gather::<16>(&recon.luma, luma_stride, x, y, has_top, has_left);
        let mut best_pred = [0u8; 256];
        let mut best_mode = 2u8;
        let mut best_sad = u32::MAX;
        for mode in 0..4u8 {
            if !luma_mode_available(mode, has_top, has_left) {
                continue;
            }
            let mut pred = [0u8; 256];
            intra_pred::predict_16x16(
                &mut pred, 16, mode, &top, &left, top_left, has_top, has_left,
            );
            let sad = sad_block(&source.luma, luma_stride, x, y, &pred, 16);
            if sad < best_sad {
                best_sad = sad;
                best_mode = mode;
                best_pred = pred;
            }
        }
        // The decoder predicts and then adds the residual, so the reference
        // buffer must hold the prediction before reconstruction.
        for j in 0..16 {
            let row = (y + j) * luma_stride + x;
            recon.luma[row..row + 16].copy_from_slice(&best_pred[j * 16..(j + 1) * 16]);
        }

        // --- Forward transform and quantization. ---
        let mut dc_values = [0i32; 16];
        let mut ac_levels = [[0i32; 15]; 16];
        let mut block_has_ac = [false; 16];
        let dequant_luma = &self.dequant.coeffs[0][self.qp as usize];
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let s = source.luma[(y + by * 4 + j) * luma_stride + x + bx * 4 + i];
                        let p = best_pred[(by * 4 + j) * 16 + bx * 4 + i];
                        residual[j * 4 + i] = i32::from(s) - i32::from(p);
                    }
                }
                let coeffs = forward_4x4(&residual);
                dc_values[blk] = coeffs[0];
                for k in 1..16 {
                    let raster = ZIGZAG_SCAN_4X4[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant_luma[raster], raster);
                    ac_levels[blk][k - 1] = level;
                    block_has_ac[blk] |= level != 0;
                }
            }
        }

        // Luma DC: 4x4 Hadamard of the sixteen block DCs, then quantization
        // against the DC dequant scale (H.264 8.5.10.1 inverse).
        let hadamard = hadamard_4x4(&dc_values);
        let dc_scale = dequant::dc_dequant_scale(&self.dequant, 0, self.qp);
        let mut dc_levels = [0i32; 16];
        for i in 0..16 {
            dc_levels[i] = quantize(hadamard[i], dc_scale as u32, 6);
        }

        let mut luma_cbp = 0u32;
        for (blk, &has_ac) in block_has_ac.iter().enumerate() {
            if has_ac {
                let group = ((blk / 4) / 2) * 2 + (blk % 4) / 2;
                luma_cbp |= 1 << group;
            }
        }

        // --- Luma reconstruction. ---
        let mut dc_in = [0i16; 16];
        for (dst, &src) in dc_in.iter_mut().zip(dc_levels.iter()) {
            *dst = src as i16;
        }
        let mut dc_out = [0i32; 16];
        idct::luma_dc_dequant_idct(&mut dc_out, &dc_in, dc_scale);
        // The Hadamard output is stored in FFmpeg's block order; re-index it to
        // the raster order the blocks are reconstructed in.
        let dc_out: [i32; 16] = core::array::from_fn(|raster| dc_out[SCAN_TO_RASTER[raster]]);
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let offset = (y + by * 4) * luma_stride + x + bx * 4;
                let group = (by / 2) * 2 + bx / 2;
                if luma_cbp & (1 << group) != 0 {
                    let mut coeffs = [0i16; 16];
                    for k in 1..16 {
                        coeffs[ZIGZAG_SCAN_4X4[k] as usize] = ac_levels[blk][k - 1] as i16;
                    }
                    coeffs[0] = dc_out[blk] as i16;
                    dequant::dequant_4x4(&mut coeffs, &self.dequant.coeffs[0][self.qp as usize]);
                    coeffs[0] = dc_out[blk] as i16;
                    idct::idct4x4_add(&mut recon.luma[offset..], luma_stride, &mut coeffs);
                } else {
                    let dc_add = (dc_out[blk] + 32) >> 6;
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = offset + j * luma_stride + i;
                            recon.luma[idx] =
                                (i32::from(recon.luma[idx]) + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        // --- Chroma: mode decision over both planes, then coding. ---
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        let (top_cb, left_cb, tl_cb) =
            gather::<8>(&recon.cb, chroma_stride, cx, cy, has_top, has_left);
        let (top_cr, left_cr, tl_cr) =
            gather::<8>(&recon.cr, chroma_stride, cx, cy, has_top, has_left);
        let mut chroma_mode = 0u8;
        let mut best_chroma_pred = ([0u8; 64], [0u8; 64]);
        let mut best_chroma_sad = u32::MAX;
        for mode in 0..4u8 {
            if !chroma_mode_available(mode, has_top, has_left) {
                continue;
            }
            let mut pred_cb = [0u8; 64];
            let mut pred_cr = [0u8; 64];
            intra_pred::predict_chroma_8x8(
                &mut pred_cb,
                8,
                mode,
                &top_cb,
                &left_cb,
                tl_cb,
                has_top,
                has_left,
            );
            intra_pred::predict_chroma_8x8(
                &mut pred_cr,
                8,
                mode,
                &top_cr,
                &left_cr,
                tl_cr,
                has_top,
                has_left,
            );
            let sad = sad_block(&source.cb, chroma_stride, cx, cy, &pred_cb, 8)
                + sad_block(&source.cr, chroma_stride, cx, cy, &pred_cr, 8);
            if sad < best_chroma_sad {
                best_chroma_sad = sad;
                chroma_mode = mode;
                best_chroma_pred = (pred_cb, pred_cr);
            }
        }
        for (plane, pred) in [
            (&mut recon.cb, &best_chroma_pred.0),
            (&mut recon.cr, &best_chroma_pred.1),
        ] {
            for j in 0..8 {
                let row = (cy + j) * chroma_stride + cx;
                plane[row..row + 8].copy_from_slice(&pred[j * 8..(j + 1) * 8]);
            }
        }

        let chroma = self.code_chroma(source, recon, mb_x, mb_y);
        let cbp_chroma = chroma.cbp;

        // --- Syntax: mb_type, chroma mode, QP delta, residuals. ---
        let mb_type = 1 + u32::from(best_mode) + 4 * cbp_chroma + 12 * u32::from(luma_cbp != 0);

        bw.put_ue(mb_type + mb_type_offset);
        bw.put_ue(u32::from(chroma_mode));
        bw.put_se(i32::from(self.qp) - self.last_qp);
        self.last_qp = i32::from(self.qp);

        // Luma DC in zigzag scan order.
        let mut dc_scan = [0i32; 16];
        for k in 0..16 {
            dc_scan[k] = dc_levels[ZIGZAG_SCAN_4X4[k] as usize];
        }
        let nc = self.nc_luma(mb_x * 4, mb_y * 4);
        write_residual_block(bw, &dc_scan, 16, nc);

        // Luma AC blocks in H.264 block scan order.
        if luma_cbp != 0 {
            for scan_idx in 0..16 {
                let raster = SCAN_TO_RASTER[scan_idx];
                let bx = raster % 4;
                let by = raster / 4;
                let nc = self.nc_luma(mb_x * 4 + bx, mb_y * 4 + by);
                let nz = write_residual_block(bw, &ac_levels[raster], 15, nc);
                self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
            }
        }

        // Chroma DC (nC = -1, the chroma DC context), then chroma AC.
        self.write_chroma(bw, mb_x, mb_y, &chroma);

        // --- Squared error of the reconstruction. ---
        let mut ssd = 0u64;
        for j in 0..16 {
            for i in 0..16 {
                let s = source.luma[(y + j) * luma_stride + x + i];
                let r = recon.luma[(y + j) * luma_stride + x + i];
                ssd += u64::from(s.abs_diff(r)).pow(2);
            }
        }
        for j in 0..8 {
            for i in 0..8 {
                let idx = (cy + j) * chroma_stride + cx + i;
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        ssd
    }

    /// Codes one I_PCM macroblock (H.264 7.3.4) and copies the source samples
    /// into the reconstruction.
    fn write_pcm(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) {
        bw.put_ue(MB_TYPE_I_PCM + mb_type_offset);
        bw.byte_align_zero();
        let luma_stride = self.mb_width * 16;
        let chroma_stride = self.mb_width * 8;
        let x = mb_x * 16;
        let y = mb_y * 16;
        for j in 0..16 {
            for i in 0..16 {
                bw.put_bits(u32::from(source.luma[(y + j) * luma_stride + x + i]), 8);
            }
        }
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        for plane in [&source.cb, &source.cr] {
            for j in 0..8 {
                for i in 0..8 {
                    bw.put_bits(u32::from(plane[(cy + j) * chroma_stride + cx + i]), 8);
                }
            }
        }
        copy_mb(source, recon, mb_x, mb_y, luma_stride, chroma_stride);
        // The decoder marks every I_PCM block as fully non-zero (there is no
        // residual to count), and those values feed the CAVLC nC context of
        // the following macroblocks, so the encoder must store the same.
        self.set_nnz_pcm(mb_x, mb_y);
    }

    // ------------------------------------------------------------------
    // P slices
    // ------------------------------------------------------------------

    /// Encodes one macroblock of a P slice, choosing between P_Skip,
    /// P_L0_16x16 and I_16x16 (with the optional I_PCM fallback) by a
    /// rate-distortion comparison.
    ///
    /// `skip_run` is the number of skipped macroblocks accumulated since the
    /// last coded one; the returned value is the updated run, which the caller
    /// flushes at the end of the slice (H.264 7.3.4 `mb_skip_run`).
    // A P macroblock needs the bit writer, the source, the reconstruction, the
    // reference picture, its position, the PCM policy and the skip run; H.264
    // macroblock coding has no smaller natural grouping.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_p_mb(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
    ) -> u32 {
        self.is_intra[mb_y * self.mb_width + mb_x] = false;
        if pcm == PcmMode::Force {
            bw.put_ue(skip_run);
            self.write_pcm(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
            self.set_mv_intra(mb_x, mb_y);
            self.is_intra[mb_y * self.mb_width + mb_x] = true;
            return 0;
        }

        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let skip_mv = mvpred::predict_mv_skip_full(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, n.a_avail, n.b_avail, n.c_avail,
        );

        let best_mv = self.me.search(
            source,
            reference,
            mb_x,
            mb_y,
            mvp,
            self.luma_stride,
            self.pic_width,
            self.pic_height,
        );

        // Skip candidate: prediction only, roughly one bit of skip_run.
        let skip_ssd = self.predicted_ssd(source, reference, mb_x, mb_y, skip_mv);
        let mut best_cost = 1.0 + skip_ssd as f64 / self.lambda2;
        let mut best_mode = 0u8; // 0 = skip, 1 = inter 16x16, 2 = intra, 3 = PCM, 4 = P_8x8
        let mut best_ssd = skip_ssd;

        // P_L0_16x16 trial.
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let inter_ssd = self.write_p16x16(bw, source, recon, reference, mb_x, mb_y, best_mv);
        let inter_bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        let inter_cost = inter_bits as f64 + inter_ssd as f64 / self.lambda2;
        if inter_cost < best_cost {
            best_cost = inter_cost;
            best_mode = 1;
            best_ssd = inter_ssd;
        }

        // I_16x16 trial, with the I_PCM fallback.
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let intra_ssd = self.write_i16x16(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
        let intra_bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        let mut intra_cost = intra_bits as f64 + intra_ssd as f64 / self.lambda2;
        let mut intra_pcm = false;
        if pcm == PcmMode::Fallback && self.prefer_pcm(intra_bits, intra_ssd) {
            intra_cost = 3081.0; // ue(30) + alignment + 3072 sample bits
            intra_pcm = true;
        }
        if intra_cost < best_cost {
            best_cost = intra_cost;
            best_mode = if intra_pcm { 3 } else { 2 };
            best_ssd = if intra_pcm { 0 } else { intra_ssd };
        }

        // P_8x8 trial: four 8x8 partitions with their own MVs.
        let mut p8_mvs = [[0i16; 2]; 4];
        if self.p8x8 {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            p8_mvs = self.plan_p8x8(source, reference, mb_x, mb_y, best_mv);
            let p8_ssd = self.write_p8x8(bw, source, recon, reference, mb_x, mb_y, &p8_mvs);
            let p8_bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let p8_cost = p8_bits as f64 + p8_ssd as f64 / self.lambda2;
            // At a fixed QP a rate-distortion win that reconstructs worse
            // would lower PSNR, so only take P_8x8 when it also reduces the
            // reconstruction error against the best mode so far.
            if p8_cost < best_cost && p8_ssd < best_ssd {
                best_mode = 4;
                self.used_p8x8 = true;
            }
        }

        if best_mode == 0 {
            self.mc_mb(recon, reference, mb_x, mb_y, skip_mv);
            self.clear_nnz(mb_x, mb_y);
            self.set_mv(mb_x, mb_y, skip_mv);
            return skip_run + 1;
        }
        // Modes 2 (I_16x16) and 3 (I_PCM) are intra; 1 (P_L0_16x16) and
        // 4 (P_8x8) are inter.
        self.is_intra[mb_y * self.mb_width + mb_x] = matches!(best_mode, 2 | 3);

        // A coded macroblock ends the current skip run.
        bw.put_ue(skip_run);
        match best_mode {
            1 => {
                self.write_p16x16(bw, source, recon, reference, mb_x, mb_y, best_mv);
                self.set_mv(mb_x, mb_y, best_mv);
            }
            2 => {
                self.write_i16x16(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
            4 => {
                self.write_p8x8(bw, source, recon, reference, mb_x, mb_y, &p8_mvs);
            }
            _ => {
                self.write_pcm(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
        }
        0
    }

    /// Records one motion vector for all sixteen 4x4 blocks of a macroblock.
    fn set_mv(&mut self, mb_x: usize, mb_y: usize, mv: [i16; 2]) {
        for blk in 0..16 {
            self.mv_ctx.set(mb_x as u32, mb_y as u32, blk, mv, 0);
        }
    }

    /// Marks a macroblock as intra in the motion-vector context: H.264
    /// 8.4.1.3.1 treats intra neighbours as unused list entries.
    fn set_mv_intra(&mut self, mb_x: usize, mb_y: usize) {
        for blk in 0..16 {
            self.mv_ctx.set(mb_x as u32, mb_y as u32, blk, [0, 0], -1);
        }
    }

    /// Luma and chroma motion compensation of one 16x16 macroblock into
    /// `recon`, using the decoder's interpolation kernels.
    fn mc_mb(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) {
        let (px, py, dx, dy) = mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, 0, 0);
        let offset = mb_y * 16 * self.luma_stride + mb_x * 16;
        mc_luma(
            &mut recon.luma[offset..],
            self.luma_stride,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            16,
            16,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );

        let (cx, cy, cdx, cdy) = mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, 0, 0);
        let chroma_offset = mb_y * 8 * self.chroma_stride + mb_x * 8;
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            mc_chroma(
                &mut dst[chroma_offset..],
                self.chroma_stride,
                src,
                self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                8,
                8,
                self.pic_width / 2,
                self.pic_height / 2,
            );
        }
    }

    /// Squared error of the motion-compensated prediction (luma and chroma)
    /// without modifying the reconstruction.
    fn predicted_ssd(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        let mut pred = [0u8; 256];
        let (px, py, dx, dy) = mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, 0, 0);
        mc_luma(
            &mut pred,
            16,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            16,
            16,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );
        let x = mb_x * 16;
        let y = mb_y * 16;
        let mut ssd = 0u64;
        for j in 0..16 {
            for i in 0..16 {
                let idx = (y + j) * self.luma_stride + x + i;
                ssd += u64::from(source.luma[idx].abs_diff(pred[j * 16 + i])).pow(2);
            }
        }
        let (cx, cy, cdx, cdy) = mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, 0, 0);
        for plane in 0..2 {
            let mut pred = [0u8; 64];
            let (reference_plane, source_plane) = if plane == 0 {
                (&reference.cb, &source.cb)
            } else {
                (&reference.cr, &source.cr)
            };
            mc_chroma(
                &mut pred,
                8,
                reference_plane,
                self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                8,
                8,
                self.pic_width / 2,
                self.pic_height / 2,
            );
            let ox = mb_x * 8;
            let oy = mb_y * 8;
            for j in 0..8 {
                for i in 0..8 {
                    let idx = (oy + j) * self.chroma_stride + ox + i;
                    ssd += u64::from(source_plane[idx].abs_diff(pred[j * 8 + i])).pow(2);
                }
            }
        }
        ssd
    }

    /// Squared error between source and reconstruction over one macroblock.
    fn mb_ssd(&self, source: &PaddedPlanes, recon: &PaddedPlanes, mb_x: usize, mb_y: usize) -> u64 {
        let x = mb_x * 16;
        let y = mb_y * 16;
        let mut ssd = 0u64;
        for j in 0..16 {
            for i in 0..16 {
                let idx = (y + j) * self.luma_stride + x + i;
                ssd += u64::from(source.luma[idx].abs_diff(recon.luma[idx])).pow(2);
            }
        }
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        for j in 0..8 {
            for i in 0..8 {
                let idx = (cy + j) * self.chroma_stride + cx + i;
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        ssd
    }

    /// Saves the reconstruction, non-zero counts, bit position and QP state
    /// touched by one macroblock, so a trial encoding can be rolled back.
    fn save_state(
        &self,
        bw: &BitWriter,
        recon: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> MbState {
        let mut state = MbState {
            bw: bw.checkpoint(),
            luma: [0u8; 256],
            cb: [0u8; 64],
            cr: [0u8; 64],
            nnz_luma: [0u8; 16],
            nnz_cb: [0u8; 4],
            nnz_cr: [0u8; 4],
            mv: [[0i16; 2]; 16],
            ref_idx: [0i8; 16],
            last_qp: self.last_qp,
        };
        for blk in 0..16 {
            (state.mv[blk], state.ref_idx[blk]) = self.mv_ctx.get(mb_x as u32, mb_y as u32, blk);
        }
        let x = mb_x * 16;
        let y = mb_y * 16;
        for j in 0..16 {
            let row = (y + j) * self.luma_stride + x;
            state.luma[j * 16..(j + 1) * 16].copy_from_slice(&recon.luma[row..row + 16]);
        }
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        for j in 0..8 {
            let row = (cy + j) * self.chroma_stride + cx;
            state.cb[j * 8..(j + 1) * 8].copy_from_slice(&recon.cb[row..row + 8]);
            state.cr[j * 8..(j + 1) * 8].copy_from_slice(&recon.cr[row..row + 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                state.nnz_luma[y4 * 4 + x4] =
                    self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                state.nnz_cb[y2 * 2 + x2] = self.nnz_cb[idx];
                state.nnz_cr[y2 * 2 + x2] = self.nnz_cr[idx];
            }
        }
        state
    }

    /// Restores the state saved by [`Self::save_state`].
    fn restore_state(
        &mut self,
        bw: &mut BitWriter,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        state: MbState,
    ) {
        bw.rollback(state.bw);
        let x = mb_x * 16;
        let y = mb_y * 16;
        for j in 0..16 {
            let row = (y + j) * self.luma_stride + x;
            recon.luma[row..row + 16].copy_from_slice(&state.luma[j * 16..(j + 1) * 16]);
        }
        let cx = mb_x * 8;
        let cy = mb_y * 8;
        for j in 0..8 {
            let row = (cy + j) * self.chroma_stride + cx;
            recon.cb[row..row + 8].copy_from_slice(&state.cb[j * 8..(j + 1) * 8]);
            recon.cr[row..row + 8].copy_from_slice(&state.cr[j * 8..(j + 1) * 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4] =
                    state.nnz_luma[y4 * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                self.nnz_cb[idx] = state.nnz_cb[y2 * 2 + x2];
                self.nnz_cr[idx] = state.nnz_cr[y2 * 2 + x2];
            }
        }
        for blk in 0..16 {
            self.mv_ctx.set(
                mb_x as u32,
                mb_y as u32,
                blk,
                state.mv[blk],
                state.ref_idx[blk],
            );
        }
        self.last_qp = state.last_qp;
    }

    /// Codes one P_L0_16x16 macroblock: motion compensation, the inter
    /// macroblock header and the residual syntax. Returns the squared
    /// reconstruction error.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MV.
    #[allow(clippy::too_many_arguments)]
    fn write_p16x16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        self.mc_mb(recon, reference, mb_x, mb_y, mv);

        bw.put_ue(MB_TYPE_P_L0_16X16);
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        bw.put_se(i32::from(mv[0]) - i32::from(mvp[0]));
        bw.put_se(i32::from(mv[1]) - i32::from(mvp[1]));

        self.write_inter_residual(bw, source, recon, mb_x, mb_y)
    }

    /// Median motion-vector predictor for one 8x8 partition of a P_8x8
    /// macroblock (H.264 8.4.1.3). Partitions are coded in raster order, so
    /// earlier partitions of the same macroblock are already in the MV
    /// context and act as neighbours.
    fn p8x8_mvp(&self, mb_x: usize, mb_y: usize, i8x8: usize) -> [i16; 2] {
        let part_x = (i8x8 % 2) as u32 * 2;
        let part_y = (i8x8 / 2) as u32 * 2;
        let n =
            self.mv_ctx
                .get_neighbors_slice(mb_x as u32, mb_y as u32, part_x, part_y, 2, None, 0);
        mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        )
    }

    /// Stores one MV for all four 4x4 blocks of the 8x8 partition `i8x8`.
    fn set_mv_8x8(&mut self, mb_x: usize, mb_y: usize, i8x8: usize, mv: [i16; 2]) {
        let part_x = (i8x8 % 2) as u32 * 2;
        let part_y = (i8x8 / 2) as u32 * 2;
        for by in part_y..part_y + 2 {
            for bx in part_x..part_x + 2 {
                self.mv_ctx
                    .set(mb_x as u32, mb_y as u32, (bx + by * 4) as usize, mv, 0);
            }
        }
    }

    /// Chooses one MV per 8x8 partition of a P_8x8 macroblock. Each partition
    /// is searched with its median predictor and the 16x16 decision as merge
    /// candidates, and the result is stored in the MV context immediately so
    /// the next partition predicts from it, exactly like the decoder.
    fn plan_p8x8(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
    ) -> [[i16; 2]; 4] {
        let mut mvs = [[0i16; 2]; 4];
        for (i, mv) in mvs.iter_mut().enumerate() {
            let mvp = self.p8x8_mvp(mb_x, mb_y, i);
            let predictors: &[[i16; 2]] = if seed == mvp { &[mvp] } else { &[mvp, seed] };
            *mv = self.me.search_block(
                source,
                reference,
                mb_x * 16 + (i % 2) * 8,
                mb_y * 16 + (i / 2) * 8,
                8,
                8,
                predictors,
                self.luma_stride,
                self.pic_width,
                self.pic_height,
            );
            self.set_mv_8x8(mb_x, mb_y, i, *mv);
        }
        mvs
    }

    /// Motion compensation of one `w`x`h` luma partition at 4x4-block offset
    /// `(part_x, part_y)` into `recon`, with the co-located chroma block.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MV.
    #[allow(clippy::too_many_arguments)]
    fn mc_partition(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part_x: usize,
        part_y: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
    ) {
        let (px, py, dx, dy) =
            mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, part_x as u32, part_y as u32);
        let offset = (mb_y * 16 + part_y * 4) * self.luma_stride + mb_x * 16 + part_x * 4;
        mc_luma(
            &mut recon.luma[offset..],
            self.luma_stride,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );

        let (cx, cy, cdx, cdy) =
            mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, part_x as u32, part_y as u32);
        let chroma_offset = (mb_y * 8 + part_y * 2) * self.chroma_stride + mb_x * 8 + part_x * 2;
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            mc_chroma(
                &mut dst[chroma_offset..],
                self.chroma_stride,
                src,
                self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                w / 2,
                h / 2,
                self.pic_width / 2,
                self.pic_height / 2,
            );
        }
    }

    /// Codes one P_8x8 macroblock: four 8x8 partitions with their own MVs,
    /// `sub_mb_type` syntax, per-partition MVDs and the shared residual.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MVs.
    #[allow(clippy::too_many_arguments)]
    fn write_p8x8(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mvs: &[[i16; 2]; 4],
    ) -> u64 {
        // Prediction for all four partitions.
        for (i, &mv) in mvs.iter().enumerate() {
            self.mc_partition(
                recon,
                reference,
                mb_x,
                mb_y,
                (i % 2) * 2,
                (i / 2) * 2,
                8,
                8,
                mv,
            );
        }

        // Syntax: mb_type, four sub_mb_type values (all 8x8), then one MVD
        // per partition. There is no ref_idx field: the PPS default of one
        // active reference makes it implicit.
        bw.put_ue(MB_TYPE_P_8X8);
        for _ in 0..4 {
            bw.put_ue(0); // sub_mb_type: P_L0_8x8
        }
        for (i, &mv) in mvs.iter().enumerate() {
            let mvp = self.p8x8_mvp(mb_x, mb_y, i);
            bw.put_se(i32::from(mv[0]) - i32::from(mvp[0]));
            bw.put_se(i32::from(mv[1]) - i32::from(mvp[1]));
            self.set_mv_8x8(mb_x, mb_y, i, mv);
        }

        self.write_inter_residual(bw, source, recon, mb_x, mb_y)
    }

    /// Codes the luma and chroma residual of an inter macroblock whose
    /// prediction is already in `recon`, writes the coded block pattern and
    /// the QP delta, and returns the squared reconstruction error.
    fn write_inter_residual(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        let x = mb_x * 16;
        let y = mb_y * 16;
        let stride = self.luma_stride;
        let dequant_luma = &self.dequant.coeffs[0][self.qp as usize];

        // Luma: transform, quantize and reconstruct all sixteen blocks. Unlike
        // I_16x16 there is no separate DC Hadamard; every coefficient,
        // including DC, is coded in its block.
        let mut levels = [[0i32; 16]; 16];
        let mut has_coeff = [false; 16];
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let idx = (y + by * 4 + j) * stride + x + bx * 4 + i;
                        residual[j * 4 + i] =
                            i32::from(source.luma[idx]) - i32::from(recon.luma[idx]);
                    }
                }
                let coeffs = forward_4x4(&residual);
                let mut block_levels = [0i32; 16];
                for k in 0..16 {
                    let raster = ZIGZAG_SCAN_4X4[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant_luma[raster], raster);
                    block_levels[k] = level;
                    has_coeff[blk] |= level != 0;
                }
                levels[blk] = block_levels;
                if has_coeff[blk] {
                    let mut coeffs = [0i16; 16];
                    for k in 0..16 {
                        coeffs[ZIGZAG_SCAN_4X4[k] as usize] = block_levels[k] as i16;
                    }
                    dequant::dequant_4x4(&mut coeffs, dequant_luma);
                    let offset = (y + by * 4) * stride + x + bx * 4;
                    idct::idct4x4_add(&mut recon.luma[offset..], stride, &mut coeffs);
                }
            }
        }
        let mut luma_cbp = 0u32;
        for (blk, &has) in has_coeff.iter().enumerate() {
            if has {
                let group = ((blk / 4) / 2) * 2 + (blk % 4) / 2;
                luma_cbp |= 1 << group;
            }
        }

        // Chroma residual and reconstruction; the prediction is in recon.
        let chroma = self.code_chroma(source, recon, mb_x, mb_y);

        let cbp = luma_cbp | (chroma.cbp << 4);
        write_cbp_inter(bw, cbp);
        if cbp != 0 {
            bw.put_se(i32::from(self.qp) - self.last_qp);
            self.last_qp = i32::from(self.qp);
        }

        // Luma residual blocks in H.264 block scan order.
        for scan_idx in 0..16 {
            let raster = SCAN_TO_RASTER[scan_idx];
            let bx = raster % 4;
            let by = raster / 4;
            let group = (by / 2) * 2 + bx / 2;
            let nc = self.nc_luma(mb_x * 4 + bx, mb_y * 4 + by);
            let nz = if luma_cbp & (1 << group) != 0 {
                write_residual_block(bw, &levels[raster], 16, nc)
            } else {
                0
            };
            self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
        }

        self.write_chroma(bw, mb_x, mb_y, &chroma);

        self.mb_ssd(source, recon, mb_x, mb_y)
    }
}

/// Copies the 16x16 luma and 8x8 chroma samples of one macroblock from
/// `source` to `recon`.
fn copy_mb(
    source: &PaddedPlanes,
    recon: &mut PaddedPlanes,
    mb_x: usize,
    mb_y: usize,
    luma_stride: usize,
    chroma_stride: usize,
) {
    let x = mb_x * 16;
    let y = mb_y * 16;
    for j in 0..16 {
        let row = (y + j) * luma_stride + x;
        recon.luma[row..row + 16].copy_from_slice(&source.luma[row..row + 16]);
    }
    let cx = mb_x * 8;
    let cy = mb_y * 8;
    for j in 0..8 {
        let row = (cy + j) * chroma_stride + cx;
        recon.cb[row..row + 8].copy_from_slice(&source.cb[row..row + 8]);
        recon.cr[row..row + 8].copy_from_slice(&source.cr[row..row + 8]);
    }
}
