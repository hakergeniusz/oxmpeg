//! Coefficient scan analysis and CABAC residual coding (H.265 7.3.8.11, 9.3).
//!
//! [`analyse`] mirrors the decoder's derivation of `last_x`/`last_y`,
//! `num_coeff`, `max_xy` and `col_limit` from a quantised block; the encoder
//! needs the same values because the decoder's inverse transform selects the
//! DC-only path from `max_xy` and limits its columns from `col_limit`.
//!
//! [`encode_residual`] is the bin-for-bin mirror of
//! `oxmpeg-codec-hevc-cabac`'s `decode_residual_coefficients`: the same
//! context indices, the same scan order and the same Rice adaptation, so a
//! decoder walking the stream makes exactly the decisions the encoder made.

use oxmpeg_codec_hevc_cabac::ScanType;
use oxmpeg_codec_hevc_cabac::tables::{
    CTX_IDX_MAP, DIAG_SCAN2X2_X, DIAG_SCAN2X2_Y, DIAG_SCAN4X4_X, DIAG_SCAN4X4_Y, DIAG_SCAN8X8_X,
    DIAG_SCAN8X8_Y, HORIZ_SCAN2X2_X, HORIZ_SCAN2X2_Y, HORIZ_SCAN4X4_X, HORIZ_SCAN4X4_Y, SCAN_1X1,
    ctx,
};

use crate::bitwriter::BitWriter;
use crate::cabac::CabacEncoder;

/// Information about a quantised block that both the residual coder and the
/// reconstruction path need (mirrors the decoder's `ResidualInfo`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidualInfo {
    pub last_x: i32,
    pub last_y: i32,
    pub max_xy: i32,
    pub col_limit: i32,
    pub num_coeff: i32,
}

/// Per-block scan geometry: coefficient-group scan plus the 4x4 in-group scan.
struct ScanTables {
    cg_x: &'static [u8],
    cg_y: &'static [u8],
    off_x: &'static [u8],
    off_y: &'static [u8],
}

fn scan_tables(log2_size: u32, scan: ScanType) -> ScanTables {
    match scan {
        ScanType::Diag => match log2_size {
            2 => ScanTables {
                cg_x: &SCAN_1X1,
                cg_y: &SCAN_1X1,
                off_x: &DIAG_SCAN4X4_X,
                off_y: &DIAG_SCAN4X4_Y,
            },
            3 => ScanTables {
                cg_x: &DIAG_SCAN2X2_X,
                cg_y: &DIAG_SCAN2X2_Y,
                off_x: &DIAG_SCAN4X4_X,
                off_y: &DIAG_SCAN4X4_Y,
            },
            4 => ScanTables {
                cg_x: &DIAG_SCAN4X4_X,
                cg_y: &DIAG_SCAN4X4_Y,
                off_x: &DIAG_SCAN4X4_X,
                off_y: &DIAG_SCAN4X4_Y,
            },
            _ => ScanTables {
                cg_x: &DIAG_SCAN8X8_X,
                cg_y: &DIAG_SCAN8X8_Y,
                off_x: &DIAG_SCAN4X4_X,
                off_y: &DIAG_SCAN4X4_Y,
            },
        },
        // Horizontal and vertical scans only occur for intra TUs of at most
        // 8x8 (the decoder selects them when log2_trafo_size < 4). Both the
        // coefficient-group and the in-group scans follow the same direction
        // (cabac.c: HORIZ_SCAN2X2/4X4 for horizontal, swapped for vertical).
        ScanType::Horiz => ScanTables {
            cg_x: &HORIZ_SCAN2X2_X,
            cg_y: &HORIZ_SCAN2X2_Y,
            off_x: &HORIZ_SCAN4X4_X,
            off_y: &HORIZ_SCAN4X4_Y,
        },
        ScanType::Vert => ScanTables {
            cg_x: &HORIZ_SCAN2X2_Y,
            cg_y: &HORIZ_SCAN2X2_X,
            off_x: &HORIZ_SCAN4X4_Y,
            off_y: &HORIZ_SCAN4X4_X,
        },
    }
}

/// Raster `(x, y)` of global scan position `pos` for a diagonal scan.
fn scan_position(tables: &ScanTables, pos: usize) -> (usize, usize) {
    let cg = pos >> 4;
    let n = pos & 15;
    (
        (tables.cg_x[cg] as usize) << 2 | tables.off_x[n] as usize,
        (tables.cg_y[cg] as usize) << 2 | tables.off_y[n] as usize,
    )
}

/// Derive `last_x`, `last_y`, `num_coeff`, `max_xy` and `col_limit` from a
/// quantised block in raster order, exactly as the decoder does from the
/// parsed syntax. Returns `None` for an all-zero block.
pub fn analyse(coeffs: &[i32], log2_size: u32, scan: ScanType) -> Option<ResidualInfo> {
    let size = 1usize << log2_size;
    let tables = scan_tables(log2_size, scan);
    let mut last = None;
    for pos in (0..size * size).rev() {
        let (x, y) = scan_position(&tables, pos);
        if coeffs[y * size + x] != 0 {
            last = Some((pos, x as i32, y as i32));
            break;
        }
    }
    let (pos, last_x, last_y) = last?;

    let max_xy = last_x.max(last_y);
    let mut col_limit = last_x + last_y + 4;
    if max_xy < 4 {
        col_limit = col_limit.min(4);
    } else if max_xy < 8 {
        col_limit = col_limit.min(8);
    } else if max_xy < 12 {
        col_limit = col_limit.min(24);
    }
    Some(ResidualInfo {
        last_x,
        last_y,
        max_xy,
        col_limit,
        num_coeff: pos as i32 + 1,
    })
}

/// Residual-coding parameters of one transform block.
pub struct ResidualParams {
    /// 0 = luma, 1 = Cb, 2 = Cr.
    pub c_idx: usize,
    pub log2_trafo_size: u32,
    pub scan_idx: ScanType,
    /// PPS `transform_skip_enabled_flag`: code the transform_skip_flag bin.
    pub transform_skip_enabled: bool,
    /// PPS `log2_max_transform_skip_block_size`.
    pub log2_max_transform_skip_block_size: u32,
    /// The chosen `transform_skip_flag` value (ignored when disabled).
    pub transform_skip: bool,
}

/// Prefix and suffix of one `last_significant_coeff_x/y` value.
///
/// Values above 3 use the exponentially growing prefix code; the suffix
/// holds the low bits. The syntax order is x prefix, y prefix, x suffix,
/// y suffix (H.265 7.3.8.11), so the caller codes the two axes separately.
fn last_sig_code(value: i32) -> (u32, u32, u32) {
    if value <= 3 {
        return (value as u32, 0, 0);
    }
    let mut p = 4u32;
    loop {
        let width = 1u32 << ((p >> 1) - 1);
        let base = width * (2 + (p & 1));
        if (value as u32) >= base && (value as u32) < base + width {
            return (p, value as u32 - base, (p >> 1) - 1);
        }
        p += 1;
    }
}

/// Encode the prefix bins of one axis.
fn encode_last_sig_prefix(
    out: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctx: &mut [u8],
    c_idx: usize,
    log2_size: u32,
    value: i32,
    x_axis: bool,
) -> (u32, u32) {
    let max = (log2_size << 1) - 1;
    let (ctx_offset, ctx_shift) = if c_idx == 0 {
        (
            3 * (log2_size - 2) + ((log2_size - 1) >> 2),
            (log2_size + 1) >> 2,
        )
    } else {
        (15, log2_size - 2)
    };
    let ctx_base = if x_axis {
        ctx::LAST_SIGNIFICANT_COEFF_X_PREFIX_OFFSET
    } else {
        ctx::LAST_SIGNIFICANT_COEFF_Y_PREFIX_OFFSET
    };
    let (prefix, suffix, suffix_len) = last_sig_code(value);
    for k in 0..prefix {
        let idx = ctx_base + ((k >> ctx_shift) + ctx_offset) as usize;
        cabac.encode_bin(out, &mut ctx[idx], true);
    }
    if prefix < max {
        let idx = ctx_base + ((prefix >> ctx_shift) + ctx_offset) as usize;
        cabac.encode_bin(out, &mut ctx[idx], false);
    }
    (suffix, suffix_len)
}

/// Encode `coeff_abs_level_remaining` (Rice code with escape, H.265 9.3.4.3.3).
fn encode_abs_level_remaining(
    out: &mut BitWriter,
    cabac: &mut CabacEncoder,
    value: u32,
    rice_param: usize,
) {
    let prefix = value >> rice_param;
    if prefix < 3 {
        for _ in 0..prefix {
            cabac.encode_bypass(out, true);
        }
        cabac.encode_bypass(out, false);
        if rice_param > 0 {
            cabac.encode_bypass_bits(out, value & ((1 << rice_param) - 1), rice_param as u32);
        }
        return;
    }
    let mut p3 = 0u32;
    let base = loop {
        let base = ((1u32 << p3) + 2) << rice_param;
        let width = 1u32 << (p3 + rice_param as u32);
        if value >= base && value < base + width {
            break base;
        }
        p3 += 1;
    };
    for _ in 0..3 + p3 {
        cabac.encode_bypass(out, true);
    }
    cabac.encode_bypass(out, false);
    cabac.encode_bypass_bits(out, value - base, p3 + rice_param as u32);
}

/// Encode one transform block's residual syntax.
///
/// `coeffs` holds signed quantised levels in raster order and `info` must be
/// the [`analyse`] result for them.
pub fn encode_residual(
    out: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctx: &mut [u8],
    coeffs: &[i32],
    params: &ResidualParams,
    info: &ResidualInfo,
) {
    let c_idx = params.c_idx;
    let log2_size = params.log2_trafo_size;
    let size = 1usize << log2_size;
    let tables = scan_tables(log2_size, params.scan_idx);

    // transform_skip_flag (H.265 7.3.8.11): one context-coded bin for blocks
    // up to the PPS maximum size, before the last-position prefixes.
    if params.transform_skip_enabled && log2_size <= params.log2_max_transform_skip_block_size {
        cabac.encode_bin(
            out,
            &mut ctx[ctx::TRANSFORM_SKIP_FLAG_OFFSET + usize::from(c_idx != 0)],
            params.transform_skip,
        );
    }

    // Levels in scan order (sign kept for the sign bins).
    let mut levels = vec![0i32; size * size];
    for (pos, level) in levels.iter_mut().enumerate() {
        let (x, y) = scan_position(&tables, pos);
        *level = coeffs[y * size + x];
    }

    // The decoder decodes the x/y prefixes in scan coordinates and swaps
    // them back for the vertical scan (hevcdec.c get_last_position), so the
    // encoder signals them pre-swapped.
    let (code_x, code_y) = match params.scan_idx {
        ScanType::Vert => (info.last_y, info.last_x),
        _ => (info.last_x, info.last_y),
    };
    let (suffix_x, len_x) = encode_last_sig_prefix(out, cabac, ctx, c_idx, log2_size, code_x, true);
    let (suffix_y, len_y) =
        encode_last_sig_prefix(out, cabac, ctx, c_idx, log2_size, code_y, false);
    if len_x > 0 {
        cabac.encode_bypass_bits(out, suffix_x, len_x);
    }
    if len_y > 0 {
        cabac.encode_bypass_bits(out, suffix_y, len_y);
    }

    let num_last_subset = (info.num_coeff - 1) >> 4;
    let x_cg_limit = (1usize << (log2_size - 2)).saturating_sub(1);
    let y_cg_limit = x_cg_limit;

    // significant_coeff_group_flag exactly as the decoder reconstructs it:
    // the last group and group (0, 0) are implicitly significant.
    let mut sig_group = [[0u8; 8]; 8];
    for cg in 0..=num_last_subset as usize {
        let x_cg = tables.cg_x[cg] as usize;
        let y_cg = tables.cg_y[cg] as usize;
        let has_nz = (0..16).any(|n| levels[(cg << 4) + n] != 0);
        sig_group[x_cg][y_cg] =
            u8::from(has_nz || cg as i32 == num_last_subset || (x_cg == 0 && y_cg == 0));
    }
    // Groups beyond the last one are never coded and stay zero, matching the
    // decoder's untouched flag array.
    let flag = |arr: &[[u8; 8]; 8], x: usize, y: usize| arr[x][y];

    let mut greater1_ctx = 1i32;
    for cg in (0..=num_last_subset as usize).rev() {
        let offset = cg << 4;
        let x_cg = tables.cg_x[cg] as usize;
        let y_cg = tables.cg_y[cg] as usize;
        let mut implicit_non_zero = false;

        if (cg as i32) < num_last_subset && cg > 0 {
            let mut ctx_cg = 0i32;
            if x_cg < x_cg_limit {
                ctx_cg += i32::from(flag(&sig_group, x_cg + 1, y_cg));
            }
            if y_cg < y_cg_limit {
                ctx_cg += i32::from(flag(&sig_group, x_cg, y_cg + 1));
            }
            let inc = ctx_cg.min(1) as usize + usize::from(c_idx > 0) * 2;
            cabac.encode_bin(
                out,
                &mut ctx[ctx::SIGNIFICANT_COEFF_GROUP_FLAG_OFFSET + inc],
                flag(&sig_group, x_cg, y_cg) != 0,
            );
            implicit_non_zero = true;
        }

        let last_scan_pos = info.num_coeff - offset as i32 - 1;
        let mut sig_idx = [0u8; 16];
        let mut nb_sig = 0usize;
        let n_end = if cg as i32 == num_last_subset {
            sig_idx[0] = last_scan_pos as u8;
            nb_sig = 1;
            last_scan_pos - 1
        } else {
            15
        };

        let mut prev_sig = 0usize;
        if x_cg < x_cg_limit {
            prev_sig += flag(&sig_group, x_cg + 1, y_cg) as usize;
        }
        if y_cg < y_cg_limit {
            prev_sig += (flag(&sig_group, x_cg, y_cg + 1) as usize) << 1;
        }

        if flag(&sig_group, x_cg, y_cg) != 0 && n_end >= 0 {
            let mut scf_offset = if c_idx == 0 { 0 } else { 27 };
            let map_base;
            if log2_size == 2 {
                map_base = 0;
            } else {
                map_base = (prev_sig + 1) << 4;
                if c_idx == 0 {
                    if x_cg > 0 || y_cg > 0 {
                        scf_offset += 3;
                    }
                    if log2_size == 3 {
                        // FFmpeg: 8x8 luma uses 15 for the non-diagonal
                        // scans, 9 for the diagonal one.
                        scf_offset += if params.scan_idx == ScanType::Diag {
                            9
                        } else {
                            15
                        };
                    } else {
                        scf_offset += 21;
                    }
                } else if log2_size == 3 {
                    scf_offset += 9;
                } else {
                    scf_offset += 12;
                }
            }
            let map = &CTX_IDX_MAP[params.scan_idx as usize];

            let nb0 = nb_sig;
            let mut n = n_end;
            while n > 0 {
                let bin = levels[offset + n as usize] != 0;
                cabac.encode_bin(
                    out,
                    &mut ctx[ctx::SIGNIFICANT_COEFF_FLAG_OFFSET
                        + map[map_base + n as usize] as usize
                        + scf_offset],
                    bin,
                );
                if bin {
                    sig_idx[nb_sig] = n as u8;
                    nb_sig += 1;
                }
                n -= 1;
            }
            if nb_sig != nb0 {
                implicit_non_zero = false;
            }
            if !implicit_non_zero {
                let off0 = if cg == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                let bin = levels[offset] != 0;
                cabac.encode_bin(
                    out,
                    &mut ctx[ctx::SIGNIFICANT_COEFF_FLAG_OFFSET + off0],
                    bin,
                );
                if bin {
                    sig_idx[nb_sig] = 0;
                    nb_sig += 1;
                }
            } else {
                sig_idx[nb_sig] = 0;
                nb_sig += 1;
            }
        }

        if nb_sig == 0 {
            continue;
        }

        // ---- level coding ----
        let mut rice_param = 0usize;
        let mut greater1_flag = [0u8; 8];
        let mut gt1_mask = 0u32;
        let mut ctx_set = if cg > 0 && c_idx == 0 { 2usize } else { 0 };
        if cg as i32 != num_last_subset && greater1_ctx == 0 {
            ctx_set += 1;
        }
        greater1_ctx = 1;

        for m in 0..nb_sig.min(8) {
            let abs = levels[offset + sig_idx[m] as usize].abs();
            let bin = abs >= 2;
            let inc = (ctx_set << 2) + greater1_ctx as usize;
            cabac.encode_bin(
                out,
                &mut ctx
                    [ctx::COEFF_ABS_LEVEL_GREATER1_FLAG_OFFSET + inc + usize::from(c_idx > 0) * 16],
                bin,
            );
            greater1_flag[m] = u8::from(bin);
            gt1_mask |= u32::from(bin) << m;
            // FFmpeg compares unsigned: (greater1_ctx - 1U < 2), so 0 does not bump.
            let bump = i32::from((greater1_ctx as u32).wrapping_sub(1) < 2);
            greater1_ctx = (greater1_ctx + bump) & (bin as i32 - 1);
        }
        let first_greater1 = if gt1_mask != 0 {
            gt1_mask.trailing_zeros() as i32
        } else {
            -1
        };
        if first_greater1 >= 0 {
            let m = first_greater1 as usize;
            let abs = levels[offset + sig_idx[m] as usize].abs();
            let bin = abs >= 3;
            cabac.encode_bin(
                out,
                &mut ctx[ctx::COEFF_ABS_LEVEL_GREATER2_FLAG_OFFSET
                    + ctx_set
                    + usize::from(c_idx > 0) * 4],
                bin,
            );
            greater1_flag[m] += u8::from(bin);
        }

        // coeff_sign_flag: one bypass bin per significant coefficient. Sign
        // data hiding is disabled in this encoder's PPS.
        for m in 0..nb_sig {
            cabac.encode_bypass(out, levels[offset + sig_idx[m] as usize] < 0);
        }

        for m in 0..nb_sig {
            let abs = levels[offset + sig_idx[m] as usize].abs();
            let mut level;
            if m < 8 {
                level = 1 + i32::from(greater1_flag[m]);
                let threshold = if m as i32 == first_greater1 { 3 } else { 2 };
                if level == threshold {
                    let remaining = abs - level;
                    encode_abs_level_remaining(out, cabac, remaining as u32, rice_param);
                    level += remaining;
                    if level > 3 << rice_param {
                        rice_param = (rice_param + 1).min(4);
                    }
                }
            } else {
                let remaining = abs - 1;
                encode_abs_level_remaining(out, cabac, remaining as u32, rice_param);
                level = 1 + remaining;
                if level > 3 << rice_param {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_hevc::coefficients::decode_coefficients;
    use oxmpeg_codec_hevc_cabac::{Cabac, HEVC_CONTEXTS, INIT_VALUES, ResidualParams as DecParams};

    fn init_ctx(qp: i32) -> [u8; HEVC_CONTEXTS] {
        let mut ctx = [0u8; HEVC_CONTEXTS];
        for (i, &v) in INIT_VALUES[0].iter().enumerate() {
            ctx[i] = crate::cabac::init_context(v, qp);
        }
        ctx
    }

    fn dec_params(c_idx: usize, log2: u32, scan: ScanType) -> DecParams {
        DecParams {
            c_idx,
            log2_trafo_size: log2,
            scan_idx: scan,
            transform_skip_enabled: false,
            log2_max_transform_skip_block_size: 0,
            cu_transquant_bypass: false,
            is_intra: true,
            transform_skip_context_enabled: false,
            sign_data_hiding_enabled: false,
            persistent_rice_adaptation_enabled: false,
            implicit_rdpcm_active: false,
            explicit_rdpcm_enabled: false,
        }
    }

    /// Encode a block with the residual coder, decode it with the decoder's
    /// own residual parser and compare every coefficient.
    fn roundtrip(coeffs: &[i32], c_idx: usize, log2: u32, qp: i32) {
        roundtrip_scan(coeffs, c_idx, log2, qp, ScanType::Diag);
    }

    fn roundtrip_scan(coeffs: &[i32], c_idx: usize, log2: u32, qp: i32, scan: ScanType) {
        let info = analyse(coeffs, log2, scan).unwrap();
        let mut out = BitWriter::default();
        let mut cabac = CabacEncoder::new();
        let mut ctx = init_ctx(qp);
        encode_residual(
            &mut out,
            &mut cabac,
            &mut ctx,
            coeffs,
            &ResidualParams {
                c_idx,
                log2_trafo_size: log2,
                scan_idx: scan,
                transform_skip_enabled: false,
                log2_max_transform_skip_block_size: 0,
                transform_skip: false,
            },
            &info,
        );
        cabac.encode_terminate(&mut out, true);
        out.byte_align_zero();
        let bytes = out.into_bytes();

        let mut dec = Cabac::new(&bytes).unwrap();
        dec.init_state(0, qp);
        let mut decoded = vec![0i32; coeffs.len()];
        // Validate against the decoder's active coefficient parser.
        let dinfo =
            decode_coefficients(&mut dec, &dec_params(c_idx, log2, scan), &mut decoded).unwrap();
        assert_eq!(
            dinfo.num_coeff, info.num_coeff,
            "num_coeff scan {scan:?} c_idx {c_idx} log2 {log2} last ({},{})",
            info.last_x, info.last_y
        );
        assert_eq!(
            (dinfo.last_x, dinfo.last_y),
            (info.last_x, info.last_y),
            "last position"
        );
        assert_eq!(dinfo.max_xy, info.max_xy);
        assert_eq!(dinfo.col_limit, info.col_limit);
        assert_eq!(decoded, coeffs, "c_idx {c_idx} log2 {log2} scan {scan:?}");
    }

    #[test]
    fn small_dense_block_roundtrips() {
        let mut coeffs = vec![0i32; 16];
        for (i, c) in coeffs.iter_mut().enumerate() {
            *c = (i as i32 * 7 % 11) - 5;
        }
        roundtrip(&coeffs, 0, 2, 26);
    }

    #[test]
    fn luma_16x16_sparse_and_large_levels_roundtrip() {
        let mut coeffs = vec![0i32; 256];
        coeffs[0] = 2000;
        coeffs[1] = -3;
        coeffs[16] = 1;
        coeffs[3 * 16 + 5] = -700;
        coeffs[255] = 9;
        coeffs[100] = 2;
        roundtrip(&coeffs, 0, 4, 26);
        roundtrip(&coeffs, 0, 4, 40);
    }

    #[test]
    fn chroma_8x8_roundtrips() {
        let mut coeffs = vec![0i32; 64];
        coeffs[0] = -50;
        coeffs[7] = 3;
        coeffs[63] = 1;
        coeffs[27] = 12;
        roundtrip(&coeffs, 1, 3, 26);
        roundtrip(&coeffs, 2, 3, 33);
    }

    /// Horizontal and vertical scans (intra TUs with angular modes) must code
    /// exactly the bins the decoder parses back.
    #[test]
    fn non_diagonal_scans_roundtrip() {
        let mut luma4 = vec![0i32; 16];
        luma4[0] = 12;
        luma4[3] = -2;
        luma4[7] = 1;
        luma4[12] = 4;
        let mut luma8 = vec![0i32; 64];
        luma8[0] = -30;
        luma8[9] = 5;
        luma8[8 * 6 + 6] = 2;
        luma8[63] = -1;
        let mut chroma4 = vec![0i32; 16];
        chroma4[0] = 7;
        chroma4[15] = -3;
        chroma4[5] = 1;
        for scan in [ScanType::Horiz, ScanType::Vert] {
            for qp in [22, 34] {
                roundtrip_scan(&luma4, 0, 2, qp, scan);
                roundtrip_scan(&luma8, 0, 3, qp, scan);
                roundtrip_scan(&chroma4, 1, 2, qp, scan);
                roundtrip_scan(&chroma4, 2, 2, qp, scan);
            }
        }
    }

    /// A block coded with transform_skip_flag = 1 must decode back to the
    /// same levels, with the flag parsed from its own context.
    #[test]
    fn transform_skip_roundtrips_through_decoder() {
        let coeffs: Vec<i32> = (0..16)
            .map(|i| if i % 5 == 0 { 0 } else { (i * 13) % 37 - 18 })
            .collect();
        let info = analyse(&coeffs, 2, ScanType::Diag).unwrap();
        let mut out = BitWriter::default();
        let mut cabac = CabacEncoder::new();
        let mut ctx = init_ctx(26);
        encode_residual(
            &mut out,
            &mut cabac,
            &mut ctx,
            &coeffs,
            &ResidualParams {
                c_idx: 0,
                log2_trafo_size: 2,
                scan_idx: ScanType::Diag,
                transform_skip_enabled: true,
                log2_max_transform_skip_block_size: 2,
                transform_skip: true,
            },
            &info,
        );
        cabac.encode_terminate(&mut out, true);
        out.byte_align_zero();
        let bytes = out.into_bytes();

        let mut dec = Cabac::new(&bytes).unwrap();
        dec.init_state(0, 26);
        let mut decoded = vec![0i32; 16];
        let mut params = dec_params(0, 2, ScanType::Diag);
        params.transform_skip_enabled = true;
        params.log2_max_transform_skip_block_size = 2;
        let dinfo = decode_coefficients(&mut dec, &params, &mut decoded).unwrap();
        assert_eq!(dinfo.transform_skip_flag, 1, "transform_skip_flag");
        assert_eq!(decoded, coeffs);
    }

    /// Decode one 4x4 luma transform-skip block through the decoder's
    /// `decode_residual` and return the reconstructed 4x4 samples
    /// (prediction 128, QP 26).
    fn decode_tskip(levels: &[i32; 16], rotation: bool, is_intra: bool) -> [u16; 16] {
        use oxmpeg_codec_hevc::picture::Picture;
        use oxmpeg_codec_hevc::residual::{ResidualCtx, decode_residual};
        use oxmpeg_codec_hevc_ps::{parse_pps, parse_sps};

        let info = analyse(levels, 2, ScanType::Diag).unwrap();
        let mut out = BitWriter::default();
        let mut cabac = CabacEncoder::new();
        let mut ctx = init_ctx(26);
        encode_residual(
            &mut out,
            &mut cabac,
            &mut ctx,
            levels,
            &ResidualParams {
                c_idx: 0,
                log2_trafo_size: 2,
                scan_idx: ScanType::Diag,
                transform_skip_enabled: true,
                log2_max_transform_skip_block_size: 2,
                transform_skip: true,
            },
            &info,
        );
        cabac.encode_terminate(&mut out, true);
        out.byte_align_zero();
        let bytes = out.into_bytes();

        // Real parameter sets: the SPS carries the rotation flag through its
        // range extension, the PPS enables transform skip.
        let mut params = crate::params::EncoderParams::new(64, 48).unwrap();
        params.transform_skip = true;
        params.transform_skip_rotation = rotation;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        let mut pic = Picture::new(0, 64, 48, 8, 1, 1, 1, 1, 1, 1, 1, 1);
        for y in 0..4 {
            for x in 0..4 {
                pic.set_sample(0, x, y, 128);
            }
        }
        let rctx = ResidualCtx {
            sps: &sps,
            pps: &pps,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            cu_qp_offset_cb: 0,
            cu_qp_offset_cr: 0,
            cu_transquant_bypass: false,
            qp_y: 26,
            is_intra,
            intra_pred_mode: 1,
            intra_pred_mode_c: 1,
        };
        let mut dec = Cabac::new(&bytes).unwrap();
        dec.init_state(0, 26);
        let mut coeffs = vec![0i32; 16];
        decode_residual(
            &mut dec,
            &rctx,
            &mut pic,
            0,
            0,
            2,
            ScanType::Diag,
            0,
            &mut coeffs,
            None,
            None,
        )
        .unwrap();
        // The buffer holds the first dequantisation stage of the parsed
        // levels (residual.rs dequantises `coeffs` in place).
        assert_eq!(coeffs.as_slice(), tskip_dequant_reference(levels));
        let mut samples = [0u16; 16];
        for y in 0..4 {
            for x in 0..4 {
                samples[y * 4 + x] = pic.sample(0, x, y);
            }
        }
        samples
    }

    /// First dequantisation stage of a transform-skip block: H.265 8.6.3 with
    /// a flat scaling list, 8-bit, 4x4, QP 26.
    fn tskip_dequant_reference(levels: &[i32; 16]) -> [i32; 16] {
        // levelScale[26 % 6] << (26 / 6) = 51 << 4.
        const SCALE: i64 = 51 << 4;
        let mut c = [0i32; 16];
        for (ci, &level) in c.iter_mut().zip(levels.iter()) {
            // (level * scale * 16 + 16) >> (bit_depth + log2 - 5).
            *ci = ((i64::from(level) * SCALE * 16 + 16) >> 5) as i32;
        }
        c
    }

    /// Hand-computed reference for [`decode_tskip`]: the first dequantisation
    /// stage, the transform-skip rotation and the transform-skip `dequant`
    /// shift, added to the prediction.
    fn tskip_reference(levels: &[i32; 16], pred: u16, rotate: bool) -> [u16; 16] {
        let mut c = tskip_dequant_reference(levels);
        if rotate {
            for i in 0..8 {
                c.swap(i, 15 - i);
            }
        }
        let mut out = [0u16; 16];
        for (o, &v) in out.iter_mut().zip(c.iter()) {
            // Transform-skip dequant shift: (c + 16) >> (15 - bit_depth - log2).
            let r = (v + 16) >> 5;
            *o = (i32::from(pred) + r).clamp(0, 255) as u16;
        }
        out
    }

    /// The transform-skip rotation (`transform_skip_rotation_enabled_flag`):
    /// an intra 4x4 block swaps coefficient `i` with `15 - i` for `i < 8`
    /// before the transform-skip `dequant` shift, exactly like FFmpeg's
    /// `ff_hevc_hls_residual_coding` (cabac.c). Inter blocks and streams
    /// without the flag keep the unrotated order.
    #[test]
    fn transform_skip_rotation_matches_hand_computed_reference() {
        // Asymmetric, so the 90-degree swap is observable.
        let levels: [i32; 16] = [6, -3, 0, 2, 0, 0, 5, 0, -2, 0, 0, 0, 7, 0, 0, -4];
        let rotated = decode_tskip(&levels, true, true);
        let unrotated = decode_tskip(&levels, false, true);
        let inter = decode_tskip(&levels, true, false);

        assert_eq!(rotated, tskip_reference(&levels, 128, true));
        assert_eq!(unrotated, tskip_reference(&levels, 128, false));
        assert_eq!(
            inter, unrotated,
            "the rotation applies to intra blocks only"
        );
        assert_ne!(rotated, unrotated, "the block must exercise the rotation");
    }

    #[test]
    fn single_dc_coefficient_roundtrips() {
        let mut coeffs = vec![0i32; 256];
        coeffs[0] = 1234;
        roundtrip(&coeffs, 0, 4, 26);
    }

    #[test]
    fn analysis_finds_last_coefficient() {
        let mut coeffs = vec![0i32; 64];
        coeffs[0] = 5;
        coeffs[9] = -1;
        let info = analyse(&coeffs, 3, ScanType::Diag).unwrap();
        let tables = scan_tables(3, ScanType::Diag);
        let last_pos = (0..64)
            .rev()
            .find(|&p| {
                let (x, y) = scan_position(&tables, p);
                coeffs[y * 8 + x] != 0
            })
            .unwrap();
        let (x, y) = scan_position(&tables, last_pos);
        assert_eq!((info.last_x, info.last_y), (x as i32, y as i32));
        assert_eq!(info.num_coeff, last_pos as i32 + 1);
    }
}
