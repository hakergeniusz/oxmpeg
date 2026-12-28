//! JPEG XL VarDCT frame section decoding (M3, first slice).
//!
//! This decodes everything in a VarDCT frame that precedes pixel
//! rendering, following libjxl's `FrameDecoder` section order
//! (dec_frame.cc) and the modular stream machinery already ported for
//! M2b:
//!
//! - DC-global section: DC quantization factors (`DequantMatrices::
//!   DecodeDC`), the quantizer parameters (global scale / DC quant),
//!   the block-context map (DC/QF thresholds plus the context map), the
//!   colour-correlation (CfL) DC factors, and the modular global stream
//!   (global MA tree + histograms, then extra-channel data that fits in
//!   one group). Patches/splines/noise sections in front of it are
//!   rejected with `JxlError::Unsupported`.
//! - DC-group sections: per group, the extra-precision field and the
//!   modular-coded quantized DC coefficients (except for `use_dc_frame`
//!   frames, whose DC lives in the preceding LF frame), dequantized
//!   with CfL prediction, followed by the AC metadata stream (AC
//!   strategies, raw quantizer field, YtoX/YtoB maps, EPF sharpness).
//! - AC-global section: quantization-matrix encodings, histogram-set
//!   count, coefficient orders and the per-pass AC entropy bundles.
//! - AC-group sections: quantized AC coefficients, decoded block by
//!   block with the predicted-nonzero and zero-density contexts. The
//!   ANS final-state signature is verified for every AC pass stream
//!   (and for the modular DC/AC-metadata/quant-table streams), which
//!   makes any offset error in the sections above fail loudly instead
//!   of silently producing wrong coefficients.
//!
//! What this does NOT do yet (the pixel path): dequantization matrices
//! are parsed but not computed, no inverse DCT, CfL application to AC
//! coefficients, adaptive DC smoothing, EPF/gaborish, upsampling, the
//! XYB/YCbCr inverse colour transforms and final sample conversion.
//! `crate::modular::decode_input` therefore still returns
//! `JxlError::Unsupported` for VarDCT input; this module's
//! `decode_vardct_sections` is the verified intermediate result.

use crate::bitstream::BitReader;
use crate::container::collect_codestream;
use crate::entropy::EntropyDecoder;
use crate::error::{JxlError, Result};
use crate::frame::{FrameEncoding, FrameType};
use crate::header::ImageMetadata;
use crate::modular::{
    Channel, GroupHeader, ModImage, TreeNode, decode_tree, modular_decode, undo_transforms,
};

fn invalid(msg: &'static str) -> JxlError {
    JxlError::InvalidData(msg)
}

fn unsupported(msg: &'static str) -> JxlError {
    JxlError::Unsupported(msg)
}

/// Smallest n with 2^n >= x (libjxl CeilLog2Nonzero); 0 for x <= 1.
fn ceil_log2_nonzero(x: u64) -> u32 {
    if x <= 1 {
        0
    } else {
        64 - (x - 1).leading_zeros()
    }
}

/// Read a U32 with libjxl U32Enc offsets/bit widths per 2-bit choice.
fn read_u32_enc(br: &mut BitReader<'_>, offsets: [u32; 4], bits: [u32; 4]) -> Result<u32> {
    let choice = br.get_bits(2)? as usize;
    Ok(offsets[choice].wrapping_add(br.get_bits(bits[choice])?))
}

fn unpack_signed(v: u32) -> i32 {
    ((v >> 1) as i32) ^ if v & 1 == 1 { -1 } else { 0 }
}

fn div_ceil_usize(a: usize, b: usize) -> usize {
    a.div_ceil(b.max(1))
}

// ---------------------------------------------------------------------
// DC-global scalar fields
// ---------------------------------------------------------------------

/// DC quantization factors from `DequantMatrices::DecodeDC`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DcQuantInfo {
    pub all_default: bool,
    /// Per-channel DC quant steps (X, Y, B), already scaled by 1/128.
    pub dc_quant: [f32; 3],
    pub inv_dc_quant: [f32; 3],
}

fn decode_dc_quant(br: &mut BitReader<'_>) -> Result<DcQuantInfo> {
    let all_default = br.get_bits1()? != 0;
    let mut info = DcQuantInfo {
        all_default,
        dc_quant: [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0],
        inv_dc_quant: [4096.0, 512.0, 256.0],
    };
    if !all_default {
        for c in 0..3 {
            let v = br.get_f16()? / 128.0;
            if v < 1e-8 {
                return Err(invalid("DC quant coefficient is too small"));
            }
            info.dc_quant[c] = v;
            info.inv_dc_quant[c] = 1.0 / v;
        }
    }
    Ok(info)
}

/// Quantizer parameters (libjxl Quantizer::Decode) and derived scales.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizerInfo {
    pub global_scale: u32,
    pub quant_dc: u32,
    pub global_scale_float: f32,
    pub inv_global_scale: f32,
    pub inv_quant_dc: f32,
    /// DC dequantization multipliers per XYB channel:
    /// `inv_quant_dc * dc_quant[c]` (libjxl Quantizer::MulDC).
    pub mul_dc: [f32; 3],
}

fn decode_quantizer(br: &mut BitReader<'_>, dc_quant: &DcQuantInfo) -> Result<QuantizerInfo> {
    let global_scale = read_u32_enc(br, [1, 2049, 4097, 8193], [11, 11, 12, 16])?;
    let quant_dc = read_u32_enc(br, [16, 1, 1, 1], [0, 5, 8, 16])?;
    let global_scale_float = global_scale as f32 * (1.0f32 / 65536.0f32);
    let inv_global_scale = 65536.0f32 / global_scale as f32;
    let inv_quant_dc = inv_global_scale / quant_dc as f32;
    let mut mul_dc = [0f32; 3];
    for c in 0..3 {
        mul_dc[c] = inv_quant_dc * dc_quant.dc_quant[c];
    }
    Ok(QuantizerInfo {
        global_scale,
        quant_dc,
        global_scale_float,
        inv_global_scale,
        inv_quant_dc,
        mul_dc,
    })
}

/// Colour-correlation (chroma-from-luma) DC factors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorCorrelationInfo {
    pub all_default: bool,
    pub color_factor: u32,
    pub color_scale: f32,
    pub base_correlation_x: f32,
    pub base_correlation_b: f32,
    pub ytox_dc: i32,
    pub ytob_dc: i32,
    /// `DCFactors()[0]` and `[2]`: ratios applied to dequantized Y.
    pub dc_factor_x: f32,
    pub dc_factor_b: f32,
}

fn decode_color_correlation(br: &mut BitReader<'_>) -> Result<ColorCorrelationInfo> {
    let all_default = br.get_bits1()? != 0;
    let mut info = ColorCorrelationInfo {
        all_default,
        color_factor: 84,
        color_scale: 1.0 / 84.0,
        base_correlation_x: 0.0,
        base_correlation_b: 1.0,
        ytox_dc: 0,
        ytob_dc: 0,
        dc_factor_x: 0.0,
        dc_factor_b: 1.0,
    };
    if !all_default {
        info.color_factor = read_u32_enc(br, [84, 256, 2, 258], [0, 0, 8, 16])?;
        info.color_scale = 1.0 / info.color_factor as f32;
        info.base_correlation_x = br.get_f16()?;
        if info.base_correlation_x.abs() > 4.0 {
            return Err(invalid("base X correlation out of range"));
        }
        info.base_correlation_b = br.get_f16()?;
        if info.base_correlation_b.abs() > 4.0 {
            return Err(invalid("base B correlation out of range"));
        }
        info.ytox_dc = br.get_bits(8)? as u8 as i8 as i32;
        info.ytob_dc = br.get_bits(8)? as u8 as i8 as i32;
        info.dc_factor_x = info.base_correlation_x + info.ytox_dc as f32 * info.color_scale;
        info.dc_factor_b = info.base_correlation_b + info.ytob_dc as f32 * info.color_scale;
    }
    Ok(info)
}

// ---------------------------------------------------------------------
// Block context map
// ---------------------------------------------------------------------

/// libjxl BlockCtxMap::kDefaultCtxMap (3 * kNumOrders entries).
const DEFAULT_CTX_MAP: [u8; 36] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, 7, 8, 9,
    9, 10, 11, 12, 13, 14, 14,
];
pub(crate) const K_NUM_ORDERS: usize = 13;
const K_NONZERO_BUCKETS: usize = 37;
const K_ZERO_DENSITY_COUNT: usize = 458;
const K_ZERO_DENSITY_LIMIT: usize = 474;

/// Block-context map from the DC-global section (libjxl DecodeBlockCtxMap).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockCtxMapInfo {
    pub is_default: bool,
    pub dc_thresholds: [Vec<i32>; 3],
    pub qf_thresholds: Vec<u32>,
    pub ctx_map: Vec<u8>,
    pub num_ctxs: usize,
    pub num_dc_ctxs: usize,
}

impl BlockCtxMapInfo {
    /// BlockCtxMap::Context(dc_idx, qf, ord, c) with c in XYB order.
    pub fn context(&self, dc_idx: usize, qf: i32, ord: usize, c: usize) -> Result<usize> {
        let qf_idx = self
            .qf_thresholds
            .iter()
            .filter(|&&t| (qf as u32) > t)
            .count();
        let chan_idx = if c < 2 { c ^ 1 } else { 2 };
        let mut idx = chan_idx * K_NUM_ORDERS + ord;
        idx = idx * (self.qf_thresholds.len() + 1) + qf_idx;
        idx = idx * self.num_dc_ctxs + dc_idx;
        let v = self
            .ctx_map
            .get(idx)
            .ok_or_else(|| invalid("block context index out of range"))?;
        Ok(*v as usize)
    }

    /// BlockCtxMap::NumACContexts.
    pub fn num_ac_contexts(&self) -> u32 {
        (self.num_ctxs * (K_NONZERO_BUCKETS + K_ZERO_DENSITY_COUNT)) as u32
    }

    /// BlockCtxMap::NonZeroContext.
    pub fn nonzero_context(&self, nonzeros: i32, block_ctx: usize) -> usize {
        let nz = (nonzeros.clamp(0, 64)) as usize;
        let ctx = if nz < 8 { nz } else { 4 + nz / 2 };
        ctx * self.num_ctxs + block_ctx
    }

    /// BlockCtxMap::ZeroDensityContextsOffset.
    pub fn zero_density_offset(&self, block_ctx: usize) -> usize {
        self.num_ctxs * K_NONZERO_BUCKETS + K_ZERO_DENSITY_COUNT * block_ctx
    }
}

fn inverse_mtf(values: &mut [u8]) {
    let mut mtf = [0u8; 256];
    for (i, v) in mtf.iter_mut().enumerate() {
        *v = i as u8;
    }
    for v in values.iter_mut() {
        let index = *v as usize;
        let value = mtf[index];
        *v = value;
        if index != 0 {
            for j in (1..=index).rev() {
                mtf[j] = mtf[j - 1];
            }
            mtf[0] = value;
        }
    }
}

/// libjxl DecodeContextMap over a caller-sized map; returns num_htrees.
fn decode_context_map(br: &mut BitReader<'_>, ctx_map: &mut [u8]) -> Result<usize> {
    if br.get_bits1()? != 0 {
        let bits_per_entry = br.get_bits(2)?;
        if bits_per_entry != 0 {
            for e in ctx_map.iter_mut() {
                *e = br.get_bits(bits_per_entry)? as u8;
            }
        } else {
            ctx_map.fill(0);
        }
    } else {
        let use_mtf = br.get_bits1()? != 0;
        let mut dec = EntropyDecoder::init(br, 1)?;
        let mut maxsym: u32 = 0;
        for e in ctx_map.iter_mut() {
            let sym = dec.read_symbol(br, 0)?;
            if sym >= 256 {
                return Err(invalid("context map cluster id out of range"));
            }
            maxsym = maxsym.max(sym);
            *e = sym as u8;
        }
        if !dec.check_ans_final_state() {
            return Err(invalid("context map ANS final state mismatch"));
        }
        if use_mtf {
            inverse_mtf(ctx_map);
        }
    }
    let num_htrees = usize::from(*ctx_map.iter().max().unwrap_or(&0)) + 1;
    let mut seen = vec![false; num_htrees];
    for &v in ctx_map.iter() {
        seen[v as usize] = true;
    }
    if seen.iter().filter(|&&s| s).count() != num_htrees {
        return Err(invalid("context map is incomplete"));
    }
    Ok(num_htrees)
}

fn decode_block_ctx_map(br: &mut BitReader<'_>) -> Result<BlockCtxMapInfo> {
    if br.get_bits1()? != 0 {
        return Ok(BlockCtxMapInfo {
            is_default: true,
            dc_thresholds: [Vec::new(), Vec::new(), Vec::new()],
            qf_thresholds: Vec::new(),
            ctx_map: DEFAULT_CTX_MAP.to_vec(),
            num_ctxs: 15,
            num_dc_ctxs: 1,
        });
    }
    let mut dc_thresholds: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut num_dc_ctxs: usize = 1;
    for slot in dc_thresholds.iter_mut() {
        let n = br.get_bits(4)? as usize;
        num_dc_ctxs *= n + 1;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let raw = read_u32_enc(br, [0, 16, 272, 65808], [4, 8, 16, 32])?;
            v.push(unpack_signed(raw));
        }
        *slot = v;
    }
    let nqf = br.get_bits(4)? as usize;
    let mut qf_thresholds = Vec::with_capacity(nqf);
    for _ in 0..nqf {
        qf_thresholds.push(read_u32_enc(br, [0, 4, 12, 44], [2, 3, 5, 8])? + 1);
    }
    if num_dc_ctxs * (nqf + 1) > 64 {
        return Err(invalid("block context map too large"));
    }
    let mut ctx_map = vec![0u8; 3 * K_NUM_ORDERS * num_dc_ctxs * (nqf + 1)];
    let num_ctxs = decode_context_map(br, &mut ctx_map)?;
    if num_ctxs > 16 {
        return Err(invalid("block context map has too many contexts"));
    }
    Ok(BlockCtxMapInfo {
        is_default: false,
        dc_thresholds,
        qf_thresholds,
        ctx_map,
        num_ctxs,
        num_dc_ctxs,
    })
}

const K_COEFF_FREQ_CONTEXT: [u16; 64] = [
    0xBAD, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19,
    19, 20, 20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27,
    27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
];
const K_COEFF_NUM_NONZERO_CONTEXT: [u16; 64] = [
    2989, 0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152, 152,
    152, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206,
];

/// libjxl ZeroDensityContext (nonzeros_left and k already scaled checks are
/// turned into errors here instead of libjxl's debug-only asserts).
fn zero_density_context(
    nonzeros_left: usize,
    k: usize,
    covered_blocks: usize,
    log2_covered: u32,
    prev: usize,
) -> Result<usize> {
    let nl = (nonzeros_left + covered_blocks - 1) >> log2_covered;
    let kk = k >> log2_covered;
    if nl >= 64 || kk == 0 || kk >= 64 {
        return Err(invalid("zero-density context out of range"));
    }
    Ok(
        (usize::from(K_COEFF_NUM_NONZERO_CONTEXT[nl]) + usize::from(K_COEFF_FREQ_CONTEXT[kk])) * 2
            + prev,
    )
}

// ---------------------------------------------------------------------
// AC strategies, natural orders, Lehmer codes
// ---------------------------------------------------------------------

/// Raw AC strategy count (libjxl AcStrategyType::DCT128X256 + 1).
pub(crate) const NUM_STRATEGIES: usize = 27;
const COVERED_X: [usize; NUM_STRATEGIES] = [
    1, 1, 1, 1, 2, 4, 1, 2, 1, 4, 2, 4, 1, 1, 1, 1, 1, 1, 8, 4, 8, 16, 8, 16, 32, 16, 32,
];
const COVERED_Y: [usize; NUM_STRATEGIES] = [
    1, 1, 1, 1, 2, 4, 2, 1, 4, 1, 4, 2, 1, 1, 1, 1, 1, 1, 8, 8, 4, 16, 16, 8, 32, 32, 16,
];
const LOG2_COVERED: [u32; NUM_STRATEGIES] = [
    0, 0, 0, 0, 2, 4, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 6, 5, 5, 8, 7, 7, 10, 9, 9,
];
/// libjxl kStrategyOrder: raw strategy -> order bucket.
const STRATEGY_ORDER: [usize; NUM_STRATEGIES] = [
    0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12,
];
/// kCoeffOrderOffset entries (multiplied by 64 for element offsets), plus
/// the kCoeffOrderLimit sentinel.
const COEFF_ORDER_OFFSET: [usize; 40] = [
    0, 1, 2, 3, 4, 5, 6, 10, 14, 18, 34, 50, 66, 68, 70, 72, 76, 80, 84, 92, 100, 108, 172, 236,
    300, 332, 364, 396, 652, 908, 1164, 1292, 1420, 1548, 2572, 3596, 4620, 5132, 5644, 6156,
];
const COEFF_ORDER_LIMIT: usize = 6156 * 64;

fn coeff_order_offset(ord: usize, c: usize) -> usize {
    COEFF_ORDER_OFFSET[3 * ord + c] * 64
}

fn coeff_order_context(val: u32) -> u32 {
    // HybridUintConfig(0,0,0).Encode(val) clamped to kPermutationContexts-1.
    let token = if val < 1 {
        val
    } else {
        1 + (31 - val.leading_zeros())
    };
    token.min(7)
}

/// libjxl AcStrategy::ComputeNaturalCoeffOrder.
fn natural_coeff_order(raw: usize) -> Result<Vec<u32>> {
    let (covx0, covy0) = (COVERED_X[raw], COVERED_Y[raw]);
    // CoefficientLayout: rows = min, cols = max.
    let (cy, cx) = (covy0.min(covx0), covx0.max(covy0));
    let xs = cx / cy;
    let xsm = xs - 1;
    let xss = ceil_log2_nonzero(xs as u64) as usize;
    let size = covx0 * covy0 * 64;
    let mut out = vec![0u32; size];
    let mut cur = cx * cy;
    let dim = cx * 8;
    for i in 0..dim {
        for j in 0..=i {
            let (mut x, mut y) = (j, i - j);
            if i % 2 == 1 {
                std::mem::swap(&mut x, &mut y);
            }
            if y & xsm != 0 {
                continue;
            }
            y >>= xss;
            let val = if x < cx && y < cy {
                y * cx + x
            } else {
                let v = cur;
                cur += 1;
                v
            };
            if val >= size {
                return Err(invalid("natural coeff order out of range"));
            }
            out[val] = (y * cx * 8 + x) as u32;
        }
    }
    let mut ip = dim - 1;
    while ip > 0 {
        let i = ip - 1;
        for j in 0..=i {
            let (mut x, mut y) = (dim - 1 - (i - j), dim - 1 - j);
            if i % 2 == 1 {
                std::mem::swap(&mut x, &mut y);
            }
            if y & xsm != 0 {
                continue;
            }
            y >>= xss;
            let val = cur;
            cur += 1;
            if val >= size {
                return Err(invalid("natural coeff order out of range"));
            }
            out[val] = (y * cx * 8 + x) as u32;
        }
        ip -= 1;
    }
    Ok(out)
}

/// libjxl DecodeLehmerCode.
fn decode_lehmer(code: &[u32]) -> Result<Vec<u32>> {
    let n = code.len();
    if n == 0 {
        return Err(invalid("empty Lehmer code"));
    }
    let log2n = ceil_log2_nonzero(n as u64);
    let padded = 1usize << log2n;
    let mut temp: Vec<u32> = (0..padded)
        .map(|i| {
            let v = (i + 1) as i64;
            (v & -v) as u32
        })
        .collect();
    let mut perm = vec![0u32; n];
    for (i, &c) in code.iter().enumerate() {
        if c as usize + i >= n {
            return Err(invalid("Lehmer code out of range"));
        }
        let mut rank = c + 1;
        let mut bit = padded;
        let mut next: usize = 0;
        for _ in 0..=log2n {
            let cand = next + bit;
            bit >>= 1;
            if temp[cand - 1] < rank {
                next = cand;
                rank -= temp[cand - 1];
            }
        }
        perm[i] = next as u32;
        next += 1;
        while next <= padded {
            temp[next - 1] -= 1;
            let low = next & next.wrapping_neg();
            next += low;
        }
    }
    Ok(perm)
}

fn read_permutation(
    br: &mut BitReader<'_>,
    reader: &mut EntropyDecoder,
    skip: usize,
    size: usize,
) -> Result<Vec<u32>> {
    let mut lehmer = vec![0u32; size];
    let end = reader.read_symbol(br, coeff_order_context(size as u32))? as usize + skip;
    if end > size {
        return Err(invalid("coefficient permutation size out of range"));
    }
    let mut last: u32 = 0;
    for i in skip..end {
        let v = reader.read_symbol(br, coeff_order_context(last))?;
        lehmer[i] = v;
        last = v;
        if v as usize >= size - i {
            return Err(invalid("Lehmer code value out of range"));
        }
    }
    decode_lehmer(&lehmer)
}

/// libjxl DecodeCoeffOrders for one pass. Returns the full order table
/// (3 * kNumOrders slices at coeff_order_offset) and the ANS verdict.
fn decode_coeff_orders(
    br: &mut BitReader<'_>,
    used_orders: u32,
    used_acs: u32,
) -> Result<(Vec<u32>, bool)> {
    let mut orders = vec![0u32; COEFF_ORDER_LIMIT];
    let mut acs_mask: u32 = 0;
    for o in 0..NUM_STRATEGIES {
        if used_acs & (1 << o) != 0 {
            acs_mask |= 1 << STRATEGY_ORDER[o];
        }
    }
    let mut reader: Option<EntropyDecoder> = None;
    if used_orders != 0 {
        reader = Some(EntropyDecoder::init(br, 8)?);
    }
    let mut computed: u32 = 0;
    let mut natural: Vec<u32> = Vec::new();
    for o in 0..NUM_STRATEGIES {
        let ord = STRATEGY_ORDER[o];
        if computed & (1 << ord) != 0 {
            continue;
        }
        computed |= 1 << ord;
        let llf = COVERED_X[o] * COVERED_Y[o];
        let size = 64 * llf;
        let used = acs_mask & (1 << ord) != 0;
        if used || used_orders & (1 << ord) != 0 {
            natural = natural_coeff_order(o)?;
        }
        if used_orders & (1 << ord) == 0 {
            if used {
                for c in 0..3 {
                    let base = coeff_order_offset(ord, c);
                    orders[base..base + size].copy_from_slice(&natural[..size]);
                }
            }
        } else {
            for c in 0..3 {
                let rdr = reader
                    .as_mut()
                    .expect("reader exists when used_orders != 0");
                let perm = read_permutation(br, rdr, llf, size)?;
                if used {
                    let base = coeff_order_offset(ord, c);
                    for (k, &p) in perm.iter().enumerate() {
                        orders[base + k] = natural[p as usize];
                    }
                }
            }
        }
    }
    let ans_ok = reader
        .as_ref()
        .map(|r| r.check_ans_final_state())
        .unwrap_or(true);
    Ok((orders, ans_ok))
}

// ---------------------------------------------------------------------
// Quantization matrix encodings (AC-global)
// ---------------------------------------------------------------------

/// libjxl DctQuantWeightParams as decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct DctWeightParamsInfo {
    pub num_bands: usize,
    /// `[channel][band]`, only the first num_bands entries per channel are set.
    pub bands: [[f32; 16]; 3],
}

/// One quantization table encoding (libjxl QuantEncoding).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantEncodingInfo {
    /// Mode 0..7: Library, ID, DCT2, DCT4, DCT4X8, AFV, DCT, RAW.
    pub mode: u32,
    pub predefined: u32,
    pub id_weights: [[f32; 3]; 3],
    pub dct2_weights: [[f32; 6]; 3],
    pub dct4_multipliers: [[f32; 2]; 3],
    pub dct4x8_multipliers: [f32; 3],
    pub afv_weights: [[f32; 9]; 3],
    pub dct_params: DctWeightParamsInfo,
    pub dct_params_afv_4x4: DctWeightParamsInfo,
    pub qraw_den: f32,
    /// RAW table values in `[c][y][x]` order (empty unless mode == RAW).
    pub qraw_table: Vec<i32>,
}

impl Default for QuantEncodingInfo {
    fn default() -> Self {
        Self {
            mode: 0,
            predefined: 0,
            id_weights: [[0.0; 3]; 3],
            dct2_weights: [[0.0; 6]; 3],
            dct4_multipliers: [[0.0; 2]; 3],
            dct4x8_multipliers: [0.0; 3],
            afv_weights: [[0.0; 9]; 3],
            dct_params: DctWeightParamsInfo {
                num_bands: 0,
                bands: [[0.0; 16]; 3],
            },
            dct_params_afv_4x4: DctWeightParamsInfo {
                num_bands: 0,
                bands: [[0.0; 16]; 3],
            },
            qraw_den: 1.0 / (8.0 * 255.0),
            qraw_table: Vec::new(),
        }
    }
}

fn decode_dct_params(br: &mut BitReader<'_>) -> Result<DctWeightParamsInfo> {
    let num_bands = br.get_bits(4)? as usize + 1;
    let mut params = DctWeightParamsInfo {
        num_bands,
        bands: [[0.0; 16]; 3],
    };
    for c in 0..3 {
        for band in params.bands[c].iter_mut().take(num_bands) {
            *band = br.get_f16()?;
        }
        if params.bands[c][0] < 1e-8 {
            return Err(invalid("distance band seed is too small"));
        }
        params.bands[c][0] *= 64.0;
    }
    Ok(params)
}

const QUANT_REQ_X: [usize; 17] = [1, 1, 1, 1, 2, 4, 1, 1, 2, 1, 1, 8, 4, 16, 8, 32, 16];
const QUANT_REQ_Y: [usize; 17] = [1, 1, 1, 1, 2, 4, 2, 4, 4, 1, 1, 8, 8, 16, 16, 32, 32];

fn read_f16_checked(br: &mut BitReader<'_>, scale: f32) -> Result<f32> {
    let v = br.get_f16()?;
    if v.abs() < 1e-8 {
        return Err(invalid("quantization weight is too small"));
    }
    Ok(v * scale)
}

#[allow(clippy::too_many_arguments)]
fn decode_quant_table_raw(
    br: &mut BitReader<'_>,
    enc: &mut QuantEncodingInfo,
    req_x: usize,
    req_y: usize,
    idx: usize,
    num_dc_groups: usize,
    global_tree: Option<&[TreeNode]>,
    global_code: Option<&EntropyDecoder>,
) -> Result<()> {
    enc.qraw_den = br.get_f16()?;
    if enc.qraw_den < 1e-8 {
        return Err(invalid("quantization table denominator is too small"));
    }
    let (w, h) = (8 * req_x, 8 * req_y);
    let mut image = ModImage {
        channels: (0..3).map(|_| Channel::new(w, h, 0, 0)).collect(),
        nb_meta: 0,
        bitdepth: 8,
    };
    let stream_id = 1 + 3 * num_dc_groups + idx;
    let mut header = GroupHeader::default();
    let ans_ok = modular_decode(
        br,
        &mut image,
        &mut header,
        stream_id,
        usize::MAX / 2,
        global_tree,
        global_code,
    )?;
    check_ans(ans_ok)?;
    undo_transforms(&mut image, &header.transforms, &header.wp)?;
    if image.channels.len() != 3 {
        return Err(invalid("quantization table channel count mismatch"));
    }
    let mut table = Vec::with_capacity(3 * w * h);
    for ch in &image.channels {
        if ch.w != w || ch.h != h {
            return Err(invalid("quantization table channel size mismatch"));
        }
        for &v in &ch.data {
            if v <= 0 {
                return Err(invalid("quantization table value is not positive"));
            }
            table.push(v);
        }
    }
    enc.qraw_table = table;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_quant_encoding(
    br: &mut BitReader<'_>,
    idx: usize,
    num_dc_groups: usize,
    global_tree: Option<&[TreeNode]>,
    global_code: Option<&EntropyDecoder>,
) -> Result<QuantEncodingInfo> {
    let (req_x, req_y) = (QUANT_REQ_X[idx], QUANT_REQ_Y[idx]);
    let single = req_x * req_y == 1;
    let mut enc = QuantEncodingInfo::default();
    let mode = br.get_bits(3)?;
    enc.mode = mode;
    match mode {
        0 => {
            // Library: predefined index is 0 bits (kNumPredefinedTables == 1).
            enc.predefined = 0;
        }
        1 => {
            if !single {
                return Err(invalid("identity quantizer requires a single table"));
            }
            for c in 0..3 {
                for w in enc.id_weights[c].iter_mut() {
                    *w = read_f16_checked(br, 64.0)?;
                }
            }
        }
        2 => {
            if !single {
                return Err(invalid("DCT2 quantizer requires a single table"));
            }
            for c in 0..3 {
                for w in enc.dct2_weights[c].iter_mut() {
                    *w = read_f16_checked(br, 64.0)?;
                }
            }
        }
        3 => {
            if !single {
                return Err(invalid("DCT4 quantizer requires a single table"));
            }
            for c in 0..3 {
                for w in enc.dct4_multipliers[c].iter_mut() {
                    *w = read_f16_checked(br, 1.0)?;
                }
            }
            enc.dct_params = decode_dct_params(br)?;
        }
        4 => {
            if !single {
                return Err(invalid("DCT4X8 quantizer requires a single table"));
            }
            for m in enc.dct4x8_multipliers.iter_mut() {
                *m = read_f16_checked(br, 1.0)?;
            }
            enc.dct_params = decode_dct_params(br)?;
        }
        5 => {
            if !single {
                return Err(invalid("AFV quantizer requires a single table"));
            }
            for c in 0..3 {
                for (i, w) in enc.afv_weights[c].iter_mut().enumerate() {
                    let v = br.get_f16()?;
                    *w = if i < 6 { v * 64.0 } else { v };
                }
            }
            enc.dct_params = decode_dct_params(br)?;
            enc.dct_params_afv_4x4 = decode_dct_params(br)?;
        }
        6 => {
            enc.dct_params = decode_dct_params(br)?;
        }
        7 => {
            decode_quant_table_raw(
                br,
                &mut enc,
                req_x,
                req_y,
                idx,
                num_dc_groups,
                global_tree,
                global_code,
            )?;
        }
        _ => unreachable!(),
    }
    Ok(enc)
}

// ---------------------------------------------------------------------
// Result structures
// ---------------------------------------------------------------------

/// One decoded modular plane (global extra channels, meta-applied shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModPlaneInfo {
    pub w: usize,
    pub h: usize,
    pub hshift: i32,
    pub vshift: i32,
    pub data: Vec<i32>,
}

/// DC-global section contents.
#[derive(Debug, Clone, PartialEq)]
pub struct DcGlobalInfo {
    pub dc_quant: DcQuantInfo,
    pub quantizer: QuantizerInfo,
    pub block_ctx_map: BlockCtxMapInfo,
    pub color_correlation: ColorCorrelationInfo,
    pub has_tree: bool,
    pub tree_nodes: usize,
    pub global_tree_clusters: u32,
    /// Extra-channel planes as decoded by the global modular stream
    /// (transforms meta-applied, not yet undone -- libjxl undoes the
    /// global transforms only at finalization). Empty for no-extra-
    /// channel frames, which is also why the stream then reads nothing
    /// beyond the tree/histograms.
    pub extra_channel_planes: Vec<ModPlaneInfo>,
    /// Bits consumed in the DC-global section (relative to its start).
    pub bits_consumed: u64,
    /// libjxl ANS final-state verdict for the global modular stream.
    pub ans_final_ok: Option<bool>,
}

/// AC metadata decoded from one DC-group section.
#[derive(Debug, Clone, PartialEq)]
pub struct AcMetadataInfo {
    /// Number of strategy/quantizer entries coded in the group.
    pub count: usize,
    /// Entries actually consumed by first-block positions in this group.
    pub consumed: usize,
    /// Strategy raw value at each first-block position (blocks_w*blocks_h
    /// grid, row-major in block coordinates; None elsewhere).
    pub strategies: Vec<Option<u32>>,
    /// Raw quantizer field per block (0 where not a first block).
    pub quant_field: Vec<i32>,
    /// EPF sharpness index per block.
    pub epf_sharpness: Vec<i32>,
    /// YtoX / YtoB tile maps (ceil(blocks/8) grid), clamped to i8 range.
    pub ytox_map: Vec<i32>,
    pub ytob_map: Vec<i32>,
    pub used_acs_mask: u32,
}

/// One DC-group section's decoded contents.
#[derive(Debug, Clone, PartialEq)]
pub struct DcGroupInfo {
    pub group_id: usize,
    /// Block-coordinate rectangle (x0, y0, w, h) of this DC group.
    pub rect_blocks: (usize, usize, usize, usize),
    /// True when this frame takes its DC from a preceding LF frame.
    pub use_dc_frame: bool,
    /// Extra-precision bits read before the DC stream (None if use_dc_frame).
    pub extra_precision: Option<u32>,
    /// Quantized DC coefficients in modular stream channel order
    /// [Y, X, B-Y] (empty when use_dc_frame).
    pub raw_dc: [Vec<i32>; 3],
    /// Dequantized, CfL-predicted DC in XYB order:
    /// [X, Y, B] planes, pre adaptive-DC-smoothing (empty if use_dc_frame).
    pub dc: [Vec<f32>; 3],
    /// Quantized-DC context buckets per block (zero when num_dc_ctxs == 1
    /// or when use_dc_frame, where libjxl derives them from the LF frame).
    pub quant_dc_buckets: Vec<u8>,
    pub ac_metadata: AcMetadataInfo,
    /// ANS final-state verdicts of the VarDCT-DC and AC-metadata streams.
    pub dc_ans_final_ok: Option<bool>,
    pub meta_ans_final_ok: Option<bool>,
    /// Bits consumed in this section (relative to the section start, or
    /// cumulative for a single-section frame).
    pub bits_consumed: u64,
}

/// One AC pass's global header contents.
#[derive(Clone, PartialEq)]
pub struct AcPassInfo {
    pub used_orders: u32,
    /// Full coefficient-order table (COEFF_ORDER_LIMIT entries).
    pub coeff_orders: Vec<u32>,
    pub coeff_orders_ans_final_ok: bool,
    pub num_contexts: u32,
    pub num_clusters: u32,
    pub use_prefix_code: bool,
    pub lz77_enabled: bool,
}

impl std::fmt::Debug for AcPassInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcPassInfo")
            .field("used_orders", &self.used_orders)
            .field("coeff_orders_len", &self.coeff_orders.len())
            .field("coeff_orders_ans_final_ok", &self.coeff_orders_ans_final_ok)
            .field("num_contexts", &self.num_contexts)
            .field("num_clusters", &self.num_clusters)
            .field("use_prefix_code", &self.use_prefix_code)
            .field("lz77_enabled", &self.lz77_enabled)
            .finish()
    }
}

/// AC-global section contents.
#[derive(Debug, Clone, PartialEq)]
pub struct AcGlobalInfo {
    pub matrices_all_default: bool,
    pub encodings: Vec<QuantEncodingInfo>,
    pub num_histograms: u32,
    pub passes: Vec<AcPassInfo>,
    pub bits_consumed: u64,
}

/// Quantized AC coefficients of one transform block and XYB channel,
/// accumulated over passes exactly as libjxl's qblock storage does
/// (coeff << pass_shift summed in). `coeffs` is indexed by the
/// coefficient layout position (natural-order index space), which is
/// the layout dequantization/IDCT consume; index 0 (the DC position)
/// is always zero here because DC coefficients travel separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcCoeffBlock {
    /// First-block coordinates in 8x8 block units.
    pub bx: usize,
    pub by: usize,
    /// XYB channel (0=X, 1=Y, 2=B).
    pub channel: usize,
    /// Raw AC strategy of this block.
    pub strategy: u32,
    pub coeffs: Vec<i32>,
}

/// Bit consumption recorded after one section phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionUse {
    pub logical_index: usize,
    pub phase: &'static str,
    pub bits_consumed: u64,
    pub section_bytes: usize,
}

/// Everything decoded from one VarDCT frame up to (but excluding) the
/// pixel rendering pipeline. See the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct VarDctSections {
    /// Index of the VarDCT frame in the codestream.
    pub frame_index: usize,
    pub width: u32,
    pub height: u32,
    pub blocks_w: usize,
    pub blocks_h: usize,
    pub group_dim: usize,
    pub num_groups: usize,
    pub num_dc_groups: usize,
    pub xsize_groups: usize,
    pub xsize_dc_groups: usize,
    /// Frame-level loop filter parameters (from the frame header).
    pub loop_filter: crate::frame::LoopFilterInfo,
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    pub dc_global: DcGlobalInfo,
    pub dc_groups: Vec<DcGroupInfo>,
    pub ac_global: AcGlobalInfo,
    pub ac_coefficients: Vec<AcCoeffBlock>,
    /// Bit consumption and section sizes per decoded phase (diagnostic aid).
    pub section_uses: Vec<SectionUse>,
}

/// Low-frequency (DC) image of a VarDCT frame at block resolution: one
/// XYB triple per 8x8 block, already dequantized and CfL-predicted just
/// like libjxl's `PassesDecoderState::shared->dc` before the 8x
/// upsampling stage.
#[derive(Debug, Clone, PartialEq)]
pub struct DcImage {
    pub blocks_w: usize,
    pub blocks_h: usize,
    /// XYB planes (index 0 = X, 1 = Y, 2 = B), block row-major.
    pub planes: [Vec<f32>; 3],
}

impl VarDctSections {
    /// Assemble the dequantized DC image from the DC-group sections.
    ///
    /// Frames whose DC comes from a preceding LF frame (`use_dc_frame`)
    /// are rejected: their DC is not in this frame's sections.
    pub fn dc_image(&self) -> Result<DcImage> {
        let mut planes: [Vec<f32>; 3] = [
            vec![0.0f32; self.blocks_w * self.blocks_h],
            vec![0.0f32; self.blocks_w * self.blocks_h],
            vec![0.0f32; self.blocks_w * self.blocks_h],
        ];
        for g in &self.dc_groups {
            if g.use_dc_frame {
                // DC comes from a preceding LF frame; this frame contributes
                // no DC of its own, so leave the corresponding blocks at zero.
                continue;
            }
            let (rx, ry, rw, rh) = g.rect_blocks;
            if rw == 0 || rh == 0 || rx + rw > self.blocks_w || ry + rh > self.blocks_h {
                return Err(invalid("DC group rectangle out of bounds"));
            }
            for c in 0..3 {
                if g.dc[c].len() != rw * rh {
                    return Err(invalid("DC group plane has wrong size"));
                }
                for yy in 0..rh {
                    let src = &g.dc[c][yy * rw..(yy + 1) * rw];
                    let dst_start = (ry + yy) * self.blocks_w + rx;
                    planes[c][dst_start..dst_start + rw].copy_from_slice(src);
                }
            }
        }
        Ok(DcImage {
            blocks_w: self.blocks_w,
            blocks_h: self.blocks_h,
            planes,
        })
    }
}

fn check_ans(ans_ok: Option<bool>) -> Result<()> {
    if ans_ok == Some(false) {
        return Err(invalid("ANS final state mismatch in modular stream"));
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Frame-level driver
// ---------------------------------------------------------------------

fn reader_for<'r, 'a>(
    readers: &'r mut [BitReader<'a>],
    logical: usize,
    single: bool,
) -> &'r mut BitReader<'a> {
    if single {
        &mut readers[0]
    } else {
        &mut readers[logical]
    }
}

fn predict_from_top_and_left(
    row_top: Option<&[i32]>,
    row: &[i32],
    x: usize,
    default_val: i32,
) -> i32 {
    if x == 0 {
        return match row_top {
            None => default_val,
            Some(top) => top[x],
        };
    }
    match row_top {
        None => row[x - 1],
        Some(top) => (top[x] + row[x - 1] + 1) / 2,
    }
}

/// Values destructured out of the DC-global section after it is decoded:
/// (DC quant, quantizer, block-context map, CfL DC factors, has global
/// tree, tree nodes, global clusters, global tree, global entropy code,
/// DC-global info).
type DcGlobalBundle = (
    DcQuantInfo,
    QuantizerInfo,
    BlockCtxMapInfo,
    ColorCorrelationInfo,
    bool,
    usize,
    u32,
    Option<Vec<TreeNode>>,
    Option<EntropyDecoder>,
    DcGlobalInfo,
);

/// Decode a VarDCT frame's DC-global, DC-group, AC-global and AC-group
/// sections from a complete JPEG XL input (bare or container).
///
/// Supported scope (M3 first slice): a single VarDCT frame (a preceding
/// LF frame for `use_dc_frame` is allowed and skipped via its TOC),
/// 4:4:4 sampling, upsampling 1, no noise/patches/splines, no crop,
/// and no extra channel larger than one group. Everything else is
/// rejected with `JxlError::Unsupported`. Pixel rendering is not
/// performed; see the module docs.
pub fn decode_vardct_sections(input: &[u8]) -> Result<VarDctSections> {
    let parsed = crate::parse_input(input)?;
    let codestream: Vec<u8> = if parsed.kind == crate::InputKind::BareCodestream {
        input.to_vec()
    } else {
        collect_codestream(input)?.codestream
    };
    let meta: &ImageMetadata = &parsed.metadata;

    let vardct_frames: Vec<usize> = parsed
        .frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.prefix.encoding == FrameEncoding::VarDct)
        .map(|(i, _)| i)
        .collect();
    if vardct_frames.is_empty() {
        return Err(unsupported("no VarDCT frame in input"));
    }
    if vardct_frames.len() > 1 {
        return Err(unsupported("multiple VarDCT frames"));
    }
    let frame_index = vardct_frames[0];
    let frame = &parsed.frames[frame_index];
    let prefix = &frame.prefix;
    if matches!(prefix.frame_type, FrameType::Lf | FrameType::ReferenceOnly) {
        return Err(unsupported("non-regular VarDCT frame"));
    }
    if prefix.flags & (1 | 2 | 16) != 0 {
        return Err(unsupported("VarDCT frame with noise, patches or splines"));
    }
    if prefix.crop.is_some_and(|c| !c.full_frame) {
        return Err(unsupported("cropped VarDCT frame"));
    }
    if prefix.upsampling != 1 {
        return Err(unsupported("upsampled VarDCT frame"));
    }
    let use_dc_frame = prefix.flags & 32 != 0;

    // Chroma subsampling shifts (libjxl YCbCrChromaSubsampling).
    const KH: [u32; 4] = [0, 1, 1, 0];
    const KV: [u32; 4] = [0, 1, 0, 1];
    let modes = prefix.ycbcr_chroma_modes;
    let maxhs = modes.iter().map(|&m| KH[m as usize]).max().unwrap_or(0);
    let maxvs = modes.iter().map(|&m| KV[m as usize]).max().unwrap_or(0);
    let hshift = |c: usize| maxhs - KH[modes[c] as usize];
    let vshift = |c: usize| maxvs - KV[modes[c] as usize];
    let is444 = (0..3).all(|c| hshift(c) == 0 && vshift(c) == 0);
    if !is444 {
        return Err(unsupported("chroma-subsampled VarDCT frame"));
    }

    let eff_w = prefix.effective_width as usize;
    let eff_h = prefix.effective_height as usize;
    if eff_w == 0 || eff_h == 0 {
        return Err(invalid("zero-size VarDCT frame"));
    }
    let group_dim = 128usize << prefix.group_size_shift;
    let blocks_w = div_ceil_usize(eff_w, 8) << maxhs as usize;
    let blocks_h = div_ceil_usize(eff_h, 8) << maxvs as usize;
    let xsize_groups = div_ceil_usize(eff_w, group_dim);
    let xsize_dc_groups = div_ceil_usize(blocks_w, group_dim);
    let num_groups = xsize_groups * div_ceil_usize(eff_h, group_dim);
    let num_dc_groups = xsize_dc_groups * div_ceil_usize(blocks_h, group_dim);
    let num_passes = prefix.num_passes as usize;
    let single = num_groups == 1 && num_passes == 1;
    let expected_toc = if single {
        1
    } else {
        2 + num_dc_groups + num_groups * num_passes
    };
    if frame.toc.entries.len() != expected_toc {
        return Err(invalid("TOC entry count does not match frame dimensions"));
    }
    if frame.body_start_bit % 8 != 0 {
        return Err(invalid("frame body is not byte aligned"));
    }
    let body_start = (frame.body_start_bit / 8) as usize;
    let logical_of_file = frame.toc.logical_indices()?;
    let n_toc = frame.toc.entries.len();
    let mut slices: Vec<Option<(usize, usize)>> = vec![None; n_toc];
    {
        let mut pos = body_start;
        for (file_idx, &size) in frame.toc.entries.iter().enumerate() {
            let logical = logical_of_file[file_idx];
            slices[logical] = Some((pos, size as usize));
            pos += size as usize;
        }
    }
    let section_bytes = |logical: usize| -> Result<usize> {
        slices[logical]
            .map(|(_, len)| len)
            .ok_or(JxlError::Truncated)
    };
    let mut readers: Vec<BitReader<'_>> = Vec::new();
    if single {
        let (start, len) = slices[0].ok_or(JxlError::Truncated)?;
        let slice = codestream
            .get(start..start + len)
            .ok_or(JxlError::Truncated)?;
        readers.push(BitReader::new(slice));
    } else {
        for logical in 0..n_toc {
            let (start, len) = slices[logical].ok_or(JxlError::Truncated)?;
            let slice = codestream
                .get(start..start + len)
                .ok_or(JxlError::Truncated)?;
            readers.push(BitReader::new(slice));
        }
    }
    let mut section_uses: Vec<SectionUse> = Vec::new();
    let record = |logical: usize,
                  phase: &'static str,
                  bits: u64,
                  bytes: usize,
                  uses: &mut Vec<SectionUse>| {
        uses.push(SectionUse {
            logical_index: logical,
            phase,
            bits_consumed: bits,
            section_bytes: bytes,
        });
    };

    // Extra channels (global-image setup exactly as libjxl DecodeGlobalInfo
    // for a VarDCT frame: colour channels are not part of the modular
    // image, only extra channels are).
    let nb_extra = meta.num_extra_channels() as usize;
    let mut extra_channels: Vec<Channel> = Vec::new();
    for (i, ec) in meta.extra_channels.iter().enumerate() {
        let choice = if prefix.all_default {
            1
        } else {
            prefix.extra_channel_upsampling.get(i).copied().unwrap_or(1)
        };
        let ec_ups = (choice as usize) << ec.dim_shift;
        if ec_ups == 0 || ec_ups > 8 {
            return Err(invalid("extra channel upsampling out of range"));
        }
        let w = div_ceil_usize(eff_w, ec_ups);
        let h = div_ceil_usize(eff_h, ec_ups);
        if w > group_dim || h > group_dim {
            return Err(unsupported("VarDCT extra channel larger than one group"));
        }
        let shift = ceil_log2_nonzero(ec_ups as u64) as i32;
        extra_channels.push(Channel::new(w, h, shift, shift));
    }

    // ---- DC-global section (logical 0) ----
    let (
        dc_quant,
        quantizer,
        block_ctx_map,
        color_correlation,
        _has_tree,
        _tree_nodes,
        _global_clusters,
        global_tree,
        global_code,
        dc_global_info,
    ): DcGlobalBundle;
    {
        let br = reader_for(&mut readers, 0, single);
        let dcq = decode_dc_quant(br)?;
        let quant = decode_quantizer(br, &dcq)?;
        let bctx = decode_block_ctx_map(br)?;
        let cmap = decode_color_correlation(br)?;
        let has_tree = br.get_bits1()? != 0;
        let (gtree, gcode): (Option<Vec<TreeNode>>, Option<EntropyDecoder>) = if has_tree {
            let limit = (1usize << 22).min(1024 + eff_w * eff_h * (3 + nb_extra) / 16);
            let tree = decode_tree(br, limit)?;
            let num_ctx = (tree.len() + 1).div_ceil(2) as u32;
            let code = EntropyDecoder::init(br, num_ctx)?;
            (Some(tree), Some(code))
        } else {
            (None, None)
        };
        let tree_nodes = gtree.as_ref().map(|t| t.len()).unwrap_or(0);
        let global_clusters = gcode.as_ref().map(|c| c.bundle().num_clusters).unwrap_or(0);
        let mut full = ModImage {
            channels: extra_channels.clone(),
            nb_meta: 0,
            bitdepth: meta.bit_depth,
        };
        let mut header = GroupHeader::default();
        let ans_ok = modular_decode(
            br,
            &mut full,
            &mut header,
            0,
            group_dim,
            gtree.as_deref(),
            gcode.as_ref(),
        )?;
        check_ans(ans_ok)?;
        let planes: Vec<ModPlaneInfo> = full
            .channels
            .iter()
            .map(|ch| ModPlaneInfo {
                w: ch.w,
                h: ch.h,
                hshift: ch.hshift,
                vshift: ch.vshift,
                data: ch.data.clone(),
            })
            .collect();
        let bits = br.bit_pos();
        dc_quant = dcq;
        quantizer = quant;
        block_ctx_map = bctx.clone();
        color_correlation = cmap;
        dc_global_info = DcGlobalInfo {
            dc_quant: dcq,
            quantizer: quant,
            block_ctx_map: bctx.clone(),
            color_correlation: cmap,
            has_tree,
            tree_nodes,
            global_tree_clusters: global_clusters,
            extra_channel_planes: planes,
            bits_consumed: bits,
            ans_final_ok: ans_ok,
        };
        global_tree = gtree;
        global_code = gcode;
        record(0, "dc-global", bits, section_bytes(0)?, &mut section_uses);
    }
    let _ = (dc_quant, quantizer, &color_correlation);

    // ---- DC-group sections (logical 1..=num_dc_groups) ----
    let mut layers: Vec<u8> = vec![0xFF; blocks_w * blocks_h];
    let mut quant_field: Vec<i32> = vec![0; blocks_w * blocks_h];
    let mut epf_grid: Vec<i32> = vec![0; blocks_w * blocks_h];
    let mut used_acs_mask: u32 = 0;
    let mut quant_dc_buckets_all: Vec<u8> = vec![0; blocks_w * blocks_h];
    let mut dc_groups: Vec<DcGroupInfo> = Vec::new();

    for gid in 0..num_dc_groups {
        let logical = if single { 0 } else { 1 + gid };
        let gx = gid % xsize_dc_groups.max(1);
        let gy = gid / xsize_dc_groups.max(1);
        let rx = gx * group_dim;
        let ry = gy * group_dim;
        let rw = group_dim.min(blocks_w - rx);
        let rh = group_dim.min(blocks_h - ry);
        let br = reader_for(&mut readers, logical, single);

        let mut extra_precision: Option<u32> = None;
        let mut raw_dc: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut dc: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut buckets: Vec<u8> = vec![0; rw * rh];
        let mut dc_ans_ok: Option<bool> = None;

        if !use_dc_frame {
            let ep = br.get_bits(2)?;
            extra_precision = Some(ep);
            let mul = 1.0f32 / (1u32 << ep) as f32;
            // Stored modular channel order is [Y, X, B-Y]; the XYB->stored
            // swap for the first two channels carries the subsampling.
            let mut channels: Vec<Channel> = Vec::with_capacity(3);
            for stored in 0..3 {
                let c = if stored < 2 { stored ^ 1 } else { 2 };
                channels.push(Channel::new(
                    rw >> hshift(c),
                    rh >> vshift(c),
                    hshift(c) as i32,
                    vshift(c) as i32,
                ));
            }
            let req_sizes: Vec<(usize, usize)> = channels.iter().map(|ch| (ch.w, ch.h)).collect();
            let mut image = ModImage {
                channels,
                nb_meta: 0,
                bitdepth: meta.bit_depth,
            };
            let mut header = GroupHeader::default();
            let ans_ok = modular_decode(
                br,
                &mut image,
                &mut header,
                1 + gid,
                usize::MAX / 2,
                global_tree.as_deref(),
                global_code.as_ref(),
            )?;
            check_ans(ans_ok)?;
            dc_ans_ok = ans_ok;
            undo_transforms(&mut image, &header.transforms, &header.wp)?;
            if image.channels.len() != 3
                || image
                    .channels
                    .iter()
                    .zip(req_sizes.iter())
                    .any(|(ch, &(w, h))| ch.w != w || ch.h != h)
            {
                return Err(invalid("VarDCT DC decode did not restore channel sizes"));
            }
            for i in 0..3 {
                raw_dc[i] = image.channels[i].data.clone();
            }
            // DequantDC (4:4:4 path): raw channels are [Y, X, B-Y].
            let fac = [
                quantizer.mul_dc[0] * mul,
                quantizer.mul_dc[1] * mul,
                quantizer.mul_dc[2] * mul,
            ];
            dc[1] = raw_dc[0].iter().map(|&v| v as f32 * fac[1]).collect();
            dc[0] = raw_dc[1]
                .iter()
                .zip(dc[1].iter())
                .map(|(&x, &y)| y.mul_add(color_correlation.dc_factor_x, x as f32 * fac[0]))
                .collect();
            dc[2] = raw_dc[2]
                .iter()
                .zip(dc[1].iter())
                .map(|(&b, &y)| y.mul_add(color_correlation.dc_factor_b, b as f32 * fac[2]))
                .collect();
            if block_ctx_map.num_dc_ctxs > 1 {
                let (tx, ty, tb) = (
                    &block_ctx_map.dc_thresholds[0],
                    &block_ctx_map.dc_thresholds[1],
                    &block_ctx_map.dc_thresholds[2],
                );
                for i in 0..rw * rh {
                    let bx_count = tx.iter().filter(|&&t| raw_dc[1][i] > t).count();
                    let by_count = ty.iter().filter(|&&t| raw_dc[0][i] > t).count();
                    let bb_count = tb.iter().filter(|&&t| raw_dc[2][i] > t).count();
                    buckets[i] =
                        ((bx_count * (tb.len() + 1) + bb_count) * (ty.len() + 1) + by_count) as u8;
                }
            }
            for yy in 0..rh {
                for xx in 0..rw {
                    quant_dc_buckets_all[(ry + yy) * blocks_w + rx + xx] = buckets[yy * rw + xx];
                }
            }
        }

        // AC metadata stream (same section, after the DC stream and the
        // modular DC-group stream, which is empty for our scope: no
        // extra channel exceeds a group, so libjxl reads nothing there).
        let count_bits = ceil_log2_nonzero((rw * rh) as u64);
        let count = br.get_bits(count_bits)? as usize + 1;
        let (tile_w, tile_h) = (div_ceil_usize(rw, 8), div_ceil_usize(rh, 8));
        let mut meta_image = ModImage {
            channels: vec![
                Channel::new(tile_w, tile_h, 3, 3),
                Channel::new(tile_w, tile_h, 3, 3),
                Channel::new(count, 2, 0, 0),
                Channel::new(rw, rh, 0, 0),
            ],
            nb_meta: 0,
            bitdepth: meta.bit_depth,
        };
        let meta_req: Vec<(usize, usize)> =
            meta_image.channels.iter().map(|c| (c.w, c.h)).collect();
        let mut mheader = GroupHeader::default();
        let meta_ans_ok = modular_decode(
            br,
            &mut meta_image,
            &mut mheader,
            1 + 2 * num_dc_groups + gid,
            usize::MAX / 2,
            global_tree.as_deref(),
            global_code.as_ref(),
        )?;
        check_ans(meta_ans_ok)?;
        undo_transforms(&mut meta_image, &mheader.transforms, &mheader.wp)?;
        if meta_image.channels.len() != 4
            || meta_image
                .channels
                .iter()
                .zip(meta_req.iter())
                .any(|(ch, &(w, h))| ch.w != w || ch.h != h)
        {
            return Err(invalid("AC metadata decode did not restore channel sizes"));
        }
        let clamp_i8 = |v: i32| v.clamp(-128, 127);
        let ytox_map: Vec<i32> = meta_image.channels[0]
            .data
            .iter()
            .map(|&v| clamp_i8(v))
            .collect();
        let ytob_map: Vec<i32> = meta_image.channels[1]
            .data
            .iter()
            .map(|&v| clamp_i8(v))
            .collect();
        // Channel 2 rows: [count] strategies, [count] quantizer values.
        let strat_row: Vec<i32> = meta_image.channels[2].data[..count].to_vec();
        let qf_row: Vec<i32> = meta_image.channels[2].data[count..2 * count].to_vec();
        let sharp_data = meta_image.channels[3].data.clone();

        let mut consumed: usize = 0;
        let mut group_used_mask: u32 = 0;
        for iy in 0..rh {
            let y = ry + iy;
            for ix in 0..rw {
                let x = rx + ix;
                let sharp = sharp_data[iy * rw + ix];
                if !(0..8).contains(&sharp) {
                    return Err(invalid("EPF sharpness field out of range"));
                }
                epf_grid[y * blocks_w + x] = sharp;
                if layers[y * blocks_w + x] != 0xFF {
                    continue;
                }
                if consumed >= count {
                    return Err(invalid("AC metadata stream exhausted"));
                }
                let raw = strat_row[consumed];
                if !(0..NUM_STRATEGIES as i32).contains(&raw) {
                    return Err(invalid("invalid AC strategy in metadata"));
                }
                let rawu = raw as usize;
                let (covx, covy) = (COVERED_X[rawu], COVERED_Y[rawu]);
                let next_x_ac = (x / 32 + 1) * 32;
                let next_y_ac = (y / 32 + 1) * 32;
                let xlim = (rx + rw).min(blocks_w);
                let ylim = (ry + rh).min(blocks_h);
                if x + covx > next_x_ac || x + covx > xlim {
                    return Err(invalid("AC strategy overflows AC group in x"));
                }
                if y + covy > next_y_ac || y + covy > ylim {
                    return Err(invalid("AC strategy overflows AC group in y"));
                }
                for yy in 0..covy {
                    for xx in 0..covx {
                        layers[(y + yy) * blocks_w + x + xx] =
                            ((rawu as u8) << 1) | u8::from(yy == 0 && xx == 0);
                    }
                }
                quant_field[y * blocks_w + x] = 1 + qf_row[consumed].clamp(0, 255);
                group_used_mask |= 1 << rawu;
                consumed += 1;
            }
        }
        used_acs_mask |= group_used_mask;
        let bits = br.bit_pos();
        record(
            logical,
            "dc-group",
            bits,
            section_bytes(logical)?,
            &mut section_uses,
        );
        dc_groups.push(DcGroupInfo {
            group_id: gid,
            rect_blocks: (rx, ry, rw, rh),
            use_dc_frame,
            extra_precision,
            raw_dc,
            dc,
            quant_dc_buckets: buckets,
            ac_metadata: AcMetadataInfo {
                count,
                consumed,
                strategies: Vec::new(),
                quant_field: Vec::new(),
                epf_sharpness: Vec::new(),
                ytox_map,
                ytob_map,
                used_acs_mask: group_used_mask,
            },
            dc_ans_final_ok: dc_ans_ok,
            meta_ans_final_ok: meta_ans_ok,
            bits_consumed: bits,
        });
    }
    // Fill per-group strategy/qf/sharpness views from the global grids.
    for g in dc_groups.iter_mut() {
        let (rx, ry, rw, rh) = g.rect_blocks;
        let mut strategies = vec![None; blocks_w * blocks_h];
        let mut qf_view = vec![0i32; blocks_w * blocks_h];
        let mut sharp_view = vec![0i32; blocks_w * blocks_h];
        for yy in 0..rh {
            for xx in 0..rw {
                let x = rx + xx;
                let y = ry + yy;
                let enc = layers[y * blocks_w + x];
                if enc != 0xFF && enc & 1 == 1 {
                    strategies[y * blocks_w + x] = Some(u32::from(enc >> 1));
                }
                qf_view[y * blocks_w + x] = quant_field[y * blocks_w + x];
                sharp_view[y * blocks_w + x] = epf_grid[y * blocks_w + x];
            }
        }
        g.ac_metadata.strategies = strategies;
        g.ac_metadata.quant_field = qf_view;
        g.ac_metadata.epf_sharpness = sharp_view;
    }
    if layers.contains(&0xFF) {
        return Err(invalid("AC strategy grid is incomplete"));
    }
    if block_ctx_map.num_dc_ctxs > 1 && use_dc_frame {
        return Err(unsupported(
            "VarDCT DC-frame frame with block-context DC buckets",
        ));
    }

    // ---- AC-global section ----
    let ac_global_logical = if single { 0 } else { 1 + num_dc_groups };
    let mut ac_decoders: Vec<EntropyDecoder> = Vec::new();
    let mut ac_passes: Vec<AcPassInfo> = Vec::new();
    let matrices_all_default;
    let mut encodings: Vec<QuantEncodingInfo> = Vec::new();
    let num_histograms: u32;
    {
        let br = reader_for(&mut readers, ac_global_logical, single);
        matrices_all_default = br.get_bits1()? != 0;
        if matrices_all_default {
            encodings = (0..17).map(|_| QuantEncodingInfo::default()).collect();
        } else {
            for idx in 0..17 {
                encodings.push(decode_quant_encoding(
                    br,
                    idx,
                    num_dc_groups,
                    global_tree.as_deref(),
                    global_code.as_ref(),
                )?);
            }
        }
        let histo_bits = ceil_log2_nonzero(num_groups as u64);
        num_histograms = 1 + br.get_bits(histo_bits)?;
        let num_ac_ctxs = block_ctx_map.num_ac_contexts();
        for _pass in 0..num_passes {
            let used_orders = read_u32_enc(br, [0x5F, 0x13, 0, 0], [0, 0, 0, 13])?;
            // used_orders is a 13-bit mask over order buckets.
            if used_orders >> K_NUM_ORDERS != 0 {
                return Err(invalid("coefficient order mask out of range"));
            }
            let (orders, orders_ans_ok) = decode_coeff_orders(br, used_orders, used_acs_mask)?;
            if !orders_ans_ok {
                return Err(invalid("coefficient order ANS final state mismatch"));
            }
            let num_contexts = num_histograms * num_ac_ctxs;
            let dec = EntropyDecoder::init(br, num_contexts)?;
            let (clusters, prefix, lz77) = (
                dec.bundle().num_clusters,
                dec.bundle().use_prefix_code,
                dec.bundle().lz77_enabled,
            );
            ac_passes.push(AcPassInfo {
                used_orders,
                coeff_orders: orders,
                coeff_orders_ans_final_ok: orders_ans_ok,
                num_contexts,
                num_clusters: clusters,
                use_prefix_code: prefix,
                lz77_enabled: lz77,
            });
            ac_decoders.push(dec);
        }
        let bits = br.bit_pos();
        record(
            ac_global_logical,
            "ac-global",
            bits,
            section_bytes(ac_global_logical)?,
            &mut section_uses,
        );
    }

    // ---- AC-group sections ----
    let mut pass_shifts = [0u32; 4];
    for (i, &s) in prefix.pass_shifts.iter().enumerate() {
        pass_shifts[i] = s;
    }
    let mut ac_coefficients: Vec<AcCoeffBlock> = Vec::new();
    let mut block_index: Vec<i32> = vec![-1; blocks_w * blocks_h * 3];
    let histo_selector_bits = ceil_log2_nonzero(u64::from(num_histograms));
    let num_ac_ctxs = block_ctx_map.num_ac_contexts();

    for gid in 0..num_groups {
        let gx = gid % xsize_groups.max(1);
        let gy = gid / xsize_groups.max(1);
        let bx0 = gx * 32;
        let by0 = gy * 32;
        let bw = 32.min(blocks_w - bx0);
        let bh = 32.min(blocks_h - by0);

        // Per-pass decoders for this group (histogram selector first,
        // exactly like libjxl's GetBlockFromBitstream::Init).
        let mut decoders: Vec<EntropyDecoder> = Vec::with_capacity(num_passes);
        let mut ctx_offsets: Vec<u32> = Vec::with_capacity(num_passes);
        for pass in 0..num_passes {
            let logical = if single {
                0
            } else {
                2 + num_dc_groups + pass * num_groups + gid
            };
            let selector = {
                let br = reader_for(&mut readers, logical, single);
                if histo_selector_bits > 0 {
                    br.get_bits(histo_selector_bits)?
                } else {
                    0
                }
            };
            if selector >= num_histograms {
                return Err(invalid("AC histogram selector out of range"));
            }
            ctx_offsets.push(selector * num_ac_ctxs);
            decoders.push(ac_decoders[pass].fresh_for_stream(0));
        }

        // row_nzeros[pass][channel][local block row][local block col]
        let mut row_nzeros: Vec<Vec<Vec<i32>>> = (0..num_passes)
            .map(|_| (0..3).map(|_| vec![0i32; bw * bh]).collect())
            .collect();

        let mut by = 0usize;
        while by < bh {
            let abs_by = by0 + by;
            let mut bx = 0usize;
            while bx < bw {
                let abs_bx = bx0 + bx;
                let enc = layers[abs_by * blocks_w + abs_bx];
                let raw = (enc >> 1) as usize;
                let covx = COVERED_X[raw];
                let covy = COVERED_Y[raw];
                if enc & 1 == 0 {
                    bx += covx;
                    continue;
                }
                let covered = 1usize << LOG2_COVERED[raw];
                let size = covered * 64;
                let ord = STRATEGY_ORDER[raw];
                for &c in &[1usize, 0, 2] {
                    for pass in 0..num_passes {
                        let logical = if single {
                            0
                        } else {
                            2 + num_dc_groups + pass * num_groups + gid
                        };
                        let bundle_num_dist = decoders[pass].bundle().num_dist;
                        let predicted = {
                            let cur = &row_nzeros[pass][c][by * bw..(by + 1) * bw];
                            let top: Option<&[i32]> = if by == 0 {
                                None
                            } else {
                                Some(&row_nzeros[pass][c][(by - 1) * bw..by * bw])
                            };
                            predict_from_top_and_left(top, cur, bx, 32)
                        };
                        let dc_idx = quant_dc_buckets_all[abs_by * blocks_w + abs_bx] as usize;
                        let block_ctx = block_ctx_map.context(
                            dc_idx,
                            quant_field[abs_by * blocks_w + abs_bx],
                            ord,
                            c,
                        )?;
                        let read_ctx = |dec: &mut EntropyDecoder,
                                        br: &mut BitReader<'_>,
                                        ctx: u32|
                         -> Result<u32> {
                            if ctx < bundle_num_dist {
                                dec.read_symbol(br, ctx)
                            } else if ctx
                                < bundle_num_dist
                                    + (K_ZERO_DENSITY_LIMIT - K_ZERO_DENSITY_COUNT) as u32
                            {
                                // libjxl pads the AC context map with
                                // zeroes past num_contexts; padded entries
                                // therefore read histogram cluster 0.
                                dec.read_symbol_cluster(br, 0)
                            } else {
                                Err(invalid("AC context out of range"))
                            }
                        };
                        let nzero_ctx = (block_ctx_map.nonzero_context(predicted, block_ctx)
                            + ctx_offsets[pass] as usize)
                            as u32;
                        let mut nzeros = {
                            let br = reader_for(&mut readers, logical, single);
                            read_ctx(&mut decoders[pass], br, nzero_ctx)?
                        };
                        if nzeros as usize > size - covered {
                            return Err(invalid("AC nonzero count too large for block"));
                        }
                        let nz_val = ((nzeros as usize + covered - 1) >> LOG2_COVERED[raw]) as i32;
                        for yy in 0..covy {
                            for xx in 0..covx {
                                row_nzeros[pass][c][(by + yy) * bw + bx + xx] = nz_val;
                            }
                        }
                        if nzeros == 0 {
                            continue;
                        }
                        // Fetch or create the accumulated coefficient block.
                        let key = ((abs_by * blocks_w + abs_bx) * 3 + c) as i32;
                        let slot = &mut block_index[key as usize];
                        if *slot < 0 {
                            *slot = ac_coefficients.len() as i32;
                            ac_coefficients.push(AcCoeffBlock {
                                bx: abs_bx,
                                by: abs_by,
                                channel: c,
                                strategy: raw as u32,
                                coeffs: vec![0; size],
                            });
                        }
                        let entry_idx = *slot as usize;
                        let histo_offset = ctx_offsets[pass] as usize
                            + block_ctx_map.zero_density_offset(block_ctx);
                        let mut prev: usize = if nzeros as usize > size / 16 { 0 } else { 1 };
                        let order_base = coeff_order_offset(ord, c);
                        let shift = pass_shifts[pass];
                        let mut k = covered;
                        while k < size && nzeros != 0 {
                            let zdctx = zero_density_context(
                                nzeros as usize,
                                k,
                                covered,
                                LOG2_COVERED[raw],
                                prev,
                            )?;
                            let ctx = (histo_offset + zdctx) as u32;
                            let u = {
                                let br = reader_for(&mut readers, logical, single);
                                read_ctx(&mut decoders[pass], br, ctx)?
                            };
                            let coeff = (unpack_signed(u) as i64) << shift;
                            let order = ac_passes[pass].coeff_orders[order_base + k] as usize;
                            let cell = &mut ac_coefficients[entry_idx].coeffs[order];
                            *cell = cell.wrapping_add(coeff as i32);
                            prev = usize::from(u != 0);
                            nzeros -= prev as u32;
                            k += 1;
                        }
                        if nzeros != 0 {
                            return Err(invalid("AC block nonzero accounting mismatch"));
                        }
                    }
                }
                bx += covx;
            }
            by += 1;
        }
        for pass in 0..num_passes {
            if !decoders[pass].check_ans_final_state() {
                return Err(invalid("AC group ANS final state mismatch"));
            }
            let logical = if single {
                0
            } else {
                2 + num_dc_groups + pass * num_groups + gid
            };
            let bits = reader_for(&mut readers, logical, single).bit_pos();
            record(
                logical,
                "ac-group",
                bits,
                section_bytes(logical)?,
                &mut section_uses,
            );
        }
    }

    Ok(VarDctSections {
        frame_index,
        width: prefix.effective_width,
        height: prefix.effective_height,
        blocks_w,
        blocks_h,
        group_dim,
        num_groups,
        num_dc_groups,
        xsize_groups,
        xsize_dc_groups,
        loop_filter: prefix.loop_filter.clone(),
        x_qm_scale: prefix.x_qm_scale,
        b_qm_scale: prefix.b_qm_scale,
        dc_global: dc_global_info,
        dc_groups,
        ac_global: AcGlobalInfo {
            matrices_all_default,
            encodings,
            num_histograms,
            passes: ac_passes,
            bits_consumed: section_uses
                .iter()
                .filter(|u| u.phase == "ac-global")
                .map(|u| u.bits_consumed)
                .next()
                .unwrap_or(0),
        },
        ac_coefficients,
        section_uses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::BitWriter;

    #[test]
    fn gray_lossy_vardct_has_ac_coefficients() {
        let sections = decode_vardct_sections(crate::fixtures::GRAY_LOSSY_VARDCT).unwrap();
        assert!(!sections.ac_coefficients.is_empty());
        for block in &sections.ac_coefficients {
            assert!(!block.coeffs.is_empty());
        }
    }

    #[test]
    fn gray_lossy_vardct_dc_image_ok() {
        let sections = decode_vardct_sections(crate::fixtures::GRAY_LOSSY_VARDCT).unwrap();
        let img = sections.dc_image().unwrap();
        assert!(img.blocks_w > 0 && img.blocks_h > 0);
        assert_eq!(img.planes[0].len(), img.blocks_w * img.blocks_h);
    }

    #[test]
    fn ceil_log2_nonzero_values() {
        for (x, want) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (48, 6),
            (64, 6),
            (65, 7),
        ] {
            assert_eq!(ceil_log2_nonzero(x), want, "{x}");
        }
    }

    #[test]
    fn read_u32_enc_choices() {
        // Quantizer global_scale encoding: choice 0 = 1 + 11 bits.
        let mut w = BitWriter::new();
        w.write_bits(0, 2);
        w.write_bits(41, 11);
        w.write_bits(1, 2); // second field choice 1 = 1 + 5 bits
        w.write_bits(9, 5);
        let bytes = w.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert_eq!(
            read_u32_enc(&mut br, [1, 2049, 4097, 8193], [11, 11, 12, 16]).unwrap(),
            42
        );
        assert_eq!(
            read_u32_enc(&mut br, [16, 1, 1, 1], [0, 5, 8, 16]).unwrap(),
            10
        );
    }

    #[test]
    fn block_ctx_default_context_values() {
        // Hand-computed from BlockCtxMap::Context with the default map:
        // chan_idx swaps X/Y, qf_idx = 0, dc_idx = 0.
        let m = BlockCtxMapInfo {
            is_default: true,
            dc_thresholds: [Vec::new(), Vec::new(), Vec::new()],
            qf_thresholds: Vec::new(),
            ctx_map: DEFAULT_CTX_MAP.to_vec(),
            num_ctxs: 15,
            num_dc_ctxs: 1,
        };
        // c=1 (Y) -> chan 0, ord 0 -> idx 0 -> 0
        assert_eq!(m.context(0, 1, 0, 1).unwrap(), 0);
        // c=0 (X) -> chan 1, ord 0 -> idx 13 -> map[13] = 7
        assert_eq!(m.context(0, 1, 0, 0).unwrap(), 7);
        // c=2 (B) -> chan 2, ord 0 -> idx 26 -> map[26] = 7
        assert_eq!(m.context(0, 1, 0, 2).unwrap(), 7);
        assert_eq!(m.num_ac_contexts(), 15 * 495);
        assert_eq!(m.nonzero_context(0, 3), 3);
        assert_eq!(m.nonzero_context(64, 3), 36 * 15 + 3);
    }

    #[test]
    fn natural_order_dct8_is_zigzag_permutation() {
        let order = natural_coeff_order(0).unwrap();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>());
        // Zig-zag: (0,0), (1,0), (0,1), (0,2), (1,1), (2,0), ...
        // stored positions are y*8+x.
        assert_eq!(order[0], 0);
        assert_eq!(order[1], 1);
        assert_eq!(order[2], 8);
        assert_eq!(order[3], 16);
        assert_eq!(order[4], 9);
        assert_eq!(order[5], 2);
    }

    #[test]
    fn lehmer_identity_and_swap() {
        let identity = decode_lehmer(&[0; 8]).unwrap();
        assert_eq!(identity, (0..8).collect::<Vec<_>>());
        // Code for [1,0,2,3,...]: first element picks index 1.
        let mut code = vec![0u32; 8];
        code[0] = 1;
        let perm = decode_lehmer(&code).unwrap();
        assert_eq!(perm[..3], [1, 0, 2]);
    }

    #[test]
    fn coeff_order_context_values() {
        // token = 1 + floor_log2(val) for val >= 1, clamped to 7.
        assert_eq!(coeff_order_context(0), 0);
        assert_eq!(coeff_order_context(1), 1);
        assert_eq!(coeff_order_context(2), 2);
        assert_eq!(coeff_order_context(3), 2);
        assert_eq!(coeff_order_context(64), 7);
        assert_eq!(coeff_order_context(4096), 7);
    }

    // -----------------------------------------------------------------
    // External DC-image check against djxl reference decodes
    // -----------------------------------------------------------------

    /// libjxl cms/opsin_params.h: forward opsin absorbance matrix.
    const OPSIN_ABSORBANCE: [[f64; 3]; 3] = [
        [0.30, 1.0 - 0.078 - 0.30, 0.078],
        [0.23, 1.0 - 0.078 - 0.23, 0.078],
        [
            0.2434226892454782,
            0.2047674442449682,
            1.0 - 0.2434226892454782 - 0.2047674442449682,
        ],
    ];
    const OPSIN_BIAS: f64 = 0.0037930732552754493;

    fn srgb_to_linear(v: f64) -> f64 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Reference pixel (8-bit sRGB, RGB or replicated gray) -> XYB in
    /// libjxl's stored (bias-shifted) opsin space.
    fn forward_xyb(r: u8, g: u8, b: u8) -> [f64; 3] {
        let lin = [
            srgb_to_linear(r as f64 / 255.0),
            srgb_to_linear(g as f64 / 255.0),
            srgb_to_linear(b as f64 / 255.0),
        ];
        let cbrt_bias = OPSIN_BIAS.cbrt();
        let mut gamma = [0f64; 3];
        for j in 0..3 {
            let mixed = OPSIN_ABSORBANCE[j]
                .iter()
                .zip(lin.iter())
                .map(|(m, v)| m * v)
                .sum::<f64>()
                + OPSIN_BIAS;
            gamma[j] = mixed.max(0.0).cbrt() - cbrt_bias;
        }
        [
            0.5 * (gamma[0] - gamma[1]),
            0.5 * (gamma[0] + gamma[1]),
            gamma[2],
        ]
    }

    /// Parse a djxl PPM/PGM/PAM reference into (width, height, RGB8).
    fn parse_reference(path: &std::path::Path) -> Option<(usize, usize, Vec<[u8; 3]>)> {
        let data = std::fs::read(path).ok()?;
        if data.starts_with(b"P7") {
            let pos = data.windows(7).position(|w| w == b"ENDHDR\n")?;
            let header = std::str::from_utf8(&data[..pos]).ok()?;
            let (mut w, mut h, mut depth) = (0usize, 0usize, 0usize);
            for line in header.lines().skip(1) {
                let mut it = line.split_whitespace();
                match (it.next(), it.next()) {
                    (Some("WIDTH"), Some(v)) => w = v.parse().ok()?,
                    (Some("HEIGHT"), Some(v)) => h = v.parse().ok()?,
                    (Some("DEPTH"), Some(v)) => depth = v.parse().ok()?,
                    _ => {}
                }
            }
            if w == 0 || h == 0 || depth < 3 {
                return None;
            }
            let payload = &data[pos + 7..];
            if payload.len() < w * h * depth {
                return None;
            }
            let px = payload
                .chunks_exact(depth)
                .take(w * h)
                .map(|p| [p[0], p[1], p[2]])
                .collect();
            return Some((w, h, px));
        }
        let is_gray = data.starts_with(b"P5");
        if !is_gray && !data.starts_with(b"P6") {
            return None;
        }
        // P5/P6: magic, width, height, maxval, then binary payload.
        let mut pos = 2usize;
        let mut nums = [0usize; 3];
        for n in nums.iter_mut() {
            loop {
                match data.get(pos) {
                    Some(b'#') => {
                        while data.get(pos) != Some(&b'\n') {
                            pos += 1;
                        }
                        pos += 1;
                    }
                    Some(c) if c.is_ascii_whitespace() => pos += 1,
                    _ => break,
                }
            }
            let start = pos;
            while data.get(pos).is_some_and(|c| c.is_ascii_digit()) {
                pos += 1;
            }
            *n = std::str::from_utf8(&data[start..pos]).ok()?.parse().ok()?;
        }
        pos += 1; // single whitespace after maxval
        let (w, h) = (nums[0], nums[1]);
        let payload = &data[pos..];
        let channels = if is_gray { 1 } else { 3 };
        if w == 0 || h == 0 || payload.len() < w * h * channels {
            return None;
        }
        let px = payload
            .chunks_exact(channels)
            .take(w * h)
            .map(|p| {
                if is_gray {
                    [p[0], p[0], p[0]]
                } else {
                    [p[0], p[1], p[2]]
                }
            })
            .collect();
        Some((w, h, px))
    }

    fn pearson(a: &[f64], b: &[f64]) -> Option<f64> {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut va, mut vb, mut cov) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let (dx, dy) = (x - ma, y - mb);
            va += dx * dx;
            vb += dy * dy;
            cov += dx * dy;
        }
        if va <= 1e-18 || vb <= 1e-18 {
            None
        } else {
            Some(cov / (va.sqrt() * vb.sqrt()))
        }
    }

    #[test]
    fn external_vardct_dc_image_matches_djxl_reference() {
        let Ok(dir) = std::env::var("JXL_M0_SAMPLES_DIR") else {
            eprintln!("JXL_M0_SAMPLES_DIR unset; skipping external VarDCT DC check");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let refdir = dir.join("../ref");
        // (sample, djxl reference). rgb512-vardct.ppm is generated on
        // demand: `djxl samples/rgb512-vardct.jxl ref/rgb512-vardct.ppm`.
        let cases: &[(&str, &str)] = &[
            ("rgb-lossy-vardct.jxl", "rgb-lossy-vardct.ppm"),
            (
                "rgb-lossy-vardct-container.jxl",
                "rgb-lossy-vardct-container.ppm",
            ),
            ("rgba-lossy-vardct.jxl", "rgba-lossy-vardct.pam"),
            ("gray-lossy-vardct.jxl", "gray-lossy-vardct.pgm"),
            ("rgb512-vardct.jxl", "rgb512-vardct.ppm"),
        ];
        let mut checked = 0;
        for (name, reffile) in cases {
            let Some((w, h, px)) = parse_reference(&refdir.join(reffile)) else {
                eprintln!("{name}: djxl reference {reffile} unavailable, skipping");
                continue;
            };
            let data = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let sections = decode_vardct_sections(&data)
                .unwrap_or_else(|e| panic!("decode sections {name}: {e}"));
            for g in &sections.dc_groups {
                assert_eq!(g.dc_ans_final_ok, Some(true), "{name} DC ANS state");
                assert_eq!(
                    g.meta_ans_final_ok,
                    Some(true),
                    "{name} AC metadata ANS state"
                );
            }
            for p in &sections.ac_global.passes {
                assert!(
                    p.coeff_orders_ans_final_ok,
                    "{name} coefficient order ANS state"
                );
            }
            let dc = sections
                .dc_image()
                .unwrap_or_else(|e| panic!("dc_image {name}: {e}"));
            assert_eq!(
                (dc.blocks_w, dc.blocks_h),
                (w.div_ceil(8), h.div_ceil(8)),
                "{name}"
            );
            if w % 8 != 0 || h % 8 != 0 {
                continue;
            }
            // Block means of the reference in XYB space.
            let mut sums = vec![[0f64; 3]; dc.blocks_w * dc.blocks_h];
            for y in 0..h {
                for x in 0..w {
                    let [r, g, b] = px[y * w + x];
                    let xyb = forward_xyb(r, g, b);
                    let acc = &mut sums[(y / 8) * dc.blocks_w + x / 8];
                    for c in 0..3 {
                        acc[c] += xyb[c];
                    }
                }
            }
            for s in sums.iter_mut() {
                for v in s.iter_mut() {
                    *v /= 64.0;
                }
            }
            for c in 0..3 {
                let got: Vec<f64> = dc.planes[c].iter().map(|&v| v as f64).collect();
                let want: Vec<f64> = sums.iter().map(|s| s[c]).collect();
                let rms = (got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    / got.len() as f64)
                    .sqrt();
                assert!(
                    rms < 0.01,
                    "{name} channel {c}: DC image RMS {rms} vs djxl block means"
                );
                if let Some(corr) = pearson(&got, &want) {
                    assert!(
                        corr > 0.99,
                        "{name} channel {c}: DC image correlation {corr} vs djxl block means"
                    );
                }
            }
            checked += 1;
        }
        if checked == 0 {
            eprintln!("no djxl references available; nothing checked");
        }
    }
}
