//! Subframe analysis and writing: CONSTANT/VERBATIM/FIXED/LPC
//! predictors, wasted-bit stripping, Rice partition search (including
//! escape partitions) and the signed Rice bitstream writing.
//!
//! FFmpeg reference: `libavcodec/flacenc.c` (`encode_residual_ch`,
//! `encode_residual_fixed`, `lpc_encode_with_residual_limit`,
//! `find_subframe_rice_params`, `calc_rice_params`,
//! `remove_wasted_bits`, `estimate_stereo_mode`, `write_subframes`)
//! and `libavcodec/golomb.h` (`set_sr_golomb_flac`).
//!
//! Deviations from FFmpeg, all bit-lossless:
//! - Rice parameters are always searched exactly (near-optimal is
//!   FFmpeg's default; exact search only changes which valid Rice
//!   parameter is written and can pick the escape code).
//! - Every candidate actually allowed by the options is scored by its
//!   exact bit count and the smallest wins, including FIXED orders
//!   alongside LPC orders at Levinson levels (FFmpeg picks one family
//!   by `lpc_type`, plus an order-estimation pass).
//! - Wasted bits are stripped per channel (FFmpeg's
//!   `remove_wasted_bits` returns from the whole frame on the first
//!   channel without wasted bits, so later channels never benefit).

use crate::bitwriter::BitWriter;
use crate::lpc;

/// LPC family selected by the `lpc_type` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpcType {
    /// No LPC: FIXED order 0 only (FFmpeg `FF_LPC_TYPE_NONE`).
    None,
    /// Fixed predictors only (`FF_LPC_TYPE_FIXED`).
    Fixed,
    /// Levinson LPC, with FIXED orders scored as well.
    Levinson,
}

/// Subframe-search knobs derived from the encoder options.
#[derive(Debug, Clone, Copy)]
pub struct SubframeOptions {
    pub lpc_type: LpcType,
    pub min_order: usize,
    pub max_order: usize,
    pub min_partition: u32,
    pub max_partition: u32,
    pub coeff_precision: u32,
}

/// One Rice partition parameter: a Rice order `k`, or an escape
/// partition whose residuals are written as `width`-bit literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionParam {
    Rice(u32),
    Escape(u32),
}

/// Chosen Rice coding for one subframe.
#[derive(Debug, Clone)]
pub struct RicePlan {
    /// Residual coding method: 0 = 4-bit parameters, 1 = 5-bit.
    pub method: u32,
    pub porder: u32,
    pub params: Vec<PartitionParam>,
}

impl RicePlan {
    /// Bits used to write one partition parameter.
    pub fn param_bits(&self) -> u32 {
        self.method + 4
    }
    /// Parameter value signalling an escape partition.
    pub fn escape_value(&self) -> u32 {
        (1u32 << self.param_bits()) - 1
    }
}

/// The winning subframe encoding for one channel.
#[derive(Debug, Clone)]
pub struct Plan {
    pub type_code: u32,
    pub wasted: u32,
    pub obits: u32,
    pub order: usize,
    pub coeff_precision: u32,
    pub shift: i32,
    pub coefs: Vec<i32>,
    pub residual: Vec<i32>,
    pub rice: Option<RicePlan>,
    /// Exact total bits, subframe header included.
    pub bits: u64,
}

const SUBFRAME_CONSTANT: u32 = 0;
const SUBFRAME_VERBATIM: u32 = 1;
const SUBFRAME_FIXED: u32 = 8;
const SUBFRAME_LPC: u32 = 32;
const MAX_FIXED_ORDER: usize = 4;
/// Residuals must stay inside `(INT32_MIN, INT32_MAX]` (the Rice
/// zigzag of `INT32_MIN` is not representable; FFmpeg checks the same
/// range in `ENCODE_RESIDUAL_FIXED_WITH_RESIDUAL_LIMIT`).
const RESIDUAL_MIN_EXCLUSIVE: i64 = i32::MIN as i64;

fn zigzag(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

/// Smallest signed width in bits that can hold `v` (0 holds only 0).
fn signed_width(v: i32) -> u32 {
    if v == 0 {
        0
    } else if v > 0 {
        32 - (v as u32).leading_zeros() + 1
    } else if v == -1 {
        1
    } else {
        // Width w holds negatives down to -(2^(w-1)).
        32 - ((-v - 1) as u32).leading_zeros() + 1
    }
}

/// Number of trailing zero bits shared by every sample, capped so at
/// least one significant bit remains. Zero samples return 0 (the
/// `!v` early-out in FFmpeg's `remove_wasted_bits`).
pub fn wasted_bits(samples: &[i64], obits: u32) -> u32 {
    let mut v: u32 = 0;
    for &s in samples {
        v |= s as i32 as u32;
        if v & 1 != 0 {
            return 0;
        }
    }
    if v == 0 {
        return 0;
    }
    let w = v.trailing_zeros();
    w.min(obits.saturating_sub(1))
}

/// Shift every sample right by `wasted` bits (arithmetic shift).
pub fn shift_samples(samples: &[i64], wasted: u32) -> Vec<i64> {
    if wasted == 0 {
        samples.to_vec()
    } else {
        samples.iter().map(|s| s >> wasted).collect()
    }
}

/// FIXED predictor residuals for `order` (coefficients are the
/// binomial expansion of `(1 - z^-1)^order`). Returns `None` when a
/// residual leaves the Rice-representable range.
fn fixed_residual(samples: &[i64], order: usize) -> Option<Vec<i32>> {
    // Binomial coefficients with alternating signs.
    const MAX_ORDER: usize = 4;
    debug_assert!(order <= MAX_ORDER);
    let binom: [&[i64]; 5] = [
        &[1],
        &[1, -1],
        &[1, -2, 1],
        &[1, -3, 3, -1],
        &[1, -4, 6, -4, 1],
    ];
    let coeffs = binom[order];
    let mut residual = vec![0i32; samples.len()];
    for i in order..samples.len() {
        let mut pred: i64 = 0;
        for (j, &c) in coeffs.iter().enumerate().skip(1) {
            pred -= c * samples[i - j];
        }
        let r = samples[i] - pred;
        if r <= RESIDUAL_MIN_EXCLUSIVE || r > i32::MAX as i64 {
            return None;
        }
        residual[i] = r as i32;
    }
    Some(residual)
}

/// LPC residuals exactly as the decoder reconstructs them:
/// `r[i] = s[i] - ((sum_j coef[j] * s[i-1-j]) >> shift)` with an
/// arithmetic shift of the full i64 sum (the decoder's 32-bit path is
/// overflow-free under its own guard, and its 64-bit path is the same
/// sum, so both agree with this form). `coefs[0]` multiplies lag 1.
fn lpc_residual(samples: &[i64], coefs: &[i32], shift: i32) -> Option<Vec<i32>> {
    let order = coefs.len();
    let mut residual = vec![0i32; samples.len()];
    for i in order..samples.len() {
        let mut sum: i64 = 0;
        for (j, &c) in coefs.iter().enumerate() {
            sum += c as i64 * samples[i - 1 - j];
        }
        let r = samples[i] - (sum >> shift);
        if r <= RESIDUAL_MIN_EXCLUSIVE || r > i32::MAX as i64 {
            return None;
        }
        residual[i] = r as i32;
    }
    Some(residual)
}

/// Exact bit count of one partition under Rice order `k`.
fn rice_partition_bits(residuals: &[i32], k: u32) -> u64 {
    residuals
        .iter()
        .map(|&r| (zigzag(r) >> k) as u64 + 1 + k as u64)
        .sum()
}

/// RFC 9639 9.2.7: the block size must divide evenly into partitions,
/// and each partition must be larger than the predictor order.
fn valid_partition_order(blocksize: usize, pred_order: usize, porder: u32) -> bool {
    let Some(partitions) = 1usize.checked_shl(porder) else {
        return false;
    };
    blocksize.is_multiple_of(partitions) && blocksize / partitions > pred_order
}

/// Choose the Rice plan for `residual` (warm-up entries before
/// `pred_order` are not coded). Returns the plan and its bit count
/// excluding the 2-bit method and 4-bit partition-order fields.
fn choose_rice(
    residual: &[i32],
    pred_order: usize,
    blocksize: usize,
    method: u32,
    pmin: u32,
    pmax: u32,
) -> Option<(RicePlan, u64)> {
    let param_bits = method + 4;
    let escape_value = (1u32 << param_bits) - 1;
    let kmax_limit = escape_value - 1;
    let mut orders: Vec<u32> = (pmin..=pmax)
        .filter(|&porder| valid_partition_order(blocksize, pred_order, porder))
        .collect();
    if orders.is_empty() && valid_partition_order(blocksize, pred_order, 0) {
        orders.push(0);
    }
    let mut best: Option<(RicePlan, u64)> = None;
    for porder in orders {
        let partitions = 1usize << porder;
        let psize = blocksize / partitions;
        let mut params = Vec::with_capacity(partitions);
        let mut total: u64 = 0;
        for part in 0..partitions {
            let start = if part == 0 { pred_order } else { part * psize };
            let end = ((part + 1) * psize).min(blocksize);
            let slice = &residual[start..end];
            // Search k exactly. Orders above the highest set bit of
            // the largest zigzag value only add the +k term, so the
            // optimum is never past that bit length.
            let max_u = slice.iter().map(|&r| zigzag(r)).max().unwrap_or(0);
            let k_hi = kmax_limit.min(32 - max_u.leading_zeros());
            let mut best_k = 0u32;
            let mut best_bits = u64::MAX;
            for k in 0..=k_hi {
                let bits = param_bits as u64 + rice_partition_bits(slice, k);
                if bits < best_bits {
                    best_bits = bits;
                    best_k = k;
                }
            }
            // Escape partition: literal width covering every value.
            let width = slice.iter().map(|&r| signed_width(r)).max().unwrap_or(0);
            let escape_bits = param_bits as u64 + 5 + width as u64 * slice.len() as u64;
            if width <= 31 && escape_bits < best_bits {
                params.push(PartitionParam::Escape(width));
                total += escape_bits;
            } else {
                params.push(PartitionParam::Rice(best_k));
                total += best_bits;
            }
        }
        let plan = RicePlan {
            method,
            porder,
            params,
        };
        if best.as_ref().is_none_or(|(_, bits)| total < *bits) {
            best = Some((plan, total));
        }
    }
    best
}

fn coding_method(obits: u32) -> u32 {
    // FFmpeg picks RICE2 above 16 bits/sample and drops back to RICE
    // once wasted-bit stripping brings a subframe to 17 bits or less.
    if obits <= 17 { 0 } else { 1 }
}

fn header_bits(wasted: u32) -> u64 {
    8 + wasted as u64
}

/// Score one FIXED/LPC candidate and fold it into `best`.
#[allow(clippy::too_many_arguments)]
fn consider(
    best: &mut Option<Plan>,
    type_code: u32,
    order: usize,
    wasted: u32,
    obits: u32,
    coeff_precision: u32,
    shift: i32,
    coefs: Vec<i32>,
    residual: Vec<i32>,
    opts: &SubframeOptions,
    blocksize: usize,
) {
    let method = coding_method(obits);
    let Some((rice, rice_bits)) = choose_rice(
        &residual,
        order,
        blocksize,
        method,
        opts.min_partition,
        opts.max_partition,
    ) else {
        return;
    };
    let mut bits = header_bits(wasted) + order as u64 * obits as u64 + 2 + 4 + rice_bits;
    if type_code >= SUBFRAME_LPC {
        bits += 4 + 5 + order as u64 * coeff_precision as u64;
    }
    let candidate = Plan {
        type_code,
        wasted,
        obits,
        order,
        coeff_precision,
        shift,
        coefs,
        residual,
        rice: Some(rice),
        bits,
    };
    if best.as_ref().is_none_or(|plan| bits < plan.bits) {
        *best = Some(candidate);
    }
}

/// Plan the best subframe for `samples` (already wasted-shifted, with
/// `obits` bits per sample after stripping). `verbatim_only` forces
/// the VERBATIM fallback used when a whole frame would exceed the
/// verbatim size estimate.
pub fn plan(
    samples: &[i64],
    obits: u32,
    wasted: u32,
    opts: &SubframeOptions,
    verbatim_only: bool,
) -> Plan {
    let n = samples.len();
    let header = header_bits(wasted);
    let verbatim = |residual: Vec<i32>| Plan {
        type_code: SUBFRAME_VERBATIM,
        wasted,
        obits,
        order: 0,
        coeff_precision: opts.coeff_precision,
        shift: 0,
        coefs: Vec::new(),
        residual,
        rice: None,
        bits: header + n as u64 * obits as u64,
    };

    // CONSTANT: a single repeated value.
    if samples.iter().all(|&s| s == samples[0]) {
        return Plan {
            type_code: SUBFRAME_CONSTANT,
            wasted,
            obits,
            order: 0,
            coeff_precision: opts.coeff_precision,
            shift: 0,
            coefs: Vec::new(),
            residual: vec![samples[0] as i32],
            rice: None,
            bits: header + obits as u64,
        };
    }

    if verbatim_only || n < 5 {
        return verbatim(samples.iter().map(|&s| s as i32).collect());
    }

    let mut best: Option<Plan> = None;

    // FIXED candidates. With lpc_type=none FFmpeg allows only order
    // 0; with fixed, the clamped option range; alongside LPC we score
    // the whole fixed family (0..=4) as documented above.
    let fixed_orders: Vec<usize> = match opts.lpc_type {
        LpcType::None => vec![0],
        LpcType::Fixed => (opts.min_order..=opts.max_order.min(MAX_FIXED_ORDER)).collect(),
        LpcType::Levinson => (0..=MAX_FIXED_ORDER).collect(),
    };
    for order in fixed_orders {
        if order >= n {
            continue;
        }
        if let Some(residual) = fixed_residual(samples, order) {
            consider(
                &mut best,
                SUBFRAME_FIXED + order as u32,
                order,
                wasted,
                obits,
                opts.coeff_precision,
                0,
                Vec::new(),
                residual,
                opts,
                n,
            );
        }
    }

    // LPC candidates (coefficients for every order computed once).
    if opts.lpc_type == LpcType::Levinson {
        let max_order = opts.max_order.min(n.saturating_sub(1)).max(1);
        // For a 33 bps subframe (stereo side channel at 32-bit
        // sources) FFmpeg analyses `samples >> 1` so the values fit
        // the i32 LPC analysis; mirror that.
        let analysis: Vec<i64> = if obits == 33 {
            samples.iter().map(|s| s >> 1).collect()
        } else {
            samples.to_vec()
        };
        let all_coefs = lpc::calc_coefs(&analysis, max_order, opts.coeff_precision);
        for order in opts.min_order.max(1)..=max_order {
            let (coefs, shift) = &all_coefs[order - 1];
            if let Some(residual) = lpc_residual(samples, coefs, *shift) {
                consider(
                    &mut best,
                    SUBFRAME_LPC + (order - 1) as u32,
                    order,
                    wasted,
                    obits,
                    opts.coeff_precision,
                    *shift,
                    coefs.clone(),
                    residual,
                    opts,
                    n,
                );
            }
        }
    }

    match best {
        Some(plan) if plan.bits < header + n as u64 * obits as u64 => plan,
        _ => verbatim(samples.iter().map(|&s| s as i32).collect()),
    }
}

/// Write one planned subframe. `samples` are the wasted-shifted
/// values the plan was scored on; for 33 bps subframes they are the
/// full i64 side-channel values.
pub fn write(w: &mut BitWriter, plan: &Plan, samples: &[i64]) {
    w.put_bits(1, 0);
    w.put_bits(6, plan.type_code as u64);
    w.put_bits(1, u64::from(plan.wasted != 0));
    if plan.wasted > 0 {
        // Unary wasted count: `wasted - 1` zero bits followed by a
        // terminating one (FFmpeg: put_bits(pb, wasted, 1)); the
        // decoder counts the zeros and adds 1.
        w.put_bits(plan.wasted, 1);
    }
    if plan.type_code == SUBFRAME_CONSTANT {
        w.put_sbits(plan.obits, samples[0]);
        return;
    }
    if plan.type_code == SUBFRAME_VERBATIM {
        for &s in samples {
            w.put_sbits(plan.obits, s);
        }
        return;
    }
    for &s in &samples[..plan.order] {
        w.put_sbits(plan.obits, s);
    }
    if plan.type_code >= SUBFRAME_LPC {
        w.put_bits(4, (plan.coeff_precision - 1) as u64);
        w.put_sbits(5, plan.shift as i64);
        for &c in &plan.coefs {
            w.put_sbits(plan.coeff_precision, c as i64);
        }
    }
    let rice = plan.rice.as_ref().expect("coded subframe has a rice plan");
    w.put_bits(2, rice.method as u64);
    w.put_bits(4, rice.porder as u64);
    let blocksize = samples.len();
    let partitions = 1usize << rice.porder;
    let psize = blocksize / partitions;
    let mut index = plan.order;
    for (part, &param) in rice.params.iter().enumerate() {
        let end = ((part + 1) * psize).min(blocksize);
        match param {
            PartitionParam::Rice(k) => {
                w.put_bits(rice.param_bits(), k as u64);
                while index < end {
                    write_rice(w, plan.residual[index], k);
                    index += 1;
                }
            }
            PartitionParam::Escape(width) => {
                w.put_bits(rice.param_bits(), rice.escape_value() as u64);
                w.put_bits(5, width as u64);
                while index < end {
                    w.put_sbits(width, plan.residual[index] as i64);
                    index += 1;
                }
            }
        }
    }
}

/// Signed Rice/Golomb code (`set_sr_golomb_flac`): the zigzag value
/// in unary quotient plus `k` remainder bits.
fn write_rice(w: &mut BitWriter, value: i32, k: u32) {
    let u = zigzag(value);
    w.put_zero_bits((u >> k) as usize);
    w.put_bits(1, 1);
    if k > 0 {
        w.put_bits(k, (u & ((1u32 << k) - 1)) as u64);
    }
}

/// FFmpeg's `find_optimal_param` approximation, used only by the
/// stereo-mode estimate.
fn find_optimal_param(sum: u64, n: usize, max_param: u32) -> u32 {
    let n = n as u64;
    if sum <= n >> 1 {
        return 0;
    }
    let sum2 = sum - (n >> 1);
    let ratio = (sum2 / n).min(i32::MAX as u64) as u32;
    let k = if ratio == 0 {
        0
    } else {
        31 - ratio.leading_zeros()
    };
    k.min(max_param)
}

fn rice_encode_count(sum: u64, n: usize, k: u32) -> u64 {
    let n = n as u64;
    n * (k as u64 + 1) + ((sum.saturating_sub(n >> 1)) >> k)
}

/// Estimate the stereo decorrelation mode from second-order residual
/// magnitudes, mirroring `estimate_stereo_mode`. Returns 0
/// (independent), 1 (left/side), 2 (right/side) or 3 (mid/side).
pub fn estimate_stereo_mode(left: &[i64], right: &[i64], max_rice_param: u32) -> u32 {
    let n = left.len();
    let mut sum = [0u64; 4];
    for i in 2..n {
        let lt = left[i] - 2 * left[i - 1] + left[i - 2];
        let rt = right[i] - 2 * right[i - 1] + right[i - 2];
        sum[0] += lt.unsigned_abs();
        sum[1] += rt.unsigned_abs();
        sum[2] += ((lt + rt) >> 1).unsigned_abs();
        sum[3] += (lt - rt).unsigned_abs();
    }
    let mut bits = [0u64; 4];
    for i in 0..4 {
        let k = find_optimal_param(2 * sum[i], n, max_rice_param);
        bits[i] = rice_encode_count(2 * sum[i], n, k);
    }
    // Scores in FFmpeg order: indep, left/side, right/side, mid/side.
    let score = [
        bits[0] + bits[1],
        bits[0] + bits[3],
        bits[1] + bits[3],
        bits[2] + bits[3],
    ];
    let mut best = 0usize;
    for mode in 1..4 {
        if score[mode] < score[best] {
            best = mode;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_roundtrip_values() {
        assert_eq!(zigzag(0), 0);
        assert_eq!(zigzag(-1), 1);
        assert_eq!(zigzag(1), 2);
        assert_eq!(zigzag(-2), 3);
        assert_eq!(zigzag(2), 4);
    }

    #[test]
    fn signed_width_ranges() {
        for v in -1000..=1000i32 {
            let w = signed_width(v);
            let fits = |w: u32| -> bool {
                if w == 0 {
                    v == 0
                } else {
                    let lo = -(1i64 << (w - 1));
                    let hi = (1i64 << (w - 1)) - 1;
                    v as i64 >= lo && v as i64 <= hi
                }
            };
            assert!(fits(w), "v={v} w={w}");
            if w > 0 {
                // One bit narrower must not fit (minimality), except
                // that width is allowed to be 0 only for v == 0.
                assert!(!fits(w - 1) || w == 1 && v == -1, "v={v} w={w}");
            }
        }
        assert_eq!(signed_width(0), 0);
        assert_eq!(signed_width(-1), 1);
        assert_eq!(signed_width(-128), 8);
        assert_eq!(signed_width(-129), 9);
    }

    #[test]
    fn fixed_residual_orders() {
        // Quadratic signal: order-2 residuals are the constant
        // second difference (2), order-3 residuals are zero.
        let samples: Vec<i64> = (0..32).map(|i| i * i).collect();
        let res = fixed_residual(&samples, 2).unwrap();
        assert!(res[2..].iter().all(|&r| r == 2));
        let res = fixed_residual(&samples, 3).unwrap();
        assert!(res[3..].iter().all(|&r| r == 0));
        // Linear signal: order-1 residuals are the constant first
        // difference (3), order-2 residuals are zero.
        let samples: Vec<i64> = (0..32).map(|i| 3 * i - 7).collect();
        let res = fixed_residual(&samples, 1).unwrap();
        assert!(res[1..].iter().all(|&r| r == 3));
        let res = fixed_residual(&samples, 2).unwrap();
        assert!(res[2..].iter().all(|&r| r == 0));
        // Overflow of the residual range is rejected.
        let samples = vec![i32::MAX as i64, i32::MIN as i64 + 1, 0, 0, 0, 0];
        assert!(fixed_residual(&samples, 1).is_none());
    }

    #[test]
    fn wasted_bits_detection() {
        assert_eq!(wasted_bits(&[16, 32, -48, 0], 16), 4);
        assert_eq!(wasted_bits(&[16, 31], 16), 0);
        assert_eq!(wasted_bits(&[0, 0, 0], 16), 0);
        // Capped to leave at least one bit.
        assert_eq!(wasted_bits(&[-32768, 0], 16), 15);
    }

    #[test]
    fn escape_partition_wins_for_outlier() {
        // Large varied residuals: literal escape beats any Rice
        // order (method 0 caps the Rice parameter at 14).
        let residual: Vec<i32> = (0..128)
            .map(|i| {
                (((i as u32).wrapping_mul(2654435761) >> 8) % 200_000_000) as i32 - 100_000_000
            })
            .collect();
        assert!(residual.iter().all(|&r| r.abs() > 1_000_000));
        let (plan, _) = choose_rice(&residual, 0, 128, 0, 0, 0).expect("Rice plan");
        assert!(
            matches!(plan.params[0], PartitionParam::Escape(_)),
            "{:?}",
            plan.params
        );
    }

    #[test]
    fn escape_partition_width_fits_five_bits() {
        let samples: Vec<i64> = [vec![0i64; 8], vec![i32::MAX as i64; 8]].concat();
        let opts = SubframeOptions {
            lpc_type: LpcType::None,
            min_order: 0,
            max_order: 0,
            min_partition: 1,
            max_partition: 1,
            coeff_precision: 15,
        };
        let planned = plan(&samples, 32, 0, &opts, false);
        let rice = planned.rice.as_ref().expect("Rice plan");
        assert!(
            rice.params
                .iter()
                .all(|param| !matches!(param, PartitionParam::Escape(width) if *width > 31)),
            "{:?}",
            rice.params
        );
        assert!(
            matches!(rice.params[1], PartitionParam::Rice(_)),
            "{:?}",
            rice.params
        );
    }

    #[test]
    fn partition_fallback_uses_rfc_compatible_order() {
        for (blocksize, pred_order) in [(17usize, 2usize), (16, 4)] {
            let samples: Vec<i64> = (0..blocksize).map(|i| (i * i) as i64).collect();
            let opts = SubframeOptions {
                lpc_type: LpcType::Fixed,
                min_order: pred_order,
                max_order: pred_order,
                min_partition: 2,
                max_partition: 2,
                coeff_precision: 15,
            };
            let planned = plan(&samples, 16, 0, &opts, false);
            let rice = planned.rice.as_ref().expect("Rice plan");
            let partitions = 1usize << rice.porder;
            assert_eq!(blocksize % partitions, 0);
            assert!(blocksize / partitions > pred_order);
            assert_eq!(rice.porder, 0);
        }
    }

    #[test]
    fn stereo_estimate_prefers_mid_side_for_correlated() {
        let left: Vec<i64> = (0..256).map(|i| (i * i % 97) as i64 * 10 - 480).collect();
        // Identical channels: modes 1/2/3 tie (zero side channel);
        // FFmpeg's strict-< scan keeps the first minimum, mode 1.
        assert_eq!(estimate_stereo_mode(&left, &left, 14), 1);
        // Negated channels: the mid channel is all zero, so mid/side wins.
        let neg: Vec<i64> = left.iter().map(|v| -v).collect();
        assert_eq!(estimate_stereo_mode(&left, &neg, 14), 3);
    }
}
