//! Two-loop quantizer search and trellis sectioner, ported from FFmpeg
//! `libavcodec/aaccoder_twoloop.h` (`search_for_quantizers_twoloop`) and
//! `libavcodec/aaccoder_trellis.h` (`codebook_trellis_rate`).
//!
//! The PNS branches follow the reference (`can_pns`, the noise-band bit
//! estimate and the "zero the least-spread overdistorted bands" block);
//! intensity-stereo branches are not part of the quantizer.  Everything else
//! follows the reference line by line (including its quirks, which are
//! commented where they matter).

use crate::bitwriter::BitWriter;
use crate::coder::{PsyBand, SingleChannelElement};
use crate::pns::NOISE_LOW_LIMIT;
use crate::quant::{
    ROUND_STANDARD, abs_pow34, band_template, coef2minsf, find_form_factor, find_max_val,
    find_min_book, quantize_band_cost,
};
use crate::tables::{
    AAC_CB_IN_MAP, AAC_CB_OUT_MAP, RUN_VALUE_BITS_LONG, RUN_VALUE_BITS_SHORT, SCALE_DIFF_ZERO,
    SCALE_DIV_512, SCALE_MAX_DIFF, SCALE_MAX_POS, SCALE_ONE_POS, SCALEFACTOR_BITS,
};

/// Total number of codebooks including the special ones (`CB_TOT_ALL`).
const CB_TOT_ALL: usize = 15;

/// `run_value_bits[num_windows == 8][run]`.
fn run_value_bits(short: bool, run: usize) -> u8 {
    if short {
        RUN_VALUE_BITS_SHORT[run]
    } else {
        RUN_VALUE_BITS_LONG[run]
    }
}

/// `ff_pns_bits`: cost of changing codebooks into (or out of) a noise band.
fn pns_bits(sce: &SingleChannelElement, w: usize, g: usize) -> i32 {
    if g == 0 || sce.zeroes[w * 16 + g - 1] == 0 || sce.can_pns[w * 16 + g - 1] == 0 {
        9
    } else {
        5
    }
}

/// One node of the trellis path (`TrellisBandCodingPath`).
#[derive(Debug, Clone, Copy)]
struct TrellisPath {
    prev_idx: i32,
    cost: f32,
    run: usize,
}

impl Default for TrellisPath {
    fn default() -> Self {
        Self {
            prev_idx: -1,
            cost: 0.0,
            run: 0,
        }
    }
}

/// `codebook_trellis_rate`: choose section boundaries and codebooks for one
/// window group, writing the section data to `bw` and updating
/// `sce.zeroes`/`sce.band_type`.
pub fn codebook_trellis_rate(
    bw: &mut BitWriter,
    sce: &mut SingleChannelElement,
    win: usize,
    group_len: usize,
) {
    const MAX_SFB: usize = 50;
    // path[swb][cb]: the best path ending at band `swb` with codebook `cb`.
    let mut path = [[TrellisPath::default(); CB_TOT_ALL]; MAX_SFB];
    let max_sfb = sce.max_sfb;
    debug_assert!(max_sfb < MAX_SFB);
    let run_bits = if sce.num_windows == 1 { 5 } else { 3 };
    let run_esc = (1 << run_bits) - 1;
    let short = sce.num_windows == 8;
    let mut next_minbits = f32::INFINITY;
    let mut next_mincb = 0usize;

    let mut scoefs = [0.0f32; 1024];
    abs_pow34(&mut scoefs, &sce.coeffs);

    let mut start = win * 128;
    for cb in 0..CB_TOT_ALL {
        path[0][cb] = TrellisPath {
            prev_idx: -1,
            cost: (run_bits + 4) as f32,
            run: 0,
        };
    }
    for swb in 0..max_sfb {
        let size = sce.swb_sizes[swb] as usize;
        if sce.zeroes[win * 16 + swb] != 0 {
            let mut cost_stay_here = path[swb][0].cost;
            let cost_get_here = next_minbits + (run_bits + 4) as f32;
            if run_value_bits(short, path[swb][0].run)
                != run_value_bits(short, path[swb][0].run + 1)
            {
                cost_stay_here += run_bits as f32;
            }
            if cost_get_here < cost_stay_here {
                path[swb + 1][0] = TrellisPath {
                    prev_idx: next_mincb as i32,
                    cost: cost_get_here,
                    run: 1,
                };
            } else {
                path[swb + 1][0] = TrellisPath {
                    prev_idx: 0,
                    cost: cost_stay_here,
                    run: path[swb][0].run + 1,
                };
            }
            next_minbits = path[swb + 1][0].cost;
            next_mincb = 0;
            for cb in 1..CB_TOT_ALL {
                path[swb + 1][cb] = TrellisPath {
                    prev_idx: -1,
                    cost: 61450.0,
                    run: 0,
                };
            }
        } else {
            let minbits = next_minbits;
            let mincb = next_mincb;
            let startcb = AAC_CB_IN_MAP[sce.band_type[win * 16 + swb] as usize] as usize;
            next_minbits = f32::INFINITY;
            next_mincb = 0;
            for cb in 0..startcb {
                path[swb + 1][cb] = TrellisPath {
                    prev_idx: -1,
                    cost: 61450.0,
                    run: 0,
                };
            }
            for cb in startcb..CB_TOT_ALL {
                let mut bits = 0.0f32;
                if cb >= 12 && sce.band_type[win * 16 + swb] != AAC_CB_OUT_MAP[cb] {
                    path[swb + 1][cb] = TrellisPath {
                        prev_idx: -1,
                        cost: 61450.0,
                        run: 0,
                    };
                    continue;
                }
                for w in 0..group_len {
                    let off = start + w * 128;
                    let bc = band_template(
                        None,
                        &sce.coeffs[off..],
                        &scoefs[off..],
                        size,
                        sce.sf_idx[win * 16 + swb],
                        AAC_CB_OUT_MAP[cb],
                        0.0,
                        f32::INFINITY,
                        ROUND_STANDARD,
                    );
                    bits += bc.bits as f32;
                }
                let mut cost_stay_here = path[swb][cb].cost + bits;
                let cost_get_here = minbits + bits + (run_bits + 4) as f32;
                if run_value_bits(short, path[swb][cb].run)
                    != run_value_bits(short, path[swb][cb].run + 1)
                {
                    cost_stay_here += run_bits as f32;
                }
                if cost_get_here < cost_stay_here {
                    path[swb + 1][cb] = TrellisPath {
                        prev_idx: mincb as i32,
                        cost: cost_get_here,
                        run: 1,
                    };
                } else {
                    path[swb + 1][cb] = TrellisPath {
                        prev_idx: cb as i32,
                        cost: cost_stay_here,
                        run: path[swb][cb].run + 1,
                    };
                }
                if path[swb + 1][cb].cost < next_minbits {
                    next_minbits = path[swb + 1][cb].cost;
                    next_mincb = cb;
                }
            }
        }
        start += size;
    }

    // Convert the backward-linked path into a stack.
    let mut idx = 0usize;
    for cb in 1..CB_TOT_ALL {
        if path[max_sfb][cb].cost < path[max_sfb][idx].cost {
            idx = cb;
        }
    }
    let mut ppos = max_sfb;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    while ppos > 0 {
        let cb = idx;
        let run = path[ppos][cb].run;
        stack.push((run, cb));
        idx = path[ppos - run + 1][cb].prev_idx as usize;
        ppos -= run;
    }
    // Perform the actual band info encoding.
    let mut start = 0usize;
    for &(run, cb) in stack.iter().rev() {
        let out_cb = AAC_CB_OUT_MAP[cb];
        bw.put_bits(4, out_cb as u32);
        let mut count = run;
        for _ in 0..count {
            sce.zeroes[win * 16 + start] = u8::from(out_cb == 0);
            sce.band_type[win * 16 + start] = out_cb;
            start += 1;
        }
        while count >= run_esc {
            bw.put_bits(run_bits, run_esc as u32);
            count -= run_esc;
        }
        bw.put_bits(run_bits, count as u32);
    }
}

/// `search_for_quantizers_twoloop` (`aaccoder_twoloop.h`).
///
/// `pns` mirrors `s->options.pns`: it gates the noise-band bit estimate and
/// the band-zeroing pass, which rely on `can_pns` from
/// [`crate::pns::mark_pns`].
#[allow(clippy::too_many_arguments)]
pub fn search_for_quantizers_twoloop(
    sce: &mut SingleChannelElement,
    psy: &[PsyBand; 128],
    lambda: f32,
    bit_rate: i64,
    sample_rate: u32,
    channels: usize,
    bandwidth: u32,
    psy_alloc: i32,
    pns: bool,
) {
    let mut destbits = (bit_rate as f64 * 1024.0 / sample_rate as f64 / channels as f64
        * (lambda / 120.0) as f64) as i32;
    let mut toomanybits;
    let mut toofewbits;

    // rdlambda controls the maximum tolerated distortion.
    let rdlambda = (2.0 * 120.0 / lambda).clamp(0.0625, 16.0).sqrt();
    let nzslope = 1.5f32;
    let rdmin = 0.03125f32;
    let rdmax = 1.0f32;

    // The reference computes an offset for the initial scalers from lambda and
    // then discards it in ABR mode.
    let sfoffs = 0.0f32;

    let mut nzs = [0i8; 128];
    let mut minsf = [0i32; 128];
    let mut maxsf = [SCALE_MAX_POS; 128];
    let mut dists = [0.0f32; 128];
    let mut qenergies = [0.0f32; 128];
    let mut uplims = [0.0f32; 128];
    let mut euplims = [0.0f32; 128];
    let mut energies = [0.0f32; 128];
    let mut maxvals = [0.0f32; 128];

    // zeroscale controls a multiplier of the threshold.
    let zeroscale = if lambda > 120.0 {
        ((120.0 / lambda).powf(0.25)).clamp(0.0625, 1.0)
    } else {
        1.0
    };

    if psy_alloc >= 0 {
        destbits = (psy_alloc as f32 * (lambda / 120.0)) as i32;
    }

    // ABR branch (the only rate-control mode implemented here).
    toomanybits = destbits + destbits / 8;
    toofewbits = destbits - destbits / 8;

    // Bands above the coding bandwidth are zeroed.
    let wlen = 1024 / sce.num_windows;
    let cutoff = bandwidth as usize * 2 * wlen / sample_rate as usize;
    // PNS only considers bands above NOISE_LOW_LIMIT.
    let pns_start_pos = NOISE_LOW_LIMIT as usize * 2 * wlen / sample_rate as usize;

    destbits = destbits.min(5800);
    toomanybits = toomanybits.min(5800);
    toofewbits = toofewbits.min(5800);

    // Determine zero bands and upper distortion limits.
    let mut allz = false;
    let num_windows = sce.num_windows;
    let num_swb = sce.num_swb;
    // Energy-to-threshold ranking of noise candidates, for the PNS zeroing
    // pass below.
    let mut spread_thr_r = [0.0f32; 128];
    let mut min_spread_thr_r = -1.0f32;
    let mut max_spread_thr_r = -1.0f32;
    let mut w = 0;
    while w < num_windows {
        let gl = sce.group_len[w] as usize;
        let mut start = 0usize;
        for g in 0..num_swb {
            let mut nz = 0;
            let mut uplim = 0.0f32;
            let mut energy = 0.0f32;
            let mut spread = 0.0f32;
            for w2 in 0..gl {
                let band = &psy[(w + w2) * 16 + g];
                if start >= cutoff
                    || band.energy <= band.threshold * zeroscale
                    || band.threshold == 0.0
                {
                    sce.zeroes[(w + w2) * 16 + g] = 1;
                    continue;
                }
                nz += 1;
            }
            if nz != 0 {
                let mut nz2 = 0;
                for w2 in 0..gl {
                    let band = &psy[(w + w2) * 16 + g];
                    if band.energy <= band.threshold * zeroscale || band.threshold == 0.0 {
                        continue;
                    }
                    uplim += band.threshold;
                    energy += band.energy;
                    spread += band.spread;
                    nz2 += 1;
                }
                nz = nz2;
            }
            uplims[w * 16 + g] = uplim;
            energies[w * 16 + g] = energy;
            nzs[w * 16 + g] = nz;
            sce.zeroes[w * 16 + g] = u8::from(nz == 0);
            allz |= nz != 0;
            if nz != 0 && sce.can_pns[w * 16 + g] != 0 {
                spread_thr_r[w * 16 + g] = energy * nz as f32 / (uplim * spread);
                if min_spread_thr_r < 0.0 {
                    min_spread_thr_r = spread_thr_r[w * 16 + g];
                    max_spread_thr_r = spread_thr_r[w * 16 + g];
                } else {
                    min_spread_thr_r = min_spread_thr_r.min(spread_thr_r[w * 16 + g]);
                    max_spread_thr_r = max_spread_thr_r.max(spread_thr_r[w * 16 + g]);
                }
            }
            start += sce.swb_sizes[g] as usize;
        }
        w += gl;
    }

    // Compute initial scalers.
    let mut minscaler: i32 = 65535;
    let mut w = 0;
    while w < num_windows {
        for g in 0..num_swb {
            if sce.zeroes[w * 16 + g] != 0 {
                sce.sf_idx[w * 16 + g] = SCALE_ONE_POS;
                continue;
            }
            // log2f-to-distortion ratio is technically 2, but a lower ratio
            // is more robust as offsets are applied.
            sce.sf_idx[w * 16 + g] = (SCALE_ONE_POS as f32
                + 1.75 * (uplims[w * 16 + g].max(0.00125) / sce.swb_sizes[g] as f32).log2()
                + sfoffs)
                .clamp(60.0, SCALE_MAX_POS as f32) as i32;
            minscaler = minscaler.min(sce.sf_idx[w * 16 + g]);
        }
        w += sce.group_len[w] as usize;
    }

    // Clip.
    minscaler = minscaler.clamp(SCALE_ONE_POS - SCALE_DIV_512, SCALE_MAX_POS - SCALE_DIV_512);
    let mut w = 0;
    while w < num_windows {
        for g in 0..num_swb {
            if sce.zeroes[w * 16 + g] == 0 {
                sce.sf_idx[w * 16 + g] =
                    sce.sf_idx[w * 16 + g].clamp(minscaler, minscaler + SCALE_MAX_DIFF - 1);
            }
        }
        w += sce.group_len[w] as usize;
    }

    if !allz {
        return;
    }

    let mut scoefs = [0.0f32; 1024];
    abs_pow34(&mut scoefs, &sce.coeffs);

    let mut w = 0;
    while w < num_windows {
        let mut start = w * 128;
        for g in 0..num_swb {
            maxvals[w * 16 + g] = find_max_val(
                sce.group_len[w] as usize,
                sce.swb_sizes[g] as usize,
                &scoefs[start..],
            );
            if maxvals[w * 16 + g] > 0.0 {
                let minsfidx = coef2minsf(maxvals[w * 16 + g]) as i32;
                for w2 in 0..sce.group_len[w] as usize {
                    minsf[(w + w2) * 16 + g] = minsfidx;
                }
            }
            start += sce.swb_sizes[g] as usize;
        }
        w += sce.group_len[w] as usize;
    }

    // Scale uplims to match rate distortion to quality: deprioritize noisy
    // bands and prioritize tonal ones using the maxval-energy ratio.
    euplims.copy_from_slice(&uplims);
    let mut w = 0;
    while w < num_windows {
        let gl = sce.group_len[w] as usize;
        // The psy already prioritizes transients to some extent.
        let de_psy_factor = if num_windows > 1 {
            8.0 / gl as f32
        } else {
            1.0
        };
        let mut start = w * 128;
        for g in 0..num_swb {
            if nzs[g] > 0 {
                let cleanup_factor =
                    ((start as f32 / (cutoff as f32 * 0.75)).clamp(1.0, 2.0)).powi(2);
                let mut energy2uplim = find_form_factor(
                    gl,
                    sce.swb_sizes[g] as usize,
                    uplims[w * 16 + g]
                        / (nzs[g] as f32 * sce.swb_sizes[w.min(sce.swb_sizes.len() - 1)] as f32),
                    &sce.coeffs[start..],
                    nzslope * cleanup_factor,
                );
                energy2uplim *= de_psy_factor;
                // In ABR, prioritize less and let rate control do its thing.
                energy2uplim = energy2uplim.sqrt();
                let energy2uplim = energy2uplim.clamp(0.015625, 1.0);
                uplims[w * 16 + g] *= (rdlambda * energy2uplim).clamp(rdmin, rdmax) * gl as f32;

                let mut energy2uplim = find_form_factor(
                    gl,
                    sce.swb_sizes[g] as usize,
                    uplims[w * 16 + g]
                        / (nzs[g] as f32 * sce.swb_sizes[w.min(sce.swb_sizes.len() - 1)] as f32),
                    &sce.coeffs[start..],
                    2.0,
                );
                energy2uplim *= de_psy_factor;
                energy2uplim = energy2uplim.sqrt();
                let energy2uplim = energy2uplim.clamp(0.015625, 1.0);
                euplims[w * 16 + g] *= (rdlambda * energy2uplim * gl as f32).clamp(0.5, 1.0);
            }
            start += sce.swb_sizes[g] as usize;
        }
        w += gl;
    }

    // Perform the two-loop search.
    let mut its = 0;
    let maxits = 30;
    loop {
        let mut fflag;
        let mut tbits;
        // Inner loop - quantize spectrum to fit into given number of bits.
        let mut qstep = if its > 0 { 1 } else { 32 };
        let mut recomprd = false;
        loop {
            let mut changed = false;
            let mut prev: i32 = -1;
            tbits = 0;
            let mut w = 0;
            while w < num_windows {
                let gl = sce.group_len[w] as usize;
                let mut start = w * 128;
                for g in 0..num_swb {
                    let mut bits = 0i32;
                    if sce.zeroes[w * 16 + g] != 0 || sce.sf_idx[w * 16 + g] >= 218 {
                        start += sce.swb_sizes[g] as usize;
                        if pns && sce.can_pns[w * 16 + g] != 0 {
                            // PNS isn't free.
                            tbits += pns_bits(sce, w, g);
                        }
                        continue;
                    }
                    let cb = find_min_book(maxvals[w * 16 + g], sce.sf_idx[w * 16 + g]);
                    let mut dist = 0.0f32;
                    let mut qenergy = 0.0f32;
                    for w2 in 0..gl {
                        let off = start + w2 * 128;
                        let bc = quantize_band_cost(
                            &sce.coeffs[off..],
                            &scoefs[off..],
                            sce.swb_sizes[g] as usize,
                            sce.sf_idx[w * 16 + g],
                            cb,
                            1.0,
                            f32::INFINITY,
                        );
                        bits += bc.bits;
                        dist += bc.cost;
                        qenergy += bc.energy;
                    }
                    dists[w * 16 + g] = dist - bits as f32;
                    qenergies[w * 16 + g] = qenergy;
                    if prev != -1 {
                        let sfdiff = (sce.sf_idx[w * 16 + g] - prev + SCALE_DIFF_ZERO)
                            .clamp(0, 2 * SCALE_MAX_DIFF);
                        bits += SCALEFACTOR_BITS[sfdiff as usize] as i32;
                    }
                    tbits += bits;
                    start += sce.swb_sizes[g] as usize;
                    prev = sce.sf_idx[w * 16 + g];
                }
                w += gl;
            }
            if tbits > toomanybits {
                recomprd = true;
                for i in 0..128 {
                    if sce.sf_idx[i] < SCALE_MAX_POS - SCALE_DIV_512 {
                        let maxsf_i = if tbits > 5800 {
                            SCALE_MAX_POS
                        } else {
                            maxsf[i]
                        };
                        let new_sf = maxsf_i.min(sce.sf_idx[i] + qstep);
                        if new_sf != sce.sf_idx[i] {
                            sce.sf_idx[i] = new_sf;
                            changed = true;
                        }
                    }
                }
            } else if tbits < toofewbits {
                recomprd = true;
                for i in 0..128 {
                    if sce.sf_idx[i] > SCALE_ONE_POS {
                        let new_sf = minsf[i].max(SCALE_ONE_POS).max(sce.sf_idx[i] - qstep);
                        if new_sf != sce.sf_idx[i] {
                            sce.sf_idx[i] = new_sf;
                            changed = true;
                        }
                    }
                }
            }
            qstep >>= 1;
            if qstep == 0 && tbits > toomanybits && sce.sf_idx[0] < 217 && changed {
                qstep = 1;
            }
            if qstep == 0 {
                break;
            }
        }

        let mut overdist = true;
        fflag = tbits < toofewbits;
        let mut i = 0;
        while i < 2 && (overdist || recomprd) {
            if recomprd {
                // Must recompute distortion.
                let mut prev: i32 = -1;
                tbits = 0;
                let mut w = 0;
                while w < num_windows {
                    let gl = sce.group_len[w] as usize;
                    let mut start = w * 128;
                    for g in 0..num_swb {
                        let mut bits = 0i32;
                        if sce.zeroes[w * 16 + g] != 0 || sce.sf_idx[w * 16 + g] >= 218 {
                            start += sce.swb_sizes[g] as usize;
                            if pns && sce.can_pns[w * 16 + g] != 0 {
                                // PNS isn't free.
                                tbits += pns_bits(sce, w, g);
                            }
                            continue;
                        }
                        let cb = find_min_book(maxvals[w * 16 + g], sce.sf_idx[w * 16 + g]);
                        let mut dist = 0.0f32;
                        let mut qenergy = 0.0f32;
                        for w2 in 0..gl {
                            let off = start + w2 * 128;
                            let bc = quantize_band_cost(
                                &sce.coeffs[off..],
                                &scoefs[off..],
                                sce.swb_sizes[g] as usize,
                                sce.sf_idx[w * 16 + g],
                                cb,
                                1.0,
                                f32::INFINITY,
                            );
                            bits += bc.bits;
                            dist += bc.cost;
                            qenergy += bc.energy;
                        }
                        dists[w * 16 + g] = dist - bits as f32;
                        qenergies[w * 16 + g] = qenergy;
                        if prev != -1 {
                            let sfdiff = (sce.sf_idx[w * 16 + g] - prev + SCALE_DIFF_ZERO)
                                .clamp(0, 2 * SCALE_MAX_DIFF);
                            bits += SCALEFACTOR_BITS[sfdiff as usize] as i32;
                        }
                        tbits += bits;
                        start += sce.swb_sizes[g] as usize;
                        prev = sce.sf_idx[w * 16 + g];
                    }
                    w += gl;
                }
            }
            if i == 0 && pns && its > maxits / 2 && tbits > toofewbits {
                let mut maxoverdist = 0.0f32;
                let ovrfactor = 1.0 + (maxits - its) as f32 * 16.0 / maxits as f32;
                overdist = false;
                recomprd = false;
                let mut w = 0;
                while w < num_windows {
                    for g in 0..num_swb {
                        let idx = w * 16 + g;
                        if sce.zeroes[idx] == 0
                            && sce.sf_idx[idx] > SCALE_ONE_POS
                            && dists[idx] > uplims[idx] * ovrfactor
                        {
                            maxoverdist =
                                maxoverdist.max(dists[idx] / uplims[idx].max(euplims[idx]));
                            overdist = true;
                        }
                    }
                    w += sce.group_len[w] as usize;
                }
                if overdist {
                    // Overdistorted bands exist: trade them for zeroes (that
                    // can become noise), lowest spread-energy rank first.
                    let mut minspread = max_spread_thr_r;
                    let mut maxspread = min_spread_thr_r;
                    let mut zeroable = 0usize;
                    let mut zeroed = 0usize;
                    let mut w = 0;
                    while w < num_windows {
                        let mut start = 0usize;
                        for g in 0..num_swb {
                            let idx = w * 16 + g;
                            if start >= pns_start_pos
                                && sce.zeroes[idx] == 0
                                && sce.can_pns[idx] != 0
                            {
                                minspread = minspread.min(spread_thr_r[idx]);
                                maxspread = maxspread.max(spread_thr_r[idx]);
                                zeroable += 1;
                            }
                            start += sce.swb_sizes[g] as usize;
                        }
                        w += sce.group_len[w] as usize;
                    }
                    let mut zspread = (maxspread - minspread) * 0.0125 + minspread;
                    // Don't PNS everything even if allowed: a fraction of the
                    // spread range depending on how starved for bits we are,
                    // further PNS is left to search_for_pns.
                    zspread = (min_spread_thr_r * 8.0).min(zspread).min(
                        ((toomanybits - tbits) as f32 * min_spread_thr_r
                            + (tbits - toofewbits) as f32 * max_spread_thr_r)
                            / (toomanybits - toofewbits + 1) as f32,
                    );
                    let maxzeroed =
                        zeroable.min(1usize.max((zeroable * its + maxits - 1) / (2 * maxits)));
                    for zloop in 0..2 {
                        // Two passes: first distorted stuff, then anything viable.
                        let loopovrfactor = if zloop != 0 { 1.0 } else { ovrfactor };
                        let loopminsf = if zloop != 0 {
                            SCALE_ONE_POS - SCALE_DIV_512
                        } else {
                            SCALE_ONE_POS
                        };
                        let mut g = num_swb - 1;
                        while g > 0 && zeroed < maxzeroed {
                            if (sce.swb_offset[g] as usize) < pns_start_pos {
                                g -= 1;
                                continue;
                            }
                            let mut w = 0;
                            while w < num_windows {
                                let idx = w * 16 + g;
                                let mcb = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                                if sce.zeroes[idx] == 0
                                    && sce.can_pns[idx] != 0
                                    && spread_thr_r[idx] <= zspread
                                    && sce.sf_idx[idx] > loopminsf
                                    && (dists[idx] > loopovrfactor * uplims[idx]
                                        || mcb == 0
                                        || (mcb <= 1 && dists[idx] > uplims[idx].min(euplims[idx])))
                                {
                                    sce.zeroes[idx] = 1;
                                    sce.band_type[idx] = 0;
                                    zeroed += 1;
                                }
                                w += sce.group_len[w] as usize;
                            }
                            g -= 1;
                        }
                    }
                    if zeroed > 0 {
                        recomprd = true;
                        fflag = true;
                    }
                } else {
                    overdist = false;
                }
            }
            i += 1;
        }

        let mut minscaler = SCALE_MAX_POS;
        let mut w = 0;
        while w < num_windows {
            for g in 0..num_swb {
                if sce.zeroes[w * 16 + g] == 0 {
                    minscaler = minscaler.min(sce.sf_idx[w * 16 + g]);
                }
            }
            w += sce.group_len[w] as usize;
        }
        minscaler = minscaler.clamp(SCALE_ONE_POS - SCALE_DIV_512, SCALE_MAX_POS - SCALE_DIV_512);
        let mut nminscaler = minscaler;

        let mut prev: i32 = -1;
        let mut w = 0;
        while w < num_windows {
            let gl = sce.group_len[w] as usize;
            // Start with big steps, end up fine-tuning.
            let depth = if its > maxits / 2 {
                if its > maxits * 2 / 3 { 1 } else { 3 }
            } else {
                10
            };
            let edepth = depth + 2;
            let mut uplmax = its as f32 / (maxits as f32 * 0.25) + 1.0;
            uplmax *= if tbits > destbits {
                (2.0f32).min(tbits as f32 / destbits.max(1) as f32)
            } else {
                1.0
            };
            let mut start = w * 128;
            for g in 0..num_swb {
                let idx = w * 16 + g;
                let prevsc = sce.sf_idx[idx];
                if prev < 0 && sce.zeroes[idx] == 0 {
                    prev = sce.sf_idx[0];
                }
                if sce.zeroes[idx] == 0 {
                    let cmb = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                    let mindeltasf = (prev - SCALE_MAX_DIFF).max(0);
                    let maxdeltasf = (prev + SCALE_MAX_DIFF).min(SCALE_MAX_POS - SCALE_DIV_512);
                    if (cmb == 0 || dists[idx] > uplims[idx])
                        && sce.sf_idx[idx] > mindeltasf.max(minsf[idx])
                    {
                        // Try to make sure there is some energy in every
                        // non-zero band.  Forcibly imbalanced on purpose.
                        let mut k = 0;
                        while k < edepth && sce.sf_idx[idx] > mindeltasf {
                            let mb = find_min_book(maxvals[idx], sce.sf_idx[idx] - 1);
                            let cb = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                            let mut bits = 0i32;
                            if cb == 0 {
                                maxsf[idx] = (sce.sf_idx[idx] - 1).min(maxsf[idx]);
                            } else if k >= depth && dists[idx] < euplims[idx] {
                                break;
                            }
                            // !g is the DC band: quantization error there
                            // creates horrible intermodulation distortion.
                            if g == 0 && num_windows > 1 && dists[idx] >= euplims[idx] {
                                maxsf[idx] = sce.sf_idx[idx].min(maxsf[idx]);
                            }
                            let mut dist = 0.0f32;
                            let mut qenergy = 0.0f32;
                            for w2 in 0..gl {
                                let off = start + w2 * 128;
                                let bc = quantize_band_cost(
                                    &sce.coeffs[off..],
                                    &scoefs[off..],
                                    sce.swb_sizes[g] as usize,
                                    sce.sf_idx[idx] - 1,
                                    cb,
                                    1.0,
                                    f32::INFINITY,
                                );
                                bits += bc.bits;
                                dist += bc.cost;
                                qenergy += bc.energy;
                            }
                            sce.sf_idx[idx] -= 1;
                            dists[idx] = dist - bits as f32;
                            qenergies[idx] = qenergy;
                            if mb != 0
                                && (sce.sf_idx[idx] < mindeltasf
                                    || (dists[idx] < (uplmax * uplims[idx]).min(euplims[idx])
                                        && (qenergies[idx] - energies[idx]).abs() < euplims[idx]))
                            {
                                break;
                            }
                            k += 1;
                        }
                    } else if tbits > toofewbits
                        && sce.sf_idx[idx] < maxdeltasf.min(maxsf[idx])
                        && dists[idx] < euplims[idx].min(uplims[idx])
                        && (qenergies[idx] - energies[idx]).abs() < euplims[idx]
                    {
                        // Over target: save bits for more important stuff.
                        let mut k = 0;
                        while k < depth && sce.sf_idx[idx] < maxdeltasf {
                            let cb = find_min_book(maxvals[idx], sce.sf_idx[idx] + 1);
                            if cb > 0 {
                                let mut dist = 0.0f32;
                                let mut qenergy = 0.0f32;
                                let bits = 0i32;
                                for w2 in 0..gl {
                                    let off = start + w2 * 128;
                                    let bc = quantize_band_cost(
                                        &sce.coeffs[off..],
                                        &scoefs[off..],
                                        sce.swb_sizes[g] as usize,
                                        sce.sf_idx[idx] + 1,
                                        cb,
                                        1.0,
                                        f32::INFINITY,
                                    );
                                    dist += bc.cost;
                                    qenergy += bc.energy;
                                }
                                dist -= bits as f32;
                                if dist < euplims[idx].min(uplims[idx]) {
                                    sce.sf_idx[idx] += 1;
                                    dists[idx] = dist;
                                    qenergies[idx] = qenergy;
                                } else {
                                    break;
                                }
                            } else {
                                maxsf[idx] = sce.sf_idx[idx].min(maxsf[idx]);
                                break;
                            }
                            k += 1;
                        }
                    }
                    sce.sf_idx[idx] = sce.sf_idx[idx].clamp(mindeltasf, maxdeltasf);
                    if sce.sf_idx[idx] != prevsc {
                        fflag = true;
                    }
                    nminscaler = nminscaler.min(sce.sf_idx[idx]);
                    sce.band_type[idx] = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                }
                start += sce.swb_sizes[g] as usize;
            }
            w += gl;
        }
        let _ = nminscaler;

        // SF difference limit violation risk.  Must re-clamp.
        let mut prev: i32 = -1;
        let mut w = 0;
        while w < num_windows {
            for g in 0..num_swb {
                let idx = w * 16 + g;
                if sce.zeroes[idx] == 0 {
                    let prevsf = sce.sf_idx[idx];
                    if prev < 0 {
                        prev = prevsf;
                    }
                    sce.sf_idx[idx] =
                        sce.sf_idx[idx].clamp(prev - SCALE_MAX_DIFF, prev + SCALE_MAX_DIFF);
                    sce.band_type[idx] = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                    prev = sce.sf_idx[idx];
                    if !fflag && prevsf != sce.sf_idx[idx] {
                        fflag = true;
                    }
                }
            }
            w += sce.group_len[w] as usize;
        }

        its += 1;
        if !(fflag && its < maxits) {
            break;
        }
    }

    // Scout out next non-zero bands.
    let nextband = init_nextband_map(sce);

    let mut prev: i32 = -1;
    let mut w = 0;
    while w < num_windows {
        // Make sure proper codebooks are set.
        for g in 0..num_swb {
            let idx = w * 16 + g;
            if sce.zeroes[idx] == 0 {
                sce.band_type[idx] = find_min_book(maxvals[idx], sce.sf_idx[idx]);
                if sce.band_type[idx] == 0 {
                    if !sfdelta_can_remove_band(sce, &nextband, prev, idx) {
                        // Cannot zero out, make sure it's not attempted.
                        sce.band_type[idx] = 1;
                    } else {
                        sce.zeroes[idx] = 1;
                        sce.band_type[idx] = 0;
                    }
                }
            } else {
                sce.band_type[idx] = 0;
            }
            // Check that there's no SF delta range violation.
            if sce.zeroes[idx] == 0 {
                if prev != -1 {
                    debug_assert!((sce.sf_idx[idx] - prev + SCALE_DIFF_ZERO) <= 2 * SCALE_MAX_DIFF);
                } else if sce.zeroes[0] != 0 {
                    // Set global gain to something useful.
                    sce.sf_idx[0] = sce.sf_idx[idx];
                }
                prev = sce.sf_idx[idx];
            }
        }
        w += sce.group_len[w] as usize;
    }
}

/// `ff_init_nextband_map`: chain of non-zero, non-special bands.
pub(crate) fn init_nextband_map(sce: &SingleChannelElement) -> [u8; 128] {
    let mut nextband = [0u8; 128];
    for (g, n) in nextband.iter_mut().enumerate() {
        *n = g as u8;
    }
    let mut prevband = 0u8;
    let mut w = 0;
    while w < sce.num_windows {
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            if sce.zeroes[idx] == 0 && sce.band_type[idx] < 12 {
                nextband[prevband as usize] = idx as u8;
                prevband = idx as u8;
            }
        }
        w += sce.group_len[w] as usize;
    }
    nextband[prevband as usize] = prevband; // terminate
    nextband
}

/// `ff_sfdelta_can_remove_band`.
pub(crate) fn sfdelta_can_remove_band(
    sce: &SingleChannelElement,
    nextband: &[u8; 128],
    prev_sf: i32,
    band: usize,
) -> bool {
    prev_sf >= 0
        && sce.sf_idx[nextband[band] as usize] >= prev_sf - SCALE_MAX_DIFF
        && sce.sf_idx[nextband[band] as usize] <= prev_sf + SCALE_MAX_DIFF
}
