//! Speex narrowband encoder (8 kHz, 15 kbps, submode 5).
//!
//! FFmpeg has no native Speex encoder: `libavcodec/libspeexenc.c` is a thin
//! wrapper around Xiph's libspeex. This encoder is therefore written against
//! the Speex specification (RFC 5574) with the decoder in this crate as the
//! exact inverse definition: every field it writes is read back by
//! `nb_decode`, and the excitation it reconstructs is fed through the same
//! 3-tap pitch predictor and per-subframe LPC interpolation the decoder uses.
//!
//! The signal chain is a classic CELP analysis:
//!
//! 1. windowed autocorrelation, Levinson-Durbin, bandwidth expansion;
//! 2. LPC-to-LSP conversion and multi-stage LSP vector quantization with the
//!    decoder's own codebooks;
//! 3. per-subframe interpolated LPC residual (matching the decoder's LSP
//!    interpolation and analysis/synthesis filter);
//! 4. open-loop pitch search on the reconstructed excitation history;
//! 5. 3-tap pitch gain codebook search;
//! 6. split-codebook innovation quantization with a global gain, the
//!    sub-frame gain correction chosen per subframe.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::sample_format::SampleFormat;

use crate::bitwriter::BitWriter;
use crate::decoder::{
    EXC_IDX, NB_DEC_BUFFER, NB_FRAME_SIZE, NB_NB_SUBFRAMES, NB_ORDER, NB_PITCH_END, NB_PITCH_START,
    NB_SUBFRAME_SIZE, lsp_interpolate, lsp_to_lpc, pitch_3tap,
};
use crate::tables;

/// Narrowband 15 kbps submode (the decoder's default).
const NB_SUBMODE_HIGH: u32 = 5;
/// Excitation shape codebook used by submode 5: 8 sub-vectors of 5 samples,
/// 6 bits per index.
const SHAPE_SUBVECTS: usize = 8;
const SHAPE_SIZE: usize = 5;
const SHAPE_BITS: u32 = 6;
const PITCH_GAIN_BITS: u32 = 7;
const PITCH_BITS: u32 = 7;
const SUBGAIN_BITS: u32 = 3;
const LSP_STAGE_BITS: u32 = 6;

const SPEEX_HEADER_SIZE: usize = 80;

/// LPC order used for the narrowband mode (`NB_ORDER`).
const ORDER: usize = NB_ORDER;

// ---------------------------------------------------------------------------
// LPC analysis
// ---------------------------------------------------------------------------

/// Hamming window over one frame (`0.54 - 0.46 cos(2 pi n / (N-1))`).
fn hamming(n: usize, len: usize) -> f32 {
    0.54 - 0.46 * (2.0 * std::f32::consts::PI * n as f32 / (len - 1) as f32).cos()
}

/// Autocorrelation of the windowed frame, with a Gaussian lag window that adds
/// the usual 60 Hz of bandwidth expansion and a small white-noise floor.
fn autocorrelation(samples: &[f32; NB_FRAME_SIZE]) -> [f32; ORDER + 1] {
    let mut windowed = [0.0f32; NB_FRAME_SIZE];
    for n in 0..NB_FRAME_SIZE {
        windowed[n] = samples[n] * hamming(n, NB_FRAME_SIZE);
    }
    let mut r = [0.0f32; ORDER + 1];
    for k in 0..=ORDER {
        let mut acc = 0.0f32;
        for n in k..NB_FRAME_SIZE {
            acc += windowed[n] * windowed[n - k];
        }
        r[k] = acc;
    }
    r[0] = r[0] * 1.0001 + 1e-4;
    for k in 1..=ORDER {
        let arg = 2.0 * std::f32::consts::PI * 60.0 * k as f32 / 8000.0;
        r[k] *= (-0.5 * arg * arg).exp();
    }
    r
}

/// Levinson-Durbin recursion producing the prediction polynomial
/// `A(z) = 1 + a[0] z^-1 + ... + a[order-1] z^-order`.
fn levinson(r: &[f32; ORDER + 1]) -> [f32; ORDER] {
    let mut a = [0.0f32; ORDER];
    let mut err = r[0];
    for i in 0..ORDER {
        let mut acc = r[i + 1];
        for j in 0..i {
            acc += a[j] * r[i - j];
        }
        if err.abs() < 1e-9 {
            return [0.0; ORDER];
        }
        let k = -acc / err;
        let mut old = [0.0f32; ORDER];
        old[..i].copy_from_slice(&a[..i]);
        for j in 0..i {
            a[j] = old[j] + k * old[i - 1 - j];
        }
        a[i] = k;
        err *= 1.0 - k * k;
        if err <= 0.0 {
            return [0.0; ORDER];
        }
    }
    // Bandwidth expansion keeps the analysis filter well inside the unit
    // circle after quantization.
    let mut gamma = 0.994f32;
    for coef in &mut a {
        *coef *= gamma;
        gamma *= 0.994;
    }
    a
}

// ---------------------------------------------------------------------------
// LPC <-> LSP
// ---------------------------------------------------------------------------

/// Convert the prediction polynomial to `ORDER` line spectral frequencies in
/// `(0, pi)` by finding the roots of the symmetric and antisymmetric
/// polynomials on the unit circle.
pub(crate) fn lpc_to_lsp(a: &[f32; ORDER]) -> [f32; ORDER] {
    // A(e^jw) = 1 + sum a[k-1] e^-jkw. Multiplying by e^(j (p+1)/2 w) splits
    // the result into the real part (roots of P) and the imaginary part
    // (roots of Q).
    let half = (ORDER + 1) as f32 * 0.5;
    let eval = |w: f32| -> (f32, f32) {
        let mut re = (half * w).cos();
        let mut im = (half * w).sin();
        for (k, &ak) in a.iter().enumerate() {
            let ang = (half - (k + 1) as f32) * w;
            re += ak * ang.cos();
            im += ak * ang.sin();
        }
        (re, im)
    };

    const GRID: usize = 512;
    let eps = 1e-4f32;
    let span = std::f32::consts::PI - 2.0 * eps;
    let mut roots: Vec<f32> = Vec::with_capacity(ORDER);
    let (mut prev_p, mut prev_q) = eval(eps);
    let mut prev_w = eps;
    for i in 1..=GRID {
        let w = eps + span * i as f32 / GRID as f32;
        let (p, q) = eval(w);
        if let Some(root) = bisect_root(prev_p, p, prev_w, w, &eval, true) {
            roots.push(root);
        }
        if let Some(root) = bisect_root(prev_q, q, prev_w, w, &eval, false) {
            roots.push(root);
        }
        prev_p = p;
        prev_q = q;
        prev_w = w;
    }

    roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mut lsp = [0.0f32; ORDER];
    for (i, l) in lsp.iter_mut().enumerate() {
        *l = if i < roots.len() {
            roots[i]
        } else {
            // Fall back to the uniform LSP layout if root finding missed one.
            0.25 * i as f32 + 0.25
        };
    }
    // Guarantee strictly increasing values inside (0, pi).
    for i in 0..ORDER {
        let lo = if i == 0 { 0.001 } else { lsp[i - 1] + 0.001 };
        lsp[i] = lsp[i].max(lo).min(std::f32::consts::PI - 0.001);
    }
    lsp
}

/// Bisect a sign change of the real (`real` = true, roots of P) or imaginary
/// part (roots of Q) of the evaluated polynomial.
fn bisect_root(
    f_lo: f32,
    f_hi: f32,
    lo0: f32,
    hi0: f32,
    eval: &impl Fn(f32) -> (f32, f32),
    real: bool,
) -> Option<f32> {
    let crosses = (f_lo <= 0.0 && f_hi > 0.0) || (f_lo >= 0.0 && f_hi < 0.0);
    if !crosses {
        return None;
    }
    let (mut lo, mut hi) = (lo0, hi0);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        let (p, q) = eval(mid);
        let fm = if real { p } else { q };
        if fm.signum() == f_lo.signum() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

// ---------------------------------------------------------------------------
// LSP quantization
// ---------------------------------------------------------------------------

/// Weights for the LSP vector-quantizer distance: inverse of the neighbouring
/// span, so tightly packed (formant) LSPs dominate the error.
fn lsp_weights(lsp: &[f32; ORDER]) -> [f32; ORDER] {
    let mut w = [0.0f32; ORDER];
    for i in 0..ORDER {
        let prev = if i == 0 { 0.0 } else { lsp[i - 1] };
        let next = if i == ORDER - 1 {
            std::f32::consts::PI
        } else {
            lsp[i + 1]
        };
        w[i] = (1.0 / (0.05 + next - prev)).clamp(1.0, 40.0);
    }
    w
}

/// One multi-stage VQ stage: pick the codebook index with the smallest
/// weighted squared error against `residual` and subtract it.
fn quantize_stage(
    residual: &mut [f32],
    weights: &[f32],
    cdbk: &[i8],
    dim: usize,
    scale: f32,
    offset: usize,
) -> u32 {
    let entries = cdbk.len() / dim;
    let mut best = 0usize;
    let mut best_err = f32::INFINITY;
    for e in 0..entries {
        let mut err = 0.0f32;
        for i in 0..dim {
            let c = scale * f32::from(cdbk[e * dim + i]);
            let d = weights[offset + i] * (residual[offset + i] - c);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best = e;
        }
    }
    for i in 0..dim {
        residual[offset + i] -= scale * f32::from(cdbk[best * dim + i]);
    }
    best as u32
}

/// Quantize an LSP vector with the decoder's five narrowband stages and return
/// the indices in bitstream order.
pub(crate) fn quantize_lsp(lsp: &[f32; ORDER]) -> ([f32; ORDER], [u32; 5]) {
    let weights = lsp_weights(lsp);
    let mut residual = *lsp;
    for i in 0..ORDER {
        residual[i] -= 0.25 * i as f32 + 0.25;
    }
    let mut idx = [0u32; 5];
    idx[0] = quantize_stage(
        &mut residual,
        &weights,
        &tables::CDBK_NB,
        ORDER,
        1.0 / 256.0,
        0,
    );
    idx[1] = quantize_stage(
        &mut residual,
        &weights,
        &tables::CDBK_NB_LOW1,
        5,
        1.0 / 512.0,
        0,
    );
    idx[2] = quantize_stage(
        &mut residual,
        &weights,
        &tables::CDBK_NB_LOW2,
        5,
        1.0 / 1024.0,
        0,
    );
    idx[3] = quantize_stage(
        &mut residual,
        &weights,
        &tables::CDBK_NB_HIGH1,
        5,
        1.0 / 512.0,
        5,
    );
    idx[4] = quantize_stage(
        &mut residual,
        &weights,
        &tables::CDBK_NB_HIGH2,
        5,
        1.0 / 1024.0,
        5,
    );

    let mut qlsp = [0.0f32; ORDER];
    for i in 0..ORDER {
        qlsp[i] = 0.25 * i as f32 + 0.25;
    }
    for i in 0..ORDER {
        qlsp[i] += (1.0 / 256.0) * f32::from(tables::CDBK_NB[idx[0] as usize * ORDER + i]);
    }
    for i in 0..5 {
        qlsp[i] += (1.0 / 512.0) * f32::from(tables::CDBK_NB_LOW1[idx[1] as usize * 5 + i]);
        qlsp[i] += (1.0 / 1024.0) * f32::from(tables::CDBK_NB_LOW2[idx[2] as usize * 5 + i]);
        qlsp[i + 5] += (1.0 / 512.0) * f32::from(tables::CDBK_NB_HIGH1[idx[3] as usize * 5 + i]);
        qlsp[i + 5] += (1.0 / 1024.0) * f32::from(tables::CDBK_NB_HIGH2[idx[4] as usize * 5 + i]);
    }
    (qlsp, idx)
}

// ---------------------------------------------------------------------------
// Residual and excitation analysis
// ---------------------------------------------------------------------------

/// Analysis filter with the decoder's per-subframe interpolated LPC:
/// `r[n] = s[n] + sum_k ak[k] s[n-k]`, keeping `hist` = last `ORDER` inputs.
fn lpc_residual(
    samples: &[f32; NB_FRAME_SIZE],
    ak: &[[f32; ORDER]; NB_NB_SUBFRAMES],
    hist: &mut [f32; ORDER],
) -> [f32; NB_FRAME_SIZE] {
    let mut ext = [0.0f32; NB_FRAME_SIZE + ORDER];
    ext[..ORDER].copy_from_slice(hist);
    ext[ORDER..].copy_from_slice(samples);
    let mut r = [0.0f32; NB_FRAME_SIZE];
    for sub in 0..NB_NB_SUBFRAMES {
        for n in 0..NB_SUBFRAME_SIZE {
            let pos = ORDER + sub * NB_SUBFRAME_SIZE + n;
            let mut acc = ext[pos];
            for k in 1..=ORDER {
                acc += ak[sub][k - 1] * ext[pos - k];
            }
            r[sub * NB_SUBFRAME_SIZE + n] = acc;
        }
    }
    hist.copy_from_slice(&ext[NB_FRAME_SIZE..NB_FRAME_SIZE + ORDER]);
    r
}

/// Decoder gain triplet for a pitch-gain codebook index.
fn gain_triplet(index: usize) -> [f32; 3] {
    let cdbk = &tables::GAIN_CDBK_NB;
    [
        0.015625 * f32::from(cdbk[index * 4]) + 0.5,
        0.015625 * f32::from(cdbk[index * 4 + 1]) + 0.5,
        0.015625 * f32::from(cdbk[index * 4 + 2]) + 0.5,
    ]
}

/// Open-loop pitch: lag maximizing the normalized correlation between the
/// residual target and the reconstructed excitation history. Only history
/// before the current sub-frame exists, so terms with `j >= lag` are skipped.
fn find_pitch(exc_buf: &[f32], origin: usize, target: &[f32]) -> usize {
    let mut best = NB_PITCH_START as usize;
    let mut best_score = f32::NEG_INFINITY;
    for lag in NB_PITCH_START as usize..=NB_PITCH_END as usize {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (j, &t) in target.iter().enumerate().take(lag) {
            let h = exc_buf[origin + j - lag];
            num += t * h;
            den += h * h;
        }
        let score = if den > 1e-9 { num * num / den } else { -1.0 };
        if score > best_score {
            best_score = score;
            best = lag;
        }
    }
    best
}

/// Search the 3-tap gain codebook (and the pitch lag around `pitch`) for the
/// excitation that best matches `target`. Returns the gain index, the chosen
/// pitch and the reconstructed adaptive-codebook excitation.
fn search_gain(
    exc_buf: &[f32],
    origin: usize,
    target: &[f32],
    pitch: usize,
) -> (usize, usize, [f32; NB_SUBFRAME_SIZE]) {
    let mut best_idx = 0usize;
    let mut best_pitch = pitch;
    let mut best_err = f32::INFINITY;
    let mut best_exc = [0.0f32; NB_SUBFRAME_SIZE];
    let mut exc32 = [0.0f32; NB_SUBFRAME_SIZE];
    let lo = NB_PITCH_START as usize;
    let hi = NB_PITCH_END as usize;
    for cand in [pitch.saturating_sub(1), pitch, (pitch + 1).min(hi)] {
        if !(lo..=hi).contains(&cand) {
            continue;
        }
        for idx in 0..(1usize << PITCH_GAIN_BITS) {
            let gain = gain_triplet(idx);
            pitch_3tap(
                exc_buf,
                origin,
                &mut exc32,
                cand as i32,
                &gain,
                NB_SUBFRAME_SIZE,
            );
            let mut err = 0.0f32;
            for j in 0..NB_SUBFRAME_SIZE {
                let d = target[j] - exc32[j];
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_idx = idx;
                best_pitch = cand;
                best_exc = exc32;
            }
        }
    }
    (best_idx, best_pitch, best_exc)
}

fn rms(x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    (sum / x.len() as f32).sqrt()
}

/// Sub-frame gain correction index whose decoder gain is closest to the
/// innovation RMS.
fn choose_subgain(target_rms: f32, ol_gain: f32) -> usize {
    let mut best = 0usize;
    let mut best_err = f32::INFINITY;
    for (q, &scale) in tables::EXC_GAIN_QUANT_SCAL3.iter().enumerate() {
        let err = (scale * ol_gain - target_rms).abs();
        if err < best_err {
            best_err = err;
            best = q;
        }
    }
    best
}

/// Quantize the innovation sub-vectors against the split shape codebook and
/// return the raw (pre-gain) shape plus the indices.
fn quantize_innovation(
    target: &[f32],
    ener: f32,
    shape_idx: &mut [usize; SHAPE_SUBVECTS],
) -> [f32; NB_SUBFRAME_SIZE] {
    let cdbk = &tables::EXC_5_64_TABLE;
    let mut raw = [0.0f32; NB_SUBFRAME_SIZE];
    let scale = ener * 0.03125;
    for v in 0..SHAPE_SUBVECTS {
        let t = &target[v * SHAPE_SIZE..v * SHAPE_SIZE + SHAPE_SIZE];
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for idx in 0..(1usize << SHAPE_BITS) {
            let mut dot = 0.0f32;
            let mut norm = 0.0f32;
            for j in 0..SHAPE_SIZE {
                let c = f32::from(cdbk[idx * SHAPE_SIZE + j]);
                dot += t[j] * c;
                norm += c * c;
            }
            let score = 2.0 * scale * dot - scale * scale * norm;
            if score > best_score {
                best_score = score;
                best = idx;
            }
        }
        shape_idx[v] = best;
        for j in 0..SHAPE_SIZE {
            let c = f32::from(cdbk[best * SHAPE_SIZE + j]);
            // Same expression as the decoder's `split_cb_shape_sign_unquant`
            // with sign = 1: `s * 0.03125 * codebook`.
            raw[v * SHAPE_SIZE + j] = 0.03125 * c;
        }
    }
    raw
}

// ---------------------------------------------------------------------------
// Speex header
// ---------------------------------------------------------------------------

/// Build the 80-byte Ogg Speex identification header (`SpeexHeader`).
fn speex_header(rate: u32, mode: u32, channels: u32, bitrate: i32, frame_size: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(SPEEX_HEADER_SIZE);
    h.extend_from_slice(b"Speex   ");
    let mut version = [0u8; 20];
    version[..5].copy_from_slice(b"1.2.1");
    h.extend_from_slice(&version);
    for v in [
        1i32,                     // version_id
        SPEEX_HEADER_SIZE as i32, // header_size
        rate as i32,              // rate
        mode as i32,              // mode
        4,                        // bitstream_version
        channels as i32,          // nb_channels
        bitrate,                  // bitrate
        frame_size as i32,        // frame_size
        0,                        // vbr
        1,                        // frames_per_packet
        0,                        // extra_headers
        0,                        // reserved1
        0,                        // reserved2
    ] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(h.len(), SPEEX_HEADER_SIZE);
    h
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

pub struct SpeexEncoder {
    params: EncoderParams,
    header: Vec<u8>,
    queue: VecDeque<Packet>,
    /// Mono samples (i16 amplitude domain) not yet coded.
    input: Vec<f32>,
    next_pts: i64,
    draining: bool,
    drained: bool,
    /// Excitation history, laid out exactly like the decoder's `exc_buf`.
    exc_buf: [f32; NB_DEC_BUFFER],
    /// Previous input samples for the analysis filter.
    in_hist: [f32; ORDER],
    /// Quantized LSPs of the previous frame (for sub-frame interpolation).
    old_qlsp: [f32; ORDER],
    first: bool,
}

struct EncoderParams {
    channels: usize,
}

impl SpeexEncoder {
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        if b.sample_rate != 8000 {
            return Err(Error::InvalidArgument
                .with_context("Speex narrowband encoder requires a sample rate of 8000 Hz"));
        }
        let channels = b.channel_layout.nb_channels as usize;
        if channels != 1 {
            return Err(
                Error::InvalidArgument.with_context("Speex encoder milestone supports mono only")
            );
        }
        let header = speex_header(
            b.sample_rate,
            0,
            channels as u32,
            b.bit_rate.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            NB_FRAME_SIZE as u32,
        );
        Ok(Self {
            params: EncoderParams { channels },
            header,
            queue: VecDeque::new(),
            input: Vec::new(),
            next_pts: 0,
            draining: false,
            drained: false,
            exc_buf: [0.0; NB_DEC_BUFFER],
            in_hist: [0.0; ORDER],
            old_qlsp: [0.0; ORDER],
            first: true,
        })
    }

    /// Append one frame's samples as mono f32 in the i16 amplitude domain.
    fn push_frame(&mut self, frame: &Frame) -> Result<()> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        if audio.channel_layout.nb_channels as usize != self.params.channels {
            return Err(Error::InvalidArgument);
        }
        let n = audio.nb_samples as usize;
        match audio.format {
            SampleFormat::S16 => {
                let plane = audio.planes.first().ok_or(Error::InvalidData)?;
                let data = &plane.buffer.data()[plane.offset..];
                for raw in data.chunks_exact(2).take(n) {
                    self.input
                        .push(f32::from(i16::from_ne_bytes(raw.try_into().unwrap())));
                }
            }
            SampleFormat::Flt | SampleFormat::Fltp => {
                let plane = audio.planes.first().ok_or(Error::InvalidData)?;
                let data = &plane.buffer.data()[plane.offset..];
                for raw in data.chunks_exact(4).take(n) {
                    let v = f32::from_ne_bytes(raw.try_into().unwrap());
                    self.input
                        .push((v * 32768.0).round().clamp(-32768.0, 32767.0));
                }
            }
            _ => return Err(Error::PatchwelcomeNotImplemented),
        }
        Ok(())
    }

    fn process_available(&mut self) {
        while self.input.len() >= NB_FRAME_SIZE {
            let frame: Vec<f32> = self.input.drain(..NB_FRAME_SIZE).collect();
            let mut samples = [0.0f32; NB_FRAME_SIZE];
            samples.copy_from_slice(&frame);
            let data = self.encode_frame(&samples);
            let mut pkt = Packet::from_slice(&data);
            pkt.pts = self.next_pts;
            pkt.dts = pkt.pts;
            pkt.duration = NB_FRAME_SIZE as i64;
            pkt.flags.insert(PacketFlags::KEY);
            self.next_pts += NB_FRAME_SIZE as i64;
            self.queue.push_back(pkt);
        }
    }

    fn drain(&mut self) {
        if self.drained {
            return;
        }
        if !self.input.is_empty() {
            let mut samples = [0.0f32; NB_FRAME_SIZE];
            let n = self.input.len().min(NB_FRAME_SIZE);
            samples[..n].copy_from_slice(&self.input[..n]);
            self.input.clear();
            let data = self.encode_frame(&samples);
            let mut pkt = Packet::from_slice(&data);
            pkt.pts = self.next_pts;
            pkt.dts = pkt.pts;
            pkt.duration = NB_FRAME_SIZE as i64;
            pkt.flags.insert(PacketFlags::KEY);
            self.next_pts += NB_FRAME_SIZE as i64;
            self.queue.push_back(pkt);
        }
        self.drained = true;
    }

    /// Encode one 160-sample frame into a Speex packet (submode 5).
    fn encode_frame(&mut self, samples: &[f32; NB_FRAME_SIZE]) -> Vec<u8> {
        // 1. LPC analysis and LSP quantization.
        let lpc = levinson(&autocorrelation(samples));
        let lsp = lpc_to_lsp(&lpc);
        let (qlsp, lsp_idx) = quantize_lsp(&lsp);

        // 2. Interpolated per-subframe LPC and the matching analysis residual.
        // The first frame has no previous LSPs: like the decoder, interpolate
        // from the current frame's vector. `nb_decode` fills the output with
        // the excitation delayed by one sub-frame and only then filters
        // sub-frame `s` with the LPC it computed for sub-frame `s-1`
        // (`iir_mem(sp, interp_qlpc)` followed by `interp_qlpc = ak`), so the
        // excitation of sub-frame `s` is filtered with the LPC of sub-frame
        // `s` at output sub-frame `s+1`: the analysis filter of sub-frame `s`
        // must therefore be the LPC of sub-frame `s`, and the decoder output
        // reconstructs the input delayed by one sub-frame.
        let old_qlsp = if self.first { qlsp } else { self.old_qlsp };
        let mut ak = [[0.0f32; ORDER]; NB_NB_SUBFRAMES];
        let mut interp = [0.0f32; ORDER];
        for sub in 0..NB_NB_SUBFRAMES {
            lsp_interpolate(
                &old_qlsp,
                &qlsp,
                &mut interp,
                ORDER,
                sub,
                NB_NB_SUBFRAMES,
                0.002,
            );
            lsp_to_lpc(&interp, &mut ak[sub], ORDER);
        }
        let residual = lpc_residual(samples, &ak, &mut self.in_hist);

        // 3. Shift the excitation history by one frame, exactly like the
        // decoder before it decodes the frame.
        self.exc_buf.copy_within(
            NB_FRAME_SIZE..NB_FRAME_SIZE + (2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 12),
            0,
        );

        // 4. Pre-pass: estimate the innovation level to choose the 5-bit
        // global gain before the sub-frames are coded.
        let mut scratch = self.exc_buf;
        let mut max_rms = 0.0f32;
        for sub in 0..NB_NB_SUBFRAMES {
            let exc = EXC_IDX + NB_SUBFRAME_SIZE * sub;
            let target = &residual[sub * NB_SUBFRAME_SIZE..(sub + 1) * NB_SUBFRAME_SIZE];
            let lag = find_pitch(&scratch, exc, target);
            let (_, _, exc32) = search_gain(&scratch, exc, target, lag);
            let mut t = [0.0f32; NB_SUBFRAME_SIZE];
            for j in 0..NB_SUBFRAME_SIZE {
                t[j] = target[j] - exc32[j];
            }
            max_rms = max_rms.max(rms(&t));
            scratch[exc..exc + NB_SUBFRAME_SIZE].copy_from_slice(&exc32);
        }
        let g5 = (3.5 * max_rms.max(0.01).ln()).round().clamp(0.0, 31.0) as u32;
        let ol_gain = (g5 as f32 / 3.5).exp();

        // 5. Bitstream.
        let mut w = BitWriter::new();
        w.write_bit(0); // narrowband layer marker
        w.write_bits(NB_SUBMODE_HIGH, 4);
        for idx in lsp_idx {
            w.write_bits(idx, LSP_STAGE_BITS);
        }
        w.write_bits(g5, 5);

        for sub in 0..NB_NB_SUBFRAMES {
            let exc = EXC_IDX + NB_SUBFRAME_SIZE * sub;
            let target = &residual[sub * NB_SUBFRAME_SIZE..(sub + 1) * NB_SUBFRAME_SIZE];
            let lag = find_pitch(&self.exc_buf, exc, target);
            let (gain_idx, pitch, exc32) = search_gain(&self.exc_buf, exc, target, lag);
            let mut t = [0.0f32; NB_SUBFRAME_SIZE];
            for j in 0..NB_SUBFRAME_SIZE {
                t[j] = target[j] - exc32[j];
            }
            let q0 = choose_subgain(rms(&t), ol_gain);
            let ener0 = tables::EXC_GAIN_QUANT_SCAL3[q0] * ol_gain;
            let mut shape_idx = [0usize; SHAPE_SUBVECTS];
            let raw = quantize_innovation(&t, ener0, &mut shape_idx);
            // The shape codebook entries have very different norms, so the
            // sub-frame gain that matches the target RMS is not the gain that
            // matches the chosen shapes. Re-pick the 3-bit gain index from the
            // least-squares gain of the shapes and re-quantize with it.
            let mut dot = 0.0f32;
            let mut norm = 0.0f32;
            for j in 0..NB_SUBFRAME_SIZE {
                dot += t[j] * raw[j];
                norm += raw[j] * raw[j];
            }
            let g_opt = if norm > 1e-9 { dot / norm } else { ener0 };
            let q = choose_subgain(g_opt, ol_gain);
            let ener = tables::EXC_GAIN_QUANT_SCAL3[q] * ol_gain;
            let mut innov = if q == q0 {
                raw
            } else {
                quantize_innovation(&t, ener, &mut shape_idx)
            };
            for v in &mut innov {
                *v *= ener;
            }
            for j in 0..NB_SUBFRAME_SIZE {
                self.exc_buf[exc + j] = exc32[j] + innov[j];
            }

            w.write_bits((pitch - NB_PITCH_START as usize) as u32, PITCH_BITS);
            w.write_bits(gain_idx as u32, PITCH_GAIN_BITS);
            w.write_bits(q as u32, SUBGAIN_BITS);
            for idx in shape_idx {
                w.write_bits(idx as u32, SHAPE_BITS);
            }
        }

        // Keep the decoder's LSP history in sync.
        self.old_qlsp = qlsp;
        self.first = false;

        // Submode 5 is a fixed-size frame: 1 + 4 + 5*6 + 5 + 4*(7 + 7 + 3 + 8*6)
        // = 300 bits, the decoder's frame size for this submode.
        debug_assert_eq!(w.len_bits(), 300, "submode 5 frame bit count");

        w.into_bytes()
    }
}

// The factory needs a 'static descriptor; keep it separate from the instance.
struct SpeexEncoderFactory;

impl EncoderFactory for SpeexEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Speex,
            name: "speex",
            long_name: "Speex (narrowband) [native encoder]",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSY,
            supported_sample_formats: &[SampleFormat::S16, SampleFormat::Flt],
            supported_pixel_formats: &[],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(SpeexEncoder::new(&builder)?))
    }
}

impl Encoder for SpeexEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                if self.draining {
                    return Err(Error::InvalidArgument);
                }
                self.push_frame(frame)?;
                self.process_available();
                Ok(())
            }
            None => {
                self.draining = true;
                self.drain();
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(pkt) = self.queue.pop_front() {
            return Ok(pkt);
        }
        if self.draining && self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.input.clear();
        self.queue.clear();
        self.exc_buf = [0.0; NB_DEC_BUFFER];
        self.in_hist = [0.0; ORDER];
        self.old_qlsp = [0.0; ORDER];
        self.first = true;
        self.next_pts = 0;
        self.draining = false;
        self.drained = false;
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        Some(self.header.clone())
    }
}

inventory::submit!(&SpeexEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::frame::{AudioFrameData, FrameData, FramePlane};
    use oxmpeg_core::rational::Rational;

    fn test_builder() -> EncoderBuilder {
        let mut b = EncoderBuilder::new(CodecId::Speex, MediaType::Audio);
        b.sample_rate = 8000;
        b.channel_layout = ChannelLayout::unspec(1);
        b.sample_format = SampleFormat::S16;
        b.time_base = Rational::new(1, 8000);
        b
    }

    #[test]
    fn lpc_to_lsp_inverts_lsp_to_lpc() {
        // A stable order-10 synthesis filter.
        let lsp = [
            0.15f32, 0.42, 0.68, 0.95, 1.30, 1.62, 1.95, 2.30, 2.65, 2.95,
        ];
        let mut ak = [0.0f32; ORDER];
        lsp_to_lpc(&lsp, &mut ak, ORDER);
        let back = lpc_to_lsp(&ak);
        for i in 0..ORDER {
            assert!(
                (back[i] - lsp[i]).abs() < 1e-3,
                "lsp[{i}] {} vs {}",
                back[i],
                lsp[i]
            );
        }
    }

    #[test]
    fn quantized_lsp_is_close_to_target() {
        let lsp = [
            0.20f32, 0.45, 0.70, 1.00, 1.35, 1.65, 1.95, 2.25, 2.60, 2.90,
        ];
        let (qlsp, _) = quantize_lsp(&lsp);
        let mut err = 0.0f32;
        for i in 0..ORDER {
            err += (qlsp[i] - lsp[i]).abs();
        }
        assert!(
            err / (ORDER as f32) < 0.1,
            "mean LSP error {}",
            err / ORDER as f32
        );
    }

    fn frame_from_i16(samples: &[i16]) -> Frame {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            bytes.extend_from_slice(&s.to_ne_bytes());
        }
        let mut frame = Frame::new_audio(
            samples.len() as u32,
            SampleFormat::S16,
            8000,
            ChannelLayout::unspec(1),
        );
        frame.data = FrameData::Audio(AudioFrameData {
            planes: vec![FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize: bytes.len(),
            }],
            nb_samples: samples.len() as u32,
            format: SampleFormat::S16,
            sample_rate: 8000,
            channel_layout: ChannelLayout::unspec(1),
        });
        frame
    }

    #[test]
    fn encoded_frame_has_expected_size() {
        let mut enc = SpeexEncoder::new(&test_builder()).unwrap();
        let frame = frame_from_i16(&[0i16; NB_FRAME_SIZE]);
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        // 1+4+30+5 + 4*(7+7+3+8*6) = 300 bits -> 38 bytes.
        assert_eq!(pkt.data.data().len(), 38);
    }

    #[test]
    fn roundtrips_through_our_decoder() {
        use crate::SpeexDecoder;
        use oxmpeg_codec::decoder::{CodecParameters, Decoder};

        let mut enc = SpeexEncoder::new(&test_builder()).unwrap();
        let mut params = CodecParameters::new(CodecId::Speex, MediaType::Audio);
        params.extradata = enc.extradata().unwrap();
        params.sample_rate = 8000;
        params.channel_layout = ChannelLayout::unspec(1);
        let mut dec = SpeexDecoder::new(params).unwrap();

        // 440 Hz sine plus deterministic noise, 20 frames.
        let mut noise_seed = 12345u32;
        let mut input = Vec::new();
        let mut decoded = Vec::new();
        for f in 0..20 {
            let mut samples = [0i16; NB_FRAME_SIZE];
            for (n, s) in samples.iter_mut().enumerate() {
                let t = (f * NB_FRAME_SIZE + n) as f32;
                noise_seed = noise_seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((noise_seed >> 16) as f32 / 32768.0 - 0.5) * 2000.0;
                *s = (6000.0 * (2.0 * std::f32::consts::PI * 440.0 * t / 8000.0).sin() + noise)
                    .clamp(-32768.0, 32767.0) as i16;
            }
            input.extend_from_slice(&samples);
            enc.send_frame(Some(&frame_from_i16(&samples))).unwrap();
            let pkt = enc.receive_packet().unwrap();
            dec.send_packet(Some(&pkt)).unwrap();
            let out = dec.receive_frame().unwrap();
            let audio = out.audio().unwrap();
            let plane = &audio.planes[0];
            let data = &plane.buffer.data()[plane.offset..];
            for raw in data.chunks_exact(4) {
                decoded.push(f32::from_ne_bytes(raw.try_into().unwrap()));
            }
        }

        // Compare against the high-passed input (the decoder always applies
        // its 80 Hz high-pass) in the decoder's normalized float scale.
        let mut hp_mem = [0.0f32; 2];
        let mut reference = Vec::new();
        for chunk in input.chunks(NB_FRAME_SIZE) {
            let x: Vec<f32> = chunk.iter().map(|&v| f32::from(v)).collect();
            let mut y = vec![0.0f32; x.len()];
            crate::decoder::highpass(&x, &mut y, x.len(), &mut hp_mem, 0);
            reference.extend(y.iter().map(|v| v / 32768.0));
        }

        // The decoder output reconstructs the input delayed by one sub-frame
        // (see the alignment note in `encode_frame`), so measure the SNR there.
        let snr_at = |lag: usize| {
            let mut sig = 0f64;
            let mut noise = 0f64;
            let n = (reference.len() - lag).min(decoded.len().saturating_sub(lag));
            for (r, d) in reference[..n].iter().zip(decoded[lag..].iter()) {
                sig += f64::from(*r) * f64::from(*r);
                let e = f64::from(*r) - f64::from(*d);
                noise += e * e;
            }
            10.0 * (sig / noise).log10()
        };
        let (best_lag, best_snr) = (0..2 * NB_SUBFRAME_SIZE)
            .map(|lag| (lag, snr_at(lag)))
            .fold((0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
        let snr = snr_at(NB_SUBFRAME_SIZE);
        eprintln!(
            "encoder roundtrip SNR {snr:.2} dB at lag {NB_SUBFRAME_SIZE} (best {best_snr:.2} dB at lag {best_lag})"
        );
        assert_eq!(best_lag, NB_SUBFRAME_SIZE, "codec delay");
        assert!(snr > 6.0, "SNR {snr:.2} dB");
    }
}
