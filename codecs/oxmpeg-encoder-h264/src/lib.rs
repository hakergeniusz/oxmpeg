//! H.264/AVC encoder for oxmpeg: Baseline CAVLC by default, Main profile
//! CABAC with the `entropy=cabac` option.
//!
//! Pictures are coded as single-slice IDR I pictures, P pictures, or (with
//! the `bframes` option) B pictures. The first picture is an IDR; later
//! pictures are P pictures (unless the `gop` option asks for periodic IDRs,
//! or `intra_refresh` replaces them with a rolling intra band)
//! that predict from the decoded picture buffer, with B pictures between them
//! when enabled. The `refs` option keeps several references and lets P
//! partitions select among them by rate-distortion.
//!
//! Intra macroblocks are coded as I_16x16, I_4x4, I_8x8 or I_PCM (H.264
//! 7.3.4), chosen per macroblock by rate-distortion: intra 16x16 prediction
//! (V/H/DC/plane) with the luma DC Hadamard, or I_NxN with a per-block mode
//! decision over the nine Intra_4x4 / Intra_8x8 modes (most-probable-mode
//! syntax) and the 4x4 or 8x8 luma transform, plus the 8x8 intra chroma
//! prediction. Residuals are quantized and coded with CAVLC, or with CABAC
//! when `entropy=cabac` is set. I_PCM remains
//! available as a per-macroblock fallback (and as a forced mode), which keeps
//! the encoder lossless when selected.
//!
//! P macroblocks are P_Skip, P_L0_16x16, P_16x8, P_8x16, P_8x8 or intra,
//! chosen by a rate-distortion comparison. Inter partitions use integer-pel
//! full search around the median MV predictor followed by quarter-pel
//! refinement (SAD against the reconstructed reference), median MV prediction
//! with MVD coding, and CAVLC residual coding; P_Skip merges the motion vector
//! from its neighbours. With `refs > 1` the slice header overrides the active
//! list-0 count, every partition codes `ref_idx`, and the 16x16 decision
//! searches every reference with its own ref-aware MV predictor. P_16x8 and P_8x16 code two partitions with their own
//! MVs and the directional predictors of H.264 8.4.1.3.2. P_8x8 codes four
//! 8x8 partitions, each with its own MV predicted from the 8x8 grid (earlier
//! partitions of the same macroblock are neighbours), `sub_mb_type` syntax
//! and a shared residual.
//!
//! The closed-loop reconstruction reuses the H.264 decoder's IDCT,
//! dequantization, intra prediction and motion compensation kernels, so the
//! encoder's reference samples match what a decoder reconstructs
//! bit-exactly.
//!
//! The encoder plugs into the oxmpeg codec registry through
//! [`oxmpeg_codec::encoder::Encoder`], like every other encoder.
//!
//! # Options
//!
//! Set through `EncoderBuilder::options` (`CodecOptions`):
//!
//! - `qp` (0..=51, default 26): picture quantization parameter. With a
//!   target bitrate (below) this is the base QP rate control adjusts around.
//! - `bitrate` / `target_bitrate` (bits/s; `EncoderBuilder::bit_rate` wins
//!   when set): enable bitrate-based rate control (see `rate_control`): each
//!   picture's QP moves by `clamp(3*log2(ema_bits/target_bits), -6, 6)`
//!   applied integrally after each picture, where the target is
//!   bitrate/framerate and the error uses an exponential moving average
//!   (alpha 1/4) of coded picture sizes.
//! - `two_pass` (default off): two-pass VBR. The first pass codes the whole
//!   input at the base QP, then the sequence budget is allocated as
//!   `complexity^rc_alpha` and each picture's QP follows the pass-1 rate
//!   curve. Requires a target bitrate; holds the whole input until it drains.
//! - `pass` (`1` or `2`) with `passlogfile` (path): the memory-bounded
//!   two-pass variant. `pass=1` streams the input and writes one record per
//!   picture (type, QP, bits, complexity, POC, frame_num) to the log file;
//!   `pass=2` is a fresh encode that reads the file, allocates the same plan
//!   and validates each picture against the record. Both passes must use the
//!   same input and picture-structure options; `pass=2` needs the bitrate.
//! - `rc_alpha` (0.05..=4, default 0.6): exponent of the two-pass
//!   complexity-to-bits allocation. 1 is constant quality, lower values
//!   smooth quality more aggressively.
//! - `rc_unit` (`picture` or `logical`, default `picture`): allocate
//!   two-pass bits per picture, or per logical picture (a reference picture
//!   plus its following B pictures) so the group shares one QP and
//!   `b_qp_offset` differentiates the B pictures inside it.
//! - `crf` (0..=51): constant-quality mode. Each picture's spatial
//!   complexity (mean absolute luma gradient) shifts its QP against a
//!   running average `C_ref`. `crf` wins over `bitrate` when both are set,
//!   and `qp` is ignored. QP 0 is the finest quantization the transform
//!   supports but is not lossless; I_PCM (`intra=pcm`) is. Rejected with
//!   `interlaced=paff` (PAFF field coding bypasses the controller) and in
//!   stats-file pass 1 (the analysis runs at a fixed QP).
//! - `crf_mode` (`qp` or `x264`, default `qp`, requires `crf`): curve of the
//!   CRF target. `qp` is this encoder's own QP-scale semantics: `crf` is the
//!   QP an average-complexity picture is coded at, and complexity shifts it
//!   by `-0.6 * 6 * log2(C / C_ref)`, clamped to `crf +- 6` and 0..=51
//!   (twice the average complexity is 3.6 QP finer). `x264` treats `crf` as
//!   x264's rate factor instead: `qscale = 0.85 * 2^((qp - 12) / 6)`,
//!   scaled by `(C / C_ref)^(1 - 0.6)` and mapped back to QP, i.e.
//!   `crf + 2.4 * log2(C / C_ref)` clamped to 0..=51 - complex pictures get
//!   a coarser QP (and more bits), the constant-ratefactor compromise
//!   between constant quality and constant bitrate. The curve shape follows
//!   x264; our complexity measure differs from x264's and MB-tree,
//!   adaptive quantization and predictor feedback are not modelled, so no
//!   bit-exactness with x264 is claimed.
//! - `maxrate` / `vbv_maxrate` (bits/s) and `bufsize` / `vbv_bufsize`
//!   (bits): optional leaky-bucket VBV constraint on top of any QP mode. The
//!   bucket starts full, refills at `maxrate` per frame time and drains by
//!   each picture's size; when it is below half full the picture QP is
//!   raised by up to 9 to protect against underflow. With only a `bufsize`
//!   the refill rate is `maxrate`, else `bitrate`, else one bucket per
//!   second; with only a `maxrate` the bucket holds one second. The
//!   constraint is best effort, not a hard cap. It is rejected with
//!   `interlaced=paff` and ignored by analysis passes (stats-file pass 1,
//!   in-memory first pass), whose pictures are not emitted.
//! - `framerate` / `fps` (e.g. `30` or `30000/1001`): frame rate for the
//!   bits-per-frame target. Falls back to a `1/N` builder time base, then 25.
//! - `intra` (`i16x16` or `pcm`, default `i16x16`): force every macroblock to
//!   I_PCM for lossless output (all pictures are then IDR), or restrict the
//!   intra coder to I_16x16.
//! - `i4x4` (default on): let the intra decision also try I_4x4.
//! - `i8x8` (default off): let the intra decision also try I_8x8. This signals
//!   the High profile SPS and the PPS `transform_8x8_mode_flag`.
//! - `i8x8_rd` (default off): with `i8x8`, also offer the 8x8 transform to
//!   inter macroblocks whose partitions are all 8x8 or larger, and choose the
//!   transform size per macroblock by rate-distortion (`bits + ssd / lambda²`
//!   for both sizes, mirroring the intra decision). CAVLC-coded slices only:
//!   the CABAC inter 8x8 path is not enabled yet.
//! - `pcm_fallback` (default on): allow a macroblock to switch to I_PCM when
//!   it wins the rate-distortion comparison against other intra modes.
//! - `gop` (default 0): distance between IDR pictures; 0 keeps a single IDR
//!   at the start and codes everything else as P pictures. With B pictures
//!   enabled an IDR lands on the first reference picture whose display index
//!   is a multiple of `gop`, and the frames between the previous reference
//!   and it are coded as a P chain (a B picture cannot reference a picture
//!   the IDR flushes). With `intra_refresh` the periodic IDRs are disabled
//!   and `gop` only supplies the default refresh period.
//! - `intra_refresh` (default off): rolling intra refresh instead of periodic
//!   IDR pictures (x264's `--intra-refresh`). Every reference picture codes
//!   one band of macroblock rows entirely intra and keeps the rest inter, so
//!   the whole picture is refreshed once per cycle while the bitrate stays
//!   smooth: no IDR flush, no keyframe spike, and a decoder joining mid-stream
//!   converges within one cycle. A recovery point SEI marks the first picture
//!   of every cycle (`exact_match_flag` 0: it is a hint, not a guarantee).
//!   Progressive frame pictures only.
//! - `intra_refresh_period` (default: `gop` when set, else 30): number of
//!   reference pictures one full refresh cycle covers. The band is
//!   `ceil(mb_height / period)` rows, so a period longer than the picture
//!   height refreshes one row per picture.
//! - `refs` (1..=8, default 1): reference frames kept in the DPB and activated
//!   in P slices. Entries are the default list order (most recent first), so
//!   no `ref_pic_list_modification` is signalled. B pictures still use one
//!   reference per list.
//! - `bframes` (0..=3, default 0): number of B pictures between reference
//!   pictures. B macroblocks are B_Skip / B_Direct_16x16 (spatial direct),
//!   B_L0_16x16, B_Bi_16x16 or intra, chosen by rate-distortion. B pictures
//!   are not references and are output in display order by `pic_order_cnt`.
//! - `b_qp_offset` (-12..=12, default 2): QP added to B pictures, which do not
//!   propagate their error, so they can be coded coarser than their anchors.
//!   Measured on 40-frame 352x288 FATE clips at QP 26: at offset 0 B
//!   pictures match the P anchors (37.3 vs 37.4 dB luma PSNR), the default 2
//!   costs 1.7-1.8 dB on B pictures and saves 17-18% of the bytes, and at
//!   matched bytes B pictures stay 1.3-2.0 dB above the same encoder with
//!   `bframes=0`. x264 at `--qp` also codes B 1-2 QP above P. A larger offset
//!   keeps improving average PSNR at matched bytes (~0.25 dB at 4) but widens
//!   the B-picture gap.
//! - `p_weight` (default off): signal PPS `weighted_pred_flag` and code an
//!   explicit `pred_weight_table` for every P slice. Per-reference luma and
//!   chroma weights are fitted from the source and the reference picture;
//!   each P picture is then coded both with and without them and the lower
//!   rate-distortion cost is kept, so a bad fit is never trusted. Big wins on
//!   fades (BD-rate -37% P-only, -16% with B pictures measured on a synthetic
//!   fade), neutral on ordinary content. Progressive streams only.
//! - `b_weight` (`0`/`1`, or `implicit`/`explicit`, default off): weighted
//!   prediction for B pictures. `1`/`implicit` sets PPS
//!   `weighted_bipred_idc = 2`: bi-predicted blocks derive their weights from
//!   the POC distances of the two references (H.264 8.4.2.3.2).
//!   `explicit` sets `weighted_bipred_idc = 1` and codes a
//!   `pred_weight_table` in every B slice with luma and chroma weights fitted
//!   from the source and each reference picture; each B picture is then coded
//!   both with and without them and the lower rate-distortion cost is kept.
//!   `explicit` is for progressive streams only (field-coded pairs and PAFF
//!   are rejected).
//! - `p8x8` (default on): allow P macroblocks to split into four 8x8
//!   partitions (P_8x8) when that wins the rate-distortion comparison.
//! - `p16x8` (default on): allow P macroblocks to split into two 16x8 or two
//!   8x16 partitions, each with its own motion vector, when that wins the
//!   rate-distortion comparison.
//! - `deblock` (default on): run the in-loop deblocking filter and signal it
//!   in the slice header. Forced I_PCM mode always disables it to stay
//!   lossless.
//! - `deblock_alpha`, `deblock_beta` (-6..=6, default 0): the
//!   `slice_alpha_c0_offset_div2` and `slice_beta_offset_div2` filter offsets
//!   (H.264 7.4.3). Negative values lighten the filter, positive values
//!   strengthen it. Setting either keeps the offsets fixed for the whole
//!   stream unless `deblock_auto` is enabled.
//! - `deblock_auto` (default on when neither offset is set): after each
//!   coded picture, filter its reconstruction with candidate offset pairs
//!   and keep the pair with the lowest deblocked squared error; the pair is
//!   signalled on the next picture (the slice header precedes the
//!   macroblocks). Boundary strengths come from the coded macroblocks, so
//!   intra, residual and motion edges all weigh in. Measured on three
//!   24-frame 352x288 clips at QP 22/27/32/37, this gains 1.0-2.7% BD-rate
//!   over fixed zero offsets; a manual offset pair disables it.
//! - `interlaced` (`none`, `mbaff`, `mbaff-field`, `mbaff-mixed`,
//!   `mbaff-adaptive` or `paff`, default `none`): `paff` codes each field
//!   of an input frame as its own picture (SPS `frame_mbs_only_flag = 0`,
//!   `mb_adaptive_frame_field_flag = 0`), with per-field slice headers,
//!   field macroblock addressing and field deblocking. The first picture
//!   is an IDR I field pair; later pairs are P field pairs whose fields
//!   predict from the decoder's field reference lists (both parities of
//!   each kept pair, plus the current first field for the second field),
//!   in CAVLC or CABAC. `frame_num` advances once per pair and the two
//!   fields carry consecutive POC LSBs.
//!   `mbaff` codes the stream as MBAFF interlaced (SPS
//!   `frame_mbs_only_flag = 0`, `mb_adaptive_frame_field_flag = 1`) with
//!   frame-coded pairs; `mbaff-field` codes every pair in field mode
//!   (`mb_field_decoding_flag = 1`: each macroblock is one field of the
//!   pair's 32-row region, with field sample addressing, field motion
//!   compensation and reference parity selection, field residual scans and
//!   field deblocking); `mbaff-mixed` alternates field and frame pair rows so
//!   the deblocker sees mixed field/frame edges (CAVLC only for now);
//!   `mbaff-adaptive` trials both codings of every P macroblock pair and
//!   keeps the cheaper rate-distortion cost, including the field-flag bin
//!   (CAVLC only). Field pairs code inter macroblocks as 16x16 partitions.
//!   The picture height rounds up
//!   to whole macroblock pairs, the slice headers signal
//!   `field_pic_flag = 0` and each pair carries its
//!   `mb_field_decoding_flag`. Macroblock pairs are coded in pair order (top,
//!   then bottom of each column), B pictures included. B pairs follow the
//!   same field flag: field-coded B macroblocks code field reference lists
//!   (one `ref_idx` per partition and list), field-view motion compensation
//!   and direct prediction when the colocated macroblock is field-coded too.
//!   Field-pair B pictures are CAVLC-only; CABAC codes B in frame pairs.
//! - `entropy` (`cavlc` or `cabac`, default `cavlc`): CABAC switches the SPS to
//!   Main profile (High when `i8x8` is on) and the PPS to arithmetic coding.
//!   I_PCM is only available with CAVLC, and CABAC coding covers the
//!   I_16x16 / I_NxN / P_L0_16x16 / P_16x8 / P_8x16 / P_8x8 decisions plus
//!   the B direct / B_L0_16x16 / B_Bi_16x16 decisions.
//! - `threads` (0 = auto, default auto): encoder workers, also settable
//!   through `EncoderBuilder::with_thread_count`. The independent fallback
//!   codings of a P picture run concurrently on private copies; the output
//!   bits are the same for every count.

#![forbid(unsafe_code)]

mod bitwriter;
mod cabac;
mod cabac_syntax;
mod cavlc;
mod encoder;
mod mb;
mod me;
mod nal;
mod params;
mod picture;
mod rate_control;
mod transform;

pub use encoder::H264Encoder;
pub use params::EncoderParams;
pub use rate_control::RateControl;
