# oxmpeg-encoder-aac

Native pure-Rust AAC-LC encoder, ported from FFmpeg's LGPL AAC encoder
(`libavcodec/aacenc.c`, `aaccoder.c`, `aaccoder_twoloop.h`,
`aaccoder_trellis.h`, `aacpsy.c`, `aacenc_utils.h`,
`aacenc_quantization*.h`, `aacencdsp.c`, `aacenctab.c`, `aactab.c`).

## Scope (M6)

- mono (SCE), stereo (CPE) and multichannel up to 8 channels, 44.1 kHz, ABR
  rate control with the psy bit reservoir;
- multichannel element layouts from `aacenc.c`/`aacenctab.h`: standard ADTS
  channel configurations (mono, stereo, 3.0, 4.0, 5.0, 5.1, 7.1(wide)) and a
  Program Config Element written at the start of every raw_data_block for
  layouts without a standard configuration (e.g. 5.1(side)); PCE layouts
  carry channel configuration 0 in the ADTS header and in
  AudioSpecificConfig, so those headers never claim a standard
  configuration the PCE contradicts;
- CPE framing with a shared ICS (`common_window`) when both channels pick the
  same window, and per-band M/S (`ms_mask_present`, `ms_used`) from
  `search_for_ms` + `apply_mid_side_stereo`;
- all four window sequences (long, long start, eight short, long stop),
  with the LAME-based window decision and energy-homogeneous grouping;
- sine and KBD windows;
- Temporal Noise Shaping (TNS) from `aacenc_tns.c`: per-window/per-group
  LPC search on the weighted spectrum with predicted- and measured-gain
  gates, the encoder-side filter applied to the coefficients before
  quantization, and the bitstream description (filter count, length,
  order, direction, coefficient compression) from `encode_tns_info`.  Off
  by default (`set_tns_enabled`): measured at 128/192/512 kbit/s it moves
  stddev by at most 0.5% and is slightly worse on mono at 128 kbit/s
  (2168.96 vs 2159.42); FFmpeg's `-aac_tns` defaults to 1;
- Perceptual Noise Substitution (PNS) from `aaccoder.c`
  (`mark_pns`/`search_for_pns`), with the twoloop PNS branches, the noise
  preamble of `encode_scale_factors` and the shared LCG.  Opt-in
  (`set_pns_enabled`): FFmpeg defaults it on, but measured on the audiogen
  fixtures it helps mono at 128 kbit/s (stddev 2127.95 vs 2159.42) while
  badly hurting stereo at 128 kbit/s (4392.13 vs 3035.12), so it stays off
  by default.  In a CPE a band is only substituted when its L/R content is
  not essentially one shared image (|ρ| <= 0.9, `set_pns_stereo_corr`):
  the decoder synthesizes independent noise per channel, so a coherent
  stereo image would be replaced by two unrelated noises.  The twoloop
  coder has no imaging guard; measured on the stereo audiogen at
  128 kbit/s with PNS enabled, ungated PNS raises the stddev from 2993 to
  4531 while the gate keeps it at 2987 with PNS still selected.  Bands
  that are PNS candidates are also skipped by the intensity-stereo search
  (`search_for_intensity_stereo`): the reference NMR coder reserves them
  for PNS instead of folding a noise-like image into one channel.  On the
  issue #3 bisection harness this takes the two-tone stereo case from
  stddev 1272 to 894 and independent stereo noise from 2789 to 2280, with
  the audiogen stereo cases unchanged;
- intensity stereo from `aacenc_is.c` (`search_for_intensity_stereo`,
  `apply_intensity_stereo`), on by default like `-aac_is`, with the
  M/S/PNS mask interactions of the reference;
- clipping avoidance from `aacenc.c` (`avoid_clipping`, `encode_spectral_coeffs`):
  per-window MDCT-input peak detection, the `ESC_RTZ` round-to-zero escape
  coding of flagged windows and the spectral attenuation of the first
  rate-control attempt.  Unlike the reference, which flags from 0.95 of full
  scale, the avoidance engages only above the sample range: measured on this
  encoder the reference threshold loses 1.6 dB of decoded SNR on full-scale
  material without reducing saturation (`tests/m8_clipping.rs`);
- no pulse;
- quantizer: FFmpeg's `search_for_quantizers_twoloop` with the
  `codebook_trellis_rate` sectioner;
- 3GPP TS26.403-inspired psychoacoustic model (`src/psy3gpp.rs`), one
  context per channel, including spreading, ATH, pre-echo control, hole
  avoidance, PE reduction, linearization, the CBR mask ceiling and the
  virtual bit reservoir;
- ADTS framing lives in `oxmpeg-format-adts-mux`, not here: like FFmpeg's
  encoder, this crate emits raw AAC access units.

The `search_for_quantizers_fast` coder is also ported and kept as an
alternative entry point.

## Layout

| File | Contents |
|---|---|
| `src/lib.rs` | encoder context, 3072-sample pump, windowing, rate control, registry entry |
| `src/layout.rs` | channel layout -> SCE/CPE/LFE element mapping and PCE writing |
| `src/bitwriter.rs` | MSB-first bit writer (`PutBitContext` counterpart) |
| `src/mdct.rs` | forward MDCT 1024/128 matching `av_tx` with scale 32768 |
| `src/windows.rs` | sine and KBD window tables |
| `src/quant.rs` | quantization helpers and band cost/encode template |
| `src/coder.rs` | channel element, fast quantizer, bitstream fields |
| `src/twoloop.rs` | two-loop quantizer search and trellis sectioner |
| `src/psy.rs` | LAME window decision and grouping |
| `src/psy3gpp.rs` | 3GPP TS26.403-inspired psychoacoustic model |
| `src/tables.rs` | generated constant tables (`tools/gen_tables.py`) |
| `src/tns.rs` | temporal noise shaping: search, encoder-side filter, bitstream |
| `src/pns.rs` | perceptual noise substitution: candidacy and band search |
| `src/is.rs` | intensity stereo: RD search and encoder-side fold |

## Verification

`tests/m1_roundtrip.rs` encodes the `oxmpeg-audiogen` fixture, muxes it with
`oxmpeg-format-adts-mux`, demuxes it with `oxmpeg-format-adts` and decodes every
frame with `oxmpeg-codec-aac`. It pins the measured SNR against the source,
checks the packet timeline and, when an FFmpeg binary is available, decodes the
stream with FFmpeg and asserts a maximum sample delta below 1e-6.

`tests/m2_short_windows.rs` covers the short-window infrastructure, the LAME
window decisions on audiogen and a transient fixture, and cross-decodes the
stream with both decoders.

`tests/m3_stereo.rs` encodes a deterministic stereo signal, asserts that M/S
is actually selected on the correlated section, measures the per-channel SNR
and cross-decodes with both decoders.

`tests/m4_tns.rs` encodes audiogen and a transient fixture with TNS on and
off: the SNR must not regress beyond 0.25 dB (TNS shapes noise instead of
reducing total error), TNS must actually be selected on some frames, and both
configurations must decode with the native and FFmpeg decoders.

`tests/m5_pns.rs` encodes a noise-heavy fixture with PNS on and off: the SNR
must not regress, PNS must be selected, the decoded per-band energy must
track the source within 3 dB, and both decoders must accept every frame.

`tests/m6_is.rs` encodes in-phase panned noise with intensity stereo on and
off: the per-channel SNR must not regress (it improves), I/S must be
selected, the decoded R/L band-energy ratio must track the source, and both
decoders must accept every frame.

`tests/m8_clipping.rs` encodes audiogen scaled to three times full scale
with clipping avoidance on and off: the decoded sample count above full
scale and the peak must drop (measured 14408 -> 1290 saturated samples,
peak 4.66 -> 1.44), and the payload must stay within 5%.  On the normal
fixture the on and off encodes must match in SNR and saturation exactly, so
the avoidance never touches material inside the sample range.

`src/psy3gpp.rs`'s golden tests pin the psy model against vectors captured
from the FFmpeg reference implementation (a small C harness driving
`ff_psy_init` + `analyze` directly).

`tests/m10_multichannel.rs` encodes a synthesized 5.1 WAV at 384 kbit/s and
checks the 5.1 roundtrip through the native decoder (per-channel SNR >= 20 dB,
six output planes, 5.1 layout), probes the stream with `ffprobe` and decodes
it with `ffmpeg` when available.  A second test encodes a 5.1(side) layout,
asserts the exact PCE bytes at the start of the first raw_data_block and
checks that the PCE restores the 5.1(side) layout on decoding.

## Parity against the reference encoder

`tests/m9_reference_parity.rs` reproduces FATE's `fate-aac-aref-encode`
(`tests/fate/aac.mak`): both encoders run at 512 kbit/s on the 6 s
`tests/audiogen` signal at 44.1 kHz, with the fast coder and every AAC tool
off in the reference (`-aac_coder fast -aac_is 0 -aac_pns 0 -aac_ms 0
-aac_tns 0 -fflags +bitexact -flags +bitexact`), and the decoded 16-bit PCM
is compared to the source with `CMP = stddev` from `tests/tiny_psnr.c`.
This encoder runs with `set_is_enabled(false)`, `set_pns_enabled(false)` and
`set_tns_enabled(false)`; it has no M/S switch (the search always runs) and
its quantizer is the twoloop coder.

| Fixture | Encoder | stddev (CMP) | SNR vs source | Bitrate |
|---|---|---|---|---|
| mono | reference (fast coder) | 643.97 | 21.85 dB | 133 kbit/s |
| mono | oxmpeg (twoloop) | 556.77 | 23.11 dB | 171 kbit/s |
| stereo | reference (fast coder) | 642.66 | 21.89 dB | 275 kbit/s |
| stereo | oxmpeg (twoloop) | 581.61 | 22.76 dB | 260 kbit/s |

The reference encoder primes the decoder with a frame of delay (two frames
in stereo), which is what FATE's `CMP_SHIFT` compensates (`-2048` bytes
mono, `-4096` stereo).  This encoder primes no delay, so its numbers are
measured at shift 0; applying the FATE shifts to its output would misalign it
by a frame (stddev 11472.40 / 11012.96).  The 512 kbit/s request is far above
what this content needs, so both encoders undershoot it.  The test pins this
encoder's own caps (610 and 640, about 10% over the measured stddev), not the
reference's.
## Next

The FFT-based MDCT, pulse coding, and full rate-control retry parity.
