# oxmpeg-codec-aac

Native, pure-Rust AAC-LC decoder for oxmpeg, ported from FFmpeg's
`libavcodec/aac/` decoder (LGPL-2.1-or-later), not translated by a tool.

## Scope

- MPEG-4 AAC Low Complexity (`object_type == 2`), 1024-sample frames.
- HE-AAC v1 (SBR): in-band SBR extension payloads and explicit
  `object_type == 5` / sync-extension signalling, 32-band QMF analysis and
  synthesis, single- and dual-rate headers, envelopes, noise floors,
  patching and HF adjustment.
- HE-AAC v2 (Parametric Stereo): PS extension payloads are decoded and a
  mono SCE becomes two output channels at the SBR rate.
- Mono and stereo output (one or two channels), planar f32 (`fltp`).
- ADTS framing (parsed in-band, like `aac_decode_frame_int`) or raw access
  units with an AudioSpecificConfig in `CodecParameters::extradata`.
- Elements: SCE, CPE, CCE (coupling channel, with dependent and independent
  coupling into SCE/CPE targets), LFE, PCE, DSE, FIL.
- Tools: section data, scalefactor Huffman, spectral codebooks 1-11
  (including escape sequences), pulse, TNS, mid/side stereo, intensity
  stereo, long/short window sequences with the sine and Kaiser-Bessel
  windows.

Out of scope for this track (rejected explicitly, never silently mis-decoded):
LTP, AAC Main prediction, and the 960/768/480/512 frame-length families.

## Port plan / module map

| Rust module | FFmpeg source |
|---|---|
| `bitreader.rs` | `libavcodec/get_bits.h` semantics (zero-padded overread) |
| `adts.rs` | `libavcodec/adts_header.c` (`ff_adts_header_parse`) |
| `tables.rs` | `libavcodec/aactab.c` (Huffman codebooks, SWB offsets, TNS maps) via `tools/gen_tables.py` |
| `huffman.rs` | `ff_vlc_init_tables_sparse` decode semantics, including the packed `ff_aac_codebook_vector_idx` symbols |
| `ics.rs` | `aacdec.c` (`decode_ics_info`, `decode_band_types`, `decode_scalefactors`, `decode_pulses`) and `dequant_scalefactors` |
| `spectral.rs` | `aacdec_proc_template.c` (`decode_spectrum_and_dequant`) + `aacdec_float.c` (`VMUL*`) |
| `tns.rs` | `aacdec.c` (`ff_aac_decode_tns`), `aacdec_dsp_template.c` (`apply_tns`), `lpc_functions.h` |
| `imdct.rs` | `aacdec_dsp_template.c` (`imdct_and_windowing`), `libavutil/tx_template.c` (MDCT scale/phase) |
| `decoder.rs` | `aacdec.c` (`decode_frame_ga`, `decode_cpe`, `decode_cce`, `ff_aac_decode_ics`, `decode_pce`, `parse_adts_frame_header`, `decode_extension_payload`, `spectral_to_sample`, `apply_channel_coupling`) |
| `sbr.rs` | `aacsbr.c`, `aacsbr_template.c` (float paths), `sbrdsp.c`, `sbr.h` |
| `ps.rs` | `aacps.c`, `aacps_common.c`, `aacpsdata.c`, `aacpsdsp_template.c` (float paths), `aacps_tablegen.h` |
| `sbr_tables.rs` | `aacsbrdata.h`, `sbrdsp_template.c`, `aac/aacdec_tab.c` (SBR QMF windows, noise and Huffman tables) via `tools/gen_sbr_tables.py` |
| `windows.rs` | `aactab.c` (`aac_tableinit`), `sinewin_tablegen.h`, `kbdwin.c`, `cbrt_tablegen*.h` |

The IMDCT is the mathematically defined middle-half IMDCT
`out[j] = scale * sum_k in[k] * cos(pi/n * (n + j + 0.5) * (k + 0.5))`
with `scale = -1 / (n * 32768)`, which was verified sample-by-sample against
`libavutil`'s `av_tx` float MDCT.  It currently evaluates the sum with a
cosine recurrence (O(n^2) per transform); replacing it with an FFT-based
transform is the main remaining performance work.

## Parity status

Measured against an FFmpeg 8.0 build from the pinned source tree
(`ffmpeg_g`, float AAC decoder):

| Fixture | Max sample delta | SNR |
|---|---|---|
| mono, 44.1 kHz, 96 kbit/s | 1.788e-07 | 139.18 dB |
| stereo, 44.1 kHz, 192 kbit/s | 1.788e-07 | 139.41 dB |
| CCE coupling, synthetic stream (20 frames) | 1.788e-07 | 138.00 dB |
| HE-AAC, 22.05 kHz core + SBR (Nero sample) | - | 135.2 dB (lowband 137.0, highband 120.7) |
| PS, synthetic valid payloads vs FFmpeg `aacps` | 8.3e-07 | 145.3 dB |

The residual for AAC-LC is float rounding: FFmpeg's FFT runs in f32 while
this IMDCT accumulates in f64.  The HE-AAC figure comes from
`tests/he_aac.rs`, which self-skips unless the sample and its reference
decode exist locally; after the QMF window-sign fix (`812594b`) the measured
SNR is 135.2 dB overall (lowband 137.0, highband 120.7).

Coupling is also checked against FFmpeg on the full synthetic streams
(138.79 dB / 138.33 dB) and on the FATE samples that carry CCE elements:
`al07_96` (5.1, 96 kHz, dependent coupling at both points, per-band and
single gains, signed gains) 138.59 dB and `al15_44` (6 channels, 44.1 kHz,
AFTER_IMDCT coupling, two targets with per-channel gain lists) 138.84 dB.
`am05_44` decodes its coupling elements but is AAC Main with prediction,
which this track rejects.

## Tests

```sh
cargo test -p oxmpeg-codec-aac
```

`tests/parity.rs` decodes committed ADTS fixtures and compares against the
reference PCM produced by FFmpeg (`tools/gen_fixtures.sh` regenerates both).
Unit tests cover the bit reader, Huffman trees, ADTS headers, ICS parsing,
windowing, the IMDCT, the SBR QMF and the PS hybrid filterbank and mixing.
The PS tests `matches_ffmpeg_reference` and `matches_ffmpeg_stages` compare
against dumps from FFmpeg's own `aacps` implementation and self-skip when
those dumps are absent (see the `aac-ps` harness notes in the task log).

## License

LGPL-2.1-or-later, like the rest of oxmpeg.  Table values are the
ISO/IEC 14496-3 codebooks (see `tools/gen_tables.py`).