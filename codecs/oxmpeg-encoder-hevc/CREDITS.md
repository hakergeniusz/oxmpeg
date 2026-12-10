# Credits and third-party code

`oxmpeg-encoder-hevc` is written from the ITU-T H.265 specification (and
cross-checked against Oxmpeg's own HEVC decoder, which is in turn a port of
FFmpeg's `libavcodec/hevc*` sources under LGPL-2.1-or-later). Inter prediction
reuses Oxmpeg's own HEVC DSP and reference-picture crates
(`oxmpeg-codec-hevc-dsp`, `oxmpeg-codec-hevc-refs`) rather than copying an
external encoder.

## Reference projects audited

These projects were read while designing the encoder. They are permissively
licensed, none is GPL, and **no code, non-trivial algorithm or table was copied
from any of them** into this crate.

| Project | URL | License | What it is | Borrowed |
|---|---|---|---|---|
| oxideav-h265 | https://crates.io/crates/oxideav-h265 | MIT | Pure-Rust HEVC decoder and encoder | Nothing |

The only external influences were specification-level facts, which are not
copyrightable and are cited inline where used:

- ITU-T H.265 clauses 7.3.2.1 (VPS), 7.3.2.2 (SPS), 7.3.2.3 (PPS), 7.3.3
  (`profile_tier_level`), 7.3.6.1 (slice segment header), 7.3.8.1 and 7.3.8.7
  (slice data, PCM samples), 8.3 (reference picture sets), 8.5.3 (inter
  prediction, merge and AMVP), 7.4.2 (emulation prevention), 9.3.2.2 (context
  initialisation), 9.3.5 (arithmetic encoding) and Table A.8 (levels).
- The CABAC probability tables (Table 9-52 and the state transition tables) are
  the ones FFmpeg's `libavcodec/cabac.c` carries for H.264 and HEVC alike. The
  values in `src/cabac.rs` match the project's HEVC CABAC port
  (`oxmpeg-codec-hevc-cabac`), which derives them from that FFmpeg source
  under LGPL-2.1-or-later.

No GPL-derived material is present in this crate.
