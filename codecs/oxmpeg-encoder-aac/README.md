# oxmpeg-encoder-aac

Native pure-Rust AAC-LC encoder, ported from FFmpeg's LGPL AAC encoder
(`libavcodec/aacenc.c`, `aaccoder.c`, `aacenc_utils.h`, `aacenc_quantization*.h`,
`aacencdsp.c`, `aacenctab.c`, `aactab.c`).

## M1 scope

The smallest decodable AAC-LC stream:

- mono, 44.1 kHz, 128 kbit/s (CBR rate control);
- long windows only (`ONLY_LONG_SEQUENCE`, sine window);
- no TNS, PNS, M/S, intensity stereo, pulse or short windows;
- quantizer: FFmpeg's `search_for_quantizers_fast` (`AAC_CODER_FAST`);
- section data from a simple greedy sectioner instead of the trellis;
- ADTS framing lives in `oxmpeg-format-adts-mux`, not here: like FFmpeg's
  encoder, this crate emits raw AAC access units.

The psychoacoustic model is a documented temporary shim (`src/psy.rs`):
`threshold = energy * 0.001258925` (the 3GPP initial threshold from
`aacpsy.c`) and `spread = 1.0`. M2 replaces it with the ported model.

## Layout

| File | Contents |
|---|---|
| `src/lib.rs` | encoder context, framing, rate control, registry entry |
| `src/bitwriter.rs` | MSB-first bit writer (`PutBitContext` counterpart) |
| `src/mdct.rs` | forward MDCT 1024/128 matching `av_tx` with scale 32768 |
| `src/quant.rs` | quantization helpers and band cost/encode template |
| `src/coder.rs` | fast quantizer search, sections, scalefactors, spectral data |
| `src/psy.rs` | temporary psychoacoustic shim |
| `src/tables.rs` | generated constant tables (`tools/gen_tables.py`) |

## Verification

`tests/m1_roundtrip.rs` encodes the `oxmpeg-audiogen` fixture, muxes it with
`oxmpeg-format-adts-mux`, demuxes it with `oxmpeg-format-adts` and decodes every
frame with `oxmpeg-codec-aac`. It pins the measured SNR against the source,
checks the packet timeline and, when an FFmpeg binary is available, decodes the
stream with FFmpeg and asserts a maximum sample delta below 1e-6.

## Next (M2+)

Stereo (CPE, M/S, intensity), short windows and window switching, the real
3GPP psychoacoustic model, TNS, PNS, trellis sectioning, the FFT-based MDCT,
and the full rate-control loop.
