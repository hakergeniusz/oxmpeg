# Credits and third-party code

`oxmpeg-encoder-h264` is written from the ITU-T H.264 specification (and
cross-checked against Oxmpeg's own H.264 decoder, which is in turn a port of
FFmpeg's `libavcodec/h264*` sources under LGPL-2.1-or-later).

## Reference projects audited

These projects were cloned and read while designing the encoder. All of them
are permissively licensed, none of them is GPL, and **no code, non-trivial
algorithm or table was copied from any of them** into this crate. The audit
covered every file of this crate.

| Project | URL | License | What it is | Borrowed |
|---|---|---|---|---|
| less-avc | https://github.com/strawlab/less-avc | Apache-2.0 OR MIT | Pure-Rust lossless H.264 all-intra encoder using I_PCM | Nothing |
| rust_h264 | https://github.com/roticv/rust_h264 | Apache-2.0 | H.264 decoder with supporting tools | Nothing |
| rusty_h264 | https://github.com/remade-with-rust/rusty_h264 | BSD-2-Clause | H.264 decoder and full encoder crates | Nothing |
| rusty_h265 | https://github.com/Remade-With-Rust/rusty_h265 | Apache-2.0 | HEVC codec in Rust | Nothing |
| oxideav-h265 | https://crates.io/crates/oxideav-h265 | MIT | Pure-Rust HEVC decoder and encoder | Nothing |

The only external influences were specification-level facts, which are not
copyrightable and are cited inline where used:

- ITU-T H.264 Table 7-1 (NAL unit types), Table 7-11 (`mb_type` values),
  Table 9-1/9-3 (Exp-Golomb codes), Table A-1 (level limits), and clauses
  7.3.2.1 (SPS), 7.3.2.2 (PPS), 7.3.3 (slice header), 7.3.4 (I_PCM),
  7.4.1 (emulation prevention), 7.4.3 (IDR fields) and 8.7 (deblocking).
- The ChromaArrayType 1 cropping units (H.264 7.4.2.1.1).

No GPL-derived material is present in this crate.
