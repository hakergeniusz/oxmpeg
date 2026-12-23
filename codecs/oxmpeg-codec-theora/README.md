# oxmpeg-codec-theora

Native Theora video decoder for oxmpeg, translated from FFmpeg's
`libavcodec/vp3.c` and `libavcodec/vp3dsp.c`. Pure Rust, no FFI, no bindgen.
LGPL-2.1-or-later, same as FFmpeg.

## Scope

This is the first decoder milestone. It supports:

- Theora identification, comment and setup headers, either as Xiph-packed
  extradata (what the Ogg demuxer produces) or in-band header packets.
- Keyframe (intra) pictures: superblock/fragment mapping, the coefficient
  token VLC pipeline, DC prediction, dequantization, the VP3 inverse DCT and
  the VP3 loop filter.
- 4:2:0, 4:2:2 and 4:4:4 pixel layouts (the geometry is generic in the chroma
  shifts; only 4:2:0 is covered by the test vectors).
- One quality index per frame.

Not implemented yet, and reported as `PatchwelcomeNotImplemented` (the frame
is skipped, not decoded incorrectly):

- Inter frames (motion compensation against last/golden frames).
- Multi-QP frames (`unpack_block_qpis` runs).
- Pre-alpha3 bitstreams (`version < 0x030200`), which use the old flipped
  frame layout.

## Verification

`tests/theora_ogg.rs` demuxes a real `.ogv` file with the Ogg demuxer and
compares decoded frames against FFmpeg's reference decode (PSNR). The fixture
is a 128x96, 3-frame, all-keyframe clip encoded with `libtheora` and decoded
with the native FFmpeg Theora decoder.

## Layout

- `bitreader.rs` - MSB-first bit reader (GetBitContext semantics).
- `huffman.rs` - canonical Huffman decode for the 80 setup-header codebooks.
- `header.rs` - identification and setup header parsing, Xiph header split.
- `tables.rs` - coefficient token tables (`vp3data.h`).
- `idct.rs` - the VP3 inverse DCT (`vp3dsp.c`).
- `loopfilter.rs` - bounding values and the horizontal/vertical filters.
- `decoder.rs` - frame decoding, token unpacking, dequant, rendering.
