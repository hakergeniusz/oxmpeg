# Unsafe code boundary

Oxmpeg's default policy is `#![forbid(unsafe_code)]`. Every crate that has no
need for low-level operations declares it at its crate root.

Unsafe is deliberately confined to these modules:

- `adapters/oxmpeg-rav1d/src/lib.rs`: calls rav1d's C-ABI API and copies decoded
  picture planes through raw pointers. Every block has a `SAFETY` comment.
- `adapters/oxmpeg-vkvideo/src/lib.rs`: loads the Vulkan loader and creates
  instances, physical devices, queues and devices through `ash` (the Vulkan API
  is generated from `vk.xml`, so there is no hand-written FFI). The Vulkan code
  is behind the `vulkan-video` feature; every block has a `SAFETY` comment.
- `codecs/oxmpeg-codec-h264/src/`: FFmpeg-derived SIMD/FFI kernels
  (`asm_dispatch.rs`, `asm_ffi.rs`, `deblock.rs`, `idct.rs`, `mc.rs`, etc.)
  and tile-threading raw pointers (`thread_pool.rs`, `decoder.rs`).
  The crate root uses `#![deny(unsafe_code)]`; only those modules opt in.
- `codecs/oxmpeg-codec-vp9/src/simd.rs`: `core::arch` AVX2/SSE2/NEON kernels.
  `codecs/oxmpeg-codec-vp9/src/decoder.rs`: tile-column threading with raw
  pointers into disjoint grid ranges. The crate root denies unsafe elsewhere.
- `adapters/oxmpeg-nvcodec/src/ffi/`: hand-written CUDA driver/NVDEC FFI
  layouts mirroring the MIT-licensed `ffnvcodec` headers (always compiled).
  `adapters/oxmpeg-nvcodec/src/loader.rs`: runtime `dlopen`/`dlsym` loading and
  calls into the proprietary NVIDIA driver libraries (only with the `nvdec`
  feature). Every block has a `SAFETY` comment.

All unsafe-bearing modules also use `#![deny(unsafe_op_in_unsafe_fn)]`, so
nested unsafe operations must be spelled out explicitly.

Third-party dependencies may contain their own unsafe code (notably `rav1d`
and `rusty_h264-accel`); their licenses are recorded in `CREDITS.md`.
