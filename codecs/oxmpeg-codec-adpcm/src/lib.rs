#![forbid(unsafe_code)]
//! Native pure-Rust ADPCM decoders.
//!
//! FFmpeg reference: `libavcodec/adpcm.c` (with `adpcm_data.c`). Two WAV
//! variants are implemented: IMA ADPCM (`adpcm_ima_wav`, WAVE tag 0x11) and
//! Microsoft ADPCM (`adpcm_ms`, WAVE tag 0x02).

mod decoder;
mod tables;

pub use decoder::AdpcmDecoder;
