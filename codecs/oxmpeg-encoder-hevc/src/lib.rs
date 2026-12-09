//! HEVC / H.265 IDR intra encoder for oxmpeg.
//!
//! v0 codes every picture as a single-slice IDR_W_RADL picture whose coding
//! tree units are I_PCM coding units (H.265 7.3.8.7), producing Annex B
//! output with in-band VPS/SPS/PPS. That subset is lossless and needs no
//! transform, prediction, quantization or in-loop filter, which makes it a
//! correct, verifiable starting point for the encoder track.
//!
//! The coded geometry is fixed to a 16x16 CTB that is also the minimum
//! coding block and the PCM block size, so every CTB is one unsplit PCM
//! coding unit and the whole slice-data syntax walk per CTB is: `part_mode`
//! (one context-coded bin, `PART_2Nx2N`), `pcm_flag` (a terminate bin), the
//! `pcm_alignment_zero_bit` run, the raw samples, a CABAC re-init and
//! `end_of_slice_segment_flag` (a terminate bin). Picture dimensions must be
//! multiples of 16.
//!
//! The encoder plugs into the oxmpeg codec registry through
//! [`oxmpeg_codec::encoder::Encoder`], like every other encoder.

#![forbid(unsafe_code)]

mod bitwriter;
mod cabac;
mod encoder;
mod nal;
mod params;

pub use encoder::HevcEncoder;
pub use params::EncoderParams;
