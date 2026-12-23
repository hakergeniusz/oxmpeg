#![forbid(unsafe_code)]
//! Native pure-Rust FLAC encoder.
//!
//! FFmpeg reference: `libavcodec/flacenc.c` (frame format, fixed and
//! LPC subframes, Rice coding, wasted bits, stereo decorrelation,
//! STREAMINFO/MD5 handling), `libavcodec/flacencdsp.c`,
//! `libavcodec/lpc.c` (Welch-windowed autocorrelation, Levinson LPC,
//! coefficient quantization) and `libavcodec/golomb.h`.
//!
//! Scope (M1):
//! - Frame format with fixed blocking strategy, CRC-8 header and
//!   CRC-16 footer; STREAMINFO extradata, finalized in a
//!   `NEW_EXTRADATA` side-data packet on flush like FFmpeg.
//! - Subframes: CONSTANT, VERBATIM (fallback), FIXED orders 0-4 and
//!   LPC with Welch-windowed autocorrelation solved directly
//!   (Yule-Walker Gaussian elimination, see `lpc.rs`), orders up to
//!   the level's `max_prediction_order` (32 at level 12), Rice
//!   residuals with exact per-partition parameter search including
//!   escape partitions.
//! - Stereo decorrelation (independent, left/side, right/side,
//!   mid/side) chosen per frame by exact subframe bit counts, or
//!   forced with the `ch_mode` option; the 33 bps side-channel path is
//!   used at 32 bps sources.
//! - Input formats S16/S16p (16 bps) and S32/S32p (32 bps by
//!   default, or 24 bps with `bits_per_raw_sample=24`; see `new`).
//!
//! Not yet: no Cholesky LPC, no multi-dimensional coefficient
//! quantization, and no SEEKTABLE/PADDING/PICTURE metadata (that is
//! the muxer's job; `VORBIS_COMMENT` passthrough belongs to the FLAC
//! muxer too).

mod bitwriter;
mod crc;
mod lpc;
mod md5;
mod subframe;

pub use crc::{crc8_atm, crc16_ansi, crc16_update};
pub use md5::md5;

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::options::CodecOptions;
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use tracing::warn;

use bitwriter::BitWriter;
use subframe::{LpcType, Plan, SubframeOptions};

/// `FLAC_MAX_CHANNELS` from flac.h.
const FLAC_MAX_CHANNELS: u32 = 8;
/// `FLAC_MIN_BLOCKSIZE` from flac.h.
const FLAC_MIN_BLOCKSIZE: usize = 16;
/// `FLAC_MAX_BLOCKSIZE` from flac.h.
const FLAC_MAX_BLOCKSIZE: usize = 65535;
/// `MAX_PARTITION_ORDER` from flacenc.c.
const MAX_PARTITION_ORDER: u32 = 8;

/// `ff_flac_blocksize_table` from flacdata.c.
const BLOCKSIZE_TABLE: [u32; 16] = [
    0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
];
/// `ff_flac_sample_rate_table` from flacdata.c.
const SAMPLE_RATE_TABLE: [u32; 16] = [
    0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 0, 0, 0, 0,
];

/// Choose the frame (block) size from the sample rate, mirroring
/// `select_blocksize`: the largest predefined blocksize not above
/// `block_time_ms` milliseconds of audio (192 minimum).
fn select_blocksize(samplerate: u32, block_time_ms: i32) -> usize {
    let target = (samplerate as i64 * block_time_ms.max(0) as i64 / 1000) as u32;
    let mut blocksize = BLOCKSIZE_TABLE[1];
    for &entry in &BLOCKSIZE_TABLE {
        if target >= entry && entry > blocksize {
            blocksize = entry;
        }
    }
    blocksize as usize
}

/// Sample-rate header code and explicit value, mirroring the table
/// search in `flac_encode_init`.
fn sample_rate_code(samplerate: u32) -> (u32, u32) {
    for i in 1..12 {
        if samplerate == SAMPLE_RATE_TABLE[i] {
            return (i as u32, 0);
        }
    }
    if samplerate.is_multiple_of(1000) && samplerate < 255_000 {
        (12, samplerate / 1000)
    } else if samplerate.is_multiple_of(10) && samplerate < 655_350 {
        (14, samplerate / 10)
    } else if samplerate < 65535 {
        (13, samplerate)
    } else {
        // No explicit code fits; rates >= 1_048_576 are rejected in
        // FlacEncoder::new (FFmpeg errors there too).
        (0, 0)
    }
}

/// Blocksize header code and explicit value for one frame.
fn blocksize_code(blocksize: usize) -> (u32, u32) {
    for (i, &entry) in BLOCKSIZE_TABLE.iter().enumerate() {
        if blocksize as u32 == entry && entry != 0 {
            return (i as u32, 0);
        }
    }
    if blocksize <= 256 {
        (6, (blocksize - 1) as u32)
    } else {
        (7, (blocksize - 1) as u32)
    }
}

/// Bits-per-sample header code (`sample_size_table` in flac.c).
fn bps_code(bps: u32) -> u32 {
    match bps {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        32 => 7,
        _ => 0,
    }
}

/// Write a frame/sample number as FLAC UTF-8 (the `PUT_UTF8` macro in
/// FFmpeg's `put_bits.h`). Only values below 2^31 are used by this
/// encoder (the frame counter), which is the range the decoder's
/// `get_utf8` accepts.
fn write_utf8(w: &mut BitWriter, val: u32) {
    // (exclusive upper bound, payload bits in the lead byte)
    const RANGES: [(u32, u32); 6] = [
        (0x80, 7),
        (0x800, 5),
        (0x10000, 4),
        (0x200000, 3),
        (0x4000000, 2),
        (0x80000000, 1),
    ];
    for &(limit, lead_payload) in &RANGES {
        if val < limit {
            let total_payload = match lead_payload {
                7 => 7,
                5 => 11,
                4 => 16,
                3 => 21,
                2 => 26,
                _ => 31,
            };
            let lead_prefix: u64 = match lead_payload {
                7 => 0x00,
                5 => 0xC0,
                4 => 0xE0,
                3 => 0xF0,
                2 => 0xF8,
                _ => 0xFC,
            };
            let lead_bits = 8 - lead_payload;
            let lead_value = lead_prefix | ((val >> (total_payload - lead_payload)) as u64);
            w.put_bits(8, lead_value);
            let mut shift = total_payload - lead_payload;
            while shift >= 6 {
                shift -= 6;
                w.put_bits(8, 0x80 | (((val >> shift) & 0x3F) as u64));
            }
            debug_assert_eq!(lead_bits + lead_payload, 8);
            return;
        }
    }
    debug_assert!(val < 0x8000_0000, "frame number out of UTF-8 range");
}

/// Estimate of the largest frame for `blocksize` samples, mirroring
/// `flac_get_max_frame_size` (verbatim upper bound). Frames larger
/// than this are re-encoded verbatim-only.
fn max_frame_size(blocksize: usize, channels: usize, bps: u32) -> usize {
    let mut count = 16usize;
    count += channels * (7 + bps as usize).div_ceil(8);
    if channels == 2 {
        count += ((2 * bps as usize + 1) * blocksize).div_ceil(8);
    } else {
        count += (channels * bps as usize * blocksize).div_ceil(8);
    }
    count + 2
}

/// Decorrelated channels ready to write: the wasted-shifted samples
/// and their subframe plans.
struct PlannedChannels {
    shifted: Vec<Vec<i64>>,
    plans: Vec<Plan>,
}

/// Channel signals and effective bits per sample for a forced stereo
/// decorrelation mode (0 independent, 1 left/side, 2 right/side,
/// 3 mid/side).
fn decorrelated_channels(
    mode: u32,
    left: &[i64],
    right: &[i64],
    bps: u32,
) -> (Vec<Vec<i64>>, Vec<u32>) {
    let side: Vec<i64> = left.iter().zip(right).map(|(&l, &r)| l - r).collect();
    match mode {
        1 => (vec![left.to_vec(), side], vec![bps, bps + 1]),
        2 => (vec![side, right.to_vec()], vec![bps + 1, bps]),
        3 => {
            let mid: Vec<i64> = left
                .iter()
                .zip(right)
                .map(|(&l, &r)| (l + r) >> 1)
                .collect();
            (vec![mid, side], vec![bps, bps + 1])
        }
        _ => (vec![left.to_vec(), right.to_vec()], vec![bps, bps]),
    }
}

/// Resolved encoder options (FFmpeg `CompressionOptions` subset).
#[derive(Debug, Clone)]
struct Options {
    lpc_type: LpcType,
    min_order: usize,
    max_order: usize,
    min_partition: u32,
    max_partition: u32,
    /// -1 auto, otherwise 0 independent, 1 left/side, 2 right/side,
    /// 3 mid/side.
    ch_mode: i32,
    coeff_precision: u32,
    block_time_ms: i32,
    frame_size: Option<usize>,
    bits_per_raw_sample: Option<i32>,
}

fn opt_i64(options: &CodecOptions, key: &str) -> Option<i64> {
    options.get_i64(key)
}

impl Options {
    fn from_options(options: &CodecOptions) -> Result<Self> {
        // Compression level: FFmpeg defaults to 5 when unset/negative
        // and rejects levels above 12.
        let level = match opt_i64(options, "compression_level")
            .or_else(|| opt_i64(options, "level"))
            .unwrap_or(-1)
        {
            v if v < 0 => 5,
            v if v > 12 => return Err(Error::InvalidArgument),
            v => v as usize,
        };

        let block_time_ms = opt_i64(options, "block_time_ms")
            .map(|v| v.clamp(0, i32::MAX as i64) as i32)
            .unwrap_or([27, 27, 27, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105][level]);

        let mut lpc_type = match options.get("lpc_type") {
            None => None,
            Some("none") => Some(LpcType::None),
            Some("fixed") => Some(LpcType::Fixed),
            Some("levinson") => Some(LpcType::Levinson),
            // FFmpeg's Cholesky analysis is not ported; the
            // Levinson solver above is the documented substitute.
            Some("cholesky") => {
                warn!("flac: lpc_type=cholesky not ported, using levinson");
                Some(LpcType::Levinson)
            }
            Some(other) => {
                warn!(other, "flac: unknown lpc_type, using level default");
                None
            }
        };
        if lpc_type.is_none() {
            lpc_type = Some(
                [LpcType::Fixed, LpcType::Fixed, LpcType::Fixed][..]
                    .get(level)
                    .copied()
                    .unwrap_or(LpcType::Levinson),
            );
        }
        let lpc_type = lpc_type.expect("lpc type resolved");

        let mut min_order = opt_i64(options, "min_prediction_order")
            .map(|v| v.clamp(-1, i32::MAX as i64) as i32)
            .unwrap_or([2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1][level]);
        let mut max_order = opt_i64(options, "max_prediction_order")
            .map(|v| v.clamp(-1, i32::MAX as i64) as i32)
            .unwrap_or([3, 4, 4, 6, 8, 8, 8, 8, 12, 12, 12, 32, 32][level]);

        let min_partition = opt_i64(options, "min_partition_order")
            .map(|v| v.clamp(0, MAX_PARTITION_ORDER as i64) as u32)
            .unwrap_or([2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][level]);
        let max_partition = opt_i64(options, "max_partition_order")
            .map(|v| v.clamp(0, MAX_PARTITION_ORDER as i64) as u32)
            .unwrap_or([2, 2, 3, 3, 3, 8, 8, 8, 8, 8, 8, 8, 8][level]);
        if min_partition > max_partition {
            return Err(Error::InvalidArgument);
        }

        if lpc_type == LpcType::None {
            min_order = 0;
            max_order = 0;
        } else if lpc_type == LpcType::Fixed {
            min_order = min_order.min(4);
            max_order = max_order.min(4);
        } else if min_order < 1 {
            min_order = 1;
        }
        if max_order < min_order || max_order > 32 || min_order < 0 {
            return Err(Error::InvalidArgument);
        }

        let ch_mode = match options.get("ch_mode") {
            None => -1,
            Some("auto") => -1,
            Some("indep") | Some("independent") => 0,
            Some("left_side") => 1,
            Some("right_side") => 2,
            Some("mid_side") => 3,
            Some(other) => match other.parse::<i32>() {
                Ok(v @ -1..=3) => v,
                _ => return Err(Error::InvalidArgument),
            },
        };

        let coeff_precision = match options.get_i64("lpc_coeff_precision") {
            None => 15,
            Some(v @ 1..=15) => v as u32,
            Some(_) => return Err(Error::InvalidArgument),
        };

        let frame_size =
            match opt_i64(options, "frame_size").or_else(|| opt_i64(options, "blocksize")) {
                None => None,
                Some(v) if (FLAC_MIN_BLOCKSIZE as i64..=FLAC_MAX_BLOCKSIZE as i64).contains(&v) => {
                    Some(v as usize)
                }
                Some(_) => return Err(Error::InvalidArgument),
            };

        let bits_per_raw_sample = opt_i64(options, "bits_per_raw_sample")
            .or_else(|| opt_i64(options, "bps"))
            .map(|v| v.clamp(0, i32::MAX as i64) as i32);

        // Accepted for FFmpeg option compatibility; this encoder
        // always searches Rice parameters exactly.
        if let Some(v) = options.get_bool("exact_rice_parameters") {
            let _ = v;
        }
        if options.get("prediction_order_method").is_some() {
            warn!("flac: prediction_order_method ignored (orders are searched exhaustively)");
        }

        Ok(Self {
            lpc_type,
            min_order: min_order as usize,
            max_order: max_order as usize,
            min_partition,
            max_partition,
            ch_mode,
            coeff_precision,
            block_time_ms,
            frame_size,
            bits_per_raw_sample,
        })
    }

    fn subframe_options(&self) -> SubframeOptions {
        SubframeOptions {
            lpc_type: self.lpc_type,
            min_order: self.min_order,
            max_order: self.max_order,
            min_partition: self.min_partition,
            max_partition: self.max_partition,
            coeff_precision: self.coeff_precision,
        }
    }
}

/// Native FLAC encoder. See the crate documentation for the scope.
pub struct FlacEncoder {
    sample_rate: u32,
    sr_code: u32,
    sr_extra: u32,
    channels: usize,
    /// Stream bits per sample: 16, 24 or 32.
    bps: u32,
    /// Full frame size in samples per channel.
    blocksize: usize,
    options: Options,
    time_base: Rational,
    /// Per-channel input samples (at stream bps scale) not yet framed.
    buffered: Vec<Vec<i64>>,
    pending: VecDeque<Packet>,
    draining: bool,
    drained: bool,
    frame_count: u32,
    /// Total input samples seen (STREAMINFO sample count, MD5 input).
    sample_count: u64,
    /// Samples already encoded into packets (for packet pts).
    samples_encoded: u64,
    base_pts: Option<i64>,
    base_sample_index: u64,
    md5_ctx: Option<md5::Md5>,
    final_md5: Option<[u8; 16]>,
    final_extradata: Option<Vec<u8>>,
    min_framesize: Option<u32>,
    max_framesize: Option<u32>,
    frames_encoded: u64,
}

impl FlacEncoder {
    /// Create an encoder from a builder.
    ///
    /// Sample format handling mirrors `flac_encode_init` with one
    /// deviation: FFmpeg truncates S32 input to 24 bps unless the
    /// caller set `bits_per_raw_sample`, which this builder cannot
    /// express, so S32 defaults to a lossless 32 bps here. Pass
    /// `bits_per_raw_sample=24` to encode 24 bps (values are shifted
    /// right by 8 exactly like FFmpeg's `COPY_SAMPLES`).
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        let channels = builder.channel_layout.nb_channels;
        if !(1..=FLAC_MAX_CHANNELS as i32).contains(&channels) {
            return Err(Error::InvalidArgument);
        }
        if builder.sample_rate == 0 || builder.sample_rate >= 1_048_576 {
            return Err(Error::InvalidArgument);
        }
        let options = Options::from_options(&builder.options)?;
        let bps = match builder.sample_format {
            SampleFormat::S16 | SampleFormat::S16p => 16,
            SampleFormat::S32 | SampleFormat::S32p => match options.bits_per_raw_sample {
                Some(v) if v > 0 && v <= 24 => 24,
                _ => 32,
            },
            _ => return Err(Error::InvalidArgument),
        };
        let blocksize = options
            .frame_size
            .unwrap_or_else(|| select_blocksize(builder.sample_rate, options.block_time_ms));
        let (sr_code, sr_extra) = sample_rate_code(builder.sample_rate);
        let time_base = if builder.time_base.num > 0 && builder.time_base.den > 0 {
            builder.time_base
        } else {
            Rational::new(1, builder.sample_rate as i32)
        };
        Ok(Self {
            sample_rate: builder.sample_rate,
            sr_code,
            sr_extra,
            channels: channels as usize,
            bps,
            blocksize,
            options,
            time_base,
            buffered: vec![Vec::new(); channels as usize],
            pending: VecDeque::new(),
            draining: false,
            drained: false,
            frame_count: 0,
            sample_count: 0,
            samples_encoded: 0,
            base_pts: None,
            base_sample_index: 0,
            md5_ctx: Some(md5::Md5::new()),
            final_md5: None,
            final_extradata: None,
            min_framesize: None,
            max_framesize: None,
            frames_encoded: 0,
        })
    }

    /// Pack the current STREAMINFO state into its 34-byte form
    /// (`write_streaminfo` in flacenc.c, fixed blocking strategy:
    /// min blocksize = max blocksize).
    fn pack_streaminfo(&self, finalized: bool) -> [u8; 34] {
        let estimate = max_frame_size(self.blocksize, self.channels, self.bps) as u32;
        let (min_framesize, max_framesize) = match (self.min_framesize, self.max_framesize) {
            (Some(lo), Some(hi)) => (lo, hi),
            _ => (estimate, estimate),
        };
        let md5sum = if finalized {
            self.final_md5.unwrap_or([0u8; 16])
        } else {
            [0u8; 16]
        };
        let mut out = [0u8; 34];
        out[0..2].copy_from_slice(&(self.blocksize as u16).to_be_bytes());
        out[2..4].copy_from_slice(&(self.blocksize as u16).to_be_bytes());
        out[4] = (min_framesize >> 16) as u8;
        out[5] = (min_framesize >> 8) as u8;
        out[6] = min_framesize as u8;
        out[7] = (max_framesize >> 16) as u8;
        out[8] = (max_framesize >> 8) as u8;
        out[9] = max_framesize as u8;
        let packed: u64 = ((self.sample_rate as u64 & 0xf_ffff) << 44)
            | (((self.channels as u64 - 1) & 0x7) << 41)
            | (((self.bps as u64 - 1) & 0x1f) << 36)
            | (self.sample_count & 0xf_ffff_ffff);
        out[10..18].copy_from_slice(&packed.to_be_bytes());
        out[18..34].copy_from_slice(&md5sum);
        out
    }

    /// Feed one sample (at stream bps scale) to the MD5 in
    /// interleaved order, little-endian at the stream bps.
    fn feed_md5(&mut self, value: i32) {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&value.to_le_bytes());
        let n = (self.bps as usize).div_ceil(8);
        if let Some(ctx) = &mut self.md5_ctx {
            ctx.update(&bytes[..n]);
        }
    }

    /// Convert one raw input sample to the stream bps scale.
    fn to_bps_value(&self, raw: i32) -> i64 {
        match self.bps {
            24 => (raw >> 8) as i64,
            _ => raw as i64,
        }
    }

    fn read_sample(data: &[u8], offset: usize, bytes: usize) -> Result<i32> {
        let slice = data.get(offset..offset + bytes).ok_or(Error::InvalidData)?;
        Ok(match bytes {
            2 => i16::from_ne_bytes([slice[0], slice[1]]) as i32,
            _ => i32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]),
        })
    }

    /// Append one input frame's samples (converting format, feeding
    /// the MD5 in interleaved order) to the per-channel buffers.
    fn push_frame(&mut self, frame: &Frame) -> Result<()> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        let frame_channels = audio.channel_layout.nb_channels;
        if frame_channels != 0 && frame_channels as usize != self.channels {
            return Err(Error::InvalidArgument);
        }
        let n = audio.nb_samples as usize;
        let (bytes_per_sample, planar) = match audio.format {
            SampleFormat::S16 => (2usize, false),
            SampleFormat::S16p => (2, true),
            SampleFormat::S32 => (4, false),
            SampleFormat::S32p => (4, true),
            _ => return Err(Error::PatchwelcomeNotImplemented),
        };
        // The declared input width must match the stream bps family:
        // 16 bps streams take S16 input, 24/32 bps streams take S32.
        if (bytes_per_sample == 2) != (self.bps == 16) {
            return Err(Error::PatchwelcomeNotImplemented);
        }

        let expected_planes = if planar { self.channels } else { 1 };
        if audio.planes.len() != expected_planes {
            return Err(Error::InvalidData);
        }
        let required_bytes = if planar {
            n.checked_mul(bytes_per_sample).ok_or(Error::InvalidData)?
        } else {
            n.checked_mul(self.channels)
                .and_then(|samples| samples.checked_mul(bytes_per_sample))
                .ok_or(Error::InvalidData)?
        };
        for plane in &audio.planes {
            let end = plane
                .offset
                .checked_add(required_bytes)
                .ok_or(Error::InvalidData)?;
            if end > plane.buffer.data().len() {
                return Err(Error::InvalidData);
            }
        }
        if n == 0 {
            return Ok(());
        }

        // Decode the complete frame before changing encoder state, so a
        // rejected frame cannot leave a partial sample or MD5 update.
        let mut values = vec![vec![0i64; n]; self.channels];
        if planar {
            for (ch, plane) in audio.planes.iter().enumerate() {
                for i in 0..n {
                    let offset = plane
                        .offset
                        .checked_add(i.checked_mul(bytes_per_sample).ok_or(Error::InvalidData)?)
                        .ok_or(Error::InvalidData)?;
                    let raw = Self::read_sample(plane.buffer.data(), offset, bytes_per_sample)?;
                    values[ch][i] = self.to_bps_value(raw);
                }
            }
        } else {
            let plane = &audio.planes[0];
            let data = plane.buffer.data();
            for i in 0..n {
                for ch in 0..self.channels {
                    let sample_index = i
                        .checked_mul(self.channels)
                        .and_then(|index| index.checked_add(ch))
                        .ok_or(Error::InvalidData)?;
                    let offset = plane
                        .offset
                        .checked_add(
                            sample_index
                                .checked_mul(bytes_per_sample)
                                .ok_or(Error::InvalidData)?,
                        )
                        .ok_or(Error::InvalidData)?;
                    let raw = Self::read_sample(data, offset, bytes_per_sample)?;
                    values[ch][i] = self.to_bps_value(raw);
                }
            }
        }

        if self.base_pts.is_none() && frame.pts != NOPTS_VALUE {
            let base = if frame.time_base.num > 0
                && frame.time_base.den > 0
                && frame.time_base != self.time_base
            {
                rescale_q(frame.pts, frame.time_base, self.time_base)
            } else {
                frame.pts
            };
            self.base_pts = Some(base);
            self.base_sample_index = self.sample_count;
        }

        // Sample-major order keeps the MD5 interleaved even for planar
        // input.
        for i in 0..n {
            for ch in 0..self.channels {
                let value = values[ch][i];
                self.feed_md5(value as i32);
                self.buffered[ch].push(value);
            }
        }
        self.sample_count += n as u64;
        Ok(())
    }

    fn packet_pts(&self) -> i64 {
        let offset = i128::from(self.samples_encoded) - i128::from(self.base_sample_index);
        let offset = i64::try_from(offset).unwrap_or(if offset < 0 { i64::MIN } else { i64::MAX });
        let converted = rescale_q(
            offset,
            Rational::new(1, self.sample_rate.max(1) as i32),
            self.time_base,
        );
        self.base_pts.unwrap_or(0).saturating_add(converted)
    }

    /// Encode one block (per-channel samples at stream bps) into a
    /// complete FLAC frame packet.
    fn encode_block(&mut self, block: Vec<Vec<i64>>) -> Vec<u8> {
        let n = block[0].len();
        let (ch_mode, channels_data, obits, planned) = self.decorrelate(&block);
        let PlannedChannels { shifted, plans } = match planned {
            Some(planned) => planned,
            None => {
                let (shifted, plans) = self.plan_frame(&channels_data, &obits, false);
                PlannedChannels { shifted, plans }
            }
        };
        let mut bytes = self.write_frame(ch_mode, &shifted, &plans);
        if bytes.len() > max_frame_size(n, self.channels, self.bps) {
            let (shifted, plans) = self.plan_frame(&channels_data, &obits, true);
            bytes = self.write_frame(ch_mode, &shifted, &plans);
        }
        let size = bytes.len() as u32;
        self.min_framesize = Some(self.min_framesize.map_or(size, |v| v.min(size)));
        self.max_framesize = Some(self.max_framesize.map_or(size, |v| v.max(size)));
        self.frames_encoded += 1;
        self.frame_count = self.frame_count.wrapping_add(1);
        bytes
    }

    /// Stereo decorrelation (FFmpeg `channel_decorrelation`), or
    /// independent channels for non-stereo streams. Returns the mode,
    /// the per-channel signals, their effective bits per sample (the
    /// side channel gets one extra bit; at 32 bps that is the 33 bps
    /// path) and, when the exact search already planned the winning
    /// pair, those plans.
    ///
    /// With `ch_mode` unset this searches all four assignments exactly:
    /// each candidate signal (left, right, mid, side) is planned once
    /// and the assignment with the smallest total subframe bits wins.
    /// FFmpeg instead estimates the mode from second-order residual
    /// magnitudes (`estimate_stereo_mode`); the exact search only
    /// changes the choice, never the bitstream's validity.
    fn decorrelate(
        &self,
        block: &[Vec<i64>],
    ) -> (u32, Vec<Vec<i64>>, Vec<u32>, Option<PlannedChannels>) {
        let bps = self.bps;
        if self.channels != 2 {
            return (0, block.to_vec(), vec![bps; self.channels], None);
        }
        let left = &block[0];
        let right = &block[1];
        if self.options.ch_mode >= 0 {
            let mode = self.options.ch_mode as u32;
            let (channels_data, obits) = decorrelated_channels(mode, left, right, bps);
            return (mode, channels_data, obits, None);
        }

        let sub_opts = self.options.subframe_options();
        let signals = [
            left.clone(),
            right.clone(),
            left.iter()
                .zip(right)
                .map(|(&l, &r)| (l + r) >> 1)
                .collect(),
            left.iter().zip(right).map(|(&l, &r)| l - r).collect(),
        ];
        // L, R and M keep the stream bps; the side channel needs one
        // more bit.
        let signal_obits = [bps, bps, bps, bps + 1];
        let mut planned: Vec<Option<(Vec<i64>, Plan)>> = signals
            .iter()
            .zip(signal_obits)
            .map(|(samples, obits)| Some(subframe::plan_channel(samples, obits, &sub_opts, false)))
            .collect();
        let bits = |i: usize| planned[i].as_ref().expect("candidate planned once").1.bits;
        // Scores in FFmpeg order: independent, left/side, right/side,
        // mid/side.
        let score = [
            bits(0) + bits(1),
            bits(0) + bits(3),
            bits(1) + bits(3),
            bits(2) + bits(3),
        ];
        let mut best = 0usize;
        for mode in 1..4 {
            if score[mode] < score[best] {
                best = mode;
            }
        }
        let (indexes, obits): ([usize; 2], [u32; 2]) = match best {
            1 => ([0, 3], [bps, bps + 1]),
            2 => ([3, 1], [bps + 1, bps]),
            3 => ([2, 3], [bps, bps + 1]),
            _ => ([0, 1], [bps, bps]),
        };
        let channels_data = indexes.iter().map(|&i| signals[i].clone()).collect();
        let mut shifted = Vec::with_capacity(2);
        let mut plans = Vec::with_capacity(2);
        for &i in &indexes {
            let (samples, plan) = planned[i].take().expect("candidate planned once");
            shifted.push(samples);
            plans.push(plan);
        }
        (
            best as u32,
            channels_data,
            obits.to_vec(),
            Some(PlannedChannels { shifted, plans }),
        )
    }

    /// Plan every channel of one frame (wasted bits plus the subframe
    /// search) and return the shifted samples with their plans.
    fn plan_frame(
        &self,
        channels_data: &[Vec<i64>],
        obits: &[u32],
        verbatim_only: bool,
    ) -> (Vec<Vec<i64>>, Vec<Plan>) {
        let sub_opts = self.options.subframe_options();
        let mut shifted = Vec::with_capacity(self.channels);
        let mut plans = Vec::with_capacity(self.channels);
        for ch in 0..self.channels {
            let (samples, plan) =
                subframe::plan_channel(&channels_data[ch], obits[ch], &sub_opts, verbatim_only);
            shifted.push(samples);
            plans.push(plan);
        }
        (shifted, plans)
    }

    /// Write one full frame: header (with CRC-8), planned subframes,
    /// CRC-16 footer.
    fn write_frame(&self, ch_mode: u32, shifted: &[Vec<i64>], plans: &[Plan]) -> Vec<u8> {
        let blocksize = shifted[0].len();

        let estimate = blocksize * self.channels * 4 + 64;
        let mut w = BitWriter::with_capacity(estimate);
        // Frame header (`write_frame_header` in flacenc.c): fixed
        // blocking strategy (the 0 bit after the sync code).
        let (bs_code, bs_extra) = blocksize_code(blocksize);
        w.put_bits(16, 0xFFF8);
        w.put_bits(4, bs_code as u64);
        w.put_bits(4, self.sr_code as u64);
        let channel_assignment = if ch_mode == 0 {
            (self.channels - 1) as u64
        } else {
            (ch_mode + FLAC_MAX_CHANNELS - 1) as u64
        };
        w.put_bits(4, channel_assignment);
        w.put_bits(3, bps_code(self.bps) as u64);
        w.put_bits(1, 0);
        write_utf8(&mut w, self.frame_count);
        if bs_code == 6 {
            w.put_bits(8, bs_extra as u64);
        } else if bs_code == 7 {
            w.put_bits(16, bs_extra as u64);
        }
        if self.sr_code == 12 {
            w.put_bits(8, self.sr_extra as u64);
        } else if self.sr_code > 12 {
            w.put_bits(16, self.sr_extra as u64);
        }
        w.align();
        let header_crc = crc8_atm(w.bytes());
        w.put_bits(8, header_crc as u64);

        for ch in 0..self.channels {
            subframe::write(&mut w, &plans[ch], &shifted[ch]);
        }
        w.align();
        let footer_crc = crc16_ansi(w.bytes());
        w.put_bits(16, footer_crc as u64);
        w.finish()
    }

    fn make_packet(&mut self, bytes: Vec<u8>, n_samples: usize) -> Packet {
        let mut packet = Packet::new();
        packet.data = Buffer::from_slice(&bytes);
        packet.pts = self.packet_pts();
        packet.dts = packet.pts;
        packet.duration = rescale_q(
            n_samples as i64,
            Rational::new(1, self.sample_rate.max(1) as i32),
            self.time_base,
        );
        packet.flags = PacketFlags::KEY;
        self.samples_encoded += n_samples as u64;
        packet
    }

    /// Encode every complete block currently buffered.
    fn process_available(&mut self) -> Result<()> {
        while self.buffered[0].len() >= self.blocksize {
            let block: Vec<Vec<i64>> = self
                .buffered
                .iter_mut()
                .map(|buf| buf.drain(..self.blocksize).collect())
                .collect();
            let n = self.blocksize;
            let bytes = self.encode_block(block);
            let packet = self.make_packet(bytes, n);
            self.pending.push_back(packet);
        }
        Ok(())
    }

    /// Flush: encode a trailing partial block, finalize the MD5 and
    /// STREAMINFO, and queue the NEW_EXTRADATA packet (FFmpeg emits
    /// the same side-data packet from its flush path).
    fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        if !self.buffered[0].is_empty() {
            let n = self.buffered[0].len();
            let block: Vec<Vec<i64>> = self.buffered.iter_mut().map(std::mem::take).collect();
            let bytes = self.encode_block(block);
            let packet = self.make_packet(bytes, n);
            self.pending.push_back(packet);
        }
        if let Some(ctx) = self.md5_ctx.take() {
            self.final_md5 = Some(ctx.finalize());
        }
        self.drained = true;
        let streaminfo = self.pack_streaminfo(true);
        self.final_extradata = Some(streaminfo.to_vec());
        let mut packet = Packet::new();
        packet.pts = self.packet_pts();
        packet.dts = packet.pts;
        packet.side_data = vec![PacketSideData {
            data_type: PacketSideDataType::NewExtradata,
            data: streaminfo.to_vec(),
        }];
        self.pending.push_back(packet);
        Ok(())
    }
}

impl Encoder for FlacEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                if self.draining {
                    return Err(Error::InvalidArgument);
                }
                self.push_frame(frame)?;
                self.process_available()
            }
            None => {
                self.draining = true;
                self.drain()
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(packet) = self.pending.pop_front() {
            return Ok(packet);
        }
        if self.draining && self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        for buf in &mut self.buffered {
            buf.clear();
        }
        self.pending.clear();
        self.draining = false;
        self.drained = false;
        self.frame_count = 0;
        self.sample_count = 0;
        self.samples_encoded = 0;
        self.base_pts = None;
        self.base_sample_index = 0;
        self.md5_ctx = Some(md5::Md5::new());
        self.final_md5 = None;
        self.final_extradata = None;
        self.min_framesize = None;
        self.max_framesize = None;
        self.frames_encoded = 0;
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        match &self.final_extradata {
            Some(data) => Some(data.clone()),
            None => Some(self.pack_streaminfo(false).to_vec()),
        }
    }
}

struct FlacEncoderFactory;

impl EncoderFactory for FlacEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Flac,
            name: "flac",
            long_name: "FLAC (Free Lossless Audio Codec) [native encoder]",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSLESS,
            supported_sample_formats: &[
                SampleFormat::S16,
                SampleFormat::S16p,
                SampleFormat::S32,
                SampleFormat::S32p,
            ],
            supported_pixel_formats: &[],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(FlacEncoder::new(&builder)?))
    }
}

inventory::submit!(&FlacEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::frame::{FrameData, FramePlane};

    fn audio_frame(
        nb_samples: u32,
        format: SampleFormat,
        sample_rate: u32,
        channels: usize,
        planes: Vec<Vec<u8>>,
    ) -> Frame {
        let mut frame = Frame::new_audio(
            nb_samples,
            format,
            sample_rate,
            oxmpeg_core::channel_layout::ChannelLayout::unspec(channels as i32),
        );
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = planes
                .into_iter()
                .map(|data| FramePlane {
                    linesize: data.len(),
                    buffer: Buffer::from_slice(&data),
                    offset: 0,
                })
                .collect();
        }
        frame
    }

    #[test]
    fn blocksize_selection_matches_ffmpeg() {
        assert_eq!(select_blocksize(44100, 27), 1152);
        assert_eq!(select_blocksize(44100, 105), 4608);
        assert_eq!(select_blocksize(48000, 105), 4608);
        assert_eq!(select_blocksize(8000, 27), 192);
        assert_eq!(select_blocksize(192000, 105), 16384);
    }

    #[test]
    fn sample_rate_codes() {
        assert_eq!(sample_rate_code(44100), (9, 0));
        assert_eq!(sample_rate_code(48000), (10, 0));
        assert_eq!(sample_rate_code(44000), (12, 44));
        assert_eq!(sample_rate_code(44105), (13, 44105));
        assert_eq!(sample_rate_code(44110), (14, 4411));
        assert_eq!(sample_rate_code(12345), (13, 12345));
    }

    #[test]
    fn blocksize_and_bps_codes() {
        assert_eq!(blocksize_code(4096), (12, 0));
        assert_eq!(blocksize_code(192), (1, 0));
        assert_eq!(blocksize_code(100), (6, 99));
        assert_eq!(blocksize_code(1000), (7, 999));
        assert_eq!(bps_code(16), 4);
        assert_eq!(bps_code(24), 6);
        assert_eq!(bps_code(32), 7);
    }

    #[test]
    fn utf8_roundtrip_lengths() {
        // Byte lengths per the FLAC UTF-8-coded number ranges.
        let cases = [
            (0u32, 1usize),
            (127, 1),
            (128, 2),
            (0x7FF, 2),
            (0x800, 3),
            (0xFFFF, 3),
            (0x10000, 4),
            (0x1FFFFF, 4),
            (0x200000, 5),
            (0x3FFFFFF, 5),
            (0x4000000, 6),
            (0x7FFFFFFF, 6),
        ];
        for (value, expected_len) in cases {
            let mut w = BitWriter::with_capacity(16);
            write_utf8(&mut w, value);
            assert_eq!(w.finish().len(), expected_len, "value={value:#x}");
        }
    }

    #[test]
    fn stereo_search_prefers_cheapest_assignment() {
        let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
        builder.sample_rate = 44100;
        builder.sample_format = SampleFormat::S16;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(2);
        builder.time_base = Rational::new(1, 44100);
        let enc = FlacEncoder::new(&builder).unwrap();

        // Identical channels: the side channel is all zero, so any
        // decorrelated mode beats independent.
        let left: Vec<i64> = (0..1024).map(|i| ((i * i) % 251) as i64 - 125).collect();
        let (mode, _, _, _) = enc.decorrelate(&[left.clone(), left.clone()]);
        assert_ne!(mode, 0);

        // Negated channels: the mid channel is all zero, so mid/side
        // is strictly cheapest.
        let right: Vec<i64> = left.iter().map(|v| -v).collect();
        let (mode, _, _, _) = enc.decorrelate(&[left, right]);
        assert_eq!(mode, 3);
    }

    #[test]
    fn level_defaults_follow_ffmpeg_tables() {
        let opts = Options::from_options(&CodecOptions::new()).unwrap();
        assert_eq!(opts.lpc_type, LpcType::Levinson);
        assert_eq!(opts.min_order, 1);
        assert_eq!(opts.max_order, 8); // FFmpeg level 5.
        assert_eq!(opts.block_time_ms, 105);
        assert_eq!((opts.min_partition, opts.max_partition), (0, 8));

        let mut level8 = CodecOptions::new();
        level8.set("compression_level", "8");
        let opts = Options::from_options(&level8).unwrap();
        assert_eq!(opts.max_order, 12);

        let mut level12 = CodecOptions::new();
        level12.set("compression_level", "12");
        let opts = Options::from_options(&level12).unwrap();
        assert_eq!(opts.max_order, 32);

        let mut level0 = CodecOptions::new();
        level0.set("compression_level", "0");
        let opts = Options::from_options(&level0).unwrap();
        assert_eq!(opts.lpc_type, LpcType::Fixed);
        assert_eq!(opts.block_time_ms, 27);
        assert_eq!((opts.min_order, opts.max_order), (2, 3));
    }

    #[test]
    fn invalid_options_rejected() {
        let mut bad = CodecOptions::new();
        bad.set("compression_level", "13");
        assert!(Options::from_options(&bad).is_err());
        let mut bad = CodecOptions::new();
        bad.set("min_partition_order", "5");
        bad.set("max_partition_order", "2");
        assert!(Options::from_options(&bad).is_err());
        let mut bad = CodecOptions::new();
        bad.set("lpc_coeff_precision", "16");
        assert!(Options::from_options(&bad).is_err());
        let mut bad = CodecOptions::new();
        bad.set("frame_size", "8");
        assert!(Options::from_options(&bad).is_err());
    }

    #[test]
    fn level_zero_flushes_17_sample_tail() {
        let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
        builder.sample_rate = 44100;
        builder.sample_format = SampleFormat::S32;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(1);
        builder.time_base = Rational::new(1, 44100);
        builder = builder.option("compression_level", "0");
        let mut enc = FlacEncoder::new(&builder).unwrap();

        let mut bytes = Vec::with_capacity(17 * 4);
        for sample in 0..17i32 {
            bytes.extend_from_slice(&sample.to_ne_bytes());
        }
        let frame = audio_frame(17, SampleFormat::S32, 44100, 1, vec![bytes]);
        enc.send_frame(Some(&frame)).unwrap();
        enc.send_frame(None).unwrap();

        let packet = enc.receive_packet().unwrap();
        assert!(!packet.data.data().is_empty());
    }

    #[test]
    fn rejected_frame_leaves_encoder_state_unchanged() {
        let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
        builder.sample_rate = 44100;
        builder.sample_format = SampleFormat::S16;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(2);
        builder.time_base = Rational::new(1, 44100);
        let mut enc = FlacEncoder::new(&builder).unwrap();

        let mut rejected = audio_frame(2, SampleFormat::S16, 44100, 2, vec![vec![1, 0, 2, 0]]);
        rejected.pts = 100;
        rejected.time_base = Rational::new(1, 44100);
        assert!(enc.send_frame(Some(&rejected)).is_err());
        assert!(enc.buffered.iter().all(|channel| channel.is_empty()));
        assert_eq!(enc.sample_count, 0);
        assert!(enc.base_pts.is_none());

        let valid_bytes = vec![3u8, 0, 4, 0];
        let valid = audio_frame(1, SampleFormat::S16, 44100, 2, vec![valid_bytes.clone()]);
        enc.send_frame(Some(&valid)).unwrap();
        enc.send_frame(None).unwrap();
        assert_eq!(enc.final_md5, Some(md5(&valid_bytes)));
    }

    #[test]
    fn packet_pts_preserves_samples_before_first_known_pts() {
        let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
        builder.sample_rate = 10;
        builder.sample_format = SampleFormat::S16;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(1);
        builder.time_base = Rational::new(1, 10);
        builder = builder.option("frame_size", "16");
        let mut enc = FlacEncoder::new(&builder).unwrap();

        let first = audio_frame(8, SampleFormat::S16, 10, 1, vec![vec![0; 16]]);
        enc.send_frame(Some(&first)).unwrap();
        let mut second = audio_frame(8, SampleFormat::S16, 10, 1, vec![vec![1; 16]]);
        second.pts = 100;
        second.time_base = Rational::new(1, 10);
        enc.send_frame(Some(&second)).unwrap();

        let packet = enc.receive_packet().unwrap();
        assert_eq!(packet.pts, 92);
    }

    #[test]
    fn builder_validation() {
        let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
        builder.sample_rate = 44100;
        builder.sample_format = SampleFormat::S16;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(2);
        assert!(FlacEncoder::new(&builder).is_ok());

        builder.sample_format = SampleFormat::Flt;
        assert!(FlacEncoder::new(&builder).is_err());

        builder.sample_format = SampleFormat::S16;
        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(9);
        assert!(FlacEncoder::new(&builder).is_err());

        builder.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(1);
        builder.sample_rate = 0;
        assert!(FlacEncoder::new(&builder).is_err());
    }
}
