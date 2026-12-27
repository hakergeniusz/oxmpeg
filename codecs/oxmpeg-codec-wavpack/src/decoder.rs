//! WavPack decoder, ported from FFmpeg `libavcodec/wavpack.c`.
//!
//! Supported: integer PCM (16-bit and 32-bit output), floating-point output
//! (FLTP), hybrid mode (lossy, or lossless when a correction stream is
//! supplied), mono, stereo, false stereo and multichannel block sequences.
//! DSD blocks (copy, fast and high modes) decode to the raw DSD bitstream,
//! exposed as packed U8 bytes because the workspace has no DSD sample
//! format.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use tracing::{debug, warn};

use crate::bitreader::BitReader;
use crate::data::{wp_exp2, wp_log2};

/// `MAX_TERMS` from `libavcodec/wavpack.h`.
const MAX_TERMS: usize = 16;
/// `MAX_TERM` from `libavcodec/wavpack.h`.
const MAX_TERM: usize = 8;
/// `WV_HEADER_SIZE` from `libavcodec/wavpack.h`.
const WV_HEADER_SIZE: usize = 32;
const WV_MONO: u32 = 0x0000_0004;
const WV_JOINT_STEREO: u32 = 0x0000_0010;
const WV_FLOAT_DATA: u32 = 0x0000_0080;
const WV_FALSE_STEREO: u32 = 0x4000_0000;
const WV_DSD_DATA: u32 = 0x8000_0000;
const WV_HYBRID_MODE: u32 = 0x0000_0008;
const WV_HYBRID_BITRATE: u32 = 0x0000_0200;
const WV_INITIAL_BLOCK: u32 = 0x0000_0800;
const WV_FINAL_BLOCK: u32 = 0x0000_1000;
const WV_SINGLE_BLOCK: u32 = WV_INITIAL_BLOCK | WV_FINAL_BLOCK;
const WV_MAX_SAMPLES: u32 = 150_000;

// `WV_FLT_*` from `libavcodec/wavpack.h`.
const WV_FLT_SHIFT_ONES: u32 = 0x01;
const WV_FLT_SHIFT_SAME: u32 = 0x02;
const WV_FLT_SHIFT_SENT: u32 = 0x04;
const WV_FLT_ZERO_SENT: u32 = 0x08;
const WV_FLT_ZERO_SIGN: u32 = 0x10;

/// `AV_INPUT_BUFFER_PADDING_SIZE`: zero padding FFmpeg guarantees after every
/// packet buffer, which `wv_get_value_float()` accounts for when deciding
/// whether a full float can still be read.
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;

// `enum WP_ID` from wavpack.h.
const WP_ID_DECTERMS: u8 = 2;
const WP_ID_DECWEIGHTS: u8 = 3;
const WP_ID_DECSAMPLES: u8 = 4;
const WP_ID_ENTROPY: u8 = 5;
const WP_ID_HYBRID: u8 = 6;
const WP_ID_FLOATINFO: u8 = 8;
const WP_ID_INT32INFO: u8 = 9;
const WP_ID_DATA: u8 = 10;
const WP_ID_EXTRABITS: u8 = 12;
const WP_ID_CHANINFO: u8 = 13;
const WP_ID_DSD_DATA: u8 = 14;
const WP_ID_SAMPLE_RATE: u8 = 0x27;

const WP_IDF_MASK: u8 = 0x3F;
const WP_IDF_ODD: u8 = 0x40;
const WP_IDF_LONG: u8 = 0x80;

// DSD range coder constants, from `libavcodec/wavpack.c`.
const PTABLE_BITS: usize = 8;
const PTABLE_BINS: usize = 1 << PTABLE_BITS;
const PTABLE_MASK: i32 = PTABLE_BINS as i32 - 1;
const UP: i32 = 0x0100_00fe;
const DOWN: i32 = 0x0001_0000;
const DECAY: u32 = 8;
const PRECISION: u32 = 20;
const VALUE_ONE: i32 = 1 << PRECISION;
const PRECISION_USE: u32 = 12;
const RATE_S: u8 = 20;
const MAX_HISTORY_BITS: u8 = 5;
const MAX_HISTORY_BINS: usize = 1 << MAX_HISTORY_BITS;
/// `MAX_BIN_BYTES` from `wavpack.c` (for value_lookup, per bin).
const MAX_BIN_BYTES: usize = 1280;
/// The value FFmpeg's `wv_dsd_silence()` writes when a block's CRC fails.
const DSD_SILENCE: u8 = 0x69;

/// `wv_rates` from `libavcodec/wavpack.h`; index 15 means "custom rate".
const WV_RATES: [u32; 16] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000, 0,
];

/// `Decorr` from `wavpack.h`.
#[derive(Clone, Copy, Default)]
struct Decorr {
    delta: i32,
    value: i32,
    weight_a: i32,
    weight_b: i32,
    samples_a: [i32; MAX_TERM],
    samples_b: [i32; MAX_TERM],
}

/// `WvChannel` from `wavpack.h`.
#[derive(Clone, Copy, Default)]
struct WvChannel {
    median: [i32; 3],
    slow_level: i32,
    error_limit: i32,
    bitrate_acc: u32,
    bitrate_delta: u32,
}

/// Per-block state, equivalent to `WavpackFrameContext`.
struct FrameContext {
    stereo: bool,
    stereo_in: bool,
    joint: bool,
    crc: u32,
    samples: usize,
    terms: usize,
    decorr: [Decorr; MAX_TERMS],
    zero: i32,
    one: i32,
    zeroes: i32,
    extra_bits: u32,
    and: u32,
    or: u32,
    shift: u32,
    post_shift: u32,
    /// CRC of the extra bits, from the `WP_ID_EXTRABITS` sub-block.
    crc_extra_bits: u32,
    hybrid: bool,
    hybrid_bitrate: bool,
    hybrid_maxclip: i32,
    hybrid_minclip: i32,
    float_flag: u32,
    float_shift: u32,
    float_max_exp: i32,
    ch: [WvChannel; 2],
}

impl FrameContext {
    fn new() -> Self {
        Self {
            stereo: false,
            stereo_in: false,
            joint: false,
            crc: 0,
            samples: 0,
            terms: 0,
            decorr: [Decorr::default(); MAX_TERMS],
            zero: 0,
            one: 0,
            zeroes: 0,
            extra_bits: 0,
            and: 0,
            or: 0,
            shift: 0,
            post_shift: 0,
            crc_extra_bits: 0,
            hybrid: false,
            hybrid_bitrate: false,
            hybrid_maxclip: 0,
            hybrid_minclip: 0,
            float_flag: 0,
            float_shift: 0,
            float_max_exp: 0,
            ch: [WvChannel::default(); 2],
        }
    }
}

/// `GET_MED()` from `wavpack.h`.
fn get_med(c: &WvChannel, n: usize) -> i32 {
    (c.median[n] >> 4) + 1
}

/// `DEC_MED()` from `wavpack.h`.
fn dec_med(c: &mut WvChannel, n: usize) {
    let div = 128u32 >> n;
    let sum = c.median[n].wrapping_add(div as i32).wrapping_sub(2) as u32;
    let q = sum / div;
    c.median[n] = (c.median[n] as u32).wrapping_sub(q.wrapping_mul(2)) as i32;
}

/// `INC_MED()` from `wavpack.h`.
fn inc_med(c: &mut WvChannel, n: usize) {
    let div = 128u32 >> n;
    let sum = c.median[n].wrapping_add(div as i32) as u32;
    let q = sum / div;
    c.median[n] = (c.median[n] as u32).wrapping_add(q.wrapping_mul(5)) as i32;
}

/// `LEVEL_DECAY()` from `wavpack.c`.
fn level_decay(a: i32) -> i32 {
    a.wrapping_add(0x80) >> 8
}

/// `update_error_limit()` from `wavpack.c`. Returns `false` where the C
/// version returns `AVERROR_INVALIDDATA` (bitrate accumulator overflow).
fn update_error_limit(ctx: &mut FrameContext) -> bool {
    let mut br = [0i32; 2];
    let mut sl = [0i32; 2];
    for i in 0..=usize::from(ctx.stereo_in) {
        let ch = &mut ctx.ch[i];
        if ch.bitrate_acc > u32::MAX - ch.bitrate_delta {
            return false;
        }
        ch.bitrate_acc = ch.bitrate_acc.wrapping_add(ch.bitrate_delta);
        br[i] = (ch.bitrate_acc >> 16) as i32;
        sl[i] = level_decay(ch.slow_level);
    }
    if ctx.stereo_in && ctx.hybrid_bitrate {
        let balance = (sl[1]
            .wrapping_sub(sl[0])
            .wrapping_add(br[1])
            .wrapping_add(1))
            >> 1;
        if balance > br[0] {
            br[1] = br[0].wrapping_mul(2);
            br[0] = 0;
        } else if balance.wrapping_neg() > br[0] {
            br[0] = br[0].wrapping_mul(2);
            br[1] = 0;
        } else {
            br[1] = br[0].wrapping_add(balance);
            br[0] = br[0].wrapping_sub(balance);
        }
    }
    for i in 0..=usize::from(ctx.stereo_in) {
        if ctx.hybrid_bitrate {
            let diff = sl[i].wrapping_sub(br[i]);
            ctx.ch[i].error_limit = if diff > -0x100 {
                wp_exp2(diff.wrapping_add(0x100) as i16)
            } else {
                0
            };
        } else {
            ctx.ch[i].error_limit = wp_exp2(br[i] as i16);
        }
    }
    true
}

/// `UPDATE_WEIGHT_CLIP()` from `wavpack.h`.
fn update_weight_clip(weight: &mut i32, delta: i32, samples: i32, value: i32) {
    if samples != 0 && value != 0 {
        if (samples ^ value) < 0 {
            *weight = weight.wrapping_sub(delta);
            if *weight < -1024 {
                *weight = -1024;
            }
        } else {
            *weight = weight.wrapping_add(delta);
            if *weight > 1024 {
                *weight = 1024;
            }
        }
    }
}

/// `av_log2()`: floor(log2(v)), 0 for v == 0.
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

/// `get_unary_0_33()` from `unary.h`: zero-terminated unary code, max 33.
fn get_unary_0_33(gb: &mut BitReader<'_>) -> i32 {
    let mut i = 0;
    while i < 33 && gb.get_bits1() != 0 {
        i += 1;
    }
    i
}

/// `get_tail()` from `wavpack.c`.
fn get_tail(gb: &mut BitReader<'_>, k: u32) -> u32 {
    if k < 1 {
        return 0;
    }
    let p = av_log2(k);
    let e = ((1i64 << (p + 1)) - i64::from(k) - 1) as i32;
    let mut res = gb.get_bits_long(p) as i32;
    if res >= e {
        res = (res as u32)
            .wrapping_mul(2)
            .wrapping_sub(e as u32)
            .wrapping_add(gb.get_bits1()) as i32;
    }
    res as u32
}

/// The `error:` label of `wv_get_value()`.
fn wv_get_value_error(gb: &BitReader<'_>) -> (i32, bool) {
    let ret = gb.bits_left();
    if ret <= 0 {
        debug!("wavpack: too few bits ({ret}) left");
    }
    (0, true)
}

/// `wv_get_value()` from `wavpack.c`, including the hybrid error-limit path.
fn wv_get_value(ctx: &mut FrameContext, gb: &mut BitReader<'_>, channel: usize) -> (i32, bool) {
    let mut c = ctx.ch[channel];

    if (ctx.ch[0].median[0] as u32) < 2
        && (ctx.ch[1].median[0] as u32) < 2
        && ctx.zero == 0
        && ctx.one == 0
    {
        if ctx.zeroes != 0 {
            ctx.zeroes -= 1;
            if ctx.zeroes != 0 {
                c.slow_level -= level_decay(c.slow_level);
                ctx.ch[channel] = c;
                return (0, false);
            }
        } else {
            let mut t = get_unary_0_33(gb);
            if t >= 2 {
                if t >= 32 || gb.bits_left() < t - 1 {
                    return wv_get_value_error(gb);
                }
                t = gb.get_bits_long(t as u32 - 1) as i32 | (1 << (t - 1));
            } else if gb.bits_left() < 0 {
                return wv_get_value_error(gb);
            }
            ctx.zeroes = t;
            if ctx.zeroes != 0 {
                ctx.ch[0].median = [0; 3];
                ctx.ch[1].median = [0; 3];
                c.median = [0; 3];
                c.slow_level -= level_decay(c.slow_level);
                ctx.ch[channel] = c;
                return (0, false);
            }
        }
    }

    let mut t: i32;
    if ctx.zero != 0 {
        t = 0;
        ctx.zero = 0;
    } else {
        t = get_unary_0_33(gb);
        if gb.bits_left() < 0 {
            return wv_get_value_error(gb);
        }
        if t == 16 {
            let t2 = get_unary_0_33(gb);
            if t2 < 2 {
                if gb.bits_left() < 0 {
                    return wv_get_value_error(gb);
                }
                t += t2;
            } else {
                if t2 >= 32 || gb.bits_left() < t2 - 1 {
                    return wv_get_value_error(gb);
                }
                t += gb.get_bits_long(t2 as u32 - 1) as i32 | (1 << (t2 - 1));
            }
        }
        if ctx.one != 0 {
            ctx.one = t & 1;
            t = (t >> 1) + 1;
        } else {
            ctx.one = t & 1;
            t >>= 1;
        }
        ctx.zero = i32::from(ctx.one == 0);
    }

    if ctx.hybrid && channel == 0 && !update_error_limit(ctx) {
        return wv_get_value_error(gb);
    }
    // In C, `c` points into `ctx->ch`, so it sees the error limit that
    // `update_error_limit()` just wrote; refresh the local copy.
    c = ctx.ch[channel];

    let base: i32;
    let add: i32;
    match t {
        0 => {
            base = 0;
            add = get_med(&c, 0) - 1;
            dec_med(&mut c, 0);
        }
        1 => {
            base = get_med(&c, 0);
            add = get_med(&c, 1) - 1;
            inc_med(&mut c, 0);
            dec_med(&mut c, 1);
        }
        2 => {
            base = get_med(&c, 0).wrapping_add(get_med(&c, 1));
            add = get_med(&c, 2) - 1;
            inc_med(&mut c, 0);
            inc_med(&mut c, 1);
            dec_med(&mut c, 2);
        }
        _ => {
            base = get_med(&c, 0)
                .wrapping_add(get_med(&c, 1))
                .wrapping_add(get_med(&c, 2).wrapping_mul(t - 2));
            add = get_med(&c, 2) - 1;
            inc_med(&mut c, 0);
            inc_med(&mut c, 1);
            inc_med(&mut c, 2);
        }
    }
    let ret = if c.error_limit == 0 {
        let ret = base.wrapping_add(get_tail(gb, add as u32) as i32);
        if gb.bits_left() <= 0 {
            return wv_get_value_error(gb);
        }
        ret
    } else {
        // Hybrid: binary-search the tail instead of reading it.
        let mut base = base;
        let mut add = add;
        let mut mid = ((base as u32)
            .wrapping_mul(2)
            .wrapping_add(add as u32)
            .wrapping_add(1)
            >> 1) as i32;
        while add > c.error_limit {
            if gb.bits_left() <= 0 {
                return wv_get_value_error(gb);
            }
            if gb.get_bits1() != 0 {
                add = add.wrapping_sub(mid.wrapping_sub(base));
                base = mid;
            } else {
                add = mid.wrapping_sub(base).wrapping_sub(1);
            }
            mid = ((base as u32)
                .wrapping_mul(2)
                .wrapping_add(add as u32)
                .wrapping_add(1)
                >> 1) as i32;
        }
        mid
    };
    let sign = gb.get_bits1();
    if ctx.hybrid_bitrate {
        let decay = level_decay(c.slow_level);
        c.slow_level = c
            .slow_level
            .wrapping_add(wp_log2(ret as u32))
            .wrapping_sub(decay);
    }
    ctx.ch[channel] = c;
    if sign != 0 {
        (!ret, false)
    } else {
        (ret, false)
    }
}

/// `wv_get_value_integer()` from `wavpack.c`, lossless path only.
fn wv_get_value_integer(
    ctx: &FrameContext,
    crc: &mut u32,
    extra: Option<&mut BitReader<'_>>,
    mut s: u32,
) -> i32 {
    if ctx.extra_bits != 0 {
        s = s.wrapping_mul(1u32 << ctx.extra_bits);
        if let Some(gb) = extra
            && gb.bits_left() >= ctx.extra_bits as i32
        {
            s |= gb.get_bits_long(ctx.extra_bits);
            *crc = crc
                .wrapping_mul(9)
                .wrapping_add((s & 0xffff).wrapping_mul(3))
                .wrapping_add(s >> 16);
        }
    }

    let mut bit = (s & ctx.and) | ctx.or;
    bit = s
        .wrapping_add(bit)
        .wrapping_shl(ctx.shift)
        .wrapping_sub(bit);

    if ctx.hybrid {
        bit = (bit as i32).clamp(ctx.hybrid_minclip, ctx.hybrid_maxclip) as u32;
    }

    bit.wrapping_shl(ctx.post_shift) as i32
}

/// `wv_get_value_float()` from `wavpack.c`: turn the decorrelated integer
/// value into an IEEE-754 float, consuming mantissa/exponent/sign bits from
/// the extra-bits stream when the FLOATINFO flags ask for them.
fn wv_get_value_float(
    ctx: &FrameContext,
    crc: &mut u32,
    mut s: i32,
    mut extra: Option<&mut BitReader<'_>>,
) -> f32 {
    let mut sign: u32;
    let mut exp = ctx.float_max_exp;

    if extra.is_some() {
        let max_bits = 1 + 23 + 8 + 1;
        let left_bits = extra.as_ref().map(|gb| gb.bits_left()).unwrap_or(0);
        // FFmpeg's packet buffers are padded with zeros, so reads past the
        // end are safe up to the padding size.
        if left_bits + 8 * AV_INPUT_BUFFER_PADDING_SIZE < max_bits {
            return 0.0;
        }
    }

    if s != 0 {
        s = s.wrapping_mul((1u32 << ctx.float_shift) as i32);
        sign = u32::from(s < 0);
        if s < 0 {
            s = s.wrapping_neg();
        }
        if s as u32 >= 0x100_0000 {
            if let Some(gb) = extra.as_deref_mut()
                && gb.get_bits1() != 0
            {
                s = gb.get_bits(23) as i32;
            } else {
                s = 0;
            }
            exp = 255;
        } else if exp != 0 {
            let mut shift = 23 - av_log2(s as u32) as i32;
            exp = ctx.float_max_exp;
            if exp <= shift {
                exp -= 1;
                shift = exp;
            }
            exp -= shift;

            if shift != 0 {
                s = ((s as u32) << shift) as i32;
                if ctx.float_flag & WV_FLT_SHIFT_ONES != 0
                    || (extra.is_some()
                        && ctx.float_flag & WV_FLT_SHIFT_SAME != 0
                        && extra.as_deref_mut().map(|gb| gb.get_bits1()).unwrap_or(0) != 0)
                {
                    s |= (1i32 << shift) - 1;
                } else if ctx.float_flag & WV_FLT_SHIFT_SENT != 0
                    && let Some(gb) = extra.as_deref_mut()
                {
                    s |= gb.get_bits(shift as u32) as i32;
                }
            }
        } else {
            exp = ctx.float_max_exp;
        }
        s &= 0x7f_ffff;
    } else {
        sign = 0;
        exp = 0;
        if let Some(gb) = extra
            && ctx.float_flag & WV_FLT_ZERO_SENT != 0
        {
            if gb.get_bits1() != 0 {
                s = gb.get_bits(23) as i32;
                if ctx.float_max_exp >= 25 {
                    exp = gb.get_bits(8) as i32;
                }
                sign = gb.get_bits1();
            } else if ctx.float_flag & WV_FLT_ZERO_SIGN != 0 {
                sign = gb.get_bits1();
            }
        }
    }

    *crc = crc
        .wrapping_mul(27)
        .wrapping_add((s as u32).wrapping_mul(9))
        .wrapping_add((exp as u32).wrapping_mul(3))
        .wrapping_add(sign);

    f32::from_bits((sign << 31) | ((exp as u32) << 23) | (s as u32))
}

/// One decoded channel plane, typed by the decoder's output format.
#[derive(Clone)]
enum PlaneBuf {
    Int(Vec<i32>),
    Float(Vec<f32>),
    /// Packed bytes (DSD): one byte per sample, interleaved by channel.
    Bytes(Vec<u8>),
}

impl PlaneBuf {
    fn with_capacity(format: SampleFormat, capacity: usize) -> Self {
        if format == SampleFormat::Fltp {
            Self::Float(Vec::with_capacity(capacity))
        } else if format == SampleFormat::U8 {
            Self::Bytes(Vec::with_capacity(capacity))
        } else {
            Self::Int(Vec::with_capacity(capacity))
        }
    }

    fn push_int(&mut self, value: i32) {
        match self {
            Self::Int(samples) => samples.push(value),
            _ => unreachable!("integer sample for a non-integer plane"),
        }
    }

    fn push_float(&mut self, value: f32) {
        match self {
            Self::Float(samples) => samples.push(value),
            _ => unreachable!("float sample for a non-float plane"),
        }
    }

    /// `memset()` of the samples a truncated block did not produce.
    fn resize_zero(&mut self, len: usize) {
        match self {
            Self::Int(samples) => samples.resize(len, 0),
            Self::Float(samples) => samples.resize(len, 0.0),
            Self::Bytes(samples) => samples.resize(len, 0),
        }
    }

    fn to_frame_plane(&self, format: SampleFormat) -> FramePlane {
        let mut bytes = Vec::new();
        match self {
            Self::Int(samples) => {
                bytes.reserve(samples.len() * format.bytes_per_sample());
                for &s in samples {
                    match format {
                        SampleFormat::S16p => bytes.extend_from_slice(&(s as i16).to_le_bytes()),
                        _ => bytes.extend_from_slice(&s.to_le_bytes()),
                    }
                }
            }
            Self::Float(samples) => {
                bytes.reserve(samples.len() * 4);
                for s in samples {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
            Self::Bytes(samples) => bytes = samples.clone(),
        }
        FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        }
    }
}

/// `wv_unpack_stereo()` from `wavpack.c`.
fn wv_unpack_stereo(
    ctx: &mut FrameContext,
    gb: &mut BitReader<'_>,
    dst_l: &mut PlaneBuf,
    dst_r: &mut PlaneBuf,
    sample_fmt: SampleFormat,
    mut extra: Option<&mut BitReader<'_>>,
) {
    let s16 = sample_fmt == SampleFormat::S16p;
    let had_extra = extra.is_some();
    let mut pos = 0usize;
    let mut crc = 0xFFFF_FFFFu32;
    let mut crc_extra_bits = 0xFFFF_FFFFu32;
    let mut count = 0usize;
    let mut last = false;

    ctx.one = 0;
    ctx.zero = 0;
    ctx.zeroes = 0;

    loop {
        let (l, last_l) = wv_get_value(ctx, gb, 0);
        if last_l {
            last = true;
            break;
        }
        let (r, last_r) = wv_get_value(ctx, gb, 1);
        if last_r {
            last = true;
            break;
        }
        let mut l = l;
        let mut r = r;

        for i in 0..ctx.terms {
            let d = &mut ctx.decorr[i];
            let t = d.value;
            if t > 0 {
                let a: i32;
                let b: i32;
                let j: usize;
                if t > 8 {
                    if t & 1 != 0 {
                        a = 2u32
                            .wrapping_mul(d.samples_a[0] as u32)
                            .wrapping_sub(d.samples_a[1] as u32) as i32;
                        b = 2u32
                            .wrapping_mul(d.samples_b[0] as u32)
                            .wrapping_sub(d.samples_b[1] as u32) as i32;
                    } else {
                        a = (3u32
                            .wrapping_mul(d.samples_a[0] as u32)
                            .wrapping_sub(d.samples_a[1] as u32)
                            as i32)
                            >> 1;
                        b = (3u32
                            .wrapping_mul(d.samples_b[0] as u32)
                            .wrapping_sub(d.samples_b[1] as u32)
                            as i32)
                            >> 1;
                    }
                    d.samples_a[1] = d.samples_a[0];
                    d.samples_b[1] = d.samples_b[0];
                    j = 0;
                } else {
                    a = d.samples_a[pos];
                    b = d.samples_b[pos];
                    j = ((pos as i32 + t) & 7) as usize;
                }
                let l2 = if s16 {
                    let v = (d.weight_a as u32).wrapping_mul(a as u32).wrapping_add(512);
                    l.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    l.wrapping_add(((i64::from(d.weight_a) * i64::from(a) + 512) >> 10) as i32)
                };
                let r2 = if s16 {
                    let v = (d.weight_b as u32).wrapping_mul(b as u32).wrapping_add(512);
                    r.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    r.wrapping_add(((i64::from(d.weight_b) * i64::from(b) + 512) >> 10) as i32)
                };
                if a != 0 && l != 0 {
                    d.weight_a = d
                        .weight_a
                        .wrapping_sub(((((l ^ a) >> 30) & 2) - 1).wrapping_mul(d.delta));
                }
                if b != 0 && r != 0 {
                    d.weight_b = d
                        .weight_b
                        .wrapping_sub(((((r ^ b) >> 30) & 2) - 1).wrapping_mul(d.delta));
                }
                d.samples_a[j] = l2;
                d.samples_b[j] = r2;
                l = l2;
                r = r2;
            } else if t == -1 {
                let l2 = if s16 {
                    let v = (d.weight_a as u32)
                        .wrapping_mul(d.samples_a[0] as u32)
                        .wrapping_add(512);
                    l.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    l.wrapping_add(
                        ((i64::from(d.weight_a) * i64::from(d.samples_a[0]) + 512) >> 10) as i32,
                    )
                };
                update_weight_clip(&mut d.weight_a, d.delta, d.samples_a[0], l);
                l = l2;
                let r2 = if s16 {
                    let v = (d.weight_b as u32)
                        .wrapping_mul(l2 as u32)
                        .wrapping_add(512);
                    r.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    r.wrapping_add(((i64::from(d.weight_b) * i64::from(l2) + 512) >> 10) as i32)
                };
                update_weight_clip(&mut d.weight_b, d.delta, l2, r);
                r = r2;
                d.samples_a[0] = r;
            } else {
                let r2 = if s16 {
                    let v = (d.weight_b as u32)
                        .wrapping_mul(d.samples_b[0] as u32)
                        .wrapping_add(512);
                    r.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    r.wrapping_add(
                        ((i64::from(d.weight_b) * i64::from(d.samples_b[0]) + 512) >> 10) as i32,
                    )
                };
                update_weight_clip(&mut d.weight_b, d.delta, d.samples_b[0], r);
                r = r2;

                let mut r2 = r2;
                if t == -3 {
                    r2 = d.samples_a[0];
                    d.samples_a[0] = r;
                }

                let l2 = if s16 {
                    let v = (d.weight_a as u32)
                        .wrapping_mul(r2 as u32)
                        .wrapping_add(512);
                    l.wrapping_add(((v as i32) >> 10) as u32 as i32)
                } else {
                    l.wrapping_add(((i64::from(d.weight_a) * i64::from(r2) + 512) >> 10) as i32)
                };
                update_weight_clip(&mut d.weight_a, d.delta, r2, l);
                l = l2;
                d.samples_b[0] = l;
            }
        }

        pos = (pos + 1) & 7;
        if ctx.joint {
            r = r.wrapping_sub(l >> 1);
            l = l.wrapping_add(r);
        }
        crc = crc
            .wrapping_mul(3)
            .wrapping_add(l as u32)
            .wrapping_mul(3)
            .wrapping_add(r as u32);

        if sample_fmt == SampleFormat::Fltp {
            let l = wv_get_value_float(ctx, &mut crc_extra_bits, l, extra.as_deref_mut());
            let r = wv_get_value_float(ctx, &mut crc_extra_bits, r, extra.as_deref_mut());
            dst_l.push_float(l);
            dst_r.push_float(r);
        } else {
            let l = wv_get_value_integer(ctx, &mut crc_extra_bits, extra.as_deref_mut(), l as u32);
            let r = wv_get_value_integer(ctx, &mut crc_extra_bits, extra.as_deref_mut(), r as u32);
            dst_l.push_int(l);
            dst_r.push_int(r);
        }
        count += 1;
        if count >= ctx.samples {
            break;
        }
    }

    if last && count < ctx.samples {
        dst_l.resize_zero(ctx.samples);
        dst_r.resize_zero(ctx.samples);
    }

    if crc != ctx.crc {
        debug!(
            "wavpack: CRC error (got {crc:#010x}, expected {:#010x})",
            ctx.crc
        );
    }
    if had_extra && crc_extra_bits != ctx.crc_extra_bits {
        debug!(
            "wavpack: extra bits CRC error (got {crc_extra_bits:#010x}, expected {:#010x})",
            ctx.crc_extra_bits
        );
    }
}

/// `wv_unpack_mono()` from `wavpack.c`.
fn wv_unpack_mono(
    ctx: &mut FrameContext,
    gb: &mut BitReader<'_>,
    dst: &mut PlaneBuf,
    sample_fmt: SampleFormat,
    mut extra: Option<&mut BitReader<'_>>,
) {
    let s16 = sample_fmt == SampleFormat::S16p;
    let had_extra = extra.is_some();
    let mut pos = 0usize;
    let mut crc = 0xFFFF_FFFFu32;
    let mut crc_extra_bits = 0xFFFF_FFFFu32;
    let mut count = 0usize;
    let mut last = false;

    ctx.one = 0;
    ctx.zero = 0;
    ctx.zeroes = 0;

    loop {
        let (t, last_t) = wv_get_value(ctx, gb, 0);
        if last_t {
            last = true;
            break;
        }
        let mut t = t;

        for i in 0..ctx.terms {
            let d = &mut ctx.decorr[i];
            let tv = d.value;
            let a: i32;
            let j: usize;
            if tv > 8 {
                if tv & 1 != 0 {
                    a = 2u32
                        .wrapping_mul(d.samples_a[0] as u32)
                        .wrapping_sub(d.samples_a[1] as u32) as i32;
                } else {
                    a = (3u32
                        .wrapping_mul(d.samples_a[0] as u32)
                        .wrapping_sub(d.samples_a[1] as u32) as i32)
                        >> 1;
                }
                d.samples_a[1] = d.samples_a[0];
                j = 0;
            } else {
                a = d.samples_a[pos];
                j = ((pos as i32 + tv) & 7) as usize;
            }
            let s = if s16 {
                let v = (d.weight_a as u32).wrapping_mul(a as u32).wrapping_add(512);
                t.wrapping_add(((v as i32) >> 10) as u32 as i32)
            } else {
                t.wrapping_add(((i64::from(d.weight_a) * i64::from(a) + 512) >> 10) as i32)
            };
            if a != 0 && t != 0 {
                d.weight_a = d
                    .weight_a
                    .wrapping_sub(((((t ^ a) >> 30) & 2) - 1).wrapping_mul(d.delta));
            }
            d.samples_a[j] = s;
            t = s;
        }

        pos = (pos + 1) & 7;
        crc = crc.wrapping_mul(3).wrapping_add(t as u32);

        if sample_fmt == SampleFormat::Fltp {
            let t = wv_get_value_float(ctx, &mut crc_extra_bits, t, extra.as_deref_mut());
            dst.push_float(t);
        } else {
            let t = wv_get_value_integer(ctx, &mut crc_extra_bits, extra.as_deref_mut(), t as u32);
            dst.push_int(t);
        }
        count += 1;
        if count >= ctx.samples {
            break;
        }
    }

    if last && count < ctx.samples {
        dst.resize_zero(ctx.samples);
    }

    if crc != ctx.crc {
        debug!(
            "wavpack: CRC error (got {crc:#010x}, expected {:#010x})",
            ctx.crc
        );
    }
    if had_extra && crc_extra_bits != ctx.crc_extra_bits {
        debug!(
            "wavpack: extra bits CRC error (got {crc_extra_bits:#010x}, expected {:#010x})",
            ctx.crc_extra_bits
        );
    }
}

/// Bounds-checked little-endian byte cursor equivalent to FFmpeg's
/// `GetByteContext`. Reads past the end return 0.
struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn get_le16(&mut self) -> u16 {
        u16::from(self.get_byte()) | (u16::from(self.get_byte()) << 8)
    }

    fn get_le24(&mut self) -> u32 {
        u32::from(self.get_byte())
            | (u32::from(self.get_byte()) << 8)
            | (u32::from(self.get_byte()) << 16)
    }

    fn get_le32(&mut self) -> u32 {
        u32::from(self.get_le16()) | (u32::from(self.get_le16()) << 16)
    }

    /// `bytestream2_get_be32()`.
    fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    /// `bytestream2_skip()`: clamps at the end of the buffer.
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }

    fn buffer(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

// --- DSD (Direct Stream Digital) -------------------------------------------
//
// A DSD block codes one byte of DSD per sample per channel: 8 one-bit
// samples, MSB first, exactly the byte order FFmpeg's WavPack decoder emits
// for `AV_SAMPLE_FMT_DSD`. The workspace has no DSD sample format, so the
// output is exposed as packed `SampleFormat::U8`: a single interleaved plane
// with one byte per sample and channel, and the frame's sample rate is the
// DSD byte rate (1/8 of the bit rate). FFmpeg's deprecated DSD-to-PCM
// conversion is not implemented; only the raw bitstream is produced.

/// `DSDfilters` from `wavpack.c`.
#[derive(Clone, Copy, Default)]
struct DsdFilters {
    value: i32,
    fltr0: i32,
    fltr1: i32,
    fltr2: i32,
    fltr3: i32,
    fltr4: i32,
    fltr5: i32,
    fltr6: i32,
    factor: i32,
    byte: u32,
}

/// `DSD_BYTE_READY()` from `wavpack.c`.
fn dsd_byte_ready(low: u32, high: u32) -> bool {
    (low ^ high) & 0xff00_0000 == 0
}

/// `init_ptable()` from `wavpack.c`.
fn init_ptable(table: &mut [i32; PTABLE_BINS], rate_i: u8, rate_s: u8) {
    let mut value: i32 = 0x0080_8000;
    let mut rate = i32::from(rate_i) << 8;

    for _ in 0..(rate + 128) >> 8 {
        value = value.wrapping_add((DOWN - value) >> DECAY);
    }

    for i in 0..PTABLE_BINS / 2 {
        table[i] = value;
        table[PTABLE_BINS - 1 - i] = 0x0100_ffff_i32.wrapping_sub(value);

        if value > 0x0001_0000 {
            rate = rate.wrapping_add(rate.wrapping_mul(i32::from(rate_s)).wrapping_add(128) >> 8);

            for _ in 0..(rate + 64) >> 7 {
                value = value.wrapping_add((DOWN - value) >> DECAY);
            }
        }
    }
}

/// `wv_dsd_silence()` from `wavpack.c`: fill a block's CRC-failed output.
fn dsd_silence(dst: &mut [u8], samples: usize, stride: usize, stereo: bool) {
    for i in 0..samples {
        let Some(left) = i.checked_mul(stride) else {
            return;
        };
        if let Some(slot) = dst.get_mut(left) {
            *slot = DSD_SILENCE;
        } else {
            return;
        }
        if stereo {
            let Some(right) = left.checked_add(1) else {
                return;
            };
            if let Some(slot) = dst.get_mut(right) {
                *slot = DSD_SILENCE;
            } else {
                return;
            }
        }
    }
}

/// `wv_unpack_dsd_high()` from `wavpack.c` (DSD "high" mode, range coder with
/// an adaptive filter). Returns `false` where the C version returns
/// `AVERROR_INVALIDDATA`.
fn wv_unpack_dsd_high(
    ctx: &FrameContext,
    gbyte: &mut ByteCursor<'_>,
    dst: &mut [u8],
    stride: usize,
    stereo: bool,
) -> bool {
    let total_samples = ctx.samples;
    let needed = total_samples
        .checked_sub(1)
        .and_then(|s| s.checked_mul(stride))
        .and_then(|v| v.checked_add(usize::from(stereo)))
        .map_or(0, |v| v + 1);
    if dst.len() < needed {
        return false;
    }
    let mut filters = [DsdFilters::default(); 2];
    let mut ptable = [0i32; PTABLE_BINS];
    let mut checksum: u32 = 0xFFFF_FFFF;
    let mut high: u32 = 0xFFFF_FFFF;
    let mut low: u32 = 0;

    if gbyte.bytes_left() < if stereo { 20 } else { 13 } {
        return false;
    }

    let rate_i = gbyte.get_byte();
    let rate_s = gbyte.get_byte();

    if rate_s != RATE_S {
        return false;
    }

    init_ptable(&mut ptable, rate_i, rate_s);

    for sp in filters.iter_mut().take(if stereo { 2 } else { 1 }) {
        sp.fltr1 = i32::from(gbyte.get_byte()) << (PRECISION - 8);
        sp.fltr2 = i32::from(gbyte.get_byte()) << (PRECISION - 8);
        sp.fltr3 = i32::from(gbyte.get_byte()) << (PRECISION - 8);
        sp.fltr4 = i32::from(gbyte.get_byte()) << (PRECISION - 8);
        sp.fltr5 = i32::from(gbyte.get_byte()) << (PRECISION - 8);
        sp.fltr6 = 0;
        sp.factor = i32::from(gbyte.get_byte());
        sp.factor |= i32::from(gbyte.get_byte()) << 8;
        sp.factor = ((sp.factor as u32) << 16) as i32 >> 16;
    }

    let mut value = gbyte.get_be32();

    for sample in 0..total_samples {
        let mut bitcount = 8;

        filters[0].value = filters[0]
            .fltr1
            .wrapping_sub(filters[0].fltr5)
            .wrapping_add(filters[0].fltr6.wrapping_mul(filters[0].factor) >> 2);

        if stereo {
            filters[1].value = filters[1]
                .fltr1
                .wrapping_sub(filters[1].fltr5)
                .wrapping_add(filters[1].fltr6.wrapping_mul(filters[1].factor) >> 2);
        }

        while bitcount > 0 {
            bitcount -= 1;
            if !dsd_high_bit(
                &mut filters[0],
                &mut ptable,
                &mut value,
                &mut high,
                &mut low,
                gbyte,
            ) {
                return false;
            }
            if stereo
                && !dsd_high_bit(
                    &mut filters[1],
                    &mut ptable,
                    &mut value,
                    &mut high,
                    &mut low,
                    gbyte,
                )
            {
                return false;
            }
        }

        let l = (filters[0].byte & 0xff) as u8;
        dst[sample * stride] = l;
        checksum = checksum
            .wrapping_add(checksum.wrapping_shl(1))
            .wrapping_add(u32::from(l));
        filters[0].factor = filters[0]
            .factor
            .wrapping_sub(filters[0].factor.wrapping_add(512) >> 10);

        if stereo {
            let r = (filters[1].byte & 0xff) as u8;
            dst[sample * stride + 1] = r;
            checksum = checksum
                .wrapping_add(checksum.wrapping_shl(1))
                .wrapping_add(u32::from(r));
            filters[1].factor = filters[1]
                .factor
                .wrapping_sub(filters[1].factor.wrapping_add(512) >> 10);
        }
    }

    if checksum != ctx.crc {
        debug!("wavpack: DSD CRC error (high mode)");
        dsd_silence(dst, total_samples, stride, stereo);
    }
    true
}

/// One decoded bit of the "high" DSD range coder, for one channel.
fn dsd_high_bit(
    sp: &mut DsdFilters,
    ptable: &mut [i32; PTABLE_BINS],
    value: &mut u32,
    high: &mut u32,
    low: &mut u32,
    gbyte: &mut ByteCursor<'_>,
) -> bool {
    let pp = &mut ptable[((sp.value >> (PRECISION - PRECISION_USE)) & PTABLE_MASK) as usize];
    let split = low.wrapping_add((high.wrapping_sub(*low) >> 8).wrapping_mul((*pp >> 16) as u32));

    if *value <= split {
        *high = split;
        *pp = pp.wrapping_add((UP - *pp) >> DECAY);
        sp.fltr0 = -1;
    } else {
        *low = split.wrapping_add(1);
        *pp = pp.wrapping_add((DOWN - *pp) >> DECAY);
        sp.fltr0 = 0;
    }

    if dsd_byte_ready(*low, *high) && gbyte.bytes_left() == 0 {
        return false;
    }

    while dsd_byte_ready(*low, *high) && gbyte.bytes_left() > 0 {
        *value = value.wrapping_shl(8) | u32::from(gbyte.get_byte());
        *high = high.wrapping_shl(8) | 0xff;
        *low = low.wrapping_shl(8);
    }

    sp.value = sp.value.wrapping_add(sp.fltr6.wrapping_mul(8));
    sp.byte = sp.byte.wrapping_shl(1) | (sp.fltr0 as u32 & 1);
    sp.factor = sp.factor.wrapping_add(
        (((sp.value ^ sp.fltr0) >> 31) | 1)
            & ((sp.value ^ (sp.value.wrapping_sub(sp.fltr6.wrapping_mul(16)))) >> 31),
    );
    sp.fltr1 = sp
        .fltr1
        .wrapping_add((sp.fltr0 & VALUE_ONE).wrapping_sub(sp.fltr1) >> 6);
    sp.fltr2 = sp
        .fltr2
        .wrapping_add((sp.fltr0 & VALUE_ONE).wrapping_sub(sp.fltr2) >> 4);
    sp.fltr3 = sp.fltr3.wrapping_add(sp.fltr2.wrapping_sub(sp.fltr3) >> 4);
    sp.fltr4 = sp.fltr4.wrapping_add(sp.fltr3.wrapping_sub(sp.fltr4) >> 4);
    sp.value = sp.fltr4.wrapping_sub(sp.fltr5) >> 4;
    sp.fltr5 = sp.fltr5.wrapping_add(sp.value);
    sp.fltr6 = sp.fltr6.wrapping_add(sp.value.wrapping_sub(sp.fltr6) >> 3);
    sp.value = sp
        .fltr1
        .wrapping_sub(sp.fltr5)
        .wrapping_add(sp.fltr6.wrapping_mul(sp.factor) >> 2);
    true
}

/// `wv_unpack_dsd_fast()` from `wavpack.c` (DSD "fast" mode, entropy coder
/// with a per-history-bin probability model).
fn wv_unpack_dsd_fast(
    ctx: &FrameContext,
    gbyte: &mut ByteCursor<'_>,
    dst: &mut [u8],
    stride: usize,
    stereo: bool,
) -> bool {
    let needed = ctx
        .samples
        .checked_sub(1)
        .and_then(|s| s.checked_mul(stride))
        .and_then(|v| v.checked_add(usize::from(stereo)))
        .map_or(0, |v| v + 1);
    if dst.len() < needed {
        return false;
    }
    let mut probabilities = [[0u8; 256]; MAX_HISTORY_BINS];
    let mut summed_probabilities = [[0u16; 256]; MAX_HISTORY_BINS];
    let mut value_lookup = [0usize; MAX_HISTORY_BINS];
    let mut value_lookup_buffer: Vec<u8> = Vec::new();
    let mut checksum: u32 = 0xFFFF_FFFF;
    let mut low: u32 = 0;
    let mut high: u32 = 0xFFFF_FFFF;

    if gbyte.bytes_left() == 0 {
        return false;
    }

    let history_bits = gbyte.get_byte();

    if gbyte.bytes_left() == 0 || history_bits > MAX_HISTORY_BITS {
        return false;
    }

    let history_bins = 1usize << history_bits;
    let max_probability = gbyte.get_byte();

    if max_probability < 0xff {
        let outend = 256 * history_bins;
        let mut outptr = 0usize;

        while outptr < outend && gbyte.bytes_left() > 0 {
            let code = gbyte.get_byte();

            if code > max_probability {
                let mut zcount = code - max_probability;

                while outptr < outend && zcount > 0 {
                    probabilities[outptr >> 8][outptr & 0xff] = 0;
                    outptr += 1;
                    zcount -= 1;
                }
            } else if code != 0 {
                probabilities[outptr >> 8][outptr & 0xff] = code;
                outptr += 1;
            } else {
                break;
            }
        }

        if outptr < outend || (gbyte.bytes_left() > 0 && gbyte.get_byte() != 0) {
            return false;
        }
    } else if gbyte.bytes_left() > 256 * history_bins {
        for row in probabilities.iter_mut().take(history_bins) {
            for v in row.iter_mut() {
                *v = gbyte.get_byte();
            }
        }
    } else {
        return false;
    }

    let mut total_summed_probabilities = 0i32;

    for p0 in 0..history_bins {
        let mut sum_values = 0i32;

        for i in 0..256 {
            sum_values += i32::from(probabilities[p0][i]);
            summed_probabilities[p0][i] = sum_values as u16;
        }

        if sum_values != 0 {
            total_summed_probabilities += sum_values;

            if total_summed_probabilities > (history_bins * MAX_BIN_BYTES) as i32 {
                return false;
            }

            value_lookup[p0] = value_lookup_buffer.len();

            for i in 0..256 {
                for _ in 0..probabilities[p0][i] {
                    value_lookup_buffer.push(i as u8);
                }
            }
        }
    }

    if gbyte.bytes_left() < 4 {
        return false;
    }

    let mut chan = 0usize;
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut value = gbyte.get_be32();
    let mut total_samples = if stereo { ctx.samples * 2 } else { ctx.samples };
    let mut sample = 0usize;

    while total_samples > 0 {
        total_samples -= 1;

        if summed_probabilities[p0][255] == 0 {
            return false;
        }

        let mut mult = high.wrapping_sub(low) / u32::from(summed_probabilities[p0][255]);

        if mult == 0 {
            if gbyte.bytes_left() >= 4 {
                value = gbyte.get_be32();
            }

            low = 0;
            high = 0xFFFF_FFFF;
            mult = high / u32::from(summed_probabilities[p0][255]);

            if mult == 0 {
                return false;
            }
        }

        let index = value.wrapping_sub(low) / mult;

        if index >= u32::from(summed_probabilities[p0][255]) {
            return false;
        }

        let code = value_lookup_buffer[value_lookup[p0] + index as usize];

        if code != 0 {
            low = low.wrapping_add(
                u32::from(summed_probabilities[p0][code as usize - 1]).wrapping_mul(mult),
            );
        }

        if stereo {
            if chan != 0 {
                dst[sample * stride + 1] = code;
            } else {
                dst[sample * stride] = code;
            }
            chan ^= 1;
            if chan == 0 {
                sample += 1;
            }
        } else {
            dst[sample * stride] = code;
            sample += 1;
        }

        high = low
            .wrapping_add(u32::from(probabilities[p0][code as usize]).wrapping_mul(mult))
            .wrapping_sub(1);
        checksum = checksum
            .wrapping_add(checksum.wrapping_shl(1))
            .wrapping_add(u32::from(code));

        if stereo {
            p0 = p1;
            p1 = usize::from(code) & (history_bins - 1);
        } else {
            p0 = usize::from(code) & (history_bins - 1);
        }

        while dsd_byte_ready(low, high) && gbyte.bytes_left() > 0 {
            value = value.wrapping_shl(8) | u32::from(gbyte.get_byte());
            high = high.wrapping_shl(8) | 0xff;
            low = low.wrapping_shl(8);
        }
    }

    if checksum != ctx.crc {
        debug!("wavpack: DSD CRC error (fast mode)");
        dsd_silence(dst, ctx.samples, stride, stereo);
    }
    true
}

/// `wv_unpack_dsd_copy()` from `wavpack.c` (uncompressed DSD).
fn wv_unpack_dsd_copy(
    ctx: &FrameContext,
    gbyte: &mut ByteCursor<'_>,
    dst: &mut [u8],
    stride: usize,
    stereo: bool,
) -> bool {
    let total_samples = ctx.samples;
    let needed = total_samples
        .checked_sub(1)
        .and_then(|s| s.checked_mul(stride))
        .and_then(|v| v.checked_add(usize::from(stereo)))
        .map_or(0, |v| v + 1);
    if dst.len() < needed {
        return false;
    }
    let mut checksum: u32 = 0xFFFF_FFFF;

    if gbyte.bytes_left() != total_samples * if stereo { 2 } else { 1 } {
        return false;
    }

    for sample in 0..total_samples {
        let l = gbyte.get_byte();
        dst[sample * stride] = l;
        checksum = checksum
            .wrapping_add(checksum.wrapping_shl(1))
            .wrapping_add(u32::from(l));

        if stereo {
            let r = gbyte.get_byte();
            dst[sample * stride + 1] = r;
            checksum = checksum
                .wrapping_add(checksum.wrapping_shl(1))
                .wrapping_add(u32::from(r));
        }
    }

    if checksum != ctx.crc {
        debug!("wavpack: DSD CRC error (copy mode)");
        dsd_silence(dst, total_samples, stride, stereo);
    }
    true
}

fn le32(data: &[u8]) -> u32 {
    u32::from_le_bytes([data[0], data[1], data[2], data[3]])
}

/// Output of decoding one WavPack block.
struct BlockOutput {
    /// Decoded channel planes, one per output channel covered by the block.
    planes: Vec<PlaneBuf>,
    /// Channel offset after the block.
    ch_offset: u32,
}

/// Native WavPack decoder.
pub struct WavpackDecoder {
    codec_descriptor: CodecDescriptor,
    output_queue: VecDeque<Frame>,
    draining: bool,
    channel_layout: ChannelLayout,
    channels: u32,
    sample_rate: u32,
    time_base: Rational,
}

impl WavpackDecoder {
    /// Create a decoder from stream parameters.
    pub fn new(params: CodecParameters) -> Result<Self> {
        let channels = params.channel_layout.nb_channels.max(0) as u32;
        Ok(Self {
            codec_descriptor: CodecDescriptor {
                id: CodecId::WavPack,
                media_type: MediaType::Audio,
                name: "wavpack",
                long_name: "WavPack",
                properties: CodecProperties::LOSSLESS.union(CodecProperties::LOSSY),
                profiles: &[],
            },
            output_queue: VecDeque::new(),
            draining: false,
            channel_layout: params.channel_layout,
            channels,
            sample_rate: params.sample_rate,
            time_base: params.time_base,
        })
    }

    /// `wavpack_decode_frame()` from `wavpack.c`.
    fn decode_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.len() <= WV_HEADER_SIZE {
            return Err(Error::InvalidData);
        }

        let samples = le32(&data[20..24]);
        if samples == 0 || samples > WV_MAX_SAMPLES {
            debug!("wavpack: invalid number of samples: {samples}");
            return Err(Error::InvalidData);
        }
        // Modulation is a property of the packet, from its first block header.
        let dsd_modulation = le32(&data[24..28]) & WV_DSD_DATA != 0;

        let mut buf = data;
        let mut buf_size = data.len();
        let mut ch_offset = 0u32;
        let mut planes: Vec<PlaneBuf> = Vec::new();
        let mut dsd_out: Option<Vec<u8>> = None;
        let mut sample_fmt = SampleFormat::None;

        while buf_size > WV_HEADER_SIZE {
            let frame_size = (le32(&buf[4..8]) as i32).wrapping_sub(12);
            buf = &buf[20..];
            buf_size -= 20;
            if frame_size <= 0 || frame_size as usize > buf_size {
                return Err(Error::InvalidData);
            }
            let block = &buf[..frame_size as usize];
            let out = self.decode_block(
                block,
                ch_offset,
                samples,
                &mut sample_fmt,
                dsd_modulation,
                &mut dsd_out,
            )?;
            planes.extend(out.planes);
            ch_offset = out.ch_offset;
            buf = &buf[frame_size as usize..];
            buf_size -= frame_size as usize;
        }

        if ch_offset != self.channels {
            debug!(
                "wavpack: not enough channels coded in a packet ({} of {})",
                ch_offset, self.channels
            );
            return Err(Error::InvalidData);
        }

        if let Some(buf) = dsd_out {
            // DSD is a single packed, interleaved plane.
            planes = vec![PlaneBuf::Bytes(buf)];
        }

        let mut frame = Frame::new_audio(
            samples,
            sample_fmt,
            self.sample_rate,
            self.channel_layout.clone(),
        );
        frame.pts = packet.pts;
        frame.best_effort_timestamp = packet.pts;
        frame.duration = i64::from(samples);
        frame.time_base = self.time_base;
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = planes
                .iter()
                .map(|p| p.to_frame_plane(sample_fmt))
                .collect();
        }
        self.output_queue.push_back(frame);
        Ok(())
    }

    /// `wavpack_decode_block()` from `wavpack.c`.
    fn decode_block(
        &mut self,
        data: &[u8],
        ch_offset: u32,
        packet_samples: u32,
        out_fmt: &mut SampleFormat,
        dsd_modulation: bool,
        dsd_out: &mut Option<Vec<u8>>,
    ) -> Result<BlockOutput> {
        let mut gbc = ByteCursor::new(data);

        let samples = gbc.get_le32();
        if samples != packet_samples {
            debug!("wavpack: mismatching number of samples in a sequence");
            return Err(Error::InvalidData);
        }
        let frame_flags = gbc.get_le32();

        // Raw DSD bitstream, exposed as packed U8 bytes (see the DSD section
        // above); FFmpeg uses AV_SAMPLE_FMT_DSD here.
        let sample_fmt = if frame_flags & WV_DSD_DATA != 0 {
            SampleFormat::U8
        } else if frame_flags & WV_FLOAT_DATA != 0 {
            SampleFormat::Fltp
        } else if frame_flags & 0x03 <= 1 {
            SampleFormat::S16p
        } else {
            SampleFormat::S32p
        };
        if ch_offset != 0 && *out_fmt != sample_fmt {
            return Err(Error::InvalidData);
        }
        *out_fmt = sample_fmt;

        let bpp = sample_fmt.bytes_per_sample() as i32;
        let orig_bpp = ((frame_flags & 0x03) + 1) << 3;
        let multiblock = (frame_flags & WV_SINGLE_BLOCK) != WV_SINGLE_BLOCK;
        let stereo = frame_flags & WV_MONO == 0;
        let stereo_in = frame_flags & WV_FALSE_STEREO == 0 && stereo;
        let joint = frame_flags & WV_JOINT_STEREO != 0;
        let hybrid = frame_flags & WV_HYBRID_MODE != 0;
        let post_shift = bpp * 8 - orig_bpp as i32 + ((frame_flags >> 13) & 0x1f) as i32;
        if !(0..=31).contains(&post_shift) {
            return Err(Error::InvalidData);
        }
        let crc = gbc.get_le32();

        let mut ctx = FrameContext::new();
        ctx.stereo = stereo;
        ctx.stereo_in = stereo_in;
        ctx.joint = joint;
        ctx.crc = crc;
        ctx.samples = samples as usize;
        ctx.post_shift = post_shift as u32;
        ctx.hybrid = hybrid;
        ctx.hybrid_bitrate = frame_flags & WV_HYBRID_BITRATE != 0;
        ctx.hybrid_maxclip = ((1i64 << (orig_bpp - 1)) - 1) as i32;
        ctx.hybrid_minclip = ((-1i64) << (orig_bpp - 1)) as i32;

        let mut got_terms = false;
        let mut got_weights = false;
        let mut got_samples = false;
        let mut got_entropy = false;
        let mut got_pcm = false;
        let mut got_dsd = false;
        let mut got_extra_bits = false;
        let mut got_float = false;
        let mut got_hybrid = false;
        let mut crc_extra_bits = 0u32;
        let mut pcm_gb: Option<BitReader<'_>> = None;
        let mut dsd_gb: Option<ByteCursor<'_>> = None;
        let mut dsd_mode = 0u8;
        let mut rate_x = 1u32;
        let mut extra_gb: Option<BitReader<'_>> = None;
        let mut chmask = 0u32;
        let mut chan = 0u32;
        let mut sample_rate = 0u32;

        'meta: while gbc.bytes_left() > 0 {
            let id = gbc.get_byte();
            let mut size = i32::from(gbc.get_byte());
            if id & WP_IDF_LONG != 0 {
                size |= i32::from(gbc.get_le16()) << 8;
            }
            size <<= 1; // size is specified in words
            let ssize = size;
            if id & WP_IDF_ODD != 0 {
                size -= 1;
            }
            if size < 0 {
                debug!("wavpack: got incorrect block {id:02X} with size {size}");
                break;
            }
            if gbc.bytes_left() < ssize as usize {
                debug!("wavpack: block size {size} is out of bounds");
                break;
            }
            match id & WP_IDF_MASK {
                WP_ID_DECTERMS => {
                    if size as usize > MAX_TERMS {
                        debug!("wavpack: too many decorrelation terms");
                        ctx.terms = 0;
                        gbc.skip(ssize as usize);
                        continue 'meta;
                    }
                    ctx.terms = size as usize;
                    for i in 0..ctx.terms {
                        let val = gbc.get_byte();
                        ctx.decorr[ctx.terms - i - 1].value = i32::from(val & 0x1F) - 5;
                        ctx.decorr[ctx.terms - i - 1].delta = i32::from(val >> 5);
                    }
                    got_terms = true;
                }
                WP_ID_DECWEIGHTS => {
                    if !got_terms {
                        continue 'meta;
                    }
                    let weights = (size as usize) >> usize::from(stereo_in);
                    if weights > MAX_TERMS || weights > ctx.terms {
                        debug!("wavpack: too many decorrelation weights");
                        gbc.skip(ssize as usize);
                        continue 'meta;
                    }
                    for i in 0..weights {
                        let idx = ctx.terms - i - 1;
                        let mut t = i32::from(gbc.get_byte() as i8);
                        ctx.decorr[idx].weight_a = t * (1 << 3);
                        if ctx.decorr[idx].weight_a > 0 {
                            ctx.decorr[idx].weight_a += (ctx.decorr[idx].weight_a + 64) >> 7;
                        }
                        if stereo_in {
                            t = i32::from(gbc.get_byte() as i8);
                            ctx.decorr[idx].weight_b = t * (1 << 3);
                            if ctx.decorr[idx].weight_b > 0 {
                                ctx.decorr[idx].weight_b += (ctx.decorr[idx].weight_b + 64) >> 7;
                            }
                        }
                    }
                    got_weights = true;
                }
                WP_ID_DECSAMPLES => {
                    if !got_terms {
                        continue 'meta;
                    }
                    let mut t = 0usize;
                    let mut i = ctx.terms as i32 - 1;
                    while i >= 0 && t < size as usize {
                        let idx = i as usize;
                        let value = ctx.decorr[idx].value;
                        if value > 8 {
                            ctx.decorr[idx].samples_a[0] = wp_exp2(gbc.get_le16() as i16);
                            ctx.decorr[idx].samples_a[1] = wp_exp2(gbc.get_le16() as i16);
                            if stereo_in {
                                ctx.decorr[idx].samples_b[0] = wp_exp2(gbc.get_le16() as i16);
                                ctx.decorr[idx].samples_b[1] = wp_exp2(gbc.get_le16() as i16);
                                t += 4;
                            }
                            t += 4;
                        } else if value < 0 {
                            ctx.decorr[idx].samples_a[0] = wp_exp2(gbc.get_le16() as i16);
                            ctx.decorr[idx].samples_b[0] = wp_exp2(gbc.get_le16() as i16);
                            t += 4;
                        } else {
                            for j in 0..value as usize {
                                ctx.decorr[idx].samples_a[j] = wp_exp2(gbc.get_le16() as i16);
                                if stereo_in {
                                    ctx.decorr[idx].samples_b[j] = wp_exp2(gbc.get_le16() as i16);
                                }
                            }
                            t += value as usize * 2 * (usize::from(stereo_in) + 1);
                        }
                        i -= 1;
                    }
                    got_samples = true;
                }
                WP_ID_ENTROPY => {
                    if size as usize != 6 * (usize::from(stereo_in) + 1) {
                        debug!("wavpack: invalid entropy vars size");
                        gbc.skip(ssize as usize);
                        continue 'meta;
                    }
                    for j in 0..=usize::from(stereo_in) {
                        for i in 0..3 {
                            ctx.ch[j].median[i] = wp_exp2(gbc.get_le16() as i16);
                        }
                    }
                    got_entropy = true;
                }
                WP_ID_HYBRID => {
                    if ctx.hybrid_bitrate {
                        for i in 0..=usize::from(stereo_in) {
                            ctx.ch[i].slow_level = wp_exp2(gbc.get_le16() as i16);
                            size -= 2;
                        }
                    }
                    for i in 0..=usize::from(stereo_in) {
                        ctx.ch[i].bitrate_acc = u32::from(gbc.get_le16()) << 16;
                        size -= 2;
                    }
                    if size > 0 {
                        for i in 0..=usize::from(stereo_in) {
                            ctx.ch[i].bitrate_delta = wp_exp2(gbc.get_le16() as i16) as u32;
                        }
                    } else {
                        for i in 0..=usize::from(stereo_in) {
                            ctx.ch[i].bitrate_delta = 0;
                        }
                    }
                    got_hybrid = true;
                }
                WP_ID_FLOATINFO => {
                    if size != 4 {
                        debug!("wavpack: invalid FLOATINFO, size = {size}");
                        gbc.skip(ssize as usize);
                        continue 'meta;
                    }
                    ctx.float_flag = u32::from(gbc.get_byte());
                    ctx.float_shift = u32::from(gbc.get_byte());
                    ctx.float_max_exp = i32::from(gbc.get_byte());
                    if ctx.float_shift > 31 {
                        debug!(
                            "wavpack: invalid FLOATINFO, shift = {} (> 31)",
                            ctx.float_shift
                        );
                        ctx.float_shift = 0;
                        continue 'meta;
                    }
                    got_float = true;
                    gbc.skip(1);
                }
                WP_ID_INT32INFO => {
                    if size != 4 {
                        debug!("wavpack: invalid INT32INFO, size = {size}");
                        if ssize >= 4 {
                            gbc.skip((ssize - 4) as usize);
                        } else {
                            let left = gbc.bytes_left();
                            gbc.skip(left);
                        }
                        continue 'meta;
                    }
                    let val = [
                        gbc.get_byte(),
                        gbc.get_byte(),
                        gbc.get_byte(),
                        gbc.get_byte(),
                    ];
                    if val[0] > 30 {
                        debug!("wavpack: invalid INT32INFO, extra_bits = {}", val[0]);
                        continue 'meta;
                    }
                    ctx.extra_bits = u32::from(val[0]);
                    if val[1] != 0 {
                        ctx.shift = u32::from(val[1]);
                    }
                    if val[2] != 0 {
                        ctx.and = 1;
                        ctx.or = 1;
                        ctx.shift = u32::from(val[2]);
                    }
                    if val[3] != 0 {
                        ctx.and = 1;
                        ctx.shift = u32::from(val[3]);
                    }
                    if ctx.shift > 31 {
                        debug!("wavpack: invalid INT32INFO, shift = {}", ctx.shift);
                        ctx.and = 0;
                        ctx.or = 0;
                        ctx.shift = 0;
                        continue 'meta;
                    }
                    // The original WavPack decoder forces 32-bit lossy sound
                    // to be treated as 24-bit in order to have proper
                    // clipping.
                    if ctx.hybrid && bpp == 4 && ctx.post_shift < 8 && ctx.shift > 8 {
                        ctx.post_shift += 8;
                        ctx.shift -= 8;
                        ctx.hybrid_maxclip >>= 8;
                        ctx.hybrid_minclip >>= 8;
                    }
                }
                WP_ID_DATA => {
                    pcm_gb = Some(BitReader::new(&gbc.buffer()[..size as usize]));
                    gbc.skip(size as usize);
                    got_pcm = true;
                }
                WP_ID_DSD_DATA => {
                    if size < 2 {
                        debug!("wavpack: invalid DSD_DATA, size = {size}");
                        gbc.skip(ssize as usize);
                        continue 'meta;
                    }
                    let rate_x_byte = gbc.get_byte();
                    if rate_x_byte > 30 {
                        return Err(Error::InvalidData);
                    }
                    rate_x = 1u32 << rate_x_byte;
                    dsd_mode = gbc.get_byte();
                    if dsd_mode != 0 && dsd_mode != 1 && dsd_mode != 3 {
                        debug!("wavpack: invalid DSD encoding mode: {dsd_mode}");
                        return Err(Error::InvalidData);
                    }
                    dsd_gb = Some(ByteCursor::new(&gbc.buffer()[..(size - 2) as usize]));
                    gbc.skip((size - 2) as usize);
                    got_dsd = true;
                }
                WP_ID_EXTRABITS => {
                    if size <= 4 {
                        debug!("wavpack: invalid EXTRABITS, size = {size}");
                        gbc.skip(size as usize);
                        continue 'meta;
                    }
                    let mut br = BitReader::new(&gbc.buffer()[..size as usize]);
                    crc_extra_bits = br.get_bits_long(32);
                    extra_gb = Some(br);
                    gbc.skip(size as usize);
                    got_extra_bits = true;
                }
                WP_ID_CHANINFO => {
                    if size <= 1 {
                        debug!("wavpack: insufficient channel information");
                        return Err(Error::InvalidData);
                    }
                    chan = u32::from(gbc.get_byte());
                    match size - 2 {
                        0 => chmask = u32::from(gbc.get_byte()),
                        1 => chmask = u32::from(gbc.get_le16()),
                        2 => chmask = gbc.get_le24(),
                        3 => chmask = gbc.get_le32(),
                        4 => {
                            gbc.get_byte();
                            chan |= (u32::from(gbc.get_byte()) & 0xF) << 8;
                            chan += 1;
                            chmask = gbc.get_le24();
                        }
                        5 => {
                            gbc.get_byte();
                            chan |= (u32::from(gbc.get_byte()) & 0xF) << 8;
                            chan += 1;
                            chmask = gbc.get_le32();
                        }
                        _ => {
                            debug!("wavpack: invalid channel info size {size}");
                        }
                    }
                }
                WP_ID_SAMPLE_RATE => {
                    if size != 3 {
                        debug!("wavpack: invalid custom sample rate");
                        return Err(Error::InvalidData);
                    }
                    sample_rate = gbc.get_le24();
                }
                _ => gbc.skip(size as usize),
            }
            if id & WP_IDF_ODD != 0 {
                gbc.skip(1);
            }
        }

        ctx.crc_extra_bits = crc_extra_bits;

        if got_pcm {
            if !got_terms || !got_weights || !got_samples || !got_entropy {
                debug!("wavpack: incomplete block (missing decorrelation or entropy info)");
                return Err(Error::InvalidData);
            }
            if ctx.hybrid && !got_hybrid {
                debug!("wavpack: hybrid config not found");
                return Err(Error::InvalidData);
            }
            if !got_float && sample_fmt == SampleFormat::Fltp {
                debug!("wavpack: float information not found");
                return Err(Error::InvalidData);
            }
            if got_extra_bits && sample_fmt != SampleFormat::Fltp {
                let size = extra_gb.as_ref().map(|gb| gb.bits_left()).unwrap_or(0);
                let wanted = (samples as i32)
                    .wrapping_mul(ctx.extra_bits as i32)
                    .wrapping_shl(u32::from(stereo_in));
                if size < wanted {
                    debug!("wavpack: too small EXTRABITS");
                    got_extra_bits = false;
                    extra_gb = None;
                }
            }
        }

        if !got_pcm && !got_dsd {
            debug!("wavpack: packed samples not found");
            return Err(Error::InvalidData);
        }

        if (got_pcm && dsd_modulation) || (got_dsd && !dsd_modulation) {
            debug!("wavpack: invalid PCM/DSD mix encountered");
            return Err(Error::InvalidData);
        }

        // First block of a packet: derive stream properties like FFmpeg.
        if ch_offset == 0 {
            let sr = (frame_flags >> 23) & 0xf;
            let mut new_samplerate = if sr == 0xf {
                if sample_rate == 0 {
                    debug!("wavpack: custom sample rate missing");
                    return Err(Error::InvalidData);
                }
                sample_rate
            } else {
                WV_RATES[sr as usize]
            };
            if new_samplerate == 0 {
                return Err(Error::InvalidData);
            }
            if u64::from(new_samplerate) * u64::from(rate_x) > i32::MAX as u64 {
                return Err(Error::InvalidData);
            }
            new_samplerate *= rate_x;
            let layout = if multiblock {
                if chmask != 0 {
                    let layout = ChannelLayout::from_wav_channel_mask(chmask);
                    if chan != 0 && layout.nb_channels as u32 != chan {
                        debug!("wavpack: channel mask does not match the channel count");
                        return Err(Error::InvalidData);
                    }
                    layout
                } else {
                    default_layout(chan as i32)
                }
            } else {
                default_layout(if stereo { 2 } else { 1 })
            };
            self.sample_rate = new_samplerate;
            self.channel_layout = layout;
            self.channels = self.channel_layout.nb_channels.max(0) as u32;
        }

        let block_channels = 1u32
            .checked_add(u32::from(stereo))
            .ok_or(Error::InvalidData)?;
        let end_channel = ch_offset
            .checked_add(block_channels)
            .ok_or(Error::InvalidData)?;
        if end_channel > self.channels {
            warn!("wavpack: too many channels coded in a packet");
            if ch_offset == 0 {
                return Err(Error::InvalidData);
            }
            return Ok(BlockOutput {
                planes: Vec::new(),
                ch_offset,
            });
        }

        if got_dsd {
            let total = (samples as usize)
                .checked_mul(self.channels as usize)
                .ok_or(Error::InvalidData)?;
            let dsd_buf = dsd_out.get_or_insert_with(|| vec![0u8; total]);
            if dsd_buf.len() != total {
                return Err(Error::InvalidData);
            }
            let Some(mut dsd_gb) = dsd_gb.take() else {
                return Err(Error::InvalidData);
            };
            let stride = self.channels as usize;
            let offset = usize::try_from(ch_offset).map_err(|_| Error::InvalidData)?;
            let channels_in_block = 1usize + usize::from(stereo);
            // Guard should have ensured this, but keep bounds checked for malformed input.
            let last_channel = offset
                .checked_add(channels_in_block - 1)
                .ok_or(Error::InvalidData)?;
            if last_channel >= stride {
                return Err(Error::InvalidData);
            }
            let last_sample_offset = (samples as usize)
                .checked_sub(1)
                .and_then(|s| s.checked_mul(stride))
                .and_then(|v| v.checked_add(last_channel))
                .ok_or(Error::InvalidData)?;
            if last_sample_offset >= dsd_buf.len() {
                return Err(Error::InvalidData);
            }
            let dst = &mut dsd_buf[offset..];
            let ok = match dsd_mode {
                3 => wv_unpack_dsd_high(&ctx, &mut dsd_gb, dst, stride, stereo_in),
                1 => wv_unpack_dsd_fast(&ctx, &mut dsd_gb, dst, stride, stereo_in),
                _ => wv_unpack_dsd_copy(&ctx, &mut dsd_gb, dst, stride, stereo_in),
            };
            if !ok {
                return Err(Error::InvalidData);
            }
            if !stereo_in && stereo {
                // WV_FALSE_STEREO: the right channel repeats the left one.
                for i in 0..samples as usize {
                    let left = i
                        .checked_mul(stride)
                        .and_then(|v| v.checked_add(offset))
                        .ok_or(Error::InvalidData)?;
                    let right = left.checked_add(1).ok_or(Error::InvalidData)?;
                    if right >= dsd_buf.len() {
                        return Err(Error::InvalidData);
                    }
                    dsd_buf[right] = dsd_buf[left];
                }
            }
            let next_ch_offset = ch_offset
                .checked_add(1)
                .and_then(|v| v.checked_add(u32::from(stereo)))
                .ok_or(Error::InvalidData)?;
            return Ok(BlockOutput {
                planes: Vec::new(),
                ch_offset: next_ch_offset,
            });
        }

        let Some(mut gb) = pcm_gb.take() else {
            return Err(Error::InvalidData);
        };
        let mut extra = if got_extra_bits {
            extra_gb.take()
        } else {
            None
        };
        let mut planes: Vec<PlaneBuf> = (0..(1 + usize::from(stereo)))
            .map(|_| PlaneBuf::with_capacity(sample_fmt, samples as usize))
            .collect();

        if stereo_in {
            let (left, right) = planes.split_at_mut(1);
            wv_unpack_stereo(
                &mut ctx,
                &mut gb,
                &mut left[0],
                &mut right[0],
                sample_fmt,
                extra.as_mut(),
            );
        } else {
            wv_unpack_mono(
                &mut ctx,
                &mut gb,
                &mut planes[0],
                sample_fmt,
                extra.as_mut(),
            );
            if stereo {
                // WV_FALSE_STEREO: both channels carry the same samples.
                planes[1] = planes[0].clone();
            }
        }

        Ok(BlockOutput {
            planes,
            ch_offset: ch_offset + 1 + u32::from(stereo),
        })
    }
}

/// `av_channel_layout_default()` for the channel counts that WavPack uses
/// when no channel mask is coded.
fn default_layout(channels: i32) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        3 => ChannelLayout::from_wav_channel_mask(0x7), // 2.1
        4 => ChannelLayout::from_wav_channel_mask(0x33), // quad
        5 => ChannelLayout::from_wav_channel_mask(0x37), // 5.0
        6 => ChannelLayout::surround_5_1(),
        7 => ChannelLayout::from_wav_channel_mask(0x70F), // 6.1
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n.max(0)),
    }
}

impl Decoder for WavpackDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(packet) = packet else {
            self.draining = true;
            return Ok(());
        };
        self.decode_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.output_queue.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

/// Decoder factory (priority 100: native implementation).
struct WavpackDecoderFactory;

impl DecoderFactory for WavpackDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::WavPack,
            name: "wavpack",
            long_name: "WavPack",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1.union(CodecCapabilities::CHANNEL_CONF),
            properties: CodecProperties::LOSSLESS.union(CodecProperties::LOSSY),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(WavpackDecoder::new(params)?))
    }
}

inventory::submit!(&WavpackDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn make_decoder(channels: u32) -> WavpackDecoder {
        WavpackDecoder {
            codec_descriptor: CodecDescriptor {
                id: CodecId::WavPack,
                media_type: MediaType::Audio,
                name: "wavpack",
                long_name: "WavPack",
                properties: CodecProperties::LOSSLESS,
                profiles: &[],
            },
            output_queue: VecDeque::new(),
            draining: false,
            channel_layout: ChannelLayout::stereo(),
            channels,
            sample_rate: 44100,
            time_base: Rational::new(1, 44100),
        }
    }

    #[test]
    fn dsd_malformed_channel_offset_returns_error() {
        // Malformed DSD input with a too-small output buffer must not panic.
        let mut dec = make_decoder(2);
        let block: Vec<u8> = vec![
            1, 0, 0, 0, // samples
            0x00, 0x00, 0x00, 0x80, // flags: WV_DSD_DATA, stereo
            0, 0, 0, 0, // crc
            0x0E, 0x02, // WP_ID_DSD_DATA, size=2 words (4 bytes)
            0x00, // rate_x
            0x00, // mode: copy
            0x11, 0x22, // one stereo sample
        ];
        let mut out_fmt = SampleFormat::None;
        let mut dsd_out = Some(Vec::new()); // intentionally too small
        let res = dec.decode_block(&block, 0, 1, &mut out_fmt, true, &mut dsd_out);
        assert!(res.is_err());
    }
}
