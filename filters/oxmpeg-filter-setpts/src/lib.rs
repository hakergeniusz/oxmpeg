#![forbid(unsafe_code)]
//! `setpts` / `asetpts`: rewrite frame presentation timestamps from an
//! expression.
//!
//! FFmpeg reference: `libavfilter/setpts.c` (one C file registers both the
//! video `setpts` and the audio `asetpts` filter).
//!
//! The expression is parsed once into an AST by [`expr`] and evaluated for
//! every frame with FFmpeg's variable table: `PTS`, `N`, `STARTPTS`, `TB`,
//! `T`, `STARTT`, `PREV_INPTS`, `PREV_INT`, `PREV_OUTPTS`, `PREV_OUTT`,
//! `FRAME_RATE` / `FR`, `INTERLACED` (video), `S` / `NB_SAMPLES`, `SR` /
//! `SAMPLE_RATE`, `NB_CONSUMED_SAMPLES` (audio), `RTCTIME`, `RTCSTART` and
//! `T_CHANGE`. The result is a timestamp in time base units and is converted
//! exactly like FFmpeg's `D2TS()`: truncation toward zero, with NaN and out
//! of range values becoming `AV_NOPTS_VALUE`.
//!
//! The filter only changes frame metadata, never pixel or sample data.

/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

pub mod expr;

use std::time::{SystemTime, UNIX_EPOCH};

use tracing::trace;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FrameFlags};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

use expr::Expr;

/// Expression variable names, in FFmpeg's `var_names` order.
pub const VAR_NAMES: [&str; VAR_COUNT] = [
    "FRAME_RATE",
    "INTERLACED",
    "N",
    "NB_CONSUMED_SAMPLES",
    "NB_SAMPLES",
    "PREV_INPTS",
    "PREV_INT",
    "PREV_OUTPTS",
    "PREV_OUTT",
    "PTS",
    "SAMPLE_RATE",
    "STARTPTS",
    "STARTT",
    "T",
    "TB",
    "RTCTIME",
    "RTCSTART",
    "S",
    "SR",
    "FR",
    "T_CHANGE",
];

/// Indices into the variable table, mirroring FFmpeg's `enum var_name`.
#[derive(Debug, Clone, Copy)]
#[repr(usize)]
enum Var {
    FrameRate = 0,
    Interlaced,
    N,
    NbConsumedSamples,
    NbSamples,
    PrevInPts,
    PrevInt,
    PrevOutPts,
    PrevOutT,
    Pts,
    SampleRate,
    StartPts,
    StartT,
    T,
    Tb,
    RtcTime,
    RtcStart,
    S,
    Sr,
    Fr,
    TChange,
}

const VAR_COUNT: usize = Var::TChange as usize + 1;

impl Var {
    const fn idx(self) -> usize {
        self as usize
    }
}

/// Options of the `setpts` / `asetpts` filters (FFmpeg's option tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetPtsOptions {
    /// `expr`: expression determining the frame timestamp.
    pub expr: String,
    /// `strip_fps`: unset framerate metadata (video `setpts` only).
    pub strip_fps: bool,
}

impl Default for SetPtsOptions {
    fn default() -> Self {
        Self {
            expr: "PTS".to_string(),
            strip_fps: false,
        }
    }
}

/// The `setpts` (video) / `asetpts` (audio) timestamp filter.
#[derive(Debug)]
pub struct SetPtsFilter {
    expression: Expr,
    vars: [f64; VAR_COUNT],
    media_type: MediaType,
    strip_fps: bool,
    time_base: Rational,
    configured: bool,
}

impl SetPtsFilter {
    /// Create a filter from its options.
    ///
    /// `media_type` selects the `setpts` (video) or `asetpts` (audio)
    /// behavior, exactly like the two FFmpeg registrations of the same C
    /// implementation.
    pub fn new(options: SetPtsOptions, media_type: MediaType) -> Result<Self> {
        let expression = Expr::parse(&options.expr, &VAR_NAMES).map_err(|err| {
            Error::Other(format!(
                "Error while parsing expression '{}': {err}",
                options.expr
            ))
        })?;

        // FFmpeg's init(): everything starts at zero except the values that
        // are only known once a frame (or the input link) arrives.
        let mut vars = [0.0; VAR_COUNT];
        vars[Var::PrevInPts.idx()] = f64::NAN;
        vars[Var::PrevInt.idx()] = f64::NAN;
        vars[Var::PrevOutPts.idx()] = f64::NAN;
        vars[Var::PrevOutT.idx()] = f64::NAN;
        vars[Var::StartPts.idx()] = f64::NAN;
        vars[Var::StartT.idx()] = f64::NAN;
        vars[Var::TChange.idx()] = f64::NAN;

        Ok(Self {
            expression,
            vars,
            media_type,
            strip_fps: options.strip_fps,
            time_base: Rational::new(0, 1),
            configured: false,
        })
    }

    /// FFmpeg's `config_input()`: record the link time base, the wall clock
    /// at start up, the audio sample rate and (unknown here) frame rate.
    fn configure(&mut self, time_base: Rational, sample_rate: f64) {
        self.time_base = time_base;
        self.vars[Var::Tb.idx()] = time_base.to_f64();
        self.vars[Var::RtcStart.idx()] = now_micros();
        let rate = if self.media_type == MediaType::Audio {
            sample_rate
        } else {
            f64::NAN
        };
        self.vars[Var::SampleRate.idx()] = rate;
        self.vars[Var::Sr.idx()] = rate;
        // The link frame rate is not part of this framework's filter
        // interface, so it stays undefined like an unset FFmpeg link field.
        self.vars[Var::FrameRate.idx()] = f64::NAN;
        self.vars[Var::Fr.idx()] = f64::NAN;
        self.configured = true;
    }

    /// Configure lazily from the first frame: the trait has no link-level
    /// config hook, but every frame carries its time base.
    fn ensure_configured(&mut self, frame: &Frame) {
        if !self.configured {
            let sample_rate = frame
                .audio()
                .map_or(f64::NAN, |audio| audio.sample_rate as f64);
            self.configure(frame.time_base, sample_rate);
        }
    }

    /// FFmpeg's `eval_pts()`: refresh the per-frame variables and evaluate.
    fn eval_pts(&mut self, frame: Option<&Frame>, pts: i64) -> f64 {
        if self.vars[Var::StartPts.idx()].is_nan() {
            self.vars[Var::StartPts.idx()] = ts2d(pts);
            self.vars[Var::StartT.idx()] = ts2t(pts, self.time_base);
        }
        if self.vars[Var::TChange.idx()].is_nan() {
            self.vars[Var::TChange.idx()] = ts2t(pts, self.time_base);
        }
        self.vars[Var::Pts.idx()] = ts2d(pts);
        self.vars[Var::T.idx()] = ts2t(pts, self.time_base);
        self.vars[Var::RtcTime.idx()] = now_micros();

        if let Some(frame) = frame {
            match &frame.data {
                FrameData::Video(_) => {
                    self.vars[Var::Interlaced.idx()] =
                        if frame.flags.contains(FrameFlags::INTERLACED) {
                            1.0
                        } else {
                            0.0
                        };
                }
                FrameData::Audio(audio) => {
                    let samples = f64::from(audio.nb_samples);
                    self.vars[Var::S.idx()] = samples;
                    self.vars[Var::NbSamples.idx()] = samples;
                }
            }
        }

        self.expression.eval(&self.vars)
    }
}

impl Filter for SetPtsFilter {
    fn descriptor(&self) -> &FilterDescriptor {
        if self.media_type == MediaType::Audio {
            &ASETPTS_DESC
        } else {
            &SETPTS_DESC
        }
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn filter_frame(&mut self, mut frame: Frame) -> Result<Vec<Frame>> {
        self.ensure_configured(&frame);
        let in_pts = frame.pts;

        let value = self.eval_pts(Some(&frame), in_pts);
        frame.pts = d2ts(value);
        if self.strip_fps {
            frame.duration = 0;
        }

        trace!(
            target: "oxmpeg_filter_setpts",
            n = self.vars[Var::N.idx()],
            pts = self.vars[Var::Pts.idx()],
            t = self.vars[Var::T.idx()],
            out = frame.pts,
            "setpts"
        );

        let nb_samples = frame.audio().map_or(0, |audio| audio.nb_samples);
        if self.media_type == MediaType::Audio {
            self.vars[Var::N.idx()] += f64::from(nb_samples);
        } else {
            self.vars[Var::N.idx()] += 1.0;
        }

        self.vars[Var::PrevInPts.idx()] = ts2d(in_pts);
        self.vars[Var::PrevInt.idx()] = ts2t(in_pts, self.time_base);
        self.vars[Var::PrevOutPts.idx()] = ts2d(frame.pts);
        self.vars[Var::PrevOutT.idx()] = ts2t(frame.pts, self.time_base);
        if self.media_type == MediaType::Audio {
            self.vars[Var::NbConsumedSamples.idx()] += f64::from(nb_samples);
        }

        Ok(vec![frame])
    }
}

/// FFmpeg `TS2D()`: a timestamp as a double, undefined timestamps as NaN.
fn ts2d(pts: i64) -> f64 {
    if pts == NOPTS_VALUE {
        f64::NAN
    } else {
        pts as f64
    }
}

/// FFmpeg `TS2T()`: a timestamp in seconds.
fn ts2t(pts: i64, time_base: Rational) -> f64 {
    ts2d(pts) * time_base.to_f64()
}

/// FFmpeg `D2TS()`: a double back to a timestamp.
///
/// Out of range and NaN values become `AV_NOPTS_VALUE`; in range values are
/// truncated toward zero by the C cast.
fn d2ts(value: f64) -> i64 {
    // (double)INT64_MAX rounds to 2^63 and INT64_MIN is exactly -2^63.
    if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&value) {
        value as i64
    } else {
        NOPTS_VALUE
    }
}

/// `av_gettime()` equivalent: wall clock time in microseconds.
fn now_micros() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_micros() as f64)
}

static VIDEO_INPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];

static VIDEO_OUTPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

static AUDIO_INPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Input,
}];

static AUDIO_OUTPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Output,
}];

static SETPTS_DESC: FilterDescriptor = FilterDescriptor {
    name: "setpts",
    description: "Set PTS for the output video frame.",
    inputs: VIDEO_INPUT_PADS,
    outputs: VIDEO_OUTPUT_PADS,
    flags: FilterFlags::METADATA_ONLY,
};

static ASETPTS_DESC: FilterDescriptor = FilterDescriptor {
    name: "asetpts",
    description: "Set PTS for the output audio frame.",
    inputs: AUDIO_INPUT_PADS,
    outputs: AUDIO_OUTPUT_PADS,
    flags: FilterFlags::METADATA_ONLY,
};

struct SetPtsFactory {
    descriptor: &'static FilterDescriptor,
    media_type: MediaType,
}

impl FilterFactory for SetPtsFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        self.descriptor
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(SetPtsFilter::new(
            SetPtsOptions::default(),
            self.media_type,
        )?))
    }

    // FFmpeg applies the private options with av_opt_set() before graph
    // configuration; unknown names are rejected by av_opt_set().
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut parsed = SetPtsOptions::default();
        for &(key, value) in options {
            match key {
                "expr" => parsed.expr = value.to_string(),
                "strip_fps" if self.media_type == MediaType::Video => {
                    parsed.strip_fps = parse_bool(value)?;
                }
                _ => return Err(Error::InvalidArgument),
            }
        }
        Ok(Box::new(SetPtsFilter::new(parsed, self.media_type)?))
    }
}

/// Parse an `AV_OPT_TYPE_BOOL` value.
fn parse_bool(value: &str) -> Result<bool> {
    match value {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::InvalidArgument),
    }
}

static SETPTS_FACTORY: SetPtsFactory = SetPtsFactory {
    descriptor: &SETPTS_DESC,
    media_type: MediaType::Video,
};

static ASETPTS_FACTORY: SetPtsFactory = SetPtsFactory {
    descriptor: &ASETPTS_DESC,
    media_type: MediaType::Audio,
};

inventory::submit!(&SETPTS_FACTORY as &dyn FilterFactory);
inventory::submit!(&ASETPTS_FACTORY as &dyn FilterFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::pixel_format::PixelFormat;
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_filter::registry::find_filter_by_name;

    fn video_frame(pts: i64, time_base: Rational) -> Frame {
        let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
        frame.pts = pts;
        frame.time_base = time_base;
        frame.duration = 1;
        frame
    }

    fn audio_frame(pts: i64, nb_samples: u32, sample_rate: u32) -> Frame {
        let mut frame = Frame::new_audio(
            nb_samples,
            SampleFormat::S16,
            sample_rate,
            ChannelLayout::stereo(),
        );
        frame.pts = pts;
        frame.time_base = Rational::new(1, sample_rate as i32);
        frame
    }

    fn video_filter(expr: &str) -> SetPtsFilter {
        SetPtsFilter::new(
            SetPtsOptions {
                expr: expr.to_string(),
                ..SetPtsOptions::default()
            },
            MediaType::Video,
        )
        .unwrap()
    }

    fn audio_filter(expr: &str) -> SetPtsFilter {
        SetPtsFilter::new(
            SetPtsOptions {
                expr: expr.to_string(),
                ..SetPtsOptions::default()
            },
            MediaType::Audio,
        )
        .unwrap()
    }

    fn run(filter: &mut SetPtsFilter, frames: Vec<Frame>) -> Vec<i64> {
        let mut out = Vec::new();
        for frame in frames {
            out.extend(filter.filter_frame(frame).unwrap());
        }
        out.iter().map(|frame| frame.pts).collect()
    }

    #[test]
    fn doubles_pts() {
        let mut filter = video_filter("PTS*2");
        let frames = (0..3)
            .map(|i| video_frame(i * 10, Rational::new(1, 10)))
            .collect();
        assert_eq!(run(&mut filter, frames), vec![0, 20, 40]);
    }

    #[test]
    fn subtracts_start_pts() {
        let mut filter = video_filter("PTS-STARTPTS");
        let frames = (0..3)
            .map(|i| video_frame(100 + i * 10, Rational::new(1, 10)))
            .collect();
        assert_eq!(run(&mut filter, frames), vec![0, 10, 20]);
    }

    #[test]
    fn frame_counter_and_time_variables() {
        let mut filter = video_filter("N*100+PTS");
        let frames = vec![
            video_frame(5, Rational::new(1, 10)),
            video_frame(15, Rational::new(1, 10)),
        ];
        assert_eq!(run(&mut filter, frames), vec![5, 115]);

        // T is the timestamp in seconds; TB converts it back.
        let mut filter = video_filter("T/TB");
        let frames = vec![video_frame(20, Rational::new(1, 10))];
        assert_eq!(run(&mut filter, frames), vec![20]);
    }

    #[test]
    fn result_is_truncated_toward_zero() {
        let mut filter = video_filter("PTS*1.5");
        let frames = vec![video_frame(1, Rational::new(1, 10))];
        assert_eq!(run(&mut filter, frames), vec![1]);

        let mut filter = video_filter("-PTS*1.5");
        let frames = vec![video_frame(1, Rational::new(1, 10))];
        assert_eq!(run(&mut filter, frames), vec![-1]);
    }

    #[test]
    fn undefined_pts_stays_undefined() {
        let mut filter = video_filter("PTS*2");
        let frames = vec![video_frame(NOPTS_VALUE, Rational::new(1, 10))];
        assert_eq!(run(&mut filter, frames), vec![NOPTS_VALUE]);
    }

    #[test]
    fn audio_uses_samples_for_n() {
        let mut filter = audio_filter("N");
        let frames = vec![audio_frame(0, 1024, 48_000), audio_frame(1024, 512, 48_000)];
        assert_eq!(run(&mut filter, frames), vec![0, 1024]);

        let mut filter = audio_filter("PTS+NB_SAMPLES");
        let frames = vec![audio_frame(0, 1024, 48_000)];
        assert_eq!(run(&mut filter, frames), vec![1024]);

        let mut filter = audio_filter("N+NB_CONSUMED_SAMPLES");
        let frames = vec![audio_frame(0, 1024, 48_000), audio_frame(1024, 512, 48_000)];
        // First frame: 0 + 0, then N=1024 and consumed=1024; second: 1024+1024.
        assert_eq!(run(&mut filter, frames), vec![0, 2048]);
    }

    #[test]
    fn sample_rate_variable() {
        let mut filter = audio_filter("SR/1000");
        let frames = vec![audio_frame(0, 100, 48_000)];
        assert_eq!(run(&mut filter, frames), vec![48]);
    }

    #[test]
    fn rejected_options_and_expressions() {
        let factory = find_filter_by_name("setpts").expect("setpts registered");
        assert!(factory.create_with_options(&[("expr", "PTS*")]).is_err());
        assert!(
            factory
                .create_with_options(&[("nosuchoption", "1")])
                .is_err()
        );
        assert!(factory.create_with_options(&[("expr", "PTS*2")]).is_ok());

        let audio = find_filter_by_name("asetpts").expect("asetpts registered");
        assert!(audio.create_with_options(&[("strip_fps", "1")]).is_err());
    }

    #[test]
    fn both_filters_are_registered() {
        assert!(find_filter_by_name("setpts").is_some());
        assert!(find_filter_by_name("asetpts").is_some());
    }
}
