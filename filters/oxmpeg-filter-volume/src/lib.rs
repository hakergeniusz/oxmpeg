#![forbid(unsafe_code)]
//! Audio `volume` filter, ported from FFmpeg's `libavfilter/af_volume.c`.
//!
//! The filter applies a constant gain to every audio sample:
//!
//! - `volume=<factor>` linear gain, e.g. `volume=0.5`, `volume=2`.
//! - `volume=<n>dB` gain in decibels, e.g. `volume=-6dB` (gain `10^(n/20)`).
//!
//! It works on the packed and planar integer and float sample formats the
//! audio path already carries (`u8`, `s16`, `s32`, `flt` and their planar
//! variants). Rounding and clipping follow FFmpeg: integer results are
//! rounded to nearest (half to even) and clamped to the sample range; float
//! results are multiplied and clipped to `[-1, 1]` (FFmpeg's default
//! `clip=1`).

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

/// `AV_CEIL_RSHIFT`-style round-to-nearest-even helper mirroring FFmpeg's
/// `lrint()` under the default round-to-nearest-even mode.
fn lrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `av_clip()` for `i32`.
fn clip_i32(value: i32, min: i32, max: i32) -> i32 {
    value.clamp(min, max)
}

/// `av_clip_uint8()` from `libavutil/common.h`.
fn clip_u8(value: i32) -> u8 {
    if value & !255 != 0 {
        ((!value) >> 31) as u8
    } else {
        value as u8
    }
}

/// Convert a volume option string to a linear gain factor.
///
/// Accepts a plain linear factor (`0.5`, `2`, `-0.5`) or a decibel value with
/// a `dB` suffix (`-6dB`, `0dB`), case-insensitively. An unparseable value
/// returns [`Error::InvalidArgument`], mirroring `av_opt_set()` rejecting a
/// bad option value.
fn parse_volume(value: &str) -> Result<f64> {
    let value = value.trim();
    let (numeric, is_db) = if value.to_lowercase().ends_with("db") {
        (&value[..value.len() - 2], true)
    } else {
        (value, false)
    };
    let numeric = numeric.trim();
    let gain: f64 = numeric.parse().map_err(|_| Error::InvalidArgument)?;
    let gain = if is_db {
        // FFmpeg: volume from dB is `pow(10, db / 20)`.
        10.0f64.powf(gain / 20.0)
    } else {
        gain
    };
    if !gain.is_finite() {
        return Err(Error::InvalidArgument);
    }
    Ok(gain)
}

/// Apply `gain` to every sample in `data`, in place, for `format`.
///
/// Integer formats round to nearest (half to even) and clamp to the sample
/// range; float formats are scaled and clipped to `[-1, 1]`. This matches
/// FFmpeg's `af_volume.c` with its default `clip=1`.
fn apply_gain(data: &mut [u8], format: SampleFormat, gain: f64) {
    let bytes = format.bytes_per_sample();
    if bytes == 0 {
        return;
    }
    let n = data.len() / bytes;
    match format {
        SampleFormat::U8 | SampleFormat::U8p => {
            // Unsigned 8-bit is offset by 128: FFmpeg computes
            // `lrintf((c - 128) * volume) + 128` and clips to [0, 255].
            for i in 0..n {
                let v = (data[i] as i32 - 128) as f64 * gain;
                let v = clip_u8(lrint(v) as i32 + 128);
                data[i] = v;
            }
        }
        SampleFormat::S16 | SampleFormat::S16p => {
            for i in 0..n {
                let off = i * 2;
                let v = i16::from_ne_bytes([data[off], data[off + 1]]) as f64 * gain;
                let v = clip_i32(lrint(v) as i32, i16::MIN as i32, i16::MAX as i32) as i16;
                data[off..off + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
        SampleFormat::S32 | SampleFormat::S32p => {
            for i in 0..n {
                let off = i * 4;
                let v = i32::from_ne_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                    as f64
                    * gain;
                let v = clip_i32(lrint(v) as i32, i32::MIN, i32::MAX);
                data[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        SampleFormat::Flt | SampleFormat::Fltp => {
            for i in 0..n {
                let off = i * 4;
                let mut v =
                    f32::from_ne_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                v = (v * gain as f32).clamp(-1.0, 1.0);
                data[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        // Double and 64-bit integer formats are not part of the audio path
        // this filter targets; leave them untouched.
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Descriptor / registration
// ---------------------------------------------------------------------------

static VOLUME_INPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Input,
}];

static VOLUME_OUTPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Output,
}];

static VOLUME_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "volume",
    description: "Adjust the volume of the input audio.",
    inputs: VOLUME_INPUTS,
    outputs: VOLUME_OUTPUTS,
    flags: FilterFlags::empty(),
};

/// `sample_fmts[]` from `af_volume.c`: the packed and planar integer/float
/// formats this port implements.
const VOLUME_SUPPORTED_FORMATS: &[SampleFormat] = &[
    SampleFormat::U8,
    SampleFormat::U8p,
    SampleFormat::S16,
    SampleFormat::S16p,
    SampleFormat::S32,
    SampleFormat::S32p,
    SampleFormat::Flt,
    SampleFormat::Fltp,
];

/// The FFmpeg `volume` audio filter.
#[derive(Debug)]
pub struct Volume {
    /// Linear gain factor applied to every sample (1.0 = unity).
    gain: f64,
}

impl Volume {
    /// Create the filter with FFmpeg's default (`volume=1`, unity gain).
    pub fn new() -> Self {
        Self { gain: 1.0 }
    }

    /// Create the filter from the FFmpeg option name/value pairs.
    ///
    /// The single positional value is a linear factor or a decibel value with
    /// a `dB` suffix. Unknown values are rejected.
    pub fn with_options(options: &[(&str, &str)]) -> Result<Self> {
        let mut gain = 1.0;
        for &(key, value) in options {
            match key {
                "volume" | "" => {
                    gain = parse_volume(value)?;
                }
                _ => return Err(Error::InvalidArgument),
            }
        }
        Ok(Self { gain })
    }
}

impl Default for Volume {
    fn default() -> Self {
        Self::new()
    }
}

impl Filter for Volume {
    fn descriptor(&self) -> &FilterDescriptor {
        &VOLUME_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut oxmpeg_filter::FormatsConfig) -> Result<()> {
        cfg.set_common_sample_formats(VOLUME_SUPPORTED_FORMATS);
        Ok(())
    }

    fn filter_frame(&mut self, mut frame: Frame) -> Result<Vec<Frame>> {
        let audio = frame.audio_mut().ok_or(Error::InvalidData)?;
        for plane in &mut audio.planes {
            plane.buffer.make_writable();
            apply_gain(plane.buffer.data_mut(), audio.format, self.gain);
        }
        Ok(vec![frame])
    }
}

struct VolumeFactory;

impl FilterFactory for VolumeFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &VOLUME_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Volume::new()))
    }

    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Volume::with_options(options)?))
    }
}

inventory::submit!(&VolumeFactory as &dyn FilterFactory);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::frame::FramePlane;

    fn make_audio_frame(format: SampleFormat, samples: &[u8]) -> Frame {
        let mut frame = Frame::new_audio(1, format, 48000, ChannelLayout::mono());
        let audio = frame.audio_mut().unwrap();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(samples),
            offset: 0,
            linesize: samples.len(),
        });
        frame
    }

    fn plane_u8(frame: &Frame) -> Vec<u8> {
        frame.audio().unwrap().planes[0].buffer.data().to_vec()
    }

    fn run(options: &[(&str, &str)], frame: Frame) -> Frame {
        let mut filter = Volume::with_options(options).unwrap();
        filter.activate().unwrap();
        let mut out = filter.filter_frame(frame).unwrap();
        assert_eq!(out.len(), 1);
        out.remove(0)
    }

    #[test]
    fn descriptor_matches_ffmpeg() {
        let filter = Volume::new();
        let desc = filter.descriptor();
        assert_eq!(desc.name, "volume");
        assert_eq!(desc.description, "Adjust the volume of the input audio.");
        assert_eq!(desc.inputs.len(), 1);
        assert_eq!(desc.outputs.len(), 1);
        assert_eq!(desc.inputs[0].media_type, MediaType::Audio);
        assert_eq!(desc.outputs[0].media_type, MediaType::Audio);
    }

    #[test]
    fn unity_gain_is_identity() {
        let input: Vec<u8> = [1000i16, -2000, 3000, -4000]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::S16, &input);
        let out = run(&[], frame);
        assert_eq!(plane_u8(&out), input);
    }

    #[test]
    fn half_gain_halves_i16_samples() {
        // 1000 -> 500, -32768 -> -16384, 32767 -> 16383 (half, ties-to-even).
        let input: Vec<u8> = [1000i16, -32768, 32767, -1]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::S16, &input);
        let out = run(&[("volume", "0.5")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<i16> = data
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![500, -16384, 16384, 0]);
    }

    #[test]
    fn half_gain_halves_f32_samples() {
        let input: Vec<u8> = [1.0f32, -1.0, 0.5, -0.25]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::Flt, &input);
        let out = run(&[("volume", "0.5")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(samples, vec![0.5, -0.5, 0.25, -0.125]);
    }

    #[test]
    fn minus_6db_matches_ffmpeg_within_1_lsb() {
        // -6 dB => gain 10^(-6/20) ~= 0.501187.
        let input: Vec<u8> = [1000i16, -1000, 32767, -32768]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::S16, &input);
        let out = run(&[("volume", "-6dB")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<i16> = data
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        // FFmpeg: lrint(sample * 10^(-6/20)).
        let gain = 10.0f64.powf(-6.0 / 20.0);
        let expected: Vec<i16> = [1000i16, -1000, 32767, -32768]
            .iter()
            .map(|&s| {
                ((s as f64 * gain).round_ties_even() as i32).clamp(i16::MIN as i32, i16::MAX as i32)
                    as i16
            })
            .collect();
        assert_eq!(samples, expected);
    }

    #[test]
    fn i16_clips_at_loud_gain() {
        // 32767 * 2 = 65534 -> clamped to 32767.
        let input: Vec<u8> = [32767i16, -32768]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::S16, &input);
        let out = run(&[("volume", "2")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<i16> = data
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![32767, -32768]);
    }

    #[test]
    fn f32_clips_to_unit_range() {
        let input: Vec<u8> = [1.0f32, -1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::Flt, &input);
        let out = run(&[("volume", "2")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(samples, vec![1.0, -1.0, 1.0]);
    }

    #[test]
    fn u8_applies_gain_around_midpoint() {
        // U8 is offset by 128: silence is 128. A sample of 255 (offset +127)
        // at 0.5 gain -> offset +63 -> 191.
        let input = vec![128u8, 255, 0];
        let frame = make_audio_frame(SampleFormat::U8, &input);
        let out = run(&[("volume", "0.5")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        // 128 -> 128; (255-128)*0.5=63.5 -> ties-even 64 -> 192; (0-128)*0.5=-64 -> 64
        assert_eq!(data, vec![128, 192, 64]);
    }

    #[test]
    fn planar_s16_processes_each_channel() {
        let ch1: Vec<u8> = [1000i16, -1000]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let ch2: Vec<u8> = [32767i16, -32768]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let mut frame = Frame::new_audio(2, SampleFormat::S16p, 48000, ChannelLayout::stereo());
        let audio = frame.audio_mut().unwrap();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&ch1),
            offset: 0,
            linesize: ch1.len(),
        });
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&ch2),
            offset: 0,
            linesize: ch2.len(),
        });
        let out = run(&[("volume", "0.5")], frame);
        let audio = out.audio().unwrap();
        let d1: Vec<i16> = audio.planes[0]
            .buffer
            .data()
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        let d2: Vec<i16> = audio.planes[1]
            .buffer
            .data()
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(d1, vec![500, -500]);
        assert_eq!(d2, vec![16384, -16384]);
    }

    #[test]
    fn factory_rejects_unknown_options() {
        assert!(VolumeFactory.create_with_options(&[]).is_ok());
        assert!(
            VolumeFactory
                .create_with_options(&[("volume", "0.5")])
                .is_ok()
        );
        assert!(
            VolumeFactory
                .create_with_options(&[("volume", "-6dB")])
                .is_ok()
        );
        assert!(
            VolumeFactory
                .create_with_options(&[("volume", "bogus")])
                .is_err()
        );
        assert!(VolumeFactory.create_with_options(&[("nope", "1")]).is_err());
    }

    #[test]
    fn invalid_option_error() {
        assert!(Volume::with_options(&[("volume", "bogus")]).is_err());
        assert!(Volume::with_options(&[("volume", "")]).is_err());
        assert!(Volume::with_options(&[("volume", "dB")]).is_err());
    }

    #[test]
    fn negative_linear_gain_inverts_phase() {
        let input: Vec<u8> = [1000i16, -2000]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let frame = make_audio_frame(SampleFormat::S16, &input);
        let out = run(&[("volume", "-0.5")], frame);
        let data = out.audio().unwrap().planes[0].buffer.data();
        let samples: Vec<i16> = data
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![-500, 1000]);
    }
}
