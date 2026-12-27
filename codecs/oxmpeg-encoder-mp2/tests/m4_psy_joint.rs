//! M4 gate: psychoacoustic model and intensity joint stereo.
//!
//! Both features are opt-in (`psy=1`, `joint_stereo=1`) and change coding
//! decisions while keeping the Layer II syntax valid.  The streams must decode
//! with the reference ffmpeg decoder and improve the measured SNR at equal
//! bitrate; joint stereo must be signalled in the header and keep the mode
//! constant across frames (the demuxer probes consecutive headers).

mod common;

use common::{
    FRAME, Scratch, best_snr, concat, decode_ffmpeg, encode_opts, find_program, fixture,
    interleaved_to_channels, snr_at, split_frames,
};
use oxmpeg_encoder_mp2::MpaOptions;

fn options(psy: bool, joint_stereo: bool) -> MpaOptions {
    MpaOptions { psy, joint_stereo }
}

/// The SNR gates below need the reference ffmpeg decoder.  The per-crate CI
/// shard has no ffmpeg installed (the workspace Test job does), so skip there
/// instead of failing.
fn have_ffmpeg() -> bool {
    let found = find_program("ffmpeg").is_some();
    if !found {
        eprintln!("ffmpeg not found; skipping SNR comparison");
    }
    found
}

/// Encoder + decoder delay for a configuration, measured on a broadband noise
/// probe: periodic tones alias the correlation search at multiples of their
/// period, noise does not.
fn probe_delay(channels: usize, rate: u32, bitrate: i64) -> usize {
    let input = fixture(channels, 4 * FRAME, rate, 2, 0x5eed);
    let data = concat(&encode_opts(
        &input,
        channels,
        rate,
        bitrate,
        options(false, false),
    ));
    let dir = Scratch::new("m4-probe");
    let path = dir.path("probe.mp2");
    std::fs::write(&path, &data).unwrap();
    let src = interleaved_to_channels(&input, channels);
    let dec = decode_ffmpeg(&path, channels).expect("ffmpeg decoder");
    best_snr(&src, &dec, 3000).0
}

/// Encode interleaved samples with options, write them out, and measure the
/// ffmpeg-decoded SNR at the probe alignment.
fn measure_input(
    input: &[i16],
    channels: usize,
    rate: u32,
    bitrate: i64,
    opts: MpaOptions,
    name: &str,
) -> f64 {
    let delay = probe_delay(channels, rate, bitrate);
    let data = concat(&encode_opts(input, channels, rate, bitrate, opts));
    let frames = split_frames(&data);
    assert_eq!(frames.len(), input.len().div_ceil(FRAME * channels));
    let dir = Scratch::new(name);
    let path = dir.path("out.mp2");
    std::fs::write(&path, &data).unwrap();
    let src = interleaved_to_channels(input, channels);
    let dec = decode_ffmpeg(&path, channels).expect("ffmpeg decoder");
    snr_at(&src, &dec, delay)
}

/// A mono fixture duplicated into both channels: perfectly correlated stereo.
fn duplicated(input: &[i16]) -> Vec<i16> {
    input.iter().flat_map(|&s| [s, s]).collect()
}

#[test]
fn stereo_psy_improves_snr() {
    if !have_ffmpeg() {
        return;
    }
    let (channels, rate, bitrate) = (2, 44_100u32, 128_000i64);
    let input = fixture(channels, 10 * FRAME, rate, 1, 0x1234_5678);
    let base = measure_input(
        &input,
        channels,
        rate,
        bitrate,
        options(false, false),
        "m4p-base",
    );
    let psy = measure_input(
        &input,
        channels,
        rate,
        bitrate,
        options(true, false),
        "m4p-psy",
    );
    println!("stereo 128k tone+noise: base {base:.2} psy {psy:.2}");
    assert!(psy > base, "psy did not improve: {psy:.2} <= {base:.2}");
}

#[test]
fn mono_psy_improves_snr() {
    if !have_ffmpeg() {
        return;
    }
    let (channels, rate, bitrate) = (1, 44_100u32, 128_000i64);
    let input = fixture(channels, 10 * FRAME, rate, 1, 0x1234_5678);
    let base = measure_input(
        &input,
        channels,
        rate,
        bitrate,
        options(false, false),
        "m4m-base",
    );
    let psy = measure_input(
        &input,
        channels,
        rate,
        bitrate,
        options(true, false),
        "m4m-psy",
    );
    println!("mono 128k tone+noise: base {base:.2} psy {psy:.2}");
    assert!(psy > base, "psy did not improve: {psy:.2} <= {base:.2}");
}

#[test]
fn joint_stereo_improves_correlated_stereo() {
    if !have_ffmpeg() {
        return;
    }
    let (rate, bitrate) = (44_100u32, 128_000i64);
    let input = duplicated(&fixture(1, 10 * FRAME, rate, 1, 0x1234_5678));
    let base = measure_input(&input, 2, rate, bitrate, options(false, false), "m4j-base");
    let joint = measure_input(&input, 2, rate, bitrate, options(false, true), "m4j-joint");
    println!("stereo 128k duplicated: base {base:.2} joint {joint:.2}");
    assert!(
        joint > base,
        "joint did not improve: {joint:.2} <= {base:.2}"
    );
}

#[test]
fn joint_stereo_mode_is_constant_and_signalled() {
    let input = duplicated(&fixture(1, 4 * FRAME, 44_100, 0, 3));
    let data = concat(&encode_opts(
        &input,
        2,
        44_100,
        128_000,
        options(false, true),
    ));
    let frames = split_frames(&data);
    assert_eq!(frames.len(), 4);
    for (i, f) in frames.iter().enumerate() {
        assert_eq!((f[3] >> 6) & 3, 1, "joint stereo mode in frame {i}");
    }
    // Plain stereo keeps mode 0.
    let data = concat(&encode_opts(
        &input,
        2,
        44_100,
        128_000,
        options(false, false),
    ));
    for f in split_frames(&data) {
        assert_eq!((f[3] >> 6) & 3, 0);
    }
}
