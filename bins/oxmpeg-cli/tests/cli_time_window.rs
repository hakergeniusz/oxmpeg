//! End-to-end `-ss` / `-t` / `-to` coverage through the `oxmpeg-cli` binary.
//!
//! A deterministic 3 s PCM WAV fixture is windowed in every supported
//! combination and the output PCM payload is compared sample by sample with
//! the expected slice of the source. When `ffmpeg` is installed, the
//! `-copyts -to` case is also compared byte for byte against FFmpeg's output.

use std::path::{Path, PathBuf};
use std::process::Command;

const RATE: u32 = 44100;
const SECONDS: usize = 3;
const SAMPLES: usize = RATE as usize * SECONDS;

/// Deterministic pseudo-random 16-bit samples (xorshift), so a shifted window
/// never aliases the way a pure sine would.
fn source_samples() -> Vec<i16> {
    let mut state = 0x1234_5678u32;
    (0..SAMPLES)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 16) as i16
        })
        .collect()
}

/// 16-bit PCM WAV: 3 s of the deterministic waveform, mono, 44.1 kHz.
fn write_wav_fixture(path: &Path, samples: &[i16]) {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

/// PCM payload of the first `data` chunk of a WAV file.
fn wav_pcm(bytes: &[u8]) -> Vec<u8> {
    assert_eq!(&bytes[0..4], b"RIFF", "not a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "not a WAVE file");
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return bytes[i + 8..i + 8 + len].to_vec();
        }
        i += 8 + len + (len & 1);
    }
    panic!("no data chunk in WAV file");
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-window-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> std::process::Output {
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        out.status.success(),
        "oxmpeg-cli {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Expected interleaved PCM bytes for `samples[start..end]`.
fn pcm_slice(samples: &[i16], start: usize, end: usize) -> Vec<u8> {
    samples[start..end]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect()
}

/// Run the CLI with `args` and return the PCM payload of the WAV it wrote.
fn transcode(samples: &[i16], dir: &Path, tag: &str, args: &[&str]) -> Vec<u8> {
    transcode_split(samples, dir, tag, args, &[])
}

/// Like [`transcode`], with options also placed after `-i` (output scope).
fn transcode_split(
    samples: &[i16],
    dir: &Path,
    tag: &str,
    before: &[&str],
    after: &[&str],
) -> Vec<u8> {
    let input = dir.join(format!("in_{tag}.wav"));
    let output = dir.join(format!("out_{tag}.wav"));
    write_wav_fixture(&input, samples);
    let input = input.to_str().unwrap().to_string();
    let output = output.to_str().unwrap().to_string();
    let mut full: Vec<&str> = before.to_vec();
    full.push("-i");
    full.push(&input);
    full.extend_from_slice(after);
    full.push(&output);
    run_cli(&full);
    wav_pcm(&std::fs::read(&output).unwrap())
}

#[test]
fn to_limits_the_input_to_two_seconds() {
    let samples = source_samples();
    let dir = temp_dir("to");
    let pcm = transcode(&samples, &dir, "to", &["-y", "-to", "2"]);
    assert_eq!(
        pcm,
        pcm_slice(&samples, 0, 2 * RATE as usize),
        "-to 2 before -i must keep exactly the first 2 s"
    );
}

#[test]
fn output_to_limits_the_output_to_two_seconds() {
    let samples = source_samples();
    let dir = temp_dir("to-out");
    let pcm = transcode_split(&samples, &dir, "to_out", &["-y"], &["-to", "2"]);
    assert_eq!(
        pcm,
        pcm_slice(&samples, 0, 2 * RATE as usize),
        "-to 2 after -i must keep exactly the first 2 s"
    );
}

#[test]
fn ss_and_to_keep_the_middle_second() {
    let samples = source_samples();
    let dir = temp_dir("ss-to");
    let pcm = transcode(&samples, &dir, "ss_to", &["-y", "-ss", "1", "-to", "2"]);
    assert_eq!(
        pcm,
        pcm_slice(&samples, RATE as usize, 2 * RATE as usize),
        "-ss 1 -to 2 must keep [1 s, 2 s)"
    );
}

#[test]
fn ss_and_t_keep_their_window() {
    let samples = source_samples();
    let dir = temp_dir("ss-t");
    let pcm = transcode(&samples, &dir, "ss_t", &["-y", "-ss", "1", "-t", "0.5"]);
    let start = RATE as usize;
    let end = start + RATE as usize / 2;
    assert_eq!(
        pcm,
        pcm_slice(&samples, start, end),
        "-ss 1 -t 0.5 must keep [1 s, 1.5 s)"
    );
    // A -to in the same scope is ignored: FFmpeg keeps -t when both are
    // given (ffmpeg_demux.c open_input_file).
    let with_to = transcode(
        &samples,
        &dir,
        "ss_t_to",
        &["-y", "-ss", "1", "-t", "0.5", "-to", "1"],
    );
    assert_eq!(with_to, pcm, "-to in the same scope must not shrink -t");
}

#[test]
fn t_and_to_in_different_scopes_take_the_earlier_end() {
    let samples = source_samples();
    let dir = temp_dir("scopes");
    // Input -to 2 gives [0, 2), output -t 0.5 gives [0, 0.5): the output -t
    // bound is earlier and wins.
    let pcm = transcode_split(
        &samples,
        &dir,
        "in_to_out_t",
        &["-y", "-to", "2"],
        &["-t", "0.5"],
    );
    assert_eq!(pcm, pcm_slice(&samples, 0, RATE as usize / 2));
}

#[test]
fn to_before_ss_aborts_like_ffmpeg() {
    let samples = source_samples();
    let dir = temp_dir("to-error");
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");
    write_wav_fixture(&input, &samples);
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-y",
            "-to",
            "2",
            "-ss",
            "3",
            "-i",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
        ])
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(!out.status.success(), "-to 2 -ss 3 must abort");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("-to value smaller than -ss"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn copyts_to_matches_ffmpeg() {
    let samples = source_samples();
    let dir = temp_dir("copyts");
    let input = dir.join("in_copyts.wav");
    write_wav_fixture(&input, &samples);
    let ours = dir.join("out_copyts.wav");
    let theirs = dir.join("ffmpeg_copyts.wav");
    let input_s = input.to_str().unwrap();

    run_cli(&[
        "-y",
        "-copyts",
        "-to",
        "2",
        "-i",
        input_s,
        ours.to_str().unwrap(),
    ]);

    assert_eq!(
        wav_pcm(&std::fs::read(&ours).unwrap()),
        pcm_slice(&samples, 0, 2 * RATE as usize),
        "-copyts -to 2 must keep [0 s, 2 s)"
    );

    // `-fflags +bitexact` drops the WAV muxer's LIST/INFO metadata chunk, so
    // the whole file is comparable, not just the PCM payload.
    let ffmpeg = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-copyts",
            "-to",
            "2",
            "-i",
            input_s,
            "-fflags",
            "+bitexact",
            theirs.to_str().unwrap(),
        ])
        .output();
    match ffmpeg {
        Ok(out) => assert!(
            out.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        // CI images do not all ship FFmpeg; the slice check above still ran.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("run ffmpeg: {e}"),
    }
    assert_eq!(
        std::fs::read(&ours).unwrap(),
        std::fs::read(&theirs).unwrap(),
        "-copyts -to output must be byte-identical to ffmpeg's"
    );
}
