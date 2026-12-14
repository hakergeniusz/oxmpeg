//! Decode parity through the symphonia MP3 decoder.
//!
//! Demuxes a generated MP3 with the native demuxer, decodes it through the
//! registered MP3 decoder, and compares the PCM with FFmpeg's decode. The two
//! decoders are different implementations (symphonia vs FFmpeg's mpa), so the
//! MD5 of the fully aligned streams is not expected to match: besides the MD5
//! of both streams the test measures the aligned signal quality, and checks
//! the aligned PCM MD5 exactly against the symphonia demuxer decoded by the
//! same decoder (isolating demuxer frame extraction). Skips when ffmpeg is
//! not installed.

use std::path::Path;
use std::process::Command;

use md5::{Digest, Md5};

// Ensure the demuxer registration is linked into the test binary.
use oxmpeg_format_mp3_demux as _;
// Ensure the decoder and adapter demuxer registrations are linked.
use oxmpeg_symphonia as _;

use oxmpeg_codec::decoder::{Decoder, DecoderBuilder};
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::find_demuxer_by_name;

fn md5_hex(data: &[u8]) -> String {
    let digest = Md5::digest(data);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

fn drain(decoder: &mut dyn Decoder, pcm: &mut Vec<u8>) {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let Some(audio) = frame.audio() {
                    for plane in &audio.planes {
                        pcm.extend_from_slice(plane.buffer.data());
                    }
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("decoder error: {e}"),
        }
    }
}

/// Decode a file with the registered decoder. `demuxer` forces a demuxer by
/// name; otherwise `InputContext` probes (and picks the native MP3 demuxer).
fn decode(path: &Path, demuxer: Option<&str>) -> Vec<u8> {
    let mut pcm = Vec::new();
    match demuxer {
        Some(name) => {
            let factory = find_demuxer_by_name(name).expect("demuxer not registered");
            let mut dmx = factory.create().unwrap();
            let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
            let header = dmx.read_header(&mut io).unwrap();
            let mut decoder = DecoderBuilder::new(header.streams[0].codec_params.clone())
                .open()
                .unwrap();
            loop {
                match dmx.read_packet(&mut io) {
                    Ok(packet) => {
                        decoder.send_packet(Some(&packet)).unwrap();
                        drain(decoder.as_mut(), &mut pcm);
                    }
                    Err(Error::Eof) => break,
                    Err(e) => panic!("demux error: {e}"),
                }
            }
            decoder.send_packet(None).unwrap();
            drain(decoder.as_mut(), &mut pcm);
        }
        None => {
            let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
            let mut decoder = DecoderBuilder::new(ctx.streams[0].codec_params.clone())
                .open()
                .unwrap();
            loop {
                match ctx.read_packet() {
                    Ok(packet) => {
                        decoder.send_packet(Some(&packet)).unwrap();
                        drain(decoder.as_mut(), &mut pcm);
                    }
                    Err(Error::Eof) => break,
                    Err(e) => panic!("demux error: {e}"),
                }
            }
            decoder.send_packet(None).unwrap();
            drain(decoder.as_mut(), &mut pcm);
        }
    }
    pcm
}

fn ffmpeg_decode_f32(ffmpeg: &str, path: &Path) -> Vec<u8> {
    let output = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(output.status.success(), "ffmpeg decode failed");
    output.stdout
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Offset that minimizes the squared error over the first available window.
fn alignment_offset(reference: &[f32], test: &[f32]) -> usize {
    const MAX_DELAY: usize = 3000;
    const WINDOW: usize = 2000;
    let mut best = (f64::INFINITY, 0);
    for offset in 0..=MAX_DELAY {
        if offset + WINDOW > test.len() {
            break;
        }
        let n = WINDOW.min(reference.len());
        let mut err = 0.0f64;
        for i in 0..n {
            let d = reference[i] as f64 - test[offset + i] as f64;
            err += d * d;
        }
        if err < best.0 {
            best = (err, offset);
        }
    }
    best.1
}

fn snr(reference: &[f32], test: &[f32]) -> f64 {
    let n = reference.len();
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let t = test[i] as f64;
        signal += r * r;
        noise += (r - t) * (r - t);
    }
    if noise == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (signal / noise).log10()
    }
}

fn aligned_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_ne_bytes()).collect()
}

#[test]
fn decode_parity_with_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("SKIP: ffmpeg not available");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-mp3-decode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("decode.mp3");
    let output = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=1",
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
        ])
        .arg(&path)
        .output()
        .expect("run ffmpeg");
    assert!(output.status.success(), "ffmpeg encode failed");

    let ours = decode(&path, None);
    let reference = ffmpeg_decode_f32(&ffmpeg, &path);
    assert!(!ours.is_empty(), "no decoded PCM");

    let ours_md5 = md5_hex(&ours);
    let reference_md5 = md5_hex(&reference);
    eprintln!("decoded MD5: oxmpeg={ours_md5} ffmpeg={reference_md5}");

    let (ours_f, reference_f) = (samples(&ours), samples(&reference));
    let offset = alignment_offset(&reference_f, &ours_f);
    eprintln!(
        "samples: oxmpeg={} ffmpeg={} alignment offset={offset}",
        ours_f.len(),
        reference_f.len()
    );
    assert!(
        offset < 3000,
        "decoded streams do not align (offset {offset})"
    );

    let common = reference_f.len().min(ours_f.len() - offset);
    let aligned = &ours_f[offset..offset + common];
    let aligned_md5 = md5_hex(&aligned_bytes(aligned));
    let reference_region_md5 = md5_hex(&aligned_bytes(&reference_f[..common]));
    eprintln!("aligned MD5: oxmpeg={aligned_md5} ffmpeg={reference_region_md5}");
    if aligned_md5 != reference_region_md5 {
        // Different decoder implementations: fall back to measured signal
        // quality on the aligned region.
        let measured = snr(&reference_f[..common], aligned);
        eprintln!("aligned SNR={measured:.1} dB");
        assert!(measured > 100.0, "aligned SNR too low: {measured:.1} dB");
    }

    // Same decoder, same frames: decoding the symphonia demuxer's packets must
    // give bit-identical PCM after the gapless alignment.
    let baseline = decode(&path, Some("mp3_symphonia"));
    let baseline_f = samples(&baseline);
    let baseline_offset = alignment_offset(&baseline_f, &ours_f);
    let baseline_common = baseline_f.len().min(ours_f.len() - baseline_offset);
    let ours_region = &ours_f[baseline_offset..baseline_offset + baseline_common];
    let baseline_region = &baseline_f[..baseline_common];
    eprintln!(
        "symphonia demuxer: samples={} offset={baseline_offset} md5={}",
        baseline_f.len(),
        md5_hex(&aligned_bytes(ours_region))
    );
    assert_eq!(
        md5_hex(&aligned_bytes(ours_region)),
        md5_hex(&aligned_bytes(baseline_region)),
        "aligned PCM differs from the symphonia demuxer baseline"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
