//! FFmpeg parity tests for the WAV ADPCM demuxer and decoders.
//!
//! Every sample is generated with FFmpeg from a deterministic synthetic WAV
//! (`-c:a adpcm_ima_wav` / `-c:a adpcm_ms`). For each case:
//! 1. the native WAV demuxer wins probe selection,
//! 2. demuxed packets match `ffmpeg -c copy -f framecrc` (pts, duration, size
//!    and Adler-32),
//! 3. decoded PCM is byte-for-byte identical to FFmpeg's ADPCM decoder,
//! 4. the per-frame framecrc of the decoded PCM matches FFmpeg.
//!
//! The test is skipped when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_codec::decoder::{Decoder, DecoderBuilder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::ProbeData;
use oxmpeg_format::registry::probe;

// Ensure the WAV demuxer and ADPCM decoder registrations are linked into this
// test binary.
use oxmpeg_codec_adpcm as _;
use oxmpeg_format_wav as _;

/// `(pts, duration, size, adler32)` of one packet or decoded frame.
type Frame = (i64, i64, usize, u32);

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-wav-adpcm-parity");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn run_ffmpeg(args: &[&str]) -> bool {
    let output = match Command::new("ffmpeg")
        .arg("-v")
        .arg("error")
        .arg("-y")
        .args(args)
        .output()
    {
        Ok(output) => output,
        Err(_) => return false,
    };
    if !output.status.success() {
        eprintln!(
            "ffmpeg {:?} failed:\n{}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.status.success()
}

/// Write a deterministic little-endian 16-bit PCM WAV.
fn write_wav(path: &Path, sample_rate: u32, channels: u16, nb_samples: usize) {
    let mut data = Vec::with_capacity(nb_samples * usize::from(channels) * 2);
    let mut seed: u32 = 0x1234_5678;
    for i in 0..nb_samples {
        for ch in 0..usize::from(channels) {
            // Tonal component plus a deterministic pseudo-random floor.
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((seed >> 16) as i16 as i32) / 4;
            let tone = ((i + ch * 37) as i32).wrapping_mul(200 + ch as i32 * 50) & 0x3FF;
            let v = noise.wrapping_add(tone).wrapping_sub(512) as i16;
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// FFmpeg's non-standard Adler-32: `av_adler32_update(0, ...)` starts with
/// s1 = s2 = 0, not the RFC 1950 initial value of s1 = 1.
fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 0;
    let mut s2: u32 = 0;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn parse_ts(s: &str) -> Option<i64> {
    let s = s.trim();
    if s == "-" {
        Some(i64::MIN)
    } else {
        s.parse().ok()
    }
}

/// Per-frame records from FFmpeg's framecrc muxer with extra arguments.
fn ffmpeg_framecrc(path: &Path, extra: &[&str]) -> Option<Vec<Frame>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(extra)
        .args(["-f", "framecrc", "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg framecrc failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    let mut frames = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 6 {
            continue;
        }
        frames.push((
            parse_ts(f[2])?,
            parse_ts(f[3])?,
            f[4].parse().ok()?,
            u32::from_str_radix(f[5].trim_start_matches("0x"), 16).ok()?,
        ));
    }
    Some(frames)
}

/// Demux a file with oxmpeg, one record per packet.
fn oxmpeg_demux_frames(path: &Path) -> Vec<Frame> {
    let mut ctx = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut frames = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(pkt) => frames.push((
                pkt.pts,
                pkt.duration,
                pkt.data.size(),
                adler32(pkt.data.data()),
            )),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    frames
}

/// Decode a file with the native ADPCM decoder, one `(pts, pcm)` per frame.
fn oxmpeg_decode_frames(path: &Path, decoder_name: &str) -> Vec<(i64, Vec<u8>)> {
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let stream = &ctx.streams[0];
    let params = stream.codec_params.clone();
    let stream_index = stream.index;
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    assert_eq!(
        decoder.descriptor().name,
        decoder_name,
        "native ADPCM decoder must win registry selection"
    );

    let mut result = Vec::new();
    let drain = |decoder: &mut Box<dyn Decoder>, result: &mut Vec<(i64, Vec<u8>)>| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let audio = frame.audio().expect("ADPCM decoder produced a video frame");
                let mut pcm = Vec::new();
                for plane in &audio.planes {
                    pcm.extend_from_slice(plane.buffer.data());
                }
                result.push((frame.pts, pcm));
            }
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };

    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                if packet.stream_index != stream_index {
                    continue;
                }
                decoder.send_packet(Some(&packet)).unwrap();
                drain(&mut decoder, &mut result);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    decoder.send_packet(None).unwrap();
    drain(&mut decoder, &mut result);
    result
}

/// Decode with FFmpeg into raw PCM of the given sample format.
fn ffmpeg_raw_pcm(path: &Path, raw_format: &str) -> Option<Vec<u8>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", raw_format, "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(output.stdout)
}

/// Compare one ADPCM WAV with FFmpeg on container packets and decoded PCM.
fn compare_sample(label: &str, path: &Path, codec_id: CodecId, decoder_name: &str) {
    // 1. The native demuxer wins probe selection.
    let probe_buf = std::fs::read(path).unwrap();
    let probe_data = ProbeData {
        filename: path.to_str().unwrap(),
        buf: &probe_buf,
    };
    let factory = probe(&probe_data).expect("WAV probe matches");
    assert_eq!(factory.descriptor().name, "wav");

    // Stream parameters come from the fmt chunk (and its ADPCM extradata).
    let ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = &ctx.streams[0].codec_params;
    assert_eq!(params.codec_id, codec_id);
    assert_eq!(
        params.sample_format,
        oxmpeg_core::sample_format::SampleFormat::S16
    );
    assert!(params.sample_rate > 0);
    assert!(params.block_align > 0);
    assert!(params.bits_per_coded_sample > 0);
    drop(ctx);

    // 2. Demuxed packets match FFmpeg's demuxer (pts, duration, size, CRC).
    let ffmpeg_packets =
        ffmpeg_framecrc(path, &["-map", "0:a:0", "-c", "copy"]).expect("ffmpeg packet framecrc");
    let oxmpeg_packets = oxmpeg_demux_frames(path);
    assert_eq!(
        oxmpeg_packets.len(),
        ffmpeg_packets.len(),
        "{label}: packet count differs"
    );
    for (i, (ours, ff)) in oxmpeg_packets.iter().zip(ffmpeg_packets.iter()).enumerate() {
        assert_eq!(ours, ff, "{label}: packet {i} differs");
    }

    // 3. Decoded PCM is byte-identical to FFmpeg's decoder.
    let decoded = oxmpeg_decode_frames(path, decoder_name);
    assert!(!decoded.is_empty(), "{label}: no frames decoded");
    let oxmpeg_pcm: Vec<u8> = decoded
        .iter()
        .flat_map(|(_, pcm)| pcm.iter().copied())
        .collect();
    let ffmpeg_pcm = ffmpeg_raw_pcm(path, "s16le").expect("ffmpeg raw pcm");
    assert_eq!(
        oxmpeg_pcm.len(),
        ffmpeg_pcm.len(),
        "{label}: PCM length differs (oxmpeg={} ffmpeg={})",
        oxmpeg_pcm.len(),
        ffmpeg_pcm.len()
    );
    if let Some(first) = oxmpeg_pcm
        .iter()
        .zip(ffmpeg_pcm.iter())
        .position(|(a, b)| a != b)
    {
        panic!(
            "{label}: PCM NOT bitexact; first difference at byte {first} of {}",
            oxmpeg_pcm.len()
        );
    }

    // 4. Per-frame framecrc of the decoded PCM matches FFmpeg.
    let ffmpeg_frames = ffmpeg_framecrc(path, &["-map", "0:a:0", "-c:a", "pcm_s16le"])
        .expect("ffmpeg decoded framecrc");
    let oxmpeg_frames: Vec<(usize, u32)> = decoded
        .iter()
        .map(|(_, pcm)| (pcm.len(), adler32(pcm)))
        .collect();
    let ffmpeg_frames: Vec<(usize, u32)> = ffmpeg_frames
        .iter()
        .map(|&(_, _, size, crc)| (size, crc))
        .collect();
    assert_eq!(
        oxmpeg_frames, ffmpeg_frames,
        "{label}: decoded framecrc differs"
    );

    eprintln!(
        "PASS: {label} - {} packets, {} frames, {} PCM bytes",
        oxmpeg_packets.len(),
        decoded.len(),
        oxmpeg_pcm.len()
    );
}

#[test]
fn wav_adpcm_demux_decode_matches_ffmpeg() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg unavailable");
        return;
    }
    let dir = tmp_dir();

    // (label, sample rate, channels, sample count)
    let sources: &[(&str, u32, u16, usize)] = &[
        ("mono44", 44100, 1, 44100),
        ("stereo44", 44100, 2, 44100),
        ("mono8k", 8000, 1, 8000),
        ("short", 44100, 2, 100),
        ("odd", 44100, 1, 44101),
    ];
    for &(label, rate, channels, samples) in sources {
        let src = dir.join(format!("{label}.wav"));
        write_wav(&src, rate, channels, samples);

        for (enc, codec_id, decoder_name) in [
            ("adpcm_ima_wav", CodecId::AdpcmImaWav, "adpcm_ima_wav"),
            ("adpcm_ms", CodecId::AdpcmMs, "adpcm_ms"),
        ] {
            let out = dir.join(format!("{label}_{enc}.wav"));
            assert!(
                run_ffmpeg(&[
                    "-i",
                    src.to_str().unwrap(),
                    "-c:a",
                    enc,
                    out.to_str().unwrap()
                ]),
                "ffmpeg could not encode {label} as {enc}"
            );
            compare_sample(&format!("{label} {enc}"), &out, codec_id, decoder_name);
        }
    }
}

/// Hand-built 6-channel MS ADPCM WAV. The fmt block_align is per channel
/// (256), so the demuxer's `block_align *= channels` quirk makes it 1536, and
/// the decoder takes the planar per-channel path.
fn build_ms_6ch_wav() -> Vec<u8> {
    let channels: u16 = 6;
    let sample_rate: u32 = 44100;
    let block_align_field: u16 = 256;
    let samples_per_block: u16 = 500;
    let byte_rate = sample_rate * u32::from(block_align_field) / u32::from(samples_per_block);

    let mut fmt = Vec::new();
    fmt.extend_from_slice(&2u16.to_le_bytes()); // WAVE_FORMAT_ADPCM
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&sample_rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align_field.to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes()); // bits per sample
    fmt.extend_from_slice(&32u16.to_le_bytes()); // cbSize
    fmt.extend_from_slice(&samples_per_block.to_le_bytes());
    fmt.extend_from_slice(&7u16.to_le_bytes()); // wNumCoef
    for i in 0..7i16 {
        fmt.extend_from_slice(&(256 * (i + 1)).to_le_bytes());
        fmt.extend_from_slice(&(-16 * i).to_le_bytes());
    }

    // 256 bytes per channel: 7-byte header + 249 nibble bytes.
    let mut data = Vec::new();
    let mut seed: u32 = 0x9e37_79b9;
    for ch in 0..channels {
        data.push((ch % 7) as u8); // block predictor
        data.extend_from_slice(&(0x40u16 * (ch + 1)).to_le_bytes()); // idelta
        data.extend_from_slice(&(0x100i16.wrapping_mul(ch as i16 + 1)).to_le_bytes()); // sample1
        data.extend_from_slice(&(-0x80i16.wrapping_mul(ch as i16 + 1)).to_le_bytes()); // sample2
        for _ in 0..249 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.push((seed >> 24) as u8);
        }
    }

    let mut body = Vec::new();
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt);
    body.extend_from_slice(b"fact");
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(&500u32.to_le_bytes());
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
    body.extend_from_slice(&data);

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

#[test]
fn wav_ms_adpcm_multichannel_matches_ffmpeg() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg unavailable");
        return;
    }
    let dir = tmp_dir();
    let path = dir.join("ms_6ch.wav");
    std::fs::write(&path, build_ms_6ch_wav()).unwrap();
    compare_sample("ms 6ch", &path, CodecId::AdpcmMs, "adpcm_ms");
}
