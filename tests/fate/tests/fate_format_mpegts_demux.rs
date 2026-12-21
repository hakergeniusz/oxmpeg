//! Conformance tests for `oxmpeg-format-mpegts-demux`.
//!
//! Covers registration/probe, low-level demuxing, bitexact framecrc comparison
//! against FFmpeg for H264 FATE MPEG-TS samples, and bitexact MD5 comparison
//! of the demuxed elementary-stream payloads for audio samples. Samples are
//! read-only from `$FATE_SUITE`; tests skip cleanly when the suite or
//! `ffmpeg` is unavailable.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

// Link the demuxer and codec registrations into this test binary.
use oxmpeg_codec_h264 as _;
use oxmpeg_format_mpegts_demux as _;

use md5::{Digest, Md5};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{ProbeData, SeekFlags};
use oxmpeg_format::registry::{find_demuxer_by_name, probe};

fn fate_path(rel: &str) -> Option<PathBuf> {
    let suite = std::env::var("FATE_SUITE").ok()?;
    let path = Path::new(&suite).join(rel);
    path.exists().then_some(path)
}

fn framecrc_bin() -> String {
    env!("CARGO_BIN_EXE_oxmpeg-framecrc").to_string()
}

/// Run `oxmpeg-framecrc` and return `(stdout, stderr)`.
fn oxmpeg_framecrc(path: &Path) -> Option<(String, String)> {
    let output = Command::new(framecrc_bin()).arg(path).output().ok()?;
    Some((
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    ))
}

/// Run FFmpeg's framecrc, optionally in stream-copy mode.
fn ffmpeg_framecrc(path: &Path, copy: bool) -> Option<String> {
    let mut args: Vec<&str> = vec!["-hide_banner", "-v", "error", "-bitexact", "-i"];
    args.push(path.to_str()?);
    if copy {
        args.extend_from_slice(&["-c", "copy"]);
    }
    args.extend_from_slice(&["-f", "framecrc", "-"]);
    let output = Command::new("ffmpeg").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Run FFmpeg's framecrc in stream-copy mode after an input seek (`-ss`).
/// Timestamps in the output are shifted by the seek target, but packet sizes
/// and checksums are those of the original stream.
fn ffmpeg_framecrc_ss(path: &Path, seconds: f64) -> Option<String> {
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-bitexact",
            "-ss",
            &seconds.to_string(),
        ])
        .arg("-i")
        .arg(path)
        .args(["-c", "copy", "-f", "framecrc", "-"])
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Generate a 20 s MPEG-2 video TS with ffmpeg for the seek tests.
fn generate_seek_fixture() -> Option<PathBuf> {
    let dir = std::env::temp_dir().join(format!("oxmpeg-ts-seek-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("seek.ts");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=20:size=320x240:rate=25",
            "-c:v",
            "mpeg2video",
            "-g",
            "12",
            "-q:v",
            "5",
        ])
        .arg(&path)
        .status()
        .ok()?;
    status.success().then_some(path)
}

/// FFmpeg's `-f md5` muxer hashes the concatenation of all packet payloads.
fn ffmpeg_payload_md5(path: &Path, stream: Option<usize>) -> Option<String> {
    let mut args: Vec<String> = vec![
        "-hide_banner".into(),
        "-v".into(),
        "error".into(),
        "-bitexact".into(),
        "-i".into(),
        path.to_str()?.to_string(),
    ];
    if let Some(index) = stream {
        args.push("-map".into());
        args.push(format!("0:{index}"));
    }
    args.extend(
        ["-c", "copy", "-f", "md5", "-"]
            .iter()
            .map(|s| (*s).to_string()),
    );
    let output = Command::new("ffmpeg").args(args).output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        return None;
    }
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("MD5=").map(str::to_string))
}

/// Demux all packets of a stream and MD5 their concatenated payloads.
fn oxmpeg_payload_md5(path: &Path, stream_index: usize) -> (String, usize, u64) {
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut hasher = Md5::new();
    let mut packets = 0usize;
    let mut bytes = 0u64;
    while let Ok(pkt) = ctx.read_packet() {
        if pkt.stream_index != stream_index {
            continue;
        }
        hasher.update(pkt.data.data());
        packets += 1;
        bytes += pkt.data.data().len() as u64;
    }
    (format!("{:x}", hasher.finalize()), packets, bytes)
}

/// FFmpeg's non-standard Adler-32 init (`s1 = s2 = 0`), as used by framecrc.
fn framecrc_adler32(data: &[u8]) -> u32 {
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

/// Parse FFmpeg framecrc lines into `(stream, size, checksum)` tuples.
fn parse_framecrc(output: &str) -> Vec<(String, String, String)> {
    output
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 6 {
                return None;
            }
            Some((
                fields[0].to_string(),
                fields[4].to_string(),
                fields[5].to_string(),
            ))
        })
        .collect()
}

/// Compare the payload size and checksum of every decoded frame. Timestamps
/// are rescaled differently by FFmpeg's parsers (e.g. H264 90k -> 1/15), so
/// the comparison focuses on the actual frame bytes, which is what bitexact
/// demuxing + decoding must reproduce.
fn compare_framecrc(oxmpeg: &str, ffmpeg: &str, label: &str) {
    let w = parse_framecrc(oxmpeg);
    let f = parse_framecrc(ffmpeg);
    assert!(!w.is_empty(), "{label}: oxmpeg produced no framecrc lines");
    assert!(!f.is_empty(), "{label}: ffmpeg produced no framecrc lines");
    assert_eq!(
        w.len(),
        f.len(),
        "{label}: frame count differs (oxmpeg={}, ffmpeg={})",
        w.len(),
        f.len(),
    );
    for (i, (wline, fline)) in w.iter().zip(f.iter()).enumerate() {
        assert_eq!(
            wline, fline,
            "{label}: frame {i} data mismatch (oxmpeg={wline:?}, ffmpeg={fline:?})"
        );
    }
}

#[test]
fn demuxer_is_registered() {
    let factory = find_demuxer_by_name("mpegts").expect("mpegts demuxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "mpegts");
    assert_eq!(desc.long_name, "MPEG-TS (MPEG-2 Transport Stream)");
    assert_eq!(desc.extensions, "ts,m2ts,mts");
    assert_eq!(desc.mime_types, "video/mp2t");
    assert!(factory.create().is_ok());
}

#[test]
fn probe_prefers_mpegts() {
    // Twelve aligned 188-byte packets with sync bytes and non-zero
    // adaptation-field control are a definite MPEG-TS signature.
    let mut data = vec![0u8; 188 * 12];
    for i in 0..12 {
        let base = i * 188;
        data[base] = 0x47;
        data[base + 1] = 0x40; // PUSI, PID 0
        data[base + 3] = 0x10; // payload only
    }
    let probe_data = ProbeData {
        filename: "synthetic.ts",
        buf: &data,
    };
    let factory = probe(&probe_data).expect("mpegts probe must match");
    assert_eq!(factory.descriptor().name, "mpegts");
    assert_eq!(factory.probe(&probe_data), 100);
}

#[test]
fn fate_h264_demux_and_decoded_framecrc() {
    let Some(path) = fate_path("mpegts/h264small.ts") else {
        return;
    };
    let Some((oxmpeg, stderr)) = oxmpeg_framecrc(&path) else {
        panic!("failed to run oxmpeg-framecrc");
    };
    let Some(ffmpeg) = ffmpeg_framecrc(&path, false) else {
        return; // ffmpeg not installed
    };
    assert!(
        !stderr.contains("Error opening"),
        "demuxer failed to open sample: {stderr}"
    );
    compare_framecrc(&oxmpeg, &ffmpeg, "mpegts/h264small.ts");
}

#[test]
fn fate_h264_stream_metadata() {
    let Some(path) = fate_path("mpegts/h264small.ts") else {
        return;
    };
    let ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ctx.nb_streams(), 1);
    let stream = ctx.stream(0).unwrap();
    assert_eq!(stream.codec_params.codec_id, CodecId::H264);
    assert_eq!(stream.codec_params.media_type, MediaType::Video);
    assert_eq!(stream.time_base, Rational::new(1, 90000));
}

#[test]
fn fate_payload_md5_matches_ffmpeg() {
    // Compare the *exact* elementary-stream bytes emitted by the demuxer:
    // FFmpeg's `-f md5` muxer hashes the concatenation of all packet
    // payloads, which is independent of how a parser later splits them.
    let candidates: &[(&str, usize)] =
        &[("mpegts/h264small.ts", 0), ("aac/latm_stereo_to_51.ts", 0)];
    let mut tested = 0;
    for &(rel, stream) in candidates {
        let Some(path) = fate_path(rel) else {
            continue;
        };
        let Some(ffmpeg_md5) = ffmpeg_payload_md5(&path, Some(stream)) else {
            continue;
        };
        let (oxmpeg_md5, packets, bytes) = oxmpeg_payload_md5(&path, stream);
        assert!(
            packets > 0,
            "{rel}: demuxer produced no packets for stream {stream}"
        );
        assert_eq!(
            oxmpeg_md5, ffmpeg_md5,
            "{rel} stream {stream}: payload MD5 mismatch ({packets} packets, {bytes} bytes)"
        );
        tested += 1;
    }
    oxmpeg_fate::skip_if_no_samples!(tested, "MPEG-TS payload MD5");
}

#[test]
fn fate_packet_boundaries_match_ffmpeg() {
    // At the demuxer level (no parser), every PES packet's size and Adler-32
    // must match FFmpeg's `-c copy -f framecrc` output exactly.
    let Some(path) = fate_path("mpegts/h264small.ts") else {
        return;
    };
    let Some(ffmpeg) = ffmpeg_framecrc(&path, true) else {
        return;
    };
    let expected = parse_framecrc(&ffmpeg);
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut produced = Vec::new();
    while let Ok(pkt) = ctx.read_packet() {
        produced.push((
            pkt.stream_index.to_string(),
            pkt.data.data().len().to_string(),
            format!("0x{:08x}", framecrc_adler32(pkt.data.data())),
        ));
    }
    assert_eq!(
        produced.len(),
        expected.len(),
        "PES packet count differs (oxmpeg={}, ffmpeg={})",
        produced.len(),
        expected.len()
    );
    for (i, (w, f)) in produced.iter().zip(expected.iter()).enumerate() {
        assert_eq!(w, f, "PES packet {i} differs (oxmpeg={w:?}, ffmpeg={f:?})");
    }
}

/// ffprobe's view of one program, parsed from `-show_programs -of compact`.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProbedProgram {
    id: u32,
    pmt_pid: u16,
    pcr_pid: u16,
    /// `codec_name` of every stream in the program, sorted.
    codecs: Vec<String>,
}

/// Run `ffprobe -show_programs` and parse it. Returns `None` only when
/// ffprobe is not installed; if it runs, its output must be understood, so a
/// broken cross-check fails the test instead of silently skipping it.
fn ffprobe_programs(path: &str) -> Option<Vec<ProbedProgram>> {
    if !common::require_interop_ffmpeg("ffprobe") {
        return None;
    }
    let output = Command::new("ffprobe")
        .args(["-v", "quiet", "-show_programs", "-of", "compact"])
        .arg(path)
        .output()
        .ok()?;
    assert!(output.status.success(), "ffprobe failed on {path}");
    let text = String::from_utf8_lossy(&output.stdout);
    let mut programs: Vec<ProbedProgram> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split('|');
        let kind = fields.next().unwrap();
        let kv: Vec<(&str, &str)> = fields.filter_map(|f| f.split_once('=')).collect();
        let get = |key: &str| kv.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
        match kind {
            "program" => programs.push(ProbedProgram {
                id: get("program_id").expect("program_id").parse().unwrap(),
                pmt_pid: get("pmt_pid").expect("pmt_pid").parse().unwrap(),
                pcr_pid: get("pcr_pid").expect("pcr_pid").parse().unwrap(),
                codecs: Vec::new(),
            }),
            "stream" => programs
                .last_mut()
                .expect("stream line before program line")
                .codecs
                .push(normalize_codec(get("codec_name").expect("codec_name"))),
            _ => {}
        }
    }
    for program in &mut programs {
        program.codecs.sort();
    }
    programs.sort();
    Some(programs)
}

/// Normalize a codec name to the identity both sides can agree on. A PMT only
/// signals "MPEG audio" (stream_type 0x03/0x04, which FFmpeg maps to MP3),
/// while ffprobe probes the payload and may report MP2 or MP3, so both
/// collapse to one family name.
fn normalize_codec(name: &str) -> String {
    match name {
        "mp2" | "mp3" => "mpeg-audio".to_string(),
        other => other.to_string(),
    }
}

/// `CodecId` to ffprobe's `codec_name` for the codecs this fixture produces.
fn codec_name(codec_id: CodecId) -> &'static str {
    match codec_id {
        CodecId::Mpeg2video => "mpeg2video",
        CodecId::Mp2 | CodecId::Mp3 => "mpeg-audio",
        _ => "?",
    }
}

/// A real ffmpeg-muxed TS (MPEG-2 video + MP2 audio) demuxed by us and probed
/// by ffprobe: program numbers, PMT/PCR PIDs and stream codecs must agree.
#[test]
fn ffmpeg_generated_ts_matches_ffprobe() {
    if !common::require_interop_ffmpeg("ffmpeg") {
        return;
    }
    let tmp = common::TempDir::new("mpegts_ffprobe");
    let path = tmp.path("generated.ts");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=2:size=64x64:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "mpeg2video",
            "-c:a",
            "mp2",
            "-f",
            "mpegts",
        ])
        .arg(&path)
        .status();
    let Ok(status) = status else {
        return;
    };
    if !status.success() {
        eprintln!("SKIP: ffmpeg could not generate the TS fixture");
        return;
    }
    let Some(probed) = ffprobe_programs(&path) else {
        return;
    };
    assert!(!probed.is_empty(), "ffprobe reported no programs");

    let input = InputContext::open(&path).unwrap();
    let mut ours: Vec<ProbedProgram> = input
        .programs
        .iter()
        .map(|p| ProbedProgram {
            id: p.id,
            pmt_pid: p.pmt_pid,
            pcr_pid: p.pcr_pid,
            codecs: {
                let mut codecs: Vec<String> = p
                    .stream_indices
                    .iter()
                    .map(|&i| codec_name(input.streams[i].codec_params.codec_id).to_string())
                    .collect();
                codecs.sort();
                codecs
            },
        })
        .collect();
    ours.sort();
    assert_eq!(ours, probed, "demuxed programs must match ffprobe");
}

/// Timestamp seeking on a seekable TS: the PCR-to-byte ratio jumps near the
/// target, then PES timestamps pick the packet. The remainder must be the
/// exact tail of the full demux and cover the same packets as FFmpeg's `-ss`.
#[test]
fn seek_to_timestamp_matches_ffmpeg() {
    let Some(path) = generate_seek_fixture() else {
        eprintln!("Skipping: ffmpeg not available");
        return;
    };

    // Baseline: every packet in file order with its payload checksum.
    let mut baseline: Vec<(i64, usize, u32)> = Vec::new();
    {
        let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
        while let Ok(pkt) = ctx.read_packet() {
            baseline.push((
                pkt.pts,
                pkt.data.data().len(),
                framecrc_adler32(pkt.data.data()),
            ));
        }
    }
    assert!(
        baseline.len() > 100,
        "fixture demuxed only {} packets",
        baseline.len()
    );

    // Seek to 10 s (the 90 kHz MPEG-TS time base) and collect the remainder.
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    ctx.seek(0, 900_000, SeekFlags::empty()).unwrap();
    let mut remainder: Vec<(i64, usize, u32)> = Vec::new();
    while let Ok(pkt) = ctx.read_packet() {
        remainder.push((
            pkt.pts,
            pkt.data.data().len(),
            framecrc_adler32(pkt.data.data()),
        ));
    }
    assert!(!remainder.is_empty(), "no packets after seek");

    // The first packet is at the target, within half a second.
    let first_pts = remainder[0].0;
    assert!(
        (first_pts - 900_000).abs() <= 45_000,
        "first packet PTS {first_pts} is not within 0.5 s of 900000"
    );

    // The remainder is exactly the baseline tail: parser state was reset and
    // no packet was skipped or duplicated.
    let idx = baseline
        .iter()
        .position(|b| *b == remainder[0])
        .expect("first packet after seek is missing from the full demux");
    assert_eq!(
        &remainder[..],
        &baseline[idx..],
        "seek remainder is not the full-demux tail"
    );

    // FFmpeg's -ss 10 demux (stream copy) covers the same tail: its packet
    // checksums form a baseline suffix, so it must start no earlier than our
    // landing (we never skip a packet FFmpeg would emit). FFmpeg's own seek
    // overshoots here: it starts at a later keyframe, 1.5 s past the target.
    let Some(ffmpeg) = ffmpeg_framecrc_ss(&path, 10.0) else {
        return;
    };
    let ffmpeg: Vec<(usize, u32)> = parse_framecrc(&ffmpeg)
        .into_iter()
        .map(|(_, size, crc)| {
            (
                size.parse().unwrap(),
                u32::from_str_radix(crc.trim_start_matches("0x"), 16).unwrap(),
            )
        })
        .collect();
    assert!(!ffmpeg.is_empty(), "ffmpeg -ss produced no packets");
    let start = (0..baseline.len())
        .find(|&j| {
            j + ffmpeg.len() <= baseline.len()
                && ffmpeg
                    .iter()
                    .enumerate()
                    .all(|(k, &(size, crc))| baseline[j + k].1 == size && baseline[j + k].2 == crc)
        })
        .expect("ffmpeg -ss output does not match the baseline packet list");
    assert!(
        idx <= start,
        "we start at baseline[{idx}], after ffmpeg -ss at baseline[{start}]"
    );
    assert_eq!(
        start + ffmpeg.len(),
        baseline.len(),
        "ffmpeg -ss output is not the file tail"
    );

    // Decoded frames: our full decode is bit-exact with FFmpeg's, so after a
    // seek FFmpeg's `-ss 10` frame output must be a suffix of ours. A gap would
    // mean the landing skipped frames FFmpeg keeps (e.g. a broken reference
    // chain right after the seek point).
    let ours = Command::new(framecrc_bin())
        .arg(&path)
        .args(["--seek", "900000"])
        .output()
        .unwrap();
    assert!(ours.status.success(), "oxmpeg-framecrc --seek failed");
    let ffmpeg = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-bitexact",
            "-ss",
            "10",
            "-i",
        ])
        .arg(&path)
        .args(["-f", "framecrc", "-"])
        .output()
        .unwrap();
    assert!(ffmpeg.status.success(), "ffmpeg -ss decode failed");
    let frames = |out: &[u8]| -> Vec<(String, String)> {
        parse_framecrc(&String::from_utf8_lossy(out))
            .into_iter()
            .map(|(_, size, crc)| (size, crc))
            .collect()
    };
    let ours = frames(&ours.stdout);
    let ffmpeg = frames(&ffmpeg.stdout);
    assert!(!ours.is_empty() && !ffmpeg.is_empty());
    assert!(
        ours.len() >= ffmpeg.len() && ours[ours.len() - ffmpeg.len()..] == ffmpeg[..],
        "decoded frames after seek ({} frames) do not end with FFmpeg's -ss output ({} frames)",
        ours.len(),
        ffmpeg.len()
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn eof_is_reported_after_last_packet() {
    let Some(path) = fate_path("mpegts/h264small.ts") else {
        return;
    };
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut packets = 0;
    while let Ok(pkt) = ctx.read_packet() {
        assert_eq!(pkt.stream_index, 0);
        packets += 1;
        assert!(packets < 100_000, "runaway demuxer");
    }
    assert!(packets > 10, "expected several demuxed PES packets");
    assert_eq!(ctx.read_packet().err(), Some(Error::Eof));
}

/// The MPEG-TS header only names the codec; find_stream_info() fills the
/// geometry from the H.264 SPS carried in the packets.
#[test]
fn fate_find_stream_info_fills_mpegts_geometry() {
    let Some(path) = fate_path("mpegts/h264small.ts") else {
        return;
    };
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        ctx.stream(0).unwrap().codec_params.width,
        0,
        "MPEG-TS header must not carry the geometry"
    );
    assert!(ctx.needs_stream_info());
    ctx.find_stream_info().unwrap();
    let cp = &ctx.stream(0).unwrap().codec_params;
    assert_eq!(cp.codec_id, CodecId::H264);
    assert!(
        cp.width > 0 && cp.height > 0,
        "SPS geometry must be discovered from the packets"
    );
}
