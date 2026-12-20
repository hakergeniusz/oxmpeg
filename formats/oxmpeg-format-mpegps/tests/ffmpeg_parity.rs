//! FFmpeg parity tests for the MPEG-PS demuxer.
//!
//! Program streams are generated with ffmpeg (MPEG-2 video + AC-3 in a DVD
//! VOB, MPEG-1 video + MP2 in an MPEG-1 system stream), demuxed through
//! [`InputContext`], and compared against FFmpeg's own view: the stream list
//! from `ffprobe -show_streams`, and the raw PES packets from
//! `ffprobe -show_packets -fflags +noparse+nofillin` (PTS, DTS, size and byte
//! position per stream). `nofillin` is required by FFmpeg's own docs alongside
//! `noparse`: without it libavformat interpolates missing timestamps
//! (`compute_pkt_fields`), while the demuxer honestly reports NOPTS. A VobSub-style `.sub` (private stream 1 subpictures only) is
//! written by hand and checked the same way, since that is the shape the
//! DVD subtitle support consumes. Tests skip when ffmpeg/ffprobe are not
//! installed.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure the demuxer registration is linked into the test binary.
use oxmpeg_format_mpegps as _;

use oxmpeg_core::error::Error;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::context::InputContext;

/// A unique scratch directory under `TMPDIR`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-mpegps-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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

/// Run ffmpeg; panics with its stderr on failure.
fn run_ffmpeg(ffmpeg: &str, args: &[&str]) {
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-v", "error", "-y"])
        .args(args)
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg {:?} failed: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// One stream in ffprobe/oxmpeg terms.
#[derive(Debug, PartialEq, Eq)]
struct StreamInfo {
    codec_name: String,
    codec_type: String,
}

fn ffprobe_streams(ffprobe: &str, path: &Path) -> Option<Vec<StreamInfo>> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_entries",
            "stream=index,id,codec_name,codec_type",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .ok()?;
    assert!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut streams = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.starts_with("stream|") {
            continue;
        }
        let mut codec_name = String::new();
        let mut codec_type = String::new();
        for field in line.split('|').skip(1) {
            if let Some(v) = field.strip_prefix("codec_name=") {
                codec_name = v.to_string();
            } else if let Some(v) = field.strip_prefix("codec_type=") {
                codec_type = v.to_string();
            }
        }
        streams.push(StreamInfo {
            codec_name,
            codec_type,
        });
    }
    Some(streams)
}

fn oxmpeg_streams(path: &Path) -> Vec<StreamInfo> {
    let ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    ctx.streams
        .iter()
        .map(|s| StreamInfo {
            codec_name: s.codec_params.codec_id.name().to_string(),
            codec_type: s.codec_params.media_type.to_string(),
        })
        .collect()
}

/// One demuxed packet, in ffprobe's field terms.
#[derive(Debug, PartialEq, Eq, Clone)]
struct PacketInfo {
    pts: i64,
    dts: i64,
    size: usize,
    pos: i64,
}

fn parse_ts(v: &str) -> i64 {
    if v == "N/A" {
        NOPTS_VALUE
    } else {
        v.parse().unwrap()
    }
}

fn ffprobe_packets(ffprobe: &str, path: &Path) -> Option<Vec<Vec<PacketInfo>>> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-fflags",
            "+noparse+nofillin",
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .ok()?;
    assert!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut streams: Vec<Vec<PacketInfo>> = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.starts_with("packet|") {
            continue;
        }
        let mut index = 0usize;
        let mut info = PacketInfo {
            pts: NOPTS_VALUE,
            dts: NOPTS_VALUE,
            size: 0,
            pos: NOPTS_VALUE,
        };
        for field in line.split('|').skip(1) {
            let (key, value) = field.split_once('=').unwrap_or((field, ""));
            match key {
                "stream_index" => index = value.parse().unwrap(),
                "pts" => info.pts = parse_ts(value),
                "dts" => info.dts = parse_ts(value),
                "size" => info.size = value.parse().unwrap(),
                "pos" => info.pos = parse_ts(value),
                _ => {}
            }
        }
        while streams.len() <= index {
            streams.push(Vec::new());
        }
        streams[index].push(info);
    }
    Some(streams)
}

fn oxmpeg_packets(path: &Path) -> Vec<Vec<PacketInfo>> {
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut streams: Vec<Vec<PacketInfo>> = vec![Vec::new(); ctx.streams.len()];
    loop {
        match ctx.read_packet() {
            Ok(p) => streams[p.stream_index].push(PacketInfo {
                pts: p.pts,
                dts: p.dts,
                size: p.size(),
                pos: p.pos,
            }),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet on {}: {e}", path.display()),
        }
    }
    streams
}

/// Compare stream lists, ignoring the id (oxmpeg Streams do not expose it).
fn assert_streams_match(ffprobe: &str, path: &Path, expected: &[(&str, &str)]) {
    let streams = ffprobe_streams(ffprobe, path).unwrap();
    let got: Vec<(String, String)> = streams
        .iter()
        .map(|s| (s.codec_name.clone(), s.codec_type.clone()))
        .collect();
    let ours: Vec<(String, String)> = oxmpeg_streams(path)
        .into_iter()
        .map(|s| (s.codec_name, s.codec_type))
        .collect();
    assert_eq!(ours, got, "streams of {}", path.display());
    let expected: Vec<(String, String)> = expected
        .iter()
        .map(|(c, t)| (c.to_string(), t.to_string()))
        .collect();
    assert_eq!(got, expected, "ffprobe streams of {}", path.display());
}

fn assert_packets_match(ffprobe: &str, path: &Path) {
    let expected = ffprobe_packets(ffprobe, path).unwrap();
    let ours = oxmpeg_packets(path);
    assert_eq!(
        ours.len(),
        expected.len(),
        "stream count in packets of {}",
        path.display()
    );
    for (index, (ours, expected)) in ours.iter().zip(&expected).enumerate() {
        assert_eq!(
            ours.len(),
            expected.len(),
            "packet count of stream {index} in {}",
            path.display()
        );
        for (n, (a, b)) in ours.iter().zip(expected).enumerate() {
            assert_eq!(a, b, "packet {n} of stream {index} in {}", path.display());
        }
    }
}

/// An MPEG-2 pack header.
fn pack_mpeg2() -> Vec<u8> {
    vec![
        0, 0, 1, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x43, 0x3b, 0x7b, 0xf8,
    ]
}

/// An MPEG-2 PES packet with an optional PTS.
fn pes(stream_id: u8, pts: Option<i64>, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![0, 0, 1, stream_id];
    let opt: Vec<u8> = match pts {
        Some(ts) => {
            let p = ts as u64;
            vec![
                0x21 | ((((p >> 30) & 0x07) as u8) << 1),
                ((p >> 22) & 0xff) as u8,
                (((p >> 14) & 0xff) as u8) | 1,
                ((p >> 7) & 0xff) as u8,
                (((p & 0x7f) as u8) << 1) | 1,
            ]
        }
        None => Vec::new(),
    };
    let len = 3 + opt.len() + payload.len();
    v.extend_from_slice(&(len as u16).to_be_bytes());
    v.push(0x80);
    v.push(if pts.is_some() { 0x80 } else { 0 });
    v.push(opt.len() as u8);
    v.extend_from_slice(&opt);
    v.extend_from_slice(payload);
    v
}

#[test]
fn dvd_vob_streams_and_packets_match_ffprobe() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("vob");
    let path = scratch.path("av.vob");
    run_ffmpeg(
        &ffmpeg,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=2:size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "mpeg2video",
            "-q:v",
            "5",
            "-c:a",
            "ac3",
            "-b:a",
            "192k",
            "-f",
            "vob",
            path.to_str().unwrap(),
        ],
    );
    assert_streams_match(
        &ffprobe,
        &path,
        &[("mpeg2video", "video"), ("ac3", "audio")],
    );
    assert_packets_match(&ffprobe, &path);
}

#[test]
fn mpeg1_system_stream_matches_ffprobe() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("mpeg1");
    let path = scratch.path("mpeg1.mpg");
    run_ffmpeg(
        &ffmpeg,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=2:size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "mpeg1video",
            "-q:v",
            "5",
            "-c:a",
            "mp2",
            "-b:a",
            "128k",
            "-f",
            "mpeg",
            path.to_str().unwrap(),
        ],
    );
    assert_streams_match(
        &ffprobe,
        &path,
        &[("mpeg1video", "video"), ("mp2", "audio")],
    );
    assert_packets_match(&ffprobe, &path);
}

#[test]
fn dts_private_stream_matches_ffprobe() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("dts");
    let path = scratch.path("dts.mpg");
    run_ffmpeg(
        &ffmpeg,
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:a",
            "dca",
            "-strict",
            "-2",
            "-f",
            "vob",
            path.to_str().unwrap(),
        ],
    );
    assert_streams_match(&ffprobe, &path, &[("dts", "audio")]);
    assert_packets_match(&ffprobe, &path);
}

#[test]
fn vobsub_sub_file_matches_ffprobe() {
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("skipping: ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("vobsub");
    let path = scratch.path("subs.sub");

    // A VobSub `.sub` is an MPEG-PS of private stream 1 subpicture packets:
    // substream id 0x20 followed by an SPU. The SPU payload need not decode
    // for demuxing parity, but it has a plausible size/control header.
    let mut data = Vec::new();
    for (i, pts) in [18_000i64, 90_000, 180_000].into_iter().enumerate() {
        let spu = [
            0x00,
            0x0c, // SPU size
            0x00,
            0x04, // control sequence offset
            0x00,
            0x00,
            0x00,
            0x00, // date, next
            0x01,
            0x02,
            0x03,
            0x04, // control sequence
            0xff,
            u8::try_from(i).unwrap(),
            0x55,
            0xaa, // pixel data
        ];
        let mut payload = vec![0x20u8];
        payload.extend_from_slice(&spu);
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xbd, Some(pts), &payload));
    }
    std::fs::write(&path, data).unwrap();

    assert_streams_match(&ffprobe, &path, &[("dvd_subtitle", "subtitle")]);
    assert_packets_match(&ffprobe, &path);

    // The demuxer hands out the SPU without the substream id.
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut pts = VecDeque::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => {
                assert_eq!(p.data.data()[..4], [0x00, 0x0c, 0x00, 0x04]);
                pts.push_back(p.pts);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    assert_eq!(pts, VecDeque::from([18_000, 90_000, 180_000]));
}
