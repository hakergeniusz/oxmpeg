//! FFmpeg parity tests for the native MP3 demuxer.
//!
//! MP3 files are generated with ffmpeg (`libmp3lame`), then demuxed through
//! `InputContext` and compared against FFmpeg's own packet view: per-packet
//! size, PTS, duration and Adler-32 from `-f framecrc`, and PTS/size/position
//! from `ffprobe -show_packets`. Tests skip when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure the demuxer registration is linked into the test binary.
use oxmpeg_format_mp3_demux as _;

use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::InputContext;

/// A unique scratch directory under `TMPDIR`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-mp3-demux-{name}-{}-{:?}",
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

fn generate(ffmpeg: &str, out: &Path, extra: &[&str]) {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1",
    ]);
    cmd.args(extra);
    cmd.arg(out);
    let output = cmd.output().expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed for {}: {}",
        out.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[derive(Debug, PartialEq, Eq)]
struct PacketInfo {
    pts: i64,
    duration: i64,
    size: usize,
    crc: u32,
    pos: i64,
}

fn oxmpeg_packets(path: &Path) -> (Vec<PacketInfo>, u32, u32) {
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let stream = &ctx.streams[0];
    assert_eq!(stream.codec_params.media_type, MediaType::Audio);
    let sample_rate = stream.codec_params.sample_rate;
    let channels = stream.codec_params.channel_layout.nb_channels as u32;
    let mut packets = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => {
                let mut hasher = adler2::Adler32::from_checksum(0);
                hasher.write_slice(p.data.data());
                packets.push(PacketInfo {
                    pts: p.pts,
                    duration: p.duration,
                    size: p.size(),
                    crc: hasher.checksum(),
                    pos: p.pos,
                });
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet on {}: {e}", path.display()),
        }
    }
    (packets, sample_rate, channels)
}

fn ffprobe_packets(ffprobe: &str, path: &Path) -> Vec<PacketInfo> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=pts,duration,size,pos",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed on {}",
        path.display()
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| {
            let mut info = PacketInfo {
                pts: 0,
                duration: 0,
                size: 0,
                crc: 0,
                pos: 0,
            };
            for field in line.split('|') {
                let Some((key, value)) = field.split_once('=') else {
                    continue;
                };
                match key {
                    "pts" => info.pts = value.parse().unwrap(),
                    "duration" => info.duration = value.parse().unwrap(),
                    "size" => info.size = value.parse().unwrap(),
                    "pos" => info.pos = value.parse().unwrap(),
                    _ => {}
                }
            }
            info
        })
        .collect()
}

fn ffmpeg_framecrc(ffmpeg: &str, path: &Path) -> Vec<PacketInfo> {
    let output = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-c", "copy", "-f", "framecrc", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg framecrc failed on {}",
        path.display()
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            PacketInfo {
                pts: fields[2].parse().unwrap(),
                duration: fields[3].parse().unwrap(),
                size: fields[4].parse().unwrap(),
                crc: u32::from_str_radix(fields[5].trim_start_matches("0x"), 16).unwrap(),
                pos: -1,
            }
        })
        .collect()
}

fn ffprobe_stream(ffprobe: &str, path: &Path) -> (u32, u32, Rational) {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,time_base",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed on {}",
        path.display()
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let mut sample_rate = 0;
    let mut channels = 0;
    let mut time_base = Rational::new(0, 1);
    for field in text.trim().split('|') {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        match key {
            "sample_rate" => sample_rate = value.parse().unwrap(),
            "channels" => channels = value.parse().unwrap(),
            "time_base" => {
                let (num, den) = value.split_once('/').unwrap();
                time_base = Rational::new(num.parse().unwrap(), den.parse().unwrap());
            }
            _ => {}
        }
    }
    (sample_rate, channels, time_base)
}

#[test]
fn demux_parity_with_ffmpeg() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        return;
    };
    let scratch = Scratch::new("parity");
    let variants: &[(&str, &[&str])] = &[
        ("plain.mp3", &["-c:a", "libmp3lame", "-b:a", "128k"]),
        (
            "id3v2.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-metadata",
                "title=Title",
                "-metadata",
                "artist=Artist",
                "-id3v2_version",
                "4",
                "-write_id3v1",
                "0",
            ],
        ),
        (
            "id3v1.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-id3v2_version",
                "0",
                "-write_id3v1",
                "1",
            ],
        ),
        (
            "both.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-metadata",
                "album=Album",
                "-id3v2_version",
                "4",
                "-write_id3v1",
                "1",
            ],
        ),
        ("vbr.mp3", &["-c:a", "libmp3lame", "-q:a", "4"]),
        (
            "stereo48.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-ar",
                "48000",
            ],
        ),
        (
            "mpeg2.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                "-ac",
                "1",
                "-ar",
                "22050",
            ],
        ),
    ];
    for (name, extra) in variants {
        let path = scratch.path(name);
        generate(&ffmpeg, &path, extra);

        let (ours, sample_rate, channels) = oxmpeg_packets(&path);
        let probed = ffprobe_packets(&ffprobe, &path);
        let framecrc = ffmpeg_framecrc(&ffmpeg, &path);

        assert_eq!(
            ours.len(),
            probed.len(),
            "{name}: packet count (oxmpeg {} vs ffprobe {})",
            ours.len(),
            probed.len()
        );
        assert_eq!(ours.len(), framecrc.len(), "{name}: framecrc packet count");

        for (i, ((ours, probed), framecrc)) in ours.iter().zip(&probed).zip(&framecrc).enumerate() {
            assert_eq!(ours.size, probed.size, "{name}: packet {i} size");
            assert_eq!(ours.pts, probed.pts, "{name}: packet {i} pts");
            assert_eq!(
                ours.duration, probed.duration,
                "{name}: packet {i} duration"
            );
            assert_eq!(ours.pos, probed.pos, "{name}: packet {i} pos");
            assert_eq!(ours.size, framecrc.size, "{name}: packet {i} framecrc size");
            assert_eq!(ours.crc, framecrc.crc, "{name}: packet {i} framecrc crc");
        }

        // The ffmpeg CLI shifts packet timestamps by the encoder delay when it
        // muxes; the shift is the same for every packet.
        let shift = probed[0].pts - framecrc[0].pts;
        for (i, (probed, framecrc)) in probed.iter().zip(&framecrc).enumerate() {
            assert_eq!(
                probed.pts - framecrc.pts,
                shift,
                "{name}: packet {i} gapless shift"
            );
        }

        let (reference_rate, reference_channels, time_base) = ffprobe_stream(&ffprobe, &path);
        assert_eq!(sample_rate, reference_rate, "{name}: sample rate");
        assert_eq!(channels, reference_channels, "{name}: channels");
        assert_eq!(time_base, Rational::new(1, 14_112_000), "{name}: time base");
    }
}
