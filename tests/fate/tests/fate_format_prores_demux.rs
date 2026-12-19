//! Conformance tests for ProRes container mapping.
//!
//! ProRes travels in QuickTime-style sample entries: MOV/MP4 store it in the
//! stsd fourcc (apch/apcn/...), AVI in the BITMAPINFOHEADER compression tag.
//! Both demuxers must expose `CodecId::Prores` with the right chroma hint and
//! extract packets identical to FFmpeg's.

mod common;

use oxmpeg_format_avi_demux as _;
use oxmpeg_format_mp4 as _;

use std::path::Path;
use std::process::Command;

use adler2::Adler32;
use common::TempDir;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;

/// FFmpeg's `av_adler32_update(0, ...)`: s1 = s2 = 0, not RFC 1950's s1 = 1.
fn adler32(data: &[u8]) -> u32 {
    let mut hasher = Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

struct Pkt {
    size: usize,
    crc: u32,
}

fn oxmpeg_packets(path: &Path) -> Vec<Pkt> {
    let mut input = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("opening {}: {e}", path.display()));
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(Pkt {
                size: p.data.size(),
                crc: adler32(p.data.data()),
            }),
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    packets
}

fn ffmpeg_packets(path: &Path) -> Vec<Pkt> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-bitexact",
            "-i",
            path.to_str().unwrap(),
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            Pkt {
                size: f[4].parse().unwrap(),
                crc: u32::from_str_radix(f[5].trim_start_matches("0x"), 16).unwrap(),
            }
        })
        .collect()
}

fn find_program(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

/// Encode a short ProRes clip: profile 3 (422 HQ) into `container`, or
/// profile 4 (4444) when `profile444` is set.
fn generate(ffmpeg: &str, container: &str, path: &str, profile444: bool) {
    let (profile, pix_fmt) = if profile444 {
        ("4", "yuv444p10le")
    } else {
        ("3", "yuv422p10le")
    };
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25",
            "-frames:v",
            "5",
            "-c:v",
            "prores_ks",
            "-profile:v",
            profile,
            "-pix_fmt",
            pix_fmt,
            "-f",
            container,
            path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to generate {path}");
}

fn check_prores(path: &Path, pixel_format: PixelFormat) {
    let input = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("opening {}: {e}", path.display()));
    assert_eq!(input.nb_streams(), 1);
    {
        let stream = input.stream(0).unwrap();
        assert_eq!(stream.codec_params.codec_id, CodecId::Prores);
        assert_eq!(stream.codec_params.media_type, MediaType::Video);
        assert_eq!(stream.codec_params.width, 320);
        assert_eq!(stream.codec_params.height, 240);
        assert_eq!(stream.codec_params.pixel_format, pixel_format);
    }

    // Packet extraction must match FFmpeg bit for bit.
    let ours = oxmpeg_packets(path);
    let theirs = ffmpeg_packets(path);
    assert_eq!(ours.len(), 5, "packet count for {}", path.display());
    assert_eq!(ours.len(), theirs.len());
    for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
        assert_eq!(a.size, b.size, "packet {i} size for {}", path.display());
        assert_eq!(a.crc, b.crc, "packet {i} CRC for {}", path.display());
    }
}

#[test]
fn prores_mov_and_avi_demux_like_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping prores_mov_and_avi_demux_like_ffmpeg");
        return;
    };
    let tmp = TempDir::new("prores_demux");

    let mov = tmp.path("prores.mov");
    generate(&ffmpeg, "mov", &mov, false);
    check_prores(Path::new(&mov), PixelFormat::Yuv422p10le);

    let avi = tmp.path("prores.avi");
    generate(&ffmpeg, "avi", &avi, false);
    check_prores(Path::new(&avi), PixelFormat::Yuv422p10le);

    // 4444 decodes at 12-bit precision like FFmpeg; the fourcc carries both
    // the chroma family and the precision.
    let mov444 = tmp.path("prores4444.mov");
    generate(&ffmpeg, "mov", &mov444, true);
    check_prores(Path::new(&mov444), PixelFormat::Yuv444p12le);
}
