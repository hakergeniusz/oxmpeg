//! FATE-style decode gate for ProRes against FFmpeg.
//!
//! The FATE suite carries no ProRes media, so the sample is generated at test
//! time with the system `ffmpeg` (`prores_ks`). The same file is then decoded
//! by oxmpeg and by FFmpeg, and the reconstructed samples are compared with a
//! PSNR floor. This pins the decoder's reconstruction quality, not the
//! container mapping covered by `fate_format_prores_demux.rs`.
//!
//! The test skips cleanly when `ffmpeg` (or its `prores_ks` encoder) is not
//! installed, and fails when oxmpeg produces a different frame count or a
//! PSNR below the floor.

mod common;

use std::path::Path;
use std::process::Command;

use common::TempDir;
use oxmpeg_codec::registry;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::Frame;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;

// Keep the demuxer and decoder `inventory` registrations linked in.
use oxmpeg_format_mp4 as _;
use oxmpeg_prores_oxideav as _;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 2;

fn has_encoder(ffmpeg: &str, name: &str) -> bool {
    Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|out| {
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .any(|line| line.split_whitespace().nth(1) == Some(name))
        })
        .unwrap_or(false)
}

/// Encode a deterministic two-frame clip with `prores_ks`.
fn generate(ffmpeg: &str, path: &str, profile: &str, pix_fmt: Option<&str>) {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=1",
        "-frames:v",
        "2",
        "-c:v",
        "prores_ks",
        "-profile:v",
        profile,
    ]);
    if let Some(pf) = pix_fmt {
        cmd.args(["-pix_fmt", pf]);
    }
    cmd.arg(path);
    let status = cmd.status().expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to generate {path}");
}

fn decode_oxmpeg(path: &Path) -> Vec<Frame> {
    let mut input = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("opening {}: {e}", path.display()));
    let params = input.streams[0].codec_params.clone();
    assert_eq!(params.codec_id, CodecId::Prores);
    let mut decoder = registry::find_decoder(CodecId::Prores)
        .expect("ProRes decoder not registered")
        .create(params)
        .expect("create ProRes decoder");

    let mut frames = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                if decoder.send_packet(Some(&pkt)).is_ok() {
                    while let Ok(frame) = decoder.receive_frame() {
                        frames.push(frame);
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    decoder.send_packet(None).expect("flush ProRes decoder");
    while let Ok(frame) = decoder.receive_frame() {
        frames.push(frame);
    }
    frames
}

/// Raw decoded output from FFmpeg, tightly packed in the requested format.
fn ffmpeg_raw(ffmpeg: &str, path: &Path, pix_fmt: &str) -> Vec<u8> {
    let output = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ])
        .output()
        .expect("run ffmpeg decode");
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// FFmpeg pixel format name and the sample geometry oxmpeg emits for it.
fn ffmpeg_format(pf: PixelFormat) -> Option<(&'static str, PlaneGeom)> {
    let geom = match pf {
        PixelFormat::Yuv422p => PlaneGeom::new(1, 1),
        PixelFormat::Yuv422p10le => PlaneGeom::new(2, 1),
        PixelFormat::Yuv444p10le => PlaneGeom::new(2, 0),
        PixelFormat::Yuv444p12le => PlaneGeom::new(2, 0),
        _ => return None,
    };
    let name = match pf {
        PixelFormat::Yuv422p => "yuv422p",
        PixelFormat::Yuv422p10le => "yuv422p10le",
        PixelFormat::Yuv444p10le => "yuv444p10le",
        PixelFormat::Yuv444p12le => "yuv444p12le",
        _ => unreachable!(),
    };
    Some((name, geom))
}

/// Bytes per sample and chroma subsampling (horizontal only).
struct PlaneGeom {
    bps: usize,
    log2_chroma_w: usize,
}

impl PlaneGeom {
    fn new(bps: usize, log2_chroma_w: usize) -> Self {
        Self { bps, log2_chroma_w }
    }

    fn chroma_w(&self) -> usize {
        (WIDTH as usize) >> self.log2_chroma_w
    }
}

fn sample(bytes: &[u8], index: usize, bps: usize) -> u32 {
    if bps == 2 {
        u32::from(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]))
    } else {
        u32::from(bytes[index])
    }
}

/// Combined PSNR over every plane of every frame, against FFmpeg's decode.
fn psnr(oxmpeg: &[Frame], raw: &[u8], geom: &PlaneGeom, bits: u32) -> f64 {
    let w = WIDTH as usize;
    let h = HEIGHT as usize;
    let cw = geom.chroma_w();
    let plane_dims = [(w, h), (cw, h), (cw, h)];
    let mut raw_offset = 0usize;
    let mut sq_error = 0f64;
    let mut samples = 0usize;

    for frame in oxmpeg {
        let video = frame.video().expect("ProRes frame is video");
        assert_eq!((video.width as usize, video.height as usize), (w, h));
        assert_eq!(video.planes.len(), 3);
        for (pi, (pw, ph)) in plane_dims.iter().enumerate() {
            let plane = &video.planes[pi];
            let data = &plane.buffer.data()[plane.offset..];
            for row in 0..*ph {
                for col in 0..*pw {
                    let stride = plane.linesize / geom.bps;
                    let a = sample(data, row * stride + col, geom.bps);
                    let b = sample(raw, raw_offset + row * pw + col, geom.bps);
                    let d = f64::from(a) - f64::from(b);
                    sq_error += d * d;
                    samples += 1;
                }
            }
            raw_offset += pw * ph;
        }
    }

    assert!(samples > 0, "no samples compared");
    assert_eq!(
        raw_offset * geom.bps,
        raw.len(),
        "FFmpeg output size does not match {frames} frame(s)",
        frames = oxmpeg.len()
    );
    let mse = sq_error / samples as f64;
    if mse == 0.0 {
        // Bit-identical to FFmpeg: better than any floor.
        return f64::INFINITY;
    }
    let peak = f64::from((1u32 << bits) - 1);
    10.0 * (peak * peak / mse).log10()
}

fn run_gate(profile: &str, pix_fmt: Option<&str>, bits: u32, floor_db: f64) {
    if !common::require_interop_ffmpeg("ffmpeg") {
        eprintln!("ffmpeg not found; skipping ProRes decode gate");
        return;
    }
    let ffmpeg = "ffmpeg";
    if !has_encoder(ffmpeg, "prores_ks") {
        eprintln!("ffmpeg has no prores_ks encoder; skipping ProRes decode gate");
        return;
    }

    let tmp = TempDir::new("prores_decode");
    let path = tmp.path("prores.mov");
    generate(ffmpeg, &path, profile, pix_fmt);

    let frames = decode_oxmpeg(Path::new(&path));
    assert_eq!(frames.len(), FRAMES, "oxmpeg decoded frame count");
    let pf = frames[0].video().expect("video frame").format;
    let Some((ffmpeg_pf, geom)) = ffmpeg_format(pf) else {
        panic!("oxmpeg decoded to unsupported pixel format {pf:?}");
    };

    let raw = ffmpeg_raw(ffmpeg, Path::new(&path), ffmpeg_pf);
    let measured = psnr(&frames, &raw, &geom, bits);
    eprintln!(
        "ProRes profile {profile} ({ffmpeg_pf}): PSNR={measured:.2} dB (floor {floor_db:.0} dB)"
    );
    assert!(
        measured >= floor_db,
        "ProRes profile {profile} PSNR {measured:.1} dB below the {floor_db:.0} dB floor"
    );
}

/// 422 HQ (profile 3) at 10-bit.
#[test]
fn prores_422hq_decode_psnr_against_ffmpeg() {
    // Measured 76.45 dB on FFmpeg n9.1; the floor leaves margin for encoder
    // drift between FFmpeg builds while still catching a reconstruction
    // regression (a precision or chroma mix-up drops this by tens of dB).
    run_gate("3", None, 10, 74.0);
}

/// 4444 (profile 4) at 12-bit, the format fixed by PR #168.
#[test]
fn prores_4444_decode_psnr_against_ffmpeg() {
    // Measured 80.59 dB on FFmpeg n9.1 after the 12-bit fix (PR #168).
    run_gate("4", Some("yuv444p10le"), 12, 78.0);
}
