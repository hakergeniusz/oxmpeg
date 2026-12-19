//! M3 proof: the partition-tree keyframe decodes identically with three
//! independent AV1 decoders.
//!
//! A non-uniform 128x96 gradient is encoded by the native encoder, then
//! decoded with
//!
//! - our own decoder (`oxmpeg-rav1d`, a rav1d/dav1d port),
//! - the `dav1d` command-line decoder, when installed,
//! - `ffmpeg`, when installed (libdav1d or FFmpeg's native AV1 decoder).
//!
//! All decoders must produce byte-identical 8-bit 4:2:0 planes, and the luma
//! PSNR against the source must be finite. M3 codes DC prediction only (no
//! residual syntax), so the picture is flat grey and the PSNR is finite but
//! low; the residual path is the next milestone. What M3 proves here is that
//! the partition tree, the neighbour contexts and the CDF adaptation across
//! every superblock and block are read back the same way by all decoders.

use std::path::{Path, PathBuf};
use std::process::Command;

use av1_native::Av1Encoder;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec::registry::DecoderFactory as _;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;

/// Packed Y, U and V planes of an 8-bit 4:2:0 picture.
type Planes = (Vec<u8>, Vec<u8>, Vec<u8>);

/// A non-uniform 4:2:0 gradient: each plane ramps in both axes.
fn gradient_frame() -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let (cw, ch) = (WIDTH.div_ceil(2), HEIGHT.div_ceil(2));
    for (index, (pw, ph)) in [(WIDTH, HEIGHT), (cw, ch), (cw, ch)]
        .into_iter()
        .enumerate()
    {
        let mut data = Vec::with_capacity((pw * ph) as usize);
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                data.push(((x * 2 + y * 3 + index * 40) % 256) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: pw as usize,
        });
    }
    frame
}

/// Encode the gradient and return the raw OBU stream.
fn encode_gradient() -> Vec<u8> {
    let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    let mut enc = Av1Encoder::new(&builder).unwrap();
    enc.send_frame(Some(&gradient_frame())).unwrap();
    enc.send_frame(None).unwrap();
    enc.receive_packet().unwrap().data.data().to_vec()
}

/// Tightly packed Y/U/V planes of a 4:2:0 frame.
fn packed420(frame: &Frame) -> Planes {
    let video = frame.video().unwrap();
    let (cw, ch) = (video.width.div_ceil(2), video.height.div_ceil(2));
    let plane = |index: usize, pw: u32, ph: u32| -> Vec<u8> {
        let p = &video.planes[index];
        let data = p.buffer.data();
        let mut out = Vec::with_capacity((pw * ph) as usize);
        for row in 0..ph as usize {
            let start = p.offset + row * p.linesize;
            out.extend_from_slice(&data[start..start + pw as usize]);
        }
        out
    };
    (
        plane(0, video.width, video.height),
        plane(1, cw, ch),
        plane(2, cw, ch),
    )
}

/// Decode the stream with the workspace AV1 decoder.
fn decode_with_ours(stream: &[u8]) -> Planes {
    let factory = oxmpeg_rav1d::Rav1dAv1DecoderFactory;
    let params = CodecParameters::new(CodecId::Av1, MediaType::Video);
    let mut dec = factory.create(params).unwrap();
    let mut packet = Packet::from_slice(stream);
    packet.pts = 0;
    dec.send_packet(Some(&packet)).unwrap();
    dec.send_packet(None).unwrap();
    let frame = dec.receive_frame().unwrap();
    packed420(&frame)
}

/// Wrap the OBU stream in a minimal IVF container.
fn ivf(stream: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DKIF");
    out.extend_from_slice(&0u16.to_le_bytes()); // version
    out.extend_from_slice(&32u16.to_le_bytes()); // header size
    out.extend_from_slice(b"AV01"); // fourcc
    out.extend_from_slice(&(WIDTH as u16).to_le_bytes());
    out.extend_from_slice(&(HEIGHT as u16).to_le_bytes());
    out.extend_from_slice(&30u32.to_le_bytes()); // time base numerator
    out.extend_from_slice(&1u32.to_le_bytes()); // time base denominator
    out.extend_from_slice(&1u32.to_le_bytes()); // frame count
    out.extend_from_slice(&0u32.to_le_bytes()); // unused
    out.extend_from_slice(&(stream.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // timestamp
    out.extend_from_slice(stream);
    out
}

/// Find an executable on `PATH`.
fn tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// Raw 8-bit 4:2:0 planes written by an external decoder.
fn read_yuv420(path: &Path) -> Planes {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    assert_eq!(data.len(), w * h + 2 * cw * ch, "unexpected YUV size");
    let y = data[..w * h].to_vec();
    let u = data[w * h..w * h + cw * ch].to_vec();
    let v = data[w * h + cw * ch..].to_vec();
    (y, u, v)
}

/// Run an external decoder on the IVF file and read back its YUV output.
fn decode_external(cmd: &mut Command, out: &Path, name: &str) -> Planes {
    let result = cmd.output().unwrap_or_else(|e| panic!("run {name}: {e}"));
    assert!(
        result.status.success(),
        "{name} failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    read_yuv420(out)
}

fn tmp_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m3_multi_decoder");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn gradient_128x96_agrees_across_decoders() {
    let stream = encode_gradient();
    let ours = decode_with_ours(&stream);

    let dir = tmp_dir();
    let ivf_path = dir.join("gradient_128x96.ivf");
    std::fs::write(&ivf_path, ivf(&stream)).unwrap();

    let mut decoders: Vec<(&str, Planes)> = vec![("oxmpeg-rav1d", ours)];

    if tool("dav1d").is_some() {
        let out = dir.join("dav1d.yuv");
        let yuv = decode_external(
            Command::new("dav1d")
                .args(["--demuxer", "ivf", "--muxer", "yuv", "-i"])
                .arg(&ivf_path)
                .arg("-o")
                .arg(&out),
            &out,
            "dav1d",
        );
        decoders.push(("dav1d", yuv));
    } else {
        eprintln!("dav1d not installed; skipping that decoder");
    }

    if tool("ffmpeg").is_some() {
        let out = dir.join("ffmpeg.yuv");
        let yuv = decode_external(
            Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i"])
                .arg(&ivf_path)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&out),
            &out,
            "ffmpeg",
        );
        decoders.push(("ffmpeg", yuv));
    } else {
        eprintln!("ffmpeg not installed; skipping that decoder");
    }

    // Every decoder must agree with the first one, plane by plane.
    let (ref_name, reference) = (&decoders[0].0, &decoders[0].1);
    for (name, yuv) in &decoders[1..] {
        for (plane, (a, b)) in [
            (&reference.0, &yuv.0),
            (&reference.1, &yuv.1),
            (&reference.2, &yuv.2),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                a == b,
                "{name} plane {plane} differs from {ref_name} ({} vs {} bytes)",
                a.len(),
                b.len()
            );
        }
    }

    // Finite PSNR against the source. M3 codes no residual, so this only
    // proves the picture is well-defined, not close to the source.
    let source = packed420(&gradient_frame());
    let mse = source
        .0
        .iter()
        .zip(&reference.0)
        .map(|(a, b)| {
            let d = f64::from(*a) - f64::from(*b);
            d * d
        })
        .sum::<f64>()
        / source.0.len() as f64;
    let psnr = 10.0 * (255.0 * 255.0 / mse).log10();
    assert!(psnr.is_finite(), "luma PSNR must be finite, got {psnr}");
    assert!(mse > 0.0, "M3 must not reproduce the gradient exactly");
    eprintln!(
        "128x96 gradient: decoders {:#?} agree; luma PSNR {psnr:.2} dB",
        decoders.iter().map(|(n, _)| *n).collect::<Vec<_>>()
    );
}
