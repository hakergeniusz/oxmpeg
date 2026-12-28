//! Animated WebP encoder gate: a three-frame RGBA animation with explicit
//! durations and a loop count is encoded to VP8X/ANIM/ANMF, then decoded
//! back with oxmpeg's animated decoder (pixel-exact, because every frame is
//! lossless VP8L) and with FFmpeg's WebP animation decoder when `ffmpeg`
//! is available on the machine.

use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_webp::container::{self, AnmfSubChunk};
use oxmpeg_codec_webp::{WebpAnimDecoder, WebpAnimEncoder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 6;
const DURATIONS: [i64; 3] = [100, 150, 80];
const LOOP_COUNT: u16 = 3;

/// Three RGBA frames: a gradient, a semi-transparent patch over it and a
/// checkerboard with fully transparent pixels.
fn source_frames() -> Vec<Vec<[u8; 4]>> {
    let mut frames = Vec::new();
    let gradient: Vec<[u8; 4]> = (0..WIDTH * HEIGHT)
        .map(|i| {
            let (x, y) = (i % WIDTH, i / WIDTH);
            [200, (x * 30) as u8, (y * 40) as u8, 255]
        })
        .collect();
    frames.push(gradient);
    let mut patch = frames[0].clone();
    patch[10] = [128, 250, 10, 10];
    patch[20] = [0, 0, 0, 0];
    frames.push(patch);
    frames.push(
        (0..WIDTH * HEIGHT)
            .map(|i| {
                if i % 3 == 0 {
                    [0, 9, 9, 9]
                } else {
                    [255, i as u8, 255 - i as u8, 7]
                }
            })
            .collect(),
    );
    frames
}

fn rgba_frame(width: u32, height: u32, pixels: &[[u8; 4]]) -> Frame {
    let mut data = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        data.extend_from_slice(px);
    }
    let mut frame = Frame::new_video(width, height, PixelFormat::Rgba);
    if let FrameData::Video(video) = &mut frame.data {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: width as usize * 4,
        });
    }
    frame
}

fn encode_animation() -> Vec<u8> {
    let frames = source_frames();
    let mut builder = EncoderBuilder::new(CodecId::WebpAnim, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Rgba;
    builder.options.set("loop", LOOP_COUNT.to_string());
    let mut encoder = WebpAnimEncoder::new(&builder).expect("webp_anim encoder");
    let mut pts = 0i64;
    for (pixels, duration) in frames.iter().zip(DURATIONS) {
        let mut frame = rgba_frame(WIDTH, HEIGHT, pixels);
        frame.time_base = Rational::new(1, 1000);
        frame.pts = pts;
        frame.duration = duration;
        pts += duration;
        encoder.send_frame(Some(&frame)).unwrap();
        // Frames are consumed eagerly; the animation packet comes at drain.
        assert!(encoder.receive_packet().is_err());
    }
    encoder.send_frame(None).unwrap();
    let packet = encoder.receive_packet().unwrap();
    assert!(encoder.receive_packet().is_err());
    packet.data.data().to_vec()
}

fn decode_animation(file: &[u8]) -> Vec<Frame> {
    let mut decoder =
        WebpAnimDecoder::new(CodecParameters::new(CodecId::WebpAnim, MediaType::Video)).unwrap();
    let mut packet = Packet::from_slice(file);
    packet.pts = 0;
    packet.flags = oxmpeg_core::packet::PacketFlags::KEY;
    decoder.send_packet(Some(&packet)).unwrap();
    let mut frames = Vec::new();
    while let Ok(frame) = decoder.receive_frame() {
        frames.push(frame);
    }
    frames
}

/// Tightly packed ARGB bytes of a decoded frame.
fn argb_bytes(frame: &Frame) -> Vec<u8> {
    let video = frame.video().unwrap();
    assert_eq!(video.format, PixelFormat::Argb);
    let plane = &video.planes[0];
    let row = video.width as usize * 4;
    let mut out = Vec::with_capacity(row * video.height as usize);
    for y in 0..video.height as usize {
        let start = plane.offset + y * plane.linesize;
        out.extend_from_slice(&plane.buffer.data()[start..start + row]);
    }
    out
}

fn rgba_to_argb(pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for [r, g, b, a] in pixels {
        out.extend_from_slice(&[*a, *r, *g, *b]);
    }
    out
}

#[test]
fn three_frame_animation_roundtrips_through_container_and_decoder() {
    let file = encode_animation();
    let parsed = container::parse(&file).expect("parse animated webp");
    assert!(parsed.animated);
    let vp8x = parsed.vp8x.expect("VP8X header");
    assert_eq!((vp8x.width, vp8x.height), (WIDTH, HEIGHT));
    assert!(vp8x.has_animation());
    assert!(vp8x.has_alpha(), "frames have transparent pixels");
    let anim = parsed.anim.expect("ANIM chunk");
    assert_eq!(anim.loop_count, LOOP_COUNT);
    assert_eq!(parsed.frames.len(), 3);
    for (frame, duration) in parsed.frames.iter().zip(DURATIONS) {
        assert_eq!(frame.duration, duration as u32);
        assert_eq!(
            (frame.x, frame.y, frame.width, frame.height),
            (0, 0, WIDTH, HEIGHT)
        );
        // No-blend: every frame overwrites the whole canvas.
        assert_eq!(
            frame.flags & container::ANMF_FLAG_NO_BLEND,
            container::ANMF_FLAG_NO_BLEND
        );
        assert!(matches!(frame.subchunks[0], AnmfSubChunk::Vp8l(_)));
    }

    let decoded = decode_animation(&file);
    assert_eq!(decoded.len(), 3);
    let mut expected_pts = 0;
    for ((frame, source), duration) in decoded.iter().zip(source_frames()).zip(DURATIONS) {
        assert_eq!(frame.pts, expected_pts);
        assert_eq!(frame.duration, duration);
        expected_pts += duration;
        assert_eq!(argb_bytes(frame), rgba_to_argb(&source));
    }
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Two-frame animation on a 4x4 canvas: frame 1 is full-canvas and disposes,
/// frame 2 covers only the bottom-right 2x2. The disposed area must show the
/// ANIM background colour, matching FFmpeg decoded with `-usebgcolor 1`.
#[test]
fn disposed_area_keeps_anim_background() {
    let f1 = hex_bytes(
        "2f03c000007fa0a66d03e62a83cd9f6b31a869db800d5de96250356d1bb0f80a88cef92798a4a9b663b807d8e53f00080220562c78b2e0c982270b3e22fa1f5046f7",
    );
    let f3 = hex_bytes("2f0140000007d0ff88fe0722a2ff01");
    let mut chunks = Vec::new();
    for (flags, rect, payload) in [
        (
            container::ANMF_FLAG_NO_BLEND | container::ANMF_FLAG_DISPOSE,
            [0u32, 0, 4, 4, 100],
            f1.as_slice(),
        ),
        (
            container::ANMF_FLAG_NO_BLEND,
            [2, 2, 2, 2, 100],
            f3.as_slice(),
        ),
    ] {
        let header =
            container::anmf_header(rect[0], rect[1], rect[2], rect[3], rect[4], flags).unwrap();
        let mut anmf = header.to_vec();
        container::push_chunk(&mut anmf, b"VP8L", payload);
        let mut chunk = Vec::new();
        container::push_chunk(&mut chunk, b"ANMF", &anmf);
        chunks.push(chunk);
    }
    // ANIM background in BGRA file order: opaque blue-ish.
    let file = container::write_animated(4, 4, true, [0x30, 0x20, 0x10, 0xFF], 0, &chunks).unwrap();

    let decoded = decode_animation(&file);
    assert_eq!(decoded.len(), 2);
    let second = argb_bytes(&decoded[1]);
    // Uncovered pixels are the background, ARGB FF 10 20 30.
    assert_eq!(&second[0..4], &[0xFF, 0x10, 0x20, 0x30]);
    let covered = (2 * 4 + 2) * 4;
    assert_eq!(&second[covered..covered + 4], &[255, 0, 255, 0]);

    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("Skipping FFmpeg comparison: ffmpeg not available");
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-webp-bg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bg.webp");
    std::fs::write(&path, &file).unwrap();
    // usebgcolor is a webp_anim demuxer option; FFmpeg defaults it to 0.
    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-usebgcolor", "1", "-i"])
        .arg(&path)
        .args([
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        raw.status.success(),
        "ffmpeg rawvideo failed: {}",
        String::from_utf8_lossy(&raw.stderr)
    );
    let frame_bytes = 4 * 4 * 4;
    assert_eq!(raw.stdout.len(), frame_bytes * 2);
    // FFmpeg writes RGBA; convert ours from ARGB for the comparison.
    let mut expected = Vec::with_capacity(second.len());
    for px in second.chunks_exact(4) {
        expected.extend_from_slice(&[px[1], px[2], px[3], px[0]]);
    }
    assert_eq!(
        &raw.stdout[frame_bytes..],
        &expected[..],
        "frame 2 differs from ffmpeg -usebgcolor 1"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// FFmpeg cross-check, skipped when `ffmpeg`/`ffprobe` are not installed.
#[test]
fn ffmpeg_decodes_the_animation_to_the_same_frames() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("Skipping FFmpeg comparison: ffmpeg not available");
        return;
    }
    let file = encode_animation();
    let dir = std::env::temp_dir().join(format!("oxmpeg-webp-anim-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("anim.webp");
    std::fs::write(&path, &file).unwrap();

    // Frame count and per-frame durations, in 1/1000 units.
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time,duration_time",
            "-of",
            "csv=p=0",
        ])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8(probe.stdout).unwrap();
    let times: Vec<(f64, f64)> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut fields = line.split(',');
            (
                fields.next().unwrap().parse().unwrap(),
                fields.next().unwrap_or("0").parse().unwrap(),
            )
        })
        .collect();
    assert_eq!(times.len(), 3, "ffprobe frame list: {text:?}");
    let mut pts = 0.0;
    for ((got_pts, got_duration), duration) in times.iter().zip(DURATIONS) {
        assert!((got_pts - pts).abs() < 0.001, "pts {got_pts} != {pts}");
        assert!(
            (got_duration - duration as f64 / 1000.0).abs() < 0.001,
            "duration {got_duration} != {duration} ms"
        );
        pts += duration as f64 / 1000.0;
    }

    // Pixel content: ask FFmpeg for RGBA and compare with the source.
    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args([
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        raw.status.success(),
        "ffmpeg rawvideo failed: {}",
        String::from_utf8_lossy(&raw.stderr)
    );
    let frame_bytes = (WIDTH * HEIGHT * 4) as usize;
    assert_eq!(raw.stdout.len(), frame_bytes * 3);
    for (index, (got, source)) in raw
        .stdout
        .chunks_exact(frame_bytes)
        .zip(source_frames())
        .enumerate()
    {
        let expected: Vec<u8> = source.iter().flatten().copied().collect();
        assert_eq!(got, expected, "frame {index} pixels differ from source");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}
#[test]
fn small_transparent_animation_framemd5_matches_ffmpeg() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("Skipping framemd5 test: ffmpeg not available");
        return;
    }

    let file = encode_animation();
    let dir = std::env::temp_dir().join(format!("oxmpeg-framemd5-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("anim.webp");
    std::fs::write(&path, &file).unwrap();

    // Get FFmpeg's framecrc output for reference
    let ffmpeg_framecrc = |input: &std::path::Path| -> Vec<(usize, u32)> {
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i", &input.to_string_lossy()])
            .args(["-pix_fmt", "rgba", "-f", "framecrc", "-"])
            .output()
            .expect("ffmpeg framecrc failed");
        assert!(
            out.status.success(),
            "ffmpeg framecrc: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| {
                let fields: Vec<&str> = l.split(',').map(str::trim).collect();
                let size = fields[fields.len() - 2].parse().unwrap();
                let hash =
                    u32::from_str_radix(fields[fields.len() - 1].trim_start_matches("0x"), 16)
                        .unwrap();
                (size, hash)
            })
            .collect()
    };

    let ff_frames = ffmpeg_framecrc(&path);
    // We expect at least 3 frames from ffmpeg for a 3-frame animation
    assert!(
        ff_frames.len() >= 3,
        "ffmpeg reported too few frames: {} frames",
        ff_frames.len()
    );

    // Oxmpeg pipeline: decode frames and compute per-frame hashes
    let mut decoder =
        WebpAnimDecoder::new(CodecParameters::new(CodecId::WebpAnim, MediaType::Video)).unwrap();
    let mut packet = Packet::from_slice(&file);
    packet.pts = 0;
    packet.flags = oxmpeg_core::packet::PacketFlags::KEY;
    decoder.send_packet(Some(&packet)).unwrap();

    let mut ox_frames = Vec::new();
    while let Ok(frame) = decoder.receive_frame() {
        // Convert ARGB bytes to RGBA for hash comparison with FFmpeg's framecrc output
        let argb = argb_bytes(&frame);
        let mut rgba = Vec::with_capacity(argb.len());
        for i in (0..argb.len()).step_by(4) {
            let a = argb[i];
            let r = argb[i + 1];
            let g = argb[i + 2];
            let b = argb[i + 3];
            rgba.push(r);
            rgba.push(g);
            rgba.push(b);
            rgba.push(a);
        }
        ox_frames.push((argb.len(), framecrc_hash(&rgba)));
    }

    // Compare only the frames both decoders produced
    let n = ox_frames.len().min(ff_frames.len());
    for i in 0..n {
        let ox = &ox_frames[i];
        let ff = &ff_frames[i];
        assert_eq!(
            ox.1, ff.1,
            "frame {i}: oxmpeg framecrc 0x{:08x} != ffmpeg 0x{:08x}",
            ox.1, ff.1
        );
        assert_eq!(ox.0, ff.0, "frame {i} size");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Adler-32 with FFmpeg's non-standard zero init (matches framecrc muxer).
fn framecrc_hash(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (0u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}
