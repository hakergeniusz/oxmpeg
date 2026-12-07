//! Round-trip tests: encode with this crate, decode with oxmpeg's own H.264
//! decoder and (for the I_16x16 path) cross-check the decoded samples against
//! FFmpeg. I_PCM is lossless; I_16x16 is lossy, so those tests assert PSNR.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_h264::decoder::H264Decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_h264::H264Encoder;

fn builder(width: u32, height: u32) -> EncoderBuilder {
    let mut b = EncoderBuilder::new(CodecId::H264, MediaType::Video);
    b.width = width;
    b.height = height;
    b.pixel_format = PixelFormat::Yuv420p;
    b
}

/// Builder with codec options, e.g. `("intra", "pcm")` or `("qp", "18")`.
fn builder_with(width: u32, height: u32, options: &[(&str, &str)]) -> EncoderBuilder {
    let mut b = builder(width, height);
    for (key, value) in options {
        b.options.set(*key, *value);
    }
    b
}

/// Append one plane filled by `f(x, y)`, tightly packed.
fn push_plane(
    video: &mut oxmpeg_core::frame::VideoFrameData,
    width: u32,
    height: u32,
    f: &dyn Fn(u32, u32) -> u8,
) {
    let mut data = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(f(x, y));
        }
    }
    video.planes.push(FramePlane {
        buffer: oxmpeg_core::buffer::Buffer::from_slice(&data),
        offset: 0,
        linesize: width as usize,
    });
}

/// Build a YUV 4:2:0 frame from per-plane sample functions.
fn yuv420_frame(
    width: u32,
    height: u32,
    luma: impl Fn(u32, u32) -> u8,
    cb: impl Fn(u32, u32) -> u8,
    cr: impl Fn(u32, u32) -> u8,
) -> Frame {
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    push_plane(video, width, height, &luma);
    push_plane(video, chroma_w, chroma_h, &cb);
    push_plane(video, chroma_w, chroma_h, &cr);
    frame
}

fn encode_with(enc: &mut H264Encoder, frame: &Frame) -> Vec<u8> {
    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    packet.data.data().to_vec()
}

fn encode(enc: &mut H264Encoder, frame: &Frame) -> Vec<u8> {
    encode_with(enc, frame)
}

fn decode(annexb: &[u8]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::H264, MediaType::Video);
    let mut dec = H264Decoder::new(params).unwrap();
    let mut pkt = oxmpeg_core::packet::Packet::from_slice(annexb);
    pkt.pts = 0;
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut frames = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Eof) | Err(Error::Again) => break,
            Err(e) => panic!("decode failed: {e:?}"),
        }
    }
    frames
}

/// Sample at (x, y) of one plane, honouring offset and linesize.
fn sample(frame: &Frame, plane_idx: usize, x: usize, y: usize) -> u8 {
    let video = frame.video().unwrap();
    let plane = &video.planes[plane_idx];
    plane.buffer.data()[plane.offset + y * plane.linesize + x]
}

/// Compare the visible area of a decoded frame with the input frame.
fn assert_planes_equal(input: &Frame, decoded: &Frame) {
    let a = input.video().unwrap();
    let b = decoded.video().unwrap();
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!(a.format, b.format);
    for plane_idx in 0..3 {
        let (w, h) = match plane_idx {
            0 => (a.width as usize, a.height as usize),
            _ => (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize),
        };
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    sample(input, plane_idx, x, y),
                    sample(decoded, plane_idx, x, y),
                    "plane {plane_idx} sample ({x},{y})"
                );
            }
        }
    }
}

/// Mean squared error over the visible area of all planes.
fn mse(input: &Frame, decoded: &Frame) -> f64 {
    let a = input.video().unwrap();
    let mut sum = 0u64;
    let mut count = 0u64;
    for plane_idx in 0..3 {
        let (w, h) = match plane_idx {
            0 => (a.width as usize, a.height as usize),
            _ => (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize),
        };
        for y in 0..h {
            for x in 0..w {
                let d = i64::from(sample(input, plane_idx, x, y))
                    - i64::from(sample(decoded, plane_idx, x, y));
                sum += (d * d) as u64;
                count += 1;
            }
        }
    }
    sum as f64 / count as f64
}

fn psnr(input: &Frame, decoded: &Frame) -> f64 {
    let mse = mse(input, decoded);
    if mse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// Decodes `annexb` with FFmpeg into raw yuv420p, returning `None` when no
/// `ffmpeg` binary is available.
fn ffmpeg_decode(annexb: &[u8], width: u32, height: u32, tag: &str) -> Option<Vec<u8>> {
    use std::process::Command;
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("ffmpeg not found, skipping cross-decoder check");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-enc-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.h264");
    let output = dir.join("out.yuv");
    std::fs::write(&input, annexb).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "h264", "-i"])
        .arg(&input)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed to decode the stream");
    let raw = std::fs::read(&output).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let expected = (width * height * 3 / 2) as usize;
    assert_eq!(raw.len(), expected, "unexpected FFmpeg output size");
    Some(raw)
}

/// The three planes of a decoded frame as tightly packed yuv420p.
fn frame_to_yuv(frame: &Frame) -> Vec<u8> {
    let video = frame.video().unwrap();
    let mut out = Vec::new();
    for plane_idx in 0..3 {
        let (w, h) = match plane_idx {
            0 => (video.width as usize, video.height as usize),
            _ => (
                video.width.div_ceil(2) as usize,
                video.height.div_ceil(2) as usize,
            ),
        };
        for y in 0..h {
            for x in 0..w {
                out.push(sample(frame, plane_idx, x, y));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// I_PCM (lossless)
// ---------------------------------------------------------------------------

fn pcm_builder(width: u32, height: u32) -> EncoderBuilder {
    builder_with(width, height, &[("intra", "pcm")])
}

#[test]
fn idr_pcm_single_macroblock_roundtrips_losslessly() {
    // 16x16: exactly one macroblock.
    let frame = yuv420_frame(
        16,
        16,
        |x, y| (x * 7 + y * 13) as u8,
        |x, y| (x + y) as u8,
        |x, y| (x * 3 + y) as u8,
    );
    let mut enc = H264Encoder::new(&pcm_builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);

    // Annex B: SPS, PPS, IDR.
    let nalus = oxmpeg_codec_h264::nal::split_annex_b(&data);
    assert_eq!(nalus.len(), 3);
    assert_eq!(nalus[0].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Sps);
    assert_eq!(nalus[1].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Pps);
    assert_eq!(nalus[2].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Idr);

    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_multi_macroblock_roundtrips_losslessly() {
    // 64x48 = 4x3 macroblocks, with structured content in every plane.
    let frame = yuv420_frame(
        64,
        48,
        |x, y| ((x * 5 + y * 11) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x * y) % 256) as u8,
    );
    let mut enc = H264Encoder::new(&pcm_builder(64, 48)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn non_macroblock_aligned_size_roundtrips_losslessly() {
    // 34x18 -> 3x2 macroblocks, cropped back to 34x18 by the SPS.
    let frame = yuv420_frame(
        34,
        18,
        |x, y| (x * 9 + y * 3) as u8,
        |x, y| (64 + x + y) as u8,
        |x, y| (192 - x - y) as u8,
    );
    let mut enc = H264Encoder::new(&pcm_builder(34, 18)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_eq!(
        (
            frames[0].video().unwrap().width,
            frames[0].video().unwrap().height
        ),
        (34, 18)
    );
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn consecutive_idr_pictures_have_distinct_idr_pic_id() {
    let frame = yuv420_frame(16, 16, |_, _| 1, |_, _| 2, |_, _| 3);
    let mut enc = H264Encoder::new(&pcm_builder(16, 16)).unwrap();
    let first = encode(&mut enc, &frame);
    let second = encode(&mut enc, &frame);
    assert_ne!(first, second);
    // Both decode.
    assert_eq!(decode(&first).len(), 1);
    assert_eq!(decode(&second).len(), 1);
}

#[test]
fn unsupported_pixel_format_is_rejected() {
    let mut b = builder(16, 16);
    b.pixel_format = PixelFormat::Yuv444p;
    assert!(H264Encoder::new(&b).is_err());

    // The frame's own format is checked too.
    let frame = Frame::new_video(16, 16, PixelFormat::Yuv422p);
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn frame_size_mismatch_is_rejected() {
    let frame = yuv420_frame(32, 32, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn extradata_is_avcc() {
    let enc = H264Encoder::new(&builder(64, 48)).unwrap();
    let ed = enc.extradata().unwrap();
    assert_eq!(ed[0], 1); // configurationVersion
    assert_eq!(ed[1], 66); // Baseline
    assert_eq!(ed[4], 0xFF);
    assert_eq!(ed[5], 0xE1);
    // SPS and PPS follow length-prefixed.
    let sps_len = u16::from_be_bytes([ed[6], ed[7]]) as usize;
    assert_eq!(ed[8], 0x67);
    let pps_len = u16::from_be_bytes([ed[8 + sps_len], ed[9 + sps_len]]) as usize;
    assert_eq!(ed[11 + sps_len], 0x68);
    assert!(pps_len > 0);
}

// ---------------------------------------------------------------------------
// I_16x16 (lossy)
// ---------------------------------------------------------------------------

/// Flat image: every plane constant. Prediction is exact away from the first
/// macroblock, so only the DC coefficient is coded.
#[test]
fn i16x16_flat_image_has_high_psnr() {
    for (width, height) in [(16, 16), (64, 48), (34, 18), (320, 240)] {
        let frame = yuv420_frame(width, height, |_, _| 100, |_, _| 90, |_, _| 140);
        let mut enc = H264Encoder::new(&builder_with(width, height, &[("qp", "26")])).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "{width}x{height}");
        let psnr = psnr(&frame, &frames[0]);
        assert!(psnr > 40.0, "{width}x{height}: flat PSNR {psnr:.2} dB");
    }
}

/// Smooth gradients exercise every intra mode and the AC residual path.
#[test]
fn i16x16_gradient_image_has_reasonable_psnr() {
    for (width, height) in [(16, 16), (64, 48), (34, 18), (320, 240), (50, 34)] {
        let frame = yuv420_frame(
            width,
            height,
            |x, y| (((x * 3 + y * 2) % 256) as u8).wrapping_add(20),
            |x, y| (128 + x as i32 / 2 - y as i32 / 3).clamp(0, 255) as u8,
            |x, y| (200 - x as i32 / 3 - y as i32 / 5).clamp(0, 255) as u8,
        );
        let mut enc = H264Encoder::new(&builder_with(width, height, &[("qp", "26")])).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "{width}x{height}");
        assert_eq!(
            (
                frames[0].video().unwrap().width,
                frames[0].video().unwrap().height
            ),
            (width, height),
            "cropping"
        );
        let psnr = psnr(&frame, &frames[0]);
        assert!(psnr > 30.0, "{width}x{height}: gradient PSNR {psnr:.2} dB");
    }
}

/// The quantizer must work at both ends of the H.264 QP range.
#[test]
fn i16x16_qp_extremes_roundtrip() {
    let frame = yuv420_frame(
        48,
        32,
        |x, y| ((x * 9 + y * 5) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x + y * 3) % 256) as u8,
    );
    let mut psnrs = Vec::new();
    for qp in [0, 51] {
        let mut enc = H264Encoder::new(&builder_with(48, 32, &[("qp", &qp.to_string())])).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "QP {qp}");
        psnrs.push(psnr(&frame, &frames[0]));
    }
    assert!(psnrs[0] > psnrs[1], "PSNR {psnrs:?}");
    assert!(psnrs[1] > 15.0, "QP 51 PSNR {}", psnrs[1]);
}

/// Lower QP must not lose to higher QP, and higher QP must produce a smaller
/// stream.
#[test]
fn i16x16_qp_trades_rate_for_quality() {
    let frame = yuv420_frame(
        64,
        48,
        |x, y| ((x * 7 + y * 5) % 251) as u8,
        |x, y| (128 + (x as i32 - y as i32) / 2).clamp(0, 255) as u8,
        |x, y| ((x * y) % 256) as u8,
    );
    let mut sizes = Vec::new();
    let mut psnrs = Vec::new();
    for qp in [18, 26, 34] {
        let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", &qp.to_string())])).unwrap();
        let data = encode(&mut enc, &frame);
        sizes.push(data.len());
        psnrs.push(psnr(&frame, &decode(&data)[0]));
        assert!(psnrs.last().unwrap() > &25.0, "QP {qp}");
    }
    assert!(psnrs[0] > psnrs[1] && psnrs[1] > psnrs[2], "PSNR {psnrs:?}");
    assert!(
        sizes[0] > sizes[1] && sizes[1] > sizes[2],
        "sizes {sizes:?}"
    );
}

/// The I_PCM fallback must not be selected for ordinary content at QP 26:
/// the I_16x16 stream is much smaller than a PCM one.
#[test]
fn i16x16_is_smaller_than_pcm_on_gradients() {
    let frame = yuv420_frame(
        64,
        48,
        |x, y| (x * 4 + y * 2) as u8,
        |x, y| (x + y) as u8,
        |x, _| (x * 2) as u8,
    );
    let mut pcm_enc = H264Encoder::new(&pcm_builder(64, 48)).unwrap();
    let pcm = encode(&mut pcm_enc, &frame);
    let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26")])).unwrap();
    let i16 = encode(&mut enc, &frame);
    assert!(
        i16.len() * 4 < pcm.len(),
        "i16x16 {} bytes vs pcm {} bytes",
        i16.len(),
        pcm.len()
    );
}

/// Oxmpeg's decoder and FFmpeg must reconstruct the I_16x16 stream
/// bit-identically.
#[test]
fn i16x16_decodes_identically_with_ffmpeg() {
    for (width, height, tag) in [(64, 48, "multi"), (34, 18, "crop"), (16, 16, "single")] {
        let frame = yuv420_frame(
            width,
            height,
            |x, y| ((x * 13 + y * 7) % 256) as u8,
            |x, y| (128 + (x as i32 - y as i32) * 2).clamp(0, 255) as u8,
            |x, y| ((x * y + 33) % 256) as u8,
        );
        let mut enc = H264Encoder::new(&builder_with(width, height, &[("qp", "26")])).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1);
        let Some(ffmpeg) = ffmpeg_decode(&data, width, height, tag) else {
            return;
        };
        assert_eq!(frame_to_yuv(&frames[0]), ffmpeg, "{tag}: {width}x{height}");
    }
}

/// Same cross-check for the I_PCM path (lossless, so also equal to the input).
#[test]
fn pcm_decodes_identically_with_ffmpeg() {
    let frame = yuv420_frame(
        48,
        32,
        |x, y| ((x * 5 + y * 9) % 256) as u8,
        |x, _| (x * 3) as u8,
        |_, y| (y * 3) as u8,
    );
    let mut enc = H264Encoder::new(&pcm_builder(48, 32)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    let Some(ffmpeg) = ffmpeg_decode(&data, 48, 32, "pcm") else {
        return;
    };
    assert_eq!(frame_to_yuv(&frames[0]), ffmpeg);
    assert_eq!(ffmpeg, frame_to_yuv(&frame));
}

#[test]
fn invalid_intra_option_is_rejected() {
    let b = builder_with(16, 16, &[("intra", "i4x4")]);
    assert!(H264Encoder::new(&b).is_err());
}
