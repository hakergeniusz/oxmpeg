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

/// FFmpeg binary to cross-check against: `OXMPEG_FFMPEG` when set (the
/// pinned reference build), otherwise `ffmpeg` from `PATH`.
fn ffmpeg_bin() -> Option<String> {
    use std::process::Command;
    let bin = std::env::var("OXMPEG_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string());
    if Command::new(&bin).arg("-version").output().is_err() {
        eprintln!("ffmpeg not found, skipping cross-decoder check");
        return None;
    }
    Some(bin)
}

/// Decodes `frames` pictures of `annexb` with FFmpeg into raw yuv420p,
/// returning `None` when no FFmpeg binary is available.
fn ffmpeg_decode_frames(
    annexb: &[u8],
    width: u32,
    height: u32,
    frames: usize,
    tag: &str,
) -> Option<Vec<u8>> {
    use std::process::Command;
    let bin = ffmpeg_bin()?;
    let dir = std::env::temp_dir().join(format!("oxmpeg-enc-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.h264");
    let output = dir.join("out.yuv");
    std::fs::write(&input, annexb).unwrap();
    let status = Command::new(&bin)
        .args(["-v", "error", "-y", "-f", "h264", "-i"])
        .arg(&input)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed to decode the stream");
    let raw = std::fs::read(&output).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let expected = (width * height * 3 / 2) as usize * frames;
    assert_eq!(raw.len(), expected, "unexpected FFmpeg output size");
    Some(raw)
}

/// Single-picture FFmpeg decode.
fn ffmpeg_decode(annexb: &[u8], width: u32, height: u32, tag: &str) -> Option<Vec<u8>> {
    ffmpeg_decode_frames(annexb, width, height, 1, tag)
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
fn cabac_pcm_and_unknown_entropy_are_rejected() {
    let b = builder_with(16, 16, &[("entropy", "cabac"), ("intra", "pcm")]);
    assert!(H264Encoder::new(&b).is_err());

    let b = builder_with(16, 16, &[("entropy", "magic")]);
    assert!(H264Encoder::new(&b).is_err());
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

// ---------------------------------------------------------------------------
// CABAC
// ---------------------------------------------------------------------------

/// CABAC-coded IDR: the arithmetic coder must round-trip through the decoder
/// and produce the same samples as FFmpeg's decoder.
#[test]
fn cabac_idr_roundtrips_and_matches_ffmpeg() {
    let cases = [
        (16, 16, "26"),
        (64, 48, "26"),
        (34, 18, "26"),
        (64, 48, "0"),
        (64, 48, "51"),
    ];
    for (width, height, qp) in cases {
        let options = [("entropy", "cabac"), ("qp", qp)];
        let frame = yuv420_frame(
            width,
            height,
            |x, y| (((x * 3 + y * 2) % 256) as u8).wrapping_add(20),
            |x, y| (128 + x as i32 / 2 - y as i32 / 3).clamp(0, 255) as u8,
            |x, y| (200 - x as i32 / 3 - y as i32 / 5).clamp(0, 255) as u8,
        );
        let mut enc = H264Encoder::new(&builder_with(width, height, &options)).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "{width}x{height}");
        let psnr = psnr(&frame, &frames[0]);
        assert!(
            psnr > 20.0,
            "{width}x{height} {options:?}: CABAC PSNR {psnr:.2} dB"
        );

        if let Some(raw) = ffmpeg_decode(&data, width, height, "cabac-idr") {
            assert_eq!(
                raw,
                frame_to_yuv(&frames[0]),
                "{width}x{height}: decoders differ"
            );
        }
    }
}

/// CABAC P pictures: skip flags, inter mb_type, MVD, CBP and residuals.
#[test]
fn cabac_p_picture_roundtrips_and_matches_ffmpeg() {
    let (width, height) = (64, 48);
    let frames_in: Vec<Frame> = (0..4)
        .map(|t| {
            yuv420_frame(
                width,
                height,
                move |x, y| {
                    (((x as i32 * 3 + y as i32 * 2 + t * 7) % 128) + 40).clamp(0, 255) as u8
                },
                move |x, y| (128 + x as i32 / 2 - y as i32 / 3 + t).clamp(0, 255) as u8,
                move |x, y| (200 - x as i32 / 3 - y as i32 / 5).clamp(0, 255) as u8,
            )
        })
        .collect();
    let mut enc = H264Encoder::new(&builder_with(width, height, &[("entropy", "cabac")])).unwrap();
    let mut annexb = Vec::new();
    for frame in &frames_in {
        annexb.extend_from_slice(&encode(&mut enc, frame));
    }
    let decoded = decode(&annexb);
    assert_eq!(decoded.len(), frames_in.len());
    for (i, (input, output)) in frames_in.iter().zip(decoded.iter()).enumerate() {
        let psnr = psnr(input, output);
        assert!(psnr > 28.0, "frame {i}: CABAC P PSNR {psnr:.2} dB");
    }
    if let Some(raw) = ffmpeg_decode_frames(&annexb, width, height, frames_in.len(), "cabac-p") {
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(raw, ours, "decoders differ on the P sequence");
    }
}

/// A P picture that mixes inter and intra macroblocks: the left half keeps
/// the previous picture (inter/skip), the right half changes completely
/// (intra). An I_16x16 neighbour signals luma CBP all-or-nothing in mb_type,
/// so the encoder's neighbour cache must store the signalled pattern rather
/// than the partial block mask, or the cbp_luma contexts diverge from the
/// decoders.
#[test]
fn cabac_mixed_inter_intra_decodes_identically_with_ffmpeg() {
    let (width, height) = (176, 144);
    let frames_in: Vec<Frame> = (0..4u32)
        .map(|t| {
            yuv420_frame(
                width,
                height,
                move |x, y| {
                    if t == 0 || x < 88 {
                        let sx = x.saturating_sub(2 * t);
                        let sy = y.saturating_sub(t);
                        (((sx * 5 + sy * 3) % 200 + 20) & 255) as u8
                    } else {
                        (((x * 13 + y * 7 + t * 31) % 97 + 50) & 255) as u8
                    }
                },
                move |x, y| {
                    if t == 0 || x < 44 {
                        let sx = x.saturating_sub(t);
                        let sy = y.saturating_sub(t);
                        ((128 + sx as i32 - sy as i32).rem_euclid(100) + 60) as u8
                    } else {
                        (((x * 11 + y * 5 + t * 17) % 80 + 70) & 255) as u8
                    }
                },
                move |x, y| {
                    if t == 0 || x < 44 {
                        let sx = x.saturating_sub(t);
                        let sy = y.saturating_sub(t);
                        ((200 - (sx / 2) as i32 + (sy / 3) as i32) & 255) as u8
                    } else {
                        (((x * 7 + y * 9 + t * 23) % 80 + 90) & 255) as u8
                    }
                },
            )
        })
        .collect();
    let mut enc = H264Encoder::new(&builder_with(width, height, &[("entropy", "cabac")])).unwrap();
    let packets = encode_frames(&mut enc, &frames_in);
    let stream = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames_in.len());
    for (i, (input, output)) in frames_in.iter().zip(decoded.iter()).enumerate() {
        assert!(psnr(input, output) > 25.0, "frame {i}");
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, width, height, frames_in.len(), "cabac-mixed")
    else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(
        ours, ffmpeg,
        "decoders differ on a mixed inter/intra sequence"
    );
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

// ---------------------------------------------------------------------------
// P slices
// ---------------------------------------------------------------------------

/// Encode a sequence of frames, returning one Annex B packet per frame.
fn encode_frames(enc: &mut H264Encoder, frames: &[Frame]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    for frame in frames {
        enc.send_frame(Some(frame)).unwrap();
        packets.push(enc.receive_packet().unwrap().data.data().to_vec());
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    packets
}

/// A synthetic moving clip: a textured background panning by (2, 1) pixels
/// per frame plus a moving bright box, so P pictures have real motion to
/// predict and intra pictures cannot.
fn moving_clip(width: u32, height: u32, frames: usize) -> Vec<Frame> {
    // High-frequency detail: expensive for intra, nearly free for motion
    // compensation when the motion is found.
    let texture =
        |u: i32, v: i32| (u.wrapping_mul(73) + v.wrapping_mul(151) + (u * v).rem_euclid(97)) as u8;
    (0..frames)
        .map(|t| {
            let dx = 2 * t as i32;
            let dy = t as i32;
            yuv420_frame(
                width,
                height,
                |x, y| {
                    let base = texture(x as i32 - dx, y as i32 - dy);
                    let bx = (x as i32 - 4 * t as i32).rem_euclid(width as i32);
                    let by = (y as i32 - 3 * t as i32).rem_euclid(height as i32);
                    if bx < 12 && by < 12 {
                        base.saturating_add(60)
                    } else {
                        base
                    }
                },
                |x, y| texture(x as i32 - dx / 2, y as i32 - dy / 2),
                |x, y| 128u8.wrapping_add(texture(x as i32 + dx, y as i32 + dy) / 3),
            )
        })
        .collect()
}

/// Mean PSNR over corresponding frames.
fn mean_psnr(input: &[Frame], decoded: &[Frame]) -> f64 {
    assert_eq!(input.len(), decoded.len());
    input
        .iter()
        .zip(decoded)
        .map(|(a, b)| psnr(a, b))
        .sum::<f64>()
        / input.len() as f64
}

#[test]
fn p_slice_multi_frame_roundtrips() {
    let frames = moving_clip(64, 48, 8);
    let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26")])).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    assert_eq!(packets.len(), frames.len());
    // Only the first packet repeats the parameter sets.
    let first_nalus = oxmpeg_codec_h264::nal::split_annex_b(&packets[0]);
    assert_eq!(first_nalus.len(), 3);
    for packet in &packets[1..] {
        let nalus = oxmpeg_codec_h264::nal::split_annex_b(packet);
        assert_eq!(nalus.len(), 1);
        assert_eq!(
            nalus[0].nal_type,
            oxmpeg_codec_h264::nal::NalUnitType::Slice
        );
    }
    let all: Vec<u8> = packets.concat();
    let decoded = decode(&all);
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(
            (frame.video().unwrap().width, frame.video().unwrap().height),
            (64, 48),
            "frame {i}"
        );
        assert!(
            psnr(&frames[i], frame) > 25.0,
            "frame {i} PSNR {:.2}",
            psnr(&frames[i], frame)
        );
    }
}

/// At the same QP, P pictures must beat all-intra pictures on moving content
/// while using much fewer bits. QP 18 is excluded because the intra coder
/// degenerates to I_PCM there and the comparison stops being meaningful.
#[test]
fn p_slice_improves_psnr_over_all_intra() {
    let frames = moving_clip(64, 48, 8);
    for qp in ["26", "34"] {
        let mut inter = H264Encoder::new(&builder_with(64, 48, &[("qp", qp)])).unwrap();
        let inter_packets = encode_frames(&mut inter, &frames);
        let mut intra =
            H264Encoder::new(&builder_with(64, 48, &[("qp", qp), ("gop", "1")])).unwrap();
        let intra_packets = encode_frames(&mut intra, &frames);

        let inter_decoded = decode(&inter_packets.concat());
        let intra_decoded = decode(&intra_packets.concat());
        // Frame 0 is the same IDR picture in both streams; compare the rest.
        let inter_psnr = mean_psnr(&frames[1..], &inter_decoded[1..]);
        let intra_psnr = mean_psnr(&frames[1..], &intra_decoded[1..]);
        assert!(
            inter_psnr > intra_psnr,
            "QP {qp}: P-chain {inter_psnr:.2} dB must beat all-intra {intra_psnr:.2} dB"
        );
        let inter_bytes: usize = inter_packets[1..].iter().map(Vec::len).sum();
        let intra_bytes: usize = intra_packets[1..].iter().map(Vec::len).sum();
        assert!(
            inter_bytes * 2 < intra_bytes,
            "QP {qp}: P chain {inter_bytes} B must be less than half of all-intra {intra_bytes} B"
        );
    }
}

#[test]
fn p_slice_static_sequence_is_mostly_skip() {
    let frames: Vec<Frame> = (0..4)
        .map(|_| {
            yuv420_frame(
                64,
                48,
                |x, y| ((x * 9 + y * 5) % 200 + 20) as u8,
                |x, y| (100 + x as i32 - y as i32).clamp(0, 255) as u8,
                |_, y| (40 + y * 2) as u8,
            )
        })
        .collect();
    let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26")])).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    // Static content: after the IDR every picture should be dominated by
    // P_Skip and therefore tiny.
    assert!(
        packets[1].len() * 4 < packets[0].len(),
        "P packet {} bytes vs IDR {} bytes",
        packets[1].len(),
        packets[0].len()
    );
    assert!(
        packets[3].len() <= packets[1].len() + 64,
        "static P pictures should not grow: {} vs {}",
        packets[3].len(),
        packets[1].len()
    );
    let decoded = decode(&packets.concat());
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert!(psnr(&frames[i], frame) > 30.0, "frame {i}");
    }
}

/// Oxmpeg's decoder and FFmpeg must reconstruct every picture of a P-slice
/// stream bit-identically (equal frames imply equal framecrc).
#[test]
fn p_slice_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 5);
    let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26")])).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let stream = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "p") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg);
}

#[test]
fn p_slice_non_macroblock_aligned_roundtrips() {
    // 34x18 -> 3x2 macroblocks, cropped back to 34x18.
    let frames = moving_clip(34, 18, 5);
    let mut enc = H264Encoder::new(&builder_with(34, 18, &[("qp", "26")])).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let decoded = decode(&packets.concat());
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(
            (frame.video().unwrap().width, frame.video().unwrap().height),
            (34, 18),
            "frame {i}"
        );
        assert!(psnr(&frames[i], frame) > 20.0, "frame {i}");
    }
}
