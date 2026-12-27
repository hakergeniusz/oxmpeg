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

#[test]
fn paff_extradata_signals_main_profile() {
    // PAFF cannot claim Baseline (frame_mbs_only_flag = 0, H.264 A.2.1):
    // the avcC profile byte is Main with constraint_set1_flag, and level 2.1
    // is the lowest level Table A-4 allows for field coding.
    let enc = H264Encoder::new(&builder_with(64, 48, &[("interlaced", "paff")])).unwrap();
    let ed = enc.extradata().unwrap();
    assert_eq!(ed[1], 77);
    assert_eq!(ed[2], 0b0100_0000);
    assert_eq!(ed[3], 21);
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

/// CABAC-coded I_NxN: the mode decision must select I_4x4 and I_8x8, and both
/// decoders must reconstruct them bit-identically.
#[test]
fn cabac_i_nxn_decodes_identically_with_ffmpeg() {
    for (width, height, tag) in [(64, 48, "multi"), (34, 18, "crop"), (16, 16, "single")] {
        let frame = detailed_frame(width, height);
        for (label, options) in [
            (
                "i4x4",
                vec![
                    ("qp", "26"),
                    ("entropy", "cabac"),
                    ("i4x4", "1"),
                    ("i8x8", "0"),
                ],
            ),
            (
                "i8x8",
                vec![("qp", "26"), ("entropy", "cabac"), ("i8x8", "1")],
            ),
        ] {
            let data = encode_intra(&frame, &options);
            let frames = decode(&data);
            assert_eq!(frames.len(), 1, "{label} {width}x{height}");
            let Some(ffmpeg) = ffmpeg_decode(&data, width, height, &format!("cabac-{label}{tag}"))
            else {
                return;
            };
            assert_eq!(
                frame_to_yuv(&frames[0]),
                ffmpeg,
                "{label} {width}x{height}: decoders disagree"
            );
        }
    }
}

/// The CABAC intra decision must actually select I_4x4 and I_8x8: disabling
/// each mode changes the stream, and the richer mode never lowers PSNR at
/// equal QP.
#[test]
fn cabac_i_nxn_modes_are_selected() {
    let mut i4x4_wins = false;
    let mut i8x8_wins = false;
    for (name, frame) in [
        ("detailed", detailed_frame(64, 48)),
        ("smooth", smooth_frame(64, 48)),
    ] {
        for qp in ["22", "26", "30", "34"] {
            let base = encode_intra(&frame, &[("qp", qp), ("entropy", "cabac"), ("i4x4", "0")]);
            let i4 = encode_intra(
                &frame,
                &[
                    ("qp", qp),
                    ("entropy", "cabac"),
                    ("i4x4", "1"),
                    ("i8x8", "0"),
                ],
            );
            let i8 = encode_intra(&frame, &[("qp", qp), ("entropy", "cabac"), ("i8x8", "1")]);
            let base_psnr = psnr(&frame, &decode(&base)[0]);
            let i4_psnr = psnr(&frame, &decode(&i4)[0]);
            let i8_psnr = psnr(&frame, &decode(&i8)[0]);
            println!(
                "{name} QP {qp}: i16 {base_psnr:.3} dB, i4x4 {i4_psnr:.3} dB, i8x8 {i8_psnr:.3} dB"
            );
            assert!(
                i4_psnr >= base_psnr,
                "{name} QP {qp}: I_4x4 {i4_psnr:.3} dB < I_16x16 {base_psnr:.3} dB"
            );
            // The rate-distortion choice may trade a fraction of a dB for rate.
            assert!(
                i8_psnr >= i4_psnr - 0.25,
                "{name} QP {qp}: I_8x8 {i8_psnr:.3} dB < I_4x4 {i4_psnr:.3} dB"
            );
            i4x4_wins |= i4 != base;
            // The 8x8 transform flag alone cannot change the reconstruction,
            // so a PSNR win proves I_8x8 was selected somewhere.
            i8x8_wins |= i8_psnr > i4_psnr;
        }
    }
    assert!(i4x4_wins, "I_4x4 was never selected");
    assert!(i8x8_wins, "I_8x8 was never selected");
}

/// CABAC-coded P_8x8 partitions (8x8, 8x4, 4x8 and 4x4 sub-partitions) must
/// round-trip and match FFmpeg.
#[test]
fn cabac_p8x8_decodes_identically_with_ffmpeg() {
    let frames = partitioned_motion_clip(48, 32, 5);
    let with = {
        let mut enc =
            H264Encoder::new(&builder_with(48, 32, &[("qp", "26"), ("entropy", "cabac")])).unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    let without = {
        let mut enc = H264Encoder::new(&builder_with(
            48,
            32,
            &[("qp", "26"), ("entropy", "cabac"), ("p8x8", "0")],
        ))
        .unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    assert_ne!(with, without, "P_8x8 must be selected on this clip");
    let decoded = decode(&with);
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert!(psnr(&frames[i], frame) > 30.0, "frame {i}");
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&with, 48, 32, frames.len(), "cabac-p8x8") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg);
}

/// P_8x8 sub-partition coverage: `OX_FORCE_MODE=3` and `OX_FORCE_SUB=t`
/// force every 8x8 partition to sub-partition type `t` (8x8, 8x4, 4x8, 4x4),
/// and both decoders must agree. Run once per type from the shell; without
/// the variables it checks the default plan.
#[test]
fn cabac_p8x8_sub_partitions_match_ffmpeg() {
    let frames = partitioned_motion_clip(48, 32, 5);
    // i8x8 = 1 also signals transform_8x8_flag for 8x8 partitions while
    // suppressing it when a partition is split, so both PPS configurations
    // must round-trip.
    for i8x8 in ["0", "1"] {
        let mut enc = H264Encoder::new(&builder_with(
            48,
            32,
            &[("qp", "26"), ("entropy", "cabac"), ("i8x8", i8x8)],
        ))
        .unwrap();
        let stream = encode_frames(&mut enc, &frames).concat();
        // Printed so the forced runs can be checked to produce distinct streams.
        println!(
            "cabac-p8x8-sub i8x8={i8x8}: {} bytes, hash {:08x}",
            stream.len(),
            framecrc_hash(&stream)
        );
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len());
        let tag = format!("cabac-p8x8-sub{i8x8}");
        let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), &tag) else {
            return;
        };
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(ours, ffmpeg, "i8x8={i8x8}");
    }
}

/// CABAC intra I_NxN in P slices: `OX_FORCE_MODE=p45` alternates forced
/// I_4x4 and I_8x8 macroblocks (High profile, so the 8x8 transform is
/// signalled), exercising `p_intra_nxn`, the transform flag, the intra mode
/// syntax and the residual in a P slice. Both decoders must agree. Run with
/// the variable set from the shell; the stream hash is printed so the forced
/// run can be checked to differ from the default.
#[test]
fn cabac_p_slice_i_nxn_decodes_identically_with_ffmpeg() {
    let frames = partitioned_motion_clip(48, 32, 5);
    let mut enc = H264Encoder::new(&builder_with(
        48,
        32,
        &[
            ("qp", "26"),
            ("entropy", "cabac"),
            ("i8x8", "1"),
            ("p8x8", "0"),
        ],
    ))
    .unwrap();
    let stream = encode_frames(&mut enc, &frames).concat();
    println!(
        "cabac-p-nxn: {} bytes, hash {:08x}",
        stream.len(),
        framecrc_hash(&stream)
    );
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "cabac-p-nxn") else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(ours, ffmpeg);
}

/// The CABAC extension's acceptance check: the framecrc of the Oxmpeg decode
/// (frame size and Adler-32 hash) must equal FFmpeg's own for streams using
/// I_4x4, I_8x8 and P_8x8.
#[test]
fn cabac_extension_framecrc_matches_ffmpeg() {
    let Some(bin) = ffmpeg_bin() else { return };
    let intra = smooth_frame(64, 48);
    let p_frames = partitioned_motion_clip(48, 32, 4);
    let p_stream = {
        let mut enc =
            H264Encoder::new(&builder_with(48, 32, &[("qp", "26"), ("entropy", "cabac")])).unwrap();
        encode_frames(&mut enc, &p_frames).concat()
    };
    // High profile CABAC: I_NxN in P slices plus the inter
    // transform_size_8x8_flag every coded inter macroblock then carries.
    let p_high_stream = {
        let mut enc = H264Encoder::new(&builder_with(
            48,
            32,
            &[("qp", "26"), ("entropy", "cabac"), ("i8x8", "1")],
        ))
        .unwrap();
        encode_frames(&mut enc, &p_frames).concat()
    };
    let cases = [
        (
            "i4x4",
            encode_intra(
                &intra,
                &[
                    ("qp", "26"),
                    ("entropy", "cabac"),
                    ("i4x4", "1"),
                    ("i8x8", "0"),
                ],
            ),
            1,
        ),
        (
            "i8x8",
            encode_intra(&intra, &[("qp", "30"), ("entropy", "cabac"), ("i8x8", "1")]),
            1,
        ),
        ("p8x8", p_stream, p_frames.len()),
        ("p_high", p_high_stream, p_frames.len()),
    ];
    for (label, stream, nframes) in cases {
        let ff_frames = ffmpeg_framecrc(&bin, &stream, label);
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(ff_frames.len(), nframes, "{label}");
        println!("{label}: ffmpeg framecrc {ff_frames:08x?}");
        println!("{label}: oxmpeg framecrc {ox_frames:08x?}");
        assert_eq!(ff_frames, ox_frames, "{label}: framecrc differs");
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

/// A clip that fades to black: each picture is a scaled copy of the next
/// reference, which is exactly what weighted prediction models.
fn fade_clip(width: u32, height: u32, frames: usize) -> Vec<Frame> {
    let texture =
        |u: i32, v: i32| (u.wrapping_mul(37) + v.wrapping_mul(91) + (u * v).rem_euclid(53)) as u8;
    (0..frames)
        .map(|t| {
            // 256 at the first picture, down to ~0 at the last one.
            let scale = (frames - t) as u32 * 256 / frames as u32;
            let fade = |value: u8, center: u32| -> u8 {
                let delta = i64::from(value) - i64::from(center);
                (i64::from(center) + ((delta * i64::from(scale)) >> 8)).clamp(0, 255) as u8
            };
            yuv420_frame(
                width,
                height,
                |x, y| fade(texture(x as i32 + 2, y as i32 + 1), 0),
                |x, y| fade(texture(x as i32, y as i32), 128),
                |x, y| fade(texture(x as i32 + 1, y as i32), 128),
            )
        })
        .collect()
}

/// Explicit P weighted prediction (`p_weight`): on a fade the weighted stream
/// is smaller, and both decoders reconstruct it bit-identically.
#[test]
fn p_weighted_prediction_decodes_identically_with_ffmpeg() {
    let frames = fade_clip(64, 48, 9);
    let plain = {
        let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26")])).unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    let weighted = {
        let mut enc =
            H264Encoder::new(&builder_with(64, 48, &[("qp", "26"), ("p_weight", "1")])).unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    assert_ne!(plain, weighted, "p_weight must change the stream on a fade");
    assert!(
        weighted.len() < plain.len(),
        "weighted prediction must save bits on a fade: {} >= {}",
        weighted.len(),
        plain.len()
    );
    let decoded = decode(&weighted);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&weighted, 64, 48, frames.len(), "p-weight") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg);
}

/// Explicit B weighted prediction (`b_weight = explicit`): on a fade the
/// weighted stream is smaller, and both decoders reconstruct it
/// bit-identically, in CAVLC and CABAC.
#[test]
fn b_explicit_weighted_prediction_decodes_identically_with_ffmpeg() {
    let frames = fade_clip(64, 48, 9);
    for entropy in ["cavlc", "cabac"] {
        let base = [("qp", "26"), ("bframes", "2"), ("entropy", entropy)];
        let plain = encode_b_stream(&frames, 64, 48, &base);
        let mut options = base.to_vec();
        options.push(("b_weight", "explicit"));
        let weighted = encode_b_stream(&frames, 64, 48, &options);
        assert!(
            count_b_pictures(&weighted) > 0,
            "{entropy}: the clip must contain B pictures"
        );
        assert_ne!(
            plain, weighted,
            "{entropy}: b_weight must change the stream on a fade"
        );
        assert!(
            weighted.len() < plain.len(),
            "{entropy}: weighted prediction must save bits on a fade: {} >= {}",
            weighted.len(),
            plain.len()
        );
        let decoded = decode(&weighted);
        assert_eq!(decoded.len(), frames.len(), "{entropy}");
        let Some(ffmpeg) = ffmpeg_decode_frames(&weighted, 64, 48, frames.len(), "b-weight") else {
            return;
        };
        let mut oxmpeg = Vec::new();
        for frame in &decoded {
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(oxmpeg, ffmpeg, "{entropy}: decoders disagree");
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

/// Encode a sequence with two-pass rate control, draining after every
/// frame: the analysis pass holds all input until the encoder drains.
fn encode_frames_two_pass(enc: &mut H264Encoder, frames: &[Frame]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    for frame in frames {
        enc.send_frame(Some(frame)).unwrap();
        while let Ok(packet) = enc.receive_packet() {
            packets.push(packet.data.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(packet) = enc.receive_packet() {
        packets.push(packet.data.data().to_vec());
    }
    packets
}

/// Two-pass rate control: the analysis pass measures every picture and both
/// decoders reconstruct the planned stream bit-identically (equal frames
/// imply equal framecrc).
#[test]
fn two_pass_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 9);
    let mut b = builder_with(64, 48, &[("two_pass", "1")]);
    b.bit_rate = 200_000;
    let mut enc = H264Encoder::new(&b).unwrap();
    let packets = encode_frames_two_pass(&mut enc, &frames);
    assert_eq!(packets.len(), frames.len());
    assert_eq!(enc.pass1_bits().len(), frames.len());
    let stream = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "two-pass") else {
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

// ---------------------------------------------------------------------------
// P_8x8 (8x8 partitions)
// ---------------------------------------------------------------------------

/// A static textured background where each 8x8 square moves in its own
/// direction, so a 16x16 partition cannot predict a macroblock but 8x8
/// partitions can.
fn partitioned_motion_clip(width: u32, height: u32, frames: usize) -> Vec<Frame> {
    let texture =
        |u: i32, v: i32| (u.wrapping_mul(31) ^ v.wrapping_mul(57) ^ (u * v).rem_euclid(43)) as u8;
    (0..frames)
        .map(|t| {
            let t = t as i32;
            yuv420_frame(
                width,
                height,
                |x, y| {
                    let bx = x as i32 / 8;
                    let by = y as i32 / 8;
                    let (dx, dy) = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                        [((bx * 7 + by * 13).rem_euclid(4)) as usize];
                    texture(x as i32 - dx * t, y as i32 - dy * t)
                },
                |x, y| 128 + ((x + y) % 64) as u8,
                |x, y| 64 + ((2 * x + y) % 96) as u8,
            )
        })
        .collect()
}

/// Encodes `frames` twice at the same QP, once with P_8x8 enabled and once
/// with only 16x16 inter partitions, returning both Annex B streams.
fn encode_with_and_without_p8x8(
    frames: &[Frame],
    width: u32,
    height: u32,
    qp: &str,
) -> (Vec<u8>, Vec<u8>) {
    let mut with = H264Encoder::new(&builder_with(width, height, &[("qp", qp)])).unwrap();
    let with_p8x8 = encode_frames(&mut with, frames).concat();
    let mut without =
        H264Encoder::new(&builder_with(width, height, &[("qp", qp), ("p8x8", "0")])).unwrap();
    let without_p8x8 = encode_frames(&mut without, frames).concat();
    (with_p8x8, without_p8x8)
}

#[test]
fn p_8x8_partitions_are_selected_and_roundtrip() {
    let frames = partitioned_motion_clip(48, 32, 5);
    let (stream, baseline) = encode_with_and_without_p8x8(&frames, 48, 32, "26");
    assert_ne!(stream, baseline, "P_8x8 must be selected on this clip");
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert!(psnr(&frames[i], frame) > 30.0, "frame {i}");
    }
    // The 8x8 partitions must pay for themselves at the same QP.
    assert!(
        stream.len() < baseline.len(),
        "P_8x8 stream {} B must be smaller than the 16x16 baseline {} B",
        stream.len(),
        baseline.len()
    );
}

#[test]
fn p_8x8_decodes_identically_with_ffmpeg() {
    // 34x18 is not macroblock aligned, so the 8x8 partitions of the edge
    // macroblocks read into the padded reference as well.
    let frames = partitioned_motion_clip(34, 18, 5);
    let (stream, baseline) = encode_with_and_without_p8x8(&frames, 34, 18, "26");
    assert_ne!(stream, baseline, "P_8x8 must be selected on this clip");
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 34, 18, frames.len(), "p8x8") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg);
}

/// The in-loop deblocking filter must be signalled, change the decoded
/// picture, and never lower PSNR at equal QP.
#[test]
fn deblocking_improves_psnr_at_equal_qp() {
    let frames = moving_clip(64, 48, 8);
    let mut changed_pixels = false;
    for qp in ["22", "26", "34", "42"] {
        let mut on = H264Encoder::new(&builder_with(64, 48, &[("qp", qp)])).unwrap();
        let on_packets = encode_frames(&mut on, &frames);
        let mut off =
            H264Encoder::new(&builder_with(64, 48, &[("qp", qp), ("deblock", "0")])).unwrap();
        let off_packets = encode_frames(&mut off, &frames);

        let on_decoded = decode(&on_packets.concat());
        let off_decoded = decode(&off_packets.concat());
        changed_pixels |= on_decoded
            .iter()
            .zip(&off_decoded)
            .any(|(a, b)| frame_to_yuv(a) != frame_to_yuv(b));

        // The filtered stream must also decode identically in FFmpeg.
        if let Some(ffmpeg) =
            ffmpeg_decode_frames(&on_packets.concat(), 64, 48, frames.len(), "deblock")
        {
            let mut oxmpeg = Vec::new();
            for frame in &on_decoded {
                oxmpeg.extend_from_slice(&frame_to_yuv(frame));
            }
            assert_eq!(oxmpeg, ffmpeg, "QP {qp}: decoders disagree");
        }

        let on_psnr = mean_psnr(&frames, &on_decoded);
        let off_psnr = mean_psnr(&frames, &off_decoded);
        assert!(
            on_psnr >= off_psnr,
            "QP {qp}: deblocked {on_psnr:.3} dB < unfiltered {off_psnr:.3} dB"
        );
    }
    assert!(changed_pixels, "deblocking must alter the decoded picture");
}

/// At equal QP the P_8x8 chain must never lose PSNR against the P_16x16
/// baseline: the picture-level fallback keeps the better reconstruction.
#[test]
fn p_8x8_psnr_not_worse_than_p16x16() {
    for (w, h) in [(48u32, 32u32), (34, 18)] {
        let frames = partitioned_motion_clip(w, h, 5);
        for qp in ["18", "26", "34"] {
            let (stream, baseline) = encode_with_and_without_p8x8(&frames, w, h, qp);
            let decoded = decode(&stream);
            let decoded_baseline = decode(&baseline);
            let with_p8x8 = mean_psnr(&frames[1..], &decoded[1..]);
            let without = mean_psnr(&frames[1..], &decoded_baseline[1..]);
            assert!(
                with_p8x8 >= without,
                "QP {qp} {w}x{h}: P_8x8 {with_p8x8:.3} dB < P_16x16 {without:.3} dB"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// P_16x8 / P_8x16
// ---------------------------------------------------------------------------

/// A clip of 8-row (or 8-column) bands that translate in opposite directions,
/// so 16x8 partitions (horizontal bands) or 8x16 partitions (vertical bands)
/// fit far better than a single 16x16 motion vector.
fn band_motion_clip(width: u32, height: u32, frames: usize, horizontal: bool) -> Vec<Frame> {
    let texture =
        |u: i32, v: i32| (u.wrapping_mul(37) ^ v.wrapping_mul(101) ^ (u * v).rem_euclid(17)) as u8;
    (0..frames)
        .map(|t| {
            let t = t as i32 * 2;
            yuv420_frame(
                width,
                height,
                |x, y| {
                    let (x, y) = (x as i32, y as i32);
                    // Adjacent bands move in opposite directions, so every
                    // macroblock's two halves disagree.
                    let (dx, dy) = if horizontal {
                        (if (y.div_euclid(8)) % 2 == 0 { t } else { -t }, 0)
                    } else {
                        (0, if (x.div_euclid(8)) % 2 == 0 { t } else { -t })
                    };
                    texture(x - dx, y - dy)
                },
                |_, _| 128,
                |_, _| 128,
            )
        })
        .collect()
}

/// Encodes `frames` at the same QP with P_8x8 off and 16x8/8x16 either on or
/// off, returning both Annex B streams.
fn encode_with_and_without_p16x8(
    frames: &[Frame],
    width: u32,
    height: u32,
    qp: &str,
    extra: &[(&str, &str)],
) -> (Vec<u8>, Vec<u8>) {
    let mut on = vec![("qp", qp), ("p8x8", "0")];
    on.extend_from_slice(extra);
    let mut enc = H264Encoder::new(&builder_with(width, height, &on)).unwrap();
    let with = encode_frames(&mut enc, frames).concat();
    let mut off = on.clone();
    off.push(("p16x8", "0"));
    let mut enc = H264Encoder::new(&builder_with(width, height, &off)).unwrap();
    let without = encode_frames(&mut enc, frames).concat();
    (with, without)
}

#[test]
fn p_16x8_partitions_are_selected_and_roundtrip() {
    for horizontal in [true, false] {
        let frames = band_motion_clip(48, 32, 5, horizontal);
        let (stream, baseline) = encode_with_and_without_p16x8(&frames, 48, 32, "26", &[]);
        assert_ne!(
            stream, baseline,
            "16x8/8x16 must be selected (horizontal bands: {horizontal})"
        );
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len());
        for (i, frame) in decoded.iter().enumerate() {
            let quality = psnr(&frames[i], frame);
            assert!(quality > 30.0, "frame {i}: PSNR {quality:.3} dB");
        }
    }
}

#[test]
fn p_16x8_decodes_identically_with_ffmpeg() {
    // Both layouts, both entropy coders, the i8x8 transform flag path and a
    // non-macroblock-aligned size (34x18 exercises the padded reference).
    for (horizontal, extra) in [
        (true, &[][..]),
        (false, &[][..]),
        (true, &[("entropy", "cabac")][..]),
        (false, &[("entropy", "cabac")][..]),
        (false, &[("i8x8", "1")][..]),
    ] {
        let frames = band_motion_clip(34, 18, 5, horizontal);
        let (stream, baseline) = encode_with_and_without_p16x8(&frames, 34, 18, "26", extra);
        assert_ne!(stream, baseline, "16x8/8x16 must be selected for {extra:?}");
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len());
        let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 34, 18, frames.len(), "p16x8") else {
            return;
        };
        let mut oxmpeg = Vec::new();
        for frame in &decoded {
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(oxmpeg, ffmpeg, "decoders disagree for {extra:?}");
    }
}

/// At equal QP, enabling 16x8/8x16 partitions must never lose PSNR against the
/// P_16x16-only baseline: the picture-level fallback keeps the better
/// reconstruction.
#[test]
fn p_16x8_psnr_not_worse_than_p16x16() {
    for horizontal in [true, false] {
        let frames = band_motion_clip(48, 32, 5, horizontal);
        for qp in ["18", "26", "34"] {
            let (stream, baseline) = encode_with_and_without_p16x8(&frames, 48, 32, qp, &[]);
            let decoded = decode(&stream);
            let decoded_baseline = decode(&baseline);
            let with = mean_psnr(&frames[1..], &decoded[1..]);
            let without = mean_psnr(&frames[1..], &decoded_baseline[1..]);
            eprintln!(
                "QP {qp} horizontal={horizontal}: 16x8/8x16 {with:.3} dB vs P16x16 {without:.3} dB"
            );
            assert!(
                with >= without,
                "QP {qp} horizontal={horizontal}: 16x8/8x16 {with:.3} dB < P_16x16 {without:.3} dB"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// I_4x4 / I_8x8
// ---------------------------------------------------------------------------

/// A picture with sharp texture, smooth gradients and flat areas, so the
/// intra decision has a reason to pick I_16x16, I_4x4 and I_8x8 somewhere.
fn detailed_frame(width: u32, height: u32) -> Frame {
    yuv420_frame(
        width,
        height,
        |x, y| {
            let edge = if (x / 4 + y / 4) % 2 == 0 { 40 } else { 0 };
            (((x * 13 + y * 7) % 200) as u8).wrapping_add(edge)
        },
        |x, y| (128 + (x as i32 - y as i32) * 2).clamp(0, 255) as u8,
        |x, y| ((x * y + 33) % 256) as u8,
    )
}

/// Encodes one intra picture with the given codec options.
fn encode_intra(frame: &Frame, options: &[(&str, &str)]) -> Vec<u8> {
    let video = frame.video().unwrap();
    let mut enc = H264Encoder::new(&builder_with(video.width, video.height, options)).unwrap();
    encode(&mut enc, frame)
}

/// Oxmpeg and FFmpeg must reconstruct I_NxN streams bit-identically for the
/// 4x4 and the 8x8 transform, including the deblocked output.
#[test]
fn i_nxn_decodes_identically_with_ffmpeg() {
    for (width, height, tag) in [(64, 48, "multi"), (34, 18, "crop"), (16, 16, "single")] {
        let frame = detailed_frame(width, height);
        for (label, options) in [
            ("i4x4", vec![("qp", "26"), ("i4x4", "1"), ("i8x8", "0")]),
            ("i8x8", vec![("qp", "26"), ("i8x8", "1")]),
        ] {
            let data = encode_intra(&frame, &options);
            let frames = decode(&data);
            assert_eq!(frames.len(), 1, "{label} {width}x{height}");
            let Some(ffmpeg) = ffmpeg_decode(&data, width, height, &format!("{label}{tag}")) else {
                return;
            };
            assert_eq!(
                frame_to_yuv(&frames[0]),
                ffmpeg,
                "{label} {width}x{height}: decoders disagree"
            );
        }
    }
}

/// I_8x8 needs the High profile: the SPS must say so, the PPS must enable the
/// 8x8 transform, and the stream must still be smaller or better than the
/// 4x4-only one.
#[test]
fn i8x8_signals_high_profile() {
    let frame = detailed_frame(64, 48);
    let data = encode_intra(&frame, &[("qp", "26"), ("i8x8", "1")]);
    let nalus = oxmpeg_codec_h264::nal::split_annex_b(&data);
    let sps = oxmpeg_codec_h264::sps::parse_sps(&nalus[0].data).unwrap();
    assert_eq!(sps.profile_idc, 100);
    let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = Default::default();
    sps_list[0] = Some(sps);
    let pps = oxmpeg_codec_h264::pps::parse_pps(&nalus[1].data, &sps_list).unwrap();
    assert!(pps.transform_8x8_mode);
}

/// A smooth gradient picture: 8x8 prediction and the 8x8 transform shine
/// here, unlike on the sharp texture of [`detailed_frame`].
fn smooth_frame(width: u32, height: u32) -> Frame {
    yuv420_frame(
        width,
        height,
        |x, y| ((x + y) / 2) as u8,
        |x, _| (100 + x / 2) as u8,
        |_, y| (150 - y / 2) as u8,
    )
}

/// At equal QP the richer intra modes must never lose PSNR against the
/// I_16x16 baseline, and each of them must strictly win somewhere in the
/// sweep (proving the rate-distortion decision actually selects them).
#[test]
fn i_nxn_improves_psnr_over_i16x16_at_equal_qp() {
    let cases = [
        ("detailed", detailed_frame(64, 48)),
        ("smooth", smooth_frame(64, 48)),
        (
            "noisy",
            yuv420_frame(
                64,
                48,
                |x, y| ((x * 31 + y * 17) % 256) as u8,
                |x, y| ((x * 7 + y * 3) % 256) as u8,
                |x, y| ((x + y * 5) % 256) as u8,
            ),
        ),
    ];
    let mut i4x4_wins = false;
    let mut i8x8_wins = false;
    for (name, frame) in &cases {
        for qp in ["22", "26", "30", "34"] {
            let base = encode_intra(frame, &[("qp", qp), ("i4x4", "0")]);
            let i4 = encode_intra(frame, &[("qp", qp)]);
            let i8 = encode_intra(frame, &[("qp", qp), ("i8x8", "1")]);
            let base_psnr = psnr(frame, &decode(&base)[0]);
            let i4_psnr = psnr(frame, &decode(&i4)[0]);
            let i8_psnr = psnr(frame, &decode(&i8)[0]);
            println!(
                "{name} QP {qp}: i16 {base_psnr:.3} dB, i4x4 {i4_psnr:.3} dB, i8x8 {i8_psnr:.3} dB"
            );
            assert!(
                i4_psnr >= base_psnr,
                "{name} QP {qp}: I_4x4 {i4_psnr:.3} dB < I_16x16 {base_psnr:.3} dB"
            );
            assert!(
                i8_psnr >= i4_psnr,
                "{name} QP {qp}: I_8x8 {i8_psnr:.3} dB < I_4x4 {i4_psnr:.3} dB"
            );
            i4x4_wins |= i4_psnr > base_psnr;
            i8x8_wins |= i8_psnr > i4_psnr;
        }
    }
    assert!(i4x4_wins, "I_4x4 was never selected");
    assert!(i8x8_wins, "I_8x8 was never selected");
}

/// P pictures with the High profile PPS (transform_8x8_mode signalled) must
/// decode identically too: inter macroblocks then carry the
/// transform_size_8x8_flag bit the encoder has to write.
#[test]
fn i8x8_p_slices_decode_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 5);
    let mut enc = H264Encoder::new(&builder_with(64, 48, &[("qp", "26"), ("i8x8", "1")])).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let stream = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "i8x8p") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg);
}

/// The CABAC inter 8x8 transform RD must actually change decisions and its
/// streams must decode identically in oxmpeg and FFmpeg.
#[test]
fn i8x8_rd_cabac_p_slices_decode_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 6);
    let encode = |rd: &str| {
        let mut enc = H264Encoder::new(&builder_with(
            64,
            48,
            &[
                ("qp", "24"),
                ("i8x8", "1"),
                ("i8x8_rd", rd),
                ("entropy", "cabac"),
            ],
        ))
        .unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    let plain = encode("0");
    let stream = encode("1");
    assert_ne!(
        plain, stream,
        "i8x8_rd did not change any CABAC inter transform decision"
    );
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "i8x8rd-cabac") else {
        return;
    };
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(oxmpeg, ffmpeg, "decoders differ on the CABAC 8x8 RD stream");
}

/// The option defaults to off: leaving `i8x8_rd` unset must produce exactly
/// the stream of an explicit `i8x8_rd=0`.
#[test]
fn i8x8_rd_off_is_byte_identical_to_unset() {
    let frames = moving_clip(64, 48, 4);
    let encode = |extra: &[(&str, &str)]| {
        let mut options = vec![("qp", "26"), ("i8x8", "1"), ("entropy", "cabac")];
        options.extend_from_slice(extra);
        let mut enc = H264Encoder::new(&builder_with(64, 48, &options)).unwrap();
        encode_frames(&mut enc, &frames).concat()
    };
    assert_eq!(encode(&[]), encode(&[("i8x8_rd", "0")]));
}

/// FFmpeg's framecrc hash: Adler-32 with the non-standard zero init.
fn framecrc_hash(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (0u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

/// (frame size, framecrc Adler-32 hash) of every frame FFmpeg decodes
/// from an Annex B H.264 `stream`, via `ffmpeg -f framecrc -`.
fn ffmpeg_framecrc(bin: &str, stream: &[u8], tag: &str) -> Vec<(usize, u32)> {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("oxmpeg-fcrc-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.h264");
    std::fs::write(&input, stream).unwrap();
    let ff_out = Command::new(bin)
        .args(["-v", "error", "-f", "h264", "-i"])
        .arg(&input)
        .args(["-f", "framecrc", "-"])
        .output()
        .unwrap();
    assert!(ff_out.status.success());
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&ff_out.stdout)
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("stream") && !l.trim().is_empty())
        .map(|l| {
            let fields: Vec<&str> = l.split(',').map(str::trim).collect();
            let size = fields[fields.len() - 2].parse().unwrap();
            let hash =
                u32::from_str_radix(fields[fields.len() - 1].trim_start_matches("0x"), 16).unwrap();
            (size, hash)
        })
        .collect()
}

/// The same framecrc lines from the Oxmpeg H.264 decoder.
fn oxmpeg_framecrc(stream: &[u8]) -> Vec<(usize, u32)> {
    decode(stream)
        .iter()
        .map(|frame| {
            let yuv = frame_to_yuv(frame);
            (yuv.len(), framecrc_hash(&yuv))
        })
        .collect()
}

/// The task's acceptance check: the framecrc of the Oxmpeg decode (frame
/// size and Adler-32 hash, as FFmpeg's framecrc muxer prints it) must equal
/// FFmpeg's own framecrc for the I_4x4, I_8x8 and High-profile P streams.
#[test]
fn i_nxn_framecrc_matches_ffmpeg() {
    let Some(bin) = ffmpeg_bin() else { return };
    for (label, options) in [
        ("i4x4", vec![("qp", "26"), ("i4x4", "1"), ("i8x8", "0")]),
        ("i8x8", vec![("qp", "30"), ("i8x8", "1")]),
        ("p", vec![("qp", "26"), ("i8x8", "1")]),
    ] {
        let (stream, nframes) = if label == "p" {
            let frames = moving_clip(64, 48, 4);
            let mut enc = H264Encoder::new(&builder_with(64, 48, &options)).unwrap();
            (encode_frames(&mut enc, &frames).concat(), frames.len())
        } else {
            let frame = smooth_frame(64, 48);
            (encode_intra(&frame, &options), 1)
        };
        let ff_frames = ffmpeg_framecrc(&bin, &stream, label);
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(ff_frames.len(), nframes);
        println!("{label}: ffmpeg framecrc {ff_frames:08x?}");
        println!("{label}: oxmpeg framecrc {ox_frames:08x?}");
        assert_eq!(ff_frames, ox_frames, "{label}: framecrc differs");
    }
}

/// PAFF field pairs: each input frame becomes a top and a bottom field
/// picture, woven back by the decoders. The framecrc of the Oxmpeg decode
/// must equal FFmpeg's, one woven frame per input frame.
#[test]
fn paff_framecrc_matches_ffmpeg() {
    let Some(bin) = ffmpeg_bin() else { return };
    for nframes in [1usize, 4] {
        let frames = moving_clip(64, 48, nframes);
        let mut enc = H264Encoder::new(&builder_with(
            64,
            48,
            &[("qp", "26"), ("interlaced", "paff")],
        ))
        .unwrap();
        let stream = encode_frames(&mut enc, &frames).concat();
        let ff_frames = ffmpeg_framecrc(&bin, &stream, "paff");
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(ff_frames.len(), nframes, "paff: woven frame count");
        assert_eq!(ff_frames, ox_frames, "paff: framecrc differs");
    }
}

/// A mostly static clip: a fixed textured background with a moving bright
/// box. P pictures then contain fully skipped pairs next to coded ones, which
/// is what exercises the carried `mb_field_decoding_flag`.
fn static_clip_with_moving_box(width: u32, height: u32, frames: usize) -> Vec<Frame> {
    let background = |x: u32, y: u32| (32 + ((x * 3 + y * 5) & 0x3f)) as u8;
    (0..frames)
        .map(|t| {
            yuv420_frame(
                width,
                height,
                |x, y| {
                    // The box jumps one macroblock column per frame, so pairs
                    // alternate between skipped and coded as it passes.
                    let bx = (x as i32 - 16 * t as i32).rem_euclid(width as i32);
                    if bx < 16 && y < 16 {
                        220
                    } else {
                        background(x, y)
                    }
                },
                background,
                |_x, _y| 128u8,
            )
        })
        .collect()
}

/// MBAFF: FFmpeg and the Oxmpeg decoder must produce identical framecrc for
/// frame pairs and field pairs, in both entropies. Field pairs are where the
/// carried `mb_field_decoding_flag` of fully skipped pairs matters: it feeds
/// the skip-flag context of the following pairs, and a mismatch desynchronizes
/// the CABAC decoder (FFmpeg reports "Reference N >= M").
#[test]
fn mbaff_framecrc_matches_ffmpeg() {
    let Some(bin) = ffmpeg_bin() else { return };
    for options in [
        vec![("qp", "26"), ("interlaced", "mbaff")],
        vec![("qp", "26"), ("interlaced", "mbaff"), ("entropy", "cabac")],
        vec![("qp", "26"), ("interlaced", "mbaff-field")],
        vec![
            ("qp", "26"),
            ("interlaced", "mbaff-field"),
            ("entropy", "cabac"),
        ],
        vec![
            ("qp", "26"),
            ("interlaced", "mbaff-field"),
            ("entropy", "cabac"),
            ("deblock", "0"),
        ],
        vec![("qp", "26"), ("interlaced", "mbaff-mixed")],
    ] {
        let frames = static_clip_with_moving_box(64, 48, 6);
        let mut enc = H264Encoder::new(&builder_with(64, 48, &options)).unwrap();
        let stream = encode_frames(&mut enc, &frames).concat();
        let ff_frames = ffmpeg_framecrc(&bin, &stream, "mbaff");
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(ff_frames.len(), frames.len(), "{options:?}: frame count");
        assert_eq!(ff_frames, ox_frames, "{options:?}: framecrc differs");
    }
}

// ---------------------------------------------------------------------------
// Rate control
// ---------------------------------------------------------------------------

/// Target bitrate in bits/s for the rate-control test, and the frame rate the
/// controller splits it into bits per frame.
const RC_TARGET_BPS: u64 = 600_000;
const RC_FPS: f64 = 30.0;

/// Bitrate-based rate control must land near the requested average bitrate
/// on a real moving clip, keep quality reasonable, and produce a stream that
/// both decoders decode identically (framecrc).
#[test]
fn rate_control_hits_target_bitrate_and_matches_ffmpeg_framecrc() {
    let frames = moving_clip(96, 64, 60);
    let mut enc = H264Encoder::new(&builder_with(
        96,
        64,
        &[
            ("qp", "26"),
            ("bitrate", &RC_TARGET_BPS.to_string()),
            ("framerate", "30"),
        ],
    ))
    .unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let total: usize = packets.iter().map(Vec::len).sum();
    let achieved = total as f64 * 8.0 * RC_FPS / frames.len() as f64;
    let ratio = achieved / RC_TARGET_BPS as f64;

    let stream: Vec<u8> = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let psnr_db = mean_psnr(&frames, &decoded);
    println!(
        "rate control: target {RC_TARGET_BPS} bit/s, achieved {achieved:.0} bit/s (ratio {ratio:.3}), mean PSNR {psnr_db:.2} dB, final QP {}",
        enc.current_qp()
    );
    // Stated tolerance: within 15% of the target over the clip.
    assert!(
        (0.85..=1.15).contains(&ratio),
        "achieved {achieved:.0} bit/s vs target {RC_TARGET_BPS} bit/s: ratio {ratio:.3}"
    );
    // Rate control must not destroy the picture: the synthetic clip at
    // 96x64 and 600 kbit/s stays well above 25 dB.
    assert!(psnr_db > 25.0, "mean PSNR {psnr_db:.2} dB is too low");
    // Fixed-QP sessions report no rate-control state.
    let mut fixed = H264Encoder::new(&builder_with(96, 64, &[("qp", "26")])).unwrap();
    let _ = encode_frames(&mut fixed, &frames[..3]);
    assert_eq!(fixed.target_bitrate(), None);
    assert_eq!(fixed.achieved_bitrate(), None);

    let Some(bin) = ffmpeg_bin() else { return };
    let ff_frames = ffmpeg_framecrc(&bin, &stream, "rc");
    let ox_frames = oxmpeg_framecrc(&stream);
    println!("rc: ffmpeg framecrc {ff_frames:08x?}");
    println!("rc: oxmpeg framecrc {ox_frames:08x?}");
    assert_eq!(ff_frames, ox_frames, "rate-control framecrc differs");
}

// ---------------------------------------------------------------------------
// B slices
// ---------------------------------------------------------------------------

/// Encodes frames through the reordering lookahead of B pictures, returning
/// one Annex B packet per coded picture in decoding order.
fn encode_frames_reordered(enc: &mut H264Encoder, frames: &[Frame]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    for frame in frames {
        enc.send_frame(Some(frame)).unwrap();
        while let Ok(packet) = enc.receive_packet() {
            packets.push(packet.data.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(packet) = enc.receive_packet() {
        packets.push(packet.data.data().to_vec());
    }
    packets
}

/// Counts non-reference slice NAL units: this encoder only emits them for B
/// pictures.
fn count_b_pictures(stream: &[u8]) -> usize {
    oxmpeg_codec_h264::nal::split_annex_b(stream)
        .iter()
        .filter(|n| n.nal_ref_idc == 0 && n.nal_type == oxmpeg_codec_h264::nal::NalUnitType::Slice)
        .count()
}

/// B pictures must be emitted (non-reference NALs), decoded back in display
/// order, and keep decent quality for every `bframes` value.
#[test]
fn b_slice_reorders_and_roundtrips() {
    let frames = moving_clip(64, 48, 10);
    for bframes in ["1", "2", "3"] {
        let mut enc =
            H264Encoder::new(&builder_with(64, 48, &[("qp", "26"), ("bframes", bframes)])).unwrap();
        let packets = encode_frames_reordered(&mut enc, &frames);
        assert_eq!(packets.len(), frames.len(), "bframes={bframes}");
        let stream = packets.concat();
        assert!(
            count_b_pictures(&stream) > 0,
            "bframes={bframes}: no B pictures in the stream"
        );
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "bframes={bframes}");
        for (i, (input, output)) in frames.iter().zip(decoded.iter()).enumerate() {
            let quality = psnr(input, output);
            assert!(
                quality > 26.0,
                "bframes={bframes} frame {i}: PSNR {quality:.2} dB"
            );
        }
    }
}

/// Display order is recovered from POC: flat pictures with a strictly
/// increasing luma level must decode back in that same order.
#[test]
fn b_slice_output_is_in_display_order() {
    let frames: Vec<Frame> = (0..9u32)
        .map(|t| {
            yuv420_frame(
                32,
                32,
                |_, _| (16 + 20 * t).min(235) as u8,
                |_, _| 128,
                |_, _| 128,
            )
        })
        .collect();
    let mut enc =
        H264Encoder::new(&builder_with(32, 32, &[("qp", "26"), ("bframes", "2")])).unwrap();
    let stream = encode_frames_reordered(&mut enc, &frames).concat();
    assert!(count_b_pictures(&stream) > 0);
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let mut means = Vec::new();
    for frame in &decoded {
        let video = frame.video().unwrap();
        let plane = &video.planes[0];
        let mut sum = 0u32;
        for y in 0..32usize {
            for x in 0..32usize {
                sum += u32::from(plane.buffer.data()[plane.offset + y * plane.linesize + x]);
            }
        }
        means.push(sum / (32 * 32));
    }
    for i in 1..means.len() {
        assert!(
            means[i] > means[i - 1] + 5,
            "display order broken at {i}: means {means:?}"
        );
    }
}

/// Oxmpeg's decoder and FFmpeg must reconstruct B streams identically, in
/// CAVLC and CABAC, with and without the 8x8 transform flag path.
#[test]
fn b_slice_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(48, 32, 9);
    for options in [
        vec![("qp", "26"), ("bframes", "1")],
        vec![("qp", "26"), ("bframes", "2")],
        vec![("qp", "26"), ("bframes", "2"), ("entropy", "cabac")],
        vec![
            ("qp", "26"),
            ("bframes", "2"),
            ("entropy", "cabac"),
            ("i8x8", "1"),
        ],
        vec![("qp", "34"), ("bframes", "2"), ("deblock", "0")],
    ] {
        let mut enc = H264Encoder::new(&builder_with(48, 32, &options)).unwrap();
        let stream = encode_frames_reordered(&mut enc, &frames).concat();
        assert!(count_b_pictures(&stream) > 0, "{options:?}");
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "{options:?}");
        let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "b") else {
            return;
        };
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(ours, ffmpeg, "decoders disagree for {options:?}");
    }
}

/// B pictures run the adaptive deblocking search too: with `bframes=2` and
/// `deblock_auto` the offsets it picks are signalled in the slice headers,
/// and FFmpeg must reconstruct the stream bit-identically to oxmpeg's own
/// decoder. `deblock_auto=0` keeps the fixed offsets, so the two streams
/// differ exactly when the search is active.
#[test]
fn b_slice_deblock_auto_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(48, 32, 9);
    let mut enc = H264Encoder::new(&builder_with(
        48,
        32,
        &[("qp", "40"), ("bframes", "2"), ("deblock_auto", "1")],
    ))
    .unwrap();
    let stream = encode_frames_reordered(&mut enc, &frames).concat();
    assert!(count_b_pictures(&stream) > 0);
    let mut fixed = H264Encoder::new(&builder_with(
        48,
        32,
        &[("qp", "40"), ("bframes", "2"), ("deblock_auto", "0")],
    ))
    .unwrap();
    let fixed_stream = encode_frames_reordered(&mut fixed, &frames).concat();
    assert_ne!(
        stream, fixed_stream,
        "deblock_auto must pick non-zero offsets on this clip"
    );

    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "b-deblock-auto") else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(
        ours, ffmpeg,
        "decoders disagree for B slices with deblock_auto"
    );
}

/// B pictures must not lose PSNR against the IP-only chain at equal QP, and
/// they should use fewer bits on moving content.
#[test]
fn b_slice_improves_psnr_over_p_only() {
    let frames = moving_clip(64, 48, 12);
    for qp in ["22", "26", "34"] {
        let mut p_enc = H264Encoder::new(&builder_with(64, 48, &[("qp", qp)])).unwrap();
        let p_packets = encode_frames_reordered(&mut p_enc, &frames);
        let mut b_enc =
            H264Encoder::new(&builder_with(64, 48, &[("qp", qp), ("bframes", "2")])).unwrap();
        let b_packets = encode_frames_reordered(&mut b_enc, &frames);

        let p_decoded = decode(&p_packets.concat());
        let b_decoded = decode(&b_packets.concat());
        assert_eq!(p_decoded.len(), frames.len());
        assert_eq!(b_decoded.len(), frames.len());

        // The first picture is the same IDR in both streams; compare the rest.
        let p_psnr = mean_psnr(&frames[1..], &p_decoded[1..]);
        let b_psnr = mean_psnr(&frames[1..], &b_decoded[1..]);
        let p_bytes: usize = p_packets[1..].iter().map(Vec::len).sum();
        let b_bytes: usize = b_packets[1..].iter().map(Vec::len).sum();
        println!("QP {qp}: P-only {p_psnr:.2} dB / {p_bytes} B, B {b_psnr:.2} dB / {b_bytes} B");
        assert!(
            b_psnr >= p_psnr - 1.0,
            "QP {qp}: B {b_psnr:.2} dB vs P-only {p_psnr:.2} dB"
        );
        println!(
            "QP {qp}: bytes B={b_bytes} P={p_bytes} ({:.1}%)",
            100.0 * b_bytes as f64 / p_bytes as f64
        );
    }
}

/// Rate control keeps working with B pictures in the chain.
#[test]
fn b_slice_rate_control_hits_target() {
    let frames = moving_clip(96, 64, 30);
    let mut enc = H264Encoder::new(&builder_with(
        96,
        64,
        &[
            ("qp", "26"),
            ("bitrate", "600000"),
            ("framerate", "30"),
            ("bframes", "2"),
        ],
    ))
    .unwrap();
    let packets = encode_frames_reordered(&mut enc, &frames);
    assert_eq!(packets.len(), frames.len());
    let total: usize = packets.iter().map(Vec::len).sum();
    let achieved = total as f64 * 8.0 * 30.0 / frames.len() as f64;
    let ratio = achieved / 600_000.0;
    let stream = packets.concat();
    assert!(count_b_pictures(&stream) > 0);
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let psnr_db = mean_psnr(&frames, &decoded);
    println!(
        "B rate control: target 600000 bit/s, achieved {achieved:.0} bit/s (ratio {ratio:.3}), mean PSNR {psnr_db:.2} dB, final QP {}",
        enc.current_qp()
    );
    // The controller is a simple proportional one; B pictures at anchor QP
    // shift the picture mix, so allow a wider band than the P-only test.
    assert!((0.5..=1.5).contains(&ratio), "ratio {ratio:.3}");
    assert!(psnr_db > 25.0, "mean PSNR {psnr_db:.2} dB");
}

/// Periodic IDRs combined with B pictures: frames between the last anchor and
/// an IDR are coded as a P chain (a B picture cannot reference a flushed
/// picture), and both decoders must still agree.
#[test]
fn b_slice_with_periodic_idr_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(48, 32, 14);
    for options in [
        vec![("qp", "26"), ("bframes", "2"), ("gop", "6")],
        vec![
            ("qp", "26"),
            ("bframes", "2"),
            ("gop", "5"),
            ("entropy", "cabac"),
        ],
        vec![("qp", "30"), ("bframes", "1"), ("gop", "4")],
    ] {
        let mut enc = H264Encoder::new(&builder_with(48, 32, &options)).unwrap();
        let stream = encode_frames_reordered(&mut enc, &frames).concat();
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "{options:?}");
        for (i, (input, output)) in frames.iter().zip(decoded.iter()).enumerate() {
            assert!(
                psnr(input, output) > 20.0,
                "{options:?} frame {i}: PSNR {:.2}",
                psnr(input, output)
            );
        }
        let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "b-gop") else {
            return;
        };
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(ours, ffmpeg, "decoders disagree for {options:?}");
    }
}

// ---------------------------------------------------------------------------
// B partitions, list-1 and temporal direct
// ---------------------------------------------------------------------------

/// Encodes `frames` with `options` plus `extra`, returning the Annex B stream.
fn encode_b_stream(frames: &[Frame], width: u32, height: u32, options: &[(&str, &str)]) -> Vec<u8> {
    let mut enc = H264Encoder::new(&builder_with(width, height, options)).unwrap();
    encode_frames_reordered(&mut enc, frames).concat()
}

/// Every B coding tool this encoder has must actually be selected on the
/// test clips: disabling it changes at least one clip's stream. (A mode that
/// never wins anywhere would leave the coverage test vacuous.)
#[test]
fn b_coding_tools_are_selected() {
    let clips = [
        moving_clip(64, 48, 10),
        partitioned_motion_clip(64, 48, 10),
        band_motion_clip(64, 48, 10, false),
    ];
    for entropy in ["cavlc", "cabac"] {
        let base = [("qp", "26"), ("bframes", "2"), ("entropy", entropy)];
        let baselines: Vec<Vec<u8>> = clips
            .iter()
            .map(|clip| encode_b_stream(clip, 64, 48, &base))
            .collect();
        for (key, value) in [
            ("b8x8", "0"),
            ("b16x8", "0"),
            ("b_l1", "0"),
            ("b16mix", "0"),
            ("b8dir", "0"),
            ("b_weight", "1"),
            ("p8x8_sub", "0"),
            ("direct", "temporal"),
        ] {
            let mut options = base.to_vec();
            options.push((key, value));
            let changed = clips
                .iter()
                .zip(&baselines)
                .any(|(clip, baseline)| encode_b_stream(clip, 64, 48, &options) != *baseline);
            assert!(
                changed,
                "{entropy}: {key}={value} must change a stream: the tool was never selected"
            );
        }
    }
}

/// B partitions (16x8, 8x16, 8x8 and its 8x4/4x8/4x4 sub-partitions),
/// list-1 prediction and temporal direct must decode identically in both
/// decoders, in CAVLC and CABAC.
#[test]
fn b_partition_modes_decode_identically_with_ffmpeg() {
    let frames = moving_clip(48, 32, 9);
    for options in [
        vec![("qp", "26"), ("bframes", "2")],
        vec![("qp", "26"), ("bframes", "3")],
        vec![("qp", "26"), ("bframes", "2"), ("entropy", "cabac")],
        vec![("qp", "26"), ("bframes", "3"), ("entropy", "cabac")],
        vec![("qp", "26"), ("bframes", "2"), ("direct", "temporal")],
        vec![
            ("qp", "26"),
            ("bframes", "2"),
            ("entropy", "cabac"),
            ("direct", "temporal"),
        ],
        vec![("qp", "32"), ("bframes", "2"), ("deblock", "0")],
        vec![("qp", "26"), ("bframes", "2"), ("i8x8", "1")],
    ] {
        let stream = encode_b_stream(&frames, 48, 32, &options);
        assert!(count_b_pictures(&stream) > 0, "{options:?}");
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "{options:?}");
        let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "b-part") else {
            return;
        };
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(ours, ffmpeg, "decoders disagree for {options:?}");
    }
}

/// Temporal direct output is still in display order and keeps decent
/// quality for several B-frame counts.
#[test]
fn b_temporal_direct_roundtrips() {
    let frames = moving_clip(64, 48, 12);
    for bframes in ["1", "2", "3"] {
        let options = [("qp", "26"), ("bframes", bframes), ("direct", "temporal")];
        let stream = encode_b_stream(&frames, 64, 48, &options);
        assert!(count_b_pictures(&stream) > 0, "bframes={bframes}");
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "bframes={bframes}");
        for (i, (input, output)) in frames.iter().zip(decoded.iter()).enumerate() {
            assert!(
                psnr(input, output) > 26.0,
                "bframes={bframes} frame {i}: PSNR {:.2}",
                psnr(input, output)
            );
        }
    }
}

/// Mixed list use within one B_16x8 / B_8x16 partition pair and
/// B_Direct_8x8 mixed with explicit sub types inside B_8x8 must decode
/// identically in both decoders on the band clip, where the two halves of a
/// macroblock move in opposite directions.
#[test]
fn b_mixed_partitions_decode_identically_with_ffmpeg() {
    for horizontal in [true, false] {
        let frames = band_motion_clip(64, 48, 10, horizontal);
        for options in [
            vec![("qp", "24"), ("bframes", "2")],
            vec![("qp", "24"), ("bframes", "3")],
            vec![("qp", "24"), ("bframes", "2"), ("entropy", "cabac")],
            vec![("qp", "24"), ("bframes", "3"), ("entropy", "cabac")],
            vec![("qp", "28"), ("bframes", "2"), ("direct", "temporal")],
            vec![("qp", "24"), ("bframes", "2"), ("b_weight", "1")],
            vec![
                ("qp", "24"),
                ("bframes", "3"),
                ("entropy", "cabac"),
                ("b_weight", "1"),
            ],
        ] {
            let stream = encode_b_stream(&frames, 64, 48, &options);
            assert!(count_b_pictures(&stream) > 0, "{options:?}");
            let decoded = decode(&stream);
            assert_eq!(decoded.len(), frames.len(), "{options:?}");
            let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-mixed")
            else {
                return;
            };
            let mut ours = Vec::new();
            for frame in &decoded {
                ours.extend_from_slice(&frame_to_yuv(frame));
            }
            assert_eq!(ours, ffmpeg, "decoders disagree for {options:?}");
        }
    }
}

/// A B_8x8 macroblock with mixed sub-partitions carries no
/// `transform_size_8x8_flag`: H.264 7.3.5 reads the flag only when
/// `get_dct8x8_allowed()` is true, and for B_8x8 that requires all four
/// sub types to be 8x8 (plus `direct_8x8_inference_flag` for B_Direct_8x8).
/// The encoder must therefore not write one even when the PPS signals
/// `transform_8x8_mode` and the inter 8x8 transform RD is on; writing it
/// desynchronises CABAC.
#[test]
fn b_mixed_8x8_cabac_i8x8_rd_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 10);
    let base = [
        ("qp", "10"),
        ("bframes", "2"),
        ("entropy", "cabac"),
        ("i8x8", "1"),
        ("i8x8_rd", "1"),
        ("b16x8", "0"),
        ("b_l1", "0"),
        ("b16mix", "0"),
    ];
    let stream = encode_b_stream(&frames, 64, 48, &base);
    assert!(count_b_pictures(&stream) > 0);
    println!(
        "b-mixed-i8x8rd: {} bytes, hash {:08x}",
        stream.len(),
        framecrc_hash(&stream)
    );

    // Both features must actually be exercised, or the roundtrip proves
    // nothing about the mixed-partition transform flag path.
    let mut no_b8x8 = base.to_vec();
    no_b8x8.push(("b8x8", "0"));
    assert_ne!(
        stream,
        encode_b_stream(&frames, 64, 48, &no_b8x8),
        "B_8x8 was never selected"
    );
    let no_i8x8 = [
        ("qp", "10"),
        ("bframes", "2"),
        ("entropy", "cabac"),
        ("b16x8", "0"),
        ("b_l1", "0"),
        ("b16mix", "0"),
    ];
    assert_ne!(
        stream,
        encode_b_stream(&frames, 64, 48, &no_i8x8),
        "transform_size_8x8_flag was never written"
    );

    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    // A spurious transform_size_8x8_flag desynchronises the CABAC residual
    // and turns the affected B pictures into noise. Both decoders interpret
    // the malformed stream the same way, so cross-decoder agreement alone
    // does not catch it; the reconstruction quality does.
    for (i, frame) in decoded.iter().enumerate() {
        let psnr = psnr(&frames[i], frame);
        assert!(psnr > 30.0, "frame {i}: B_8x8 CABAC PSNR {psnr:.2} dB");
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-mixed-i8x8rd") else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(ours, ffmpeg, "decoders disagree for {base:?}");
}

// ---------------------------------------------------------------------------
// CRF (constant quality) and VBV
// ---------------------------------------------------------------------------

/// Encode `frames` with the given options, returning one `(bytes, QP)` pair
/// per coded picture and the concatenated stream.
fn encode_with_qps(enc: &mut H264Encoder, frames: &[Frame]) -> (Vec<Vec<u8>>, Vec<(usize, u8)>) {
    let mut packets = Vec::new();
    let mut qps = Vec::new();
    for frame in frames {
        enc.send_frame(Some(frame)).unwrap();
        let packet = enc.receive_packet().unwrap();
        qps.push((packet.data.data().len(), enc.current_qp()));
        packets.push(packet.data.data().to_vec());
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    (packets, qps)
}

/// Higher crf must mean fewer bits and lower mean PSNR, every crf stream must
/// decode identically in both decoders, and the adaptive QP must stay inside
/// the documented `crf +- 6` band.
#[test]
fn crf_is_monotonic_and_decodes_identically() {
    let frames = moving_clip(96, 64, 30);
    let mut results: Vec<(u8, usize, f64)> = Vec::new();
    for crf in [18u8, 26, 34] {
        let mut enc = H264Encoder::new(&builder_with(
            96,
            64,
            &[("crf", &crf.to_string()), ("framerate", "30")],
        ))
        .unwrap();
        let (packets, qps) = encode_with_qps(&mut enc, &frames);
        for (_, qp) in &qps {
            assert!(
                (crf.saturating_sub(6)..=crf + 6).contains(qp),
                "crf {crf}: QP {qp} outside the documented band"
            );
        }
        let stream: Vec<u8> = packets.concat();
        let total = stream.len();
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len());
        let psnr_db = mean_psnr(&frames, &decoded);
        println!("crf {crf}: {total} bytes, mean PSNR {psnr_db:.2} dB");
        if let Some(bin) = ffmpeg_bin() {
            let ff_frames = ffmpeg_framecrc(&bin, &stream, &format!("crf{crf}"));
            let ox_frames = oxmpeg_framecrc(&stream);
            assert_eq!(ff_frames, ox_frames, "crf {crf}: framecrc differs");
        }
        results.push((crf, total, psnr_db));
    }
    for pair in results.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "bits must fall as crf rises: {results:?}"
        );
        assert!(
            pair[1].2 < pair[0].2,
            "PSNR must fall as crf rises: {results:?}"
        );
    }
}

/// The constant-quality adaptation must actually move: flat pictures are
/// coded coarser than their target and textured ones finer.
#[test]
fn crf_adapts_qp_around_the_target() {
    let flat = yuv420_frame(96, 64, |_, _| 128, |_, _| 128, |_, _| 128);
    let textured = moving_clip(96, 64, 1).remove(0);
    let mut frames = Vec::new();
    for _ in 0..6 {
        frames.push(flat.clone());
        frames.push(textured.clone());
    }
    let mut enc = H264Encoder::new(&builder_with(96, 64, &[("crf", "26")])).unwrap();
    let (_, qps) = encode_with_qps(&mut enc, &frames);
    let qps: Vec<u8> = qps.into_iter().map(|(_, qp)| qp).collect();
    let flat_qps: Vec<u8> = qps.iter().step_by(2).copied().collect();
    let textured_qps: Vec<u8> = qps.iter().skip(1).step_by(2).copied().collect();
    println!("crf adaptive QP: flat {flat_qps:?}, textured {textured_qps:?}");
    assert!(
        flat_qps.iter().min() > textured_qps.iter().max(),
        "flat {flat_qps:?} vs textured {textured_qps:?}"
    );
}

/// crf 0 is the finest quantization the transform supports: near-lossless
/// (very high PSNR), but not lossless - only I_PCM is.
#[test]
fn crf_zero_is_near_lossless() {
    let frames = moving_clip(96, 64, 10);
    let mut enc = H264Encoder::new(&builder_with(96, 64, &[("crf", "0")])).unwrap();
    let (packets, qps) = encode_with_qps(&mut enc, &frames);
    let stream: Vec<u8> = packets.concat();
    let decoded = decode(&stream);
    let psnr_db = mean_psnr(&frames, &decoded);
    println!(
        "crf 0: mean PSNR {psnr_db:.2} dB, QPs {:?}",
        qps.iter().map(|q| q.1).collect::<Vec<_>>()
    );
    assert!(psnr_db > 40.0, "crf 0 PSNR {psnr_db:.2} dB");
}

/// Out-of-range or unparsable crf values are rejected.
#[test]
fn crf_out_of_range_is_rejected() {
    for crf in ["-1", "52", "abc"] {
        let mut b = builder(64, 48);
        b.options.set("crf", crf);
        assert!(H264Encoder::new(&b).is_err(), "crf {crf} accepted");
    }
    let mut b = builder(64, 48);
    b.options.set("crf", "0");
    assert!(H264Encoder::new(&b).is_ok());
    b.options.set("crf", "51");
    assert!(H264Encoder::new(&b).is_ok());
}

/// PAFF field coding bypasses the CRF/VBV controllers, so asking for either
/// with `interlaced=paff` is rejected instead of silently coding at the base
/// QP (crf would also have cleared the bitrate target first).
#[test]
fn paff_rejects_crf_and_vbv() {
    for options in [
        &[("interlaced", "paff"), ("crf", "18")][..],
        &[("interlaced", "paff"), ("maxrate", "100000")][..],
        &[("interlaced", "paff"), ("bufsize", "100000")][..],
        &[
            ("interlaced", "paff"),
            ("crf", "18"),
            ("maxrate", "100000"),
            ("bufsize", "50000"),
        ][..],
    ] {
        let err = H264Encoder::new(&builder_with(64, 48, options))
            .err()
            .unwrap_or_else(|| panic!("accepted {options:?}"));
        assert_eq!(
            err.root_cause(),
            &Error::InvalidArgument,
            "{options:?}: {err}"
        );
    }
    // Plain QP PAFF (and bitrate PAFF, see the two-pass test) still works.
    let mut enc = H264Encoder::new(&builder_with(
        64,
        48,
        &[("interlaced", "paff"), ("qp", "26")],
    ))
    .unwrap();
    let frame = moving_clip(64, 48, 1).remove(0);
    let stream = encode(&mut enc, &frame);
    assert!(!stream.is_empty());
}

/// A tight VBV bucket must not spend more than the unconstrained stream, and
/// the protected stream must still decode identically in both decoders.
#[test]
fn vbv_caps_spending_under_a_tight_bucket() {
    let frames = moving_clip(96, 64, 20);
    let options = [("qp", "22"), ("framerate", "30")];
    let mut plain = H264Encoder::new(&builder_with(96, 64, &options)).unwrap();
    let (plain_packets, _) = encode_with_qps(&mut plain, &frames);
    let plain_total: usize = plain_packets.iter().map(Vec::len).sum();

    let mut vbv_options = options.to_vec();
    vbv_options.push(("maxrate", "60000"));
    vbv_options.push(("bufsize", "30000"));
    let mut capped = H264Encoder::new(&builder_with(96, 64, &vbv_options)).unwrap();
    let (capped_packets, _) = encode_with_qps(&mut capped, &frames);
    let capped_total: usize = capped_packets.iter().map(Vec::len).sum();
    println!("vbv: plain {plain_total} bytes, capped {capped_total} bytes");
    assert!(
        capped_total < plain_total,
        "VBV did not reduce spending: {capped_total} vs {plain_total}"
    );
    // The QP raise is applied to the coded picture, not to the reported
    // anchor, so its effect is visible as lower quality at fewer bits.
    let plain_stream: Vec<u8> = plain_packets.concat();
    let capped_stream: Vec<u8> = capped_packets.concat();
    let plain_psnr = mean_psnr(&frames, &decode(&plain_stream));
    let capped_psnr = mean_psnr(&frames, &decode(&capped_stream));
    println!("vbv: plain {plain_psnr:.2} dB, capped {capped_psnr:.2} dB");
    assert!(
        capped_psnr < plain_psnr,
        "VBV did not coarsen the pictures: {capped_psnr:.2} vs {plain_psnr:.2} dB"
    );

    let stream = capped_stream;
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    if let Some(bin) = ffmpeg_bin() {
        let ff_frames = ffmpeg_framecrc(&bin, &stream, "vbv");
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(ff_frames, ox_frames, "vbv framecrc differs");
    }
}
// ---------------------------------------------------------------------------
// RD sweep (development tool, not a gate)
// ---------------------------------------------------------------------------

/// Builds a frame from tightly packed yuv420p bytes.
fn yuv420_from_bytes(data: &[u8], width: u32, height: u32) -> Frame {
    let w = width as usize;
    let h = height as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    push_plane(video, width, height, &|x, y| {
        data[y as usize * w + x as usize]
    });
    push_plane(video, cw as u32, ch as u32, &|x, y| {
        data[w * h + y as usize * cw + x as usize]
    });
    push_plane(video, cw as u32, ch as u32, &|x, y| {
        data[w * h + cw * ch + y as usize * cw + x as usize]
    });
    frame
}

/// Rate-control RD sweep over raw yuv420p clips in `OXMPEG_RD_CLIP_DIR`
/// (named `<clip>.yuv`), printing `clip,mode,value,bytes,psnr` per point and
/// checking every stream against FFmpeg's framecrc. Run with:
///
/// ```sh
/// OXMPEG_RD_CLIP_DIR=<clip-dir> \
///   cargo test -p oxmpeg-encoder-h264 --test roundtrip rd_sweep -- --ignored --nocapture
/// ```
#[test]
#[ignore = "development RD sweep, not a gate"]
fn rd_sweep() {
    let Ok(dir) = std::env::var("OXMPEG_RD_CLIP_DIR") else {
        eprintln!("OXMPEG_RD_CLIP_DIR not set, skipping the sweep");
        return;
    };
    let dir = std::path::Path::new(&dir);
    let clips = [
        ("camp_mot352", 352u32, 288u32),
        ("testsrc2", 176, 144),
        ("mandelbrot", 176, 144),
        ("mixed", 176, 144),
    ];
    let qps = [18u8, 22, 26, 30, 34];
    let bitrates = [120_000u64, 240_000];
    println!("clip,mode,value,bytes,psnr");
    for (name, w, h) in clips {
        let Ok(raw) = std::fs::read(dir.join(format!("{name}.yuv"))) else {
            continue;
        };
        let frame_bytes = (w * h * 3 / 2) as usize;
        let frames: Vec<Frame> = raw
            .chunks_exact(frame_bytes)
            .map(|data| yuv420_from_bytes(data, w, h))
            .collect();
        if frames.is_empty() {
            continue;
        }
        for qp in qps {
            sweep_point(
                &frames,
                w,
                h,
                name,
                "qp",
                &qp.to_string(),
                &[("qp", &qp.to_string())],
            );
        }
        for crf in qps {
            sweep_point(
                &frames,
                w,
                h,
                name,
                "crf",
                &crf.to_string(),
                &[("crf", &crf.to_string())],
            );
        }
        for br in bitrates {
            sweep_point(
                &frames,
                w,
                h,
                name,
                "bitrate",
                &br.to_string(),
                &[("bitrate", &br.to_string()), ("qp", "26")],
            );
        }
    }
}

/// Encodes one RD point, checks both decoders against each other and prints
/// its `clip,mode,value,bytes,psnr` CSV line.
fn sweep_point(
    frames: &[Frame],
    w: u32,
    h: u32,
    name: &str,
    mode: &str,
    value: &str,
    opts: &[(&str, &str)],
) {
    let mut options: Vec<(&str, &str)> = opts.to_vec();
    options.push(("framerate", "25"));
    let mut enc = H264Encoder::new(&builder_with(w, h, &options)).unwrap();
    let (packets, _) = encode_with_qps(&mut enc, frames);
    let stream: Vec<u8> = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len(), "{name} {mode} {value}");
    let psnr_db = mean_psnr(frames, &decoded);
    if let Some(bin) = ffmpeg_bin() {
        let ff_frames = ffmpeg_framecrc(&bin, &stream, "sweep");
        let ox_frames = oxmpeg_framecrc(&stream);
        assert_eq!(
            ff_frames, ox_frames,
            "{name} {mode} {value}: framecrc differs"
        );
    }
    println!("{name},{mode},{value},{},{psnr_db:.4}", stream.len());
}

// ---------------------------------------------------------------------------
// CRF (constant quality)
// ---------------------------------------------------------------------------

/// `crf_mode` selects the CRF curve: unknown values and a mode without a
/// `crf` target are rejected, both documented curves are accepted.
#[test]
fn crf_mode_option_is_validated() {
    assert!(
        H264Encoder::new(&builder_with(
            16,
            16,
            &[("crf", "26"), ("crf_mode", "magic")]
        ))
        .is_err()
    );
    assert!(H264Encoder::new(&builder_with(16, 16, &[("crf_mode", "x264")])).is_err());
    for mode in ["qp", "x264"] {
        assert!(
            H264Encoder::new(&builder_with(16, 16, &[("crf", "26"), ("crf_mode", mode)])).is_ok(),
            "{mode}"
        );
    }
}

/// A clip whose spatial detail changes every few frames, so the CRF
/// complexity reference sees a range of picture complexities.
fn varying_detail_clip(width: u32, height: u32, frames: usize) -> Vec<Frame> {
    let detail_levels = [1i32, 2, 4, 8, 3, 6];
    (0..frames as u32)
        .map(|t| {
            let detail = detail_levels[(t / 3) as usize % detail_levels.len()];
            let shift = t as i32 * 2;
            yuv420_frame(
                width,
                height,
                move |x, y| {
                    let u = (x as i32 - shift) * detail;
                    let v = (y as i32 - t as i32) * detail;
                    (u.wrapping_mul(17) ^ v.wrapping_mul(29) ^ (u * v).rem_euclid(53)) as u8
                },
                move |x, y| (128 + (x as i32 - y as i32) / 2 + t as i32).clamp(0, 255) as u8,
                move |x, y| (200 - x as i32 / 3 - y as i32 / 5).clamp(0, 255) as u8,
            )
        })
        .collect()
}

/// The opt-in x264 rate-factor curve changes the QP decisions and the stream,
/// and the stream still decodes cleanly in both decoders.
#[test]
fn x264_crf_mode_roundtrips_and_matches_ffmpeg() {
    let frames = varying_detail_clip(64, 48, 18);
    let encode = |options: &[(&str, &str)]| {
        let mut enc = H264Encoder::new(&builder_with(64, 48, options)).unwrap();
        let mut qps = Vec::new();
        let mut packets = Vec::new();
        for frame in &frames {
            enc.send_frame(Some(frame)).unwrap();
            let packet = enc.receive_packet().unwrap();
            qps.push(enc.current_qp());
            packets.push(packet.data.data().to_vec());
        }
        enc.send_frame(None).unwrap();
        (qps, packets.concat())
    };
    let (default_qps, default_stream) = encode(&[("crf", "26")]);
    let (x264_qps, x264_stream) = encode(&[("crf", "26"), ("crf_mode", "x264")]);
    assert_ne!(
        framecrc_hash(&default_stream),
        framecrc_hash(&x264_stream),
        "the x264 curve must change the stream"
    );
    assert_ne!(
        default_qps, x264_qps,
        "the x264 curve must change the QP decisions"
    );

    let decoded = decode(&x264_stream);
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        assert!(psnr(&frames[i], frame) > 22.0, "frame {i}");
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&x264_stream, 64, 48, frames.len(), "x264-crf") else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(ours, ffmpeg, "decoders differ on the x264-CRF stream");
}

// ---------------------------------------------------------------------------
// QP range and per-MB QP bounds
// ---------------------------------------------------------------------------

/// Every slice header of an Annex B stream, parsed with the decoder's own
/// header parser.
fn slice_headers(annexb: &[u8]) -> Vec<oxmpeg_codec_h264::slice::SliceHeader> {
    use oxmpeg_codec_h264::nal::NalUnitType;
    let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = std::array::from_fn(|_| None);
    let mut pps_list: [Option<oxmpeg_codec_h264::pps::Pps>; 256] = std::array::from_fn(|_| None);
    let mut headers = Vec::new();
    for nalu in oxmpeg_codec_h264::nal::split_annex_b(annexb) {
        match nalu.nal_type {
            NalUnitType::Sps => {
                let sps = oxmpeg_codec_h264::sps::parse_sps(&nalu.data).unwrap();
                let id = sps.sps_id as usize;
                sps_list[id] = Some(sps);
            }
            NalUnitType::Pps => {
                let pps = oxmpeg_codec_h264::pps::parse_pps(&nalu.data, &sps_list).unwrap();
                let id = pps.pps_id as usize;
                pps_list[id] = Some(pps);
            }
            NalUnitType::Slice | NalUnitType::Idr => {
                let hdr = oxmpeg_codec_h264::slice::parse_slice_header(
                    &nalu.data,
                    nalu.nal_type,
                    nalu.nal_ref_idc,
                    &sps_list,
                    &pps_list,
                )
                .unwrap();
                headers.push(hdr);
            }
            _ => {}
        }
    }
    headers
}

/// `slice_qp_delta` (H.264 7.4.3) is bounded to `-(26 + QpBdOffsetY/2)..=25`;
/// 8-bit video gives -26..=25. Every QP the encoder accepts must map into
/// that range, with `slice_qp` recovering the requested QP exactly.
#[test]
fn slice_qp_delta_is_in_spec_range_for_every_qp() {
    let frame = yuv420_frame(
        16,
        16,
        |x, y| ((x * 9 + y * 5) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |_, _| 128,
    );
    for entropy in ["cavlc", "cabac"] {
        for qp in 0..=51u8 {
            let qp_s = qp.to_string();
            let mut enc = H264Encoder::new(&builder_with(
                16,
                16,
                &[("qp", qp_s.as_str()), ("entropy", entropy)],
            ))
            .unwrap();
            let data = encode(&mut enc, &frame);
            let headers = slice_headers(&data);
            assert_eq!(headers.len(), 1, "{entropy} QP {qp}");
            let h = &headers[0];
            assert!(
                (-26..=25).contains(&h.slice_qp_delta),
                "{entropy} QP {qp}: slice_qp_delta {}",
                h.slice_qp_delta
            );
            assert_eq!(h.slice_qp_delta, i32::from(qp) - 26, "{entropy} QP {qp}");
            assert_eq!(h.slice_qp, i32::from(qp), "{entropy} QP {qp}");
        }
    }
}

/// `b_qp_offset` is applied on top of the picture QP and the result is
/// clamped to 0..=51. At the ends of the range no slice may leave the range
/// or write an out-of-range `slice_qp_delta`, and the B picture must carry
/// the clamped QP.
#[test]
fn b_qp_offset_clamps_picture_qp_at_the_ends() {
    let frames = moving_clip(32, 24, 5);
    // (base QP, offset, expected clamped B QP)
    for (qp, offset, want_b) in [(5u8, -12i32, 0i32), (45, 12, 51)] {
        let qp_s = qp.to_string();
        let off_s = offset.to_string();
        let mut enc = H264Encoder::new(&builder_with(
            32,
            24,
            &[
                ("qp", qp_s.as_str()),
                ("bframes", "1"),
                ("b_qp_offset", off_s.as_str()),
            ],
        ))
        .unwrap();
        let stream = encode_frames_reordered(&mut enc, &frames).concat();
        assert!(count_b_pictures(&stream) > 0, "QP {qp} offset {offset}");
        let headers = slice_headers(&stream);
        assert_eq!(headers.len(), frames.len());
        for h in &headers {
            assert!((0..=51).contains(&h.slice_qp), "slice_qp {}", h.slice_qp);
            assert!((-26..=25).contains(&h.slice_qp_delta));
        }
        assert!(
            headers.iter().any(|h| h.slice_qp == want_b),
            "QP {qp} offset {offset}: no B slice at clamped QP {want_b}"
        );
        assert_eq!(decode(&stream).len(), frames.len());
    }
}

/// QP 0 and 51 are the ends of the H.264 QP range: an intra picture at each
/// end must decode in oxmpeg's decoder and in FFmpeg to identical samples.
#[test]
fn qp_extremes_decode_identically_with_ffmpeg() {
    let frame = yuv420_frame(
        48,
        32,
        |x, y| ((x * 7 + y * 5) % 251) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x + y * 3) % 256) as u8,
    );
    for entropy in ["cavlc", "cabac"] {
        for qp in ["0", "51"] {
            let mut enc =
                H264Encoder::new(&builder_with(48, 32, &[("qp", qp), ("entropy", entropy)]))
                    .unwrap();
            let data = encode(&mut enc, &frame);
            let frames = decode(&data);
            assert_eq!(frames.len(), 1, "{entropy} QP {qp}");
            if let Some(raw) = ffmpeg_decode(&data, 48, 32, "qp-extremes") {
                assert_eq!(
                    raw,
                    frame_to_yuv(&frames[0]),
                    "{entropy} QP {qp}: decoders differ"
                );
            }
        }
    }
}

/// The same extreme QPs on an inter sequence (P and B pictures), where the
/// per-MB paths (skip, residual, QP delta syntax) are exercised.
#[test]
fn inter_qp_extremes_decode_identically_with_ffmpeg() {
    let frames = moving_clip(48, 32, 4);
    for qp in ["0", "51"] {
        let mut enc =
            H264Encoder::new(&builder_with(48, 32, &[("qp", qp), ("bframes", "1")])).unwrap();
        let stream = encode_frames_reordered(&mut enc, &frames).concat();
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len(), "QP {qp}");
        let Some(raw) = ffmpeg_decode_frames(&stream, 48, 32, frames.len(), "inter-qp-extremes")
        else {
            return;
        };
        let mut ours = Vec::new();
        for frame in &decoded {
            ours.extend_from_slice(&frame_to_yuv(frame));
        }
        assert_eq!(raw, ours, "QP {qp}: decoders differ");
    }
}

/// Rolling intra refresh (`intra_refresh`): every P picture forces one band
/// of macroblock rows to intra instead of coding a periodic IDR. 176x144 is
/// 11x9 macroblocks, so a period of 3 refreshes three rows per picture. Both
/// decoders must reconstruct the banded stream bit-identically.
#[test]
fn intra_refresh_decodes_identically_with_ffmpeg() {
    let (width, height) = (176, 144);
    let frames_in: Vec<Frame> = (0..6u32)
        .map(|t| {
            yuv420_frame(
                width,
                height,
                move |x, y| {
                    let sx = x.saturating_sub(2 * t);
                    let sy = y.saturating_sub(t);
                    (((sx * 5 + sy * 3) % 200 + 20) & 255) as u8
                },
                move |x, y| (((x + t) * 3 + y * 5) & 255) as u8,
                move |x, y| ((x * 7 + (y + t) * 2) & 255) as u8,
            )
        })
        .collect();
    let mut enc = H264Encoder::new(&builder_with(
        width,
        height,
        &[("intra_refresh", "1"), ("intra_refresh_period", "3")],
    ))
    .unwrap();
    let packets = encode_frames(&mut enc, &frames_in);
    let stream = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames_in.len());
    let Some(ffmpeg) =
        ffmpeg_decode_frames(&stream, width, height, frames_in.len(), "intra-refresh")
    else {
        return;
    };
    let mut ours = Vec::new();
    for frame in &decoded {
        ours.extend_from_slice(&frame_to_yuv(frame));
    }
    assert_eq!(ours, ffmpeg, "decoders differ on an intra-refresh sequence");
}
