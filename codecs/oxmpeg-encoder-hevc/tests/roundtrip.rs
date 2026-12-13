//! Round-trip tests: encode with this crate, decode with oxmpeg's own HEVC
//! decoder and compare the reconstructed samples with the input.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_hevc::HevcDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_hevc::HevcEncoder;

fn builder(width: u32, height: u32) -> EncoderBuilder {
    let mut b = EncoderBuilder::new(CodecId::Hevc, MediaType::Video);
    b.width = width;
    b.height = height;
    b.pixel_format = PixelFormat::Yuv420p;
    b
}

/// Builder forcing lossless I_PCM coding.
fn pcm_builder(width: u32, height: u32) -> EncoderBuilder {
    let mut b = builder(width, height);
    b.options.set("intra", "pcm");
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

fn encode(enc: &mut HevcEncoder, frame: &Frame) -> Vec<u8> {
    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    packet.data.data().to_vec()
}

fn decode(annexb: &[u8]) -> Vec<Frame> {
    use oxmpeg_codec_hevc_ps::{annex_b_split, parse_nal_header};

    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut dec = HevcDecoder::new(params).unwrap();
    // One packet is one access unit (the HEVC decoder contract), so split the
    // Annex B stream at picture boundaries before feeding it.
    let mut au: Vec<u8> = Vec::new();
    let mut au_has_vcl = false;
    let mut pts = 0i64;
    for nal in annex_b_split(annexb) {
        let Ok((header, _)) = parse_nal_header(nal) else {
            continue;
        };
        let vcl = header.nal_unit_type.is_vcl();
        if vcl && au_has_vcl {
            let mut pkt = oxmpeg_core::packet::Packet::from_slice(&au);
            pkt.pts = pts;
            dec.send_packet(Some(&pkt)).unwrap();
            pts += 1;
            au.clear();
            au_has_vcl = false;
        }
        // annex_b_split strips the start codes; re-emit them.
        au.extend_from_slice(&[0, 0, 0, 1]);
        au.extend_from_slice(nal);
        au_has_vcl |= vcl;
    }
    if !au.is_empty() {
        let mut pkt = oxmpeg_core::packet::Packet::from_slice(&au);
        pkt.pts = pts;
        dec.send_packet(Some(&pkt)).unwrap();
    }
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

/// Compare the visible area of a decoded frame with the input frame.
fn assert_planes_equal(input: &Frame, decoded: &Frame) {
    let a = input.video().unwrap();
    let b = decoded.video().unwrap();
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!(a.format, b.format);
    for (plane_idx, (pa, pb)) in a.planes.iter().zip(b.planes.iter()).enumerate() {
        let (w, h) = match plane_idx {
            0 => (a.width as usize, a.height as usize),
            _ => (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize),
        };
        let sa = pa.buffer.data();
        let sb = pb.buffer.data();
        for y in 0..h {
            for x in 0..w {
                let va = sa[pa.offset + y * pa.linesize + x];
                let vb = sb[pb.offset + y * pb.linesize + x];
                assert_eq!(va, vb, "plane {plane_idx} sample ({x},{y})");
            }
        }
    }
}

#[test]
fn idr_pcm_single_ctb_roundtrips_losslessly() {
    // 16x16: exactly one CTB.
    let frame = yuv420_frame(
        16,
        16,
        |x, y| (x * 7 + y * 13) as u8,
        |x, y| (x + y) as u8,
        |x, y| (x * 3 + y) as u8,
    );
    let mut enc = HevcEncoder::new(&pcm_builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_multi_ctb_roundtrips_losslessly() {
    // 64x48 = 4x3 CTBs, with structured content in every plane.
    let frame = yuv420_frame(
        64,
        48,
        |x, y| ((x * 5 + y * 11) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x * y) % 256) as u8,
    );
    let mut enc = HevcEncoder::new(&pcm_builder(64, 48)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_wide_picture_roundtrips_losslessly() {
    // 176x144 (QCIF): 11x9 CTBs.
    let frame = yuv420_frame(
        176,
        144,
        |x, y| (x.wrapping_mul(3).wrapping_add(y.wrapping_mul(17))) as u8,
        |x, y| (200 - x - y) as u8,
        |x, y| (x ^ y) as u8,
    );
    let mut enc = HevcEncoder::new(&pcm_builder(176, 144)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn consecutive_pictures_decode() {
    let frame = yuv420_frame(32, 16, |x, y| (x + y) as u8, |_, _| 2, |_, _| 3);
    let mut enc = HevcEncoder::new(&builder(32, 16)).unwrap();
    let first = encode(&mut enc, &frame);
    let second = encode(&mut enc, &frame);
    // The first picture is an IDR, the second a P picture referencing it.
    let mut stream = first.clone();
    stream.extend_from_slice(&second);
    assert_eq!(decode(&stream).len(), 2);
}

#[test]
fn annexb_contains_vps_sps_pps_idr() {
    use oxmpeg_codec_hevc_ps::{NalUnitType, annex_b_split, parse_nal_header};
    let frame = yuv420_frame(16, 16, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);
    let types: Vec<NalUnitType> = annex_b_split(&data)
        .into_iter()
        .map(|nal| parse_nal_header(nal).unwrap().0.nal_unit_type)
        .collect();
    assert_eq!(
        types,
        vec![
            NalUnitType::Vps,
            NalUnitType::Sps,
            NalUnitType::Pps,
            NalUnitType::IdrWRadl,
        ]
    );
}

#[test]
fn unsupported_pixel_format_is_rejected() {
    let mut b = builder(16, 16);
    b.pixel_format = PixelFormat::Yuv444p;
    assert!(HevcEncoder::new(&b).is_err());

    // The frame's own format is checked too.
    let frame = Frame::new_video(16, 16, PixelFormat::Yuv422p);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn frame_size_mismatch_is_rejected() {
    let frame = yuv420_frame(32, 32, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn non_ctb_multiple_dimensions_are_rejected() {
    assert!(HevcEncoder::new(&builder(24, 16)).is_err());
    assert!(HevcEncoder::new(&builder(16, 24)).is_err());
}

/// PSNR (dB) of the visible luma plane against the source.
fn luma_psnr(input: &Frame, decoded: &Frame) -> f64 {
    let a = input.video().unwrap();
    let b = decoded.video().unwrap();
    let pa = &a.planes[0];
    let pb = &b.planes[0];
    let sa = pa.buffer.data();
    let sb = pb.buffer.data();
    let mut sse = 0f64;
    for y in 0..a.height as usize {
        for x in 0..a.width as usize {
            let d = f64::from(sa[pa.offset + y * pa.linesize + x])
                - f64::from(sb[pb.offset + y * pb.linesize + x]);
            sse += d * d;
        }
    }
    let mse = sse / f64::from(a.width * a.height);
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

#[test]
fn lossy_intra_quality_tracks_qp() {
    let frame = yuv420_frame(
        176,
        144,
        |x, y| ((x * 3 + y * 5) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| (x ^ y) as u8,
    );
    let mut prev = f64::INFINITY;
    for qp in [8, 16, 26, 34, 42] {
        let mut b = builder(176, 144);
        b.options.set("qp", qp.to_string());
        let mut enc = HevcEncoder::new(&b).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        let psnr = luma_psnr(&frame, &frames[0]);
        eprintln!("QP {qp}: luma PSNR {psnr:.2} dB");
        assert!(
            psnr < prev + 0.01,
            "QP {qp}: PSNR {psnr} did not drop from {prev}"
        );
        assert!(psnr > 25.0, "QP {qp}: PSNR {psnr} too low");
        prev = psnr;
    }
}

/// The pinned FFmpeg binary, when available (`OXMPEG_FFMPEG` overrides).
fn ffmpeg_bin() -> Option<String> {
    use std::process::Command;
    let bin = std::env::var("OXMPEG_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string());
    if Command::new(&bin).arg("-version").output().is_err() {
        eprintln!("ffmpeg not found, skipping cross-decoder check");
        return None;
    }
    Some(bin)
}

/// Decode `frames` pictures of `annexb` with FFmpeg into raw yuv420p.
fn ffmpeg_decode_frames(
    annexb: &[u8],
    width: u32,
    height: u32,
    frames: usize,
    tag: &str,
) -> Option<Vec<u8>> {
    use std::process::Command;
    let bin = ffmpeg_bin()?;
    let dir = std::env::temp_dir().join(format!("oxmpeg-hevc-enc-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.hevc");
    let output = dir.join("out.yuv");
    std::fs::write(&input, annexb).unwrap();
    let out = Command::new(&bin)
        .args(["-v", "error", "-y", "-f", "hevc", "-i"])
        .arg(&input)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg failed to decode the stream");
    let raw = std::fs::read(&output).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let expected = (width * height * 3 / 2) as usize * frames;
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
        let plane = &video.planes[plane_idx];
        let data = plane.buffer.data();
        for y in 0..h {
            for x in 0..w {
                out.push(data[plane.offset + y * plane.linesize + x]);
            }
        }
    }
    out
}

/// Oxmpeg's decoder and FFmpeg must reconstruct the intra stream
/// bit-identically (equal frames imply equal framecrc).
#[test]
fn intra_stream_decodes_identically_with_ffmpeg() {
    let frames = [
        yuv420_frame(
            64,
            48,
            |x, y| ((x * 5 + y * 11) % 256) as u8,
            |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
            |x, y| (x ^ y) as u8,
        ),
        yuv420_frame(
            64,
            48,
            |x, y| ((x * 9 + y * 3) % 256) as u8,
            |x, y| (x + 2 * y) as u8,
            |x, y| (200 - x - y) as u8,
        ),
    ];
    let mut enc = HevcEncoder::new(&builder(64, 48)).unwrap();
    let mut stream = Vec::new();
    for frame in &frames {
        stream.extend_from_slice(&encode(&mut enc, frame));
    }
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "intra") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
}

/// A moving clip: frame `t` is shifted by (2t, t) against frame 0.
fn moving_clip(width: u32, height: u32, n: usize) -> Vec<Frame> {
    (0..n)
        .map(|t| {
            let (dx, dy) = (2 * t as u32, t as u32);
            yuv420_frame(
                width,
                height,
                |x, y| (((x + dx) * 3 + (y + dy) * 5) % 256) as u8,
                |x, y| (128 + (x + dx) as i32 - (y + dy) as i32).clamp(0, 255) as u8,
                |x, y| (((x + dx) ^ (y + dy)) % 256) as u8,
            )
        })
        .collect()
}

#[test]
fn p_slice_multi_frame_roundtrips() {
    let frames = moving_clip(64, 48, 4);
    let mut enc = HevcEncoder::new(&builder(64, 48)).unwrap();
    let packets: Vec<Vec<u8>> = frames.iter().map(|f| encode(&mut enc, f)).collect();
    // Only the first packet repeats the parameter sets.
    for packet in &packets[1..] {
        let types: Vec<_> = oxmpeg_codec_hevc_ps::annex_b_split(packet)
            .into_iter()
            .map(|nal| {
                oxmpeg_codec_hevc_ps::parse_nal_header(nal)
                    .unwrap()
                    .0
                    .nal_unit_type
            })
            .collect();
        assert_eq!(types, vec![oxmpeg_codec_hevc_ps::NalUnitType::TrailR]);
    }
    let stream: Vec<u8> = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate() {
        let psnr = luma_psnr(&frames[i], frame);
        eprintln!("frame {i}: luma PSNR {psnr:.2} dB");
        assert!(psnr > 25.0, "frame {i}: PSNR {psnr:.2} dB");
    }
}

/// Low-delay B pictures (both lists from already coded references) must
/// decode identically in oxmpeg and FFmpeg.
#[test]
fn b_slice_stream_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 5);
    let mut b = builder(64, 48);
    b.options.set("refs", "2");
    b.options.set("bframes", "1");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let mut stream = Vec::new();
    for frame in &frames {
        stream.extend_from_slice(&encode(&mut enc, frame));
    }
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-lowdelay") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
}

/// Pyramid reordering: the future reference is coded first and the B
/// between them predicts from both sides, so L1 points forward. Oxmpeg and
/// FFmpeg must decode the stream identically.
#[test]
fn reordered_b_slice_stream_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 6);
    let mut b = builder(64, 48);
    b.options.set("refs", "2");
    b.options.set("reorder", "1");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let mut stream = Vec::new();
    // Reordering holds a frame back: one input frame can yield zero, one or
    // two packets, so do not drain after each frame.
    for frame in &frames {
        enc.send_frame(Some(frame)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            stream.extend_from_slice(p.data.data());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(p) = enc.receive_packet() {
        stream.extend_from_slice(p.data.data());
    }
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-reorder") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
}

/// Reordered pictures are coded in pyramid order but output in display
/// order, so the decoder returns the frames sorted by POC.
#[test]
fn reordered_stream_outputs_display_order() {
    let frames = moving_clip(64, 48, 6);
    let mut b = builder(64, 48);
    b.options.set("refs", "2");
    b.options.set("reorder", "1");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let mut stream = Vec::new();
    for frame in &frames {
        enc.send_frame(Some(frame)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            stream.extend_from_slice(p.data.data());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(p) = enc.receive_packet() {
        stream.extend_from_slice(p.data.data());
    }
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    // Frame 0 is an IDR (lossy but close); every later frame is coded from
    // its neighbours in display order, so the moving content lines up.
    for (i, frame) in decoded.iter().enumerate().skip(1) {
        let expected = &frames[i];
        let a = frame.video().unwrap();
        let e = expected.video().unwrap();
        let (pa, pe) = (&a.planes[0], &e.planes[0]);
        let (da, de) = (pa.buffer.data(), pe.buffer.data());
        let mut sse = 0u64;
        for y in 0..a.height as usize {
            for x in 0..a.width as usize {
                let d = i64::from(da[pa.offset + y * pa.linesize + x])
                    - i64::from(de[pe.offset + y * pe.linesize + x]);
                sse += (d * d) as u64;
            }
        }
        let mse = sse as f64 / (a.width as f64 * a.height as f64);
        let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10();
        assert!(psnr > 25.0, "frame {i}: luma PSNR {psnr:.2} dB");
    }
}

/// Encode a clip with the given options and return the Annex B stream.
fn encode_clip(frames: &[Frame], options: &[(&str, &str)]) -> Vec<u8> {
    let mut b = builder(
        frames[0].video().unwrap().width,
        frames[0].video().unwrap().height,
    );
    for (k, v) in options {
        b.options.set(*k, *v);
    }
    let mut enc = HevcEncoder::new(&b).unwrap();
    let mut stream = Vec::new();
    // Reordering holds frames back: one input frame can yield zero, one or
    // two packets, so do not drain after each frame.
    for frame in frames {
        enc.send_frame(Some(frame)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            stream.extend_from_slice(p.data.data());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(p) = enc.receive_packet() {
        stream.extend_from_slice(p.data.data());
    }
    stream
}

/// The decoded pictures come back in display order: every frame but the
/// lossy IDR lines up with its source frame.
fn assert_display_order(decoded: &[Frame], frames: &[Frame]) {
    assert_eq!(decoded.len(), frames.len());
    for (i, frame) in decoded.iter().enumerate().skip(1) {
        let a = frame.video().unwrap();
        let e = frames[i].video().unwrap();
        assert_eq!((a.width, a.height), (e.width, e.height));
        let (pa, pe) = (&a.planes[0], &e.planes[0]);
        let (da, de) = (pa.buffer.data(), pe.buffer.data());
        let mut sse = 0u64;
        for y in 0..a.height as usize {
            for x in 0..a.width as usize {
                let d = i64::from(da[pa.offset + y * pa.linesize + x])
                    - i64::from(de[pe.offset + y * pe.linesize + x]);
                sse += (d * d) as u64;
            }
        }
        let mse = sse as f64 / (a.width as f64 * a.height as f64);
        let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10();
        assert!(psnr > 25.0, "frame {i}: luma PSNR {psnr:.2} dB");
    }
}

/// Hierarchical B (GOP 4): anchors first, then the midpoint, then the
/// quarter points. Oxmpeg and FFmpeg must decode the stream identically.
#[test]
fn hierarchical_b_gop4_stream_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 9);
    // A per-level QP offset exercises the pyramid QP path too.
    let stream = encode_clip(
        &frames,
        &[("refs", "2"), ("hier", "4"), ("hier_qp_offset", "2")],
    );
    let decoded = decode(&stream);
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-hier4") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
}

/// Hierarchical B (GOP 8): three B levels, still output in display order.
#[test]
fn hierarchical_b_gop8_stream_decodes_identically_with_ffmpeg() {
    // Long enough for the POC LSB to wrap (18 frames, 6-bit LSB).
    let frames = moving_clip(64, 48, 18);
    let stream = encode_clip(&frames, &[("refs", "2"), ("hier", "8")]);
    let decoded = decode(&stream);
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b-hier8") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
}

/// Reordered pictures are coded in pyramid order but output in display
/// order, so the decoder returns the frames sorted by POC.
#[test]
fn hierarchical_b_outputs_display_order() {
    let frames = moving_clip(64, 48, 9);
    let stream = encode_clip(&frames, &[("refs", "2"), ("hier", "4")]);
    assert_display_order(&decode(&stream), &frames);
}

/// At equal QP, P pictures must beat all-intra on moving content.
#[test]
fn p_slice_improves_psnr_over_all_intra() {
    let frames = moving_clip(64, 48, 5);
    for qp in [26, 34] {
        let mut b = builder(64, 48);
        b.options.set("qp", qp.to_string());
        let mut inter = HevcEncoder::new(&b).unwrap();
        let inter_stream: Vec<u8> = frames.iter().flat_map(|f| encode(&mut inter, f)).collect();
        let inter_decoded = decode(&inter_stream);
        // All-intra: a fresh encoder per picture makes each one an IDR.
        let mut intra_stream = Vec::new();
        for f in &frames {
            let mut enc = HevcEncoder::new(&b).unwrap();
            intra_stream.extend(encode(&mut enc, f));
        }
        let intra_decoded = decode(&intra_stream);
        let mean = |fs: &[Frame]| -> f64 {
            fs.iter()
                .skip(1)
                .zip(frames.iter().skip(1))
                .map(|(d, s)| luma_psnr(s, d))
                .sum::<f64>()
                / (fs.len() - 1) as f64
        };
        let inter_psnr = mean(&inter_decoded);
        let intra_psnr = mean(&intra_decoded);
        eprintln!("QP {qp}: P-chain {inter_psnr:.2} dB, all-intra {intra_psnr:.2} dB");
        assert!(
            inter_psnr > intra_psnr,
            "QP {qp}: P-chain {inter_psnr:.2} dB must beat all-intra {intra_psnr:.2} dB"
        );
    }
}

/// A 3-frame IPP stream: Oxmpeg's decoder and FFmpeg must reconstruct every
/// picture bit-identically, and P-frame PSNR is reported at several QPs.
#[test]
fn ipp_stream_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 3);
    let mut enc = HevcEncoder::new(&builder(64, 48)).unwrap();
    let mut stream = Vec::new();
    for frame in &frames {
        stream.extend_from_slice(&encode(&mut enc, frame));
    }
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), 3);
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, 3, "ipp") else {
        return;
    };
    assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");

    for qp in [16i64, 26, 34] {
        let mut b = builder(64, 48);
        b.options.set("qp", qp.to_string());
        let mut enc = HevcEncoder::new(&b).unwrap();
        let mut stream = Vec::new();
        for frame in &frames {
            stream.extend_from_slice(&encode(&mut enc, frame));
        }
        let decoded = decode(&stream);
        for (i, frame) in decoded.iter().enumerate().skip(1) {
            eprintln!(
                "QP {qp} P-frame {i}: luma PSNR {:.2} dB",
                luma_psnr(&frames[i], frame)
            );
        }
    }
}

/// SAO must not lower quality at equal QP, and both settings must decode
/// bit-identically with Oxmpeg and FFmpeg.
#[test]
fn sao_improves_or_preserves_psnr() {
    let frames = moving_clip(64, 48, 3);
    for qp in [16i64, 26, 34] {
        let mut psnr = Vec::new();
        for sao in [false, true] {
            let mut b = builder(64, 48);
            b.options.set("qp", qp.to_string());
            b.options.set("sao", if sao { "1" } else { "0" });
            let mut enc = HevcEncoder::new(&b).unwrap();
            let mut stream = Vec::new();
            for frame in &frames {
                stream.extend_from_slice(&encode(&mut enc, frame));
            }
            let decoded = decode(&stream);
            assert_eq!(decoded.len(), frames.len());
            let mean = decoded
                .iter()
                .zip(&frames)
                .map(|(d, s)| luma_psnr(s, d))
                .sum::<f64>()
                / frames.len() as f64;
            eprintln!("QP {qp} sao={sao}: mean luma PSNR {mean:.2} dB");
            // Bit-identical reconstruction with FFmpeg is stronger than a
            // framecrc comparison of the two decoders.
            let mut oxmpeg = Vec::new();
            for frame in &decoded {
                oxmpeg.extend_from_slice(&frame_to_yuv(frame));
            }
            let tag = format!("sao-{qp}-{sao}");
            if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
                assert_eq!(oxmpeg, ffmpeg, "QP {qp} sao={sao}: decoders differ");
            }
            psnr.push(mean);
        }
        assert!(
            psnr[1] >= psnr[0] - 1e-9,
            "QP {qp}: SAO lowered PSNR ({:.3} -> {:.3})",
            psnr[0],
            psnr[1]
        );
    }
}

// ---------------------------------------------------------------------------
// Rate control
// ---------------------------------------------------------------------------

/// Encode every frame, returning one Annex B packet per coded picture in
/// coding order.
fn encode_frames(enc: &mut HevcEncoder, frames: &[Frame]) -> Vec<Vec<u8>> {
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

/// Mean luma PSNR over all pictures.
fn mean_luma_psnr(frames: &[Frame], decoded: &[Frame]) -> f64 {
    decoded
        .iter()
        .zip(frames)
        .map(|(d, s)| luma_psnr(s, d))
        .sum::<f64>()
        / frames.len() as f64
}

/// Bitrate-based rate control must land near the requested average bitrate
/// on a moving clip and produce a stream both decoders reconstruct
/// identically (framecrc).
#[test]
fn rate_control_hits_target_bitrate_and_matches_ffmpeg_framecrc() {
    let frames = moving_clip(64, 48, 30);
    let fps = 25.0;
    // Targets stay well below the encoder's QP-1 ceiling on this clip: the
    // controller can only spend bits the encoder can produce, and the
    // partition search lowered that ceiling. The assertions below still pin
    // the controller to the target and the decoders to each other.
    for target in [60_000u64, 120_000] {
        let mut b = builder(64, 48);
        b.options.set("bitrate", target.to_string());
        b.options.set("framerate", "25");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = encode_frames(&mut enc, &frames);
        let total: usize = packets.iter().map(Vec::len).sum();
        let achieved = total as f64 * 8.0 * fps / frames.len() as f64;
        let ratio = achieved / target as f64;
        eprintln!(
            "rate control: target {target} bit/s, achieved {achieved:.0} bit/s (ratio {ratio:.3}), last QP {}",
            enc.current_qp()
        );
        assert_eq!(enc.target_bitrate(), Some(target));
        // Stated tolerance: within 25% of the target over a short clip.
        assert!(
            (0.75..=1.25).contains(&ratio),
            "achieved {achieved:.0} bit/s vs target {target} bit/s: ratio {ratio:.3}"
        );
        let stream: Vec<u8> = packets.concat();
        let decoded = decode(&stream);
        assert_eq!(decoded.len(), frames.len());
        let psnr = mean_luma_psnr(&frames, &decoded);
        eprintln!("rate control: mean luma PSNR {psnr:.2} dB");
        assert!(psnr > 25.0, "mean PSNR {psnr:.2} dB is too low");

        let mut oxmpeg = Vec::new();
        for frame in &decoded {
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        let tag = format!("rc-{target}");
        if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
            assert_eq!(oxmpeg, ffmpeg, "target {target}: decoders differ");
        }
    }
}

/// The soft VBV constraint must still hit a feasible target and decode
/// identically with both decoders.
#[test]
fn vbv_rate_control_hits_target_and_matches_ffmpeg_framecrc() {
    let frames = moving_clip(64, 48, 30);
    let fps = 25.0;
    // Reachable target on this clip (see the rate-control test above).
    let target = 120_000u64;
    let mut b = builder(64, 48);
    b.options.set("bitrate", target.to_string());
    b.options.set("framerate", "25");
    b.options.set("vbv_maxrate", target.to_string());
    b.options.set("vbv_bufsize", "60000");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let total: usize = packets.iter().map(Vec::len).sum();
    let achieved = total as f64 * 8.0 * fps / frames.len() as f64;
    let ratio = achieved / target as f64;
    eprintln!("vbv rate control: target {target}, achieved {achieved:.0} (ratio {ratio:.3})");
    assert!(
        (0.75..=1.25).contains(&ratio),
        "achieved {achieved:.0} bit/s vs target {target} bit/s: ratio {ratio:.3}"
    );
    let stream: Vec<u8> = packets.concat();
    let decoded = decode(&stream);
    assert_eq!(decoded.len(), frames.len());
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "vbv") {
        assert_eq!(oxmpeg, ffmpeg, "VBV stream: decoders differ");
    }
}

/// Without a bitrate target nothing changes: fixed QP and no rate-control
/// state, exactly the pre-rate-control behaviour.
#[test]
fn fixed_qp_session_reports_no_rate_control() {
    let frame = yuv420_frame(64, 48, |x, y| (x + y) as u8, |_, _| 2, |_, _| 3);
    let mut enc = HevcEncoder::new(&builder(64, 48)).unwrap();
    let _ = encode(&mut enc, &frame);
    assert_eq!(enc.target_bitrate(), None);
    assert_eq!(enc.achieved_bitrate(), None);
    assert_eq!(enc.current_qp(), 26);
}
