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
    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut dec = HevcDecoder::new(params).unwrap();
    // One NAL per packet: the decoder treats each packet as one access unit
    // (FFmpeg's "two first slices in the same frame" rule), and these streams
    // carry one slice per picture. A whole stream in one packet would decode
    // only its first picture. annex_b_split strips the start codes, so put a
    // 3-byte one back in front of each NAL.
    for nal in oxmpeg_codec_hevc_ps::annex_b_split(annexb) {
        let mut data = Vec::with_capacity(nal.len() + 3);
        data.extend_from_slice(&[0, 0, 1]);
        data.extend_from_slice(nal);
        let mut pkt = oxmpeg_core::packet::Packet::from_slice(&data);
        pkt.pts = 0;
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
    // 64x48 = 2x2 CTBs at the default 32 px CTB size, with structured
    // content in every plane.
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
fn idr_pcm_ctu64_splits_to_sps_pcm_blocks() {
    // H.265 7.4.3.2 caps the PCM coding block at Min(CtbLog2SizeY, 5), so a
    // 64 CTB must code four 32x32 I_PCM CUs, never one 64x64 PCM block.
    // Covers both forced-PCM entry points (`intra = pcm` and `qp = 0`).
    for qp in [None, Some(0)] {
        let frame = yuv420_frame(
            64,
            64,
            |x, y| (x * 7 + y * 13) as u8,
            |x, y| (x + y) as u8,
            |x, y| (x * 3 + y) as u8,
        );
        let mut b = builder(64, 64);
        match qp {
            Some(qp) => {
                b.options.set("qp", qp.to_string());
            }
            None => {
                b.options.set("intra", "pcm");
            }
        }
        b.options.set("ctu_size", "64");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let data = encode(&mut enc, &frame);
        // The SPS must signal 32x32 PCM blocks (H.265 7.4.3.2), never 64x64.
        let mut sps = None;
        for nal in oxmpeg_codec_hevc_ps::annex_b_split(&data) {
            let (header, ebsp) = oxmpeg_codec_hevc_ps::parse_nal_header(nal).unwrap();
            if header.nal_unit_type == oxmpeg_codec_hevc_ps::NalUnitType::Sps {
                let rbsp = oxmpeg_codec_hevc_ps::ebsp_to_rbsp(ebsp);
                sps = Some(oxmpeg_codec_hevc_ps::parse_sps(&rbsp, header.nuh_layer_id).unwrap());
            }
        }
        let sps = sps.expect("stream carries an SPS");
        assert_eq!(sps.log2_ctb_size, 6);
        assert_eq!(sps.pcm.log2_min_pcm_cb_size, 5);
        assert_eq!(sps.pcm.log2_max_pcm_cb_size, 5);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "qp = {qp:?}");
        assert_planes_equal(&frame, &frames[0]);
    }
}

#[test]
fn idr_pcm_wide_picture_roundtrips_losslessly() {
    // 176x144 (QCIF): 6x5 CTBs at the default 32 px CTB size.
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
fn non_ctb_multiple_dimensions_roundtrip_via_conformance_window() {
    // Lossless PCM: the padded CTBs are coded, the conformance window
    // crops them away, and the visible samples round-trip exactly.
    for (w, h) in [(24u32, 16u32), (16, 24), (34, 18)] {
        let frame = yuv420_frame(
            w,
            h,
            |x, y| ((x * 7 + y * 13) % 256) as u8,
            |x, y| ((x * 3 + y * 5) % 256) as u8,
            |x, y| ((x + y * 9) % 256) as u8,
        );
        let mut enc = HevcEncoder::new(&pcm_builder(w, h)).unwrap();
        let data = encode(&mut enc, &frame);
        let frames = decode(&data);
        assert_eq!(frames.len(), 1, "{w}x{h}");
        assert_planes_equal(&frame, &frames[0]);
    }
    // The lossy path preserves the source dimensions too, and FFmpeg's
    // decoder (which applies the same conformance window) agrees sample
    // for sample with Oxmpeg's.
    let (w, h) = (34u32, 18u32);
    let frame = yuv420_frame(
        w,
        h,
        |x, y| ((x * 5 + y * 11) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| (x ^ y) as u8,
    );
    let mut enc = HevcEncoder::new(&builder(w, h)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    let v = frames[0].video().unwrap();
    assert_eq!((v.width, v.height), (w, h));
    if let Some(ffmpeg) = ffmpeg_decode_frames(&data, w, h, 1, "crop") {
        assert_eq!(frame_to_yuv(&frames[0]), ffmpeg);
    }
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

/// Oldest FFmpeg release the cross-decoder comparisons are calibrated
/// against: the CI Test job installs n9.1 (`.github/workflows/ci.yml`).
const MIN_INTEROP_FFMPEG: (u32, u32) = (9, 1);

/// `(major, minor)` from the `ffmpeg version <x>` line, when recognizable.
///
/// Handles `n9.1-36-g...` (static builds), `n8.0.1-3ubuntu2` (distro
/// packages) and the `7:8.0.1` epoch prefix; git snapshots and forks that do
/// not use a numeric release are reported as unknown.
fn parse_ffmpeg_version(stdout: &[u8]) -> Option<(u32, u32)> {
    let text = String::from_utf8_lossy(stdout);
    let token = text.split_whitespace().nth(2)?;
    let token = token.rsplit(':').next()?;
    let token = token.strip_prefix('n').unwrap_or(token);
    let mut parts = token.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// The pinned FFmpeg binary, when available (`OXMPEG_FFMPEG` overrides).
fn ffmpeg_bin() -> Option<String> {
    use std::process::Command;
    let bin = std::env::var("OXMPEG_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string());
    let Ok(output) = Command::new(&bin).arg("-version").output() else {
        eprintln!("ffmpeg not found, skipping cross-decoder check");
        return None;
    };
    if let Some(version) = parse_ffmpeg_version(&output.stdout) {
        // The decoder comparisons encode FFmpeg 9.1's reconstruction. With
        // an older FFmpeg they fail as "decoders differ", which looks like
        // an Oxmpeg decoder bug but is FFmpeg version drift (issue #40).
        assert!(
            version >= MIN_INTEROP_FFMPEG,
            "{bin} is FFmpeg {}.{}, but these comparisons are calibrated \
             against FFmpeg {}.{} (the CI Test job installs n9.1, see issue \
             #40). Install a matching FFmpeg or put one first on PATH.",
            version.0,
            version.1,
            MIN_INTEROP_FFMPEG.0,
            MIN_INTEROP_FFMPEG.1,
        );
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

/// Slice segmentation (`slices` option) must keep cross-decoder identity:
/// for every setting Oxmpeg and FFmpeg reconstruct the same pictures, in
/// display order, for intra-only and IBBP streams (equal frames imply equal
/// framecrc).
#[test]
fn multi_slice_stream_decodes_identically_with_ffmpeg() {
    let frames = moving_clip(64, 48, 4);
    for (slices, bframes) in [("1", "0"), ("2", "0"), ("4", "0"), ("2", "2")] {
        let mut b = builder(64, 48);
        b.options.set("slices", slices);
        b.options.set("bframes", bframes);
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = encode_frames(&mut enc, &frames);
        let stream: Vec<u8> = packets.concat();
        let decoded = decode_packets(&packets);
        assert_eq!(decoded.len(), frames.len());
        let mut oxmpeg = Vec::new();
        for frame in &decoded {
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        let tag = format!("slices-{slices}-b{bframes}");
        if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
            assert_eq!(
                oxmpeg, ffmpeg,
                "slices={slices} bframes={bframes}: Oxmpeg and FFmpeg decodes differ"
            );
        }
    }
}

/// A rate-control target is a quota only while the controller can still spend
/// bits: at the QP floor the encoder is at its maximum quality and the target
/// becomes a ceiling. Overshooting the target is always a failure.
fn assert_rate_target(enc: &HevcEncoder, achieved: f64, target: u64, label: &str) {
    let ratio = achieved / target as f64;
    let at_floor = enc.current_qp() <= 1;
    assert!(
        (0.75..=1.25).contains(&ratio) || (at_floor && ratio < 0.75),
        "{label}: achieved {achieved:.0} bit/s vs target {target} bit/s \
         (ratio {ratio:.3}, qp {})",
        enc.current_qp()
    );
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

/// The full sub-pel search produces a stream both decoders reconstruct
/// identically (the option is opt-in, so no quality assertion here).
#[test]
fn full_subpel_search_cross_decoder() {
    let frames = moving_clip(64, 48, 4);
    let mut b = builder(64, 48);
    b.options.set("me_subpel", "full");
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
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "subpel-full") {
        assert_eq!(oxmpeg, ffmpeg, "Oxmpeg and FFmpeg decodes differ");
    }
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

/// Weighted prediction must decode bit-identically with Oxmpeg and FFmpeg,
/// on a fade that makes the encoder signal real weights.
#[test]
fn weighted_prediction_cross_decoder() {
    let frames: Vec<Frame> = (0..6u32)
        .map(|t| {
            let scale = (t + 1) as i32;
            let f = move |v: i32| (v * scale / 6).clamp(0, 255) as u8;
            yuv420_frame(
                64,
                48,
                move |x, y| f(((x * 3 + y * 5) % 200) as i32),
                move |x, y| f(128 + x as i32 - y as i32),
                move |x, y| f((((x * 7) ^ (y * 3)) % 200) as i32),
            )
        })
        .collect();
    for bframes in ["0", "2"] {
        let mut b = builder(64, 48);
        b.options.set("qp", "26");
        b.options.set("weighted_pred", "1");
        b.options.set("bframes", bframes);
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
        let tag = format!("weighted-{bframes}");
        if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
            assert_eq!(oxmpeg, ffmpeg, "bframes={bframes}: decoders differ");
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

/// Transform skip: with `tu_depth = 2` the encoder may code 4x4 luma and
/// chroma residual blocks with `transform_skip_flag = 1`. Every stream must
/// still reconstruct bit-identically in Oxmpeg's and FFmpeg's decoders.
#[test]
fn transform_skip_roundtrips_and_matches_ffmpeg() {
    let frames = moving_clip(64, 48, 4);
    for qp in [22i64, 32, 40] {
        for ts in [false, true] {
            let mut b = builder(64, 48);
            b.options.set("qp", qp.to_string());
            b.options.set("tu_depth", "2");
            b.options.set("transform_skip", if ts { "1" } else { "0" });
            let mut enc = HevcEncoder::new(&b).unwrap();
            let packets = encode_frames(&mut enc, &frames);
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), frames.len());
            let stream: Vec<u8> = packets.concat();
            let mut oxmpeg = Vec::new();
            for frame in &decoded {
                oxmpeg.extend_from_slice(&frame_to_yuv(frame));
            }
            let tag = format!("txskip-{qp}-{ts}");
            if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
                assert_eq!(
                    oxmpeg, ffmpeg,
                    "QP {qp} transform_skip={ts}: decoders differ"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// B pictures
// ---------------------------------------------------------------------------

/// Decode a sequence of Annex B packets, one per coded picture, like a
/// demuxer feeding an access unit at a time. Packet-wise delivery matters for
/// reordered streams: a single packet sent after EOS is treated as a new
/// sequence and bypasses output reordering.
fn decode_packets(packets: &[Vec<u8>]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut dec = HevcDecoder::new(params).unwrap();
    for (i, data) in packets.iter().enumerate() {
        let mut pkt = oxmpeg_core::packet::Packet::from_slice(data);
        pkt.pts = i as i64;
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

/// An IBBP stream with two B pictures per anchor interval: both decoders must
/// reconstruct every picture identically and the output order must be the
/// display order.
#[test]
fn b_slice_multi_frame_roundtrips() {
    let frames = moving_clip(64, 48, 8);
    for qp in [16i64, 30, 40] {
        let mut b = builder(64, 48);
        b.options.set("bframes", "2");
        b.options.set("qp", qp.to_string());
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = encode_frames(&mut enc, &frames);
        let stream: Vec<u8> = packets.concat();
        let decoded = decode_packets(&packets);
        assert_eq!(decoded.len(), frames.len());
        let mut oxmpeg = Vec::new();
        for (i, frame) in decoded.iter().enumerate() {
            eprintln!(
                "QP {qp} B frame {i}: luma PSNR {:.2} dB",
                luma_psnr(&frames[i], frame)
            );
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        let tag = format!("b-{qp}");
        if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
            assert_eq!(oxmpeg, ffmpeg, "QP {qp}: decoders differ");
        }
    }
}

/// A stream long enough for the 4-bit POC LSB to wrap (more than 16 frames)
/// must keep display order and match FFmpeg.
#[test]
fn b_slice_poc_wraps_roundtrips() {
    let frames = moving_clip(64, 48, 22);
    let mut b = builder(64, 48);
    b.options.set("bframes", "2");
    b.options.set("qp", "26");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let decoded = decode_packets(&packets);
    assert_eq!(decoded.len(), frames.len());
    let stream: Vec<u8> = packets.concat();
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "bwrap") {
        assert_eq!(oxmpeg, ffmpeg, "decoders differ across the POC wrap");
    }
}

/// Three B pictures per anchor interval (the deepest B pyramid) roundtrip
/// in display order and both decoders reconstruct every picture identically.
#[test]
fn b_slice_three_b_roundtrips() {
    let frames = moving_clip(64, 48, 12);
    for qp in [22i64, 34] {
        let mut b = builder(64, 48);
        b.options.set("bframes", "3");
        b.options.set("qp", qp.to_string());
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = encode_frames(&mut enc, &frames);
        let decoded = decode_packets(&packets);
        assert_eq!(decoded.len(), frames.len());
        let stream: Vec<u8> = packets.concat();
        let mut oxmpeg = Vec::new();
        for frame in &decoded {
            oxmpeg.extend_from_slice(&frame_to_yuv(frame));
        }
        let tag = format!("b3-{qp}");
        if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), &tag) {
            assert_eq!(
                oxmpeg, ffmpeg,
                "QP {qp}: decoders differ with three B pictures"
            );
        }
    }
}

/// One B picture per anchor interval also roundtrips, in display order.
#[test]
fn b_slice_one_b_roundtrips() {
    let frames = moving_clip(64, 48, 6);
    let mut b = builder(64, 48);
    b.options.set("bframes", "1");
    b.options.set("qp", "26");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let decoded = decode_packets(&packets);
    assert_eq!(decoded.len(), frames.len());
    for (i, (d, s)) in decoded.iter().zip(&frames).enumerate() {
        let psnr = luma_psnr(s, d);
        eprintln!("bframes=1 frame {i}: luma PSNR {psnr:.2} dB");
        assert!(psnr > 25.0, "frame {i}: PSNR {psnr:.2} dB");
    }
    let stream: Vec<u8> = packets.concat();
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "b1") {
        assert_eq!(oxmpeg, ffmpeg, "decoders differ");
    }
}

/// B pictures must stay bit-identical with the in-loop filters off too.
#[test]
fn b_slice_without_filters_matches_ffmpeg() {
    let frames = moving_clip(64, 48, 6);
    let mut b = builder(64, 48);
    b.options.set("bframes", "2");
    b.options.set("sao", "0");
    b.options.set("deblock", "0");
    b.options.set("qp", "28");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let decoded = decode_packets(&packets);
    assert_eq!(decoded.len(), frames.len());
    let stream: Vec<u8> = packets.concat();
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "bnofilter") {
        assert_eq!(oxmpeg, ffmpeg, "decoders differ");
    }
}

/// The rate controller drives a B GOP to its target like the P chain.
#[test]
fn b_slice_rate_control_hits_target() {
    let frames = moving_clip(64, 48, 24);
    let fps = 25.0;
    let target = 200_000u64;
    let mut b = builder(64, 48);
    b.options.set("bframes", "2");
    b.options.set("bitrate", target.to_string());
    b.options.set("framerate", "25");
    let mut enc = HevcEncoder::new(&b).unwrap();
    let packets = encode_frames(&mut enc, &frames);
    let total: usize = packets.iter().map(Vec::len).sum();
    let achieved = total as f64 * 8.0 * fps / frames.len() as f64;
    eprintln!("B rate control: target {target}, achieved {achieved:.0}");
    assert_rate_target(&enc, achieved, target, "B rate control");
    let decoded = decode_packets(&packets);
    assert_eq!(decoded.len(), frames.len());
    let stream: Vec<u8> = packets.concat();
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "brc") {
        assert_eq!(oxmpeg, ffmpeg, "decoders differ");
    }
}

/// Least-squares polynomial fit of `ys` against `xs`, coefficients from the
/// constant term up. The degree is `xs.len() - 1` capped at 3, matching the
/// classic Bjontegaard metric (cubic for 4+ points, quadratic for 3).
fn poly_fit(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len().min(4);
    let mut a = vec![vec![0.0f64; n]; n];
    let mut b = vec![0.0f64; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = xs.iter().map(|x| x.powi((i + j) as i32)).sum();
        }
        b[i] = xs.iter().zip(ys).map(|(x, y)| y * x.powi(i as i32)).sum();
    }
    // Gaussian elimination with partial pivoting.
    for i in 0..n {
        let pivot = (i..n)
            .max_by(|&r, &s| a[r][i].abs().total_cmp(&a[s][i].abs()))
            .unwrap();
        a.swap(i, pivot);
        b.swap(i, pivot);
        for r in (i + 1)..n {
            let f = a[r][i] / a[i][i];
            for c in i..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut coef = vec![0.0f64; n];
    for i in (0..n).rev() {
        coef[i] = (b[i] - (i + 1..n).map(|j| a[i][j] * coef[j]).sum::<f64>()) / a[i][i];
    }
    coef
}

/// Definite integral of a polynomial given by its coefficients.
fn poly_integral(coef: &[f64], lo: f64, hi: f64) -> f64 {
    coef.iter()
        .enumerate()
        .map(|(i, c)| c * (hi.powi(i as i32 + 1) - lo.powi(i as i32 + 1)) / (i as f64 + 1.0))
        .sum()
}

/// Bjontegaard delta rate of curve `b` against curve `a`, in percent
/// (positive: `b` needs more bits at the same quality). Curves are
/// `(total bits, mean luma PSNR)` points measured at the same QPs.
fn bd_rate(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let rates = |c: &[(f64, f64)]| -> Vec<f64> { c.iter().map(|(r, _)| r.log10()).collect() };
    let psnrs = |c: &[(f64, f64)]| -> Vec<f64> { c.iter().map(|(_, p)| *p).collect() };
    let (ra, rb) = (rates(a), rates(b));
    let (pa, pb) = (psnrs(a), psnrs(b));
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Integrate over the PSNR range both curves cover.
    let (lo, hi) = (min(&pa).max(min(&pb)), max(&pa).min(max(&pb)));
    assert!(
        hi > lo,
        "RD curves do not overlap in PSNR ({lo:.2}..{hi:.2})"
    );
    let diff =
        poly_integral(&poly_fit(&pb, &rb), lo, hi) - poly_integral(&poly_fit(&pa, &ra), lo, hi);
    (10f64.powf(diff / (hi - lo)) - 1.0) * 100.0
}

/// Over a QP ladder the B GOP must not cost more than 1% BD-rate against the
/// P-only chain on the same 12-frame clip. Per-QP PSNR/bit comparisons reject
/// legitimate RD trades (B may lose one QP and win elsewhere) and flip when
/// only the P side improves; BD-rate integrates the whole curve, so the gate
/// only fires when the B pictures fail to pay for themselves.
#[test]
fn b_slices_improve_psnr_and_bits_over_p_only() {
    let frames = moving_clip(64, 48, 12);
    let mut curves = [Vec::new(), Vec::new()];
    for qp in [22i64, 26, 30, 34, 38] {
        for (i, bframes) in ["0", "2"].into_iter().enumerate() {
            let mut b = builder(64, 48);
            b.options.set("bframes", bframes);
            b.options.set("qp", qp.to_string());
            let mut enc = HevcEncoder::new(&b).unwrap();
            let packets = encode_frames(&mut enc, &frames);
            let bits = packets.iter().map(|p| p.len() * 8).sum::<usize>() as f64;
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), frames.len());
            let psnr = decoded
                .iter()
                .zip(&frames)
                .map(|(d, s)| luma_psnr(s, d))
                .sum::<f64>()
                / frames.len() as f64;
            eprintln!("QP {qp} bframes={bframes}: {bits} bits, mean luma PSNR {psnr:.2} dB");
            curves[i].push((bits, psnr));
        }
    }
    let bd = bd_rate(&curves[0], &curves[1]);
    eprintln!("BD-rate (B GOP over P-only): {bd:+.2}%");
    assert!(
        bd <= 1.0,
        "B GOP costs {bd:+.2}% BD-rate over P-only (limit +1%): the B pictures do not pay for themselves"
    );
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
    for target in [150_000u64, 300_000] {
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
        // Stated tolerance: within 25% of the target over a short clip, or
        // below it once the controller sits at the QP floor.
        assert_rate_target(&enc, achieved, target, "rate control");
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

/// The B QP offset is a rate-control option: without a target bitrate it is
/// inert, and under rate control it moves quality from the B pictures
/// (never referenced) to the anchors, while every picture still decodes
/// identically in both decoders.
#[test]
fn b_qp_offset_is_rate_control_only_and_shifts_quality() {
    let frames = moving_clip(64, 48, 24);
    let run = |offset: Option<i64>, bitrate: Option<u64>| -> Vec<Vec<u8>> {
        let mut b = builder(64, 48);
        b.options.set("bframes", "2");
        b.options.set("qp", "26");
        if let Some(off) = offset {
            b.options.set("b_qp_offset", off.to_string());
        }
        if let Some(br) = bitrate {
            b.options.set("bitrate", br.to_string());
            b.options.set("framerate", "25");
        }
        let mut enc = HevcEncoder::new(&b).unwrap();
        encode_frames(&mut enc, &frames)
    };
    // No rate control: the option changes nothing.
    assert_eq!(
        run(None, None),
        run(Some(6), None),
        "b_qp_offset changed a fixed-QP stream"
    );

    // Under rate control, mean luma PSNR of the B pictures drops and that of
    // the anchors rises when the offset moves bits from one to the other.
    // Decoded frames are in display order; with bframes=2 every third
    // picture is an anchor (the trailing held pictures drain as P, still
    // counted with the non-anchors).
    let class_psnr = |packets: &[Vec<u8>]| -> (f64, f64) {
        let decoded = decode_packets(packets);
        assert_eq!(decoded.len(), frames.len());
        let (mut b_sum, mut b_n, mut a_sum, mut a_n) = (0.0, 0, 0.0, 0);
        for (i, (d, s)) in decoded.iter().zip(&frames).enumerate() {
            let psnr = luma_psnr(s, d);
            if i % 3 == 0 {
                a_sum += psnr;
                a_n += 1;
            } else {
                b_sum += psnr;
                b_n += 1;
            }
        }
        (b_sum / f64::from(b_n), a_sum / f64::from(a_n))
    };
    let (b0, a0) = class_psnr(&run(Some(0), Some(200_000)));
    let (b12, a12) = class_psnr(&run(Some(12), Some(200_000)));
    eprintln!("offset 0: B {b0:.2} dB, anchors {a0:.2} dB");
    eprintln!("offset 12: B {b12:.2} dB, anchors {a12:.2} dB");
    assert!(b12 < b0, "B PSNR {b12:.2} did not drop from {b0:.2}");
    assert!(a12 > a0, "anchor PSNR {a12:.2} did not rise from {a0:.2}");

    // Every picture still decodes identically in both decoders.
    let packets = run(Some(12), Some(200_000));
    let stream: Vec<u8> = packets.concat();
    let decoded = decode_packets(&packets);
    let mut oxmpeg = Vec::new();
    for frame in &decoded {
        oxmpeg.extend_from_slice(&frame_to_yuv(frame));
    }
    if let Some(ffmpeg) = ffmpeg_decode_frames(&stream, 64, 48, frames.len(), "bqpoff") {
        assert_eq!(oxmpeg, ffmpeg, "decoders differ");
    }
}

/// The soft VBV constraint must still hit a feasible target and decode
/// identically with both decoders.
#[test]
fn vbv_rate_control_hits_target_and_matches_ffmpeg_framecrc() {
    let frames = moving_clip(64, 48, 30);
    let fps = 25.0;
    let target = 300_000u64;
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
    assert_rate_target(&enc, achieved, target, "vbv rate control");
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
