//! Encode/decode round-trip tests for the native MPEG-2 encoder.
//!
//! Frames are encoded, decoded with the workspace's own MPEG-2 decoder and
//! compared against the source; a PSNR floor guards against bitstream or
//! reconstruction regressions.

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_encoder_mpeg12::Mpeg12Encoder;
use oxmpeg_encoder_mpeg12::picture::{BORDER, YuvPicture};

fn build_frame(width: usize, height: usize, idx: usize, format: PixelFormat) -> Frame {
    let chroma_y_shift = matches!(format, PixelFormat::Yuv420p);
    let (cw, ch) = if chroma_y_shift {
        (width / 2, height / 2)
    } else {
        (width / 2, height)
    };
    let mut y = vec![0u8; width * height];
    for row in 0..height {
        for col in 0..width {
            // Gradient background plus a moving bright square, so both
            // intra and inter prediction have something to work with.
            let mut v = ((row * 3 + col * 2) % 200) as u8;
            let sx = (idx * 3 + 8) % width.saturating_sub(16).max(1);
            let sy = (idx * 2 + 4) % height.saturating_sub(16).max(1);
            if col >= sx && col < sx + 12 && row >= sy && row < sy + 12 {
                v = 240;
            }
            y[row * width + col] = v;
        }
    }
    // Smooth, low-amplitude chroma: exercises AC coding without burying the
    // syntax/geometry checks under quantiser noise.
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for i in 0..u.len() {
        u[i] = (100 + (i % 8)) as u8;
        v[i] = (150 - (i % 6)) as u8;
    }

    let mut frame = Frame::new_video(width as u32, height as u32, format);
    frame.pts = idx as i64;
    frame.duration = 1;
    let video = frame.video_mut().expect("video frame");
    for (data, linesize) in [(y, width), (u, cw), (v, cw)] {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize,
        });
    }
    frame
}

/// Like [`build_frame`], but with non-smooth, high-contrast chroma so a
/// shifted or half-written chroma plane cannot hide behind a PSNR floor.
fn build_frame_hc(width: usize, height: usize, idx: usize, format: PixelFormat) -> Frame {
    let mut frame = build_frame(width, height, idx, format);
    let (cw, ch) = if matches!(format, PixelFormat::Yuv420p) {
        (width / 2, height / 2)
    } else {
        (width / 2, height)
    };
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            // Non-periodic hash of the coordinates: every row differs from
            // its neighbours by large, irregular steps.
            u[y * cw + x] = ((x * 73 + y * 151 + idx * 37) % 256) as u8;
            v[y * cw + x] = ((x * 199 + y * 61 + idx * 89 + 128) % 256) as u8;
        }
    }
    let video = frame.video_mut().expect("video frame");
    for (i, data) in [u, v].into_iter().enumerate() {
        video.planes[1 + i].buffer = Buffer::from_slice(&data);
        video.planes[1 + i].linesize = cw;
    }
    frame
}

fn encoder(width: u32, height: u32, format: PixelFormat, qscale: i32) -> Mpeg12Encoder {
    encoder_with(width, height, format, qscale, 0, 12)
}

fn encoder_with(
    width: u32,
    height: u32,
    format: PixelFormat,
    qscale: i32,
    intra_dc_precision: u8,
    gop_size: usize,
) -> Mpeg12Encoder {
    let mut b = EncoderBuilder::new(CodecId::Mpeg2video, MediaType::Video);
    b.width = width;
    b.height = height;
    b.pixel_format = format;
    b.time_base = Rational::new(1, 25);
    b.options.set("qscale", qscale.to_string());
    b.options
        .set("intra_dc_precision", intra_dc_precision.to_string());
    b.options.set("gop_size", gop_size.to_string());
    Mpeg12Encoder::new(&b).expect("encoder")
}

fn decoder(
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Box<dyn oxmpeg_codec::decoder::Decoder> {
    let mut params = CodecParameters::new(CodecId::Mpeg2video, MediaType::Video);
    params.width = width;
    params.height = height;
    params.pixel_format = format;
    DecoderBuilder::new(params).open().expect("decoder")
}

fn plane_bytes(frame: &Frame) -> Vec<u8> {
    let video = frame.video().expect("video");
    let mut out = Vec::new();
    for plane in &video.planes {
        let data = plane.buffer.data();
        let (w, h) = match out.is_empty() {
            true => (video.width as usize, video.height as usize),
            false => (
                video.width as usize / 2,
                if matches!(video.format, PixelFormat::Yuv420p) {
                    video.height as usize / 2
                } else {
                    video.height as usize
                },
            ),
        };
        for row in 0..h {
            let start = plane.offset + row * plane.linesize;
            out.extend_from_slice(&data[start..start + w]);
        }
    }
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = f64::from(*x) - f64::from(*y);
        sse += d * d;
    }
    if sse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 * a.len() as f64 / sse).log10()
}

fn roundtrip(format: PixelFormat, width: usize, height: usize, qscale: i32, min_psnr: f64) {
    roundtrip_ex(format, width, height, qscale, 0, min_psnr);
}

fn roundtrip_ex(
    format: PixelFormat,
    width: usize,
    height: usize,
    qscale: i32,
    intra_dc_precision: u8,
    min_psnr: f64,
) {
    let frames = 6;
    let mut enc = encoder_with(
        width as u32,
        height as u32,
        format,
        qscale,
        intra_dc_precision,
        12,
    );
    let mut dec = decoder(width as u32, height as u32, format);
    let mut sources = Vec::new();
    let mut decoded = Vec::new();
    for idx in 0..frames {
        let frame = build_frame(width, height, idx, format);
        sources.push(plane_bytes(&frame));
        enc.send_frame(Some(&frame)).expect("send");
        let packet = enc.receive_packet().expect("receive");
        assert!(!packet.data.data().is_empty());
        dec.send_packet(Some(&packet)).expect("dec send");
        while let Ok(out) = dec.receive_frame() {
            decoded.push(plane_bytes(&out));
        }
    }
    enc.send_frame(None).expect("drain");
    dec.send_packet(None).expect("dec drain");
    while let Ok(out) = dec.receive_frame() {
        decoded.push(plane_bytes(&out));
    }
    assert_eq!(decoded.len(), sources.len(), "frame count");
    for (i, (src, dec)) in sources.iter().zip(decoded.iter()).enumerate() {
        let p = psnr(src, dec);
        assert!(p >= min_psnr, "frame {i}: PSNR {p:.2} < {min_psnr}");
    }
}

#[test]
fn roundtrip_i420_q4() {
    roundtrip(PixelFormat::Yuv420p, 64, 48, 4, 30.0);
}

#[test]
fn roundtrip_i422_q4() {
    roundtrip(PixelFormat::Yuv422p, 64, 48, 4, 30.0);
}

#[test]
fn roundtrip_i420_q8() {
    roundtrip(PixelFormat::Yuv420p, 64, 48, 8, 25.0);
}

#[test]
fn roundtrip_i422_q8() {
    roundtrip(PixelFormat::Yuv422p, 64, 48, 8, 25.0);
}

#[test]
fn roundtrip_i420_q4_128x96() {
    roundtrip(PixelFormat::Yuv420p, 128, 96, 4, 30.0);
}

#[test]
fn roundtrip_i422_q4_128x96() {
    roundtrip(PixelFormat::Yuv422p, 128, 96, 4, 30.0);
}

#[test]
fn roundtrip_all_dc_precisions() {
    // With a hardcoded precision-0 DC quantiser, every precision > 0 shifts
    // the decoded DC and P predictions drift, so this floor fails loudly.
    for precision in 0..=3 {
        roundtrip_ex(PixelFormat::Yuv420p, 64, 48, 4, precision, 30.0);
    }
}

#[test]
fn roundtrip_all_dc_precisions_422() {
    // Same but for 4:2:2, verifying chroma siting fix.
    for precision in 0..=3 {
        roundtrip_ex(PixelFormat::Yuv422p, 64, 48, 4, precision, 30.0);
    }
}

fn picture_bytes(pic: &YuvPicture) -> Vec<u8> {
    let mut out = Vec::new();
    for (plane, stride, w, h) in [
        (&pic.y, pic.stride, pic.width, pic.height),
        (&pic.u, pic.uv_stride, pic.cw, pic.ch),
        (&pic.v, pic.uv_stride, pic.cw, pic.ch),
    ] {
        for row in 0..h {
            let start = BORDER * stride + BORDER + row * stride;
            out.extend_from_slice(&plane[start..start + w]);
        }
    }
    out
}

#[test]
fn intra_reconstruction_matches_decoder_at_every_dc_precision() {
    // All-intra stream: the encoder's reference reconstruction must equal
    // the decoder's output bit-exactly for every DC precision.
    let (width, height) = (64usize, 48usize);
    for precision in 0..=3u8 {
        let mut enc = encoder_with(
            width as u32,
            height as u32,
            PixelFormat::Yuv420p,
            4,
            precision,
            1,
        );
        let mut dec = decoder(width as u32, height as u32, PixelFormat::Yuv420p);
        let mut recon = Vec::new();
        let mut decoded = Vec::new();
        for idx in 0..3 {
            let frame = build_frame(width, height, idx, PixelFormat::Yuv420p);
            enc.send_frame(Some(&frame)).expect("send");
            let packet = enc.receive_packet().expect("receive");
            dec.send_packet(Some(&packet)).expect("dec send");
            while let Ok(out) = dec.receive_frame() {
                decoded.push(plane_bytes(&out));
            }
            recon.push(picture_bytes(enc.reconstructed()));
        }
        dec.send_packet(None).expect("dec drain");
        while let Ok(out) = dec.receive_frame() {
            decoded.push(plane_bytes(&out));
        }
        assert_eq!(recon.len(), decoded.len(), "precision {precision}");
        for (idx, (r, d)) in recon.iter().zip(decoded.iter()).enumerate() {
            assert_eq!(r, d, "precision {precision} frame {idx}");
        }
    }
}

/// Encode `frames` frames with the given GOP and assert, for every picture,
/// that the encoder's internal reference reconstruction equals the
/// workspace decoder's output bit-exactly.
fn assert_recon_matches_decoder(
    format: PixelFormat,
    width: usize,
    height: usize,
    qscale: i32,
    gop_size: usize,
    frames: usize,
) {
    let mut enc = encoder_with(width as u32, height as u32, format, qscale, 0, gop_size);
    let mut dec = decoder(width as u32, height as u32, format);
    let mut recons = Vec::new();
    let mut decoded = Vec::new();
    for idx in 0..frames {
        let frame = build_frame_hc(width, height, idx, format);
        enc.send_frame(Some(&frame)).expect("send");
        let packet = enc.receive_packet().expect("receive");
        dec.send_packet(Some(&packet)).expect("dec send");
        while let Ok(out) = dec.receive_frame() {
            decoded.push(plane_bytes(&out));
        }
        recons.push(picture_bytes(enc.reconstructed()));
    }
    dec.send_packet(None).expect("dec drain");
    while let Ok(out) = dec.receive_frame() {
        decoded.push(plane_bytes(&out));
    }
    assert_eq!(recons.len(), decoded.len(), "frame count");
    for (idx, (r, d)) in recons.iter().zip(decoded.iter()).enumerate() {
        assert_eq!(r.len(), d.len(), "frame {idx}: size");
        if let Some(pos) = r.iter().zip(d.iter()).position(|(a, b)| a != b) {
            panic!(
                "frame {idx}: recon != decoded at byte {pos}: {} != {}",
                r[pos], d[pos]
            );
        }
    }
}

#[test]
fn i422_intra_reconstruction_matches_decoder() {
    // Intra-only 4:2:2: every chroma block must land where the decoder puts
    // it (`mb_y * 16`, not `mb_y * 8`).
    assert_recon_matches_decoder(PixelFormat::Yuv422p, 64, 48, 4, 1, 3);
}

#[test]
fn p_frame_reconstruction_matches_decoder_420() {
    // 4:2:0 with a GOP > 1: the encoder's reference must match the decoder's
    // oddified inter dequantisation on every P picture.
    assert_recon_matches_decoder(PixelFormat::Yuv420p, 64, 48, 4, 12, 6);
}

#[test]
fn i422_p_frame_reconstruction_matches_decoder() {
    // 4:2:2 over a GOP > 1 exercises both the chroma block origin and the
    // 16-row chroma motion compensation.
    assert_recon_matches_decoder(PixelFormat::Yuv422p, 64, 48, 4, 12, 6);
}

/// A `yuv420p` frame holding the visible samples of a 4:2:0 picture.
fn frame_from_picture(pic: &YuvPicture, idx: usize) -> Frame {
    let (w, h) = (pic.width, pic.height);
    let (cw, ch) = (pic.cw, pic.ch);
    let mut frame = Frame::new_video(w as u32, h as u32, PixelFormat::Yuv420p);
    frame.pts = idx as i64;
    frame.duration = 1;
    let mut planes = Vec::new();
    for (data, stride, pw, ph) in [
        (&pic.y, pic.stride, w, h),
        (&pic.u, pic.uv_stride, cw, ch),
        (&pic.v, pic.uv_stride, cw, ch),
    ] {
        let mut out = Vec::with_capacity(pw * ph);
        for row in 0..ph {
            let s = BORDER * stride + BORDER + row * stride;
            out.extend_from_slice(&data[s..s + pw]);
        }
        planes.push((out, pw));
    }
    let video = frame.video_mut().expect("video frame");
    for (data, linesize) in planes {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize,
        });
    }
    frame
}

#[test]
fn identical_frame_reuses_reference_via_skipped_macroblocks() {
    let (width, height) = (64usize, 48usize);
    let mut enc = encoder(width as u32, height as u32, PixelFormat::Yuv420p, 4);
    let mut dec = decoder(width as u32, height as u32, PixelFormat::Yuv420p);
    let frame = build_frame(width, height, 0, PixelFormat::Yuv420p);
    let mut sizes = Vec::new();
    let mut decoded = Vec::new();
    // Feed the encoder's own reconstruction back as the next source: the
    // residual is then exactly zero, so interior macroblocks are skipped.
    for idx in 0..2 {
        let input = if idx == 0 {
            frame.clone()
        } else {
            frame_from_picture(enc.reconstructed(), idx)
        };
        enc.send_frame(Some(&input)).expect("send");
        let packet = enc.receive_packet().expect("receive");
        sizes.push(packet.data.data().len());
        dec.send_packet(Some(&packet)).expect("dec send");
        while let Ok(out) = dec.receive_frame() {
            decoded.push(plane_bytes(&out));
        }
    }
    dec.send_packet(None).expect("dec drain");
    while let Ok(out) = dec.receive_frame() {
        decoded.push(plane_bytes(&out));
    }
    assert_eq!(decoded.len(), 2);
    // The P picture reconstructs the reference exactly: every interior
    // macroblock is skipped and the slice-edge ones carry no residual.
    assert_eq!(
        decoded[0], decoded[1],
        "P picture must reproduce the reference"
    );
    // It must actually take the skip path instead of re-coding the frame.
    assert!(
        sizes[1] * 2 < sizes[0],
        "P picture {} bytes vs I picture {} bytes",
        sizes[1],
        sizes[0]
    );
}

#[test]
fn flush_starts_a_new_gop_with_an_i_picture() {
    let (width, height) = (64usize, 48usize);
    let mut enc = encoder(width as u32, height as u32, PixelFormat::Yuv420p, 4);
    let frame = build_frame(width, height, 0, PixelFormat::Yuv420p);
    enc.send_frame(Some(&frame)).unwrap();
    let first = enc.receive_packet().unwrap();
    assert_eq!(&first.data.data()[..4], &[0, 0, 1, 0xb3]);
    enc.send_frame(Some(&frame)).unwrap();
    let p = enc.receive_packet().unwrap();
    assert_eq!(&p.data.data()[..4], &[0, 0, 1, 0x00], "second picture is P");
    enc.flush();
    enc.send_frame(Some(&frame)).unwrap();
    let after = enc.receive_packet().unwrap();
    // A sequence header again means the picture after a flush is an I
    // picture, not a P picture predicted from the pre-flush reference.
    assert_eq!(&after.data.data()[..4], &[0, 0, 1, 0xb3]);
}

#[test]
fn rejects_mismatched_frame_format_and_dimensions() {
    let mut enc = encoder(64, 48, PixelFormat::Yuv420p, 4);
    // Wrong dimensions.
    let frame = build_frame(32, 32, 0, PixelFormat::Yuv420p);
    assert!(matches!(
        enc.send_frame(Some(&frame)),
        Err(Error::InvalidArgument)
    ));
    // 4:4:4 is not part of the macroblock layout.
    let frame = build_frame(64, 48, 0, PixelFormat::Yuv444p);
    assert!(matches!(
        enc.send_frame(Some(&frame)),
        Err(Error::InvalidArgument)
    ));
    // Configured 4:2:0 but the frame is 4:2:2.
    let frame = build_frame(64, 48, 0, PixelFormat::Yuv422p);
    assert!(matches!(
        enc.send_frame(Some(&frame)),
        Err(Error::InvalidArgument)
    ));
}

#[test]
fn elementary_stream_starts_with_sequence_header() {
    let frame = build_frame(32, 32, 0, PixelFormat::Yuv420p);
    let mut enc = encoder(32, 32, PixelFormat::Yuv420p, 4);
    enc.send_frame(Some(&frame)).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(&packet.data.data()[..4], &[0x00, 0x00, 0x01, 0xb3]);
}

#[test]
fn rejects_unsupported_pixel_format() {
    let mut b = EncoderBuilder::new(CodecId::Mpeg2video, MediaType::Video);
    b.width = 32;
    b.height = 32;
    b.pixel_format = PixelFormat::Rgb24;
    b.time_base = Rational::new(1, 25);
    assert!(Mpeg12Encoder::new(&b).is_err());
}

#[test]
fn receive_before_send_is_again() {
    let mut enc = encoder(32, 32, PixelFormat::Yuv420p, 4);
    assert!(matches!(enc.receive_packet(), Err(Error::Again)));
}
