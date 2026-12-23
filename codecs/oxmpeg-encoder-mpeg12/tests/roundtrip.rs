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
fn roundtrip_all_dc_precisions() {
    // With a hardcoded precision-0 DC quantiser, every precision > 0 shifts
    // the decoded DC and P predictions drift, so this floor fails loudly.
    for precision in 0..=3 {
        roundtrip_ex(PixelFormat::Yuv420p, 64, 48, 4, precision, 30.0);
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
