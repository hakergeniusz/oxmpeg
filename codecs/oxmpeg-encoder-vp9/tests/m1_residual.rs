//! M1 gate: residual coding beats M0's flat prediction at every quantiser
//! and degrades monotonically as the quantiser rises.
//!
//! M0's decoded output for this input is exactly flat 128 (DC prediction of
//! the 127/129 edge sentinels, no residual), so its PSNR is recomputed here
//! from that known output instead of re-running the old encoder.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp9::decoder::Vp9Decoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use vp9_native::Vp9Encoder;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;

/// The gradient frame from the M0 test: every plane is `(x + y) & 0xff`.
fn test_frame() -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let chroma_w = WIDTH.div_ceil(2);
    let chroma_h = HEIGHT.div_ceil(2);
    let mut planes = Vec::new();
    for (w, h) in [(WIDTH, HEIGHT), (chroma_w, chroma_h), (chroma_w, chroma_h)] {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(((x + y) & 0xff) as u8);
            }
        }
        planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    video.planes = planes;
    frame
}

/// A flat mid-grey frame, predicted perfectly with no residual.
fn flat_frame(value: u8) -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let chroma_w = WIDTH.div_ceil(2);
    let chroma_h = HEIGHT.div_ceil(2);
    for (w, h) in [(WIDTH, HEIGHT), (chroma_w, chroma_h), (chroma_w, chroma_h)] {
        let data = vec![value; (w * h) as usize];
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    frame
}

fn encode(frame: &Frame, qp: u8) -> Vec<u8> {
    let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.options.set("qp", qp.to_string());
    let mut enc = Vp9Encoder::new(&builder).unwrap();
    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    packet.data.data().to_vec()
}

fn decode(data: &[u8]) -> Frame {
    let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    let mut dec = Vp9Decoder::new(params).unwrap();
    let mut packet = Packet::from_slice(data);
    packet.pts = 0;
    dec.send_packet(Some(&packet)).unwrap();
    dec.send_packet(None).unwrap();
    dec.receive_frame().unwrap()
}

/// Read a plane's visible samples into a tight row-major vector.
fn plane_samples(frame: &Frame, index: usize) -> Vec<u8> {
    let video = frame.video().unwrap();
    let plane = &video.planes[index];
    let (w, h) = match index {
        0 => (WIDTH as usize, HEIGHT as usize),
        _ => (WIDTH.div_ceil(2) as usize, HEIGHT.div_ceil(2) as usize),
    };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(plane.buffer.data()[plane.offset + y * plane.linesize + x]);
        }
    }
    out
}

/// PSNR of a decoded frame against the source frame, over all planes.
fn psnr(decoded: &Frame, source: &Frame) -> f64 {
    let mut mse = 0f64;
    let mut count = 0usize;
    for index in 0..3 {
        let d = plane_samples(decoded, index);
        let s = plane_samples(source, index);
        for (&a, &b) in d.iter().zip(s.iter()) {
            let diff = f64::from(a) - f64::from(b);
            mse += diff * diff;
            count += 1;
        }
    }
    mse /= count as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// PSNR of the flat-128 picture M0 produces, against the source frame.
fn m0_psnr(source: &Frame) -> f64 {
    let flat = flat_frame(128);
    psnr(&flat, source)
}

#[test]
fn psnr_beats_m0_and_degrades_monotonically_with_qp() {
    let source = test_frame();
    let baseline = m0_psnr(&source);
    // M0 decodes this input to a flat 128 picture (~11 dB); anything above
    // that is a real improvement, and M1 is expected to be far above it.
    assert!(
        baseline < 15.0,
        "M0's flat prediction should be poor, got {baseline:.2} dB"
    );

    let mut previous = f64::INFINITY;
    let mut table = Vec::new();
    for qp in [20u8, 40, 80, 120] {
        let decoded = decode(&encode(&source, qp));
        let value = psnr(&decoded, &source);
        assert!(
            value > baseline,
            "qp {qp}: {value:.2} dB must beat M0's {baseline:.2} dB"
        );
        assert!(
            value < previous,
            "qp {qp}: {value:.2} dB must be below the previous QP's {previous:.2} dB"
        );
        previous = value;
        table.push((qp, value));
    }
    eprintln!("M0 baseline: {baseline:.2} dB");
    for (qp, value) in table {
        eprintln!("QP {qp:3}: {value:.2} dB");
    }
}

#[test]
fn flat_input_stays_flat() {
    for qp in [20u8, 120] {
        let source = flat_frame(128);
        let decoded = decode(&encode(&source, qp));
        for index in 0..3 {
            assert!(
                plane_samples(&decoded, index).iter().all(|&s| s == 128),
                "qp {qp}: plane {index} must stay flat 128"
            );
        }
    }
}

#[test]
fn qp_zero_is_rejected() {
    let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.options.set("qp", "0");
    assert!(Vp9Encoder::new(&builder).is_err());
}
