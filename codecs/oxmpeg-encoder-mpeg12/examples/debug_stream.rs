//! Debug helper: encode tiny synthetic frames, dump the elementary stream and
//! compare decoder output (and the encoder's internal reconstruction) against
//! the source block by block.

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_encoder_mpeg12::Mpeg12Encoder;
use oxmpeg_encoder_mpeg12::picture::{BORDER, YuvPicture};

fn build_frame(width: usize, height: usize, y: &[u8], u: u8, v: u8) -> Frame {
    let (cw, ch) = (width / 2, height / 2);
    let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    for (data, linesize) in [
        (y.to_vec(), width),
        (vec![u; cw * ch], cw),
        (vec![v; cw * ch], cw),
    ] {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize,
        });
    }
    frame
}

fn plane(data: &[u8], offset: usize, linesize: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for row in 0..h {
        let s = offset + row * linesize;
        out.extend_from_slice(&data[s..s + w]);
    }
    out
}

fn decode(w: usize, h: usize, packet: &oxmpeg_core::packet::Packet) -> Vec<u8> {
    let mut params = CodecParameters::new(CodecId::Mpeg2video, MediaType::Video);
    params.width = w as u32;
    params.height = h as u32;
    params.pixel_format = PixelFormat::Yuv420p;
    let mut dec = DecoderBuilder::new(params).open().unwrap();
    dec.send_packet(Some(packet)).unwrap();
    dec.send_packet(None).unwrap();
    let out = dec.receive_frame().unwrap();
    let v = out.video().unwrap();
    let mut all = Vec::new();
    for (i, p) in v.planes.iter().enumerate() {
        let (pw, ph) = if i == 0 { (w, h) } else { (w / 2, h / 2) };
        all.extend(plane(p.buffer.data(), p.offset, p.linesize, pw, ph));
    }
    all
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

/// Visible samples of a reconstruction, plane by plane, in decoder order.
fn recon_bytes(pic: &YuvPicture, w: usize, h: usize) -> Vec<u8> {
    let ch = if pic.chroma_y_shift { h / 2 } else { h };
    let mut out = Vec::new();
    for (data, stride, pw, ph) in [
        (&pic.y, pic.stride, w, h),
        (&pic.u, pic.uv_stride, w / 2, ch),
        (&pic.v, pic.uv_stride, w / 2, ch),
    ] {
        for row in 0..ph {
            let s = BORDER * stride + BORDER + row * stride;
            out.extend_from_slice(&data[s..s + pw]);
        }
    }
    out
}

fn run_case(name: &str, w: usize, h: usize, y: Vec<u8>, u: u8, v: u8, q: i32) {
    let frame = build_frame(w, h, &y, u, v);
    let mut b = EncoderBuilder::new(CodecId::Mpeg2video, MediaType::Video);
    b.width = w as u32;
    b.height = h as u32;
    b.pixel_format = PixelFormat::Yuv420p;
    b.time_base = Rational::new(1, 25);
    b.options.set("qscale", q.to_string());
    b.options.set("gop_size", "1");
    let mut enc = Mpeg12Encoder::new(&b).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    let dec = decode(w, h, &pkt);
    let recon = recon_bytes(enc.reconstructed(), w, h);
    assert_eq!(
        dec, recon,
        "{name} q={q}: decoder output != encoder reconstruction"
    );
    println!(
        "== {name} q={q} bytes={} psnr_y={:.2}",
        pkt.data.data().len(),
        psnr(&y, &dec[..w * h])
    );
    println!("src  {:?}", &y[..8]);
    println!("dec  {:?}", &dec[..8]);
    println!("src8 {:?}", &y[8..16]);
    println!("dec8 {:?}", &dec[8..16]);
    println!("u src {} dec {}", u, dec[w * h]);
}

fn main() {
    let (w, h) = (16usize, 16usize);
    run_case("flat128", w, h, vec![128; w * h], 128, 128, 4);
    run_case("flat64", w, h, vec![64; w * h], 100, 140, 4);
    run_case(
        "hramp",
        w,
        h,
        (0..w * h).map(|i| (i % w) as u8 * 8).collect(),
        120,
        140,
        4,
    );
    run_case(
        "vramp",
        w,
        h,
        (0..w * h).map(|i| (i / w) as u8 * 8).collect(),
        120,
        140,
        4,
    );
    run_case(
        "checker",
        w,
        h,
        (0..w * h)
            .map(|i| {
                if ((i % w) + (i / w)) % 2 == 0 {
                    200
                } else {
                    60
                }
            })
            .collect(),
        120,
        140,
        4,
    );
    run_case(
        "grad",
        w,
        h,
        (0..w * h)
            .map(|i| ((i % w) * 2 + (i / w) * 3) as u8)
            .collect(),
        120,
        140,
        4,
    );
    run_case(
        "grad_q2",
        w,
        h,
        (0..w * h)
            .map(|i| ((i % w) * 2 + (i / w) * 3) as u8)
            .collect(),
        120,
        140,
        2,
    );
}
