//! Rate/quality probe for the native VP8 encoder.
//!
//! Reads a raw YUV420p file, encodes it, decodes the bitstream with
//! `oxmpeg-codec-vp8` and reports per-plane PSNR against the source.
//!
//! Usage: psnr <file.yuv> <width> <height> <qp> <loop_filter> [max_frames]
//! `loop_filter` is `auto`, `off` or a level 0..=63.

use std::fs;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_codec_vp8::header::{decode_frame_header, initial_probabilities};
use oxmpeg_codec_vp8::types::{LfDelta, Segmentation};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use vp8_native::Vp8Encoder;

fn frame_from_yuv(data: &[u8], width: usize, height: usize) -> Frame {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let y_size = width * height;
    let c_size = cw * ch;
    let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    for (plane, linesize) in [
        (&data[..y_size], width),
        (&data[y_size..y_size + c_size], cw),
        (&data[y_size + c_size..y_size + 2 * c_size], cw),
    ] {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(plane),
            offset: 0,
            linesize,
        });
    }
    frame
}

fn plane_mse(source: &Frame, decoded: &Frame, index: usize, pw: usize, ph: usize) -> (f64, usize) {
    let (src, dec) = (source.video().unwrap(), decoded.video().unwrap());
    let (sp, dp) = (&src.planes[index], &dec.planes[index]);
    let mut sum = 0f64;
    for y in 0..ph {
        for x in 0..pw {
            let a = sp.buffer.data()[sp.offset + y * sp.linesize + x] as f64;
            let b = dp.buffer.data()[dp.offset + y * dp.linesize + x] as f64;
            sum += (a - b) * (a - b);
        }
    }
    (sum, pw * ph)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "usage: {} <file.yuv> <width> <height> <qp> <auto|off|level> [max_frames]",
            args[0]
        );
        std::process::exit(2);
    }
    let path = &args[1];
    let width: usize = args[2].parse().expect("width");
    let height: usize = args[3].parse().expect("height");
    let qp: u8 = args[4].parse().expect("qp");
    let loop_filter = &args[5];
    let max_frames: usize = args
        .get(6)
        .map_or(usize::MAX, |s| s.parse().expect("frames"));

    let raw = fs::read(path).expect("read input");
    let frame_size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
    let count = (raw.len() / frame_size).min(max_frames);

    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = width as u32;
    builder.height = height as u32;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.options.set("qp", qp.to_string());
    builder.options.set("loop_filter", loop_filter);
    let mut enc = Vp8Encoder::new(&builder).expect("encoder");

    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).expect("decoder");

    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let mut mse = [0f64; 3];
    let mut samples = [0usize; 3];
    let mut bytes = 0usize;
    let mut levels = Vec::with_capacity(count);
    for i in 0..count {
        let source = frame_from_yuv(&raw[i * frame_size..(i + 1) * frame_size], width, height);
        enc.send_frame(Some(&source)).expect("send");
        let packet = enc.receive_packet().expect("packet");
        bytes += packet.data.data().len();
        let info = decode_frame_header(
            packet.data.data(),
            &initial_probabilities(),
            &LfDelta::default(),
            &Segmentation::default(),
            width as u32,
            height as u32,
        )
        .expect("header");
        levels.push(info.info.filter_level);
        dec.send_packet(Some(&packet)).expect("decode");
        let decoded = dec.receive_frame().expect("frame");
        for (index, (pw, ph)) in [(width, height), (cw, ch), (cw, ch)]
            .into_iter()
            .enumerate()
        {
            let (sum, n) = plane_mse(&source, &decoded, index, pw, ph);
            mse[index] += sum;
            samples[index] += n;
        }
    }

    let psnr = |index: usize| {
        let m = mse[index] / samples[index] as f64;
        10.0 * (255.0 * 255.0 / m).log10()
    };
    let mse_all = (mse[0] + mse[1] + mse[2]) / (samples[0] + samples[1] + samples[2]) as f64;
    let mean_level = levels.iter().map(|&l| l as f64).sum::<f64>() / levels.len() as f64;
    let (min_level, max_level) = (
        levels.iter().copied().min().unwrap_or(0),
        levels.iter().copied().max().unwrap_or(0),
    );
    println!(
        "{} {}x{} qp{} lf={} frames={} bytes={} Y={:.2} U={:.2} V={:.2} YUV={:.2} level mean={:.1} min={} max={}",
        path,
        width,
        height,
        qp,
        loop_filter,
        count,
        bytes,
        psnr(0),
        psnr(1),
        psnr(2),
        10.0 * (255.0 * 255.0 / mse_all).log10(),
        mean_level,
        min_level,
        max_level
    );
}
