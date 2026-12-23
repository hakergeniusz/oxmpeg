//! Encode a raw YUV 4:2:0 file into a VP9 keyframe IVF.
//!
//! Usage: `encode_ivf <input.yuv> <width> <height> <output.ivf> [frames] [qp]
//! [tx_select] [tx_lambda_pct] [inter] [adapt] [golden_interval] [rd_lambda]
//! [sb_size] [part_rd]`
//!
//! The first frame is an intra keyframe; later frames are inter P-frames when
//! `inter` is on, with probability adaptation (`adapt`) and a GOLDEN reference
//! refreshed every `golden_interval` frames. `qp` is the VP9 `base_q_idx`
//! (default 60).

use std::env;
use std::fs;
use std::process::ExitCode;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ivf_mux as _;
use vp9_native::Vp9Encoder;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        return Err(
            "usage: encode_ivf <input.yuv> <width> <height> <output.ivf> [frames] [qp]".into(),
        );
    }
    let width: u32 = args[2].parse()?;
    let height: u32 = args[3].parse()?;
    let input = fs::read(&args[1])?;
    let max_frames: Option<usize> = args.get(5).map(|s| s.parse()).transpose()?;
    let qp: u8 = args.get(6).map(|s| s.parse()).transpose()?.unwrap_or(60);

    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    let frame_size = (width * height + 2 * chroma_w * chroma_h) as usize;
    if input.is_empty() || input.len() % frame_size != 0 {
        return Err(format!(
            "input size {} is not a multiple of the {frame_size}-byte frame size",
            input.len()
        )
        .into());
    }

    let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.options.set("qp", qp.to_string());
    if let Some(tx) = args.get(7) {
        builder.options.set("tx_select", tx.clone());
    }
    if let Some(pct) = args.get(8) {
        builder.options.set("tx_lambda_pct", pct.clone());
    }
    if let Some(inter) = args.get(9) {
        builder.options.set("inter", inter.clone());
    }
    if let Some(adapt) = args.get(10) {
        builder.options.set("adapt", adapt.clone());
    }
    if let Some(interval) = args.get(11) {
        builder.options.set("golden_interval", interval.clone());
    }
    if let Some(lambda) = args.get(12) {
        builder.options.set("rd_lambda", lambda.clone());
    }
    if let Some(sb) = args.get(13) {
        builder.options.set("sb_size", sb.clone());
    }
    if let Some(part) = args.get(14) {
        builder.options.set("part_rd", part.clone());
    }
    let mut encoder = Vp9Encoder::new(&builder)?;

    let io = FileIo::create(&args[4])?;
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    params.width = width;
    params.height = height;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 30);
    let mut muxer = find_muxer_by_name("ivf")
        .ok_or("ivf muxer not registered")?
        .create()?;
    muxer.write_header(&mut out, &[stream])?;

    let mut muxed = 0usize;
    for (index, raw) in input.chunks_exact(frame_size).enumerate() {
        if max_frames.is_some_and(|n| index >= n) {
            break;
        }
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        frame.pts = index as i64;
        let video = frame.video_mut().unwrap();
        let y_size = (width * height) as usize;
        let c_size = (chroma_w * chroma_h) as usize;
        for (data, linesize) in [
            (&raw[..y_size], width as usize),
            (&raw[y_size..y_size + c_size], chroma_w as usize),
            (&raw[y_size + c_size..], chroma_w as usize),
        ] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(data),
                offset: 0,
                linesize,
            });
        }

        encoder.send_frame(Some(&frame))?;
        while let Ok(packet) = encoder.receive_packet() {
            muxer.write_packet(&mut out, &packet)?;
            muxed += 1;
        }
    }
    encoder.send_frame(None)?;
    while let Ok(packet) = encoder.receive_packet() {
        muxer.write_packet(&mut out, &packet)?;
        muxed += 1;
    }
    muxer.write_trailer(&mut out)?;
    out.flush()?;
    eprintln!("muxed {muxed} keyframe(s) into {}", args[4]);
    Ok(())
}
