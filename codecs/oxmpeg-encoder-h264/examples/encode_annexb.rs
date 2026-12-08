//! Encode a raw YUV 4:2:0 8-bit file into an Annex B H.264 stream.
//!
//! Usage: `encode_annexb <input.yuv> <width> <height> <output.h264> [qp] [gop] [entropy] [key=value ...]`
//!
//! Trailing `key=value` arguments set any encoder option, e.g. `p8x8=0` or
//! `i8x8=1`; the third positional argument may also be a bare entropy
//! value (`cavlc` or `cabac`).

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_h264::H264Encoder;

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
            "usage: encode_annexb <input.yuv> <width> <height> <output.h264> [qp] [gop] [entropy] [key=value ...]"
                .into(),
        );
    }
    let width: u32 = args[2].parse()?;
    let height: u32 = args[3].parse()?;
    let input = fs::read(&args[1])?;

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

    let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = PixelFormat::Yuv420p;
    if let Some(qp) = args.get(5).filter(|a| !a.contains('=')) {
        builder.options.set("qp", qp.clone());
    }
    if let Some(gop) = args.get(6).filter(|a| !a.contains('=')) {
        builder.options.set("gop", gop.clone());
    }
    for arg in &args[5..] {
        let Some((key, value)) = arg.split_once('=') else {
            continue;
        };
        builder.options.set(key, value);
    }
    if let Some(entropy) = args.get(7).filter(|a| !a.contains('=')) {
        builder.options.set("entropy", entropy.clone());
    }
    let mut encoder = H264Encoder::new(&builder)?;

    let mut output = fs::File::create(&args[4])?;
    for (index, raw) in input.chunks_exact(frame_size).enumerate() {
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
            output.write_all(packet.data.data())?;
        }
    }
    encoder.send_frame(None)?;
    while let Ok(packet) = encoder.receive_packet() {
        output.write_all(packet.data.data())?;
    }
    Ok(())
}
