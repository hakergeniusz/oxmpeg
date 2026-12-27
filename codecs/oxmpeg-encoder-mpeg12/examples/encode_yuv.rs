//! Encode a raw planar YUV file to an MPEG-2 video elementary stream.
//!
//! Usage: `encode_yuv <in.yuv> <width> <height> <frames> <qscale> <out.m2v>
//! [bitrate] [gop_size]`
//!
//! `qscale` 0 selects the bit-rate feedback controller (using `bitrate`,
//! default 1 Mbit/s) instead of a fixed quantiser.

use std::fs::File;
use std::io::{BufWriter, Read, Write};

use oxmpeg_codec::encoder::Encoder;
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_encoder_mpeg12::Mpeg12Encoder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 {
        eprintln!(
            "usage: {} <in.yuv> <width> <height> <frames> <qscale> <out.m2v> [bitrate]",
            args[0]
        );
        std::process::exit(2);
    }
    let in_path = &args[1];
    let width: u32 = args[2].parse()?;
    let height: u32 = args[3].parse()?;
    let frames: usize = args[4].parse()?;
    let qscale: i64 = args[5].parse()?;
    let out_path = &args[6];
    let bitrate: i64 = args
        .get(7)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(1_000_000);
    let gop: i64 = args.get(8).map(|s| s.parse()).transpose()?.unwrap_or(12);

    let mut builder = EncoderBuilder::new(CodecId::Mpeg2video, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 25);
    builder.bit_rate = if qscale == 0 { bitrate } else { 0 };
    if qscale > 0 {
        builder.options.set("qscale", qscale.to_string());
    }
    builder.options.set("gop_size", gop.to_string());
    let mut encoder = Mpeg12Encoder::new(&builder)?;

    let frame_size = (width as usize * height as usize * 3) / 2;
    let mut input = vec![0u8; frame_size * frames];
    File::open(in_path)?.read_exact(&mut input)?;
    let mut out = BufWriter::new(File::create(out_path)?);

    for i in 0..frames {
        let data = &input[i * frame_size..(i + 1) * frame_size];
        let y_size = width as usize * height as usize;
        let c_size = y_size / 4;
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        frame.pts = i as i64;
        frame.duration = 1;
        if let Some(video) = frame.video_mut() {
            let planes = [
                (0usize, y_size, width as usize),
                (y_size, c_size, width as usize / 2),
                (y_size + c_size, c_size, width as usize / 2),
            ];
            for (off, size, linesize) in planes {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(&data[off..off + size]),
                    offset: 0,
                    linesize,
                });
            }
        }
        encoder.send_frame(Some(&frame))?;
        let packet = encoder.receive_packet()?;
        out.write_all(packet.data.data())?;
    }
    encoder.send_frame(None)?;
    out.flush()?;
    Ok(())
}
