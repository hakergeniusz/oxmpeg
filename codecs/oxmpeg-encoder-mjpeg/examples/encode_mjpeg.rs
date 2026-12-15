//! Encode a raw planar YUV file into a raw MJPEG elementary stream.
//!
//! Usage: `encode_mjpeg <input.yuv> <width> <height> <pix_fmt> <output.mjpeg> [quality] [max_frames] [huffman]`
//!
//! `pix_fmt` is one of `yuv420p`, `yuv422p`, `yuv444p`, `yuvj420p`,
//! `yuvj422p`, `yuvj444p`, `gray8`. `quality` is 1..=100 (default 95).
//! `huffman` is `optimal` (default, per-image optimised tables) or
//! `standard` (fixed Annex K tables).
//! Each input frame becomes one complete baseline JPEG packet, concatenated
//! with no container framing - the same bytes a MJPEG-in-AVI/Matroska file
//! carries per video frame.

use std::env;
use std::fs;
use std::process::ExitCode;

use mjpeg_native::MjpegEncoder;
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn plane_dims(format: PixelFormat, w: u32, h: u32) -> Vec<(u32, u32)> {
    match format {
        PixelFormat::Gray8 => vec![(w, h)],
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => vec![(w, h), (w, h), (w, h)],
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => {
            vec![(w, h), (w.div_ceil(2), h), (w.div_ceil(2), h)]
        }
        _ => vec![
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ],
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        return Err(
            "usage: encode_mjpeg <input.yuv> <width> <height> <pix_fmt> <output.mjpeg> [quality] [max_frames]"
                .into(),
        );
    }
    let width: u32 = args[2].parse()?;
    let height: u32 = args[3].parse()?;
    let format = PixelFormat::from_name(&args[4])
        .ok_or_else(|| format!("unknown pixel format '{}'", args[4]))?;
    let quality = args
        .get(6)
        .map(|s| s.parse::<u8>())
        .transpose()?
        .unwrap_or(mjpeg_native::DEFAULT_QUALITY);
    let max_frames: Option<usize> = args.get(7).map(|s| s.parse()).transpose()?;

    let dims = plane_dims(format, width, height);
    let frame_size: usize = dims.iter().map(|&(w, h)| (w * h) as usize).sum();
    let input = fs::read(&args[1])?;
    if input.is_empty() || frame_size == 0 || !input.len().is_multiple_of(frame_size) {
        return Err(format!(
            "input size {} is not a multiple of the {frame_size}-byte frame size",
            input.len()
        )
        .into());
    }

    let mut builder = EncoderBuilder::new(CodecId::Mjpeg, MediaType::Video);
    builder.width = width;
    builder.height = height;
    builder.pixel_format = format;
    builder.options.set("quality", quality.to_string());
    if let Some(huffman) = args.get(8) {
        builder.options.set("huffman", huffman.clone());
    }
    let mut encoder = MjpegEncoder::new(&builder)?;

    let mut out = fs::File::create(&args[5])?;
    let mut written = 0usize;
    for (index, raw) in input.chunks_exact(frame_size).enumerate() {
        if max_frames.is_some_and(|n| index >= n) {
            break;
        }
        let mut frame = Frame::new_video(width, height, format);
        frame.pts = index as i64;
        let video = frame.video_mut().unwrap();
        let mut offset = 0usize;
        for &(pw, ph) in &dims {
            let size = (pw * ph) as usize;
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&raw[offset..offset + size]),
                offset: 0,
                linesize: pw as usize,
            });
            offset += size;
        }
        encoder.send_frame(Some(&frame))?;
        while let Ok(packet) = encoder.receive_packet() {
            use std::io::Write;
            out.write_all(packet.data.data())?;
            written += 1;
        }
    }
    encoder.send_frame(None)?;
    while let Ok(packet) = encoder.receive_packet() {
        use std::io::Write;
        out.write_all(packet.data.data())?;
        written += 1;
    }
    eprintln!("wrote {written} frame(s)");
    Ok(())
}
