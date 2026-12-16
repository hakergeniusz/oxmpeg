//! Decode a VP9 IVF file to raw YUV 4:2:0 with the native decoder.
//!
//! Usage: `decode_ivf <input.ivf> <output.yuv>`
//!
//! The IVF container is parsed inline (32-byte file header, 12-byte frame
//! headers) so the example needs no extra format crate: it exists to feed the
//! three-decoder identity matrix (oxmpeg, FFmpeg, vpxdec).

use std::env;
use std::fs;
use std::process::ExitCode;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_vp9::decoder::Vp9Decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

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
    if args.len() != 3 {
        return Err("usage: decode_ivf <input.ivf> <output.yuv>".into());
    }
    let data = fs::read(&args[1])?;
    if data.len() < 32 || &data[..4] != b"DKIF" {
        return Err("not an IVF file".into());
    }
    let mut out = Vec::new();
    let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    let mut dec = Vp9Decoder::new(params)?;
    let mut pos = 32usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into()?) as usize;
        pos += 12;
        if pos + size > data.len() {
            return Err("truncated IVF frame".into());
        }
        let packet = Packet::from_slice(&data[pos..pos + size]);
        pos += size;
        dec.send_packet(Some(&packet))?;
        dec.send_packet(None)?;
        loop {
            match dec.receive_frame() {
                Ok(frame) => {
                    let video = frame.video().ok_or("non-video frame")?;
                    for (index, plane) in video.planes.iter().enumerate() {
                        let (width, rows) = if index == 0 {
                            (video.width as usize, video.height as usize)
                        } else {
                            (
                                video.width.div_ceil(2) as usize,
                                video.height.div_ceil(2) as usize,
                            )
                        };
                        let buf = plane.buffer.data();
                        for row in 0..rows {
                            let start = plane.offset + row * plane.linesize;
                            out.extend_from_slice(&buf[start..start + width]);
                        }
                    }
                }
                Err(oxmpeg_core::error::Error::Eof) => break,
                Err(oxmpeg_core::error::Error::Again) => break,
                Err(err) => return Err(err.into()),
            }
        }
    }
    fs::write(&args[2], &out)?;
    eprintln!("wrote {} bytes", out.len());
    Ok(())
}
