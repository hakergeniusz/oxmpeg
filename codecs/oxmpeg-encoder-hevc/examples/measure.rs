//! RD measurement harness: encode a raw YUV420p clip and report bits and
//! luma PSNR per QP setting.
//!
//! Usage: measure <clip.yuv> <width> <height> <frames> <qp> <out.hevc> [opt=val...]
//!
//! `bframes` cannot be set here: the PSNR loop below pairs decoded frames
//! with source frames in decode order, which only holds when the decoder
//! emits one frame per packet with no reordering (bframes > 0 delays and
//! reorders the output). bframes is forced to 0.
//!
//! The output bitstream is decoded with the oxmpeg HEVC decoder, so the PSNR
//! is measured on exactly what a decoder reconstructs (conformance window
//! applied), not on the encoder's internal buffers.

use std::io::Write;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::Encoder;
use oxmpeg_codec_hevc::HevcDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_hevc::HevcEncoder;

fn read_frame(data: &[u8], off: usize, w: usize, h: usize) -> Frame {
    let mut f = Frame::new_video(w as u32, h as u32, PixelFormat::Yuv420p);
    let video = f.video_mut().unwrap();
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut pos = off;
    for (pw, ph) in [(w, h), (cw, ch), (cw, ch)] {
        let len = pw * ph;
        video.planes.push(FramePlane {
            buffer: oxmpeg_core::buffer::Buffer::from_slice(&data[pos..pos + len]),
            offset: 0,
            linesize: pw,
        });
        pos += len;
    }
    f
}

fn luma_sse(src: &[u8], src_stride: usize, dec: &Frame, w: usize, h: usize) -> f64 {
    let v = dec.video().unwrap();
    let p = &v.planes[0];
    let bytes = p.buffer.data();
    let mut sse = 0u64;
    for y in 0..h {
        for x in 0..w {
            let a = i32::from(src[y * src_stride + x]);
            let b = i32::from(bytes[p.offset + y * p.linesize + x]);
            let d = a - b;
            sse += (d * d) as u64;
        }
    }
    sse as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 7,
        "usage: measure <clip.yuv> <w> <h> <frames> <qp> <out.hevc> [opt=val...]"
    );
    let path = &args[1];
    let w: usize = args[2].parse().unwrap();
    let h: usize = args[3].parse().unwrap();
    let frames: usize = args[4].parse().unwrap();
    let qp: i64 = args[5].parse().unwrap();
    let out = &args[6];
    let data = std::fs::read(path).unwrap();

    let mut b = oxmpeg_codec::encoder::EncoderBuilder::new(CodecId::Hevc, MediaType::Video);
    b.width = w as u32;
    b.height = h as u32;
    b.pixel_format = PixelFormat::Yuv420p;
    b.options.set("qp", qp.to_string());
    b.options.set("bframes", "0");
    for kv in &args[7..] {
        let (k, v) = kv.split_once('=').unwrap();
        assert_ne!(
            k, "bframes",
            "bframes cannot be measured here: decoded frames arrive reordered, \
             so the PSNR pairing below would attribute each frame to the wrong source"
        );
        b.options.set(k, v);
    }
    let mut enc = HevcEncoder::new(&b).unwrap();

    let frame_len = w * h + 2 * (w.div_ceil(2) * h.div_ceil(2));
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut off = 0;
    for _ in 0..frames {
        let f = read_frame(&data, off, w, h);
        off += frame_len;
        enc.send_frame(Some(&f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(p) = enc.receive_packet() {
        packets.push(p.data.data().to_vec());
    }

    let mut file = std::fs::File::create(out).unwrap();
    for p in &packets {
        file.write_all(p).unwrap();
    }

    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut dec = HevcDecoder::new(params).unwrap();
    let mut total_sse = 0.0;
    let mut total_px = 0u64;
    let mut decoded = 0usize;
    let mut src_off = 0;
    for p in &packets {
        let mut pkt = Packet::from_slice(p);
        pkt.pts = 0;
        dec.send_packet(Some(&pkt)).unwrap();
        if let Ok(f) = dec.receive_frame() {
            let sse = luma_sse(&data[src_off..], w, &f, w, h);
            let px = (w * h) as f64;
            let p = 10.0 * (255.0f64 * 255.0 / (sse / px).max(1e-9)).log10();
            eprintln!("frame {decoded}: psnr={p:.3}");
            total_sse += sse;
            total_px += (w * h) as u64;
            decoded += 1;
            src_off += frame_len;
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(f) = dec.receive_frame() {
        if src_off + frame_len > data.len() {
            break;
        }
        total_sse += luma_sse(&data[src_off..], w, &f, w, h);
        total_px += (w * h) as u64;
        decoded += 1;
        src_off += frame_len;
    }

    let bytes: usize = packets.iter().map(Vec::len).sum();
    let mse = total_sse / total_px as f64;
    let psnr = if mse > 0.0 {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    } else {
        f64::INFINITY
    };
    println!(
        "qp={qp} decoded={decoded} bytes={bytes} bits={} psnr={psnr:.4} mse={mse:.4}",
        bytes * 8
    );
}
