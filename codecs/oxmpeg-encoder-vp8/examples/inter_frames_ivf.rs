//! Encode a synthetic motion sequence as VP8 (one keyframe, then P-frames),
//! write it as IVF, and dump the oxmpeg decoder's output as raw YUV plus
//! framecrc-style per-frame checksums.
//!
//! Used to cross-check the encoder against an independent decoder:
//!
//! ```text
//! cargo run -p oxmpeg-encoder-vp8 --example inter_frames_ivf -- out.ivf out.yuv
//! ffmpeg -f ivf -i out.ivf -f rawvideo -pix_fmt yuv420p ref.yuv
//! ffmpeg -f ivf -i out.ivf -f framecrc -
//! cmp out.yuv ref.yuv
//! ```

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ivf_mux as _;
use vp8_native::Vp8Encoder;

const WIDTH: u32 = 160;
const HEIGHT: u32 = 120;
const FRAMES: usize = 12;

/// In-memory `IoContext` so the IVF muxer writes into a buffer.
struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                shared: Arc::clone(&shared),
                pos: 0,
            },
            shared,
        )
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let shared = self.shared.lock().unwrap();
        let n = buf.len().min(shared.len().saturating_sub(self.pos));
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        if shared.len() < self.pos + buf.len() {
            shared.resize(self.pos + buf.len(), 0);
        }
        shared[self.pos..self.pos + buf.len()].copy_from_slice(buf);
        self.pos += buf.len();
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        let new = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => shared.len() as i64 + d,
        };
        assert!(new >= 0);
        self.pos = new as usize;
        Ok(self.pos as u64)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

/// Frame `t` of the motion sequence: the texture pans by (2, 1) pixels per
/// frame, with a moving bright square.
fn motion_frame(t: usize) -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let (cw, ch) = (WIDTH.div_ceil(2), HEIGHT.div_ceil(2));
    for (w, h, seed) in [(WIDTH, HEIGHT, 0usize), (cw, ch, 7), (cw, ch, 13)] {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let sx = x + 2 * t;
                let sy = y + t;
                let base = ((sx * 5 + sy * 3 + seed) % 200) as i32 + 20;
                let square =
                    i32::from((sx as i32 - 20).abs() < 10 && (sy as i32 - 16).abs() < 8) * 30;
                data.push((base + square).min(255) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: oxmpeg_core::buffer::Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    frame
}

/// FFmpeg's `av_adler32_update(0, ...)`, which is what the framecrc muxer
/// hashes for each packet.
fn adler32(adler: u32, data: &[u8]) -> u32 {
    const BASE: u32 = 65521;
    const NMAX: usize = 5552;
    let mut s1 = adler & 0xffff;
    let mut s2 = adler >> 16;
    for chunk in data.chunks(NMAX) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= BASE;
        s2 %= BASE;
    }
    ((s2 % BASE) << 16) | (s1 % BASE)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ivf_path = args.get(1).cloned().unwrap_or_default();
    let yuv_path = args.get(2).cloned().unwrap_or_default();

    // Encode the sequence with a single encoder: keyframe, then P-frames.
    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    let mut enc = Vp8Encoder::new(&builder).unwrap();
    let mut packets = Vec::new();
    for t in 0..FRAMES {
        enc.send_frame(Some(&motion_frame(t))).unwrap();
        let mut packet = enc.receive_packet().unwrap();
        packet.pts = t as i64;
        packets.push(packet);
    }
    enc.send_frame(None).unwrap();

    // Mux to IVF.
    let (io, shared) = MemoryIo::new();
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    params.width = WIDTH;
    params.height = HEIGHT;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 30);
    let mut muxer = find_muxer_by_name("ivf")
        .expect("ivf muxer registered")
        .create()
        .unwrap();
    muxer.write_header(&mut out, &[stream]).unwrap();
    for packet in &packets {
        muxer.write_packet(&mut out, packet).unwrap();
    }
    muxer.write_trailer(&mut out).unwrap();
    out.flush().unwrap();
    let ivf = shared.lock().unwrap().clone();
    if !ivf_path.is_empty() {
        std::fs::write(&ivf_path, &ivf).unwrap();
    }

    // Decode with oxmpeg's VP8 decoder and dump raw YUV + framecrc lines.
    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).unwrap();
    let mut yuv = Vec::new();
    for (t, packet) in packets.iter().enumerate() {
        dec.send_packet(Some(packet)).unwrap();
        let frame = dec.receive_frame().unwrap();
        let video = frame.video().unwrap();
        let mut packed = Vec::new();
        for plane in &video.planes {
            packed.extend_from_slice(&plane.buffer.data()[plane.offset..]);
        }
        let size = packed.len();
        println!(
            "0, {:10}, {:10}, {:8}, {:8}, 0x{:08x}",
            t,
            t,
            1,
            size,
            adler32(0, &packed)
        );
        yuv.extend_from_slice(&packed);
    }
    if !yuv_path.is_empty() {
        std::fs::write(&yuv_path, &yuv).unwrap();
    }
}
