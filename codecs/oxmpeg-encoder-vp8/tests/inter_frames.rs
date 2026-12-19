//! Inter-frame plumbing gate: a keyframe followed by P-frames, muxed as IVF,
//! decodes with oxmpeg's own VP8 decoder to the same number of frames with
//! good fidelity against the source.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::PacketFlags;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ivf_mux as _;
use vp8_native::Vp8Encoder;

const WIDTH: u32 = 160;
const HEIGHT: u32 = 120;
const FRAMES: usize = 8;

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

/// Frame `t` of a motion sequence: the texture pans by (2, 1) pixels per
/// frame, so P-frames have real motion to predict.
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

/// Encode the sequence and mux it into an in-memory IVF file.
fn encode_ivf() -> Vec<u8> {
    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    let mut enc = Vp8Encoder::new(&builder).unwrap();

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

    for t in 0..FRAMES {
        enc.send_frame(Some(&motion_frame(t))).unwrap();
        let mut packet = enc.receive_packet().unwrap();
        packet.pts = t as i64;
        // Only the first frame is a keyframe.
        assert_eq!(
            packet.flags.contains(PacketFlags::KEY),
            t == 0,
            "frame {t} keyframe flag"
        );
        muxer.write_packet(&mut out, &packet).unwrap();
    }
    muxer.write_trailer(&mut out).unwrap();
    out.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// Split an IVF file into its frame payloads.
fn parse_ivf(bytes: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&bytes[0..4], b"DKIF");
    assert_eq!(&bytes[8..12], b"VP80");
    assert_eq!(u16::from_le_bytes([bytes[12], bytes[13]]) as u32, WIDTH);
    assert_eq!(u16::from_le_bytes([bytes[14], bytes[15]]) as u32, HEIGHT);
    let frames = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    assert_eq!(frames, FRAMES);
    let mut out = Vec::with_capacity(frames);
    let mut pos = 32;
    for _ in 0..frames {
        let size = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        out.push(bytes[pos + 12..pos + 12 + size].to_vec());
        pos += 12 + size;
    }
    out
}

#[test]
fn inter_frame_sequence_decodes_as_ivf() {
    let ivf = encode_ivf();
    let payloads = parse_ivf(&ivf);
    assert_eq!(payloads.len(), FRAMES);
    // Only the first payload is a keyframe (frame tag bit 0 clear).
    assert_eq!(payloads[0][0] & 1, 0);
    for (t, payload) in payloads.iter().enumerate().skip(1) {
        assert_eq!(payload[0] & 1, 1, "frame {t} must be an interframe");
    }

    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).unwrap();
    let mut psnr_sum = 0f64;
    for (t, payload) in payloads.iter().enumerate() {
        let mut packet = oxmpeg_core::packet::Packet::from_slice(payload);
        packet.pts = t as i64;
        dec.send_packet(Some(&packet)).unwrap();
        let frame = dec.receive_frame().unwrap();
        let video = frame.video().unwrap();
        assert_eq!((video.width, video.height), (WIDTH, HEIGHT));

        let source = motion_frame(t);
        let src = source.video().unwrap();
        let (w, h) = (WIDTH as usize, HEIGHT as usize);
        let mut sum = 0f64;
        for y in 0..h {
            for x in 0..w {
                let a = src.planes[0].buffer.data()
                    [src.planes[0].offset + y * src.planes[0].linesize + x]
                    as f64;
                let b = video.planes[0].buffer.data()
                    [video.planes[0].offset + y * video.planes[0].linesize + x]
                    as f64;
                sum += (a - b) * (a - b);
            }
        }
        let mse = sum / (w * h) as f64;
        psnr_sum += 10.0 * (255.0 * 255.0 / mse).log10();
    }
    let psnr = psnr_sum / FRAMES as f64;
    println!("inter sequence average luma PSNR: {psnr:.2} dB");
    assert!(psnr > 35.0, "average luma PSNR {psnr:.2} dB is too low");
}
