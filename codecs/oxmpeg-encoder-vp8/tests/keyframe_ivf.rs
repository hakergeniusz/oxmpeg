//! Keyframe plumbing gate: the encoded VP8 keyframe, muxed as IVF, decodes
//! with oxmpeg's own VP8 decoder to exactly one frame of the right size whose
//! content is not the flat DC prediction (the residual round-tripped).

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ivf_mux as _;
use vp8_native::Vp8Encoder;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;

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

/// A 320x240 gradient frame, unlike anything DC prediction produces.
fn test_frame() -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let chroma_w = WIDTH.div_ceil(2);
    let chroma_h = HEIGHT.div_ceil(2);
    let mut planes = Vec::new();
    for (w, h) in [(WIDTH, HEIGHT), (chroma_w, chroma_h), (chroma_w, chroma_h)] {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(((x + y) & 0xff) as u8);
            }
        }
        planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    video.planes = planes;
    frame
}

fn encode_ivf(frame: &Frame) -> Vec<u8> {
    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    let mut enc = Vp8Encoder::new(&builder).unwrap();

    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(
        packet.flags & oxmpeg_core::packet::PacketFlags::KEY,
        oxmpeg_core::packet::PacketFlags::KEY
    );
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);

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
    muxer.write_packet(&mut out, &packet).unwrap();
    muxer.write_trailer(&mut out).unwrap();
    out.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// Split a one-frame IVF file into (frame payload, header fields).
fn parse_ivf(bytes: &[u8]) -> (Vec<u8>, (u32, u32, u32)) {
    assert_eq!(&bytes[0..4], b"DKIF");
    assert_eq!(&bytes[8..12], b"VP80");
    let width = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
    let height = u16::from_le_bytes([bytes[14], bytes[15]]) as u32;
    let frames = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let size = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    (bytes[44..44 + size].to_vec(), (width, height, frames))
}

#[test]
fn keyframe_decodes_to_one_320x240_frame() {
    let ivf = encode_ivf(&test_frame());
    let (payload, (width, height, frames)) = parse_ivf(&ivf);
    assert_eq!((width, height, frames), (WIDTH, HEIGHT, 1));

    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).unwrap();
    let mut packet = oxmpeg_core::packet::Packet::from_slice(&payload);
    packet.pts = 0;
    dec.send_packet(Some(&packet)).unwrap();
    dec.send_packet(None).unwrap();

    let frame = dec.receive_frame().unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Eof);
    let video = frame.video().unwrap();
    assert_eq!((video.width, video.height), (WIDTH, HEIGHT));
    assert_eq!(video.format, PixelFormat::Yuv420p);

    let chroma_w = WIDTH.div_ceil(2) as usize;
    let chroma_h = HEIGHT.div_ceil(2) as usize;
    for (index, (plane, (w, h))) in video
        .planes
        .iter()
        .zip([
            (WIDTH as usize, HEIGHT as usize),
            (chroma_w, chroma_h),
            (chroma_w, chroma_h),
        ])
        .enumerate()
    {
        let mut flat = true;
        for y in 0..h {
            for x in 0..w {
                let sample = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                flat &= sample == 128;
            }
        }
        assert!(
            !flat,
            "plane {index} {w}x{h} is still flat 128: residual was not coded"
        );
    }
}
