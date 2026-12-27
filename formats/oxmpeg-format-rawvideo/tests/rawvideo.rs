//! Integration tests for the rawvideo demuxer and muxer: frame-size
//! packetization, plane reconstruction and byte-identical muxing.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{Demuxer, SeekFlags, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_rawvideo::{
    RawVideoDemuxer, RawVideoMuxer, frame_planes, frame_size, parse_framerate, parse_video_size,
    plane_layouts,
};

/// Seekable in-memory I/O. Bytes are shared through an `Arc<Mutex<_>>` so a
/// test can inspect them after `BufferedIo` consumed the writer.
struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new(data: Vec<u8>) -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(data));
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
        let n = (shared.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        let end = self.pos + buf.len();
        if end > shared.len() {
            shared.resize(end, 0);
        }
        shared[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        self.pos = match pos {
            SeekFrom::Start(p) => p as usize,
            SeekFrom::End(off) => (shared.len() as i64 + off).max(0) as usize,
            SeekFrom::Current(off) => (self.pos as i64 + off).max(0) as usize,
        };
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

fn buffered(data: Vec<u8>) -> (BufferedIo, Arc<Mutex<Vec<u8>>>) {
    let (io, shared) = MemoryIo::new(data);
    (BufferedIo::new(Box::new(io)), shared)
}

fn raw_demuxer(options: &[(&str, &str)]) -> RawVideoDemuxer {
    let mut demuxer = RawVideoDemuxer::new();
    for (key, value) in options {
        demuxer.set_option(key, value).unwrap();
    }
    demuxer
}

fn yuv420p_options() -> [(&'static str, &'static str); 3] {
    [
        ("pixel_format", "yuv420p"),
        ("video_size", "16x16"),
        ("framerate", "25"),
    ]
}

/// Deterministic frame bytes: every byte depends on its offset and frame.
fn test_frames(frame_size: usize, frames: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(frame_size * frames);
    for frame in 0..frames {
        for i in 0..frame_size {
            data.push((i.wrapping_mul(7).wrapping_add(frame * 31) % 251) as u8);
        }
    }
    data
}

fn video_stream(codec_id: CodecId) -> Stream {
    Stream::new(0, CodecParameters::new(codec_id, MediaType::Video))
}

#[test]
fn plane_layouts_and_frame_sizes() {
    let planes = plane_layouts(PixelFormat::Yuv420p, 16, 16).unwrap();
    assert_eq!(planes.len(), 3);
    assert_eq!(planes[0].linesize, 16);
    assert_eq!(planes[0].height, 16);
    assert_eq!(planes[1], planes[2]);
    assert_eq!(planes[1].linesize, 8);
    assert_eq!(planes[1].height, 8);
    assert_eq!(frame_size(PixelFormat::Yuv420p, 16, 16), Some(384));

    // Odd dimensions round the chroma planes up (AV_CEIL_RSHIFT).
    assert_eq!(
        frame_size(PixelFormat::Yuv420p, 17, 17),
        Some(17 * 17 + 2 * 9 * 9)
    );

    // 4:2:2 keeps full chroma height; gray has one plane.
    assert_eq!(
        frame_size(PixelFormat::Yuv422p, 10, 6),
        Some(10 * 6 + 2 * 5 * 6)
    );
    assert_eq!(frame_size(PixelFormat::Gray8, 10, 6), Some(60));

    // Semi-planar chroma is interleaved in a second plane whose line size
    // rounds the width up to a whole chroma pair (ffmpeg: 9x5 nv12 = 75).
    let nv12 = plane_layouts(PixelFormat::Nv12, 8, 6).unwrap();
    assert_eq!(nv12.len(), 2);
    assert_eq!(nv12[1].linesize, 8);
    assert_eq!(nv12[1].height, 3);
    assert_eq!(frame_size(PixelFormat::Nv12, 9, 5), Some(9 * 5 + 10 * 3));

    // >8-bit samples use 16-bit containers.
    assert_eq!(
        frame_size(PixelFormat::Yuv420p10le, 8, 8),
        Some(2 * (64 + 2 * 16))
    );
    // Odd chroma width still gets a 2-byte sample per chroma column.
    assert_eq!(
        frame_size(PixelFormat::Yuv420p10le, 9, 5),
        Some(2 * (9 * 5 + 2 * 5 * 3))
    );

    // Packed 4:2:2 rounds odd widths up to a whole chroma pair
    // (ffmpeg: 17x13 yuyv422 = 4 * 9 * 13, 1x13 = 52).
    assert_eq!(frame_size(PixelFormat::Yuyv422, 17, 13), Some(468));
    assert_eq!(frame_size(PixelFormat::Uyvy422, 1, 13), Some(52));

    // Bit-packed mono and pal8 (palette trailer) are not laid out.
    assert_eq!(frame_size(PixelFormat::MonoWhite, 8, 8), None);
    assert_eq!(frame_size(PixelFormat::Pal8, 8, 8), None);
}

#[test]
fn option_parsing() {
    assert_eq!(parse_video_size("64x48"), Some((64, 48)));
    assert_eq!(parse_video_size("64X48"), Some((64, 48)));
    assert_eq!(parse_video_size("0x48"), None);
    assert_eq!(parse_video_size("64"), None);

    assert_eq!(parse_framerate("25"), Some(Rational::new(25, 1)));
    assert_eq!(
        parse_framerate("30000/1001"),
        Some(Rational::new(30000, 1001))
    );
    assert_eq!(parse_framerate("29.97"), Some(Rational::new(2997, 100)));
    assert_eq!(parse_framerate("0"), None);
    assert_eq!(parse_framerate("25/0"), None);
    assert_eq!(parse_framerate("banana"), None);
}

#[test]
fn rejects_invalid_framerate_inputs() {
    let invalid = [
        // Zero frame rate (num <= 0).
        "0",
        "+0",
        "00",
        "0/1",
        "0/25",
        "0.0",
        "0.00",
        // Zero denominator (den <= 0).
        "1/0",
        "25/0",
        "30000/0",
        "-1/0",
        // Negative rates (num < 0 or den < 0).
        "-1",
        "-25",
        "-30000/1001",
        "-1/25",
        "1/-25",
        "-25/-1",
        "-29.97",
        // Malformed strings and overflowing values.
        "",
        "   ",
        "banana",
        "abc/def",
        "1/2/3",
        "25/",
        "/25",
        "25.",
        ".5",
        "1.2.3",
        "25fps",
        "1e5",
        "25,5",
        "++25",
        "99999999999999999999",
        "9999999999/1",
        "1.99999999999999999",
    ];

    let mut demuxer = raw_demuxer(&yuv420p_options());
    for input in invalid {
        assert_eq!(parse_framerate(input), None, "input: {input:?}");
        for key in ["framerate", "r"] {
            assert_eq!(
                demuxer.set_option(key, input).err(),
                Some(Error::InvalidArgument),
                "option {key} with input {input:?}"
            );
        }
    }

    // Rejected options must leave the previously configured framerate intact.
    let (mut io, _) = buffered(vec![0u8; 384]);
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams[0].time_base, Rational::new(1, 25));
}

#[test]
fn header_uses_configured_parameters() {
    let (mut io, _) = buffered(vec![0u8; 768]);
    let mut demuxer = raw_demuxer(&yuv420p_options());
    let header = demuxer.read_header(&mut io).unwrap();

    let stream = &header.streams[0];
    assert_eq!(stream.codec_params.codec_id, CodecId::Rawvideo);
    assert_eq!(stream.codec_params.media_type, MediaType::Video);
    assert_eq!(stream.codec_params.width, 16);
    assert_eq!(stream.codec_params.height, 16);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Yuv420p);
    assert_eq!(stream.time_base, Rational::new(1, 25));
    // FFmpeg: bit_rate = packet_size * 8 / time_base.
    assert_eq!(stream.codec_params.bit_rate, 384 * 8 * 25);
    // Two complete frames in 768 bytes.
    assert_eq!(stream.nb_frames, 2);
    assert_eq!(header.duration, 80_000);
}

#[test]
fn header_requires_video_size() {
    let (mut io, _) = buffered(vec![0u8; 384]);
    let mut demuxer = raw_demuxer(&[("pixel_format", "yuv420p")]);
    assert_eq!(
        demuxer.read_header(&mut io).err(),
        Some(Error::InvalidArgument)
    );
}

#[test]
fn rejects_unknown_options_and_formats() {
    let mut demuxer = RawVideoDemuxer::new();
    assert_eq!(
        demuxer.set_option("no_such_option", "1").err(),
        Some(Error::InvalidArgument)
    );
    assert_eq!(
        demuxer.set_option("pixel_format", "banana").err(),
        Some(Error::InvalidArgument)
    );
    assert_eq!(
        demuxer.set_option("video_size", "0x0").err(),
        Some(Error::InvalidArgument)
    );
    assert_eq!(
        demuxer.set_option("framerate", "0/1").err(),
        Some(Error::InvalidArgument)
    );

    // Options are aliases of the FFmpeg AVOption names.
    demuxer.set_option("pix_fmt", "yuv422p").unwrap();
    demuxer.set_option("s", "8x4").unwrap();
    demuxer.set_option("r", "30000/1001").unwrap();
}

#[test]
fn demux_packetizes_by_frame_size() {
    // Two whole frames plus a truncated third one.
    let data = test_frames(384, 2);
    let mut input = data.clone();
    input.extend_from_slice(&[0xAB; 100]);

    let (mut io, _) = buffered(input);
    let mut demuxer = raw_demuxer(&yuv420p_options());
    demuxer.read_header(&mut io).unwrap();

    let mut packets = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        packets.push(packet);
    }

    let sizes: Vec<usize> = packets.iter().map(|p| p.data.size()).collect();
    assert_eq!(sizes, vec![384, 384, 100]);
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert_eq!(pts, vec![0, 1, 2]);
    let pos: Vec<i64> = packets.iter().map(|p| p.pos).collect();
    assert_eq!(pos, vec![0, 384, 768]);
    assert_eq!(packets[0].data.data(), &data[..384]);
    assert_eq!(packets[1].data.data(), &data[384..]);
    assert_eq!(demuxer.read_packet(&mut io).err(), Some(Error::Eof));
}

#[test]
fn demux_decode_reconstructs_exact_frames() {
    let layouts = plane_layouts(PixelFormat::Yuv420p, 16, 16).unwrap();
    let data = test_frames(384, 3);
    let (mut io, _) = buffered(data.clone());
    let mut demuxer = raw_demuxer(&yuv420p_options());
    demuxer.read_header(&mut io).unwrap();

    let mut decoded = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        // Rawvideo "decode": split the packet into its planes; the bytes of
        // the planes in order are the original frame.
        let planes = frame_planes(packet.data.data(), &layouts).unwrap();
        assert_eq!(planes.len(), 3);
        for plane in planes {
            decoded.extend_from_slice(plane.buffer.data());
        }
    }
    assert_eq!(decoded, data);
}

#[test]
fn seek_to_frame() {
    let data = test_frames(384, 4);
    let (mut io, _) = buffered(data.clone());
    let mut demuxer = raw_demuxer(&yuv420p_options());
    demuxer.read_header(&mut io).unwrap();

    demuxer.seek(&mut io, 0, 2, SeekFlags::BACKWARD).unwrap();
    let packet = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(packet.pts, 2);
    assert_eq!(packet.data.data(), &data[768..1152]);

    // Byte seeks pass the offset through unchanged.
    demuxer.seek(&mut io, 0, 384, SeekFlags::BYTE).unwrap();
    assert_eq!(
        demuxer.read_packet(&mut io).unwrap().data.data(),
        &data[384..768]
    );
}

#[test]
fn mux_writes_payloads_verbatim() {
    let payloads = test_frames(384, 3);
    let (mut io, shared) = buffered(Vec::new());
    let mut muxer = RawVideoMuxer::new();
    muxer
        .write_header(&mut io, &[video_stream(CodecId::Rawvideo)])
        .unwrap();
    for chunk in payloads.chunks(384) {
        muxer
            .write_packet(&mut io, &Packet::from_slice(chunk))
            .unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();

    assert_eq!(*shared.lock().unwrap(), payloads);
}

#[test]
fn demux_then_mux_is_byte_identical() {
    let input = test_frames(384, 5);
    let (mut in_io, _) = buffered(input.clone());
    let mut demuxer = raw_demuxer(&yuv420p_options());
    demuxer.read_header(&mut in_io).unwrap();

    let (mut out_io, out_shared) = buffered(Vec::new());
    let mut muxer = RawVideoMuxer::new();
    muxer
        .write_header(&mut out_io, &[video_stream(CodecId::Rawvideo)])
        .unwrap();
    while let Ok(packet) = demuxer.read_packet(&mut in_io) {
        muxer.write_packet(&mut out_io, &packet).unwrap();
    }
    muxer.write_trailer(&mut out_io).unwrap();
    out_io.flush().unwrap();

    assert_eq!(*out_shared.lock().unwrap(), input);
}

#[test]
fn muxer_validates_streams() {
    let (mut io, _) = buffered(Vec::new());
    let mut muxer = RawVideoMuxer::new();

    assert_eq!(
        muxer.write_header(&mut io, &[]).err(),
        Some(Error::StreamNotFound)
    );

    let audio = Stream::new(0, CodecParameters::new(CodecId::PcmS16le, MediaType::Audio));
    assert_eq!(
        muxer.write_header(&mut io, &[audio]).err(),
        Some(Error::InvalidArgument)
    );

    // Any video codec is accepted, like FFmpeg's rawvideo muxer with -c copy.
    muxer
        .write_header(&mut io, &[video_stream(CodecId::H264)])
        .unwrap();
}
