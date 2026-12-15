//! Integration tests for the PNM demuxer and muxer.
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::{Demuxer, ProbeData, SeekFlags, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::DemuxerFactory as _;
use oxmpeg_format_pnm::{PnmDemuxer, PnmDemuxerFactory, PnmMuxer};

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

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

fn demux_all(mut data: Vec<u8>) -> (Stream, Vec<Vec<u8>>) {
    let (mut io, _) = buffered(std::mem::take(&mut data));
    let mut demuxer = PnmDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    let stream = header.streams[0].clone();
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet(&mut io) {
            Ok(packet) => {
                assert_eq!(packet.pts, packets.len() as i64);
                assert_eq!(packet.duration, 1);
                packets.push(packet.data.data().to_vec());
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    (stream, packets)
}

fn demux_err(data: &[u8]) -> Error {
    let (mut io, _) = buffered(data.to_vec());
    let mut demuxer = PnmDemuxer::new();
    match demuxer.read_header(&mut io) {
        Ok(_) => match demuxer.read_packet(&mut io) {
            Ok(_) => panic!("expected error"),
            Err(e) => e,
        },
        Err(e) => e,
    }
}

#[test]
fn p6_binary_rgb24_exact() {
    let mut data = b"P6\n3 2\n255\n".to_vec();
    data.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.codec_id, CodecId::Ppm);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb24);
    assert_eq!(
        (stream.codec_params.width, stream.codec_params.height),
        (3, 2)
    );
    assert_eq!(
        packets,
        vec![vec![
            255, 0, 0, 0, 255, 0, 0, 0, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9
        ]]
    );
}

#[test]
fn p3_ascii_with_comment() {
    let data = b"P3\n# a comment\n2 1\n255\n255 0 0 0 255 0\n".to_vec();
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb24);
    assert_eq!(packets, vec![vec![255, 0, 0, 0, 255, 0]]);
}

#[test]
fn p2_ascii_scales_with_exact_division() {
    // ASCII path in pnmdec.c: (255*v + maxval/2) / maxval. 50/100 -> 128.
    let data = b"P2\n4 1\n100\n0 25 50 100\n".to_vec();
    let (_, packets) = demux_all(data);
    assert_eq!(packets, vec![vec![0, 64, 128, 255]]);
}

#[test]
fn p5_binary_scales_with_fixed_point_upgrade() {
    // Binary upgrade path in pnmdec.c differs by one ulp here: 50/100 -> 127.
    let mut data = b"P5\n4 1\n100\n".to_vec();
    data.extend_from_slice(&[0, 25, 50, 100]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.codec_id, CodecId::Pgm);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray8);
    assert_eq!(packets, vec![vec![0, 64, 127, 255]]);
}

#[test]
fn p5_sixteen_bit_big_endian_to_le() {
    let mut data = b"P5\n3 1\n65535\n".to_vec();
    data.extend_from_slice(&[0x12, 0x34, 0x00, 0xFF, 0xFF, 0x00]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray16le);
    assert_eq!(packets, vec![vec![0x34, 0x12, 0xFF, 0x00, 0x00, 0xFF]]);
}

#[test]
fn p2_ascii_sixteen_bit_scaling() {
    let data = b"P2\n3 1\n1000\n0 500 1000\n".to_vec();
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray16le);
    assert_eq!(packets, vec![vec![0, 0, 0x00, 0x80, 0xFF, 0xFF]]);
}

#[test]
fn p6_binary_maxval_1000_scales_to_rgb48le() {
    let mut data = b"P6\n1 1\n1000\n".to_vec();
    data.extend_from_slice(&[0x03, 0xE8, 0x01, 0xF4, 0x00, 0x00]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb48le);
    // 1000 -> 65535, 500 -> 32768, 0 -> 0, little-endian.
    assert_eq!(packets, vec![vec![0xFF, 0xFF, 0x00, 0x80, 0x00, 0x00]]);
}

#[test]
fn p4_packed_mono_odd_width() {
    let mut data = b"P4\n9 2\n".to_vec();
    data.extend_from_slice(&[0b1010_0000, 0b1000_0000, 0b0101_0000, 0b0000_0000]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.codec_id, CodecId::Pbm);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::MonoWhite);
    assert_eq!(packets[0].len(), 4);
    assert_eq!(
        packets[0],
        vec![0b1010_0000, 0b1000_0000, 0b0101_0000, 0b0000_0000]
    );
}

#[test]
fn p1_ascii_bits_pack_msb_first() {
    let data = b"P1\n9 2\n1 0 1 0 1 0 1 0 1\n0 0 0 0 1 1 1 1 0\n".to_vec();
    let (_, packets) = demux_all(data);
    assert_eq!(
        packets,
        vec![vec![0b1010_1010, 0b1000_0000, 0b0000_1111, 0b0000_0000]]
    );
}

#[test]
fn pam_depth4_rgba() {
    let mut data =
        b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
    data.extend_from_slice(&[255, 0, 0, 128, 0, 255, 0, 64]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.codec_id, CodecId::Pam);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgba);
    assert_eq!(packets, vec![vec![255, 0, 0, 128, 0, 255, 0, 64]]);
}

#[test]
fn pam_depth2_ya8_and_depth1_mono() {
    let mut ya =
        b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n".to_vec();
    ya.extend_from_slice(&[10, 255, 20, 128]);
    let (stream, packets) = demux_all(ya);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Ya8);
    assert_eq!(packets, vec![vec![10, 255, 20, 128]]);

    let mut mono =
        b"P7\nWIDTH 5\nHEIGHT 1\nDEPTH 1\nMAXVAL 1\nTUPLTYPE BLACKANDWHITE\nENDHDR\n".to_vec();
    mono.extend_from_slice(&[0, 1, 1, 0, 1]);
    let (stream, packets) = demux_all(mono);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::MonoBlack);
    assert_eq!(packets, vec![vec![0b0110_1000]]);
}

#[test]
fn pam_depth3_sixteen_bit() {
    let mut data = b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 3\nMAXVAL 65535\nTUPLTYPE RGB\nENDHDR\n".to_vec();
    data.extend_from_slice(&[0xFF, 0xFF, 0x80, 0x00, 0x00, 0x00]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb48le);
    assert_eq!(packets, vec![vec![0xFF, 0xFF, 0x00, 0x80, 0x00, 0x00]]);
}

#[test]
fn pam_requires_all_fields_and_tuple_type() {
    assert_eq!(
        demux_err(b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nENDHDR\n\x00"),
        Error::InvalidData
    );
    assert_eq!(
        demux_err(b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 9\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n\x00"),
        Error::InvalidData
    );
    assert_eq!(demux_err(b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nTUPLTYPE GRAYSCALE\nBOGUS 1\nENDHDR\n\x00"), Error::InvalidData);
}

#[test]
fn invalid_maxval_falls_back_to_255() {
    // ff_pnm_decode_header() uses 255 for an out-of-range maxval.
    let mut data = b"P5\n2 1\n0\n".to_vec();
    data.extend_from_slice(&[7, 9]);
    let (stream, packets) = demux_all(data);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray8);
    assert_eq!(packets, vec![vec![7, 9]]);
}

#[test]
fn ascii_value_above_maxval_is_invalid() {
    assert_eq!(demux_err(b"P2\n1 1\n10\n11\n"), Error::InvalidData);
}

#[test]
fn oversized_dimensions_are_invalid() {
    assert_eq!(demux_err(b"P6\n1000000 1000000\n255\n"), Error::InvalidData);
    assert_eq!(
        demux_err(b"P7\nWIDTH 1000000\nHEIGHT 2\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n"),
        Error::InvalidData
    );
}

#[test]
fn truncated_and_bad_magic_are_invalid() {
    assert_eq!(demux_err(b"P6\n2 2\n255\n\x01\x02"), Error::InvalidData);
    assert_eq!(demux_err(b"P9\n1 1\n255\n\x00"), Error::InvalidData);
    assert_eq!(demux_err(b""), Error::InvalidData);
}

#[test]
fn concatenated_images_yield_consecutive_packets() {
    let mut data = b"P6\n1 1\n255\n\x01\x02\x03".to_vec();
    data.extend_from_slice(b"P6\n1 1\n255\n\x04\x05\x06");
    let (_, packets) = demux_all(data);
    assert_eq!(packets, vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn framerate_option_sets_time_base() {
    let (mut io, _) = buffered(b"P6\n1 1\n255\n\x01\x02\x03".to_vec());
    let mut demuxer = PnmDemuxer::new();
    demuxer.set_option("framerate", "30/1").unwrap();
    assert!(demuxer.set_option("bogus", "1").is_err());
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(
        header.streams[0].time_base,
        oxmpeg_core::rational::Rational::new(1, 30)
    );
}

#[test]
fn seek_frame_and_byte() {
    let mut data = b"P6\n1 1\n255\n\x01\x02\x03".to_vec();
    data.extend_from_slice(b"P6\n1 1\n255\n\x04\x05\x06");
    let (mut io, _) = buffered(data);
    let mut demuxer = PnmDemuxer::new();
    demuxer.read_header(&mut io).unwrap();
    demuxer.seek(&mut io, 0, 1, SeekFlags::empty()).unwrap();
    let pkt = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(pkt.pts, 1);
    assert_eq!(pkt.data.data(), &[4, 5, 6]);
    demuxer.seek(&mut io, 0, 0, SeekFlags::BACKWARD).unwrap();
    let pkt = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(pkt.data.data(), &[1, 2, 3]);
}

fn mux(
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    payload: &[u8],
    extradata: &[u8],
) -> Vec<u8> {
    let mut params = CodecParameters::new(CodecId::Ppm, MediaType::Video);
    params.width = width;
    params.height = height;
    params.pixel_format = pixel_format;
    params.extradata = extradata.to_vec();
    let stream = Stream::new(0, params);
    let (mut io, shared) = buffered(Vec::new());
    let mut muxer = PnmMuxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut packet = Packet::from_slice(payload);
    packet.stream_index = 0;
    muxer.write_packet(&mut io, &packet).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

#[test]
fn mux_rgb24_writes_p6_like_pnmenc() {
    let out = mux(PixelFormat::Rgb24, 2, 1, &[255, 0, 0, 0, 255, 0], &[]);
    assert_eq!(out, b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00");
}

#[test]
fn mux_bgr24_swaps_to_rgb() {
    let out = mux(PixelFormat::Bgr24, 1, 1, &[1, 2, 3], &[]);
    assert_eq!(out, b"P6\n1 1\n255\n\x03\x02\x01");
}

#[test]
fn mux_gray16le_swaps_to_big_endian_p5() {
    let out = mux(PixelFormat::Gray16le, 2, 1, &[0x34, 0x12, 0xFF, 0x00], &[]);
    assert_eq!(out, b"P5\n2 1\n65535\n\x12\x34\x00\xff");
}

#[test]
fn mux_monowhite_writes_p4_without_maxval() {
    let out = mux(
        PixelFormat::MonoWhite,
        9,
        1,
        &[0b1010_0000, 0b1000_0000],
        &[],
    );
    assert_eq!(out, b"P4\n9 1\n\xa0\x80");
}

#[test]
fn mux_rgba_writes_pam_header_like_pamenc() {
    let out = mux(PixelFormat::Rgba, 1, 1, &[255, 0, 0, 128], &[]);
    assert_eq!(
        out,
        b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n\xff\x00\x00\x80"
    );
}

#[test]
fn mux_rejects_wrong_packet_size_and_unknown_format() {
    let mut params = CodecParameters::new(CodecId::Ppm, MediaType::Video);
    params.width = 2;
    params.height = 1;
    params.pixel_format = PixelFormat::Rgb24;
    let stream = Stream::new(0, params);
    let (mut io, _) = buffered(Vec::new());
    let mut muxer = PnmMuxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    assert_eq!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(&[1, 2, 3]))
            .unwrap_err(),
        Error::InvalidData
    );

    let mut params = CodecParameters::new(CodecId::Ppm, MediaType::Video);
    params.width = 2;
    params.height = 1;
    params.pixel_format = PixelFormat::Yuv420p;
    let stream = Stream::new(0, params);
    let (mut io, _) = buffered(Vec::new());
    let mut muxer = PnmMuxer::new();
    assert!(muxer.write_header(&mut io, &[stream]).is_err());
}

#[test]
fn probe_scores_pnm_magic() {
    let factory = PnmDemuxerFactory;
    let hit = ProbeData {
        filename: "x.ppm",
        buf: b"P6\n2 1\n255\n",
    };
    assert_eq!(factory.probe(&hit), oxmpeg_format::demuxer::PROBE_SCORE_MAX);
    let miss = ProbeData {
        filename: "x.bin",
        buf: b"BMxxxx",
    };
    assert_eq!(factory.probe(&miss), 0);
}

#[test]
fn mux_demux_round_trip_rgba_pam() {
    let pixels = [9u8, 8, 7, 6, 5, 4, 3, 2];
    let file = mux(PixelFormat::Rgba, 2, 1, &pixels, &[]);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgba);
    assert_eq!(packets, vec![pixels.to_vec()]);
}
