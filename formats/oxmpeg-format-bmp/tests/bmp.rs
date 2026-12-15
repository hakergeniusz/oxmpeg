//! Integration tests for the BMP demuxer and muxer.
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::{Demuxer, ProbeData, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::DemuxerFactory as _;
use oxmpeg_format_bmp::{BmpDemuxer, BmpDemuxerFactory, BmpMuxer};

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
    let mut demuxer = BmpDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    let stream = header.streams[0].clone();
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet(&mut io) {
            Ok(packet) => packets.push(packet.data.data().to_vec()),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    (stream, packets)
}

fn demux_err(data: &[u8]) -> Error {
    let (mut io, _) = buffered(data.to_vec());
    let mut demuxer = BmpDemuxer::new();
    match demuxer.read_header(&mut io) {
        Ok(_) => match demuxer.read_packet(&mut io) {
            Ok(_) => panic!("expected error"),
            Err(e) => e,
        },
        Err(e) => e,
    }
}

/// Build a bottom-up BI_RGB BMP with the given top-down pixel rows
/// (already in file channel order, one row of `row_bytes` bytes each).
fn bmp_file(
    width: u32,
    height: u32,
    bit_count: u16,
    compression: u32,
    region: &[u8],
    top_rows: &[Vec<u8>],
) -> Vec<u8> {
    let row_payload = top_rows[0].len();
    let pad = (4 - (row_payload % 4)) % 4;
    let file_row = row_payload + pad;
    let image = (file_row * height as usize) as u32;
    let offset = 14 + 40 + region.len() as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(offset + image).to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&bit_count.to_le_bytes());
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&image.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(region);
    for row in top_rows.iter().rev() {
        out.extend_from_slice(row);
        out.resize(out.len() + pad, 0xEE);
    }
    out
}

#[test]
fn demux_24bpp_bottom_up_strips_padding() {
    // 5x2 bgr24: each 15-byte row is padded to 16 in the file.
    let top = vec![
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        vec![16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
    ];
    let file = bmp_file(5, 2, 24, 0, &[], &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.codec_id, CodecId::Bmp);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Bgr24);
    assert_eq!(
        (stream.codec_params.width, stream.codec_params.height),
        (5, 2)
    );
    assert_eq!(packets, vec![top.concat()]);
}

#[test]
fn demux_24bpp_top_down_negative_height() {
    let top = vec![vec![1, 2, 3, 4, 5, 6], vec![7, 8, 9, 10, 11, 12]];
    let mut file = bmp_file(2, 2, 24, 0, &[], &top);
    // bmp_file wrote bottom-up rows; swap them back to top-down order
    // (each file row is 6 payload bytes + 2 pad bytes) and flip the sign.
    let first = file[54..62].to_vec();
    let second = file[62..70].to_vec();
    file[54..62].copy_from_slice(&second);
    file[62..70].copy_from_slice(&first);
    file[22..26].copy_from_slice(&(-2i32).to_le_bytes());
    let (_, packets) = demux_all(file);
    assert_eq!(packets, vec![top.concat()]);
}

#[test]
fn demux_32bpp_bgra() {
    let top = vec![vec![1, 2, 3, 255, 5, 6, 7, 128]];
    let file = bmp_file(2, 1, 32, 0, &[], &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Bgra);
    assert_eq!(packets, vec![top.concat()]);
}

#[test]
fn demux_8bpp_palette_to_pal8_with_extradata() {
    let mut palette = vec![0u8; 1024];
    // Entry 1: B=10, G=20, R=30, reserved=99 -> stored alpha forced to FF.
    palette[4..8].copy_from_slice(&[10, 20, 30, 99]);
    let top = vec![vec![0u8, 1, 2, 3]];
    let file = bmp_file(4, 1, 8, 0, &palette, &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
    assert_eq!(packets, vec![vec![0, 1, 2, 3]]);
    let extra = &stream.codec_params.extradata;
    assert_eq!(extra.len(), 1024);
    assert_eq!(&extra[4..8], &[10, 20, 30, 0xFF]);
    assert_eq!(&extra[0..4], &[0, 0, 0, 0xFF]);
}

#[test]
fn demux_8bpp_without_palette_is_gray8() {
    let top = vec![vec![9u8, 8, 7]];
    let file = bmp_file(3, 1, 8, 0, &[], &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray8);
    assert_eq!(packets, vec![vec![9, 8, 7]]);
}

#[test]
fn demux_16bpp_bi_rgb_is_rgb555le() {
    let top = vec![vec![0x1F, 0x00, 0xE0, 0x03]];
    let file = bmp_file(2, 1, 16, 0, &[], &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb555le);
    assert_eq!(packets, vec![top.concat()]);
}

#[test]
fn demux_16bpp_bitfields_565() {
    let mut region = Vec::new();
    for mask in [0xF800u32, 0x07E0, 0x001F] {
        region.extend_from_slice(&mask.to_le_bytes());
    }
    let top = vec![vec![0x00, 0xF8, 0xE0, 0x07]];
    let file = bmp_file(2, 1, 16, 3, &region, &top);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb565le);
    assert_eq!(packets, vec![top.concat()]);
}

#[test]
fn demux_1bpp_and_4bpp_expand_to_indices() {
    let palette = vec![0u8; 8];
    // 9 pixels, bits 101100101 (row bytes 0xB2, 0x80), padded to 4.
    let file = bmp_file(9, 1, 1, 0, &palette, &[vec![0xB2, 0x80]]);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
    assert_eq!(packets, vec![vec![1, 0, 1, 1, 0, 0, 1, 0, 1]]);

    let palette16 = vec![0u8; 64];
    let file = bmp_file(3, 1, 4, 0, &palette16, &[vec![0x12, 0x30]]);
    let (_, packets) = demux_all(file);
    assert_eq!(packets, vec![vec![1, 2, 3]]);
}

#[test]
fn reject_oversized_dimensions() {
    let mut file = bmp_file(2, 1, 24, 0, &[], &[vec![0u8; 6]]);
    file[18..22].copy_from_slice(&20000u32.to_le_bytes());
    assert_eq!(demux_err(&file), Error::InvalidData);
    let mut file = bmp_file(2, 1, 24, 0, &[], &[vec![0u8; 6]]);
    file[22..26].copy_from_slice(&20000u32.to_le_bytes());
    assert_eq!(demux_err(&file), Error::InvalidData);
}

#[test]
fn reject_rle_bad_magic_and_truncated() {
    let file = bmp_file(2, 1, 8, 1, &vec![0u8; 1024], &[vec![1, 2]]);
    assert_eq!(demux_err(&file), Error::InvalidData);
    assert_eq!(demux_err(b"ZZ"), Error::InvalidData);
    let mut truncated = bmp_file(
        4,
        4,
        24,
        0,
        &[],
        &[vec![0u8; 12], vec![0u8; 12], vec![0u8; 12], vec![0u8; 12]],
    );
    truncated.truncate(60);
    assert_eq!(demux_err(&truncated), Error::InvalidData);
}

fn mux(
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    payload: &[u8],
    extradata: &[u8],
) -> Vec<u8> {
    let mut params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
    params.width = width;
    params.height = height;
    params.pixel_format = pixel_format;
    params.extradata = extradata.to_vec();
    let stream = Stream::new(0, params);
    let (mut io, shared) = buffered(Vec::new());
    let mut muxer = BmpMuxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    muxer
        .write_packet(&mut io, &Packet::from_slice(payload))
        .unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

#[test]
fn mux_bgr24_matches_bmpenc_layout() {
    let pixels: Vec<u8> = (1..=30).collect();
    let out = mux(PixelFormat::Bgr24, 5, 2, &pixels, &[]);
    assert_eq!(&out[0..2], b"BM");
    assert_eq!(
        u32::from_le_bytes(out[2..6].try_into().unwrap()),
        out.len() as u32
    );
    assert_eq!(u32::from_le_bytes(out[10..14].try_into().unwrap()), 54);
    assert_eq!(u32::from_le_bytes(out[14..18].try_into().unwrap()), 40);
    assert_eq!(u32::from_le_bytes(out[18..22].try_into().unwrap()), 5);
    assert_eq!(u32::from_le_bytes(out[22..26].try_into().unwrap()), 2);
    assert_eq!(u16::from_le_bytes(out[28..30].try_into().unwrap()), 24);
    assert_eq!(u32::from_le_bytes(out[34..38].try_into().unwrap()), 32);
    // Bottom row first, 15 payload bytes + 1 zero pad per row.
    assert_eq!(&out[54..69], &pixels[15..30]);
    assert_eq!(out[69], 0);
    assert_eq!(&out[70..85], &pixels[0..15]);
    assert_eq!(out[85], 0);
    assert_eq!(out.len(), 86);
}

#[test]
fn mux_rgb24_swaps_to_bgr() {
    let out = mux(PixelFormat::Rgb24, 1, 1, &[10, 20, 30], &[]);
    assert_eq!(&out[54..57], &[30, 20, 10]);
    assert_eq!(out[57], 0);
}

#[test]
fn mux_pal8_uses_extradata_palette() {
    let mut palette = vec![0u8; 1024];
    palette[0..4].copy_from_slice(&[1, 2, 3, 0xFF]);
    palette[4..8].copy_from_slice(&[4, 5, 6, 0xFF]);
    let out = mux(PixelFormat::Pal8, 2, 1, &[0, 1], &palette);
    assert_eq!(
        u32::from_le_bytes(out[10..14].try_into().unwrap()),
        54 + 1024
    );
    assert_eq!(u16::from_le_bytes(out[28..30].try_into().unwrap()), 8);
    assert_eq!(&out[54..58], &[1, 2, 3, 0]);
    assert_eq!(&out[58..62], &[4, 5, 6, 0]);
    assert_eq!(&out[1078..1080], &[0, 1]);
}

#[test]
fn mux_gray8_writes_systematic_palette() {
    let out = mux(PixelFormat::Gray8, 3, 1, &[9, 8, 7], &[]);
    assert_eq!(
        u32::from_le_bytes(out[10..14].try_into().unwrap()),
        54 + 1024
    );
    assert_eq!(&out[54 + 9 * 4..54 + 9 * 4 + 4], &[9, 9, 9, 0]);
    assert_eq!(&out[1078..1081], &[9, 8, 7]);
}

#[test]
fn mux_rgb565le_writes_bitfields_header() {
    let out = mux(PixelFormat::Rgb565le, 2, 1, &[0x1F, 0x00, 0xE0, 0x07], &[]);
    assert_eq!(u16::from_le_bytes(out[28..30].try_into().unwrap()), 16);
    assert_eq!(u32::from_le_bytes(out[30..34].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(out[10..14].try_into().unwrap()), 54 + 12);
    assert_eq!(u32::from_le_bytes(out[54..58].try_into().unwrap()), 0xF800);
    assert_eq!(&out[66..70], &[0x1F, 0x00, 0xE0, 0x07]);
}

#[test]
fn mux_rejects_wrong_size() {
    let mut params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
    params.width = 2;
    params.height = 2;
    params.pixel_format = PixelFormat::Bgr24;
    let (mut io, _) = buffered(Vec::new());
    let mut muxer = BmpMuxer::new();
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    assert_eq!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(&[1, 2, 3]))
            .unwrap_err(),
        Error::InvalidData
    );
}

#[test]
fn mux_demux_round_trips() {
    for (format, width, height, pixels) in [
        (
            PixelFormat::Bgr24,
            5u32,
            3u32,
            (0..45u8).collect::<Vec<u8>>(),
        ),
        (PixelFormat::Bgra, 3, 2, (0..24u8).collect()),
        (PixelFormat::Rgb555le, 4, 2, (0..16u8).collect()),
    ] {
        let file = mux(format, width, height, &pixels, &[]);
        let (stream, packets) = demux_all(file);
        assert_eq!(stream.codec_params.pixel_format, format);
        assert_eq!(packets, vec![pixels]);
    }
    // Gray8 muxes with the systematic palette, so it demuxes back as pal8
    // with those indices and palette (the same round trip FFmpeg makes).
    let gray_pixels: Vec<u8> = (0..10u8).collect();
    let file = mux(PixelFormat::Gray8, 5, 2, &gray_pixels, &[]);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
    assert_eq!(packets, vec![gray_pixels]);
    assert_eq!(&stream.codec_params.extradata[36..40], &[9, 9, 9, 0xFF]);
    // Pal8 round trip keeps the palette in extradata.
    let mut palette = vec![0u8; 1024];
    for i in 0..256u32 {
        palette[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&[
            (i * 3) as u8,
            (i * 5) as u8,
            (i * 7) as u8,
            0xFF,
        ]);
    }
    let file = mux(PixelFormat::Pal8, 3, 2, &[0, 1, 2, 3, 4, 5], &palette);
    let (stream, packets) = demux_all(file);
    assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
    assert_eq!(packets, vec![vec![0, 1, 2, 3, 4, 5]]);
    assert_eq!(&stream.codec_params.extradata[4..8], &[3, 5, 7, 0xFF]);
}

#[test]
fn probe_scores_bmp_magic() {
    let factory = BmpDemuxerFactory;
    let mut buf = b"BM".to_vec();
    buf.extend_from_slice(&[0u8; 12]);
    buf.extend_from_slice(&40u32.to_le_bytes());
    let hit = ProbeData {
        filename: "x.bmp",
        buf: &buf,
    };
    assert_eq!(factory.probe(&hit), oxmpeg_format::demuxer::PROBE_SCORE_MAX);
    let miss = ProbeData {
        filename: "x.bin",
        buf: b"P6\n",
    };
    assert_eq!(factory.probe(&miss), 0);
}
