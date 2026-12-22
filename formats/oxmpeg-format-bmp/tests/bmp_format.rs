//! End-to-end tests for the bmp demuxer/muxer via InputContext and the muxer
//! factory. The fixture is a 3x2 24-bit BMP built in code: one packet is one
//! complete BMP file, so demuxing returns the file verbatim.

use oxmpeg_format_bmp as _;
use std::path::PathBuf;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name, guess_muxer_by_extension};

/// 3x2 24-bit bottom-up BMP: pixel rows are padded from 9 to 12 bytes.
fn fixture_3x2_bgr24() -> Vec<u8> {
    let (w, h) = (3u32, 2u32);
    let row = w * 3;
    let padded = (row + 3) & !3;
    let image = padded * h;
    let off = 14 + 40;
    let mut out = Vec::new();
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(off + image).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&off.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&image.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    for y in 0..h as usize {
        for x in 0..row as usize {
            out.push((y * 40 + x) as u8);
        }
        out.extend(std::iter::repeat_n(0u8, padded as usize - row as usize));
    }
    out
}

fn temp_bmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-format-bmp-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn probe_and_header_describe_the_image() {
    assert!(find_demuxer_by_name("bmp").is_some());
    let fixture = fixture_3x2_bgr24();
    let path = temp_bmp("probe.bmp");
    std::fs::write(&path, &fixture).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "bmp");
    assert_eq!(input.streams.len(), 1);
    let params = &input.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::Bmp);
    assert_eq!(params.media_type, MediaType::Video);
    assert_eq!((params.width, params.height), (3, 2));
    assert_eq!(params.pixel_format, PixelFormat::Bgr24);
    assert_eq!(params.bits_per_coded_sample, 24);

    let pkt = input.read_packet().unwrap();
    assert_eq!(pkt.data.data(), fixture.as_slice());
    assert!(matches!(input.read_packet(), Err(Error::Eof)));
}

#[test]
fn muxer_writes_packet_verbatim_once() {
    let fixture = fixture_3x2_bgr24();
    let factory = guess_muxer_by_extension("bmp").expect("bmp muxer by extension");
    assert_eq!(factory.descriptor().name, "bmp");
    assert_eq!(factory.descriptor().video_codec, CodecId::Bmp);
    assert!(find_muxer_by_name("bmp").is_some());

    let path = temp_bmp("muxed.bmp");
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = factory.create().unwrap();
    let params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
    let stream = Stream::new(0, params);
    muxer.write_header(&mut io, &[stream]).unwrap();
    muxer
        .write_packet(&mut io, &Packet::from_slice(&fixture))
        .unwrap();
    // A second packet would corrupt a still-image file: clean error.
    assert!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(&fixture))
            .is_err()
    );
    muxer.write_trailer(&mut io).unwrap();
    drop(io);
    let written = std::fs::read(&path).unwrap();
    assert_eq!(written, fixture);
}

#[test]
fn muxer_rejects_non_bmp_codec_stream() {
    let factory = find_muxer_by_name("bmp").unwrap();
    let mut muxer = factory.create().unwrap();
    let mut io = BufferedIo::new(Box::new(
        FileIo::create(temp_bmp("reject.bmp").to_str().unwrap()).unwrap(),
    ));
    let params = CodecParameters::new(CodecId::H264, MediaType::Video);
    let stream = Stream::new(0, params);
    assert!(muxer.write_header(&mut io, &[stream]).is_err());
}
