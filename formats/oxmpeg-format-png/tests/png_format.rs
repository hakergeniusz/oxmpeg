//! End-to-end tests for the png demuxer/muxer via InputContext and the
//! muxer factory. The fixture is a 3x2 RGB8 PNG (filter 0 rows), generated
//! with Python zlib and embedded verbatim.

use oxmpeg_format_png as _;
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

const FIXTURE_3X2_RGB8: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2, 0,
    0, 0, 18, 22, 241, 77, 0, 0, 0, 23, 73, 68, 65, 84, 120, 218, 99, 248, 207, 192, 192, 0, 193,
    140, 76, 204, 44, 172, 108, 236, 28, 156, 0, 45, 140, 3, 43, 111, 54, 70, 107, 0, 0, 0, 0, 73,
    69, 78, 68, 174, 66, 96, 130,
];

fn temp_png(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-format-png-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn probe_and_header_describe_the_image() {
    assert!(find_demuxer_by_name("png").is_some());
    let path = temp_png("probe.png");
    std::fs::write(&path, FIXTURE_3X2_RGB8).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "png");
    assert_eq!(input.streams.len(), 1);
    let params = &input.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::Png);
    assert_eq!(params.media_type, MediaType::Video);
    assert_eq!((params.width, params.height), (3, 2));
    assert_eq!(params.pixel_format, PixelFormat::Rgb24);

    let pkt = input.read_packet().unwrap();
    assert_eq!(pkt.data.data(), FIXTURE_3X2_RGB8);
    assert!(matches!(input.read_packet(), Err(Error::Eof)));
}

#[test]
fn muxer_writes_packet_verbatim_once() {
    let factory = guess_muxer_by_extension("png").expect("png muxer by extension");
    assert_eq!(factory.descriptor().name, "png");
    assert_eq!(factory.descriptor().video_codec, CodecId::Png);
    assert!(find_muxer_by_name("png").is_some());

    let path = temp_png("muxed.png");
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = factory.create().unwrap();
    let params = CodecParameters::new(CodecId::Png, MediaType::Video);
    let stream = Stream::new(0, params);
    muxer.write_header(&mut io, &[stream]).unwrap();
    muxer
        .write_packet(&mut io, &Packet::from_slice(FIXTURE_3X2_RGB8))
        .unwrap();
    // A second packet would corrupt a still-image file: clean error.
    assert!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(FIXTURE_3X2_RGB8))
            .is_err()
    );
    muxer.write_trailer(&mut io).unwrap();
    drop(io);
    let written = std::fs::read(&path).unwrap();
    assert_eq!(written.as_slice(), FIXTURE_3X2_RGB8);
}

#[test]
fn muxer_rejects_non_png_codec_stream() {
    let factory = find_muxer_by_name("png").unwrap();
    let mut muxer = factory.create().unwrap();
    let mut io = BufferedIo::new(Box::new(
        FileIo::create(temp_png("reject.png").to_str().unwrap()).unwrap(),
    ));
    let params = CodecParameters::new(CodecId::H264, MediaType::Video);
    let stream = Stream::new(0, params);
    assert!(muxer.write_header(&mut io, &[stream]).is_err());
}

#[test]
fn muxer_rejects_extra_streams() {
    let factory = find_muxer_by_name("png").unwrap();
    let mut muxer = factory.create().unwrap();
    let mut io = BufferedIo::new(Box::new(
        FileIo::create(temp_png("multi.png").to_str().unwrap()).unwrap(),
    ));
    let png = Stream::new(0, CodecParameters::new(CodecId::Png, MediaType::Video));
    let audio = Stream::new(1, CodecParameters::new(CodecId::PcmS16le, MediaType::Audio));
    assert!(muxer.write_header(&mut io, &[png, audio]).is_err());
}

#[test]
fn muxer_rejects_foreign_packet_and_empty_output() {
    let factory = find_muxer_by_name("png").unwrap();
    let mut io = BufferedIo::new(Box::new(
        FileIo::create(temp_png("foreign.png").to_str().unwrap()).unwrap(),
    ));
    // Finalizing without an image must not report success.
    let mut empty = factory.create().unwrap();
    assert!(empty.write_trailer(&mut io).is_err());

    let mut muxer = factory.create().unwrap();
    let png = Stream::new(0, CodecParameters::new(CodecId::Png, MediaType::Video));
    muxer.write_header(&mut io, &[png]).unwrap();
    let mut packet = Packet::from_slice(FIXTURE_3X2_RGB8);
    packet.stream_index = 1;
    assert!(muxer.write_packet(&mut io, &packet).is_err());
}
