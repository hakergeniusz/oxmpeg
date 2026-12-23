//! End-to-end tests for the png demuxer/muxer via InputContext and the
//! muxer factory. The fixture is a 3x2 RGB8 PNG (filter 0 rows), generated
//! with Python zlib and embedded verbatim.

use oxmpeg_format_png as _;
// Link the APNG decoder's inventory registration into this test binary.
use oxmpeg_codec_png as _;
use std::path::PathBuf;

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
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

// ---------------------------------------------------------------------------
// APNG
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xffff_ffff
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_data = kind.to_vec();
    crc_data.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_data).to_be_bytes());
}

/// zlib stream with one stored deflate block (no compressor needed here).
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01, 0x01];
    let n = raw.len() as u16;
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&(!n).to_le_bytes());
    out.extend_from_slice(raw);
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in raw {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

fn fctl(seq: u32, w: u32, h: u32, x: u32, y: u32, dispose: u8, blend: u8) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&seq.to_be_bytes());
    data.extend_from_slice(&w.to_be_bytes());
    data.extend_from_slice(&h.to_be_bytes());
    data.extend_from_slice(&x.to_be_bytes());
    data.extend_from_slice(&y.to_be_bytes());
    data.extend_from_slice(&1u16.to_be_bytes()); // delay numerator
    data.extend_from_slice(&10u16.to_be_bytes()); // delay denominator
    data.push(dispose);
    data.push(blend);
    data
}

/// 2x2 RGBA canvas, two frames: a full-canvas frame, then a 1x1 frame at
/// (1, 1) with dispose BACKGROUND and blend OVER.
fn apng_fixture() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]);
    chunk(&mut out, b"fcTL", &fctl(0, 2, 2, 0, 0, 0, 0));
    let first = [
        0u8, 1, 2, 3, 255, 4, 5, 6, 255, // row 0
        0, 7, 8, 9, 255, 10, 11, 12, 255, // row 1
    ];
    chunk(&mut out, b"IDAT", &zlib_stored(&first));
    chunk(&mut out, b"fcTL", &fctl(1, 1, 1, 1, 1, 1, 1));
    let mut fdat = Vec::new();
    fdat.extend_from_slice(&2u32.to_be_bytes());
    fdat.extend_from_slice(&zlib_stored(&[0, 50, 60, 70, 80]));
    chunk(&mut out, b"fdAT", &fdat);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn apng_demuxes_one_packet_per_frame() {
    let path = temp_png("anim.png");
    std::fs::write(&path, apng_fixture()).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "png");
    assert_eq!(input.streams.len(), 1);
    let stream = &input.streams[0];
    let params = &stream.codec_params;
    assert_eq!(params.codec_id, CodecId::Apng);
    assert_eq!(params.media_type, MediaType::Video);
    assert_eq!((params.width, params.height), (2, 2));
    assert_eq!(params.pixel_format, PixelFormat::Rgba);
    assert_eq!(stream.time_base, Rational::new(1, 100000));
    // Extradata is everything before the first fcTL: IHDR + acTL.
    assert_eq!(&params.extradata[4..8], b"IHDR");
    assert!(params.extradata.windows(4).any(|w| w == b"acTL"));
    assert!(!params.extradata.windows(4).any(|w| w == b"fcTL"));

    let first = input.read_packet().unwrap();
    assert_eq!((first.pts, first.duration), (0, 10000));
    assert_eq!(&first.data.data()[4..8], b"fcTL");
    assert!(first.data.data().windows(4).any(|w| w == b"IDAT"));
    assert!(first.flags.contains(PacketFlags::KEY));

    let second = input.read_packet().unwrap();
    assert_eq!((second.pts, second.duration), (10000, 10000));
    assert_eq!(&second.data.data()[4..8], b"fcTL");
    assert!(second.data.data().windows(4).any(|w| w == b"fdAT"));
    // A partial frame can never be a key frame.
    assert!(!second.flags.contains(PacketFlags::KEY));

    assert!(matches!(input.read_packet(), Err(Error::Eof)));
}

#[test]
fn actl_without_fctl_stays_a_still_image() {
    let mut data = FIXTURE_3X2_RGB8[..33].to_vec(); // signature + IHDR
    chunk(&mut data, b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
    data.extend_from_slice(&FIXTURE_3X2_RGB8[33..]);
    let path = temp_png("actl_only.png");
    std::fs::write(&path, data).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.streams[0].codec_params.codec_id, CodecId::Png);
    assert!(input.read_packet().is_ok());
    assert!(matches!(input.read_packet(), Err(Error::Eof)));
}

// ---------------------------------------------------------------------------
// APNG end to end: demux + decode
// ---------------------------------------------------------------------------

/// 5x4 RGBA APNG with three frames, built by `mk_fixture.py`:
/// 0. full canvas, BLEND_OP_SOURCE, DISPOSE_OP_NONE;
/// 1. 2x2 at (1, 1), BLEND_OP_OVER with alpha 128, DISPOSE_OP_BACKGROUND;
/// 2. 1x2 at (3, 1), BLEND_OP_OVER opaque, DISPOSE_OP_PREVIOUS.
const APNG_MIXED3: &[u8] = include_bytes!("data/mixed3.png");

/// FFmpeg's own decode of the same file:
/// `ffmpeg -i mixed3.png -pix_fmt rgba -f rawvideo -`.
const APNG_MIXED3_FFMPEG_RGBA: &[u8] = &[
    // Frame 0
    0, 0, 0, 255, 40, 0, 20, 255, 80, 0, 40, 255, 120, 0, 60, 255, 160, 0, 80, 255, 0, 60, 7, 255,
    40, 60, 27, 255, 80, 60, 47, 255, 120, 60, 67, 255, 160, 60, 87, 255, 0, 120, 14, 255, 40, 120,
    34, 255, 80, 120, 54, 255, 120, 120, 74, 255, 160, 120, 94, 255, 0, 180, 21, 255, 40, 180, 41,
    255, 80, 180, 61, 255, 120, 180, 81, 255, 160, 180, 101, 255,
    // Frame 1: the 2x2 OVER rectangle at (1, 1) is alpha-blended in.
    0, 0, 0, 255, 40, 0, 20, 255, 80, 0, 40, 255, 120, 0, 60, 255, 160, 0, 80, 255, 0, 60, 7, 255,
    35, 130, 34, 255, 55, 130, 43, 255, 120, 60, 67, 255, 160, 60, 87, 255, 0, 120, 14, 255, 35,
    160, 37, 255, 55, 160, 47, 255, 120, 120, 74, 255, 160, 120, 94, 255, 0, 180, 21, 255, 40, 180,
    41, 255, 80, 180, 61, 255, 120, 180, 81, 255, 160, 180, 101, 255,
    // Frame 2: the (1, 1) 2x2 rectangle was disposed to background, and the
    // opaque 1x2 frame sits at (3, 1).
    0, 0, 0, 255, 40, 0, 20, 255, 80, 0, 40, 255, 120, 0, 60, 255, 160, 0, 80, 255, 0, 60, 7, 255,
    0, 0, 0, 0, 0, 0, 0, 0, 90, 10, 220, 255, 160, 60, 87, 255, 0, 120, 14, 255, 0, 0, 0, 0, 0, 0,
    0, 0, 5, 5, 5, 255, 160, 120, 94, 255, 0, 180, 21, 255, 40, 180, 41, 255, 80, 180, 61, 255,
    120, 180, 81, 255, 160, 180, 101, 255,
];

#[test]
fn apng_decode_matches_ffmpeg() {
    let path = temp_png("mixed3.png");
    std::fs::write(&path, APNG_MIXED3).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = input.streams[0].codec_params.clone();
    assert_eq!(params.codec_id, CodecId::Apng);
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    let mut frames = Vec::new();
    let mut durations = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                durations.push(pkt.duration);
                decoder.send_packet(Some(&pkt)).unwrap();
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux failed: {e}"),
        }
        while let Ok(frame) = decoder.receive_frame() {
            frames.push(frame);
        }
    }
    decoder.send_packet(None).unwrap();
    while let Ok(frame) = decoder.receive_frame() {
        frames.push(frame);
    }

    // delay 1/10 s per frame in the 1/100000 demuxer time base.
    assert_eq!(durations, [10000, 10000, 10000]);
    assert_eq!(frames.len(), 3);
    let mut got = Vec::new();
    for frame in &frames {
        let video = frame.video().unwrap();
        assert_eq!(video.format, PixelFormat::Rgba);
        assert_eq!((video.width, video.height), (5, 4));
        let plane = &video.planes[0];
        for row in 0..4 {
            let start = plane.offset + row * plane.linesize;
            got.extend_from_slice(&plane.buffer.data()[start..start + 5 * 4]);
        }
    }
    assert_eq!(got.as_slice(), APNG_MIXED3_FFMPEG_RGBA);
}

// ---------------------------------------------------------------------------
// EXIF / text metadata
// ---------------------------------------------------------------------------

/// Minimal TIFF: little-endian header and an empty IFD0. The eXIf payload
/// is the Exif profile itself (no "Exif\0\0" prefix).
fn exif_payload() -> Vec<u8> {
    vec![b'I', b'I', 42, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

fn insert_after_ihdr(png: &[u8], kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    // 8-byte signature + 25-byte IHDR chunk.
    let mut out = png[..33].to_vec();
    chunk(&mut out, kind, data);
    out.extend_from_slice(&png[33..]);
    out
}

fn insert_before_idat(png: &[u8], kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let at = png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut out = png[..at].to_vec();
    chunk(&mut out, kind, data);
    out.extend_from_slice(&png[at..]);
    out
}

fn mux_one_png(path: &str, packet: &Packet) {
    let factory = find_muxer_by_name("png").unwrap();
    let mut io = BufferedIo::new(Box::new(FileIo::create(path).unwrap()));
    let mut muxer = factory.create().unwrap();
    let params = CodecParameters::new(CodecId::Png, MediaType::Video);
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    muxer.write_packet(&mut io, packet).unwrap();
    muxer.write_trailer(&mut io).unwrap();
}

#[test]
fn exif_and_text_survive_demux_and_mux() {
    let exif = exif_payload();
    let with_meta = insert_before_idat(
        &insert_after_ihdr(FIXTURE_3X2_RGB8, b"eXIf", &exif),
        b"tEXt",
        b"Comment\0from tEXt",
    );
    let path = temp_png("exif-input.png");
    std::fs::write(&path, &with_meta).unwrap();
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();

    // tEXt lands in header metadata; the raw eXIf bytes ride on the packet
    // as Exif side data (the workspace's raw-bytes metadata channel).
    assert_eq!(input.metadata.get("Comment"), Some("from tEXt"));
    let pkt = input.read_packet().unwrap();
    let sd = pkt
        .side_data
        .iter()
        .find(|sd| sd.data_type == PacketSideDataType::Exif)
        .expect("Exif side data on the packet");
    assert_eq!(sd.data, exif);

    // Muxing the demuxed packet keeps the file byte-identical: the eXIf
    // chunk (and its payload) is already in the packet bytes.
    let out_path = temp_png("exif-output.png");
    mux_one_png(out_path.to_str().unwrap(), &pkt);
    let written = std::fs::read(&out_path).unwrap();
    assert_eq!(written, with_meta);
    let exif_chunk = &written[33..33 + 12 + exif.len()];
    assert_eq!(&exif_chunk[4..8], b"eXIf");
    assert_eq!(&exif_chunk[8..8 + exif.len()], exif.as_slice());
}

#[test]
fn muxer_writes_exif_side_data_when_chunk_missing() {
    let exif = exif_payload();
    let mut pkt = Packet::from_slice(FIXTURE_3X2_RGB8);
    pkt.side_data.push(PacketSideData {
        data_type: PacketSideDataType::Exif,
        data: exif.clone(),
    });
    let out_path = temp_png("exif-injected.png");
    mux_one_png(out_path.to_str().unwrap(), &pkt);
    let written = std::fs::read(&out_path).unwrap();

    // eXIf was spliced right after IHDR, payload verbatim, rest untouched.
    assert_eq!(&written[..33], &FIXTURE_3X2_RGB8[..33]);
    assert_eq!(&written[37..41], b"eXIf");
    assert_eq!(&written[41..41 + exif.len()], exif.as_slice());
    assert_eq!(&written[33 + 12 + exif.len()..], &FIXTURE_3X2_RGB8[33..]);
}
