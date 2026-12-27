//! FATE-level end-to-end test for the native HDMV PGS decoder and the
//! raw `.sup` demuxer.
//!
//! The public FATE suite has no PGS sample, so this test builds a minimal
//! deterministic `.sup` file by hand (two display sets: an epoch-start
//! object and a blank erase), demuxes it through `InputContext`, decodes
//! it through the registered native `pgssub` decoder, and checks the
//! palette-converted RGBA pixels and timestamps against values measured
//! from FFmpeg's `libavcodec/pgssubdec.c`.

mod common;

use oxmpeg_codec_pgs as _;
use oxmpeg_format_sup_demux as _;

use common::TempDir;
use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::registry;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::context::InputContext;

const END: [u8; 3] = [0x80, 0x00, 0x00];
const SEG_PALETTE: u8 = 0x14;
const SEG_OBJECT: u8 = 0x15;
const SEG_PRESENTATION: u8 = 0x16;
const SEG_WINDOW: u8 = 0x17;

/// RLE for rows [[1,1,2,0],[0,2,2,1]] (short runs, literals, one EOL).
const RLE1: [u8; 14] = [
    0x00, 0x82, 0x01, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x82, 0x02, 0x01,
];

fn seg(seg_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![seg_type];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn pcs(w: u16, h: u16, state2: u8, palette_id: u8, objects: &[(u16, u8, u16, u16)]) -> Vec<u8> {
    let mut b = w.to_be_bytes().to_vec();
    b.extend_from_slice(&h.to_be_bytes());
    b.push(0x10);
    b.extend_from_slice(&0u16.to_be_bytes());
    b.push(state2 << 6);
    b.push(0x00);
    b.push(palette_id);
    b.push(objects.len() as u8);
    for &(oid, flags, x, y) in objects {
        b.extend_from_slice(&oid.to_be_bytes());
        b.push(0);
        b.push(flags);
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
    }
    seg(SEG_PRESENTATION, &b)
}

fn pds(entries: &[(u8, u8, u8, u8, u8)]) -> Vec<u8> {
    let mut b = vec![0u8, 0u8];
    for &(idx, y, cr, cb, a) in entries {
        b.extend_from_slice(&[idx, y, cr, cb, a]);
    }
    seg(SEG_PALETTE, &b)
}

fn wds(x: u16, y: u16, w: u16, h: u16) -> Vec<u8> {
    let mut b = vec![1u8, 0];
    for v in [x, y, w, h] {
        b.extend_from_slice(&v.to_be_bytes());
    }
    seg(SEG_WINDOW, &b)
}

fn ods_full(oid: u16, rle: &[u8], w: u16, h: u16) -> Vec<u8> {
    let mut b = oid.to_be_bytes().to_vec();
    b.push(0);
    b.push(0xC0);
    let total = rle.len() as u32 + 4;
    b.extend_from_slice(&total.to_be_bytes()[1..]);
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    b.extend_from_slice(rle);
    seg(SEG_OBJECT, &b)
}

/// Wrap raw PGS segments into `.sup` records with a 10-byte PG header.
fn sup_file(records: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (pts, raw) in records {
        let mut pos = 0usize;
        while pos < raw.len() {
            let seg_type = raw[pos];
            let len = usize::from(u16::from_be_bytes([raw[pos + 1], raw[pos + 2]]));
            out.extend_from_slice(b"PG");
            out.extend_from_slice(&pts.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&[seg_type]);
            out.extend_from_slice(&(len as u16).to_be_bytes());
            out.extend_from_slice(&raw[pos + 3..pos + 3 + len]);
            pos += 3 + len;
        }
    }
    out
}

fn fixture_sup() -> Vec<u8> {
    let mut first = Vec::new();
    first.extend_from_slice(&pcs(1280, 720, 2, 0, &[(1, 0x00, 1, 1)]));
    first.extend_from_slice(&wds(0, 0, 1280, 720));
    first.extend_from_slice(&pds(&[(1, 235, 128, 128, 255), (2, 90, 180, 60, 200)]));
    first.extend_from_slice(&ods_full(1, &RLE1, 4, 2));
    first.extend_from_slice(&END);

    let mut second = Vec::new();
    second.extend_from_slice(&pcs(1280, 720, 0, 0, &[]));
    second.extend_from_slice(&END);

    sup_file(&[(90_000, first), (180_000, second)])
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    assert_eq!(video.format, PixelFormat::Rgba);
    let data = video.planes[0].buffer.data();
    let at = ((y * video.width + x) * 4) as usize;
    [data[at], data[at + 1], data[at + 2], data[at + 3]]
}

const WHITE: [u8; 4] = [255, 255, 255, 255];
const HD_IDX2: [u8; 4] = [0xB3, 0x49, 0x00, 200];

#[test]
fn pgs_sup_demux_and_native_decode_end_to_end() {
    let tmp = TempDir::new("pgs_sup");
    let path = tmp.path("fixture.sup");
    std::fs::write(&path, fixture_sup()).expect("write fixture");

    let native = registry::find_decoder(CodecId::SubPgs).expect("pgssub registered");
    assert_eq!(native.descriptor().name, "pgssub");

    let mut input = InputContext::open(&path).expect("open .sup");
    assert_eq!(input.format_name(), "sup");
    assert_eq!(input.streams.len(), 1);
    let stream = &input.streams[0];
    assert_eq!(stream.codec_params.codec_id, CodecId::SubPgs);
    assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
    assert_eq!(stream.time_base, Rational::new(1, 90_000));
    let params = stream.codec_params.clone();
    let stream_index = stream.index;

    let mut decoder = DecoderBuilder::new(params).open().expect("open decoder");
    let mut frames = Vec::new();
    let mut packets = 0usize;
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                if pkt.stream_index != stream_index {
                    continue;
                }
                packets += 1;
                decoder.send_packet(Some(&pkt)).expect("send packet");
                while let Ok(frame) = decoder.receive_frame() {
                    frames.push(frame);
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    decoder.send_packet(None).expect("drain");
    while let Ok(frame) = decoder.receive_frame() {
        frames.push(frame);
    }

    // 5 segments in the first display set, 2 in the erase set.
    assert_eq!(packets, 7);
    assert_eq!(frames.len(), 2);

    let first = &frames[0];
    assert_eq!(first.pts, 90_000);
    assert_eq!(first.duration, 386_547_056_550);
    let video = first.video().expect("video frame");
    assert_eq!((video.width, video.height), (1280, 720));
    assert_eq!(video.format, PixelFormat::Rgba);
    // Row 1 of the object at (1,1): indices [1,1,2,0]
    assert_eq!(pixel(first, 1, 1), WHITE);
    assert_eq!(pixel(first, 2, 1), WHITE);
    assert_eq!(pixel(first, 3, 1), HD_IDX2);
    assert_eq!(pixel(first, 4, 1), [0, 0, 0, 0]);
    // Row 2: indices [0,2,2,1]
    assert_eq!(pixel(first, 1, 2), [0, 0, 0, 0]);
    assert_eq!(pixel(first, 2, 2), HD_IDX2);
    assert_eq!(pixel(first, 4, 2), WHITE);
    assert_eq!(pixel(first, 0, 0), [0, 0, 0, 0]);

    let second = &frames[1];
    assert_eq!(second.pts, 180_000);
    let video = second.video().expect("video frame");
    assert_eq!((video.width, video.height), (1280, 720));
    assert!(video.planes[0].buffer.data().iter().all(|&b| b == 0));
}

#[test]
fn pgs_sup_demuxer_packet_metadata() {
    let tmp = TempDir::new("pgs_sup_meta");
    let path = tmp.path("fixture.sup");
    std::fs::write(&path, fixture_sup()).expect("write fixture");
    let mut input = InputContext::open(&path).expect("open .sup");
    let pkt: Packet = input.read_packet().expect("first packet");
    assert_eq!(pkt.stream_index, 0);
    assert_eq!(pkt.pts, 90_000);
    assert_eq!(pkt.dts, NOPTS_VALUE);
    assert_eq!(pkt.data.data()[0], SEG_PRESENTATION);
    assert!(pkt.flags.contains(oxmpeg_core::packet::PacketFlags::KEY));

    let mut codec_params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    codec_params.time_base = Rational::new(1, 90_000);
    let mut dec = DecoderBuilder::new(codec_params).open().expect("open");
    let raw = pkt.data.data().to_vec();
    let mut seg_pkt = Packet::from_slice(&raw);
    seg_pkt.pts = pkt.pts;
    dec.send_packet(Some(&seg_pkt)).expect("send PCS");
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));
}
