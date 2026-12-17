//! FATE-style integration tests for the PGS bitmap subtitle decoder adapter.
//!
//! A fixed PGS display set is assembled from the documented PG segment
//! layout (PCS + WDS + PDS + ODS + END) and decoded through the registered
//! `SubPgs` decoder. The fixture is a 4x2 canvas holding one 2x1 object at
//! (1, 1) whose two pixels are opaque red; everything else is transparent.
//!
//! No external sample is needed: the display set is deterministic bytes, so
//! the test runs everywhere and gates the adapter's segment parsing, RLE
//! decode and palette composition.

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::registry;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

// Link the PGS/DVB/VobSub adapter (and its registrations) into this binary.
use oxmpeg_sub_image_oxideav as _;

const SEG_PDS: u8 = 0x14;
const SEG_ODS: u8 = 0x15;
const SEG_PCS: u8 = 0x16;
const SEG_WDS: u8 = 0x17;
const SEG_END: u8 = 0x80;

/// Append one PG segment: "PG", PTS, DTS, type, 16-bit BE body size, body.
fn push_segment(out: &mut Vec<u8>, pts: u32, seg_type: u8, body: &[u8]) {
    out.extend_from_slice(b"PG");
    out.extend_from_slice(&pts.to_be_bytes());
    out.extend_from_slice(&pts.to_be_bytes());
    out.push(seg_type);
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// One complete display set for a 4x2 canvas with a single 2x1 object at
/// (1, 1). Palette entry 1 is BT.601 red (Y=81, Cr=240, Cb=90, A=255) and
/// the object bitmap is `[1, 1]`, RLE-encoded as one two-pixel run.
fn pgs_fixture() -> Vec<u8> {
    let mut out = Vec::new();

    // PCS: canvas, composition number/state, one object at (1, 1).
    let mut pcs = Vec::new();
    pcs.extend_from_slice(&4u16.to_be_bytes()); // canvas width
    pcs.extend_from_slice(&2u16.to_be_bytes()); // canvas height
    pcs.push(0x10); // frame rate (conventional, ignored)
    pcs.extend_from_slice(&0u16.to_be_bytes()); // composition number
    pcs.push(0x80); // composition state: epoch start
    pcs.push(0); // palette update flag
    pcs.push(0); // palette id
    pcs.push(1); // one composition object
    pcs.extend_from_slice(&1u16.to_be_bytes()); // object id
    pcs.push(0); // window id
    pcs.push(0); // flags: not cropped, not forced
    pcs.extend_from_slice(&1u16.to_be_bytes()); // x
    pcs.extend_from_slice(&1u16.to_be_bytes()); // y
    push_segment(&mut out, 0, SEG_PCS, &pcs);

    // WDS: one window covering the object footprint.
    let mut wds = Vec::new();
    wds.push(1); // one window
    wds.push(0); // window id
    wds.extend_from_slice(&1u16.to_be_bytes()); // x
    wds.extend_from_slice(&1u16.to_be_bytes()); // y
    wds.extend_from_slice(&2u16.to_be_bytes()); // width
    wds.extend_from_slice(&1u16.to_be_bytes()); // height
    push_segment(&mut out, 0, SEG_WDS, &wds);

    // PDS: palette 0, entry 1 only.
    let mut pds = Vec::new();
    pds.push(0); // palette id
    pds.push(0); // palette version
    pds.extend_from_slice(&[1, 81, 240, 90, 255]); // index, Y, Cr, Cb, alpha
    push_segment(&mut out, 0, SEG_PDS, &pds);

    // ODS: object 1, 2x1, RLE [00 82 01] (two pixels of colour 1) + EOL.
    let rle = [0x00u8, 0x82, 0x01, 0x00, 0x00];
    let mut ods = Vec::new();
    ods.extend_from_slice(&1u16.to_be_bytes()); // object id
    ods.push(0); // object version
    ods.push(0xC0); // sequence flags: first + last fragment
    let data_len = 2 + 2 + rle.len() as u32; // width + height + RLE
    ods.extend_from_slice(&data_len.to_be_bytes()[1..]); // 24-bit length
    ods.extend_from_slice(&2u16.to_be_bytes()); // object width
    ods.extend_from_slice(&1u16.to_be_bytes()); // object height
    ods.extend_from_slice(&rle);
    push_segment(&mut out, 0, SEG_ODS, &ods);

    push_segment(&mut out, 0, SEG_END, &[]);
    out
}

fn pgs_decoder() -> Box<dyn oxmpeg_codec::decoder::Decoder> {
    let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    params.time_base = Rational::new(1, 90_000);
    params.width = 4;
    params.height = 2;
    DecoderBuilder::new(params)
        .open()
        .expect("open PGS subtitle decoder")
}

#[test]
fn pgs_decoder_registered() {
    let factory = registry::find_decoder(CodecId::SubPgs).expect("PGS decoder not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.codec_id, CodecId::SubPgs);
    assert_eq!(desc.name, "pgs_oxideav");
    assert_eq!(desc.media_type, MediaType::Subtitle);
    assert_eq!(desc.priority, 50);
}

#[test]
fn pgs_decodes_fixed_display_set() {
    let mut dec = pgs_decoder();
    let data = pgs_fixture();
    let mut pkt = Packet::from_slice(&data);
    pkt.pts = 90_000;
    pkt.dts = 90_000;
    pkt.duration = 3_600;
    pkt.flags = PacketFlags::KEY;

    dec.send_packet(Some(&pkt)).expect("send PGS display set");
    let frame = dec.receive_frame().expect("PGS frame");
    assert_eq!(frame.pts, 90_000);

    let video = frame.video().expect("PGS decodes to a video frame");
    assert_eq!(video.format, PixelFormat::Rgba);
    assert_eq!((video.width, video.height), (4, 2));

    let plane = &video.planes[0];
    assert_eq!(plane.linesize, 4 * 4);
    let bytes = plane.buffer.data();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let at = y * plane.linesize + x * 4;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    };

    // The object covers (1, 1) and (2, 1): opaque, red-dominant.
    for x in [1, 2] {
        let [r, g, b, a] = px(x, 1);
        assert_eq!(a, 255, "object pixel ({x}, 1) must be opaque");
        assert!(
            r > 200 && g < 60 && b < 60,
            "object pixel ({x}, 1) not red: {r},{g},{b}"
        );
    }
    // Everything outside the object stays transparent.
    for (x, y) in [(0, 0), (3, 0), (0, 1), (3, 1)] {
        assert_eq!(px(x, y)[3], 0, "pixel ({x}, {y}) must stay transparent");
    }

    // The decoder drains to Eof after a flush.
    dec.send_packet(None).expect("flush PGS decoder");
    assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
}
