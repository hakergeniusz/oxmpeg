//! Tests use hand-crafted display sets built from the ETSI EN 300 743
//! segment layout. Expected pixels/palettes were produced by system FFmpeg's
//! `dvbsub` decoder (libavcodec dvbsubdec.c) run over the identical byte
//! streams via a small libavcodec harness: FFmpeg emits pal8 rectangles plus
//! an AVPALETTE there; these tests assert the same rectangles composited
//! over a transparent RGBA canvas.

use super::*;
use crate::decoder::DvbSubDecoder;
use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

// ---------------------------------------------------------------------------
// Segment builders (mirrors of ETSI EN 300 743 section 7.2 layouts)
// ---------------------------------------------------------------------------

fn seg(seg_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![0x0f, seg_type, 0x00, 0x01];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// Display definition. `window` is (x, y, right, bottom), stream order
/// x/right/y/bottom exactly as dvbsubdec.c reads it.
fn dds(width: u16, height: u16, window: Option<(u16, u16, u16, u16)>) -> Vec<u8> {
    let mut b = vec![
        0x00,
        ((width - 1) >> 8) as u8,
        (width - 1) as u8,
        ((height - 1) >> 8) as u8,
        (height - 1) as u8,
    ];
    if let Some((x, y, right, bottom)) = window {
        b[0] |= 8;
        for v in [x, right, y, bottom] {
            b.extend_from_slice(&v.to_be_bytes());
        }
    }
    seg(0x14, &b)
}

fn page(timeout: u8, version: u8, state: u8, regions: &[(u8, u16, u16)]) -> Vec<u8> {
    let mut b = vec![timeout, (version << 4) | (state << 2)];
    for &(id, x, y) in regions {
        b.push(id);
        b.push(0);
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
    }
    seg(0x10, &b)
}

fn clut_segment(id: u8, version: u8, entries: &[Vec<u8>]) -> Vec<u8> {
    let mut b = vec![id, version << 4];
    for entry in entries {
        b.extend_from_slice(entry);
    }
    seg(0x12, &b)
}

/// Full-range CLUT entry (Y, Cr, Cb, T bytes).
fn clut_full(entry: u8, depth: u8, y: u8, cr: u8, cb: u8, t: u8) -> Vec<u8> {
    vec![entry, depth | 1, y, cr, cb, t]
}

/// Packed CLUT entry (6-bit Y/Cr/Cb + 2-bit T).
fn clut_packed(entry: u8, depth: u8, b0: u8, b1: u8) -> Vec<u8> {
    vec![entry, depth, b0, b1]
}

// The argument list mirrors the region composition fields one-to-one;
// grouping them into a struct would just hide the segment layout.
#[allow(clippy::too_many_arguments)]
fn region(
    id: u8,
    version: u8,
    fill: bool,
    width: u16,
    height: u16,
    depth: u8,
    clut_id: u8,
    bg8: u8,
    bg42: u8,
    objects: &[(u16, u8, u16, u16)],
) -> Vec<u8> {
    let bpp = match depth {
        2 => 0,
        4 => 1,
        _ => 2,
    };
    let mut b = vec![
        id,
        (version << 4) | if fill { 8 } else { 0 },
        (width >> 8) as u8,
        width as u8,
        (height >> 8) as u8,
        height as u8,
        ((1 + bpp) << 5) | ((1 + bpp) << 2) | 3,
        clut_id,
        bg8,
        bg42,
    ];
    for &(object_id, object_type, x, y) in objects {
        b.extend_from_slice(&object_id.to_be_bytes());
        b.push((object_type << 6) | ((x >> 8) as u8 & 0x0f));
        b.push(x as u8);
        b.extend_from_slice(&y.to_be_bytes());
    }
    seg(0x11, &b)
}

fn object(id: u16, non_mod: bool, top: &[u8], bottom: &[u8]) -> Vec<u8> {
    let mut b = id.to_be_bytes().to_vec();
    b.push(u8::from(non_mod) << 1);
    b.extend_from_slice(&(top.len() as u16).to_be_bytes());
    b.extend_from_slice(&(bottom.len() as u16).to_be_bytes());
    b.extend_from_slice(top);
    b.extend_from_slice(bottom);
    seg(0x13, &b)
}

fn end_display() -> Vec<u8> {
    seg(0x80, &[])
}

fn stream(parts: &[Vec<u8>]) -> Vec<u8> {
    parts.concat()
}

// ---------------------------------------------------------------------------
// Pixel-string encoders, used only to build fixtures
// ---------------------------------------------------------------------------

fn push_bits(bits: &mut Vec<u8>, value: u32, count: u32) {
    for i in (0..count).rev() {
        bits.push(((value >> i) & 1) as u8);
    }
}

fn pack_bits(mut bits: Vec<u8>) -> Vec<u8> {
    while !bits.len().is_multiple_of(8) {
        bits.push(0);
    }
    bits.chunks(8)
        .map(|c| c.iter().fold(0u8, |acc, &bit| (acc << 1) | bit))
        .collect()
}

/// `(value, repeat)`; repeat 1 is a literal, repeat >= 3 a run.
fn enc2(pixels: &[(u8, u8)]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &(value, repeat) in pixels {
        if repeat == 1 {
            push_bits(&mut bits, u32::from(value), 2);
        } else {
            bits.extend_from_slice(&[0, 0, 1]);
            push_bits(&mut bits, u32::from(repeat - 3), 3);
            push_bits(&mut bits, u32::from(value), 2);
        }
    }
    bits.extend_from_slice(&[0; 6]); // EOL
    pack_bits(bits)
}

/// `(value, repeat)`; repeat 1 is a literal, repeat 4..=7 a run.
fn enc4(pixels: &[(u8, u8)]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &(value, repeat) in pixels {
        if repeat == 1 {
            push_bits(&mut bits, u32::from(value), 4);
        } else {
            bits.extend_from_slice(&[0, 0, 0, 0, 1, 0]);
            push_bits(&mut bits, u32::from(repeat - 4), 2);
            push_bits(&mut bits, u32::from(value), 4);
        }
    }
    bits.extend_from_slice(&[0; 8]); // EOL
    pack_bits(bits)
}

/// `(value, repeat)`; repeat 1 is a literal, repeat >= 1 a run.
fn enc8(pixels: &[(u8, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(value, repeat) in pixels {
        if repeat == 1 {
            out.push(value);
        } else {
            out.extend_from_slice(&[0x00, 0x80 | repeat, value]);
        }
    }
    out.extend_from_slice(&[0x00, 0x00]);
    out
}

/// One pixel-string sub-block: block marker plus encoded string.
fn pixel_string(block: u8, data: &[u8]) -> Vec<u8> {
    let mut out = vec![block];
    out.extend_from_slice(data);
    out
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// ---------------------------------------------------------------------------
// Fixtures (identical bytes were fed to the libavcodec reference harness)
// ---------------------------------------------------------------------------

fn clutch_2bit() -> Vec<u8> {
    clut_segment(
        0,
        0,
        &[
            clut_full(0, 0x80, 0, 128, 128, 0),
            clut_full(1, 0x80, 235, 128, 128, 0),
            clut_full(2, 0x80, 90, 180, 60, 0),
            clut_full(3, 0x80, 150, 50, 200, 128),
        ],
    )
}

fn clutch_4bit() -> Vec<u8> {
    clut_segment(
        0,
        0,
        &[
            clut_full(0, 0x40, 0, 128, 128, 0),
            clut_full(1, 0x40, 235, 128, 128, 0),
            clut_full(2, 0x40, 90, 180, 60, 0),
            clut_full(3, 0x40, 150, 50, 200, 128),
            clut_packed(4, 0x40, 0x81, 0x08),
            clut_full(5, 0x40, 235, 128, 128, 0),
        ],
    )
}

fn clutch_8bit() -> Vec<u8> {
    clut_segment(
        0,
        0,
        &[
            clut_full(0, 0x20, 0, 128, 128, 0),
            clut_full(1, 0x20, 235, 128, 128, 0),
            clut_full(2, 0x20, 90, 180, 60, 0),
            clut_full(3, 0x20, 150, 50, 200, 128),
        ],
    )
}

fn fixture_2bit() -> Vec<u8> {
    stream(&[
        dds(8, 4, None),
        page(20, 0, 2, &[(0, 0, 0)]),
        clutch_2bit(),
        region(0, 0, true, 8, 4, 2, 0, 0, 2 << 2, &[(1, 0, 1, 1)]),
        object(
            1,
            false,
            &[
                pixel_string(0x10, &enc2(&[(1, 1), (2, 1), (3, 1), (1, 1)])),
                vec![0xf0],
                pixel_string(0x10, &enc2(&[(3, 3), (1, 1)])),
            ]
            .concat(),
            &pixel_string(0x10, &enc2(&[(2, 1), (2, 1), (1, 1), (3, 1)])),
        ),
        end_display(),
    ])
}

fn fixture_4bit() -> Vec<u8> {
    stream(&[
        dds(8, 4, None),
        page(20, 0, 2, &[(0, 0, 0)]),
        clutch_4bit(),
        region(0, 0, false, 8, 4, 4, 0, 0, 0x20, &[(1, 0, 2, 0)]),
        object(
            1,
            false,
            &pixel_string(0x11, &enc4(&[(1, 1), (2, 1), (3, 1), (2, 5)])),
            &pixel_string(0x11, &enc4(&[(3, 1), (3, 1), (1, 1), (1, 1)])),
        ),
        end_display(),
    ])
}

fn fixture_8bit() -> Vec<u8> {
    stream(&[
        dds(8, 4, None),
        page(20, 0, 2, &[(0, 0, 0)]),
        clutch_8bit(),
        region(0, 0, false, 8, 4, 8, 0, 0, 0, &[(1, 0, 3, 1)]),
        object(
            1,
            false,
            &pixel_string(0x12, &enc8(&[(1, 1), (2, 1), (3, 1), (3, 4)])),
            &pixel_string(0x12, &enc8(&[(3, 1), (2, 1), (1, 1)])),
        ),
        end_display(),
    ])
}

fn fixture_noclut() -> Vec<u8> {
    stream(&[
        dds(8, 4, None),
        page(20, 0, 2, &[(0, 0, 0)]),
        region(0, 0, false, 8, 4, 2, 9, 0, 0, &[(1, 0, 0, 0)]),
        object(
            1,
            false,
            &pixel_string(0x10, &enc2(&[(1, 1), (2, 1), (1, 1), (2, 1)])),
            &pixel_string(0x10, &enc2(&[(2, 1), (1, 1), (2, 1), (1, 1)])),
        ),
        end_display(),
    ])
}

fn fixture_window() -> Vec<u8> {
    stream(&[
        dds(16, 8, Some((2, 1, 9, 5))),
        page(20, 0, 2, &[(0, 1, 0)]),
        clutch_4bit(),
        region(0, 0, true, 4, 2, 4, 0, 0, 0x30, &[(1, 0, 0, 0)]),
        object(
            1,
            false,
            &pixel_string(0x11, &enc4(&[(1, 1), (2, 1), (3, 1), (2, 1)])),
            &pixel_string(0x11, &enc4(&[(3, 1), (1, 1), (1, 1), (3, 1)])),
        ),
        end_display(),
    ])
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_decoder(width: u32, height: u32) -> DvbSubDecoder {
    let mut params = CodecParameters::new(CodecId::SubDvbSubtitle, MediaType::Subtitle);
    params.width = width;
    params.height = height;
    params.time_base = Rational::new(1, 90_000);
    DvbSubDecoder::new(&params).unwrap()
}

fn decode(dec: &mut DvbSubDecoder, data: &[u8], pts: i64) -> Frame {
    let mut pkt = Packet::from_slice(data);
    pkt.pts = pts;
    dec.send_packet(Some(&pkt)).unwrap();
    dec.receive_frame().unwrap()
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    let data = video.planes[0].buffer.data();
    let at = ((y * video.width + x) * 4) as usize;
    [data[at], data[at + 1], data[at + 2], data[at + 3]]
}

fn dimensions(frame: &Frame) -> (u32, u32) {
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    (video.width, video.height)
}

const TRANSPARENT: [u8; 4] = [0, 0, 0, 0];

// Palette entries from the FFmpeg harness dumps (AVPALETTE values).
const P1: [u8; 4] = [0xff, 0xff, 0xff, 0xff]; // 0xffffffff
const P2: [u8; 4] = [0xa9, 0x47, 0x00, 0xff]; // 0xffa94700
const P3: [u8; 4] = [0x20, 0xbf, 0xff, 0x7f]; // 0x7f20bfff
const P4: [u8; 4] = [0x1c, 0xdc, 0x00, 0xff]; // 0xff1cdc00
const NC1: [u8; 4] = [0x3f, 0x7f, 0x3f, 0x7f]; // 0x7f3f7f3f
const NC2: [u8; 4] = [0x7f, 0xff, 0x7f, 0xff]; // 0xff7fff7f

// ---------------------------------------------------------------------------
// Reference-stream pinning
// ---------------------------------------------------------------------------

#[test]
fn fixture_bytes_match_reference_harness_inputs() {
    // FNV-1a 64 of the exact bytes handed to the system libavcodec harness.
    for (bytes, expected) in [
        (fixture_2bit(), 0x3c53_9613_6f23_858eu64),
        (fixture_4bit(), 0x87d3_4f9b_252e_c795),
        (fixture_8bit(), 0x1f0f_9ae3_07ce_f7f0),
        (fixture_noclut(), 0xc4fc_6631_5eb7_be06),
        (fixture_window(), 0x3497_c3d8_69cd_22d7),
    ] {
        assert_eq!(fnv1a64(&bytes), expected, "fixture bytes drifted");
    }
}

// ---------------------------------------------------------------------------
// Fixture decodes against the FFmpeg reference
// ---------------------------------------------------------------------------

#[test]
fn two_bit_fixture_matches_ffmpeg() {
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &fixture_2bit(), 424_242);
    assert_eq!(frame.pts, 424_242);
    assert_eq!(frame.duration, 1_800_000, "timeout 20 s at 1/90000");
    assert_eq!(dimensions(&frame), (8, 4));
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    assert_eq!(video.format, PixelFormat::Rgba);

    // FFmpeg rect 0: 8x4 at (0,0), palette 00000000 ffffffff ffa94700 7f20bfff
    let rects = dec.subtitle_set();
    assert_eq!(rects.len(), 1);
    assert_eq!((rects[0].x, rects[0].y), (0, 0));
    assert_eq!((rects[0].width, rects[0].height), (8, 4));
    assert_eq!(
        rects[0].palette,
        vec![0, 0xffff_ffff, 0xffa9_4700, 0x7f20_bfff]
    );

    // Row 0 is the region fill (background code 2).
    assert_eq!(pixel(&frame, 0, 0), P2);
    assert_eq!(pixel(&frame, 7, 0), P2);
    // Row 1: [2,1,2,3,1,2,2,2]
    assert_eq!(pixel(&frame, 1, 1), P1);
    assert_eq!(pixel(&frame, 2, 1), P2);
    assert_eq!(pixel(&frame, 3, 1), P3);
    assert_eq!(pixel(&frame, 4, 1), P1);
    // Row 2 (bottom field): [2,2,2,1,3,2,2,2]
    assert_eq!(pixel(&frame, 3, 2), P1);
    assert_eq!(pixel(&frame, 4, 2), P3);
    // Row 3: run of three 3s then a literal 1.
    assert_eq!(pixel(&frame, 1, 3), P3);
    assert_eq!(pixel(&frame, 3, 3), P3);
    assert_eq!(pixel(&frame, 4, 3), P1);
    assert_eq!(pixel(&frame, 7, 3), P2);
}

#[test]
fn four_bit_fixture_matches_ffmpeg() {
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &fixture_4bit(), 90_000);
    assert_eq!(dimensions(&frame), (8, 4));

    let rects = dec.subtitle_set();
    assert_eq!(rects.len(), 1);
    let palette = &rects[0].palette;
    assert_eq!(palette.len(), 16);
    assert_eq!(palette[1], 0xffff_ffff);
    assert_eq!(palette[2], 0xffa9_4700);
    assert_eq!(palette[3], 0x7f20_bfff);
    // Packed 6-bit entry, FFmpeg harness: ff1cdc00.
    assert_eq!(palette[4], 0xff1c_dc00);

    // First allocation fills with bgcolor 2 even though fill_flag is clear.
    assert_eq!(pixel(&frame, 0, 0), P2);
    // Row 0: [2,2,1,2,3,2,2,2]
    assert_eq!(pixel(&frame, 2, 0), P1);
    assert_eq!(pixel(&frame, 3, 0), P2);
    assert_eq!(pixel(&frame, 4, 0), P3);
    // Row 1: [2,2,3,3,1,1,2,2]
    assert_eq!(pixel(&frame, 2, 1), P3);
    assert_eq!(pixel(&frame, 4, 1), P1);
    // Row 2 untouched: still the background fill.
    assert_eq!(pixel(&frame, 0, 2), P2);
}

#[test]
fn eight_bit_fixture_matches_ffmpeg() {
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &fixture_8bit(), 90_000);
    assert_eq!(dimensions(&frame), (8, 4));

    let rects = dec.subtitle_set();
    assert_eq!(rects.len(), 1);
    assert_eq!(rects[0].palette.len(), 256);
    assert_eq!(rects[0].palette[2], 0xffa9_4700);

    // Row 0: all index 0 (transparent).
    assert_eq!(pixel(&frame, 0, 0), TRANSPARENT);
    // Row 1: [0,0,0,1,2,3,3,3]
    assert_eq!(pixel(&frame, 3, 1), P1);
    assert_eq!(pixel(&frame, 4, 1), P2);
    assert_eq!(pixel(&frame, 5, 1), P3);
    assert_eq!(pixel(&frame, 6, 1), P3);
    // Row 2: [0,0,0,3,2,1,0,0]
    assert_eq!(pixel(&frame, 3, 2), P3);
    assert_eq!(pixel(&frame, 4, 2), P2);
    assert_eq!(pixel(&frame, 5, 2), P1);
    assert_eq!(pixel(&frame, 0, 3), TRANSPARENT);
}

#[test]
fn noclut_fixture_matches_ffmpeg_computed_palette() {
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &fixture_noclut(), 90_000);

    // compute_default_clut in FFmpeg produced 7f3f7f3f and ff7fff7f.
    let rects = dec.subtitle_set();
    assert_eq!(rects[0].palette[1], 0x7f3f_7f3f);
    assert_eq!(rects[0].palette[2], 0xff7f_ff7f);

    assert_eq!(pixel(&frame, 0, 0), NC1);
    assert_eq!(pixel(&frame, 1, 0), NC2);
    assert_eq!(pixel(&frame, 2, 0), NC1);
    assert_eq!(pixel(&frame, 3, 0), NC2);
    assert_eq!(pixel(&frame, 4, 0), TRANSPARENT);
    assert_eq!(pixel(&frame, 0, 1), NC2);
    assert_eq!(pixel(&frame, 1, 1), NC1);
}

#[test]
fn display_window_offsets_region_positions() {
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &fixture_window(), 90_000);
    // Full display raster, not the window size.
    assert_eq!(dimensions(&frame), (16, 8));

    let rects = dec.subtitle_set();
    // Page position (1,0) plus display window origin (2,1).
    assert_eq!((rects[0].x, rects[0].y), (3, 1));
    assert_eq!((rects[0].width, rects[0].height), (4, 2));

    assert_eq!(pixel(&frame, 3, 1), P1);
    assert_eq!(pixel(&frame, 4, 1), P2);
    assert_eq!(pixel(&frame, 5, 1), P3);
    assert_eq!(pixel(&frame, 6, 1), P2);
    assert_eq!(pixel(&frame, 3, 2), P3);
    assert_eq!(pixel(&frame, 6, 2), P3);
    assert_eq!(pixel(&frame, 0, 0), TRANSPARENT);
    assert_eq!(pixel(&frame, 7, 1), TRANSPARENT);
}

// ---------------------------------------------------------------------------
// Segment parsers
// ---------------------------------------------------------------------------

#[test]
fn clut_colour_conversion_matches_ffmpeg_ccir() {
    assert_eq!(ycbcr_to_rgba(235, 128, 128, 0), P1);
    assert_eq!(ycbcr_to_rgba(90, 180, 60, 0), P2);
    assert_eq!(ycbcr_to_rgba(150, 50, 200, 128), P3);
    assert_eq!(ycbcr_to_rgba(0x80, 0x40, 0x20, 0), P4);
}

#[test]
fn clut_segment_routes_entries_by_depth() {
    let body = clut_segment(
        7,
        3,
        &[
            clut_full(0, 0x80, 235, 128, 128, 0),
            clut_full(1, 0x40, 235, 128, 128, 0),
            clut_full(2, 0x20, 235, 128, 128, 0),
        ],
    );
    let (id, version, entries) = parse_clut_segment(&body[6..]).unwrap();
    assert_eq!((id, version), (7, 3));
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].depth, 0x80);
    assert_eq!(entries[1].depth, 0x40);
    assert_eq!(entries[2].depth, 0x20);
    assert_eq!(entries[0].rgba, 0xffff_ffff);
}

#[test]
fn clut_zero_luma_is_fully_transparent() {
    // Y == 0 forces T = 0xff in dvbsubdec.c, so the stored alpha is zero.
    let body = clut_segment(0, 0, &[clut_full(0, 0x80, 0, 128, 128, 0)]);
    let (_, _, entries) = parse_clut_segment(&body[6..]).unwrap();
    assert_eq!(entries[0].rgba & 0xff00_0000, 0);
}

#[test]
fn packed_clut_entry_decodes_like_ffmpeg() {
    // 0x81/0x08 => Y=0x80, Cr=0x40, Cb=0x20, T=0.
    let body = clut_segment(
        0,
        0,
        &[
            clut_packed(4, 0x40, 0x81, 0x08),
            clut_full(5, 0x40, 235, 128, 128, 0),
        ],
    );
    let (_, _, entries) = parse_clut_segment(&body[6..]).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].entry_id, 4);
    assert_eq!(entries[0].rgba, 0xff1c_dc00);

    // FFmpeg's `buf + 4 < buf_end` loop drops a trailing four-byte entry.
    let body = clut_segment(0, 0, &[clut_packed(4, 0x40, 0x81, 0x08)]);
    let (_, _, entries) = parse_clut_segment(&body[6..]).unwrap();
    assert!(entries.is_empty());
}

#[test]
fn region_segment_parses_all_fields() {
    let body = [
        0x02, 0x28, 0x00, 0x08, 0x00, 0x04, 0x6f, 0x05, 0x11, 0x22, 0x00, 0x07, 0x40, 0x03, 0x00,
        0x02, 0xaa, 0xbb,
    ];
    let r = parse_region_segment(&body).unwrap();
    assert_eq!(r.id, 2);
    assert_eq!(r.version, 2);
    assert!(r.fill);
    assert_eq!((r.width, r.height), (8, 4));
    assert_eq!(r.depth, 8);
    assert_eq!(r.clut_id, 5);
    assert_eq!(r.bgcolor, 0x11);
    assert_eq!(r.objects.len(), 1);
    assert_eq!(r.objects[0].object_id, 7);
    assert_eq!(r.objects[0].object_type, 1);
    assert_eq!((r.objects[0].x, r.objects[0].y), (3, 2));
    assert_eq!(r.objects[0].fgcolor, 0xaa);
    assert_eq!(r.objects[0].bgcolor, 0xbb);
}

#[test]
fn region_rejects_object_outside_the_region() {
    let body = [
        0x00, 0x08, 0x00, 0x04, 0x00, 0x04, 0x27, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04,
        0x00,
    ];
    assert_eq!(
        parse_region_segment(&body),
        Err(Error::InvalidData),
        "x == width must be rejected"
    );
}

#[test]
fn region_invalid_depth_falls_back_to_four() {
    // ((byte >> 2) & 7) == 7 => depth 128, clamped to 4.
    let body = [0x00, 0x08, 0x00, 0x04, 0x00, 0x04, 0x1c, 0x00, 0x00, 0x50];
    let r = parse_region_segment(&body).unwrap();
    assert_eq!(r.depth, 4);
    assert_eq!(r.bgcolor, 5);
}

#[test]
fn page_segment_parses_and_stops_at_duplicate_region() {
    let body = [
        20, 0x28, 0x01, 0x00, 0x00, 0x02, 0x00, 0x03, 0x01, 0x00, 0x00, 0x05, 0x00, 0x06,
    ];
    let p = parse_page_segment(&body).unwrap();
    assert_eq!(p.timeout, 20);
    assert_eq!(p.version, 2);
    assert_eq!(p.state, 2);
    assert_eq!(
        p.regions,
        vec![RegionPlacement {
            region_id: 1,
            x: 2,
            y: 3
        }]
    );
}

#[test]
fn display_definition_parses_window() {
    let body = [
        0x08, 0x00, 0x0f, 0x00, 0x07, 0x00, 0x02, 0x00, 0x09, 0x00, 0x01, 0x00, 0x05,
    ];
    let d = parse_display_definition_segment(&body).unwrap();
    assert_eq!(d.version, 0);
    assert_eq!((d.display_width, d.display_height), (16, 8));
    assert_eq!((d.x, d.y), (2, 1));
    assert_eq!((d.width, d.height), (8, 5));
}

#[test]
fn object_segment_splits_fields() {
    let body = [
        0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
    ];
    let o = parse_object_segment(&body).unwrap();
    assert_eq!(o.object_id, 1);
    assert_eq!(o.coding_method, 0);
    assert!(!o.non_modifying_color);
    assert_eq!(o.top_field, &[0xaa, 0xbb, 0xcc]);
    assert_eq!(o.bottom_field, &[0xdd, 0xee]);

    // No bottom field: FFmpeg parses the top data again at y + 1.
    let body = [0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0xaa, 0xbb];
    let o = parse_object_segment(&body).unwrap();
    assert_eq!(o.bottom_field, o.top_field);
}

// ---------------------------------------------------------------------------
// Pixel strings
// ---------------------------------------------------------------------------

#[test]
fn two_bit_string_decodes_literals_and_runs() {
    let mut pbuf = [0u8; 8];
    let data = pixel_string(0x10, &enc2(&[(1, 1), (2, 1), (3, 3)]));
    PixelDataBlock {
        pbuf: &mut pbuf,
        width: 8,
        height: 1,
        depth: 2,
        non_mod: false,
    }
    .parse(&data, 0, 0);
    assert_eq!(pbuf, [1, 2, 3, 3, 3, 0, 0, 0]);
}

#[test]
fn four_bit_string_decodes_literals_and_runs() {
    let mut pbuf = [0u8; 8];
    let data = pixel_string(0x11, &enc4(&[(1, 1), (2, 5)]));
    PixelDataBlock {
        pbuf: &mut pbuf,
        width: 8,
        height: 1,
        depth: 4,
        non_mod: false,
    }
    .parse(&data, 0, 0);
    assert_eq!(pbuf, [1, 2, 2, 2, 2, 2, 0, 0]);
}

#[test]
fn eight_bit_string_decodes_literals_and_runs() {
    let mut pbuf = [0u8; 8];
    let data = pixel_string(0x12, &enc8(&[(1, 1), (3, 4)]));
    PixelDataBlock {
        pbuf: &mut pbuf,
        width: 8,
        height: 1,
        depth: 8,
        non_mod: false,
    }
    .parse(&data, 0, 0);
    assert_eq!(pbuf, [1, 3, 3, 3, 3, 0, 0, 0]);
}

#[test]
fn non_modifying_colour_skips_pixel_one() {
    let mut pbuf = [9u8; 8];
    let data = pixel_string(0x10, &enc2(&[(1, 1), (2, 1)]));
    PixelDataBlock {
        pbuf: &mut pbuf,
        width: 8,
        height: 1,
        depth: 2,
        non_mod: true,
    }
    .parse(&data, 0, 0);
    // Index 1 is the non-modifying colour: it advances but does not write.
    assert_eq!(pbuf, [9, 2, 9, 9, 9, 9, 9, 9]);
}

#[test]
fn map_table_override_remaps_two_bit_values() {
    let mut pbuf = [0u8; 4];
    let mut data = vec![0x20, 0x12, 0x34];
    data.extend_from_slice(&pixel_string(0x10, &enc2(&[(1, 1), (2, 1), (3, 1)])));
    PixelDataBlock {
        pbuf: &mut pbuf,
        width: 4,
        height: 1,
        depth: 4,
        non_mod: false,
    }
    .parse(&data, 0, 0);
    // map2to4 becomes [1, 2, 3, 4].
    assert_eq!(pbuf, [2, 3, 4, 0]);
}

// ---------------------------------------------------------------------------
// Decoder state machine
// ---------------------------------------------------------------------------

#[test]
fn missing_end_display_segment_is_emulated() {
    let mut parts = fixture_2bit();
    // Drop the trailing 0x80 segment (6-byte header, empty body).
    parts.truncate(parts.len() - 6);
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &parts, 90_000);
    assert_eq!(dimensions(&frame), (8, 4));
}

#[test]
fn pes_level_prefix_is_accepted() {
    let mut data = vec![0x20, 0x00];
    data.extend_from_slice(&fixture_2bit());
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &data, 90_000);
    assert_eq!(pixel(&frame, 3, 1), P3);
}

#[test]
fn broken_packets_are_rejected() {
    let mut dec = make_decoder(0, 0);
    // Six bytes is the minimum the decoder loop needs plus one.
    let pkt = Packet::from_slice(&[0x0f; 6]);
    assert_eq!(dec.send_packet(Some(&pkt)), Err(Error::InvalidData));

    // Declared segment length runs past the packet end.
    let pkt = Packet::from_slice(&[0x0f, 0x10, 0x00, 0x01, 0x00, 0x09, 0x01]);
    assert_eq!(dec.send_packet(Some(&pkt)), Err(Error::InvalidData));

    // Missing sync byte.
    let pkt = Packet::from_slice(&[0x00; 8]);
    assert_eq!(dec.send_packet(Some(&pkt)), Err(Error::InvalidData));
}

#[test]
fn repeated_page_version_keeps_the_old_timeout() {
    let mut dec = make_decoder(0, 0);
    decode(&mut dec, &fixture_2bit(), 90_000);

    // Same page version: dvbsub_parse_page_segment returns immediately.
    let second = stream(&[page(99, 0, 2, &[(0, 0, 0)]), end_display()]);
    let frame = decode(&mut dec, &second, 180_000);
    assert_eq!(frame.duration, 1_800_000, "timeout must stay at 20 s");
    assert_eq!(pixel(&frame, 3, 1), P3, "region content survives");
}

#[test]
fn mode_change_discards_the_epoch() {
    let mut dec = make_decoder(0, 0);
    decode(&mut dec, &fixture_2bit(), 90_000);

    let second = stream(&[page(20, 1, 2, &[]), end_display()]);
    let frame = decode(&mut dec, &second, 180_000);
    assert_eq!(dimensions(&frame), (8, 4));
    for y in 0..4 {
        for x in 0..8 {
            assert_eq!(pixel(&frame, x, y), TRANSPARENT, "cleared at ({x},{y})");
        }
    }
}

#[test]
fn page_without_regions_clears_the_display_list() {
    let mut dec = make_decoder(0, 0);
    decode(&mut dec, &fixture_2bit(), 90_000);

    // Normal page, zero region entries: regions stay cached but nothing is
    // on the display list any more.
    let second = stream(&[page(20, 1, 0, &[]), end_display()]);
    let frame = decode(&mut dec, &second, 180_000);
    assert_eq!(pixel(&frame, 0, 0), TRANSPARENT);
}

#[test]
fn multiple_regions_composite_in_display_order() {
    // Page lists region 0 then 1; FFmpeg prepends, so region 1 paints
    // first and region 0 (opaque white) wins the overlap at x = 1.
    let packet = stream(&[
        dds(4, 1, None),
        page(20, 0, 2, &[(0, 0, 0), (1, 1, 0)]),
        clut_segment(0, 0, &[clut_full(1, 0x80, 235, 128, 128, 0)]),
        clut_segment(1, 0, &[clut_full(1, 0x80, 16, 128, 128, 0)]),
        region(0, 0, false, 2, 1, 2, 0, 0, 0, &[(1, 0, 0, 0)]),
        region(1, 0, false, 2, 1, 2, 1, 0, 0, &[(2, 0, 0, 0)]),
        object(1, false, &pixel_string(0x10, &enc2(&[(1, 1), (1, 1)])), &[]),
        object(2, false, &pixel_string(0x10, &enc2(&[(1, 1), (1, 1)])), &[]),
        end_display(),
    ]);
    let mut dec = make_decoder(0, 0);
    let frame = decode(&mut dec, &packet, 90_000);
    assert_eq!(pixel(&frame, 0, 0), P1);
    assert_eq!(pixel(&frame, 1, 0), P1, "opaque region 0 painted last");
    assert_eq!(pixel(&frame, 2, 0), [0, 0, 0, 255], "region 1 black");
    assert_eq!(pixel(&frame, 3, 0), TRANSPARENT);
}
