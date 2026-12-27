//! Tests use hand-crafted display sets built from the PGS segment
//! layout. Expected pixels/palettes were produced by system FFmpeg's
//! `pgssub` decoder (libavcodec pgssubdec.c) run over the identical
//! byte streams via a small libavcodec harness: FFmpeg emits pal8
//! rectangles plus a 256-entry palette there; these tests assert the
//! same rectangles composited over a transparent RGBA canvas.

use super::*;
use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

const END: [u8; 3] = [0x80, 0x00, 0x00];

/// RLE for rows [[1,1,2,0],[0,2,2,1]] (short runs, literals, one EOL).
const RLE1: [u8; 14] = [
    0x00, 0x82, 0x01, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x82, 0x02, 0x01,
];
/// (index, Y, Cr, Cb, A) - index 2 is chromatic and alpha-bearing, so
/// it separates BT.601 from BT.709 conversion.
const PAL: [(u8, u8, u8, u8, u8); 2] = [(1, 235, 128, 128, 255), (2, 90, 180, 60, 200)];

fn seg(seg_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![seg_type];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

type ObjSpec = (u16, u8, u8, u16, u16, Option<(u16, u16, u16, u16)>);

#[allow(clippy::too_many_arguments)]
fn pcs(
    w: u16,
    h: u16,
    num: u16,
    state2: u8,
    pal_update: bool,
    pal_id: u8,
    objects: &[ObjSpec],
) -> Vec<u8> {
    let mut b = w.to_be_bytes().to_vec();
    b.extend_from_slice(&h.to_be_bytes());
    b.push(0x10);
    b.extend_from_slice(&num.to_be_bytes());
    b.push(state2 << 6);
    b.push(if pal_update { 0x80 } else { 0x00 });
    b.push(pal_id);
    b.push(objects.len() as u8);
    for &(oid, wid, flags, x, y, crop) in objects {
        b.extend_from_slice(&oid.to_be_bytes());
        b.push(wid);
        b.push(flags);
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
        if let Some((cx, cy, cw, ch)) = crop {
            for v in [cx, cy, cw, ch] {
                b.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    seg(SEG_PRESENTATION, &b)
}

fn pds(pal_id: u8, version: u8, entries: &[(u8, u8, u8, u8, u8)]) -> Vec<u8> {
    let mut b = vec![pal_id, version];
    for &(idx, y, cr, cb, a) in entries {
        b.extend_from_slice(&[idx, y, cr, cb, a]);
    }
    seg(SEG_PALETTE, &b)
}

fn wds(windows: &[(u8, u16, u16, u16, u16)]) -> Vec<u8> {
    let mut b = vec![windows.len() as u8];
    for &(wid, x, y, w, h) in windows {
        b.push(wid);
        for v in [x, y, w, h] {
            b.extend_from_slice(&v.to_be_bytes());
        }
    }
    seg(SEG_WINDOW, &b)
}

fn ods_seq(oid: u16, seq: u8, header: Option<(u32, u16, u16)>, part: &[u8]) -> Vec<u8> {
    let mut b = oid.to_be_bytes().to_vec();
    b.push(0);
    b.push(seq);
    if let Some((total_len, w, h)) = header {
        b.extend_from_slice(&total_len.to_be_bytes()[1..]);
        b.extend_from_slice(&w.to_be_bytes());
        b.extend_from_slice(&h.to_be_bytes());
    }
    b.extend_from_slice(part);
    seg(SEG_OBJECT, &b)
}

fn ods_full(oid: u16, seq: u8, rle: &[u8], w: u16, h: u16) -> Vec<u8> {
    ods_seq(oid, seq, Some((rle.len() as u32 + 4, w, h)), rle)
}

fn display_set(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(part);
    }
    out.extend_from_slice(&END);
    out
}

/// HD epoch-start set: 4x2 object at (1,1) on a 1280x720 canvas.
fn pkt_hd() -> Vec<u8> {
    display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(1, 0, 0x00, 1, 1, None)]),
        wds(&[(0, 0, 0, 1280, 720)]),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ])
}

fn make_decoder() -> PgsDecoder {
    let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    params.time_base = Rational::new(1, 90_000);
    PgsDecoder::new(&params).unwrap()
}

fn explode_decoder() -> PgsDecoder {
    let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    params.time_base = Rational::new(1, 90_000);
    params.options.set("err_recognition", "8");
    PgsDecoder::new(&params).unwrap()
}

fn decode(dec: &mut PgsDecoder, data: &[u8], pts: i64) -> Frame {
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

const WHITE: [u8; 4] = [255, 255, 255, 255];
/// FFmpeg pal8 palette[2] for PAL[1] at 720p: u32 0xc8b34900.
const HD_IDX2: [u8; 4] = [0xB3, 0x49, 0x00, 200];
/// Same entry at SD height: u32 0xc8a94700 (BT.601).
const SD_IDX2: [u8; 4] = [0xA9, 0x47, 0x00, 200];

#[test]
fn palette_conversion_matches_ffmpeg_ccir() {
    assert_eq!(ycbcr_to_rgba(235, 128, 128, 255, true), WHITE);
    assert_eq!(ycbcr_to_rgba(235, 128, 128, 255, false), WHITE);
    assert_eq!(ycbcr_to_rgba(90, 180, 60, 200, true), HD_IDX2);
    assert_eq!(ycbcr_to_rgba(90, 180, 60, 200, false), SD_IDX2);
    // Case-4 palette delta entry, BT.709: u32 0xffe34312.
    assert_eq!(
        ycbcr_to_rgba(100, 200, 90, 255, true),
        [0xE3, 0x43, 0x12, 255]
    );
}

#[test]
fn hd_object_composites_over_transparent_canvas() {
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt_hd(), 424_242);
    assert_eq!(frame.pts, 424_242);
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    assert_eq!((video.width, video.height), (1280, 720));
    assert_eq!(video.format, PixelFormat::Rgba);
    // Row 1 of the object at (1,1): indices [1,1,2,0]
    assert_eq!(pixel(&frame, 1, 1), WHITE);
    assert_eq!(pixel(&frame, 2, 1), WHITE);
    assert_eq!(pixel(&frame, 3, 1), HD_IDX2);
    assert_eq!(pixel(&frame, 4, 1), [0, 0, 0, 0]);
    // Row 2: indices [0,2,2,1]
    assert_eq!(pixel(&frame, 1, 2), [0, 0, 0, 0]);
    assert_eq!(pixel(&frame, 2, 2), HD_IDX2);
    assert_eq!(pixel(&frame, 4, 2), WHITE);
    // Outside the object: untouched transparent canvas.
    assert_eq!(pixel(&frame, 0, 0), [0, 0, 0, 0]);
    assert_eq!(pixel(&frame, 1279, 719), [0, 0, 0, 0]);
}

#[test]
fn display_duration_is_infinite_like_ffmpeg() {
    // PGS has no explicit end time; FFmpeg sets end_display_time to
    // UINT32_MAX ms and rescales into the packet time base.
    let mut dec = make_decoder(); // 1/90000
    let frame = decode(&mut dec, &pkt_hd(), 424_242);
    assert_eq!(
        frame.duration,
        oxmpeg_core::rational::rescale_q(
            i64::from(u32::MAX),
            Rational::new(1, 1000),
            Rational::new(1, 90_000),
        )
    );
    assert_eq!(frame.duration, 386_547_056_550);

    let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    params.time_base = Rational::new(1, 1000);
    let mut dec_ms = PgsDecoder::new(&params).unwrap();
    let frame_ms = decode(&mut dec_ms, &pkt_hd(), 0);
    assert_eq!(frame_ms.duration, 4_294_967_295);
}

#[test]
fn sd_object_uses_bt601_palette() {
    let pkt = display_set(&[
        pcs(720, 480, 0, 2, false, 0, &[(1, 0, 0x00, 1, 1, None)]),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 3, 1), SD_IDX2);
    assert_eq!(pixel(&frame, 2, 2), SD_IDX2);
}

#[test]
fn erase_display_set_is_transparent_but_present() {
    let pkt = display_set(&[
        pcs(1280, 720, 1, 2, false, 0, &[]),
        wds(&[(0, 0, 0, 1280, 720)]),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 7);
    assert_eq!(pixel(&frame, 640, 360), [0, 0, 0, 0]);
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    assert!(video.planes[0].buffer.data().iter().all(|&b| b == 0));
}

#[test]
fn normal_state_reuses_object_with_palette_delta() {
    let mut dec = make_decoder();
    decode(&mut dec, &pkt_hd(), 90_000);
    // Normal state, palette-update flag, no ODS: object 1 carried over,
    // palette entry 1 replaced by the delta PDS.
    let pkt = display_set(&[
        pcs(1280, 720, 2, 0, true, 0, &[(1, 0, 0x00, 5, 5, None)]),
        pds(0, 1, &[(1, 100, 200, 90, 255)]),
    ]);
    let frame = decode(&mut dec, &pkt, 180_000);
    assert_eq!(frame.pts, 180_000);
    assert_eq!(pixel(&frame, 5, 5), [0xE3, 0x43, 0x12, 255]);
    assert_eq!(pixel(&frame, 7, 5), HD_IDX2);
    assert_eq!(pixel(&frame, 8, 5), [0, 0, 0, 0]);
    // The old placement is gone: presentation replaced wholesale.
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);
}

#[test]
fn fragmented_ods_reassembles_and_forced_flag_paints() {
    let half = RLE1.len() / 2;
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(1, 0, 0x40, 2, 3, None)]),
        pds(0, 0, &PAL),
        ods_seq(1, 0x80, Some((RLE1.len() as u32 + 4, 4, 2)), &RLE1[..half]),
        ods_seq(1, 0x40, None, &RLE1[half..]),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 2, 3), WHITE);
    assert_eq!(pixel(&frame, 4, 3), HD_IDX2);
    assert_eq!(pixel(&frame, 3, 4), HD_IDX2);
}

#[test]
fn forced_subs_only_skips_unforced_objects() {
    let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
    params.options.set("forced_subs_only", "1");
    let mut dec = PgsDecoder::new(&params).unwrap();
    let frame = decode(&mut dec, &pkt_hd(), 0);
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);
}

#[test]
fn crop_rectangle_is_parsed_but_not_applied() {
    // FFmpeg parity: pgssubdec.c parses the crop fields (@todo) but
    // paints the whole object. FFmpeg renders all 8 pixels here.
    let pkt = display_set(&[
        pcs(
            1280,
            720,
            0,
            2,
            false,
            0,
            &[(1, 0, 0x80, 10, 10, Some((1, 0, 2, 2)))],
        ),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 10, 10), WHITE);
    assert_eq!(pixel(&frame, 13, 10), [0, 0, 0, 0]); // index 0 in row 1
    assert_eq!(pixel(&frame, 13, 11), WHITE);
}

#[test]
fn out_of_bounds_placement_resets_to_origin() {
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(1, 0, 0x00, 9999, 9999, None)]),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 0, 0), WHITE);
    assert_eq!(pixel(&frame, 2, 0), HD_IDX2);
}

#[test]
fn third_object_reference_is_dropped() {
    let pkt = display_set(&[
        pcs(
            1280,
            720,
            0,
            2,
            false,
            0,
            &[
                (1, 0, 0x00, 0, 0, None),
                (1, 0, 0x00, 10, 10, None),
                (1, 0, 0x00, 20, 20, None),
            ],
        ),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 0, 0), WHITE);
    assert_eq!(pixel(&frame, 10, 10), WHITE);
    assert_eq!(pixel(&frame, 20, 20), [0, 0, 0, 0]);
}

#[test]
fn long_runs_decode_14_bit_forms() {
    // 200 x index 2 (14-bit run with colour), then 100 x index 0
    // (14-bit run): 00 C0 C8 02 | 00 40 64.
    let rle: [u8; 7] = [0x00, 0xC0, 0xC8, 0x02, 0x00, 0x40, 0x64];
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(7, 0, 0x00, 0, 0, None)]),
        pds(0, 0, &PAL),
        ods_full(7, 0xC0, &rle, 300, 1),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 0, 0), HD_IDX2);
    assert_eq!(pixel(&frame, 199, 0), HD_IDX2);
    assert_eq!(pixel(&frame, 200, 0), [0, 0, 0, 0]);
    assert_eq!(pixel(&frame, 299, 0), [0, 0, 0, 0]);
    // Direct RLE check of the same stream.
    let indices = decode_rle(&rle, 300, 1).unwrap();
    assert!(indices[..200].iter().all(|&b| b == 2));
    assert!(indices[200..].iter().all(|&b| b == 0));
}

#[test]
fn truncated_rle_paints_nothing_but_still_displays() {
    // FFmpeg: decode_rle fails, the rect is zeroed, the subtitle (and
    // its palette) is still returned - here: a transparent frame.
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(1, 0, 0x00, 1, 1, None)]),
        pds(0, 0, &PAL),
        ods_full(1, 0xC0, &[0x01, 0x01, 0x00], 4, 2),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);
}

#[test]
fn missing_palette_is_tolerated_by_default_and_fatal_when_exploding() {
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 3, &[(1, 0, 0x00, 1, 1, None)]),
        ods_full(1, 0xC0, &RLE1, 4, 2),
    ]);
    let mut packet = Packet::from_slice(&pkt);
    packet.pts = 0;

    // Default err_recognition: segment error logged, no subtitle output.
    let mut dec = make_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Ok(()));
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));

    // AV_EF_EXPLODE: the error propagates out of send_packet.
    let mut dec = explode_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Err(Error::InvalidData));
}

#[test]
fn missing_object_is_tolerated_by_default_and_fatal_when_exploding() {
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(9, 0, 0x00, 1, 1, None)]),
        pds(0, 0, &PAL),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);

    let mut packet = Packet::from_slice(&pkt);
    packet.pts = 0;
    let mut dec = explode_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Err(Error::InvalidData));
}

#[test]
fn incomplete_ods_is_tolerated_by_default_and_fatal_when_exploding() {
    let half = RLE1.len() / 2;
    let pkt = display_set(&[
        pcs(1280, 720, 0, 2, false, 0, &[(1, 0, 0x00, 1, 1, None)]),
        pds(0, 0, &PAL),
        ods_seq(1, 0x80, Some((RLE1.len() as u32 + 4, 4, 2)), &RLE1[..half]),
    ]);
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &pkt, 0);
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);

    let mut packet = Packet::from_slice(&pkt);
    packet.pts = 0;
    let mut dec = explode_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Err(Error::InvalidData));
}

#[test]
fn unknown_segment_and_short_packet_are_clean_errors() {
    let unknown = seg(0x42, &[1, 2, 3]);
    let mut packet = Packet::from_slice(&unknown);
    packet.pts = 0;

    let mut dec = make_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Ok(()));
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));

    let mut dec = explode_decoder();
    assert_eq!(dec.send_packet(Some(&packet)), Err(Error::InvalidData));

    // Short packets fail in decode() before any segment is read.
    let short = Packet::from_slice(&[0x16, 0x00]);
    for mut dec in [make_decoder(), explode_decoder()] {
        assert_eq!(dec.send_packet(Some(&short)), Err(Error::InvalidData));
    }
}

#[test]
fn truncated_packet_yields_no_frame_not_a_panic() {
    let full = pkt_hd();
    for cut in 0..full.len() {
        let mut dec = make_decoder();
        let mut packet = Packet::from_slice(&full[..cut]);
        packet.pts = 0;
        let _ = dec.send_packet(Some(&packet));
        // Drain whatever (if anything) was produced; must terminate.
        for _ in 0..2 {
            match dec.receive_frame() {
                Ok(_) | Err(Error::Again) => {}
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected error at cut {cut}: {e:?}"),
            }
        }
    }
}

#[test]
fn single_byte_mutations_never_panic() {
    let full = pkt_hd();
    for i in 0..full.len() {
        let mut mutated = full.clone();
        mutated[i] ^= 0xFF;
        let mut dec = make_decoder();
        let mut packet = Packet::from_slice(&mutated);
        packet.pts = 0;
        let _ = dec.send_packet(Some(&packet));
        for _ in 0..2 {
            if dec.receive_frame().is_err() {
                break;
            }
        }
    }
}

#[test]
fn sup_framed_packet_decodes_like_raw() {
    // Wrap every segment in its 10-byte PG header (pts/dts 90 kHz),
    // as in a .sup file fed without a demuxer.
    let raw = pkt_hd();
    let mut sup = Vec::new();
    let mut pos = 0;
    while pos < raw.len() {
        let len = usize::from(u16::from_be_bytes([raw[pos + 1], raw[pos + 2]]));
        sup.extend_from_slice(b"PG");
        sup.extend_from_slice(&90_000u32.to_be_bytes());
        sup.extend_from_slice(&90_000u32.to_be_bytes());
        sup.extend_from_slice(&raw[pos..pos + 3 + len]);
        pos += 3 + len;
    }
    let mut dec = make_decoder();
    let frame = decode(&mut dec, &sup, 90_000);
    assert_eq!(frame.pts, 90_000);
    assert_eq!(pixel(&frame, 3, 1), HD_IDX2);
}

#[test]
fn duplicate_display_segment_produces_one_frame() {
    let mut pkt = pkt_hd();
    pkt.extend_from_slice(&END);
    let mut dec = make_decoder();
    let mut packet = Packet::from_slice(&pkt);
    packet.pts = 5;
    dec.send_packet(Some(&packet)).unwrap();
    assert!(dec.receive_frame().is_ok());
    assert!(matches!(dec.receive_frame(), Err(Error::Again)));
}

#[test]
fn window_segment_parsing() {
    let body = wds(&[(0, 0, 0, 1280, 720), (1, 10, 20, 300, 40)]);
    let windows = parse_window_segment(&body[3..]).unwrap();
    assert_eq!(windows.len(), 2);
    assert_eq!(
        windows[1],
        WindowDefinition {
            window_id: 1,
            x: 10,
            y: 20,
            w: 300,
            h: 40
        }
    );
    // Count byte disagrees with body length.
    assert_eq!(
        parse_window_segment(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        Err(Error::InvalidData)
    );
    // Zero-window erase form is valid.
    assert_eq!(parse_window_segment(&[0]), Ok(vec![]));
}

#[test]
fn presentation_parsing_caps_refs_and_reads_crop() {
    let body = {
        let full = pcs(
            1280,
            720,
            9,
            1,
            true,
            4,
            &[
                (5, 1, 0xC0, 9999, 9999, Some((1, 2, 3, 4))),
                (6, 0, 0x00, 3, 4, None),
                (7, 0, 0x00, 5, 6, None),
            ],
        );
        full[3..].to_vec()
    };
    let pres = parse_presentation(&body).unwrap();
    assert_eq!(pres.id_number, 9);
    assert_eq!(pres.state(), 1);
    assert!(pres.palette_update);
    assert_eq!(pres.palette_id, 4);
    assert_eq!(pres.objects.len(), 2);
    assert!(pres.objects[0].forced() && pres.objects[0].cropped());
    assert_eq!(
        pres.objects[0].crop,
        Some(CropRect {
            x: 1,
            y: 2,
            w: 3,
            h: 4
        })
    );
    // Out-of-bounds placement reset to the origin.
    assert_eq!((pres.objects[0].x, pres.objects[0].y), (0, 0));
}

#[test]
fn palette_parsing_rejects_truncated_entry() {
    // Palette id + version + a 3-byte partial entry.
    assert_eq!(
        parse_palette_segment(&[0, 0, 1, 2, 3], true),
        Err(Error::InvalidData)
    );
    assert_eq!(parse_palette_segment(&[0], true), Err(Error::InvalidData));
    let (id, entries) = parse_palette_segment(&[7, 1, 2, 90, 180, 60, 200], true).unwrap();
    assert_eq!(id, 7);
    assert_eq!(entries, vec![(2, HD_IDX2)]);
}

#[test]
fn rle_direct_edge_cases() {
    // Over-long run dropped (FFmpeg quirk), then a literal fills pixel 0;
    // remaining pixels never arrive, so the decode fails.
    assert_eq!(
        decode_rle(&[0x00, 0x85, 0x02, 0x01], 4, 1),
        Err(Error::InvalidData)
    );
    // Exact fill through the dropped-run path is impossible here, but a
    // short run plus literal fills the row exactly.
    let indices = decode_rle(&[0x00, 0x83, 0x02, 0x01], 4, 1).unwrap();
    assert_eq!(indices, vec![2, 2, 2, 1]);
    // 6-bit run of colour 0.
    let indices = decode_rle(&[0x00, 0x02], 2, 1).unwrap();
    assert_eq!(indices, vec![0, 0]);
    // Zero dimensions rejected before any modulo-by-width.
    assert_eq!(decode_rle(&[1], 0, 1), Err(Error::InvalidData));
}

#[test]
fn flush_resets_epoch_state() {
    let mut dec = make_decoder();
    decode(&mut dec, &pkt_hd(), 0);
    dec.flush();
    // After flush the object cache is empty: a normal-state PCS that
    // references object 1 paints nothing (and needs a palette again,
    // supplied here, or the display would be InvalidData).
    let pkt = display_set(&[
        pcs(1280, 720, 3, 0, false, 0, &[(1, 0, 0x00, 1, 1, None)]),
        pds(0, 0, &PAL),
    ]);
    let frame = decode(&mut dec, &pkt, 1);
    assert_eq!(pixel(&frame, 1, 1), [0, 0, 0, 0]);
}

#[test]
fn registry_finds_native_pgssub_decoder() {
    let found = oxmpeg_codec::registry::find_decoder_by_name("pgssub").expect("pgssub registered");
    assert_eq!(found.descriptor().codec_id, CodecId::SubPgs);
}
