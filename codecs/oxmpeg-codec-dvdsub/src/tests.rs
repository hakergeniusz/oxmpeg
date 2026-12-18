//! Fixture tests with ground truth captured from FFmpeg's `dvdsub` decoder
//! (libavcodec n9.1) and from the C source's arithmetic.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::subtitle::{SubtitleDecoder, SubtitleRect};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;

use crate::decoder::{
    DvdSubDecoder, METADATA_END_DISPLAY_TIME, METADATA_FORCED, METADATA_START_DISPLAY_TIME,
    METADATA_X, METADATA_Y,
};
use crate::spu::{
    SpuContext, SpuResult, decode_spu, find_smallest_bounding_rectangle, parse_palette,
};

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

/// 2-bit SPU packet with the control sequence at the start of the payload.
#[derive(Clone)]
struct Spu2 {
    date: u16,
    next: u16,
    /// Offset of the control sequence (the byte after the 4-byte header).
    ctrl_offset: u16,
    x1: u16,
    x2: u16,
    y1: u16,
    y2: u16,
    colormap: [u8; 4],
    alpha: [u8; 4],
    /// Extra commands inserted before the palette command.
    cmds: Vec<u8>,
    top: Vec<u8>,
    bottom: Vec<u8>,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self {
            date: 0,
            next: 0,
            ctrl_offset: 4,
            x1: 0,
            x2: 3,
            y1: 0,
            y2: 1,
            colormap: [0, 1, 2, 3],
            alpha: [0, 0xf, 0xf, 0xf],
            cmds: Vec::new(),
            top: vec![0xd5],
            bottom: vec![0xd5],
        }
    }
}

fn coords(cmd: u8, x1: u16, x2: u16, y1: u16, y2: u16) -> [u8; 7] {
    [
        cmd,
        (x1 >> 4) as u8,
        (((x1 & 0xf) << 4) | (x2 >> 8)) as u8,
        (x2 & 0xff) as u8,
        (y1 >> 4) as u8,
        (((y1 & 0xf) << 4) | (y2 >> 8)) as u8,
        (y2 & 0xff) as u8,
    ]
}

impl Spu2 {
    fn build(&self) -> Vec<u8> {
        let mut ctrl = Vec::new();
        ctrl.extend_from_slice(&self.date.to_be_bytes());
        ctrl.extend_from_slice(&self.next.to_be_bytes());
        ctrl.extend_from_slice(&self.cmds);
        ctrl.extend_from_slice(&[
            0x03,
            (self.colormap[3] << 4) | self.colormap[2],
            (self.colormap[1] << 4) | self.colormap[0],
        ]);
        ctrl.extend_from_slice(&[
            0x04,
            (self.alpha[3] << 4) | self.alpha[2],
            (self.alpha[1] << 4) | self.alpha[0],
        ]);
        ctrl.extend_from_slice(&coords(0x05, self.x1, self.x2, self.y1, self.y2));
        let offsets_at = ctrl.len();
        ctrl.extend_from_slice(&[0x06, 0, 0, 0, 0, 0xff]);

        let mut pkt = vec![0u8; self.ctrl_offset as usize];
        pkt[2..4].copy_from_slice(&self.ctrl_offset.to_be_bytes());
        pkt.extend_from_slice(&ctrl);
        let o1 = pkt.len() as u16;
        pkt.extend_from_slice(&self.top);
        let o2 = pkt.len() as u16;
        pkt.extend_from_slice(&self.bottom);
        let size = pkt.len() as u16;
        pkt[..2].copy_from_slice(&size.to_be_bytes());
        let at = self.ctrl_offset as usize + offsets_at;
        pkt[at + 1..at + 5].copy_from_slice(&[
            (o1 >> 8) as u8,
            o1 as u8,
            (o2 >> 8) as u8,
            o2 as u8,
        ]);
        pkt
    }
}

/// MSB-first bit writer for 8-bit RLE payloads.
#[derive(Default)]
struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.bits.push((value >> i) & 1 != 0);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        while !self.bits.len().is_multiple_of(8) {
            self.bits.push(false);
        }
        self.bits
            .chunks(8)
            .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | u8::from(b)))
            .collect()
    }
}

/// One 8-bit RLE run: `has_run`, color width flag, color, then length.
fn put_run_8bit(w: &mut BitWriter, color: u8, wide: bool, length: Option<u32>) {
    w.put(1, 1);
    w.put(u32::from(wide), 1);
    w.put(u32::from(color), if wide { 8 } else { 2 });
    match length {
        None => {
            w.put(1, 1);
            w.put(0, 7);
        }
        Some(len) if len >= 11 => {
            w.put(1, 1);
            w.put(len - 9, 7);
        }
        Some(len) => {
            w.put(0, 1);
            w.put(len - 2, 3);
        }
    }
}

/// HD (32-bit offsets, 8-bit RLE) SPU packet.
// One argument per SPU field keeps the fixture literal; a struct would not.
#[allow(clippy::too_many_arguments)]
fn build_hd(
    x1: u16,
    x2: u16,
    y1: u16,
    y2: u16,
    palette: &[u8],
    alpha: &[u8; 256],
    top: &[u8],
    bottom: &[u8],
) -> Vec<u8> {
    let mut ctrl = Vec::new();
    ctrl.extend_from_slice(&0u16.to_be_bytes());
    ctrl.extend_from_slice(&0u32.to_be_bytes());
    ctrl.extend_from_slice(&coords(0x85, x1, x2, y1, y2));
    ctrl.push(0x83);
    ctrl.extend_from_slice(palette);
    ctrl.push(0x84);
    ctrl.extend_from_slice(alpha);
    let offsets_at = ctrl.len();
    ctrl.extend_from_slice(&[0x86, 0, 0, 0, 0, 0, 0, 0, 0, 0xff]);

    let mut pkt = vec![0u8; 10];
    pkt.extend_from_slice(&ctrl);
    let o1 = pkt.len() as u32;
    pkt.extend_from_slice(top);
    let o2 = pkt.len() as u32;
    pkt.extend_from_slice(bottom);
    let size = pkt.len() as u32;
    pkt[2..6].copy_from_slice(&size.to_be_bytes());
    pkt[6..10].copy_from_slice(&10u32.to_be_bytes());
    let at = 10 + offsets_at;
    pkt[at + 1..at + 9].copy_from_slice(&[
        (o1 >> 24) as u8,
        (o1 >> 16) as u8,
        (o1 >> 8) as u8,
        o1 as u8,
        (o2 >> 24) as u8,
        (o2 >> 16) as u8,
        (o2 >> 8) as u8,
        o2 as u8,
    ]);
    pkt
}

fn decode(pkt: &[u8]) -> SpuResult {
    decode_spu(&mut SpuContext::default(), pkt)
}

fn expect_subtitle(pkt: &[u8]) -> (crate::spu::SpuSubtitle, bool) {
    match decode(pkt) {
        SpuResult::Subtitle { subtitle, is_menu } => (subtitle, is_menu),
        other => panic!("expected a subtitle, got {other:?}"),
    }
}

fn decoder(params: CodecParameters) -> DvdSubDecoder {
    DvdSubDecoder::new(&params).unwrap()
}

fn dvdsub_params() -> CodecParameters {
    let mut params = CodecParameters::new(CodecId::SubDvdSubtitle, MediaType::Subtitle);
    params.time_base = Rational::new(1, 90_000);
    params
}

// ---------------------------------------------------------------------------
// Reference fixtures (ground truth: FFmpeg n9.1 dvdsub decoder)
// ---------------------------------------------------------------------------

// 29-byte packet: 4x2 rect at (8, 4), top row [1,1,2,2], bottom [3,3,3,0].
const FIXTURE_2BIT: [u8; 29] = [
    0x00, 0x1d, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x03, 0x21, 0x30, 0x04, 0xff, 0xf0, 0x05, 0x00,
    0x80, 0x0b, 0x00, 0x40, 0x05, 0x06, 0x00, 0x1b, 0x00, 0x1c, 0xff, 0x9a, 0xf4,
];

#[test]
fn fixture_2bit_matches_ffmpeg() {
    let (sub, is_menu) = expect_subtitle(&FIXTURE_2BIT);
    assert!(!is_menu);
    assert_eq!((sub.start_display_time, sub.end_display_time), (0, 0));
    let rect = &sub.rects[0];
    assert_eq!((rect.x, rect.y, rect.w, rect.h), (8, 4, 4, 2));
    assert_eq!(rect.bitmap, [1, 1, 2, 2, 3, 3, 3, 0]);
    assert_eq!(
        rect.palette,
        [0x0000_0000, 0xff00_0000, 0xff7f_7f7f, 0xfffe_fefe],
        "guessed palette from FFmpeg's level map"
    );
    assert!(!rect.forced);
}

#[test]
fn fixture_crop_trims_transparent_border() {
    // Top row transparent (color 0, alpha 0), bottom row opaque (color 1).
    let pkt = Spu2 {
        top: vec![0xc4],
        bottom: vec![0xd5],
        ..Default::default()
    }
    .build();
    let mut ctx = SpuContext::default();
    let (mut sub, _) = match decode_spu(&mut ctx, &pkt) {
        SpuResult::Subtitle { subtitle, is_menu } => (subtitle, is_menu),
        other => panic!("expected a subtitle, got {other:?}"),
    };
    assert!(find_smallest_bounding_rectangle(&ctx, &mut sub.rects[0]));
    let rect = &sub.rects[0];
    assert_eq!((rect.x, rect.y, rect.w, rect.h), (0, 1, 4, 1));
    assert_eq!(rect.bitmap, [1, 1, 1, 1]);
}

#[test]
fn fixture_menu_is_forced_and_not_cropped() {
    let pkt = Spu2 {
        x1: 2,
        x2: 5,
        y1: 6,
        y2: 7,
        cmds: vec![0x00],
        ..Default::default()
    }
    .build();
    let (sub, is_menu) = expect_subtitle(&pkt);
    assert!(is_menu);
    let rect = &sub.rects[0];
    assert!(rect.forced);
    assert_eq!((rect.x, rect.y, rect.w, rect.h), (2, 6, 4, 2));
    assert_eq!(rect.bitmap, [1, 1, 1, 1, 1, 1, 1, 1]);

    // A menu subtitle skips the bounding-box crop even if rows are transparent.
    let pkt = Spu2 {
        cmds: vec![0x00],
        top: vec![0xc4],
        bottom: vec![0xd5],
        ..Default::default()
    }
    .build();
    let (sub, is_menu) = expect_subtitle(&pkt);
    assert!(is_menu);
    assert_eq!((sub.rects[0].w, sub.rects[0].h), (4, 2));
}

#[test]
fn fixture_hd_8bit_matches_ffmpeg() {
    let mut palette = Vec::with_capacity(768);
    for i in 0..256u16 {
        palette.extend_from_slice(&[(i * 3) as u8, (i * 5 + 64) as u8, (i * 11 + 32) as u8]);
    }
    let mut alpha = [0u8; 256];
    for (i, a) in alpha.iter_mut().enumerate() {
        *a = i as u8;
    }
    let mut w = BitWriter::default();
    put_run_8bit(&mut w, 5, true, Some(3));
    put_run_8bit(&mut w, 2, false, None);
    let line = w.into_bytes();
    let pkt = build_hd(1, 4, 2, 3, &palette, &alpha, &line, &line);

    let (sub, is_menu) = expect_subtitle(&pkt);
    assert!(!is_menu);
    let rect = &sub.rects[0];
    assert_eq!((rect.x, rect.y, rect.w, rect.h), (1, 2, 4, 2));
    assert_eq!(rect.palette.len(), 256);
    assert_eq!(rect.bitmap, [5, 5, 5, 2, 5, 5, 5, 2]);
    // alpha[i] = 0xff - i, entries captured from FFmpeg's decoder.
    for (i, expected) in [
        (0, 0xff00_4700),
        (2, 0xfd00_3d00),
        (5, 0xfa00_2f00),
        (9, 0xf600_1b13),
        (17, 0xee4a_00e0),
        (100, 0x9b00_6600),
        (255, 0x00a6_ff3c),
    ] {
        assert_eq!(rect.palette[i], expected, "palette[{i}]");
    }
}

// ---------------------------------------------------------------------------
// RLE details
// ---------------------------------------------------------------------------

#[test]
fn two_bit_fill_rest_of_line() {
    // 0x00 0x00: three zero nibbles end the loop with v < 4 -> fill to width.
    let pkt = Spu2 {
        x2: 3,
        top: vec![0x00, 0x00],
        bottom: vec![0xd5],
        ..Default::default()
    }
    .build();
    let (sub, _) = expect_subtitle(&pkt);
    assert_eq!(sub.rects[0].bitmap[..4], [0, 0, 0, 0]);
}

#[test]
fn rle_overrun_is_invalid() {
    // One run of length 3 in a 2-pixel-wide row: FFmpeg AVERROR_INVALIDDATA.
    let pkt = Spu2 {
        x2: 1,
        top: vec![0xd0],
        bottom: vec![0x90],
        ..Default::default()
    }
    .build();
    assert_eq!(decode(&pkt), SpuResult::Invalid);
}

#[test]
fn eight_bit_short_and_long_runs() {
    // len 2..=9 use the 3-bit form, len 11..=136 the 7-bit form.
    for (len, expected) in [(2u32, 2usize), (3, 3), (9, 9), (11, 11), (90, 90)] {
        let mut w = BitWriter::default();
        put_run_8bit(&mut w, 1, false, Some(len));
        put_run_8bit(&mut w, 2, false, None);
        let line = w.into_bytes();
        let palette = vec![0u8; 768];
        let pkt = build_hd(0, 99, 0, 1, &palette, &[0xff; 256], &line, &line);
        let (sub, _) = expect_subtitle(&pkt);
        let bitmap = &sub.rects[0].bitmap;
        assert_eq!(bitmap[..expected], vec![1u8; expected]);
        assert_eq!(bitmap[expected], 2);
    }
}

// ---------------------------------------------------------------------------
// Packet framing
// ---------------------------------------------------------------------------

#[test]
fn short_packet_is_invalid() {
    assert_eq!(decode(&[0; 9]), SpuResult::Invalid);
    assert_eq!(decode(&[]), SpuResult::Invalid);
}

#[test]
fn truncated_control_sequence_is_again() {
    // The control offset points past the available data but is still
    // within the declared size, so FFmpeg asks for more data.
    let pkt = Spu2 {
        ctrl_offset: 30,
        ..Default::default()
    }
    .build();
    assert_eq!(decode(&pkt[..20]), SpuResult::Again);
    let (sub, _) = expect_subtitle(&pkt);
    assert_eq!((sub.rects[0].w, sub.rects[0].h), (4, 2));
}

#[test]
fn cmd_pos_beyond_size_discards() {
    let mut pkt = FIXTURE_2BIT.to_vec();
    pkt[2..4].copy_from_slice(&100u16.to_be_bytes());
    assert_eq!(decode(&pkt), SpuResult::Invalid);
}

#[test]
fn split_packet_reassembles_in_decoder() {
    let spu = Spu2 {
        ctrl_offset: 30,
        ..Default::default()
    }
    .build();
    let mut dec = decoder(dvdsub_params());
    let mut pkt = Packet::from_slice(&spu[..20]);
    pkt.pts = 90_000;
    dec.send_packet(Some(&pkt)).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);

    let mut pkt = Packet::from_slice(&spu[20..]);
    pkt.pts = 91_000;
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.pts, 91_000, "pts comes from the completing packet");
    assert_eq!(frame.video().unwrap().width, 4);
    assert_eq!(frame.video().unwrap().height, 2);
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);
}

#[test]
fn oversize_reassembly_buffer_is_rejected() {
    let spu = Spu2 {
        ctrl_offset: 30,
        ..Default::default()
    }
    .build();
    let mut dec = decoder(dvdsub_params());
    // Cache a truncated SPU first.
    dec.send_packet(Some(&Packet::from_slice(&spu[..20])))
        .unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);
    // A 64 KiB packet cannot be appended to the 64 KiB reassembly buffer.
    dec.send_packet(Some(&Packet::from_slice(&vec![0u8; 0x10000])))
        .unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);
}

#[test]
fn flush_drops_pending_data() {
    let spu = Spu2 {
        ctrl_offset: 30,
        ..Default::default()
    }
    .build();
    let mut dec = decoder(dvdsub_params());
    dec.send_packet(Some(&Packet::from_slice(&spu[..20])))
        .unwrap();
    Decoder::flush(&mut dec);
    dec.send_packet(Some(&Packet::from_slice(&FIXTURE_2BIT)))
        .unwrap();
    assert!(dec.receive_frame().is_ok());
}

// ---------------------------------------------------------------------------
// Display times, multiple control sequences
// ---------------------------------------------------------------------------

#[test]
fn display_times_come_from_sequence_date() {
    // date = 90 -> (90 << 10) / 90 = 1024 ms for both 0x01 and 0x02.
    let pkt = Spu2 {
        date: 90,
        cmds: vec![0x01, 0x02],
        ..Default::default()
    }
    .build();
    let (sub, _) = expect_subtitle(&pkt);
    assert_eq!(sub.start_display_time, 1024);
    assert_eq!(sub.end_display_time, 1024);
}

/// Sequence A (date 90, cmd 0x01, rect at x=0) then sequence B (date 180,
/// cmd 0x02, rect at x=1): start/end dates persist across sequences while
/// only the last rectangle survives.
fn two_sequence_packet() -> Vec<u8> {
    let mut pkt = vec![0u8; 4];
    // Sequence A: palette, alpha, start date, rectangle at x=0.
    pkt.extend_from_slice(&90u16.to_be_bytes());
    let next_at = pkt.len();
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.push(0x01);
    pkt.extend_from_slice(&[0x03, 0x21, 0x30]);
    pkt.extend_from_slice(&[0x04, 0xff, 0xf0]);
    pkt.extend_from_slice(&coords(0x05, 0, 1, 0, 1));
    let a_offsets_at = pkt.len();
    pkt.extend_from_slice(&[0x06, 0, 0, 0, 0, 0xff]);
    // Sequence B: end date, rectangle at x=1.
    let b_start = pkt.len() as u16;
    pkt.extend_from_slice(&180u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.push(0x02);
    pkt.extend_from_slice(&coords(0x05, 1, 2, 0, 1));
    let b_offsets_at = pkt.len();
    pkt.extend_from_slice(&[0x06, 0, 0, 0, 0, 0xff]);
    // Two one-byte rows per sequence: top and bottom fields.
    let offsets: Vec<u16> = (0..4)
        .map(|_| {
            let at = pkt.len() as u16;
            pkt.push(0x90);
            at
        })
        .collect();
    pkt[next_at..next_at + 2].copy_from_slice(&b_start.to_be_bytes());
    for (i, pair) in offsets.chunks(2).enumerate() {
        let at = if i == 0 { a_offsets_at } else { b_offsets_at };
        pkt[at + 1..at + 5].copy_from_slice(&[
            (pair[0] >> 8) as u8,
            pair[0] as u8,
            (pair[1] >> 8) as u8,
            pair[1] as u8,
        ]);
    }
    let size = pkt.len() as u16;
    pkt[..2].copy_from_slice(&size.to_be_bytes());
    pkt[2..4].copy_from_slice(&4u16.to_be_bytes());
    pkt
}

#[test]
fn multiple_control_sequences_accumulate_dates_and_keep_last_rect() {
    let (sub, _) = expect_subtitle(&two_sequence_packet());
    assert_eq!(sub.start_display_time, 1024);
    assert_eq!(sub.end_display_time, 2048);
    assert_eq!(sub.rects[0].x, 1);
}

// ---------------------------------------------------------------------------
// Palette sources
// ---------------------------------------------------------------------------

#[test]
fn parse_palette_matches_ffmpeg() {
    let p = parse_palette("000000, ff0000, 00ff00, 0000ff");
    assert_eq!(p[0], 0);
    assert_eq!(p[1], 0xff_0000);
    assert_eq!(p[2], 0x00_ff00);
    assert_eq!(p[3], 0x00_00ff);
    assert_eq!(p[4..], [0u32; 12]);
    // Whitespace and 0x prefixes are accepted; empty input yields zeros.
    assert_eq!(parse_palette(" 0x10 0x20 ")[..2], [0x10, 0x20]);
    assert_eq!(parse_palette(""), [0u32; 16]);
}

#[test]
fn palette_extradata_is_used() {
    let mut params = dvdsub_params();
    params.extradata =
        b"palette: 000000, ff0000, 00ff00, 0000ff, 123456, 654321, abcdef, 010203, 111111, 222222, 333333, 444444, 555555, 666666, 777777, 888888\nsize: 720x480\n"
            .to_vec();
    let mut dec = decoder(params);
    dec.send_packet(Some(&Packet::from_slice(&FIXTURE_2BIT)))
        .unwrap();
    let frame = dec.receive_frame().unwrap();
    let video = frame.video().unwrap();
    let plane = &video.planes[0];
    let data = &plane.buffer.data()[plane.offset..];
    // colormap [0,3,1,2] over the extradata palette, alpha [0,15,15,15].
    // Row 0 is [1,1,2,2], row 1 is [3,3,3,0].
    assert_eq!(&data[..4], &[0, 0, 255, 255], "color 1 = palette[3] blue");
    assert_eq!(&data[8..12], &[255, 0, 0, 255], "color 2 = palette[1] red");
    assert_eq!(
        &data[16..20],
        &[0, 255, 0, 255],
        "color 3 = palette[2] green"
    );
    assert_eq!(&data[28..32], &[0, 0, 0, 0], "color 0 stays transparent");
}

#[test]
fn palette_option_is_used() {
    let mut params = dvdsub_params();
    params
        .options
        .set("palette", "000000, 000000, 000000, ffffff");
    let mut dec = decoder(params);
    dec.send_packet(Some(&Packet::from_slice(&FIXTURE_2BIT)))
        .unwrap();
    let frame = dec.receive_frame().unwrap();
    let video = frame.video().unwrap();
    let plane = &video.planes[0];
    let data = &plane.buffer.data()[plane.offset..];
    assert_eq!(
        &data[..4],
        &[255, 255, 255, 255],
        "color 1 = palette[3] white"
    );
}

// ---------------------------------------------------------------------------
// Decoder output
// ---------------------------------------------------------------------------

#[test]
fn rgba_frame_matches_ffmpeg_bitmap() {
    let mut dec = decoder(dvdsub_params());
    let mut pkt = Packet::from_slice(&FIXTURE_2BIT);
    pkt.pts = 1234;
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.pts, 1234);
    assert_eq!(frame.metadata.get(METADATA_X), Some("8"));
    assert_eq!(frame.metadata.get(METADATA_Y), Some("4"));
    assert_eq!(frame.metadata.get(METADATA_START_DISPLAY_TIME), Some("0"));
    assert_eq!(frame.metadata.get(METADATA_END_DISPLAY_TIME), Some("0"));
    assert_eq!(frame.metadata.get(METADATA_FORCED), None);
    assert_eq!(frame.duration, 0);

    let video = frame.video().unwrap();
    assert_eq!((video.width, video.height), (4, 2));
    let plane = &video.planes[0];
    assert_eq!(plane.linesize, 16);
    let data = &plane.buffer.data()[plane.offset..plane.offset + plane.linesize * 2];
    let expected: [[u8; 4]; 8] = [
        [0, 0, 0, 255],
        [0, 0, 0, 255],
        [127, 127, 127, 255],
        [127, 127, 127, 255],
        [254, 254, 254, 255],
        [254, 254, 254, 255],
        [254, 254, 254, 255],
        [0, 0, 0, 0],
    ];
    let expected: Vec<u8> = expected.iter().flatten().copied().collect();
    assert_eq!(data, expected);
}

#[test]
fn frame_duration_uses_stream_time_base() {
    // 1024 ms of display time in a 1/90000 stream time base.
    let mut dec = decoder(dvdsub_params());
    dec.send_packet(Some(&Packet::from_slice(&two_sequence_packet())))
        .unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.duration, 1024 * 90);
    assert_eq!(
        frame.metadata.get(METADATA_START_DISPLAY_TIME),
        Some("1024")
    );
    assert_eq!(frame.metadata.get(METADATA_END_DISPLAY_TIME), Some("2048"));
}

#[test]
fn subtitle_decoder_trait_returns_bitmap_rect() {
    let mut dec = decoder(dvdsub_params());
    let mut pkt = Packet::from_slice(&FIXTURE_2BIT);
    pkt.pts = 42;
    let sub = dec.decode(&pkt).unwrap().unwrap();
    assert_eq!(sub.pts, 42);
    assert_eq!(sub.rects.len(), 1);
    match &sub.rects[0] {
        SubtitleRect::Bitmap {
            x,
            y,
            width,
            height,
            data,
            palette,
        } => {
            assert_eq!((*x, *y, *width, *height), (8, 4, 4, 2));
            assert_eq!(data, &[1, 1, 2, 2, 3, 3, 3, 0]);
            assert_eq!(palette.len(), 4);
        }
        other => panic!("expected a bitmap rect, got {other:?}"),
    }
}

#[test]
fn forced_subs_only_keeps_only_menu_subtitles() {
    let regular = Spu2::default().build();
    let menu = Spu2 {
        cmds: vec![0x00],
        ..Default::default()
    }
    .build();

    let mut params = dvdsub_params();
    params.options.set("forced_subs_only", "1");
    let mut dec = decoder(params);
    dec.send_packet(Some(&Packet::from_slice(&regular)))
        .unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);
    dec.send_packet(Some(&Packet::from_slice(&menu))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.metadata.get(METADATA_FORCED), Some("1"));
}

#[test]
fn transparent_subtitle_is_dropped() {
    // Alpha 0 for every color: the bounding box is empty and FFmpeg drops it.
    let pkt = Spu2 {
        alpha: [0; 4],
        ..Default::default()
    }
    .build();
    let mut dec = decoder(dvdsub_params());
    dec.send_packet(Some(&Packet::from_slice(&pkt))).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), Error::Again);
}

#[test]
fn factory_is_registered() {
    let factory = oxmpeg_codec::registry::find_decoder(CodecId::SubDvdSubtitle).unwrap();
    assert_eq!(factory.descriptor().name, "dvdsub");
    assert_eq!(factory.descriptor().priority, 100);
    assert!(oxmpeg_codec::registry::find_decoder_by_name("dvdsub").is_some());
}
