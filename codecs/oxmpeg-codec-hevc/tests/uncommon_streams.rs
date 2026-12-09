//! Regression tests for uncommon-but-legal HEVC streams.
//!
//! Reference behavior is FFmpeg's, verified with the pinned debug build
//! (`/var/cache/zstd5/ffmpeg-src-w61/ffmpeg_g`):
//!
//! - `ff_hevc_decode_nal_pps` bounds tile counts only by the CTB geometry;
//!   there is no fixed `HEVC_MAX_TILE_COLUMNS`/`ROWS` cap on parsing.
//! - `map_pixel_format` accepts bit depths 8, 9, 10 and 12 for every chroma
//!   format, including monochrome (`chroma_format_idc == 0`).
//!
//! The PS-only streams below are Annex B VPS+SPS+PPS byte sequences. The mono
//! fixtures are x265 4.3 encodes of a 128x96 synthetic gradient
//! (`--input-csp i400 --output-depth {10,12}`, 3 frames); the expected
//! Adler-32 sequence is what the pinned reference prints for
//! `ffmpeg -bitexact -v error -reinit_filter 0 -noautorotate -i FILE -an -f framecrc -`.

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
// Link the decoder's `inventory` registration into this test binary.
use oxmpeg_codec_hevc as _;
use oxmpeg_codec_hevc_ps::{
    NalUnitType, Pps, SliceContext, SliceHeader, Sps, TileInfo, Vps, annex_b_split, ebsp_to_rbsp,
    map_pixel_format, parse_nal_header, parse_pps, parse_slice_header, parse_sps,
};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::{CodecId, Error};

/// 1344x64 SPS (21x1 CTBs of 64) with 21 tile columns.
const TILES_21_COLS: &str = "\
    0000000140010c01ffff014000000090000000000078f02800000001420101014000000090000000000078a002a08105\
    fe4bca88000000014401d0f18415f992";

/// 64x1472 SPS (1x23 CTBs of 64) with 23 tile rows.
const TILES_23_ROWS: &str = "\
    0000000140010c01ffff014000000090000000000078f02800000001420101014000000090000000000078a020801705\
    fe4bca88000000014401d0f1850bf992";

/// Monochrome 9-bit SPS/PPS pair.
const MONO_9BIT: &str = "\
    0000000140010c01ffff014000000090000000000078f02800000001420101014000000090000000000078c040818497\
    e4bca880000000014401d0f1819920";

/// Monochrome 10-bit SPS/PPS pair.
const MONO_10BIT: &str = "\
    0000000140010c01ffff014000000090000000000078f02800000001420101014000000090000000000078c0408184df\
    e4bca880000000014401d0f1819920";

/// Monochrome 12-bit SPS/PPS pair.
const MONO_12BIT: &str = "\
    0000000140010c01ffff014000000090000000000078f02800000001420101014000000090000000000078c040818452\
    fe4bca88000000014401d0f1819920";

/// Decode a hex string (whitespace ignored) into bytes.
fn hex_bytes(hex: &str) -> Vec<u8> {
    let digits: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    assert!(digits.len().is_multiple_of(2), "odd number of hex digits");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

/// Parse the first SPS and PPS of an Annex B stream.
fn parse_ps(data: &[u8]) -> (Sps, Pps) {
    let mut sps = None;
    for nal in annex_b_split(data) {
        let (header, ebsp) = parse_nal_header(nal).expect("NAL header");
        let rbsp = ebsp_to_rbsp(ebsp);
        match header.nal_unit_type {
            NalUnitType::Sps => {
                sps = Some(parse_sps(&rbsp, header.nuh_layer_id).expect("SPS parses"));
            }
            NalUnitType::Pps => {
                let sps = sps.take().expect("PPS before SPS");
                let pps = parse_pps(&rbsp, &sps).expect("PPS parses");
                return (sps, pps);
            }
            _ => {}
        }
    }
    panic!("stream has no SPS/PPS pair");
}

#[test]
fn tile_columns_beyond_legacy_cap_parse() {
    let (sps, pps) = parse_ps(&hex_bytes(TILES_21_COLS));
    assert_eq!((sps.ctb_width, sps.ctb_height), (21, 1));
    assert_eq!(pps.num_tile_columns, 21);
    assert_eq!(pps.num_tile_rows, 1);
    assert_eq!(pps.tile.col_bd.len(), 22);
    assert_eq!(*pps.tile.col_bd.last().unwrap(), 21);
}

#[test]
fn tile_rows_beyond_legacy_cap_parse() {
    let (sps, pps) = parse_ps(&hex_bytes(TILES_23_ROWS));
    assert_eq!((sps.ctb_width, sps.ctb_height), (1, 23));
    assert_eq!(pps.num_tile_columns, 1);
    assert_eq!(pps.num_tile_rows, 23);
    assert_eq!(pps.tile.row_bd.len(), 24);
    assert_eq!(*pps.tile.row_bd.last().unwrap(), 23);
}

#[test]
fn monochrome_high_bit_depth_sps_map_to_gray_formats() {
    assert_eq!(
        parse_ps(&hex_bytes(MONO_9BIT)).0.pix_fmt,
        Some(PixelFormat::Gray9le)
    );
    assert_eq!(
        parse_ps(&hex_bytes(MONO_10BIT)).0.pix_fmt,
        Some(PixelFormat::Gray10le)
    );
    assert_eq!(
        parse_ps(&hex_bytes(MONO_12BIT)).0.pix_fmt,
        Some(PixelFormat::Gray12le)
    );
}

#[test]
fn map_pixel_format_matches_ffmpeg_table() {
    use PixelFormat::*;
    let cases = [
        (0, 8, Gray8),
        (1, 8, Yuv420p),
        (2, 8, Yuv422p),
        (3, 8, Yuv444p),
        (0, 9, Gray9le),
        (1, 9, Yuv420p9le),
        (2, 9, Yuv422p9le),
        (3, 9, Yuv444p9le),
        (0, 10, Gray10le),
        (1, 10, Yuv420p10le),
        (2, 10, Yuv422p10le),
        (3, 10, Yuv444p10le),
        (0, 12, Gray12le),
        (1, 12, Yuv420p12le),
        (2, 12, Yuv422p12le),
        (3, 12, Yuv444p12le),
    ];
    for (chroma, depth, want) in cases {
        assert_eq!(
            map_pixel_format(chroma, depth),
            Some(want),
            "chroma={chroma} depth={depth}"
        );
    }
    // FFmpeg's map_pixel_format rejects every other bit depth.
    for depth in [0, 7, 11, 13, 14, 16] {
        for chroma in 0..=3 {
            assert_eq!(
                map_pixel_format(chroma, depth),
                Option::None,
                "chroma={chroma} depth={depth}"
            );
        }
    }
}

/// FFmpeg's non-standard Adler-32 (initial checksum 0, i.e. s1 = s2 = 0).
fn framecrc_adler32(data: &[u8]) -> u32 {
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 = s1.wrapping_add(u32::from(b));
            s2 = s2.wrapping_add(s1);
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    (s2 << 16) | s1
}

/// Split an Annex B stream into access units: a new unit starts at each VCL
/// NAL after the first one (these fixtures code one slice NAL per picture).
fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut saw_vcl = false;
    for nal in annex_b_split(data) {
        let (header, _) = parse_nal_header(nal).expect("NAL header");
        let is_vcl = header.nal_unit_type.is_vcl();
        if is_vcl && saw_vcl {
            units.push(std::mem::take(&mut current));
            saw_vcl = false;
        }
        saw_vcl |= is_vcl;
        // annex_b_split yields NAL payloads without their start codes.
        current.extend_from_slice(&[0, 0, 0, 1]);
        current.extend_from_slice(nal);
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}

fn decode_frames(data: &[u8]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("open HEVC decoder");
    // Feed one access unit per packet; the parameter sets travel in-band with
    // the first one, like the HEVC demuxer's packet stream.
    for (i, au) in access_units(data).into_iter().enumerate() {
        let mut packet = Packet::from_slice(&au);
        packet.pts = i as i64;
        decoder.send_packet(Some(&packet)).expect("send packet");
    }
    decoder.send_packet(None).expect("drain");
    let mut frames = Vec::new();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("decoder error: {e}"),
        }
    }
    frames
}

/// Adler-32 of the tightly packed single luma plane, as rawvideo would write it.
fn gray_crc(frame: &Frame, bytes_per_sample: usize) -> u32 {
    let video = frame.video().expect("video frame");
    let width = video.width as usize;
    let height = video.height as usize;
    let plane = &video.planes[0];
    let data = plane.buffer.data();
    let row_bytes = width * bytes_per_sample;
    let mut raw = Vec::with_capacity(row_bytes * height);
    for y in 0..height {
        let start = plane.offset + y * plane.linesize;
        raw.extend_from_slice(&data[start..start + row_bytes]);
    }
    framecrc_adler32(&raw)
}

/// Minimal MSB-first bit writer for hand-built slice header RBSPs.
#[derive(Default)]
struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    fn bit(&mut self, value: bool) {
        self.bits.push(value);
    }

    fn write_bits(&mut self, value: u32, count: u32) {
        for i in (0..count).rev() {
            self.bit((value >> i) & 1 != 0);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = value + 1;
        let len = 32 - code.leading_zeros();
        for _ in 1..len {
            self.bit(false);
        }
        self.write_bits(code, len);
    }

    /// `alignment_bit_equal_to_one` followed by zero bits to a byte boundary.
    fn align_one(&mut self) {
        self.bit(true);
        while !self.bits.len().is_multiple_of(8) {
            self.bit(false);
        }
    }

    fn bytes(&self) -> Vec<u8> {
        assert!(self.bits.len().is_multiple_of(8));
        self.bits
            .chunks(8)
            .map(|chunk| chunk.iter().fold(0u8, |acc, &b| (acc << 1) | u8::from(b)))
            .collect()
    }
}

/// A dependent slice segment must re-read its entry point offsets into a fresh
/// array, like FFmpeg's `av_freep` + `av_malloc_array` in `hls_slice_header`. A
/// cloned previous header must not leak its offsets into the new segment.
#[test]
fn dependent_slice_segment_resets_entry_point_offsets() {
    let sps = Sps {
        ctb_width: 8,
        ctb_height: 8,
        ctb_size: 64,
        ..Sps::default()
    };
    let pps = Pps {
        tiles_enabled_flag: true,
        dependent_slice_segments_enabled_flag: true,
        tile: TileInfo {
            ctb_addr_rs_to_ts: (0..64).collect(),
            ..TileInfo::default()
        },
        ..Pps::default()
    };
    let vps = Vps::default();

    let prev = SliceHeader {
        num_entry_point_offsets: 2,
        entry_point_offset: vec![10, 20],
        ..SliceHeader::default()
    };

    // first_slice_in_pic_flag=0, pps_id=0, dependent_slice_segment_flag=1,
    // slice_segment_addr=5 (6 address bits for 8x8 CTBs),
    // num_entry_point_offsets=1, offset_len=5, offset value 3.
    let mut w = BitWriter::default();
    w.bit(false);
    w.ue(0);
    w.bit(true);
    w.write_bits(5, 6);
    w.ue(1);
    w.ue(4);
    w.write_bits(3, 5);
    w.align_one();

    let ctx = SliceContext {
        nal_unit_type: NalUnitType::TrailR,
        nuh_layer_id: 0,
        poc_tid0: 0,
        last_eos: false,
        slice_initialized: true,
        vps: &vps,
        sps: &sps,
        pps: &pps,
        prev_sh: Some(&prev),
    };
    let sh = parse_slice_header(&w.bytes(), &ctx).expect("dependent segment parses");
    assert_eq!(sh.num_entry_point_offsets, 1);
    assert_eq!(sh.entry_point_offset, vec![4]);
}

#[test]
fn monochrome_10bit_decodes_like_ffmpeg() {
    let frames = decode_frames(include_bytes!("fixtures/gray10_128x96.hevc"));
    let expected = [0xf19f_2ee4_u32, 0xd3d2_3177, 0x6e96_1b4d];
    assert_eq!(frames.len(), expected.len());
    for (frame, want) in frames.iter().zip(expected) {
        let video = frame.video().expect("video frame");
        assert_eq!(video.format, PixelFormat::Gray10le);
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(gray_crc(frame, 2), want);
    }
}

#[test]
fn monochrome_12bit_decodes_like_ffmpeg() {
    let frames = decode_frames(include_bytes!("fixtures/gray12_128x96.hevc"));
    let expected = [0x95af_49c7_u32, 0x7300_4c68, 0xa6a2_5dd3];
    assert_eq!(frames.len(), expected.len());
    for (frame, want) in frames.iter().zip(expected) {
        let video = frame.video().expect("video frame");
        assert_eq!(video.format, PixelFormat::Gray12le);
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(gray_crc(frame, 2), want);
    }
}
