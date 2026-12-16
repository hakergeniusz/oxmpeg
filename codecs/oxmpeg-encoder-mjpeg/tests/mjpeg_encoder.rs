//! Baseline structure and plumbing tests for the MJPEG encoder.
//!
//! Decode-oracle PSNR validation against system FFmpeg lives outside the
//! test suite (Cargo tests must not depend on a system ffmpeg); see the
//! validation notes in the crate docs / commit report.

use mjpeg_native::{HuffTable, HuffmanMode, MjpegEncoder, encode_still, encode_still_with_huffman};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::PacketFlags;
use oxmpeg_core::pixel_format::PixelFormat;

fn plane_dims(format: PixelFormat, w: u32, h: u32) -> Vec<(u32, u32)> {
    match format {
        PixelFormat::Gray8 => vec![(w, h)],
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => vec![(w, h), (w, h), (w, h)],
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => {
            vec![(w, h), (w.div_ceil(2), h), (w.div_ceil(2), h)]
        }
        _ => vec![
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ],
    }
}

fn test_frame(w: u32, h: u32, format: PixelFormat) -> Frame {
    let mut frame = Frame::new_video(w, h, format);
    let video = frame.video_mut().unwrap();
    for (plane_idx, (pw, ph)) in plane_dims(format, w, h).into_iter().enumerate() {
        let mut data = Vec::with_capacity((pw * ph) as usize);
        for y in 0..ph {
            for x in 0..pw {
                let gradient = (x * 3 + y * 5 + plane_idx as u32 * 41) % 256;
                let checker = if ((x / 8) + (y / 8)) % 2 == 0 { 16 } else { 0 };
                data.push((gradient + checker).min(255) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: pw as usize,
        });
    }
    frame
}

fn builder(format: PixelFormat) -> EncoderBuilder {
    let mut b = EncoderBuilder::new(CodecId::Mjpeg, MediaType::Video);
    b.pixel_format = format;
    b
}

/// Parsed JPEG segments: (marker, payload) excluding the length field.
fn segments(data: &[u8]) -> Vec<(u8, Vec<u8>)> {
    assert_eq!(&data[0..2], &[0xff, 0xd8], "must start with SOI");
    let mut out = Vec::new();
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        assert_eq!(data[pos], 0xff, "marker prefix at {pos}");
        let marker = data[pos + 1];
        if marker == 0xd9 {
            break;
        }
        if marker == 0xda {
            break;
        }
        let len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        assert!(len >= 2);
        out.push((marker, data[pos + 4..pos + 2 + len].to_vec()));
        pos += 2 + len;
    }
    out
}

fn segment(segs: &[(u8, Vec<u8>)], marker: u8) -> &[u8] {
    &segs
        .iter()
        .find(|(m, _)| *m == marker)
        .expect("segment present")
        .1
}

fn scan_start(data: &[u8]) -> usize {
    // SOS segment: walk headers the same way `segments` does.
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        let marker = data[pos + 1];
        let len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        if marker == 0xda {
            assert_eq!(data[pos], 0xff);
            return pos + 2 + len;
        }
        pos += 2 + len;
    }
    panic!("SOS not found");
}

#[test]
fn encodes_420_with_expected_header() {
    let frame = test_frame(37, 23, PixelFormat::Yuv420p);
    let mut enc = MjpegEncoder::new(&builder(PixelFormat::Yuv420p)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    let packet = enc.receive_packet().unwrap();
    let data = packet.data.data();
    assert!(packet.flags.contains(PacketFlags::KEY));
    assert_eq!(&data[data.len() - 2..], &[0xff, 0xd9], "ends with EOI");

    let segs = segments(data);
    // SOF0: precision, height, width of the *source* (odd sizes are padded
    // only inside MCUs), component count, then per-component specs.
    let sof = segment(&segs, 0xc0);
    assert_eq!(sof[0], 8);
    assert_eq!(u16::from_be_bytes([sof[1], sof[2]]), 23);
    assert_eq!(u16::from_be_bytes([sof[3], sof[4]]), 37);
    assert_eq!(sof[5], 3);
    assert_eq!(&sof[6..9], &[1, 0x22, 0]);
    assert_eq!(&sof[9..12], &[2, 0x11, 1]);
    assert_eq!(&sof[12..15], &[3, 0x11, 1]);
    assert!(segment(&segs, 0xdb).len() == 2 * 65);
    assert!(!segment(&segs, 0xc4).is_empty());
}

#[test]
fn sampling_factors_per_format() {
    let cases = [
        (PixelFormat::Yuv422p, [0x22u8, 0x12, 0x12]),
        (PixelFormat::Yuv444p, [0x12u8, 0x12, 0x12]),
    ];
    for (format, sampling) in cases {
        let frame = test_frame(16, 16, format);
        let data = encode_still(&frame, 90).unwrap();
        let segs = segments(&data);
        let sof = segment(&segs, 0xc0);
        for (i, &expect) in sampling.iter().enumerate() {
            assert_eq!(sof[7 + i * 3], expect, "{format:?} component {i}");
        }
    }
}

#[test]
fn gray8_is_single_component() {
    let frame = test_frame(17, 9, PixelFormat::Gray8);
    let data = encode_still(&frame, 90).unwrap();
    let segs = segments(&data);
    let sof = segment(&segs, 0xc0);
    assert_eq!(sof[5], 1);
    assert_eq!(&sof[6..9], &[1, 0x11, 0]);
    // One quantisation table and two Huffman tables only.
    assert_eq!(segment(&segs, 0xdb).len(), 65);
}

#[test]
fn entropy_data_has_ff_stuffing() {
    let frame = test_frame(64, 64, PixelFormat::Yuv420p);
    let data = encode_still(&frame, 100).unwrap();
    let start = scan_start(&data);
    let scan = &data[start..data.len() - 2];
    assert!(!scan.is_empty());
    let mut i = 0;
    while i < scan.len() {
        if scan[i] == 0xff {
            assert_eq!(scan.get(i + 1), Some(&0x00), "unstuffed 0xff at scan {i}");
            i += 2;
        } else {
            i += 1;
        }
    }
}

#[test]
fn dqt_at_quality_100_is_all_ones() {
    let frame = test_frame(16, 16, PixelFormat::Yuv420p);
    let data = encode_still(&frame, 100).unwrap();
    let segs = segments(&data);
    let dqt = segment(&segs, 0xdb);
    assert_eq!(dqt[0], 0x00);
    assert!(dqt[1..65].iter().all(|&v| v == 1));
    assert_eq!(dqt[65], 0x01);
    assert!(dqt[66..].iter().all(|&v| v == 1));
}

#[test]
fn pump_preserves_timestamps_and_drains() {
    let mut enc = MjpegEncoder::new(&builder(PixelFormat::Yuv420p)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Again);
    let mut first = test_frame(16, 16, PixelFormat::Yuv420p);
    first.pts = 10;
    first.duration = 1;
    let mut second = test_frame(16, 16, PixelFormat::Yuv420p);
    second.pts = 11;
    enc.send_frame(Some(&first)).unwrap();
    enc.send_frame(Some(&second)).unwrap();
    enc.send_frame(None).unwrap();
    let p1 = enc.receive_packet().unwrap();
    let p2 = enc.receive_packet().unwrap();
    assert_eq!((p1.pts, p1.dts), (10, 10));
    assert_eq!((p2.pts, p2.dts), (11, 11));
    assert!(p1.data.data().starts_with(&[0xff, 0xd8]));
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    // Flush resets the draining state.
    enc.flush();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Again);
}

#[test]
fn quality_option_resolution() {
    let enc = MjpegEncoder::new(&builder(PixelFormat::Yuv420p)).unwrap();
    assert_eq!(enc.quality(), mjpeg_native::DEFAULT_QUALITY);

    let mut b = builder(PixelFormat::Yuv420p);
    b.options.set("quality", "25");
    assert_eq!(MjpegEncoder::new(&b).unwrap().quality(), 25);

    // FFmpeg qscale: 1 = best ... 31 = worst; 16 maps to 50.5 -> 51.
    let mut b = builder(PixelFormat::Yuv420p);
    b.options.set("q:v", "16");
    b.options.set("qp", "16");
    assert_eq!(MjpegEncoder::new(&b).unwrap().quality(), 51);

    let mut b = builder(PixelFormat::Yuv420p);
    b.options.set("quality", "0");
    assert!(MjpegEncoder::new(&b).is_err());
    let mut b = builder(PixelFormat::Yuv420p);
    b.options.set("quality", "101");
    assert!(MjpegEncoder::new(&b).is_err());
}

#[test]
fn huffman_option_resolution() {
    // Absent option: optimised tables are the default.
    let enc = MjpegEncoder::new(&builder(PixelFormat::Yuv420p)).unwrap();
    assert_eq!(enc.huffman_mode(), HuffmanMode::Optimized);

    for spelling in ["optimal", "optimized", "1"] {
        let mut b = builder(PixelFormat::Yuv420p);
        b.options.set("huffman", spelling);
        assert_eq!(
            MjpegEncoder::new(&b).unwrap().huffman_mode(),
            HuffmanMode::Optimized,
            "{spelling}"
        );
    }
    // FFmpeg spellings for its default (standard Annex K) tables, plus
    // the explicit name, select standard mode for A/B comparison.
    for spelling in ["standard", "default", "0"] {
        let mut b = builder(PixelFormat::Yuv420p);
        b.options.set("huffman", spelling);
        assert_eq!(
            MjpegEncoder::new(&b).unwrap().huffman_mode(),
            HuffmanMode::Standard,
            "{spelling}"
        );
    }
    let mut b = builder(PixelFormat::Yuv420p);
    b.options.set("huffman", "bogus");
    assert!(MjpegEncoder::new(&b).is_err());
}

/// Parse the DHT segment into (table id, bits with index 0 unused,
/// symbols in canonical order) entries.
fn dht_tables(data: &[u8]) -> Vec<(u8, [u8; 17], Vec<u8>)> {
    let segs = segments(data);
    let payload = segment(&segs, 0xc4);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < payload.len() {
        let id = payload[i];
        let mut bits = [0u8; 17];
        bits[1..].copy_from_slice(&payload[i + 1..i + 17]);
        let n: usize = bits[1..].iter().map(|&b| b as usize).sum();
        let vals = payload[i + 17..i + 17 + n].to_vec();
        out.push((id, bits, vals));
        i += 17 + n;
    }
    out
}

fn assert_valid_dht_table(bits: &[u8; 17], vals: &[u8]) {
    assert_eq!(
        bits[1..].iter().map(|&b| b as usize).sum::<usize>(),
        vals.len(),
        "counts must sum to the symbol count"
    );
    let mut kraft: u32 = 0;
    for (len, &count) in bits.iter().enumerate().skip(1) {
        kraft += u32::from(count) << (16 - len);
    }
    assert!(kraft <= 1u32 << 16, "kraft {kraft} exceeds 1");
    let table = HuffTable::new(bits, vals);
    for &sym in vals {
        let len = table.sizes[sym as usize];
        assert!((1..=16).contains(&len), "symbol {sym:#x} uncoded");
        assert_ne!(
            u32::from(table.codes[sym as usize]),
            (1u32 << len) - 1,
            "all-ones codeword for {sym:#x}"
        );
    }
    for (i, &a) in vals.iter().enumerate() {
        for &b in &vals[i + 1..] {
            let (la, lb) = (
                table.sizes[a as usize] as u32,
                table.sizes[b as usize] as u32,
            );
            let (ca, cb) = (
                table.codes[a as usize] as u32,
                table.codes[b as usize] as u32,
            );
            if la <= lb {
                assert_ne!(ca, cb >> (lb - la), "prefix clash {a:#x}/{b:#x}");
            } else {
                assert_ne!(cb, ca >> (la - lb), "prefix clash {a:#x}/{b:#x}");
            }
        }
    }
}

#[test]
fn optimized_and_standard_modes_share_quantisation() {
    let frame = test_frame(64, 64, PixelFormat::Yuv420p);
    let optimized = encode_still_with_huffman(&frame, 90, HuffmanMode::Optimized).unwrap();
    let standard = encode_still_with_huffman(&frame, 90, HuffmanMode::Standard).unwrap();
    let (opt_segs, std_segs) = (segments(&optimized), segments(&standard));
    // Only entropy coding may differ: quantisation tables, frame
    // header and scan header are byte-identical between the modes.
    assert_eq!(segment(&opt_segs, 0xdb), segment(&std_segs, 0xdb));
    assert_eq!(segment(&opt_segs, 0xc0), segment(&std_segs, 0xc0));
    assert_ne!(segment(&opt_segs, 0xc4), segment(&std_segs, 0xc4));
    assert!(
        optimized.len() < standard.len(),
        "optimised {} must beat standard {}",
        optimized.len(),
        standard.len()
    );
    for (_, bits, vals) in dht_tables(&optimized) {
        assert_valid_dht_table(&bits, &vals);
    }
}

#[test]
fn optimized_dht_is_valid_for_gray_and_odd_sizes() {
    let frame = test_frame(17, 9, PixelFormat::Gray8);
    let data = encode_still_with_huffman(&frame, 75, HuffmanMode::Optimized).unwrap();
    let tables = dht_tables(&data);
    assert_eq!(
        tables.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
        vec![0x00, 0x10]
    );
    for (_, bits, vals) in &tables {
        assert_valid_dht_table(bits, vals);
    }
}

fn constant_frame(w: u32, h: u32, format: PixelFormat, value: u8) -> Frame {
    let mut frame = Frame::new_video(w, h, format);
    let video = frame.video_mut().unwrap();
    for (pw, ph) in plane_dims(format, w, h) {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&vec![value; (pw * ph) as usize]),
            offset: 0,
            linesize: pw as usize,
        });
    }
    frame
}

#[test]
fn flat_frame_uses_single_symbol_tables() {
    // A constant frame quantises to all-zero coefficients: DC
    // differences are all category 0 and every AC symbol is EOB, so
    // both optimised tables collapse to a single 1-bit code.
    let frame = constant_frame(16, 16, PixelFormat::Gray8, 128);
    let data = encode_still_with_huffman(&frame, 90, HuffmanMode::Optimized).unwrap();
    let tables = dht_tables(&data);
    assert_eq!(tables.len(), 2);
    for (_, bits, vals) in &tables {
        assert_valid_dht_table(bits, vals);
        assert_eq!(vals, &vec![0x00]);
        assert_eq!(bits[1], 1, "single code of length 1");
        assert_eq!(bits[2..].iter().sum::<u8>(), 0);
    }
    // And the standard mode still encodes the same flat frame.
    let standard = encode_still_with_huffman(&frame, 90, HuffmanMode::Standard).unwrap();
    assert!(standard.len() > data.len());
}

#[test]
fn unsupported_formats_are_rejected() {
    assert!(MjpegEncoder::new(&builder(PixelFormat::Rgb24)).is_err());
    // Builder/frame format disagreement.
    let mut enc = MjpegEncoder::new(&builder(PixelFormat::Yuv444p)).unwrap();
    let frame = test_frame(16, 16, PixelFormat::Yuv420p);
    assert!(enc.send_frame(Some(&frame)).is_err());
    // Zero-sized frame.
    let mut enc = MjpegEncoder::new(&builder(PixelFormat::Yuv420p)).unwrap();
    let frame = Frame::new_video(0, 0, PixelFormat::Yuv420p);
    assert!(enc.send_frame(Some(&frame)).is_err());
}

#[test]
fn registry_finds_mjpeg_by_name_and_id() {
    let by_name = oxmpeg_codec::registry::find_encoder_by_name("mjpeg").expect("mjpeg encoder");
    assert_eq!(by_name.descriptor().codec_id, CodecId::Mjpeg);
    assert!(
        by_name
            .descriptor()
            .supported_pixel_formats
            .contains(&PixelFormat::Yuv422p)
    );
    let by_id = oxmpeg_codec::registry::find_encoder(CodecId::Mjpeg).expect("by codec id");
    assert_eq!(by_id.descriptor().name, "mjpeg");
    // The `jpeg` alias resolves at the CodecId level (FFmpeg has no
    // separate jpeg encoder; `-c:v jpeg` selects mjpeg).
    assert_eq!(CodecId::from_name("jpeg"), Some(CodecId::Mjpeg));
}

#[test]
fn packets_are_complete_stills() {
    for format in [
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Gray8,
    ] {
        let frame = test_frame(31, 17, format);
        let data = encode_still(&frame, 75).unwrap();
        assert!(data.starts_with(&[0xff, 0xd8]), "{format:?}");
        assert!(data.ends_with(&[0xff, 0xd9]), "{format:?}");
        assert!(data.len() > 100, "{format:?}");
    }
}
