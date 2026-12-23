// Fixture-driven parity tests: every fixture is a real BMP plus the raw
// planes FFmpeg's decoder produced for it (captured with
// `ffmpeg -i <file> -f rawvideo -pix_fmt <native> -`). The decoder must
// reproduce those bytes exactly.
use super::*;
use std::path::PathBuf;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read_fixture(name: &str, ext: &str) -> Vec<u8> {
    let path = data_dir().join(format!("{name}.{ext}"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

struct Fixture {
    name: &'static str,
    format: PixelFormat,
    width: u32,
    height: u32,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "24bit_bgr24",
        format: PixelFormat::Bgr24,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "32bit_bgra",
        format: PixelFormat::Bgra,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "16bit_rgb555_enc",
        format: PixelFormat::Rgb555,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "16bit_rgb565_enc",
        format: PixelFormat::Rgb565,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "16bit_rgb444_enc",
        format: PixelFormat::Rgb444,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "8bit_pal256_enc",
        format: PixelFormat::Pal8,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "1bit_pal_enc",
        format: PixelFormat::Pal8,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "8bit_rgb8_enc",
        format: PixelFormat::Pal8,
        width: 7,
        height: 5,
    },
    Fixture {
        name: "8bit_pal8_enc",
        format: PixelFormat::Pal8,
        width: 16,
        height: 16,
    },
    Fixture {
        name: "crafted_1bit",
        format: PixelFormat::Pal8,
        width: 9,
        height: 2,
    },
    Fixture {
        name: "crafted_4bit",
        format: PixelFormat::Pal8,
        width: 9,
        height: 3,
    },
    Fixture {
        name: "crafted_8bit_clrused",
        format: PixelFormat::Pal8,
        width: 5,
        height: 2,
    },
    Fixture {
        name: "crafted_8bit_gray",
        format: PixelFormat::Gray8,
        width: 5,
        height: 3,
    },
    Fixture {
        name: "crafted_24bit_topdown",
        format: PixelFormat::Bgr24,
        width: 7,
        height: 4,
    },
    Fixture {
        name: "crafted_32bit_zeroalpha",
        format: PixelFormat::Bgrx,
        width: 4,
        height: 2,
    },
    Fixture {
        name: "crafted_32bit_alpha",
        format: PixelFormat::Bgra,
        width: 4,
        height: 2,
    },
    Fixture {
        name: "crafted_32bit_bitfields40",
        format: PixelFormat::Bgrx,
        width: 4,
        height: 2,
    },
    Fixture {
        name: "crafted_32bit_bitfields108_alpha",
        format: PixelFormat::Abgr,
        width: 3,
        height: 2,
    },
    Fixture {
        name: "crafted_32bit_bitfields108_noalpha",
        format: PixelFormat::Rgbx,
        width: 3,
        height: 2,
    },
    Fixture {
        name: "crafted_16bit_rgb555",
        format: PixelFormat::Rgb555,
        width: 5,
        height: 2,
    },
    Fixture {
        name: "crafted_16bit_565",
        format: PixelFormat::Rgb565,
        width: 5,
        height: 2,
    },
    Fixture {
        name: "crafted_os2v1",
        format: PixelFormat::Pal8,
        width: 5,
        height: 2,
    },
    Fixture {
        name: "crafted_rle8",
        format: PixelFormat::Pal8,
        width: 6,
        height: 4,
    },
    Fixture {
        name: "crafted_rle8_topdown",
        format: PixelFormat::Pal8,
        width: 6,
        height: 2,
    },
    Fixture {
        name: "crafted_rle4",
        format: PixelFormat::Pal8,
        width: 6,
        height: 3,
    },
    Fixture {
        name: "crafted_rle4_topdown",
        format: PixelFormat::Pal8,
        width: 6,
        height: 3,
    },
    Fixture {
        name: "crafted_8bit_pal3",
        format: PixelFormat::Pal8,
        width: 5,
        height: 2,
    },
];

/// Plane bytes of a decoded frame, concatenated in FFmpeg rawvideo order.
fn planes_bytes(frame: &Frame) -> Vec<u8> {
    let video = frame.video().unwrap();
    let mut out = Vec::new();
    for plane in &video.planes {
        let data = plane.buffer.data();
        if video.format == PixelFormat::Pal8 && out.is_empty() {
            // Index plane: rows are tightly packed at `linesize`.
            let rows = video.height as usize;
            out.extend_from_slice(&data[plane.offset..plane.offset + rows * plane.linesize]);
        } else {
            out.extend_from_slice(&data[plane.offset..]);
        }
    }
    out
}

#[test]
fn decode_matches_ffmpeg_raw_output() {
    for fx in FIXTURES {
        let bmp = read_fixture(fx.name, "bmp");
        let expected = read_fixture(fx.name, "raw");
        let frame = decode_bmp(&bmp).unwrap_or_else(|e| panic!("{}: decode failed: {e}", fx.name));
        let video = frame.video().unwrap();
        assert_eq!(video.format, fx.format, "{}: pixel format", fx.name);
        assert_eq!(video.width, fx.width, "{}: width", fx.name);
        assert_eq!(video.height, fx.height, "{}: height", fx.name);
        let got = planes_bytes(&frame);
        assert_eq!(
            got.len(),
            expected.len(),
            "{}: plane bytes (format {:?})",
            fx.name,
            video.format
        );
        assert!(
            got == expected,
            "{}: decoded pixels differ from ffmpeg raw output (first diff at {:?})",
            fx.name,
            got.iter().zip(&expected).position(|(a, b)| a != b)
        );
    }
}

// ---------------------------------------------------------------------------
// Hand-built files for header edge cases
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BmpSpec {
    width: i32,
    height: i32,
    depth: u16,
    compression: u32,
    ihsize: u32,
    palette: Vec<u8>,
    masks: Option<[u32; 3]>,
    alpha_mask: Option<u32>,
    data: Vec<u8>,
    clr_used: u32,
}

impl BmpSpec {
    fn new(width: i32, height: i32, depth: u16, data: Vec<u8>) -> Self {
        Self {
            width,
            height,
            depth,
            compression: 0,
            ihsize: 40,
            palette: Vec::new(),
            masks: None,
            alpha_mask: None,
            data,
            clr_used: 0,
        }
    }

    fn build(&self) -> Vec<u8> {
        let mut info = Vec::new();
        info.extend_from_slice(&self.ihsize.to_le_bytes());
        info.extend_from_slice(&self.width.to_le_bytes());
        info.extend_from_slice(&self.height.to_le_bytes());
        info.extend_from_slice(&1u16.to_le_bytes());
        info.extend_from_slice(&self.depth.to_le_bytes());
        info.extend_from_slice(&self.compression.to_le_bytes());
        info.extend_from_slice(&0u32.to_le_bytes()); // biSizeImage
        info.extend_from_slice(&0u32.to_le_bytes()); // biXPelsPerMeter
        info.extend_from_slice(&0u32.to_le_bytes()); // biYPelsPerMeter
        info.extend_from_slice(&self.clr_used.to_le_bytes());
        info.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
        if let Some(masks) = self.masks {
            for m in masks {
                info.extend_from_slice(&m.to_le_bytes());
            }
        }
        if let Some(a) = self.alpha_mask {
            info.extend_from_slice(&a.to_le_bytes());
        }
        // Pad the information header to its declared size.
        while info.len() < self.ihsize as usize {
            info.push(0);
        }
        let off = 14 + info.len() + self.palette.len();
        let total = off + self.data.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(off as u32).to_le_bytes());
        out.extend_from_slice(&info);
        out.extend_from_slice(&self.palette);
        out.extend_from_slice(&self.data);
        out
    }
}

#[test]
fn rejects_invalid_headers() {
    assert!(decode_bmp(b"not a bmp").is_err());
    // magic
    let mut bad = BmpSpec::new(2, 2, 24, vec![0; 16]).build();
    bad[0] = b'X';
    assert!(decode_bmp(&bad).is_err());
    // truncated pixel data
    let full = BmpSpec::new(4, 4, 24, vec![0; 48]).build();
    assert!(decode_bmp(&full[..full.len() - 10]).is_err());
    // zero width
    assert!(decode_bmp(&BmpSpec::new(0, 2, 24, vec![0; 8]).build()).is_err());
    // absurd dimensions must be rejected before any allocation
    assert!(decode_bmp(&BmpSpec::new(0x7FFF_FFFF, 0x7FFF_FFFF, 32, vec![0; 64]).build()).is_err());
    // unsupported depth
    assert!(decode_bmp(&BmpSpec::new(2, 2, 2, vec![0; 8]).build()).is_err());
    // 1-bit without palette
    assert!(decode_bmp(&BmpSpec::new(8, 1, 1, vec![0; 4]).build()).is_err());
    // unsupported info header size
    let mut spec = BmpSpec::new(2, 2, 24, vec![0; 16]);
    spec.ihsize = 99;
    assert!(decode_bmp(&spec.build()).is_err());
    // unknown bitfields
    let mut spec = BmpSpec::new(2, 1, 32, vec![0; 8]);
    spec.compression = BMP_BITFIELDS;
    spec.masks = Some([0x123, 0x456, 0x789]);
    assert!(decode_bmp(&spec.build()).is_err());
    // palette that does not fit
    let mut spec = BmpSpec::new(2, 1, 8, vec![0; 4]);
    spec.palette = vec![0, 0];
    spec.clr_used = 1;
    assert!(decode_bmp(&spec.build()).is_err());
}

#[test]
fn decodes_missing_line_alignment() {
    // width 2 at 24bpp: aligned row is 8 bytes, but only 6 are present per row.
    let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let bmp = BmpSpec::new(2, 2, 24, data).build();
    let frame = decode_bmp(&bmp).unwrap();
    let video = frame.video().unwrap();
    assert_eq!(video.format, PixelFormat::Bgr24);
    let plane = video.planes[0].buffer.data();
    // Bottom-up: file row 0 is the bottom row.
    assert_eq!(&plane[0..6], &[7, 8, 9, 10, 11, 12]);
    assert_eq!(&plane[6..12], &[1, 2, 3, 4, 5, 6]);
}

#[test]
fn decodes_rle_with_delta_and_absolute_runs() {
    // The crafted_rle8 fixture uses runs, absolute mode, a delta escape and
    // EOL/EOP; the fixture comparison already covers exact pixels. Here we
    // additionally check that the skipped area stays zero.
    let bmp = read_fixture("crafted_rle8", "bmp");
    let frame = decode_bmp(&bmp).unwrap();
    let video = frame.video().unwrap();
    let plane = video.planes[0].buffer.data();
    // Top row: x0..x3 skipped by the delta -> zero; x4,x5 = 5.
    assert_eq!(&plane[0..6], &[0, 0, 0, 0, 5, 5]);
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

fn frame_with(format: PixelFormat, w: u32, h: u32, planes: Vec<(Vec<u8>, usize)>) -> Frame {
    let mut f = Frame::new_video(w, h, format);
    let v = f.video_mut().unwrap();
    for (data, linesize) in planes {
        v.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize,
        });
    }
    f
}

#[test]
fn encodes_exactly_like_ffmpeg() {
    // Decode an FFmpeg-encoded file, re-encode it with our encoder and expect
    // the original bytes back. This holds only for formats where the decoder
    // output equals the encoder input (no palette expansion, no BGR0 probe).
    for name in [
        "24bit_bgr24",
        "32bit_bgra",
        "16bit_rgb555_enc",
        "16bit_rgb565_enc",
        "16bit_rgb444_enc",
        "8bit_pal256_enc",
        "8bit_rgb8_enc",
        "8bit_pal8_enc",
    ] {
        let bmp = read_fixture(name, "bmp");
        let frame = decode_bmp(&bmp).unwrap();
        let encoded = encode_bmp(&frame).unwrap();
        assert!(
            encoded == bmp,
            "{name}: encoder output differs from ffmpeg (len {} vs {})",
            encoded.len(),
            bmp.len()
        );
    }
}

#[test]
fn encodes_bgr24_header_and_rows() {
    // 3x2 bgr24: row 0 (top) is red-ish, row 1 is blue-ish.
    let data = vec![
        0, 0, 255, 0, 255, 0, 255, 0, 0, // top row
        10, 20, 30, 40, 50, 60, 70, 80, 90, // bottom row
    ];
    let f = frame_with(PixelFormat::Bgr24, 3, 2, vec![(data.clone(), 9)]);
    let bmp = encode_bmp(&f).unwrap();
    assert_eq!(&bmp[0..2], b"BM");
    let file_size = u32::from_le_bytes(bmp[2..6].try_into().unwrap());
    assert_eq!(file_size as usize, bmp.len());
    let off = u32::from_le_bytes(bmp[10..14].try_into().unwrap());
    assert_eq!(off, 54);
    assert_eq!(u32::from_le_bytes(bmp[14..18].try_into().unwrap()), 40);
    assert_eq!(i32::from_le_bytes(bmp[18..22].try_into().unwrap()), 3);
    assert_eq!(i32::from_le_bytes(bmp[22..26].try_into().unwrap()), 2);
    assert_eq!(u16::from_le_bytes(bmp[26..28].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(bmp[28..30].try_into().unwrap()), 24);
    // Bottom-up: bottom row first, each row padded to 4 bytes.
    assert_eq!(&bmp[54..63], &[10, 20, 30, 40, 50, 60, 70, 80, 90]);
    assert_eq!(&bmp[63..66], &[0, 0, 0]);
    assert_eq!(&bmp[66..75], &[0, 0, 255, 0, 255, 0, 255, 0, 0]);
    assert_eq!(&bmp[75..78], &[0, 0, 0]);
    // Round-trip through our decoder.
    let back = decode_bmp(&bmp).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Bgr24);
    assert_eq!(
        back.video().unwrap().planes[0].buffer.data(),
        data.as_slice()
    );
}

#[test]
fn encode_roundtrips_supported_formats() {
    let cases: Vec<(PixelFormat, u32, u32, Vec<u8>)> = vec![
        (PixelFormat::Bgr24, 3, 2, (0..18u8).collect()),
        (
            PixelFormat::Bgra,
            2,
            2,
            (0..16u8).map(|v| v.wrapping_mul(9)).collect(),
        ),
        (PixelFormat::Gray8, 4, 2, (0..8u8).map(|v| v * 17).collect()),
    ];
    for (format, w, h, data) in cases {
        let row = data.len() / h as usize;
        let f = frame_with(format, w, h, vec![(data.clone(), row)]);
        let bmp = encode_bmp(&f).unwrap();
        let back = decode_bmp(&bmp).unwrap();
        // FFmpeg's encoder writes a systematic grey palette for gray8, so
        // the decoder reports pal8 with the grey values as indices.
        let expected = match format {
            PixelFormat::Gray8 => PixelFormat::Pal8,
            other => other,
        };
        assert_eq!(back.video().unwrap().format, expected, "{format:?}");
        let plane = back.video().unwrap().planes[0].buffer.data();
        assert_eq!(&plane[..data.len()], data.as_slice(), "{format:?}");
    }

    // Monoblack is written as a 1-bit file with a black/white palette, so it
    // decodes as pal8 indices, one byte per pixel.
    {
        let (w, h) = (10u32, 2u32);
        let packed = vec![0b1010_1010, 0b0101_0101, 0b0101_0101, 0b1010_1010];
        let f = frame_with(PixelFormat::MonoBlack, w, h, vec![(packed.clone(), 2)]);
        let bmp = encode_bmp(&f).unwrap();
        let back = decode_bmp(&bmp).unwrap();
        assert_eq!(back.video().unwrap().format, PixelFormat::Pal8);
        let plane = back.video().unwrap().planes[0].buffer.data();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let byte = packed[y * 2 + x / 8];
                assert_eq!(
                    plane[y * w as usize + x],
                    (byte >> (7 - x % 8)) & 1,
                    "{x},{y}"
                );
            }
        }
    }

    // 16-bit formats keep their bitfields through the round trip.
    for format in [
        PixelFormat::Rgb555,
        PixelFormat::Rgb565,
        PixelFormat::Rgb444,
    ] {
        let data: Vec<u8> = (0..12u8).collect();
        let f = frame_with(format, 3, 2, vec![(data.clone(), 6)]);
        let bmp = encode_bmp(&f).unwrap();
        let back = decode_bmp(&bmp).unwrap();
        assert_eq!(back.video().unwrap().format, format, "{format:?}");
        assert_eq!(
            back.video().unwrap().planes[0].buffer.data(),
            data.as_slice()
        );
    }

    // pal8 keeps both the indices and the palette.
    let mut pal = vec![0u8; 1024];
    for i in 0..256 {
        let word = 0xFF00_0000u32 | ((i as u32) << 16) | ((255 - i as u32) << 8) | i as u32;
        pal[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let idx: Vec<u8> = vec![0, 1, 2, 255, 128, 7];
    let f = frame_with(
        PixelFormat::Pal8,
        3,
        2,
        vec![(idx.clone(), 3), (pal.clone(), 1024)],
    );
    let bmp = encode_bmp(&f).unwrap();
    let back = decode_bmp(&bmp).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Pal8);
    assert_eq!(
        back.video().unwrap().planes[0].buffer.data(),
        idx.as_slice()
    );
    assert_eq!(
        back.video().unwrap().planes[1].buffer.data(),
        pal.as_slice()
    );
}

#[test]
fn rejects_unsupported_encoder_input() {
    let f = frame_with(PixelFormat::Yuv420p, 2, 2, vec![(vec![0; 6], 2)]);
    assert!(encode_bmp(&f).is_err());
    let f = frame_with(PixelFormat::Pal8, 2, 2, vec![(vec![0; 4], 2)]);
    assert!(encode_bmp(&f).is_err(), "pal8 without palette plane");
    let f = frame_with(PixelFormat::Bgr24, 0, 2, vec![(vec![], 0)]);
    assert!(encode_bmp(&f).is_err());
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

#[test]
fn registry_opens_bmp_codecs() {
    use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
    use oxmpeg_codec::registry::{find_decoder, find_encoder};
    assert!(find_decoder(CodecId::Bmp).is_some());
    assert!(find_encoder(CodecId::Bmp).is_some());
    let params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
    let mut dec = DecoderBuilder::new(params).open().unwrap();
    let f = frame_with(
        PixelFormat::Bgr24,
        2,
        1,
        vec![(vec![1u8, 2, 3, 4, 5, 6], 6)],
    );
    let bmp = encode_bmp(&f).unwrap();
    dec.send_packet(Some(&Packet::from_slice(&bmp))).unwrap();
    dec.send_packet(None).unwrap();
    let back = dec.receive_frame().unwrap();
    assert_eq!(
        back.video().unwrap().planes[0].buffer.data(),
        &[1, 2, 3, 4, 5, 6]
    );

    let mut enc = oxmpeg_codec::encoder::EncoderBuilder::new(CodecId::Bmp, MediaType::Video)
        .open()
        .unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(&pkt.data.data()[..2], b"BM");
    let back = decode_bmp(pkt.data.data()).unwrap();
    assert_eq!(
        back.video().unwrap().planes[0].buffer.data(),
        &[1, 2, 3, 4, 5, 6]
    );
}
