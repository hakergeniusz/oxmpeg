// helpers: hand-craft PNG files (filter0 unless stated) and roundtrip
use super::*;
use std::io::Write as _;

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    write_chunk(out, kind, data);
}

// Test helper: the explicit IHDR/chunk fields read clearer at the call
// sites than a builder struct for each hand-crafted case.
#[allow(clippy::too_many_arguments)]
fn make_png(
    w: u32,
    h: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    palette: &[u8],
    trns: &[u8],
    filtered_stream: &[u8],
) -> Vec<u8> {
    let mut out = PNG_SIGNATURE.to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.extend_from_slice(&[0, 0, interlace]);
    chunk(&mut out, b"IHDR", &ihdr);
    if !palette.is_empty() {
        chunk(&mut out, b"PLTE", palette);
    }
    if !trns.is_empty() {
        chunk(&mut out, b"tRNS", trns);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
    enc.write_all(filtered_stream).unwrap();
    let idat = enc.finish().unwrap();
    chunk(&mut out, b"IDAT", &idat);
    chunk(&mut out, b"IEND", &[]);
    out
}

fn frame_with(fmt: PixelFormat, w: u32, h: u32, planes: Vec<(Vec<u8>, usize)>) -> Frame {
    let mut f = Frame::new_video(w, h, fmt);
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

fn plane0(f: &Frame) -> &[u8] {
    f.video().unwrap().planes[0].buffer.data()
}

#[test]
fn roundtrip_gray8() {
    let data: Vec<u8> = (0..12u8).collect();
    let f = frame_with(PixelFormat::Gray8, 4, 3, vec![(data.clone(), 4)]);
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    let back = decode_png(&png).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Gray8);
    assert_eq!(plane0(&back), data.as_slice());
}

#[test]
fn roundtrip_rgb24_and_rgba() {
    let rgb: Vec<u8> = (0..36u8).collect();
    let f = frame_with(PixelFormat::Rgb24, 4, 3, vec![(rgb.clone(), 12)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Paeth).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Rgb24);
    assert_eq!(plane0(&back), rgb.as_slice());

    let rgba: Vec<u8> = (0..48u8).map(|v| v.wrapping_mul(7)).collect();
    let f = frame_with(PixelFormat::Rgba, 4, 3, vec![(rgba.clone(), 16)]);
    let back = decode_png(&encode_png(&f, 0, FilterChoice::None).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Rgba);
    assert_eq!(plane0(&back), rgba.as_slice());
}

#[test]
fn roundtrip_16bit_stays_16bit() {
    // rgb48be: one 2x1 image, values with distinct high/low bytes.
    let data: Vec<u8> = vec![
        0x12, 0x34, 0xab, 0xcd, 0x00, 0xff, 0xff, 0x00, 0x01, 0x02, 0xfe, 0xdc,
    ];
    let f = frame_with(PixelFormat::Rgb48be, 2, 1, vec![(data.clone(), 12)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Rgb48be);
    assert_eq!(plane0(&back), data.as_slice());

    // gray16le input must byte-swap into the PNG (big-endian) stream.
    let le: Vec<u8> = vec![0x34, 0x12, 0xcd, 0xab];
    let f = frame_with(PixelFormat::Gray16le, 2, 1, vec![(le, 4)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Gray16be);
    assert_eq!(plane0(&back), &[0x12u8, 0x34, 0xab, 0xcd]);

    // ya16be and rgba64be roundtrip.
    let ya: Vec<u8> = (0..16u8).collect();
    let f = frame_with(PixelFormat::Ya16be, 2, 2, vec![(ya.clone(), 8)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Ya16be);
    assert_eq!(plane0(&back), ya.as_slice());

    let r64: Vec<u8> = (0..32u8).map(|v| v.wrapping_mul(3)).collect();
    let f = frame_with(PixelFormat::Rgba64be, 2, 2, vec![(r64.clone(), 16)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Rgba64be);
    assert_eq!(plane0(&back), r64.as_slice());
}

#[test]
fn roundtrip_ya8_and_pal8() {
    let ya: Vec<u8> = vec![10, 255, 20, 0, 30, 128];
    let f = frame_with(PixelFormat::Ya8, 3, 1, vec![(ya.clone(), 6)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    assert_eq!(back.video().unwrap().format, PixelFormat::Ya8);
    assert_eq!(plane0(&back), ya.as_slice());

    // pal8: plane1 = LE 0xAARRGGBB entries; index 1 fully transparent.
    let mut pal = vec![0u8; 1024];
    let e0: u32 = 0xff_11_22_33;
    let e1: u32 = 0x00_aa_bb_cc;
    pal[0..4].copy_from_slice(&e0.to_le_bytes());
    pal[4..8].copy_from_slice(&e1.to_le_bytes());
    let idx: Vec<u8> = vec![0, 1, 1, 0];
    let f = frame_with(PixelFormat::Pal8, 2, 2, vec![(idx.clone(), 2), (pal, 1024)]);
    let back = decode_png(&encode_png(&f, 6, FilterChoice::Heuristic).unwrap()).unwrap();
    let v = back.video().unwrap();
    assert_eq!(v.format, PixelFormat::Pal8);
    assert_eq!(plane0(&back), idx.as_slice());
    let back_pal = v.planes[1].buffer.data();
    // entry0 opaque, entry1 alpha 0, entry2+ opaque black padding
    assert_eq!(&back_pal[0..4], &0xff11_2233u32.to_le_bytes());
    assert_eq!(&back_pal[4..8], &0x00aa_bbccu32.to_le_bytes());
    assert_eq!(&back_pal[8..12], &0xff00_0000u32.to_le_bytes());
}

#[test]
fn decode_gray_subbyte_expands() {
    // gray2, 4x1: samples 0,1,2,3 packed as 0b00011011 = 0x1b
    let png = make_png(4, 1, 2, COLOR_GRAY, 0, &[], &[], &[0, 0x1b]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Gray8);
    assert_eq!(plane0(&f), &[0x00, 0x55, 0xaa, 0xff]);

    // gray4, 3x1: samples 1,2,3 -> 0x12, 0x30 pad
    let png = make_png(3, 1, 4, COLOR_GRAY, 0, &[], &[], &[0, 0x12, 0x30]);
    let f = decode_png(&png).unwrap();
    assert_eq!(plane0(&f), &[0x11, 0x22, 0x33]);

    // gray1 -> monoblack packed: 8x1 samples 10110010
    let png = make_png(8, 1, 1, COLOR_GRAY, 0, &[], &[], &[0, 0b1011_0010]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::MonoBlack);
    assert_eq!(plane0(&f), &[0b1011_0010u8]);
}

#[test]
fn decode_palette_subbyte_indices() {
    // palette 2-bit 4x2, indices row0: 0,1,2,3 row1: 3,2,1,0
    let pal: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9];
    let stream: Vec<u8> = vec![0, 0b00_01_10_11, 0, 0b11_10_01_00];
    let png = make_png(4, 2, 2, COLOR_PALETTE, 0, &pal, &[], &stream);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Pal8);
    assert_eq!(plane0(&f), &[0, 1, 2, 3, 3, 2, 1, 0]);
}

#[test]
fn decode_trns_gray_and_rgb_expand_alpha() {
    // gray8 2x1, transparent value 7
    let png = make_png(2, 1, 8, COLOR_GRAY, 0, &[], &[0, 7], &[0, 7, 9]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Ya8);
    assert_eq!(plane0(&f), &[7, 0, 9, 255]);

    // rgb8 2x1, transparent (1,2,3)
    let trns: Vec<u8> = vec![0, 1, 0, 2, 0, 3];
    let png = make_png(2, 1, 8, COLOR_RGB, 0, &[], &trns, &[0, 1, 2, 3, 4, 5, 6]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Rgba);
    assert_eq!(plane0(&f), &[1, 2, 3, 0, 4, 5, 6, 255]);
}

#[test]
fn decode_trns_subbyte_gray_alpha_is_full_depth() {
    // FFmpeg writes 0/0xff for tRNS alpha regardless of the source sample
    // depth (pngdec.c:1817). A 2-bit gray sample of 1 scaled to 0x55 must
    // carry alpha 0xff, not the native max sample 3.
    let png = make_png(2, 1, 2, COLOR_GRAY, 0, &[], &[0, 0], &[0, 0b0001_0000]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Ya8);
    assert_eq!(plane0(&f), &[0, 0, 85, 255]);

    // Same for 4-bit gray: alpha must be 0xff, not the native max 15.
    let png = make_png(2, 1, 4, COLOR_GRAY, 0, &[], &[0, 0], &[0, 0x01]);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.video().unwrap().format, PixelFormat::Ya8);
    assert_eq!(plane0(&f), &[0, 0, 17, 255]);
}

#[test]
fn decode_all_filter_types() {
    // 3x3 rgb8 image; encode each row with a different forced filter via
    // the encoder, then confirm the decoder inverts all of them.
    let mut data = Vec::new();
    for y in 0..3u8 {
        for x in 0..3u8 {
            data.extend_from_slice(&[x * 40 + y * 3, 100 + x * 7 - y * 11, 200 - x * 13 + y * 5]);
        }
    }
    for choice in [
        FilterChoice::None,
        FilterChoice::Sub,
        FilterChoice::Up,
        FilterChoice::Average,
        FilterChoice::Paeth,
        FilterChoice::Heuristic,
        FilterChoice::Adaptive,
    ] {
        let f = frame_with(PixelFormat::Rgb24, 3, 3, vec![(data.clone(), 9)]);
        let png = encode_png(&f, 6, choice).unwrap();
        let back = decode_png(&png).unwrap();
        assert_eq!(plane0(&back), data.as_slice(), "filter {choice:?}");
    }
}

#[test]
fn adaptive_filter_keeps_smallest_result() {
    // Smooth gradient: per-row MSAD is a local proxy, so a fixed filter
    // can beat the heuristic; Adaptive must return the smallest of all.
    let (w, h) = (64u32, 32u32);
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(x + y) as u8, (x * 3 + y) as u8, (x ^ y) as u8]);
        }
    }
    let f = frame_with(
        PixelFormat::Rgb24,
        w,
        h,
        vec![(data.clone(), w as usize * 3)],
    );
    let adaptive = encode_png(&f, 6, FilterChoice::Adaptive).unwrap();
    let mut best = encode_png(&f, 6, FilterChoice::Heuristic).unwrap().len();
    for choice in [
        FilterChoice::None,
        FilterChoice::Sub,
        FilterChoice::Up,
        FilterChoice::Average,
        FilterChoice::Paeth,
    ] {
        best = best.min(encode_png(&f, 6, choice).unwrap().len());
    }
    assert_eq!(adaptive.len(), best);
    let back = decode_png(&adaptive).unwrap();
    assert_eq!(plane0(&back), data.as_slice());
}

#[test]
fn decode_adam7_interlaced() {
    // 8x8 gray8, pixel value = y*8+x. Build Adam7 pass streams filter0.
    let (w, h) = (8u32, 8u32);
    let mut stream: Vec<u8> = Vec::new();
    for &(x0, y0, dx, dy) in &ADAM7 {
        for py in 0..pass_len(h, y0, dy) {
            stream.push(0);
            for px in 0..pass_len(w, x0, dx) {
                let x = x0 + px * dx;
                let y = y0 + py * dy;
                stream.push((y * 8 + x) as u8);
            }
        }
    }
    let png = make_png(w, h, 8, COLOR_GRAY, 1, &[], &[], &stream);
    let f = decode_png(&png).unwrap();
    let expected: Vec<u8> = (0..64u8).collect();
    assert_eq!(plane0(&f), expected.as_slice());
}

#[test]
fn decode_interlaced_rgb_subbyte_palette() {
    // 5x5 palette 1-bit interlaced, index = (x+y)%2
    let pal: Vec<u8> = vec![10, 20, 30, 200, 210, 220];
    let (w, h) = (5u32, 5u32);
    let mut stream: Vec<u8> = Vec::new();
    for &(x0, y0, dx, dy) in &ADAM7 {
        let pw = pass_len(w, x0, dx);
        let ph = pass_len(h, y0, dy);
        for py in 0..ph {
            stream.push(0);
            let mut byte = 0u8;
            let mut nbits = 0u32;
            for px in 0..pw {
                let x = x0 + px * dx;
                let y = y0 + py * dy;
                let idx = (x + y) % 2;
                byte = (byte << 1) | idx as u8;
                nbits += 1;
                if nbits == 8 {
                    stream.push(byte);
                    byte = 0;
                    nbits = 0;
                }
            }
            if nbits > 0 {
                stream.push(byte << (8 - nbits));
            }
        }
    }
    let png = make_png(w, h, 1, COLOR_PALETTE, 1, &pal, &[], &stream);
    let f = decode_png(&png).unwrap();
    let mut expected = Vec::new();
    for y in 0..5u32 {
        for x in 0..5u32 {
            expected.push(((x + y) % 2) as u8);
        }
    }
    assert_eq!(plane0(&f), expected.as_slice());
}

#[test]
fn rejects_invalid_inputs() {
    assert!(decode_png(b"not a png at all").is_err());
    // valid gray8 then corrupt a byte in IDAT payload -> CRC or inflate error
    let f = frame_with(PixelFormat::Gray8, 2, 1, vec![(vec![1u8, 2], 2)]);
    let mut png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    let i = png.len() - 20;
    png[i] ^= 0xff;
    assert!(decode_png(&png).is_err());
    // invalid combo: RGB with bit depth 4
    let bad = make_png(1, 1, 4, COLOR_RGB, 0, &[], &[], &[0, 0]);
    assert!(decode_png(&bad).is_err());
    // unknown filter type 5
    let bad = make_png(1, 1, 8, COLOR_GRAY, 0, &[], &[], &[5, 42]);
    assert!(decode_png(&bad).is_err());
    // palette without PLTE
    let bad = make_png(1, 1, 8, COLOR_PALETTE, 0, &[], &[], &[0, 0]);
    assert!(decode_png(&bad).is_err());
    // truncated
    let f = frame_with(PixelFormat::Gray8, 2, 1, vec![(vec![1u8, 2], 2)]);
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    assert!(decode_png(&png[..png.len() / 2]).is_err());
    // CWE-789: absurd dimensions with a tiny IDAT must be rejected before
    // any pixel allocation (previously vec![0u8; out_len] could abort here).
    let huge = make_png(
        0x7fff_ffff,
        0x7fff_ffff,
        1,
        COLOR_GRAY,
        0,
        &[],
        &[],
        &[0, 0],
    );
    assert!(decode_png(&huge).is_err());
}

#[test]
fn registry_opens_png_codecs() {
    use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
    use oxmpeg_codec::registry::{find_decoder, find_encoder};
    assert!(find_decoder(CodecId::Png).is_some());
    assert!(find_encoder(CodecId::Png).is_some());
    let params = CodecParameters::new(CodecId::Png, MediaType::Video);
    let mut dec = DecoderBuilder::new(params).open().unwrap();
    let f = frame_with(
        PixelFormat::Rgb24,
        2,
        1,
        vec![(vec![1u8, 2, 3, 4, 5, 6], 6)],
    );
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    dec.send_packet(Some(&Packet::from_slice(&png))).unwrap();
    dec.send_packet(None).unwrap();
    let back = dec.receive_frame().unwrap();
    assert_eq!(plane0(&back), &[1, 2, 3, 4, 5, 6]);

    let mut enc = EncoderBuilder::new(CodecId::Png, MediaType::Video)
        .option("compression_level", "0")
        .open()
        .unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(&pkt.data.data()[..8], &PNG_SIGNATURE);
    let back = decode_png(pkt.data.data()).unwrap();
    assert_eq!(plane0(&back), &[1, 2, 3, 4, 5, 6]);
}

fn insert_before_idat(png: &[u8], kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let at = png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut out = png[..at].to_vec();
    chunk(&mut out, kind, data);
    out.extend_from_slice(&png[at..]);
    out
}

#[test]
fn exif_chunk_roundtrips_through_side_data() {
    // Minimal TIFF: little-endian header, empty IFD0. The eXIf payload is
    // the Exif profile itself (no "Exif\0\0" prefix).
    let exif: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut f = frame_with(
        PixelFormat::Rgb24,
        2,
        1,
        vec![(vec![1u8, 2, 3, 4, 5, 6], 6)],
    );
    f.add_side_data(FrameSideData {
        data_type: FrameSideDataType::Exif,
        data: exif.clone(),
    });
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();

    // eXIf follows IHDR (8-byte signature + 25-byte IHDR chunk) and
    // precedes IDAT, with the side-data bytes verbatim in the payload.
    let exif_pos = png.windows(4).position(|w| w == b"eXIf").unwrap();
    let idat_pos = png.windows(4).position(|w| w == b"IDAT").unwrap();
    assert_eq!(exif_pos, 33 + 4);
    assert!(exif_pos < idat_pos);
    assert_eq!(
        &png[exif_pos + 4..exif_pos + 4 + exif.len()],
        exif.as_slice()
    );

    let back = decode_png(&png).unwrap();
    let sd = back.get_side_data(FrameSideDataType::Exif).unwrap();
    assert_eq!(sd.data, exif);
}

#[test]
fn no_exif_side_data_writes_no_exif_chunk() {
    let f = frame_with(PixelFormat::Gray8, 2, 1, vec![(vec![7u8, 8], 2)]);
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    assert!(!png.windows(4).any(|w| w == b"eXIf"));
}

#[test]
fn text_chunks_become_metadata() {
    let base = make_png(1, 1, 8, COLOR_GRAY, 0, &[], &[], &[0, 42]);
    let png = insert_before_idat(&base, b"tEXt", b"Comment\0hello");
    let png = insert_before_idat(&png, b"tEXt", b"Artist\0J\xf6rg");
    let f = decode_png(&png).unwrap();
    assert_eq!(f.metadata.get("Comment"), Some("hello"));
    // Latin-1 0xf6 decodes to UTF-8 "ö".
    assert_eq!(f.metadata.get("Artist"), Some("Jörg"));
}

#[test]
fn ztxt_chunk_inflates_into_metadata() {
    let base = make_png(1, 1, 8, COLOR_GRAY, 0, &[], &[], &[0, 42]);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
    enc.write_all(b"compressed text").unwrap();
    let z = enc.finish().unwrap();
    let mut payload = b"Comment".to_vec();
    payload.extend_from_slice(&[0, 0]); // NUL separator, compression method 0
    payload.extend_from_slice(&z);
    let png = insert_before_idat(&base, b"zTXt", &payload);
    let f = decode_png(&png).unwrap();
    assert_eq!(f.metadata.get("Comment"), Some("compressed text"));
}

#[test]
fn gamma_recorded_in_metadata() {
    // gAMA 45455 (=0.45455) inserted before IDAT via manual rebuild:
    let f = frame_with(PixelFormat::Gray8, 1, 1, vec![(vec![128u8], 1)]);
    let png = encode_png(&f, 6, FilterChoice::Heuristic).unwrap();
    // insert gAMA chunk after IHDR (8 sig + 25 IHDR chunk)
    let mut with_gamma = png[..33].to_vec();
    chunk(&mut with_gamma, b"gAMA", &45455u32.to_be_bytes());
    with_gamma.extend_from_slice(&png[33..]);
    let back = decode_png(&with_gamma).unwrap();
    assert_eq!(back.metadata.get("gamma"), Some("0.45455"));
}
