//! Tests build tiny JPEG streams with a minimal encoder helper and
//! check the decoder against hand-computed leave-one-out values.

use super::*;
use oxmpeg_core::media_type::MediaType;

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    fn emit_byte(&mut self, byte: u8) {
        self.out.push(byte);
        if byte == 0xFF {
            self.out.push(0x00);
        }
    }

    fn push(&mut self, code: u32, len: u32) {
        self.acc = (self.acc << len) | (code & ((1u32 << len) - 1));
        self.nbits += len;
        while self.nbits >= 8 {
            let shift = self.nbits - 8;
            let byte = ((self.acc >> shift) & 0xFF) as u8;
            self.emit_byte(byte);
            self.nbits -= 8;
            self.acc &= (1u32 << self.nbits) - 1;
        }
    }

    fn align_pad_ones(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.push((1u32 << pad) - 1, pad);
        }
    }
}

fn canonical_codes(bits_counts: &[u8], values: &[u8]) -> Vec<(u32, u32, u8)> {
    let mut out = Vec::new();
    let mut code = 0u32;
    let mut idx = 0usize;
    for (len, &count) in bits_counts.iter().enumerate() {
        for _ in 0..count {
            out.push((code, (len + 1) as u32, values[idx]));
            idx += 1;
            code += 1;
        }
        code <<= 1;
    }
    out
}

fn code_for(table: &[(u32, u32, u8)], symbol: u8) -> (u32, u32) {
    table
        .iter()
        .find(|&&(_, _, v)| v == symbol)
        .map(|&(code, len, _)| (code, len))
        .expect("symbol in table")
}

struct TestComp {
    id: u8,
    h: u8,
    v: u8,
    quant: u8,
    dc: u8,
    ac: u8,
}

fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(marker);
    let len = (payload.len() + 2) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

/// Encode a JPEG whose every block consists of a DC difference supplied
/// by `dc_diff(mcu, comp, block_in_mcu)` followed by EOB.
fn make_jpeg(
    width: u16,
    height: u16,
    comps: &[TestComp],
    quant_dc: &[u16],
    restart_interval: u16,
    dc_diff: &dyn Fn(usize, usize, usize) -> i32,
) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    // JFIF APP0 with SAR 1:1.
    segment(
        &mut out,
        0xE0,
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00",
    );
    for (idx, &q) in quant_dc.iter().enumerate() {
        let mut payload = vec![idx as u8];
        let mut table = [16u8; 64];
        table[0] = q as u8;
        payload.extend_from_slice(&table);
        segment(&mut out, 0xDB, &payload);
    }
    let mut sof = vec![8u8];
    sof.extend_from_slice(&height.to_be_bytes());
    sof.extend_from_slice(&width.to_be_bytes());
    sof.push(comps.len() as u8);
    for c in comps {
        sof.push(c.id);
        sof.push((c.h << 4) | c.v);
        sof.push(c.quant);
    }
    segment(&mut out, 0xC0, &sof);
    // DHT segments from the standard tables.
    let dht_tables: [(u8, u8, &[u8], &[u8]); 4] = [
        (0, 0, &tables::BITS_DC_LUMINANCE[1..], tables::VAL_DC),
        (0, 1, &tables::BITS_DC_CHROMINANCE[1..], tables::VAL_DC),
        (
            1,
            0,
            &tables::BITS_AC_LUMINANCE[1..],
            tables::VAL_AC_LUMINANCE,
        ),
        (
            1,
            1,
            &tables::BITS_AC_CHROMINANCE[1..],
            tables::VAL_AC_CHROMINANCE,
        ),
    ];
    for (class, index, bits, values) in dht_tables {
        let mut payload = vec![(class << 4) | index];
        payload.extend_from_slice(bits);
        payload.extend_from_slice(values);
        segment(&mut out, 0xC4, &payload);
    }
    if restart_interval > 0 {
        segment(&mut out, 0xDD, &restart_interval.to_be_bytes());
    }
    let mut sos = vec![comps.len() as u8];
    for c in comps {
        sos.push(c.id);
        sos.push((c.dc << 4) | c.ac);
    }
    sos.extend_from_slice(&[0, 63, 0]);
    segment(&mut out, 0xDA, &sos);

    let dc_tables = [
        canonical_codes(&tables::BITS_DC_LUMINANCE[1..], tables::VAL_DC),
        canonical_codes(&tables::BITS_DC_CHROMINANCE[1..], tables::VAL_DC),
    ];
    let ac_tables = [
        canonical_codes(&tables::BITS_AC_LUMINANCE[1..], tables::VAL_AC_LUMINANCE),
        canonical_codes(
            &tables::BITS_AC_CHROMINANCE[1..],
            tables::VAL_AC_CHROMINANCE,
        ),
    ];
    let h_max = comps.iter().map(|c| c.h).max().unwrap() as usize;
    let v_max = comps.iter().map(|c| c.v).max().unwrap() as usize;
    let mut writer = BitWriter::new();
    let mut restart_counter = 0u8;
    let mut unit_index = 0usize;
    let emit_block = |writer: &mut BitWriter, comp: &TestComp, diff: i32| {
        let size = if diff == 0 {
            0
        } else {
            32 - diff.unsigned_abs().leading_zeros()
        };
        let (code, len) = code_for(&dc_tables[comp.dc as usize], size as u8);
        writer.push(code, len);
        if size > 0 {
            let bits = if diff > 0 {
                diff as u32
            } else {
                (diff + ((1i32 << size) - 1)) as u32
            };
            writer.push(bits, size);
        }
        let (code, len) = code_for(&ac_tables[comp.ac as usize], 0x00);
        writer.push(code, len);
    };
    let maybe_restart =
        |writer: &mut BitWriter, out: &mut Vec<u8>, unit_index: usize, restart_counter: &mut u8| {
            if restart_interval > 0
                && unit_index > 0
                && unit_index.is_multiple_of(restart_interval as usize)
            {
                writer.align_pad_ones();
                out.extend_from_slice(&writer.out);
                *writer = BitWriter::new();
                out.push(0xFF);
                out.push(0xD0 + (*restart_counter % 8));
                *restart_counter += 1;
            }
        };
    if comps.len() == 1 {
        // Non-interleaved scan: each block is a data unit.
        let c = &comps[0];
        let comp_w = (width as usize * c.h as usize).div_ceil(h_max);
        let comp_h = (height as usize * c.v as usize).div_ceil(v_max);
        for block_y in 0..comp_h.div_ceil(8) {
            for block_x in 0..comp_w.div_ceil(8) {
                let _ = (block_x, block_y);
                maybe_restart(&mut writer, &mut out, unit_index, &mut restart_counter);
                let diff = dc_diff(unit_index, 0, 0);
                emit_block(&mut writer, c, diff);
                unit_index += 1;
            }
        }
    } else {
        let mb_width = (width as usize).div_ceil(h_max * 8);
        let mb_height = (height as usize).div_ceil(v_max * 8);
        for _my in 0..mb_height {
            for _mx in 0..mb_width {
                maybe_restart(&mut writer, &mut out, unit_index, &mut restart_counter);
                for (ci, c) in comps.iter().enumerate() {
                    let blocks = c.h as usize * c.v as usize;
                    for b in 0..blocks {
                        let diff = dc_diff(unit_index, ci, b);
                        emit_block(&mut writer, c, diff);
                    }
                }
                unit_index += 1;
            }
        }
    }
    writer.align_pad_ones();
    out.extend_from_slice(&writer.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn decode_one(jpeg: &[u8]) -> Frame {
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    let mut decoder = MjpegDecoder::new(&params).unwrap();
    let mut pkt = Packet::from_slice(jpeg);
    pkt.pts = 42;
    decoder.send_packet(Some(&pkt)).unwrap();
    decoder.receive_frame().unwrap()
}

fn plane_bytes(frame: &Frame, index: usize) -> Vec<u8> {
    let video = frame.video().unwrap();
    video.planes[index].buffer.data().to_vec()
}

#[test]
fn gray_dc_predictor_seeds_level_shift() {
    // A DC difference of 0 leaves the predictor at 1024, and the IDCT of
    // a DC-only block is DC/8 = 128 everywhere.
    let jpeg = make_jpeg(
        8,
        8,
        &[TestComp {
            id: 1,
            h: 1,
            v: 1,
            quant: 0,
            dc: 0,
            ac: 0,
        }],
        &[16],
        0,
        &|_, _, _| 0,
    );
    let frame = decode_one(&jpeg);
    let video = frame.video().unwrap();
    assert_eq!(frame.pts, 42);
    assert_eq!(video.format, PixelFormat::Gray8);
    assert_eq!(video.width, 8);
    assert_eq!(video.height, 8);
    assert_eq!(plane_bytes(&frame, 0), vec![128u8; 64]);
}

#[test]
fn gray_dc_difference_scales_by_quant() {
    // diff +1 with quant[0] = 16: DC = 1024 + 16 = 1040, pixels = 130.
    let jpeg = make_jpeg(
        8,
        8,
        &[TestComp {
            id: 1,
            h: 1,
            v: 1,
            quant: 0,
            dc: 0,
            ac: 0,
        }],
        &[16],
        0,
        &|_, _, _| 1,
    );
    let frame = decode_one(&jpeg);
    assert_eq!(plane_bytes(&frame, 0), vec![130u8; 64]);
}

#[test]
fn yuv420_interleaved_geometry_and_format() {
    let jpeg = make_jpeg(
        16,
        16,
        &[
            TestComp {
                id: 1,
                h: 2,
                v: 2,
                quant: 0,
                dc: 0,
                ac: 0,
            },
            TestComp {
                id: 2,
                h: 1,
                v: 1,
                quant: 1,
                dc: 1,
                ac: 1,
            },
            TestComp {
                id: 3,
                h: 1,
                v: 1,
                quant: 1,
                dc: 1,
                ac: 1,
            },
        ],
        &[16, 17],
        0,
        &|_, _, _| 0,
    );
    let frame = decode_one(&jpeg);
    let video = frame.video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuvj420p);
    assert_eq!(video.color_range, ColorRange::Jpeg);
    assert_eq!(video.planes.len(), 3);
    assert_eq!(plane_bytes(&frame, 0), vec![128u8; 16 * 16]);
    assert_eq!(plane_bytes(&frame, 1), vec![128u8; 8 * 8]);
    assert_eq!(plane_bytes(&frame, 2), vec![128u8; 8 * 8]);
    assert_eq!(
        probe_frame_params(&jpeg),
        Some((16, 16, PixelFormat::Yuvj420p))
    );
}

#[test]
fn restart_markers_reset_dc_predictors() {
    // Two MCUs; the second repeats a +1 DC difference. With a restart
    // interval of 1 the predictor resets, so both MCUs land at 130;
    // without the reset the second would accumulate to 132.
    let comps = [TestComp {
        id: 1,
        h: 2,
        v: 1,
        quant: 0,
        dc: 0,
        ac: 0,
    }];
    let jpeg = make_jpeg(32, 8, &comps, &[16], 1, &|_, _, _| 1);
    let frame = decode_one(&jpeg);
    let video = frame.video().unwrap();
    assert_eq!(video.width, 32);
    // Predictor resets at every block, so every block is 130-limited:
    // 1024 + 16 = 1040, /8 = 130.
    assert!(plane_bytes(&frame, 0).iter().all(|&p| p == 130));
}

#[test]
fn restart_markers_in_interleaved_scan() {
    let jpeg = make_jpeg(
        32,
        16,
        &[
            TestComp {
                id: 1,
                h: 2,
                v: 2,
                quant: 0,
                dc: 0,
                ac: 0,
            },
            TestComp {
                id: 2,
                h: 1,
                v: 1,
                quant: 1,
                dc: 1,
                ac: 1,
            },
            TestComp {
                id: 3,
                h: 1,
                v: 1,
                quant: 1,
                dc: 1,
                ac: 1,
            },
        ],
        &[16, 17],
        1,
        &|_, ci, _| if ci == 0 { 1 } else { 0 },
    );
    let frame = decode_one(&jpeg);
    let video = frame.video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuvj420p);
    // Every MCU restarts, but the four luma blocks inside one MCU share
    // a predictor: 1024 + 16, +32, +48, +64 -> pixels 130, 132, 134, 136
    // in block order, repeating in the second MCU after the restart.
    let luma = plane_bytes(&frame, 0);
    for (y, row) in luma.chunks_exact(32).enumerate() {
        for (x, &pixel) in row.iter().enumerate() {
            let block_index = (y / 8 % 2) * 2 + (x / 8 % 2);
            assert_eq!(pixel as u32, 130 + 2 * block_index as u32, "at ({x}, {y})");
        }
    }
    assert!(plane_bytes(&frame, 1).iter().all(|&p| p == 128));
    assert!(plane_bytes(&frame, 2).iter().all(|&p| p == 128));
}

#[test]
fn truncated_stream_error_is_reported() {
    // Dropping the EOB of the only block must not silently succeed in a
    // non-draining send: the scan is incomplete.
    let mut jpeg = make_jpeg(
        8,
        8,
        &[TestComp {
            id: 1,
            h: 1,
            v: 1,
            quant: 0,
            dc: 0,
            ac: 0,
        }],
        &[16],
        0,
        &|_, _, _| 0,
    );
    jpeg.truncate(jpeg.len() - 4);
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    let mut decoder = MjpegDecoder::new(&params).unwrap();
    let pkt = Packet::from_slice(&jpeg);
    // Incomplete input is buffered, not an error, until drained.
    decoder.send_packet(Some(&pkt)).unwrap();
    assert!(decoder.receive_frame().is_err());
}

#[test]
fn progressive_sof2_dc_scan_decodes() {
    // Flip the SOF0 marker (FF C0) to SOF2 (FF C2). The scan then
    // decodes as a DC-only progressive scan (Ss=0): the DC difference
    // of 0 leaves the predictor at 1024, the deferred IDCT of the
    // DC-only block is 128 everywhere, and the trailing baseline EOB
    // symbol in the entropy data is not consumed by the DC scan.
    let jpeg = make_jpeg(
        8,
        8,
        &[TestComp {
            id: 1,
            h: 1,
            v: 1,
            quant: 0,
            dc: 0,
            ac: 0,
        }],
        &[16],
        0,
        &|_, _, _| 0,
    );
    let mut jpeg = jpeg;
    let pos = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    jpeg[pos + 1] = 0xC2;
    let frame = decode_one(&jpeg);
    let video = frame.video().unwrap();
    assert_eq!(video.format, PixelFormat::Gray8);
    assert_eq!(plane_bytes(&frame, 0), vec![128u8; 64]);
}
