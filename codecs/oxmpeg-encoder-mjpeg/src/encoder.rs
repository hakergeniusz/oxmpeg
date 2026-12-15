//! MJPEG/JPEG baseline encoder: the `Encoder` implementation and registry.
//!
//! Frame format follows FFmpeg `libavcodec/mjpegenc_common.c`
//! (`ff_mjpeg_encode_picture_header`): SOI, JFIF APP0, DQT, DHT, SOF0, SOS,
//! entropy-coded data, EOI. Sampling factors follow
//! `ff_mjpeg_init_hvsample`: 4:2:0 is 2x2/1x1/1x1, 4:2:2 is 2x2/1x2/1x2 and
//! 4:4:4 is 1x2/1x2/1x2 (an 8x16 MCU). Gray8 is a single 1x1 component.
//! Unlike FFmpeg (which scales the MPEG-1 matrix by qscale), quantisation
//! uses the JPEG Annex K tables scaled by the quality mapping documented in
//! [`crate::resolve_quality`]; the output does not need to bit-match FFmpeg's
//! encoder, only to decode everywhere - which the oracle tests in this crate
//! check against system FFmpeg.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::dct::{fdct, quantize};
use crate::huffman::{BuiltTable, build_optimal_table};
use crate::tables::{
    BITS_AC_CHROMINANCE, BITS_AC_LUMINANCE, BITS_DC_CHROMINANCE, BITS_DC_LUMINANCE, HuffTable,
    STD_CHROMINANCE_QUANT, STD_LUMINANCE_QUANT, VAL_AC_CHROMINANCE, VAL_AC_LUMINANCE, VAL_DC,
    ZIGZAG, scaled_quant_table,
};

/// Default quality (1..=100) when no quality/qscale option is supplied.
/// Chosen high enough that stills clear 40 dB PSNR against the source at
/// default settings (see the crate-level validation).
pub const DEFAULT_QUALITY: u8 = 95;

/// Pixel formats accepted by the encoder, most-preferred first.
///
/// The `yuvj*` (full-range) variants share the plane layout of their
/// non-`j` counterparts. Sample values are always coded as-is: no range
/// conversion is performed, so `yuvj420p` input (already full range) and
/// `yuv420p` input (values passed through) both encode correctly.
pub const SUPPORTED_PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuvj420p,
    PixelFormat::Yuvj422p,
    PixelFormat::Yuvj444p,
    PixelFormat::Gray8,
];

/// One frame component in SOF0/SOS terms.
#[derive(Debug, Clone, Copy)]
struct ComponentSpec {
    plane: usize,
    h: usize,
    v: usize,
    /// Quantisation table id: 0 = luminance, 1 = chrominance.
    quant: u8,
}

fn components_for(format: PixelFormat) -> Option<(&'static [ComponentSpec], usize, usize)> {
    // Returns (components, mcu_width, mcu_height).
    match format {
        PixelFormat::Yuv420p | PixelFormat::Yuvj420p => Some((
            &[
                ComponentSpec {
                    plane: 0,
                    h: 2,
                    v: 2,
                    quant: 0,
                },
                ComponentSpec {
                    plane: 1,
                    h: 1,
                    v: 1,
                    quant: 1,
                },
                ComponentSpec {
                    plane: 2,
                    h: 1,
                    v: 1,
                    quant: 1,
                },
            ],
            16,
            16,
        )),
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => Some((
            &[
                ComponentSpec {
                    plane: 0,
                    h: 2,
                    v: 2,
                    quant: 0,
                },
                ComponentSpec {
                    plane: 1,
                    h: 1,
                    v: 2,
                    quant: 1,
                },
                ComponentSpec {
                    plane: 2,
                    h: 1,
                    v: 2,
                    quant: 1,
                },
            ],
            16,
            16,
        )),
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => Some((
            &[
                ComponentSpec {
                    plane: 0,
                    h: 1,
                    v: 2,
                    quant: 0,
                },
                ComponentSpec {
                    plane: 1,
                    h: 1,
                    v: 2,
                    quant: 1,
                },
                ComponentSpec {
                    plane: 2,
                    h: 1,
                    v: 2,
                    quant: 1,
                },
            ],
            8,
            16,
        )),
        PixelFormat::Gray8 => Some((
            &[ComponentSpec {
                plane: 0,
                h: 1,
                v: 1,
                quant: 0,
            }],
            8,
            8,
        )),
        _ => None,
    }
}

fn plane_dims(format: PixelFormat, plane: usize, width: u32, height: u32) -> (usize, usize) {
    let (w, h) = (width as usize, height as usize);
    match format {
        PixelFormat::Yuv420p | PixelFormat::Yuvj420p => {
            if plane == 0 {
                (w, h)
            } else {
                (w.div_ceil(2), h.div_ceil(2))
            }
        }
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => {
            if plane == 0 {
                (w, h)
            } else {
                (w.div_ceil(2), h)
            }
        }
        // Yuv444p / Yuvj444p / Gray8: every plane is full size.
        _ => (w, h),
    }
}

/// Resolve the 1..=100 quality from builder options.
///
/// Precedence and semantics (higher is always better):
/// 1. `quality` - the primary option, an integer 1..=100 (50 = the
///    unmodified Annex K tables, 100 = all-ones tables, 1 = coarsest).
/// 2. FFmpeg-style qscale keys `q:v`, `qscale`, `qp`, `crf` - a float in
///    1..=31 where 1 is best and 31 is worst, as accepted by
///    `-q:v`/`-crf` in FFmpeg and by this CLI (which forwards `-q:v` as
///    both `q:v` and `qp`). Mapped linearly: q=1 -> quality 100,
///    q=31 -> quality 1. A value <= 0 means "default" (as in FFmpeg).
/// 3. [`DEFAULT_QUALITY`].
pub fn resolve_quality(builder: &EncoderBuilder) -> Result<u8> {
    if let Some(raw) = builder.options.get("quality") {
        if let Ok(q) = raw.trim().parse::<i64>() {
            return u8::try_from(q)
                .ok()
                .filter(|&q| (1..=100).contains(&q))
                .ok_or(Error::InvalidArgument);
        }
        if let Ok(qf) = raw.trim().parse::<f64>() {
            let q = qf.round();
            if (1.0..=100.0).contains(&q) {
                return Ok(q as u8);
            }
        }
        return Err(Error::InvalidArgument);
    }
    for key in ["q:v", "qscale", "qp", "crf"] {
        if let Some(raw) = builder.options.get(key) {
            let q: f64 = raw.trim().parse().map_err(|_| Error::InvalidArgument)?;
            return Ok(qscale_to_quality(q));
        }
    }
    Ok(DEFAULT_QUALITY)
}

fn qscale_to_quality(q: f64) -> u8 {
    if q <= 0.0 {
        return DEFAULT_QUALITY;
    }
    if q >= 31.0 {
        return 1;
    }
    (100.0 - (q - 1.0) * (99.0 / 30.0))
        .round()
        .clamp(1.0, 100.0) as u8
}

/// Huffman table strategy for one frame.
///
/// FFmpeg's mjpegenc `huffman` option spells the two strategies
/// `0` (its default: the standard Annex K tables) and `1`/`optimal`.
/// This encoder defaults to [`HuffmanMode::Optimized`] when the option
/// is absent - the per-image tables are never larger than the standard
/// ones (the builder picks per table, by exact emitted size) and match
/// what libjpeg's `cjpeg -optimize` produces - while the FFmpeg
/// spellings for the standard tables (`0`, `default`, `standard`)
/// remain available for A/B comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuffmanMode {
    /// Per-image optimal length-limited tables, counted over the
    /// frame's quantised coefficients (see [`crate::huffman`]).
    Optimized,
    /// The fixed JPEG Annex K standard tables.
    Standard,
}

/// Resolve the Huffman mode from builder options.
pub fn resolve_huffman_mode(builder: &EncoderBuilder) -> Result<HuffmanMode> {
    match builder.options.get("huffman") {
        None => Ok(HuffmanMode::Optimized),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "optimal" | "optimized" | "optimised" | "opt" | "1" => Ok(HuffmanMode::Optimized),
            "standard" | "default" | "0" => Ok(HuffmanMode::Standard),
            _ => Err(Error::InvalidArgument),
        },
    }
}

fn magnitude_category(val: i32) -> u32 {
    if val == 0 {
        0
    } else {
        32 - val.unsigned_abs().leading_zeros()
    }
}

fn amplitude_bits(val: i32, category: u32) -> u32 {
    if val >= 0 {
        val as u32
    } else {
        // Negative values are coded as val - 1 in `category` bits
        // (ones' complement), cf. ff_mjpeg_encode_dc in mjpegenc_common.c.
        (val + (1i32 << category) - 1) as u32
    }
}

/// Every AC symbol the encoder can emit: EOB, ZRL, and run/size pairs
/// with run 0..=15 and magnitude size 1..=10 (162 symbols).
const AC_SYMBOLS: [u8; 162] = {
    let mut v = [0u8; 162];
    v[0] = 0x00;
    v[1] = 0xf0;
    let mut i = 2usize;
    let mut run = 0u8;
    while run < 16 {
        let mut size = 1u8;
        while size <= 10 {
            v[i] = (run << 4) | size;
            i += 1;
            size += 1;
        }
        run += 1;
    }
    v
};

/// Symbol frequencies counted over one frame, per table class.
#[derive(Debug)]
struct Frequencies {
    dc_luma: [u64; 256],
    dc_chroma: [u64; 256],
    ac_luma: [u64; 256],
    ac_chroma: [u64; 256],
}

/// The four Huffman tables active for one encoded frame, each ready
/// for DHT serialisation (standard or per-image optimised).
#[derive(Debug, Clone)]
struct ImageTables {
    dc_luma: BuiltTable,
    dc_chroma: BuiltTable,
    ac_luma: BuiltTable,
    ac_chroma: BuiltTable,
}

impl ImageTables {
    fn standard() -> Self {
        Self {
            dc_luma: BuiltTable::standard(&BITS_DC_LUMINANCE, &VAL_DC),
            dc_chroma: BuiltTable::standard(&BITS_DC_CHROMINANCE, &VAL_DC),
            ac_luma: BuiltTable::standard(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE),
            ac_chroma: BuiltTable::standard(&BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE),
        }
    }

    fn optimized(freq: &Frequencies, color: bool) -> Self {
        let std = Self::standard();
        if !color {
            return Self {
                dc_luma: build_optimal_table(&freq.dc_luma, &VAL_DC, &BITS_DC_LUMINANCE, &VAL_DC),
                ac_luma: build_optimal_table(
                    &freq.ac_luma,
                    &AC_SYMBOLS,
                    &BITS_AC_LUMINANCE,
                    &VAL_AC_LUMINANCE,
                ),
                ..std
            };
        }
        Self {
            dc_luma: build_optimal_table(&freq.dc_luma, &VAL_DC, &BITS_DC_LUMINANCE, &VAL_DC),
            dc_chroma: build_optimal_table(&freq.dc_chroma, &VAL_DC, &BITS_DC_CHROMINANCE, &VAL_DC),
            ac_luma: build_optimal_table(
                &freq.ac_luma,
                &AC_SYMBOLS,
                &BITS_AC_LUMINANCE,
                &VAL_AC_LUMINANCE,
            ),
            ac_chroma: build_optimal_table(
                &freq.ac_chroma,
                &AC_SYMBOLS,
                &BITS_AC_CHROMINANCE,
                &VAL_AC_CHROMINANCE,
            ),
        }
    }

    fn dc_table(&self, is_luma: bool) -> &HuffTable {
        if is_luma {
            &self.dc_luma.table
        } else {
            &self.dc_chroma.table
        }
    }

    fn ac_table(&self, is_luma: bool) -> &HuffTable {
        if is_luma {
            &self.ac_luma.table
        } else {
            &self.ac_chroma.table
        }
    }

    /// DHT segment payload: DC luma, DC chroma, AC luma, AC chroma
    /// (luma pair only for grayscale), in the historical table-id order.
    fn dht_payload(&self, color: bool) -> Vec<u8> {
        fn put(table_id: u8, built: &BuiltTable, dht: &mut Vec<u8>) {
            dht.push(table_id);
            dht.extend_from_slice(&built.bits[1..]);
            dht.extend_from_slice(&built.vals);
        }
        let mut dht: Vec<u8> = Vec::new();
        if color {
            put(0x00, &self.dc_luma, &mut dht);
            put(0x01, &self.dc_chroma, &mut dht);
            put(0x10, &self.ac_luma, &mut dht);
            put(0x11, &self.ac_chroma, &mut dht);
        } else {
            put(0x00, &self.dc_luma, &mut dht);
            put(0x10, &self.ac_luma, &mut dht);
        }
        dht
    }
}

/// Native MJPEG/JPEG encoder.
///
/// One packet per input frame, each a complete baseline JPEG still
/// (SOI..EOI); every frame is a keyframe. No progressive mode, no restart
/// markers. Huffman tables are optimised per frame by default.
pub struct MjpegEncoder {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    quality: u8,
    quant_luma: [u8; 64],
    quant_chroma: [u8; 64],
    huffman: HuffmanMode,
    pending: VecDeque<Frame>,
    draining: bool,
}

struct Source<'a> {
    width: u32,
    height: u32,
    format: PixelFormat,
    planes: &'a [oxmpeg_core::frame::FramePlane],
}

impl MjpegEncoder {
    /// Create an encoder from a registry builder.
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if !matches!(builder.pixel_format, PixelFormat::None)
            && !SUPPORTED_PIXEL_FORMATS.contains(&builder.pixel_format)
        {
            return Err(Error::InvalidArgument);
        }
        if builder.width > 65535 || builder.height > 65535 {
            return Err(Error::InvalidArgument);
        }
        let huffman = resolve_huffman_mode(builder)?;
        if let Some(raw) = builder.options.get("intra_dc_precision") {
            let precision: i64 = raw.trim().parse().map_err(|_| Error::InvalidArgument)?;
            if precision != 0 {
                // Only the 8-bit precision baseline of M1 is supported.
                return Err(Error::InvalidArgument);
            }
        }
        let quality = resolve_quality(builder)?;
        Ok(Self {
            width: builder.width,
            height: builder.height,
            pixel_format: builder.pixel_format,
            quality,
            quant_luma: scaled_quant_table(&STD_LUMINANCE_QUANT, quality),
            quant_chroma: scaled_quant_table(&STD_CHROMINANCE_QUANT, quality),
            huffman,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// The resolved quality (1..=100) this encoder was opened with.
    pub fn quality(&self) -> u8 {
        self.quality
    }

    /// The resolved Huffman mode this encoder was opened with.
    pub fn huffman_mode(&self) -> HuffmanMode {
        self.huffman
    }

    fn source<'a>(&self, frame: &'a Frame) -> Result<Source<'a>> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let format = video.format;
        let (comps, _, _) = components_for(format).ok_or(Error::InvalidArgument)?;
        if self.pixel_format != PixelFormat::None && self.pixel_format != format {
            return Err(Error::InvalidArgument);
        }
        let width = if self.width == 0 {
            video.width
        } else {
            self.width
        };
        let height = if self.height == 0 {
            video.height
        } else {
            self.height
        };
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(Error::InvalidArgument);
        }
        if video.width != width || video.height != height {
            return Err(Error::InvalidArgument);
        }
        let plane_count = comps.iter().map(|c| c.plane).max().unwrap_or(0) + 1;
        if video.planes.len() < plane_count {
            return Err(Error::InvalidArgument);
        }
        for plane_idx in 0..plane_count {
            let (pw, ph) = plane_dims(format, plane_idx, width, height);
            let plane = &video.planes[plane_idx];
            let data_len = plane.buffer.data().len();
            if plane.linesize < pw
                || plane.offset > data_len
                || plane
                    .offset
                    .checked_add((ph - 1) * plane.linesize + pw)
                    .is_none_or(|end| end > data_len)
            {
                return Err(Error::InvalidArgument);
            }
        }
        Ok(Source {
            width,
            height,
            format,
            planes: &video.planes[..plane_count],
        })
    }

    fn encode_frame(&self, frame: &Frame) -> Result<Vec<u8>> {
        let src = self.source(frame)?;
        encode_image(&src, &self.quant_luma, &self.quant_chroma, self.huffman)
    }
}

/// Encode one frame as a complete baseline JPEG still at `quality` (1..=100).
///
/// Convenience entry point for callers that do not need the `Encoder` pump.
/// Uses per-image optimised Huffman tables (the encoder default).
pub fn encode_still(frame: &Frame, quality: u8) -> Result<Vec<u8>> {
    encode_still_with_huffman(frame, quality, HuffmanMode::Optimized)
}

/// Encode one frame as a JPEG still at `quality`, with an explicit
/// Huffman mode (optimised per-image tables or the standard Annex K
/// tables). The quantised coefficients - and therefore the decoded
/// pixels - are identical under both modes; only the entropy coding
/// (and DHT segment) differs.
pub fn encode_still_with_huffman(frame: &Frame, quality: u8, mode: HuffmanMode) -> Result<Vec<u8>> {
    let mut builder = EncoderBuilder::new(CodecId::Mjpeg, MediaType::Video);
    builder
        .options
        .set("quality", quality.clamp(1, 100).to_string());
    builder.options.set(
        "huffman",
        match mode {
            HuffmanMode::Optimized => "optimal",
            HuffmanMode::Standard => "standard",
        },
    );
    let encoder = MjpegEncoder::new(&builder)?;
    encoder.encode_frame(frame)
}

fn sample(src: &Source, plane: usize, x: usize, y: usize) -> f64 {
    let (pw, ph) = plane_dims(src.format, plane, src.width, src.height);
    let plane = &src.planes[plane];
    let cx = x.min(pw - 1);
    let cy = y.min(ph - 1);
    let idx = plane.offset + cy * plane.linesize + cx;
    f64::from(*plane.buffer.data().get(idx).unwrap_or(&128)) - 128.0
}

/// One entropy-coded symbol of a block, as emitted by
/// [`visit_block_symbols`]. Amplitude bits are not part of the symbol:
/// they are table-independent, so frequency counting and writing share
/// this stream and can never disagree about the symbol sequence.
#[derive(Debug, Clone, Copy)]
enum BlockSymbol {
    /// DC difference against the previous block of the same component.
    Dc { category: u32, diff: i32 },
    /// AC run/size symbol with its coefficient value (`size` is the
    /// magnitude category; 0 for the EOB and ZRL symbols, which carry
    /// no amplitude bits).
    Ac { sym: u8, size: u32, value: i32 },
}

/// Visit one block's symbols in coding order: the DC difference first,
/// then AC run/size symbols in zigzag order with ZRL (0xF0) for zero
/// runs of 16 or more, and a trailing EOB unless the last zigzag
/// position is coded (record_block in mjpegenc.c).
fn visit_block_symbols(coeff: &[i32; 64], prev_dc: &mut i32, emit: &mut impl FnMut(BlockSymbol)) {
    let dc = coeff[0];
    let diff = dc - *prev_dc;
    *prev_dc = dc;
    emit(BlockSymbol::Dc {
        category: magnitude_category(diff),
        diff,
    });

    let mut last = 0usize;
    for scan in 1..64usize {
        if coeff[ZIGZAG[scan]] != 0 {
            last = scan;
        }
    }
    let mut run: u32 = 0;
    for scan in 1..=last {
        let val = coeff[ZIGZAG[scan]];
        if val == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            emit(BlockSymbol::Ac {
                sym: 0xf0,
                size: 0,
                value: 0,
            });
            run -= 16;
        }
        let size = magnitude_category(val);
        emit(BlockSymbol::Ac {
            sym: ((run << 4) | size) as u8,
            size,
            value: val,
        });
        run = 0;
    }
    if last < 63 {
        emit(BlockSymbol::Ac {
            sym: 0x00,
            size: 0,
            value: 0,
        });
    }
}

/// One quantised block from pass 1, in MCU coding order.
#[derive(Debug, Clone, Copy)]
struct QuantizedBlock {
    coeff: [i32; 64],
    is_luma: bool,
    /// Index into the per-component previous-DC array (its plane).
    dc_index: usize,
}

/// DCT + quantise every block of the frame into coding order. This is
/// pass 1 of the two-pass encode: the stored coefficients are the exact
/// values both the frequency counting and the entropy writing passes
/// consume, so the optimised tables always describe the emitted stream.
fn collect_blocks(
    src: &Source,
    quant_luma: &[u8; 64],
    quant_chroma: &[u8; 64],
) -> Result<Vec<QuantizedBlock>> {
    let (comps, mcu_w, mcu_h) = components_for(src.format).ok_or(Error::InvalidArgument)?;
    let mcu_cols = (src.width as usize).div_ceil(mcu_w);
    let mcu_rows = (src.height as usize).div_ceil(mcu_h);
    let mut blocks: Vec<QuantizedBlock> = Vec::new();
    let mut block = [0.0f64; 64];
    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            for comp in comps {
                for vy in 0..comp.v {
                    for hx in 0..comp.h {
                        let origin_x = mx * comp.h * 8 + hx * 8;
                        let origin_y = my * comp.v * 8 + vy * 8;
                        for y in 0..8 {
                            for x in 0..8 {
                                block[y * 8 + x] =
                                    sample(src, comp.plane, origin_x + x, origin_y + y);
                            }
                        }
                        let coeffs = fdct(&block);
                        let quant = if comp.quant == 0 {
                            quant_luma
                        } else {
                            quant_chroma
                        };
                        blocks.push(QuantizedBlock {
                            coeff: quantize(&coeffs, quant),
                            is_luma: comp.quant == 0,
                            dc_index: comp.plane.min(2),
                        });
                    }
                }
            }
        }
    }
    Ok(blocks)
}

/// Count DC/AC symbol frequencies over the collected blocks, replaying
/// the per-component previous-DC chain exactly as the writing pass will.
fn count_frequencies(blocks: &[QuantizedBlock]) -> Frequencies {
    let mut freq = Frequencies {
        dc_luma: [0; 256],
        dc_chroma: [0; 256],
        ac_luma: [0; 256],
        ac_chroma: [0; 256],
    };
    let mut prev_dc = [0i32; 3];
    for block in blocks {
        let dc_freq = if block.is_luma {
            &mut freq.dc_luma
        } else {
            &mut freq.dc_chroma
        };
        let ac_freq = if block.is_luma {
            &mut freq.ac_luma
        } else {
            &mut freq.ac_chroma
        };
        visit_block_symbols(
            &block.coeff,
            &mut prev_dc[block.dc_index],
            &mut |sym| match sym {
                BlockSymbol::Dc { category, .. } => dc_freq[category as usize] += 1,
                BlockSymbol::Ac { sym, .. } => ac_freq[sym as usize] += 1,
            },
        );
    }
    freq
}

fn write_block(
    writer: &mut BitWriter,
    coeff: &[i32; 64],
    is_luma: bool,
    prev_dc: &mut i32,
    tables: &ImageTables,
) -> Result<()> {
    let dc_table = tables.dc_table(is_luma);
    let ac_table = tables.ac_table(is_luma);
    let mut result: Result<()> = Ok(());
    visit_block_symbols(coeff, prev_dc, &mut |sym| {
        if result.is_err() {
            return;
        }
        result = match sym {
            BlockSymbol::Dc { category, diff } => {
                let dc_sym = category as usize;
                if dc_table.sizes[dc_sym] == 0 {
                    Err(Error::InvalidData)
                } else {
                    writer.write_bits(u32::from(dc_table.codes[dc_sym]), dc_table.sizes[dc_sym]);
                    if category > 0 {
                        writer.write_bits(amplitude_bits(diff, category), category as u8);
                    }
                    Ok(())
                }
            }
            BlockSymbol::Ac { sym, size, value } => {
                let ac_sym = sym as usize;
                if ac_table.sizes[ac_sym] == 0 {
                    Err(Error::InvalidData)
                } else {
                    writer.write_bits(u32::from(ac_table.codes[ac_sym]), ac_table.sizes[ac_sym]);
                    if size > 0 {
                        writer.write_bits(amplitude_bits(value, size), size as u8);
                    }
                    Ok(())
                }
            }
        };
    });
    result
}

fn push_marker(out: &mut Vec<u8>, marker: u8) {
    out.push(0xff);
    out.push(marker);
}

fn push_segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    push_marker(out, marker);
    let len = (payload.len() + 2) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn encode_image(
    src: &Source,
    quant_luma: &[u8; 64],
    quant_chroma: &[u8; 64],
    mode: HuffmanMode,
) -> Result<Vec<u8>> {
    let (comps, _, _) = components_for(src.format).ok_or(Error::InvalidArgument)?;
    let color = comps.len() > 1;

    // Pass 1: quantise every block, then (in optimised mode) count the
    // symbol frequencies and build this frame's Huffman tables.
    let blocks = collect_blocks(src, quant_luma, quant_chroma)?;
    let tables = match mode {
        HuffmanMode::Standard => ImageTables::standard(),
        HuffmanMode::Optimized => {
            let freq = count_frequencies(&blocks);
            ImageTables::optimized(&freq, color)
        }
    };

    let mut out: Vec<u8> = Vec::new();

    push_marker(&mut out, 0xd8); // SOI
    // JFIF APP0 segment.
    let mut jfif: Vec<u8> = Vec::with_capacity(14);
    jfif.extend_from_slice(b"JFIF\0");
    jfif.extend_from_slice(&[1, 2, 0]); // version 1.2, density units: aspect only
    jfif.extend_from_slice(&1u16.to_be_bytes()); // Xdensity
    jfif.extend_from_slice(&1u16.to_be_bytes()); // Ydensity
    jfif.extend_from_slice(&[0, 0]); // thumbnail width/height
    push_segment(&mut out, 0xe0, &jfif);

    // DQT: table 0 = luminance, table 1 = chrominance (values in zigzag order).
    let mut dqt: Vec<u8> = Vec::new();
    dqt.push(0x00);
    for &idx in &ZIGZAG {
        dqt.push(quant_luma[idx]);
    }
    if color {
        dqt.push(0x01);
        for &idx in &ZIGZAG {
            dqt.push(quant_chroma[idx]);
        }
    }
    push_segment(&mut out, 0xdb, &dqt);

    // SOF0.
    let mut sof: Vec<u8> = Vec::new();
    sof.push(8); // precision
    sof.extend_from_slice(&(src.height as u16).to_be_bytes());
    sof.extend_from_slice(&(src.width as u16).to_be_bytes());
    sof.push(comps.len() as u8);
    for (i, comp) in comps.iter().enumerate() {
        sof.push((i + 1) as u8);
        sof.push(((comp.h << 4) | comp.v) as u8);
        sof.push(comp.quant);
    }
    push_segment(&mut out, 0xc0, &sof);

    // DHT: DC luma, DC chroma, AC luma, AC chroma (luma pair only for gray).
    push_segment(&mut out, 0xc4, &tables.dht_payload(color));

    // SOS.
    let mut sos: Vec<u8> = Vec::new();
    sos.push(comps.len() as u8);
    for (i, comp) in comps.iter().enumerate() {
        sos.push((i + 1) as u8);
        let (dc_id, ac_id) = if comp.quant == 0 {
            (0u8, 0u8)
        } else {
            (1u8, 1u8)
        };
        sos.push((dc_id << 4) | ac_id);
    }
    sos.extend_from_slice(&[0, 63, 0]); // Ss, Se, Ah/Al
    push_segment(&mut out, 0xda, &sos);

    // Pass 2: entropy-coded data from the collected blocks (MCU raster
    // order, blocks per component in raster order within the MCU).
    let mut writer = BitWriter::new();
    let mut prev_dc = [0i32; 3];
    for block in &blocks {
        write_block(
            &mut writer,
            &block.coeff,
            block.is_luma,
            &mut prev_dc[block.dc_index],
            &tables,
        )?;
    }
    out.extend_from_slice(&writer.finish());
    push_marker(&mut out, 0xd9); // EOI
    Ok(out)
}

impl Encoder for MjpegEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                self.source(frame)?;
                self.pending.push_back(frame.clone());
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        let Some(frame) = self.pending.pop_front() else {
            return if self.draining {
                Err(Error::Eof)
            } else {
                Err(Error::Again)
            };
        };
        let data = self.encode_frame(&frame)?;
        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

/// Registry entry for the native MJPEG encoder.
struct MjpegEncoderFactory;

impl EncoderFactory for MjpegEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Mjpeg,
            name: "mjpeg",
            long_name: "MJPEG (Motion JPEG) (native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::from_bits_truncate(
                CodecProperties::INTRA_ONLY.bits() | CodecProperties::LOSSY.bits(),
            ),
            supported_sample_formats: &[],
            supported_pixel_formats: SUPPORTED_PIXEL_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(MjpegEncoder::new(&builder)?))
    }
}

inventory::submit!(&MjpegEncoderFactory as &dyn EncoderFactory);
