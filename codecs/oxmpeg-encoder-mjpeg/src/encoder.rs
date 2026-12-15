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

fn check_huffman_option(builder: &EncoderBuilder) -> Result<()> {
    // FFmpeg mjpegenc option `huffman`: 0 = default, 1 = optimal.
    // M1 implements the standard Annex K tables only.
    match builder.options.get("huffman") {
        None => Ok(()),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "default" | "standard" | "0" => Ok(()),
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

/// The four standard Huffman tables.
#[derive(Debug, Clone, Copy)]
struct Tables {
    dc_luma: HuffTable,
    dc_chroma: HuffTable,
    ac_luma: HuffTable,
    ac_chroma: HuffTable,
}

impl Tables {
    fn new() -> Self {
        Self {
            dc_luma: HuffTable::new(&BITS_DC_LUMINANCE, &VAL_DC),
            dc_chroma: HuffTable::new(&BITS_DC_CHROMINANCE, &VAL_DC),
            ac_luma: HuffTable::new(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE),
            ac_chroma: HuffTable::new(&BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE),
        }
    }
}

/// Native MJPEG/JPEG encoder.
///
/// One packet per input frame, each a complete baseline JPEG still
/// (SOI..EOI); every frame is a keyframe. No progressive mode, no restart
/// markers, no optimised Huffman tables in M1.
pub struct MjpegEncoder {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    quality: u8,
    quant_luma: [u8; 64],
    quant_chroma: [u8; 64],
    tables: Tables,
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
        check_huffman_option(builder)?;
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
            tables: Tables::new(),
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// The resolved quality (1..=100) this encoder was opened with.
    pub fn quality(&self) -> u8 {
        self.quality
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
        encode_image(&src, &self.quant_luma, &self.quant_chroma, &self.tables)
    }
}

/// Encode one frame as a complete baseline JPEG still at `quality` (1..=100).
///
/// Convenience entry point for callers that do not need the `Encoder` pump.
pub fn encode_still(frame: &Frame, quality: u8) -> Result<Vec<u8>> {
    let mut builder = EncoderBuilder::new(CodecId::Mjpeg, MediaType::Video);
    builder
        .options
        .set("quality", quality.clamp(1, 100).to_string());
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

fn encode_block(
    writer: &mut BitWriter,
    coeff: &[i32; 64],
    is_luma: bool,
    prev_dc: &mut i32,
    tables: &Tables,
) -> Result<()> {
    let (dc_table, ac_table) = if is_luma {
        (&tables.dc_luma, &tables.ac_luma)
    } else {
        (&tables.dc_chroma, &tables.ac_chroma)
    };
    // DC coefficient, delta coded against the previous block of this component.
    let dc = coeff[0];
    let diff = dc - *prev_dc;
    *prev_dc = dc;
    let category = magnitude_category(diff);
    let dc_sym = category as usize;
    if dc_table.sizes[dc_sym] == 0 {
        return Err(Error::InvalidData);
    }
    writer.write_bits(u32::from(dc_table.codes[dc_sym]), dc_table.sizes[dc_sym]);
    if category > 0 {
        writer.write_bits(amplitude_bits(diff, category), category as u8);
    }

    // AC coefficients in zigzag order, run-length coded.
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
            emit_ac(writer, ac_table, 0xf0)?;
            run -= 16;
        }
        let size = magnitude_category(val);
        let sym = ((run << 4) | size) as usize;
        emit_ac(writer, ac_table, sym)?;
        writer.write_bits(amplitude_bits(val, size), size as u8);
        run = 0;
    }
    // Output EOB only if not already 64 values (record_block in mjpegenc.c).
    if last < 63 {
        emit_ac(writer, ac_table, 0x00)?;
    }
    Ok(())
}

fn emit_ac(writer: &mut BitWriter, table: &HuffTable, sym: usize) -> Result<()> {
    if table.sizes[sym] == 0 {
        return Err(Error::InvalidData);
    }
    writer.write_bits(u32::from(table.codes[sym]), table.sizes[sym]);
    Ok(())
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
    tables: &Tables,
) -> Result<Vec<u8>> {
    let (comps, mcu_w, mcu_h) = components_for(src.format).ok_or(Error::InvalidArgument)?;
    let color = comps.len() > 1;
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
    let mut dht: Vec<u8> = Vec::new();
    let put_table = |id: u8, bits: &[u8; 17], vals: &[u8], dht: &mut Vec<u8>| {
        dht.push(id);
        dht.extend_from_slice(&bits[1..]);
        dht.extend_from_slice(vals);
    };
    put_table(0x00, &BITS_DC_LUMINANCE, &VAL_DC, &mut dht);
    if color {
        put_table(0x01, &BITS_DC_CHROMINANCE, &VAL_DC, &mut dht);
    }
    put_table(0x10, &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE, &mut dht);
    if color {
        put_table(0x11, &BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE, &mut dht);
    }
    push_segment(&mut out, 0xc4, &dht);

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

    // Entropy-coded data, MCUs in raster order, blocks per component in
    // raster order within the MCU.
    let mut writer = BitWriter::new();
    let mut prev_dc = [0i32; 3];
    let mcu_cols = (src.width as usize).div_ceil(mcu_w);
    let mcu_rows = (src.height as usize).div_ceil(mcu_h);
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
                        let values = quantize(&coeffs, quant);
                        let dc_index = comp.plane.min(2);
                        encode_block(
                            &mut writer,
                            &values,
                            comp.quant == 0,
                            &mut prev_dc[dc_index],
                            tables,
                        )?;
                    }
                }
            }
        }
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
