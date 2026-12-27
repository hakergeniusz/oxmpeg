//! TIFF image decoding, following FFmpeg `libavcodec/tiff.c` (`decode_frame`,
//! `tiff_decode_tag`, `tiff_unpack_strip`, `init_image`).
//!
//! Baseline coverage: both byte orders, the first IFD, strip-based images,
//! compression none/CCITT RLE/G3/G4/LZW/Deflate/PackBits, photometric
//! white-is-zero, black-is-zero, RGB, palette, separated and YCbCr,
//! 8/16 bits per sample, interleaved planes, predictor 2 and both fill
//! orders.

use std::io::Read;

use flate2::read::ZlibDecoder;
use oxmpeg_core::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use tracing::{debug, warn};

use crate::ifd::{TYPE_BYTE, TYPE_LONG, TYPE_RATIONAL, TYPE_SHORT, Tiff, invalid, type_size};
use crate::lzw::LzwDecoder;

// IFD tags (FFmpeg libavcodec/tiff.h).
const TAG_WIDTH: u16 = 0x100;
const TAG_HEIGHT: u16 = 0x101;
const TAG_BPP: u16 = 0x102;
const TAG_COMPR: u16 = 0x103;
const TAG_PHOTOMETRIC: u16 = 0x106;
const TAG_FILL_ORDER: u16 = 0x10A;
const TAG_STRIP_OFFS: u16 = 0x111;
const TAG_SAMPLES_PER_PIXEL: u16 = 0x115;
const TAG_ROWSPERSTRIP: u16 = 0x116;
const TAG_STRIP_SIZE: u16 = 0x117;
const TAG_XRES: u16 = 0x11A;
const TAG_YRES: u16 = 0x11B;
const TAG_PLANAR: u16 = 0x11C;
const TAG_PREDICTOR: u16 = 0x13D;
const TAG_PAL: u16 = 0x140;
const TAG_TILE_WIDTH: u16 = 0x142;
const TAG_TILE_LENGTH: u16 = 0x143;
const TAG_TILE_OFFSETS: u16 = 0x144;
const TAG_TILE_BYTE_COUNTS: u16 = 0x145;
const TAG_YCBCR_SUBSAMPLING: u16 = 0x212;

// Photometric interpretations.
const PHOTOMETRIC_WHITE_IS_ZERO: i32 = 0;
const PHOTOMETRIC_BLACK_IS_ZERO: i32 = 1;
const PHOTOMETRIC_SEPARATED: i32 = 5;
const PHOTOMETRIC_YCBCR: i32 = 6;
const PHOTOMETRIC_NONE: i32 = -1;

// Compression schemes.
const COMPR_NONE: u32 = 1;
const COMPR_CCITT_RLE: u32 = 2;
const COMPR_G3: u32 = 3;
const COMPR_G4: u32 = 4;
const COMPR_LZW: u32 = 5;
const COMPR_DEFLATE: u32 = 8;
const COMPR_ADOBE_DEFLATE: u32 = 32946;
const COMPR_PACKBITS: u32 = 32773;

// Tags carrying fax decoding options.
const TAG_T4_OPTIONS: u16 = 0x124;
const TAG_T6_OPTIONS: u16 = 0x125;

/// Decoder state for one TIFF image, mirroring FFmpeg's `TiffContext`.
pub(crate) struct TiffContext {
    pub width: u32,
    pub height: u32,
    pub le: bool,
    bpp: u32,
    bppcount: u32,
    palette: [u32; 256],
    palette_is_set: bool,
    compr: u32,
    photometric: i32,
    planar: bool,
    predictor: u32,
    fill_order: u32,
    res: [u32; 4],
    sar: Rational,
    strips: u32,
    rps: u32,
    sot: u16,
    sstype: u16,
    stripsizesoff: usize,
    stripsize: u32,
    stripoff: u32,
    strippos: usize,
    subsampling: [i32; 2],
    t4_options: u32,
    t6_options: u32,
    is_tiled: bool,
    tile_width: u32,
    tile_length: u32,
    tile_offsets_offset: usize,
    tile_byte_counts_offset: usize,
}

impl TiffContext {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            le: false,
            bpp: 1,
            bppcount: 1,
            palette: [0; 256],
            palette_is_set: false,
            compr: COMPR_NONE,
            photometric: PHOTOMETRIC_NONE,
            planar: false,
            predictor: 0,
            fill_order: 0,
            res: [0; 4],
            sar: Rational::new(0, 1),
            strips: 0,
            rps: 0,
            sot: 0,
            sstype: 0,
            stripsizesoff: 0,
            stripsize: 0,
            stripoff: 0,
            strippos: 0,
            subsampling: [1, 1],
            t4_options: 0,
            t6_options: 0,
            is_tiled: false,
            tile_width: 0,
            tile_length: 0,
            tile_offsets_offset: 0,
            tile_byte_counts_offset: 0,
        }
    }

    /// Parse a complete TIFF file into the fields needed by the decoder.
    pub fn read<'a>(&mut self, data: &'a [u8]) -> Result<Tiff<'a>> {
        let tiff = Tiff::parse(data)?;
        self.le = tiff.le;
        let ifd_offset = tiff.first_ifd()?;
        if ifd_offset as usize >= data.len() {
            return Err(invalid("IFD offset is greater than image size"));
        }
        let ifd = tiff.read_ifd(ifd_offset)?;
        if ifd.next != 0 {
            // FFmpeg decodes the first page unless the caller asks for a
            // later one; this baseline always decodes the first IFD.
            debug!(next_ifd = ifd.next, "tiff: ignoring additional IFDs");
        }
        self.parse_ifd(&tiff, &ifd)?;
        // Tiff is Copy; the caller needs it for strip-array reads.
        Ok(tiff)
    }

    fn parse_ifd(&mut self, tiff: &Tiff, ifd: &crate::ifd::Ifd) -> Result<()> {
        let mut last_tag = 0u32;
        for e in &ifd.entries {
            // FFmpeg tiff_decode_tag: tags must be strictly increasing,
            // except StripByteCounts which does not update last_tag.
            if u32::from(e.tag) <= last_tag {
                return Err(invalid("IFD tags are not in increasing order"));
            }
            if e.tag != TAG_STRIP_SIZE {
                last_tag = u32::from(e.tag);
            }
            self.parse_tag(tiff, e)?;
            if self.bpp > 128 {
                return Err(invalid(format!(
                    "unsupported image parameters (bpp={})",
                    self.bpp
                )));
            }
        }
        Ok(())
    }

    fn parse_tag(&mut self, tiff: &Tiff, e: &crate::ifd::Entry) -> Result<()> {
        let tag = e.tag;
        let field_type = e.field_type;
        let value = if e.count == 1 {
            match field_type {
                TYPE_BYTE | TYPE_SHORT | TYPE_LONG => tiff.value(e, 0)?,
                TYPE_RATIONAL => tiff.rational(e)?.0,
                _ => u32::MAX,
            }
        } else {
            0
        };
        let mut value2 = if e.count == 1 && field_type == TYPE_RATIONAL {
            let d = tiff.rational(e)?.1;
            if d == 0 {
                warn!("tiff: invalid denominator in rational");
                1
            } else {
                d
            }
        } else {
            1
        };
        if value2 == 0 {
            value2 = 1;
        }

        match tag {
            TAG_WIDTH => {
                if value > i32::MAX as u32 {
                    return Err(invalid("width too large"));
                }
                self.width = value;
            }
            TAG_HEIGHT => {
                if value > i32::MAX as u32 {
                    return Err(invalid("height too large"));
                }
                self.height = value;
            }
            TAG_BPP => {
                if e.count == 0 || e.count > 5 {
                    return Err(invalid(format!(
                        "unsupported format (bpp={}, {} components)",
                        value, e.count
                    )));
                }
                self.bppcount = e.count;
                if e.count == 1 {
                    self.bpp = value;
                } else {
                    match field_type {
                        TYPE_BYTE | TYPE_SHORT | TYPE_LONG => {
                            self.bpp = 0;
                            for i in 0..e.count as usize {
                                self.bpp = self.bpp.wrapping_add(tiff.value(e, i)?);
                            }
                        }
                        _ => self.bpp = u32::MAX,
                    }
                }
            }
            TAG_SAMPLES_PER_PIXEL => {
                if e.count != 1 {
                    return Err(invalid("samples per pixel requires a single value"));
                }
                if value == 0 || value > 5 {
                    return Err(invalid(format!("invalid samples per pixel {value}")));
                }
                if self.bppcount == 1 {
                    self.bpp = self.bpp.wrapping_mul(value);
                }
                self.bppcount = value;
            }
            TAG_COMPR => {
                self.compr = value;
                self.predictor = 0;
                match value {
                    COMPR_NONE | COMPR_PACKBITS | COMPR_LZW | COMPR_CCITT_RLE => {}
                    COMPR_G3 | COMPR_G4 => {}
                    COMPR_DEFLATE | COMPR_ADOBE_DEFLATE => {}
                    // Known schemes this implementation does not handle:
                    // JPEG.
                    6 | 7 | 0x886D => {
                        return Err(Error::PatchwelcomeNotImplemented.with_context(format!(
                            "tiff: compression {value} is not implemented"
                        )));
                    }
                    _ => {
                        return Err(invalid(format!("unknown compression method {value}")));
                    }
                }
                debug!(compression = value, "tiff: compression");
            }
            TAG_ROWSPERSTRIP => {
                let mut v = value;
                if v == 0 || (field_type == TYPE_LONG && v == u32::MAX) {
                    v = self.height;
                }
                self.rps = v.min(self.height);
            }
            TAG_STRIP_OFFS => {
                if e.count == 1 {
                    if value > i32::MAX as u32 {
                        return Err(invalid("strip offset too large"));
                    }
                    self.strippos = 0;
                    self.stripoff = value;
                } else {
                    self.strippos = e.data_pos;
                }
                self.strips = e.count;
                if self.strips == self.bppcount {
                    self.rps = self.height;
                }
                self.sot = field_type;
            }
            TAG_STRIP_SIZE => {
                if e.count == 1 {
                    if value > i32::MAX as u32 {
                        return Err(invalid("strip size too large"));
                    }
                    self.stripsizesoff = 0;
                    self.stripsize = value;
                    self.strips = 1;
                } else {
                    self.stripsizesoff = e.data_pos;
                }
                self.strips = e.count;
                self.sstype = field_type;
            }
            TAG_XRES | TAG_YRES => {
                let offset = if tag == TAG_YRES { 2 } else { 0 };
                self.res[offset] = value;
                self.res[offset + 1] = value2;
                self.update_sar();
            }
            TAG_TILE_OFFSETS => {
                self.tile_offsets_offset = e.data_pos;
                self.is_tiled = true;
            }
            TAG_TILE_BYTE_COUNTS => self.tile_byte_counts_offset = e.data_pos,
            TAG_TILE_WIDTH => {
                if value > i32::MAX as u32 {
                    return Err(invalid("tile width too large"));
                }
                self.tile_width = value;
            }
            TAG_TILE_LENGTH => {
                if value > i32::MAX as u32 {
                    return Err(invalid("tile length too large"));
                }
                self.tile_length = value;
            }
            TAG_PREDICTOR => {
                if value > i32::MAX as u32 {
                    return Err(invalid("predictor too large"));
                }
                self.predictor = value;
            }
            TAG_PAL => {
                let Some(tsize) = type_size(field_type) else {
                    return Err(invalid("invalid palette type"));
                };
                let n = (e.count / 3) as usize;
                if n > 256 {
                    return Err(invalid("palette too large"));
                }
                let shift = (tsize as u32 - 1) << 3;
                if shift > 31 {
                    return Err(invalid("palette shift out of range"));
                }
                for i in 0..n {
                    let r = tiff.value(e, i)? >> shift;
                    let g = tiff.value(e, n + i)? >> shift;
                    let b = tiff.value(e, 2 * n + i)? >> shift;
                    self.palette[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
                self.palette_is_set = true;
            }
            TAG_PHOTOMETRIC => match value {
                0..=3 | 5 | 6 => self.photometric = value as i32,
                // Alpha mask, CIE/ICC/ITU Lab, log L, log Luv: accepted by
                // FFmpeg's tag parser but rejected as unsupported by the
                // decoder; CFA and linear raw belong to DNG support.
                4 | 8..=10 | 32803 | 32844 | 32845 | 34892 => {
                    return Err(Error::PatchwelcomeNotImplemented.with_context(format!(
                        "tiff: photometric interpretation {value} is not implemented"
                    )));
                }
                _ => {
                    return Err(invalid(format!(
                        "photometric interpretation {value} is unknown"
                    )));
                }
            },
            TAG_FILL_ORDER => {
                let mut v = value;
                if !(1..=2).contains(&v) {
                    warn!(value = v, "tiff: unknown fill order, using 1");
                    v = 1;
                }
                self.fill_order = v - 1;
            }
            TAG_PLANAR => self.planar = value == 2,
            TAG_YCBCR_SUBSAMPLING => {
                if e.count != 2 {
                    return Err(invalid("subsampling count invalid"));
                }
                for i in 0..2 {
                    let v = tiff.value(e, i)?;
                    if v == 0 {
                        return Err(invalid("subsampling is invalid"));
                    }
                    self.subsampling[i] = v as i32;
                }
            }
            // Store fax options independently of tag order; only the
            // matching option is used at decode time.
            TAG_T4_OPTIONS => self.t4_options = value,
            TAG_T6_OPTIONS => self.t6_options = value,
            _ => {}
        }
        Ok(())
    }

    /// FFmpeg `set_sar`: keep the four resolution values and derive the
    /// sample aspect ratio once all of them are known.
    fn update_sar(&mut self) {
        if self.res.iter().all(|&v| v != 0) {
            let mut num = u64::from(self.res[2]) * u64::from(self.res[1]);
            let mut den = u64::from(self.res[0]) * u64::from(self.res[3]);
            if num > i64::MAX as u64 || den > i64::MAX as u64 {
                num >>= 1;
                den >>= 1;
            }
            let (num, den) = reduce_ratio(num, den, i32::MAX as u64);
            if den != 0 {
                self.sar = Rational::new(num as i32, den as i32);
            }
        }
    }

    /// FFmpeg `init_image`: pick the output pixel format from the component
    /// layout (`planar * 10000 + bpp * 10 + bppcount` there; planar layouts
    /// are still rejected earlier).
    pub fn init_image(&self) -> Result<ImageSpec> {
        if self.bpp > 128 || self.bppcount >= 10 {
            return Err(invalid(format!(
                "unsupported image parameters: bpp={}, bppcount={}",
                self.bpp, self.bppcount
            )));
        }
        let mut create_gray_palette = false;
        let format = match (self.bpp, self.bppcount) {
            (1, 1) => {
                if self.palette_is_set {
                    // FFmpeg falls through from the 1-bit case to the
                    // 2/4-bit palette case: PAL8, palette already set.
                    PixelFormat::Pal8
                } else {
                    PixelFormat::MonoBlack
                }
            }
            (2, 1) | (4, 1) => {
                if !self.palette_is_set {
                    create_gray_palette = true;
                }
                PixelFormat::Pal8
            }
            (8, 1) => {
                if self.palette_is_set {
                    PixelFormat::Pal8
                } else {
                    PixelFormat::Gray8
                }
            }
            (16, 1) => {
                if self.le {
                    PixelFormat::Gray16le
                } else {
                    PixelFormat::Gray16be
                }
            }
            // FFmpeg keys on the summed bit depth: 16 means two 8-bit
            // components (YA8), 32 means two 16-bit ones (YA16).
            (16, 2) => PixelFormat::Ya8,
            (32, 2) => {
                if self.le {
                    PixelFormat::Ya16le
                } else {
                    PixelFormat::Ya16be
                }
            }
            (24, 3) => {
                if self.photometric == PHOTOMETRIC_YCBCR {
                    self.yuv_format()?
                } else {
                    PixelFormat::Rgb24
                }
            }
            (32, 4) => {
                // Separated (CMYK) data is expanded to RGB0 in place;
                // oxmpeg's RGB0 is `Rgbx`, byte-identical to FFmpeg's.
                if self.photometric == PHOTOMETRIC_SEPARATED {
                    PixelFormat::Rgbx
                } else {
                    PixelFormat::Rgba
                }
            }
            (40, 5) => {
                if self.photometric == PHOTOMETRIC_SEPARATED {
                    PixelFormat::Rgba
                } else {
                    return Err(Error::PatchwelcomeNotImplemented.with_context(
                        "tiff: bpp=40 without PHOTOMETRIC_SEPARATED is unsupported",
                    ));
                }
            }
            (48, 3) => {
                if self.le {
                    PixelFormat::Rgb48le
                } else {
                    PixelFormat::Rgb48be
                }
            }
            (64, 4) => {
                if self.le {
                    PixelFormat::Rgba64le
                } else {
                    PixelFormat::Rgba64be
                }
            }
            _ => {
                return Err(Error::PatchwelcomeNotImplemented.with_context(format!(
                    "tiff: unsupported pixel layout (bpp={}, components={})",
                    self.bpp, self.bppcount
                )));
            }
        };
        // FFmpeg checks the chosen format's descriptor: YCbCr data must land
        // in a planar, non-RGB format with at least three components.
        if self.photometric == PHOTOMETRIC_YCBCR && !is_planar_yuv(format) {
            return Err(invalid("Unsupported YCbCr variant"));
        }
        Ok(ImageSpec {
            pixel_format: format,
            create_gray_palette,
        })
    }

    /// Planar YUV format for YCbCr data, from the subsampling tag
    /// (FFmpeg `init_image` case 243).
    fn yuv_format(&self) -> Result<PixelFormat> {
        let format = match (self.subsampling[0], self.subsampling[1]) {
            (1, 1) => PixelFormat::Yuv444p,
            (2, 1) => PixelFormat::Yuv422p,
            (4, 1) => PixelFormat::Yuv411p,
            (1, 2) => PixelFormat::Yuv440p,
            (2, 2) => PixelFormat::Yuv420p,
            (4, 4) => PixelFormat::Yuv410p,
            _ => {
                return Err(Error::PatchwelcomeNotImplemented
                    .with_context("tiff: Unsupported YCbCr subsampling"));
            }
        };
        Ok(format)
    }

    /// Per-plane line size and height for the output format: one plane for
    /// packed formats, three for planar YUV.
    fn plane_specs(&self, format: PixelFormat) -> Result<Vec<PlaneSpec>> {
        let w = self.width as usize;
        let h = self.height as usize;
        if is_planar_yuv(format) {
            let sh = self.subsampling[0].max(1) as usize;
            let sv = self.subsampling[1].max(1) as usize;
            let cw = w.div_ceil(sh);
            let ch = h.div_ceil(sv);
            return Ok(vec![
                PlaneSpec {
                    linesize: w,
                    height: h,
                },
                PlaneSpec {
                    linesize: cw,
                    height: ch,
                },
                PlaneSpec {
                    linesize: cw,
                    height: ch,
                },
            ]);
        }
        Ok(vec![PlaneSpec {
            linesize: self.linesize(format)?,
            height: h,
        }])
    }

    /// Row size in bytes for a packed output format. For sub-byte palette
    /// images the row is widened to the FFmpeg in-place bit expansion size
    /// (`packed * 8 / bpp`) so expansion never writes past the plane; FFmpeg
    /// relies on linesize padding for the same writes.
    fn linesize(&self, format: PixelFormat) -> Result<usize> {
        let w = self.width as usize;
        let size = match format {
            PixelFormat::MonoBlack => w.div_ceil(8),
            PixelFormat::Pal8 => {
                if self.bpp < 8 {
                    let packed = (w * self.bpp as usize).div_ceil(8).max(1);
                    packed * (8 / self.bpp as usize)
                } else {
                    w
                }
            }
            PixelFormat::Gray8 => w,
            PixelFormat::Ya8 => w * 2,
            PixelFormat::Gray16le | PixelFormat::Gray16be => w * 2,
            PixelFormat::Ya16le | PixelFormat::Ya16be => w * 4,
            PixelFormat::Rgb24 => w * 3,
            PixelFormat::Rgba | PixelFormat::Rgbx => w * 4,
            PixelFormat::Rgb48le | PixelFormat::Rgb48be => w * 6,
            PixelFormat::Rgba64le | PixelFormat::Rgba64be => w * 8,
            other => {
                return Err(Error::PatchwelcomeNotImplemented
                    .with_context(format!("tiff: unsupported output pixel format {other:?}")));
            }
        };
        Ok(size)
    }

    /// Decode the image data into a frame.
    pub fn decode(&mut self, tiff: &Tiff, data: &[u8]) -> Result<Frame> {
        if self.width == 0 || self.height == 0 {
            return Err(invalid("zero image dimensions"));
        }
        if self.planar {
            return Err(
                Error::PatchwelcomeNotImplemented.with_context("tiff: planar configuration 2")
            );
        }
        if self.is_tiled {
            return Err(Error::PatchwelcomeNotImplemented.with_context(format!(
                "tiff: tiled images (tile {}x{}, offsets at {}, counts at {})",
                self.tile_width,
                self.tile_length,
                self.tile_offsets_offset,
                self.tile_byte_counts_offset
            )));
        }
        if self.strippos == 0 && self.stripoff == 0 {
            return Err(invalid("image data is missing"));
        }

        let spec = self.init_image()?;
        let specs = self.plane_specs(spec.pixel_format)?;
        let is_yuv = is_planar_yuv(spec.pixel_format);
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
        for s in &specs {
            let len = (s.linesize as u64)
                .checked_mul(s.height as u64)
                .filter(|&n| n <= (1u64 << 31))
                .ok_or_else(|| invalid("image too large"))? as usize;
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(len)
                .map_err(|_| invalid("image too large"))?;
            plane.resize(len, 0);
            planes.push(plane);
        }
        // Five-component separated (CMYKA) data is unpacked into a temporary
        // 5-byte-per-pixel buffer and converted to RGBA afterwards
        // (FFmpeg's `five_planes`).
        let five =
            self.photometric == PHOTOMETRIC_SEPARATED && spec.pixel_format == PixelFormat::Rgba;
        let stride = if five {
            specs[0].linesize * 5 / 4
        } else {
            specs[0].linesize
        };
        let mut five_plane: Vec<u8> = Vec::new();
        if five {
            let len = stride
                .checked_mul(self.height as usize)
                .ok_or_else(|| invalid("image too large"))?;
            five_plane.resize(len, 0);
        }

        let pal8 = spec.pixel_format == PixelFormat::Pal8;
        if self.rps == 0 || !self.rps.is_multiple_of(self.subsampling[1] as u32) {
            return Err(invalid(format!("rows per strip {} is invalid", self.rps)));
        }
        if self.strips == 1 && self.stripsize == 0 {
            warn!("tiff: image data size missing");
            self.stripsize = (data.len() as u64)
                .saturating_sub(u64::from(self.stripoff))
                .min(u64::from(u32::MAX)) as u32;
        }

        let mut remaining = data.len();
        let mut i: u32 = 0;
        while i < self.height {
            let strip = (i / self.rps) as usize;
            let ssize = if self.stripsizesoff != 0 {
                tiff.read_value(self.sstype, self.stripsizesoff, strip)?
            } else {
                self.stripsize
            };
            let soff = if self.strippos != 0 {
                tiff.read_value(self.sot, self.strippos, strip)?
            } else {
                self.stripoff
            } as usize;
            let ssize = ssize as usize;
            if soff > data.len() || ssize > data.len() - soff || ssize > remaining {
                return Err(invalid("invalid strip size/offset"));
            }
            remaining -= ssize;
            let lines = (self.rps).min(self.height - i) as usize;
            let result = if is_yuv {
                self.unpack_yuv_strip(
                    &mut planes,
                    &specs,
                    &data[soff..soff + ssize],
                    i as usize,
                    lines,
                )
            } else {
                let dst = if five {
                    &mut five_plane[..]
                } else {
                    &mut planes[0][..]
                };
                self.unpack_strip(
                    dst,
                    stride,
                    &data[soff..soff + ssize],
                    i as usize,
                    lines,
                    pal8,
                )
            };
            match result {
                Ok(()) => {}
                Err(err) => {
                    // FFmpeg (without AV_EF_EXPLODE) keeps the partially
                    // decoded image and stops at the first bad strip.
                    warn!(
                        strip = i / self.rps,
                        error = %err,
                        "tiff: strip decode failed, keeping partial image"
                    );
                    break;
                }
            }
            i += self.rps;
        }
        let decoded_height = i.min(self.height) as usize;

        if self.predictor == 2 {
            if is_yuv {
                return Err(Error::PatchwelcomeNotImplemented
                    .with_context("tiff: predictor 2 with YUV is unsupported"));
            }
            let dst = if five {
                &mut five_plane[..]
            } else {
                &mut planes[0][..]
            };
            self.apply_predictor(dst, stride, decoded_height, spec.pixel_format);
        }
        if self.photometric == PHOTOMETRIC_WHITE_IS_ZERO {
            let c: u8 = if pal8 {
                ((1u32 << self.bpp) - 1) as u8
            } else {
                255
            };
            let dst = if five {
                &mut five_plane[..]
            } else {
                &mut planes[0][..]
            };
            for row in 0..self.height as usize {
                for b in &mut dst[row * stride..(row + 1) * stride] {
                    *b = c.wrapping_sub(*b);
                }
            }
        }
        if self.photometric == PHOTOMETRIC_SEPARATED {
            match spec.pixel_format {
                // FFmpeg expands CMYK(A) to RGB(0)/RGBA in the output plane.
                PixelFormat::Rgbx => self.cmyk_to_rgb0(&mut planes[0], specs[0].linesize),
                PixelFormat::Rgba => {
                    self.cmyk_to_rgba(&mut planes[0], specs[0].linesize, &five_plane, stride)
                }
                // FFmpeg only converts the big-endian 16-bit variant.
                PixelFormat::Rgba64be => self.cmyk_to_rgba64be(&mut planes[0], specs[0].linesize),
                _ => {}
            }
        }

        let mut frame = Frame::new_video(self.width, self.height, spec.pixel_format);
        {
            let video = frame.video_mut().ok_or(Error::Bug)?;
            video.picture_type = PictureType::I;
            if self.photometric == PHOTOMETRIC_BLACK_IS_ZERO {
                video.color_trc = oxmpeg_core::color_trc::ColorTransferCharacteristic::Gamma22;
            }
            if self.sar.num != 0 || self.sar.den != 0 {
                video.sample_aspect_ratio = self.sar;
            }
            for (p, s) in planes.iter().zip(specs.iter()) {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(p),
                    offset: 0,
                    linesize: s.linesize,
                });
            }
            if pal8 {
                let mut pal = vec![0u8; 256 * 4];
                if self.palette_is_set {
                    for i in 0..256usize {
                        pal[i * 4..i * 4 + 4].copy_from_slice(&self.palette[i].to_le_bytes());
                    }
                } else if spec.create_gray_palette {
                    // create_gray_palette: 0xFF alpha, i*255/max replicated.
                    let max = (1u32 << self.bpp) - 1;
                    for i in 0..(1usize << self.bpp) {
                        let v = (i as u32 * 255 / max) as u8;
                        let word = 0xFF00_0000u32
                            | (u32::from(v) << 16)
                            | (u32::from(v) << 8)
                            | u32::from(v);
                        pal[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(&pal),
                    offset: 0,
                    linesize: 256 * 4,
                });
            }
        }
        frame.flags |= FrameFlags::KEY;
        debug!(
            width = self.width,
            height = self.height,
            format = ?spec.pixel_format,
            "tiff: decoded image"
        );
        Ok(frame)
    }

    /// Decode one strip (`tiff_unpack_strip`), writing rows starting at
    /// `strip_start` in the plane buffer.
    fn unpack_strip(
        &mut self,
        plane: &mut [u8],
        stride: usize,
        src: &[u8],
        strip_start: usize,
        lines: usize,
        pal8: bool,
    ) -> Result<()> {
        if src.is_empty() {
            return Err(invalid("empty strip"));
        }
        let mut width = ((self.width as u64 * u64::from(self.bpp) + 7) >> 3) as usize;
        if self.planar {
            width /= self.bppcount.max(1) as usize;
        }
        let args = StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        };
        match self.compr {
            COMPR_DEFLATE | COMPR_ADOBE_DEFLATE => self.unpack_zlib(args),
            COMPR_LZW => self.unpack_lzw(args),
            COMPR_PACKBITS => self.unpack_packbits(args),
            COMPR_CCITT_RLE | COMPR_G3 | COMPR_G4 => self.unpack_fax(args),
            _ => self.unpack_raw(args),
        }
    }

    /// FFmpeg `tiff_unpack_fax`: CCITT RLE/G3/G4 into the 1-bit plane.
    fn unpack_fax(&mut self, args: StripArgs<'_, '_>) -> Result<()> {
        let StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        } = args;
        if self.width == 0 || self.height == 0 {
            return Err(invalid("zero image dimension"));
        }
        if stride == 0 {
            return Err(invalid("zero stride"));
        }
        let reversed;
        let src = if self.fill_order != 0 {
            reversed = src.iter().map(|b| b.reverse_bits()).collect::<Vec<_>>();
            &reversed[..]
        } else {
            src
        };
        let start = strip_start
            .checked_mul(stride)
            .ok_or_else(|| invalid("fax strip offset overflow"))?;
        let stride_lines = stride
            .checked_mul(lines)
            .ok_or_else(|| invalid("fax strip size overflow"))?;
        let end = start
            .checked_add(stride_lines)
            .ok_or_else(|| invalid("fax strip end overflow"))?
            .min(plane.len());
        let fax_opts = match self.compr {
            COMPR_G4 => self.t6_options,
            _ => self.t4_options,
        };
        crate::faxcompr::ccitt_unpack(
            &mut plane[start..end],
            self.width as usize,
            lines,
            stride,
            src,
            self.compr,
            fax_opts,
        )?;
        if self.bpp < 8 && pal8 {
            for line in 0..lines {
                let row = strip_start
                    .checked_add(line)
                    .ok_or_else(|| invalid("fax row offset overflow"))?;
                let dst = self.row_mut(plane, stride, row)?;
                let packed = dst.to_vec();
                self.horizontal_fill(self.bpp, dst, Some(&packed), 1, width, 0)?;
            }
        }
        Ok(())
    }

    /// Inflate a Deflate-compressed strip (FFmpeg `tiff_uncompress`): at most
    /// `cap` bytes, de-inverting the source first when the fill order is 2.
    fn inflate(&self, src: &[u8], cap: usize) -> Result<Vec<u8>> {
        let reversed;
        let src = if self.fill_order != 0 {
            reversed = src.iter().map(|b| b.reverse_bits()).collect::<Vec<_>>();
            &reversed[..]
        } else {
            src
        };
        let mut out: Vec<u8> = Vec::new();
        let mut decoder = ZlibDecoder::new(src);
        let mut buf = [0u8; 16 * 1024];
        loop {
            let n = decoder
                .read(&mut buf)
                .map_err(|e| invalid(format!("zlib inflate failed: {e}")))?;
            if n == 0 {
                break;
            }
            if out.len() + n > cap {
                return Err(invalid("deflated strip is larger than expected"));
            }
            out.extend_from_slice(&buf[..n]);
        }
        Ok(out)
    }

    /// Decode one strip of YCbCr data (FFmpeg `tiff_unpack_strip` with
    /// `is_yuv`): each decoded line is a block row of luma samples followed by
    /// one U and one V sample per block, spread by `unpack_yuv`.
    fn unpack_yuv_strip(
        &mut self,
        planes: &mut [Vec<u8>],
        specs: &[PlaneSpec],
        src: &[u8],
        strip_start: usize,
        lines: usize,
    ) -> Result<()> {
        if src.is_empty() {
            return Err(invalid("empty strip"));
        }
        let sub0 = self.subsampling[0].max(1) as usize;
        let sub1 = self.subsampling[1].max(1) as usize;
        if self.width == 0 || self.height == 0 {
            return Err(invalid("zero image dimension"));
        }
        if sub0 == 0 || sub1 == 0 {
            return Err(invalid("invalid subsampling"));
        }
        if matches!(self.compr, COMPR_CCITT_RLE | COMPR_G3 | COMPR_G4) {
            return Err(invalid("fax compression is invalid with YUV output"));
        }
        let width = self.width as usize;
        let blocks = (width - 1) / sub0 + 1;
        let plane_width = blocks
            .checked_mul(sub0)
            .and_then(|v| v.checked_mul(sub1))
            .and_then(|v| v.checked_add(blocks.checked_mul(2)?))
            .ok_or_else(|| invalid("YCbCr plane width overflow"))?;
        let rows = lines.div_ceil(sub1);
        let linesizes: Vec<usize> = specs.iter().map(|s| s.linesize).collect();
        let mut line = vec![0u8; plane_width];
        match self.compr {
            COMPR_DEFLATE | COMPR_ADOBE_DEFLATE => {
                let cap = plane_width
                    .checked_mul(lines)
                    .ok_or_else(|| invalid("strip too large"))?;
                let out = self.inflate(src, cap)?;
                let needed = plane_width
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("YCbCr strip size overflow"))?;
                if out.len() < needed {
                    return Err(invalid(format!(
                        "deflated {} bytes, but {} are needed",
                        out.len(),
                        needed
                    )));
                }
                for r in 0..rows {
                    let row_start = r
                        .checked_mul(plane_width)
                        .ok_or_else(|| invalid("YCbCr row offset overflow"))?;
                    line.copy_from_slice(
                        &out[row_start
                            ..row_start
                                .checked_add(plane_width)
                                .ok_or_else(|| invalid("YCbCr row end overflow"))?],
                    );
                    let lnum = strip_start
                        .checked_add(
                            r.checked_mul(sub1)
                                .ok_or_else(|| invalid("YCbCr strip row overflow"))?,
                        )
                        .ok_or_else(|| invalid("YCbCr strip row overflow"))?;
                    self.unpack_yuv(planes, &linesizes, &line, lnum)?;
                }
            }
            COMPR_LZW => {
                let reversed;
                let src = if self.fill_order != 0 {
                    reversed = src.iter().map(|b| b.reverse_bits()).collect::<Vec<_>>();
                    &reversed[..]
                } else {
                    src
                };
                if src.len() > 1 && src[0] == 0 && src[1] & 1 == 1 {
                    warn!("tiff: old style LZW is unsupported");
                }
                let mut lzw = LzwDecoder::new(src);
                for r in 0..rows {
                    let pixels = lzw.decode(&mut line);
                    if pixels < plane_width {
                        return Err(invalid(format!(
                            "LZW decoded only {pixels} bytes of {plane_width}"
                        )));
                    }
                    let lnum = strip_start
                        .checked_add(
                            r.checked_mul(sub1)
                                .ok_or_else(|| invalid("YCbCr strip row overflow"))?,
                        )
                        .ok_or_else(|| invalid("YCbCr strip row overflow"))?;
                    self.unpack_yuv(planes, &linesizes, &line, lnum)?;
                }
            }
            COMPR_PACKBITS => {
                let mut pos = 0usize;
                for r in 0..rows {
                    let mut pixels = 0usize;
                    while pixels < plane_width {
                        if src.len() - pos < 2 {
                            return Err(invalid("packbits read went out of bounds"));
                        }
                        let raw = src[pos];
                        pos += 1;
                        let code = if self.fill_order != 0 {
                            raw.reverse_bits() as i8
                        } else {
                            raw as i8
                        };
                        if code >= 0 {
                            let code = code as usize + 1;
                            if pixels + code > plane_width || src.len() - pos < code {
                                return Err(invalid("packbits copy went out of bounds"));
                            }
                            line[pixels..pixels + code].copy_from_slice(&src[pos..pos + code]);
                            pos += code;
                            pixels += code;
                        } else if code != -128 {
                            let code = (-(code as i32)) as usize + 1;
                            if pixels + code > plane_width {
                                return Err(invalid("packbits run went out of bounds"));
                            }
                            let c = src[pos];
                            pos += 1;
                            line[pixels..pixels + code].fill(c);
                            pixels += code;
                        }
                    }
                    if self.fill_order != 0 {
                        for b in line.iter_mut() {
                            *b = b.reverse_bits();
                        }
                    }
                    let lnum = strip_start
                        .checked_add(
                            r.checked_mul(sub1)
                                .ok_or_else(|| invalid("YCbCr strip row overflow"))?,
                        )
                        .ok_or_else(|| invalid("YCbCr strip row overflow"))?;
                    self.unpack_yuv(planes, &linesizes, &line, lnum)?;
                }
            }
            _ => {
                let mut pos = 0usize;
                for r in 0..rows {
                    if src.len() - pos < plane_width {
                        return Err(invalid("truncated strip"));
                    }
                    if self.fill_order == 0 {
                        line.copy_from_slice(&src[pos..pos + plane_width]);
                    } else {
                        for i in 0..plane_width {
                            line[i] = src[pos + i].reverse_bits();
                        }
                    }
                    pos += plane_width;
                    let lnum = strip_start
                        .checked_add(
                            r.checked_mul(sub1)
                                .ok_or_else(|| invalid("YCbCr strip row overflow"))?,
                        )
                        .ok_or_else(|| invalid("YCbCr strip row overflow"))?;
                    self.unpack_yuv(planes, &linesizes, &line, lnum)?;
                }
            }
        }
        Ok(())
    }

    /// FFmpeg `unpack_yuv`: spread one block row of YCbCr samples into the
    /// luma and chroma planes.
    fn unpack_yuv(
        &self,
        planes: &mut [Vec<u8>],
        linesizes: &[usize],
        src: &[u8],
        lnum: usize,
    ) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(invalid("zero image dimension"));
        }
        let sub0 = self.subsampling[0].max(1) as usize;
        let sub1 = self.subsampling[1].max(1) as usize;
        let width = self.width as usize;
        let height = self.height as usize;
        let blocks = (width - 1) / sub0 + 1;
        let chroma_row = (lnum / sub1).min(height.div_ceil(sub1) - 1);
        let mut pos = 0usize;
        for i in 0..blocks {
            for j in 0..sub1 {
                for k in 0..sub0 {
                    let x = i
                        .checked_mul(sub0)
                        .and_then(|v| v.checked_add(k))
                        .ok_or_else(|| invalid("YCbCr column index overflow"))?;
                    let y = lnum
                        .checked_add(j)
                        .ok_or_else(|| invalid("YCbCr line index overflow"))?;
                    let y = y.min(height - 1);
                    let x = x.min(width - 1);
                    let idx = y
                        .checked_mul(linesizes[0])
                        .and_then(|v| v.checked_add(x))
                        .ok_or_else(|| invalid("YCbCr luma index overflow"))?;
                    planes[0][idx] = src[pos];
                    pos += 1;
                }
            }
            let cb_idx = chroma_row
                .checked_mul(linesizes[1])
                .and_then(|v| v.checked_add(i.min(blocks - 1)))
                .ok_or_else(|| invalid("YCbCr cb index overflow"))?;
            planes[1][cb_idx] = src[pos];
            pos += 1;
            let cr_idx = chroma_row
                .checked_mul(linesizes[2])
                .and_then(|v| v.checked_add(i.min(blocks - 1)))
                .ok_or_else(|| invalid("YCbCr cr index overflow"))?;
            planes[2][cr_idx] = src[pos];
            pos += 1;
        }
        Ok(())
    }

    /// FFmpeg's CMYK -> RGB0 expansion for 8-bit four-component separated
    /// data, done in place.
    fn cmyk_to_rgb0(&self, plane: &mut [u8], stride: usize) {
        let w = self.width as usize;
        for row in 0..self.height as usize {
            let line = &mut plane[row * stride..][..w * 4];
            for px in line.chunks_exact_mut(4) {
                let k = 255 - i32::from(px[3]);
                let r = (255 - i32::from(px[0])) * k;
                let g = (255 - i32::from(px[1])) * k;
                let b = (255 - i32::from(px[2])) * k;
                px[0] = ((r * 257) >> 16) as u8;
                px[1] = ((g * 257) >> 16) as u8;
                px[2] = ((b * 257) >> 16) as u8;
                px[3] = 255;
            }
        }
    }

    /// FFmpeg's CMYKA -> RGBA expansion for 8-bit five-component data.
    fn cmyk_to_rgba(&self, dst: &mut [u8], stride: usize, src: &[u8], src_stride: usize) {
        let w = self.width as usize;
        for row in 0..self.height as usize {
            let s = &src[row * src_stride..];
            let d = &mut dst[row * stride..][..w * 4];
            for j in 0..w {
                let k = 255 - i32::from(s[5 * j + 3]);
                let r = (255 - i32::from(s[5 * j])) * k;
                let g = (255 - i32::from(s[5 * j + 1])) * k;
                let b = (255 - i32::from(s[5 * j + 2])) * k;
                d[4 * j] = ((r * 257) >> 16) as u8;
                d[4 * j + 1] = ((g * 257) >> 16) as u8;
                d[4 * j + 2] = ((b * 257) >> 16) as u8;
                d[4 * j + 3] = s[5 * j + 4];
            }
        }
    }

    /// FFmpeg's CMYK -> RGBA expansion for 16-bit big-endian separated data.
    fn cmyk_to_rgba64be(&self, plane: &mut [u8], stride: usize) {
        let w = self.width as usize;
        for row in 0..self.height as usize {
            let line = &mut plane[row * stride..][..w * 8];
            for px in line.chunks_exact_mut(8) {
                let k = 65535 - u64::from(u16::from_be_bytes([px[6], px[7]]));
                let r = (65535 - u64::from(u16::from_be_bytes([px[0], px[1]]))) * k;
                let g = (65535 - u64::from(u16::from_be_bytes([px[2], px[3]]))) * k;
                let b = (65535 - u64::from(u16::from_be_bytes([px[4], px[5]]))) * k;
                px[0..2].copy_from_slice(&(((r * 65537) >> 32) as u16).to_be_bytes());
                px[2..4].copy_from_slice(&(((g * 65537) >> 32) as u16).to_be_bytes());
                px[4..6].copy_from_slice(&(((b * 65537) >> 32) as u16).to_be_bytes());
                px[6..8].copy_from_slice(&65535u16.to_be_bytes());
            }
        }
    }

    fn row_mut<'p>(&self, plane: &'p mut [u8], stride: usize, row: usize) -> Result<&'p mut [u8]> {
        let start = row
            .checked_mul(stride)
            .ok_or_else(|| invalid("row offset overflow"))?;
        let end = start
            .checked_add(stride)
            .ok_or_else(|| invalid("row end overflow"))?;
        Ok(&mut plane[start..end])
    }

    fn unpack_raw(&mut self, args: StripArgs<'_, '_>) -> Result<()> {
        let StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        } = args;
        let mut pos = 0usize;
        for line in 0..lines {
            if pos > src.len() {
                return Err(invalid("source data overread"));
            }
            if src.len() - pos < width {
                return Err(invalid("truncated strip"));
            }
            let dst = self.row_mut(plane, stride, strip_start + line)?;
            if self.fill_order == 0 {
                let fill_bpp = self.bpp * u32::from(pal8);
                self.horizontal_fill(fill_bpp, dst, Some(&src[pos..]), 0, width, 0)?;
            } else {
                for i in 0..width {
                    dst[i] = src[pos + i].reverse_bits();
                }
            }
            pos += width;
        }
        Ok(())
    }

    fn unpack_zlib(&mut self, args: StripArgs<'_, '_>) -> Result<()> {
        let StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        } = args;
        let cap = width
            .checked_mul(lines)
            .ok_or_else(|| invalid("strip too large"))?;
        let out = self.inflate(src, cap)?;
        if out.len() < cap {
            return Err(invalid(format!(
                "deflated {} bytes, but {} are needed",
                out.len(),
                cap
            )));
        }
        for line in 0..lines {
            let dst = self.row_mut(plane, stride, strip_start + line)?;
            let line_start = line
                .checked_mul(width)
                .ok_or_else(|| invalid("zlib line offset overflow"))?;
            let src_line = &out[line_start
                ..line_start
                    .checked_add(width)
                    .ok_or_else(|| invalid("zlib line end overflow"))?];
            if self.bpp < 8 && pal8 {
                self.horizontal_fill(self.bpp, dst, Some(src_line), 0, width, 0)?;
            } else {
                dst[..width].copy_from_slice(src_line);
            }
        }
        Ok(())
    }

    fn unpack_lzw(&mut self, args: StripArgs<'_, '_>) -> Result<()> {
        let StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        } = args;
        let reversed;
        let src = if self.fill_order != 0 {
            reversed = src.iter().map(|b| b.reverse_bits()).collect::<Vec<_>>();
            &reversed[..]
        } else {
            src
        };
        if src.len() > 1 && src[0] == 0 && src[1] & 1 == 1 {
            warn!("tiff: old style LZW is unsupported");
        }
        let mut lzw = LzwDecoder::new(src);
        for line in 0..lines {
            let dst = self.row_mut(plane, stride, strip_start + line)?;
            let pixels = lzw.decode(&mut dst[..width]);
            if pixels < width {
                return Err(invalid(format!(
                    "LZW decoded only {pixels} bytes of {width}"
                )));
            }
            if self.bpp < 8 && pal8 {
                let packed = dst[..width].to_vec();
                self.horizontal_fill(self.bpp, dst, Some(&packed), 0, width, 0)?;
            }
        }
        Ok(())
    }

    fn unpack_packbits(&mut self, args: StripArgs<'_, '_>) -> Result<()> {
        let StripArgs {
            plane,
            stride,
            src,
            strip_start,
            lines,
            width,
            pal8,
        } = args;
        let mut pos = 0usize;
        for line in 0..lines {
            if pos >= src.len() {
                break;
            }
            let dst = self.row_mut(plane, stride, strip_start + line)?;
            let mut pixels = 0usize;
            while pixels < width {
                if src.len() - pos < 2 {
                    return Err(invalid("packbits read went out of bounds"));
                }
                let raw = src[pos];
                pos += 1;
                let code = if self.fill_order != 0 {
                    raw.reverse_bits() as i8
                } else {
                    raw as i8
                };
                if code >= 0 {
                    let code = code as usize + 1;
                    if pixels + code > width || src.len() - pos < code {
                        return Err(invalid("packbits copy went out of bounds"));
                    }
                    self.horizontal_fill(
                        self.bpp * u32::from(pal8),
                        dst,
                        Some(&src[pos..]),
                        0,
                        code,
                        pixels,
                    )?;
                    pos += code;
                    pixels += code;
                } else if code != -128 {
                    let code = (-(code as i32)) as usize + 1;
                    if pixels + code > width {
                        return Err(invalid("packbits run went out of bounds"));
                    }
                    let c = src[pos];
                    pos += 1;
                    self.horizontal_fill(self.bpp * u32::from(pal8), dst, None, c, code, pixels)?;
                    pixels += code;
                }
            }
            if self.fill_order != 0 {
                for i in 0..width {
                    dst[i] = dst[i].reverse_bits();
                }
            }
        }
        Ok(())
    }

    /// FFmpeg `horizontal_fill`: expand packed samples into the destination
    /// row, or copy/fill raw bytes for whole-byte depths.
    #[allow(clippy::too_many_arguments)]
    fn horizontal_fill(
        &self,
        bpp: u32,
        dst: &mut [u8],
        src: Option<&[u8]>,
        c: u8,
        width: usize,
        offset: usize,
    ) -> Result<()> {
        let sample = |i: usize| src.map_or(c, |s| s[i]);
        match bpp {
            1 => {
                for w in (0..width).rev() {
                    let v = sample(w);
                    let base = (w + offset) * 8;
                    for bit in 0..8 {
                        dst[base + 7 - bit] = (v >> bit) & 1;
                    }
                }
            }
            2 => {
                for w in (0..width).rev() {
                    let v = sample(w);
                    let base = (w + offset) * 4;
                    dst[base + 3] = v & 0x3;
                    dst[base + 2] = (v >> 2) & 0x3;
                    dst[base + 1] = (v >> 4) & 0x3;
                    dst[base] = v >> 6;
                }
            }
            4 => {
                for w in (0..width).rev() {
                    let v = sample(w);
                    let base = (w + offset) * 2;
                    dst[base + 1] = v & 0xF;
                    dst[base] = v >> 4;
                }
            }
            10 | 12 | 14 => {
                // Only reachable for FFmpeg's packed GRAY12 output, which
                // this baseline does not produce.
                return Err(Error::PatchwelcomeNotImplemented
                    .with_context("tiff: packed 10/12/14-bit samples"));
            }
            _ => {
                let end = offset + width;
                if let Some(s) = src {
                    if s.len() < width || dst.len() < end {
                        return Err(invalid("row copy out of bounds"));
                    }
                    dst[offset..end].copy_from_slice(&s[..width]);
                } else {
                    if dst.len() < end {
                        return Err(invalid("row fill out of bounds"));
                    }
                    dst[offset..end].fill(c);
                }
            }
        }
        Ok(())
    }

    /// FFmpeg's predictor-2 (horizontal differencing) post-pass.
    fn apply_predictor(
        &self,
        plane: &mut [u8],
        stride: usize,
        decoded_height: usize,
        format: PixelFormat,
    ) {
        let mut soff = (self.bpp >> 3) as usize;
        if self.planar {
            soff = (soff / self.bppcount.max(1) as usize).max(1);
        }
        let ssize = self.width as usize * soff;
        let is_le16 = matches!(
            format,
            PixelFormat::Gray16le
                | PixelFormat::Ya16le
                | PixelFormat::Rgb48le
                | PixelFormat::Rgba64le
        );
        let is_be16 = matches!(
            format,
            PixelFormat::Gray16be
                | PixelFormat::Ya16be
                | PixelFormat::Rgb48be
                | PixelFormat::Rgba64be
        );
        for row in 0..decoded_height {
            let dst = &mut plane[row * stride..(row + 1) * stride];
            if is_le16 {
                for j in (soff..ssize).step_by(2) {
                    let prev = u16::from_le_bytes([dst[j - soff], dst[j - soff + 1]]);
                    let cur = u16::from_le_bytes([dst[j], dst[j + 1]]);
                    dst[j..j + 2].copy_from_slice(&cur.wrapping_add(prev).to_le_bytes());
                }
            } else if is_be16 {
                for j in (soff..ssize).step_by(2) {
                    let prev = u16::from_be_bytes([dst[j - soff], dst[j - soff + 1]]);
                    let cur = u16::from_be_bytes([dst[j], dst[j + 1]]);
                    dst[j..j + 2].copy_from_slice(&cur.wrapping_add(prev).to_be_bytes());
                }
            } else {
                for j in soff..ssize {
                    dst[j] = dst[j].wrapping_add(dst[j - soff]);
                }
            }
        }
    }
}

/// Everything a strip unpacker needs, gathered so the per-compression
/// helpers keep a small signature (FFmpeg passes the same set to
/// `tiff_unpack_strip`).
struct StripArgs<'a, 'p> {
    plane: &'p mut [u8],
    stride: usize,
    src: &'a [u8],
    strip_start: usize,
    lines: usize,
    width: usize,
    pal8: bool,
}

/// One output plane: bytes per row and number of rows.
struct PlaneSpec {
    linesize: usize,
    height: usize,
}

/// True for the planar YUV formats the decoder produces for YCbCr data.
fn is_planar_yuv(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Yuv444p
            | PixelFormat::Yuv422p
            | PixelFormat::Yuv411p
            | PixelFormat::Yuv440p
            | PixelFormat::Yuv420p
            | PixelFormat::Yuv410p
    )
}

/// Decode one complete TIFF file into a frame, mirroring FFmpeg's
/// `tiff_decode_frame`: parse the header and first IFD, then unpack the
/// strips.
pub fn decode_tiff(data: &[u8]) -> Result<Frame> {
    let mut ctx = TiffContext::new();
    let tiff = ctx.read(data)?;
    ctx.decode(&tiff, data)
}

/// Output format decision from `init_image`.
pub(crate) struct ImageSpec {
    pub pixel_format: PixelFormat,
    pub create_gray_palette: bool,
}

/// Best-effort header sniff for the demuxer: parse the first IFD and report
/// the dimensions and the pixel format the decoder would produce. Unlike
/// decoding, any problem just degrades the answer (FFmpeg's image2 demuxer
/// only needs the magic bytes to demux a TIFF).
pub(crate) fn probe_image_info(data: &[u8]) -> Option<crate::ImageInfo> {
    let tiff = Tiff::parse(data).ok()?;
    let ifd = tiff.read_ifd(tiff.first_ifd().ok()?).ok()?;
    let mut ctx = TiffContext::new();
    ctx.le = tiff.le;
    if ctx.parse_ifd(&tiff, &ifd).is_ok() && ctx.width > 0 && ctx.height > 0 {
        let pixel_format = ctx
            .init_image()
            .map(|s| s.pixel_format)
            .unwrap_or(PixelFormat::None);
        return Some(crate::ImageInfo {
            width: ctx.width,
            height: ctx.height,
            pixel_format,
        });
    }
    let width = ifd
        .entry(TAG_WIDTH)
        .and_then(|e| tiff.value(e, 0).ok())
        .unwrap_or(0);
    let height = ifd
        .entry(TAG_HEIGHT)
        .and_then(|e| tiff.value(e, 0).ok())
        .unwrap_or(0);
    Some(crate::ImageInfo {
        width,
        height,
        pixel_format: PixelFormat::None,
    })
}

/// `av_reduce` with a maximum: divide by the gcd, then fail (den = 0) when
/// the reduced values no longer fit.
fn reduce_ratio(num: u64, den: u64, max: u64) -> (u32, u32) {
    let (mut a, mut b) = (num, den);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    // gcd(0, 0) is 0: nothing to divide by.
    let num = num.checked_div(a).unwrap_or(num);
    let den = den.checked_div(a).unwrap_or(den);
    if num > max || den > max {
        (0, 0)
    } else {
        (num as u32, den as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_reduction() {
        assert_eq!(reduce_ratio(72, 72, i32::MAX as u64), (1, 1));
        assert_eq!(reduce_ratio(300, 72, i32::MAX as u64), (25, 6));
        assert_eq!(reduce_ratio(u64::MAX, 3, i32::MAX as u64), (0, 0));
    }
}
