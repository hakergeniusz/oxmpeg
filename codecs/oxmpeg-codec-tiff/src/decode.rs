//! TIFF image decoding, following FFmpeg `libavcodec/tiff.c` (`decode_frame`,
//! `tiff_decode_tag`, `tiff_unpack_strip`, `init_image`).
//!
//! Baseline coverage: both byte orders, the first IFD, strip-based images,
//! compression none/LZW/Deflate/PackBits, photometric white-is-zero,
//! black-is-zero, RGB and palette, 8/16 bits per sample, interleaved planes,
//! predictor 2 and both fill orders.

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
const PHOTOMETRIC_NONE: i32 = -1;

// Compression schemes.
const COMPR_NONE: u32 = 1;
const COMPR_LZW: u32 = 5;
const COMPR_DEFLATE: u32 = 8;
const COMPR_ADOBE_DEFLATE: u32 = 32946;
const COMPR_PACKBITS: u32 = 32773;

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
                    COMPR_NONE | COMPR_PACKBITS | COMPR_LZW => {}
                    COMPR_DEFLATE | COMPR_ADOBE_DEFLATE => {}
                    // Known schemes this baseline implementation does not
                    // handle: CCITT RLE/G3/G4, JPEG, LZMA.
                    2 | 3 | 4 | 6 | 7 | 0x886D => {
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
                0..=3 => self.photometric = value as i32,
                // Separated (CMYK), YCbCr, alpha mask, CIE/ICC/ITU Lab, log L,
                // log Luv, CFA, linear raw: accepted by FFmpeg but out of
                // this baseline's scope.
                4..=10 | 32803 | 32844 | 32845 | 34892 => {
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
    /// layout.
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
            (24, 3) => PixelFormat::Rgb24,
            (32, 4) => PixelFormat::Rgba,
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
        let linesize = self.linesize(format)?;
        Ok(ImageSpec {
            pixel_format: format,
            linesize,
            create_gray_palette,
        })
    }

    /// Row size in bytes for the output format. For sub-byte palette images
    /// the row is widened to the FFmpeg in-place bit expansion size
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
            PixelFormat::Rgba => w * 4,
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
        // Planar configuration 2 (separate planes) is now supported.
        // Width is already adjusted in unpack_strip for planar case.
        if self.is_tiled {
            // Tile loop replaces the strip loop below.
        }
        if self.strippos == 0 && self.stripoff == 0 {
            return Err(invalid("image data is missing"));
        }

        let spec = self.init_image()?;
        let stride = spec.linesize;
        let plane_len = if self.planar {
            // For planar configuration 2, each plane has width * height bytes
            (self.width as u64 * u64::from(self.height))
        } else {
            (stride as u64 * u64::from(self.height))
        } as usize;
        let mut planes = Vec::with_capacity(self.bppcount as usize);
        for _ in 0..self.bppcount {
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(plane_len)
                .map_err(|_| invalid("image too large"))?;
            plane.resize(plane_len, 0);
            planes.push(plane);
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

        if self.planar {
            if self.is_tiled {
                return Err(invalid("PlanarConfiguration 2 with tiling not supported"));
            }
            // Planar configuration 2: each strip is one component plane covering all rows
            for strip in 0..self.strips as usize {
                if strip >= planes.len() {
                    break;
                }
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
                match self.unpack_strip(
                    &mut planes[strip],
                    if self.planar {
                        self.width as usize
                    } else {
                        stride
                    },
                    &data[soff..soff + ssize],
                    0,
                    self.height as usize,
                    pal8,
                ) {
                    Ok(()) => {}
                    Err(err) => {
                        warn!(strip = strip, error = %err, "tiff: strip decode failed");
                        break;
                    }
                }
            }
            i = self.height;
        } else if self.is_tiled {
            let tw = self.tile_width;
            let tl = self.tile_length;
            let count_x = self.width.div_ceil(tw);
            let count_y = self.height.div_ceil(tl);
            let mut tile_idx: u32 = 0;
            while tile_idx < count_x * count_y {
                let tile_x = tile_idx % count_x;
                let tile_y = tile_idx / count_x;
                let tile_w = if tile_x == count_x - 1 && !self.width.is_multiple_of(tw) {
                    self.width % tw
                } else {
                    tw
                };
                let tile_h = if tile_y == count_y - 1 && !self.height.is_multiple_of(tl) {
                    self.height % tl
                } else {
                    tl
                };
                let off = tiff.read_value(
                    crate::ifd::TYPE_LONG,
                    self.tile_offsets_offset,
                    tile_idx as usize,
                )? as usize;
                let cnt = tiff.read_value(
                    crate::ifd::TYPE_LONG,
                    self.tile_byte_counts_offset,
                    tile_idx as usize,
                )? as usize;
                if off > data.len() || cnt > data.len().saturating_sub(off) {
                    return Err(invalid("invalid tile offset/size"));
                }
                let src = &data[off..off + cnt];
                let tile_stride = (tile_w as usize * self.bpp as usize).div_ceil(8);

                // For planar tiles, each tile writes to the appropriate plane
                let mut tile_plane = vec![0u8; tile_stride * tile_h as usize];
                match self.unpack_strip(&mut tile_plane, tile_stride, src, 0, tile_h as usize, pal8)
                {
                    Ok(()) => {}
                    Err(err) => {
                        warn!(tile = tile_idx, error = %err, "tiff: tile decode failed");
                    }
                }
                let x_byte_offset = (tile_x as usize * tw as usize * self.bpp as usize) / 8;
                for r in 0..tile_h as usize {
                    let dst_row = (tile_y as usize * tl as usize + r) * stride;
                    let src_row = r * tile_stride;
                    if dst_row + x_byte_offset + tile_stride <= planes[0].len()
                        && src_row + tile_stride <= tile_plane.len()
                    {
                        planes[0][dst_row + x_byte_offset..dst_row + x_byte_offset + tile_stride]
                            .copy_from_slice(&tile_plane[src_row..src_row + tile_stride]);
                    }
                }
                tile_idx += 1;
            }
            i = self.height;
        } else {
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
                match self.unpack_strip(
                    &mut planes[0],
                    stride,
                    &data[soff..soff + ssize],
                    i as usize,
                    lines,
                    pal8,
                ) {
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
        }
        let decoded_height = i.min(self.height) as usize;

        if self.predictor == 2 {
            self.apply_predictor(&mut planes[0], stride, decoded_height, spec.pixel_format);
        }
        if self.photometric == PHOTOMETRIC_WHITE_IS_ZERO {
            let c: u8 = if pal8 {
                ((1u32 << self.bpp) - 1) as u8
            } else {
                255
            };
            for plane in &mut planes {
                for row in 0..self.height as usize {
                    for b in &mut plane[row * stride..(row + 1) * stride] {
                        *b = c.wrapping_sub(*b);
                    }
                }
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
            for plane in &planes {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(plane),
                    offset: 0,
                    linesize: stride,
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
            _ => self.unpack_raw(args),
        }
    }

    fn row_mut<'p>(&self, plane: &'p mut [u8], stride: usize, row: usize) -> &'p mut [u8] {
        &mut plane[row * stride..(row + 1) * stride]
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
            let dst = self.row_mut(plane, stride, strip_start + line);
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
        if out.len() < cap {
            return Err(invalid(format!(
                "deflated {} bytes, but {} are needed",
                out.len(),
                cap
            )));
        }
        for line in 0..lines {
            let dst = self.row_mut(plane, stride, strip_start + line);
            let src_line = &out[line * width..(line + 1) * width];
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
            let dst = self.row_mut(plane, stride, strip_start + line);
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
            let dst = self.row_mut(plane, stride, strip_start + line);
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
    pub linesize: usize,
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
