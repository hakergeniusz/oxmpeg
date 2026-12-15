//! JPEG XL image (codestream) header parsing.
//!
//! This is a port of FFmpeg's ff_jpegxl_parse_codestream_header and its
//! helpers in libavcodec/jpegxl_parse.c (FFmpeg w61 tree). It parses:
//!
//! - the 0xFF0A codestream signature,
//! - the SizeHeader (xsize/ysize, small and large forms),
//! - orientation / intrinsic size / preview / animation sub-headers,
//! - bit depth, extra channels (incl. alpha), XYB flag,
//! - the colour encoding bundle (ICC flag, colour space, white point,
//!   primaries, transfer characteristics, rendering intent),
//! - tone mapping and extensions (skipped), and
//! - the default-transform bundle (skipped),
//!
//! stopping where FFmpeg stops: at the end of the image header, before any
//! entropy-coded data. No ANS/Huffman decoding happens in this module.

use crate::bitstream::BitReader;
use crate::error::{JxlError, Result};

/// JPEG XL codestream signature bytes (FF 0A).
pub const CODESTREAM_SIGNATURE: [u8; 2] = [0xff, 0x0a];

/// Colour space (FFmpeg FFJXLColorSpace / jpegxl.h). Values above 2 are
/// preserved verbatim instead of being rejected, matching FFmpeg, which only
/// rejects enum values greater than 63.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    /// RGB (0)
    Rgb,
    /// Greyscale (1)
    Gray,
    /// XYB (2)
    Xyb,
    /// Any other value.
    Other(u32),
}

impl ColorSpace {
    fn from_raw(v: u32) -> Self {
        match v {
            0 => Self::Rgb,
            1 => Self::Gray,
            2 => Self::Xyb,
            other => Self::Other(other),
        }
    }
}

/// White point (FFmpeg FFJXLWhitePoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhitePoint {
    /// D65 (1)
    D65,
    /// Custom (2)
    Custom,
    /// E illuminant (10)
    E,
    /// DCI (11)
    Dci,
    /// Any other value.
    Other(u32),
}

impl WhitePoint {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::D65,
            2 => Self::Custom,
            10 => Self::E,
            11 => Self::Dci,
            other => Self::Other(other),
        }
    }
}

/// Colour primaries (FFmpeg FFJXLPrimaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primaries {
    /// sRGB (1)
    Srgb,
    /// Custom (2)
    Custom,
    /// BT.2100 (9)
    Bt2100,
    /// P3 (11)
    P3,
    /// Any other value.
    Other(u32),
}

impl Primaries {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Srgb,
            2 => Self::Custom,
            9 => Self::Bt2100,
            11 => Self::P3,
            other => Self::Other(other),
        }
    }
}

/// Transfer characteristics (FFmpeg FFJXLTransferCharacteristic, plus the
/// explicit-gamma form). FFmpeg tags enum transfer values with 1<<24 to
/// distinguish them from a raw gamma; this port keeps the two forms as
/// distinct variants instead of reproducing that bit-packing quirk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferCharacteristic {
    /// BT.709 (1)
    Bt709,
    /// Unknown (2)
    Unknown,
    /// Linear (8)
    Linear,
    /// sRGB (13)
    Srgb,
    /// PQ (16)
    Pq,
    /// DCI (17)
    Dci,
    /// HLG (18)
    Hlg,
    /// Explicit gamma, 24-bit fixed point value as stored in the bitstream.
    Gamma(u32),
    /// Any other enum value.
    Other(u32),
}

impl TransferCharacteristic {
    fn from_raw_enum(v: u32) -> Self {
        match v {
            1 => Self::Bt709,
            2 => Self::Unknown,
            8 => Self::Linear,
            13 => Self::Srgb,
            16 => Self::Pq,
            17 => Self::Dci,
            18 => Self::Hlg,
            other => Self::Other(other),
        }
    }
}

/// Extra channel type (FFmpeg FFJXLExtraChannelType).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraChannelType {
    /// Alpha (0)
    Alpha,
    /// Depth (1)
    Depth,
    /// Spot colour (2)
    SpotColor,
    /// Selection mask (3)
    SelectionMask,
    /// Black (4)
    Black,
    /// CFA (5)
    Cfa,
    /// Thermal (6)
    Thermal,
    /// Non-optional (15)
    NonOptional,
    /// Optional (16)
    Optional,
    /// Any other value.
    Other(u32),
}

impl ExtraChannelType {
    fn from_raw(v: u32) -> Self {
        match v {
            0 => Self::Alpha,
            1 => Self::Depth,
            2 => Self::SpotColor,
            3 => Self::SelectionMask,
            4 => Self::Black,
            5 => Self::Cfa,
            6 => Self::Thermal,
            15 => Self::NonOptional,
            16 => Self::Optional,
            other => Self::Other(other),
        }
    }

    fn is_alpha(self) -> bool {
        matches!(self, Self::Alpha)
    }
}

/// One extra channel declared in the image header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraChannelInfo {
    /// Channel type.
    pub channel_type: ExtraChannelType,
    /// Alpha is associated (premultiplied); only set for alpha channels.
    pub alpha_associated: bool,
    /// Dimension shift from the extra-channel bundle (0 for the
    /// default-alpha form, where the bundle carries no such field).
    pub dim_shift: u32,
}

/// Animation header presence (FFmpeg stores the bit offset and AVRational
/// timebase in FFJXLMetadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimationInfo {
    /// Bit offset of the animation header within the codestream.
    pub offset_bits: u64,
    /// Timebase numerator (FFmpeg tb.num).
    pub timebase_num: u32,
    /// Timebase denominator (FFmpeg tb.den).
    pub timebase_den: u32,
    /// Whether frames carry 32-bit timecodes.
    pub have_timecodes: bool,
}

/// Parsed JPEG XL image header (FFmpeg FFJXLMetadata, extended with the
/// extra-channel list and the all_default flag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageMetadata {
    /// Display width in pixels (after orientation swap, if any).
    pub width: u32,
    /// Display height in pixels (after orientation swap, if any).
    pub height: u32,
    /// Coded width in pixels (before orientation swap).
    pub coded_width: u32,
    /// Coded height in pixels (before orientation swap).
    pub coded_height: u32,
    /// Bit depth (8 when the header uses the all-default form).
    pub bit_depth: u32,
    /// True when all_default was set in the size header bundle.
    pub all_default: bool,
    /// An alpha extra channel was declared.
    pub have_alpha: bool,
    /// Alpha is associated (premultiplied).
    pub alpha_associated: bool,
    /// Colour channels are XYB encoded.
    pub xyb_encoded: bool,
    /// An ICC profile follows the image header (entropy-coded; see SPEC).
    pub have_icc_profile: bool,
    /// Animation header, if present.
    pub animation: Option<AnimationInfo>,
    /// Extra channels declared in the header.
    pub extra_channels: Vec<ExtraChannelInfo>,
    /// Colour space.
    pub color_space: ColorSpace,
    /// White point.
    pub white_point: WhitePoint,
    /// Colour primaries.
    pub primaries: Primaries,
    /// Transfer characteristics.
    pub transfer: TransferCharacteristic,
}

impl ImageMetadata {
    /// Number of extra channels (FFmpeg meta.num_extra_channels).
    pub fn num_extra_channels(&self) -> u32 {
        self.extra_channels.len() as u32
    }
}

/// Read a U32(c_i + u(u_i)) (FFmpeg jxl_u32).
pub(crate) fn jxl_u32(br: &mut BitReader<'_>, c: [u32; 4], u: [u32; 4]) -> Result<u32> {
    let choice = br.get_bits(2)? as usize;
    let mut ret = c[choice];
    if u[choice] > 0 {
        ret = ret.wrapping_add(br.get_bits(u[choice])?);
    }
    Ok(ret)
}

/// Read an Enum (FFmpeg jxl_enum).
pub(crate) fn jxl_enum(br: &mut BitReader<'_>) -> Result<u32> {
    jxl_u32(br, [0, 1, 2, 18], [0, 0, 4, 6])
}

/// Read a U64 (FFmpeg jxl_u64).
pub(crate) fn jxl_u64(br: &mut BitReader<'_>) -> Result<u64> {
    let mut shift: u32 = 12;
    let ret: u64 = match br.get_bits(2)? {
        1 => 1 + br.get_bits(4)? as u64,
        2 => 17 + br.get_bits(8)? as u64,
        3 => {
            let mut ret = br.get_bits(12)? as u64;
            while br.get_bits1()? != 0 {
                if shift < 60 {
                    ret |= (br.get_bits(8)? as u64) << shift;
                    shift += 8;
                } else {
                    ret |= (br.get_bits(8)? as u64) << shift;
                    break;
                }
            }
            ret
        }
        _ => 0,
    };
    Ok(ret)
}

fn width_from_ratio(height: u32, ratio: u32) -> u32 {
    let height64 = height as u64;
    let w = match ratio {
        1 => height64,
        2 => height64 * 12 / 10,
        3 => height64 * 4 / 3,
        4 => height64 * 3 / 2,
        5 => height64 * 16 / 9,
        6 => height64 * 5 / 4,
        7 => height64 * 2,
        _ => return 0,
    };
    w as u32
}

/// Read a SizeHeader, returning (width, height). When `validate` is set the
/// FFmpeg probe limits are enforced (each dimension at most 1<<18 and
/// (width>>4)*(height>>4) at most 1<<20).
pub(crate) fn read_size_header(br: &mut BitReader<'_>, validate: bool) -> Result<(u32, u32)> {
    let (width, height) = if br.get_bits1()? != 0 {
        // Small size header.
        let height = (br.get_bits(5)? + 1) << 3;
        let mut width = width_from_ratio(height, br.get_bits(3)?);
        if width == 0 {
            width = (br.get_bits(5)? + 1) << 3;
        }
        (width, height)
    } else {
        // Large size header.
        let height = 1 + jxl_u32(br, [0, 0, 0, 0], [9, 13, 18, 30])?;
        let mut width = width_from_ratio(height, br.get_bits(3)?);
        if width == 0 {
            width = 1 + jxl_u32(br, [0, 0, 0, 0], [9, 13, 18, 30])?;
        }
        (width, height)
    };
    if validate
        && (width > (1 << 18)
            || height > (1 << 18)
            || ((width >> 4) as u64).saturating_mul((height >> 4) as u64) > (1 << 20))
    {
        return Err(JxlError::InvalidData("image size out of range"));
    }
    Ok((width, height))
}

fn read_preview_header(br: &mut BitReader<'_>) -> Result<()> {
    let (width, height) = if br.get_bits1()? != 0 {
        let height = jxl_u32(br, [16, 32, 1, 33], [0, 0, 5, 9])? << 3;
        let mut width = width_from_ratio(height, br.get_bits(3)?);
        if width == 0 {
            width = jxl_u32(br, [16, 32, 1, 33], [0, 0, 5, 9])? << 3;
        }
        (width, height)
    } else {
        let height = jxl_u32(br, [1, 65, 321, 1345], [6, 8, 10, 12])?;
        let mut width = width_from_ratio(height, br.get_bits(3)?);
        if width == 0 {
            width = jxl_u32(br, [1, 65, 321, 1345], [6, 8, 10, 12])?;
        }
        (width, height)
    };
    if width > 4096 || height > 4096 {
        return Err(JxlError::InvalidData("preview size out of range"));
    }
    Ok(())
}

fn get_bit_depth(br: &mut BitReader<'_>) -> Result<u32> {
    if br.get_bits1()? != 0 {
        // Float samples: mantissa, then 4 exponent bits (skipped).
        let bit_depth = jxl_u32(br, [32, 16, 24, 1], [0, 0, 0, 6])?;
        br.skip_bits(4)?;
        Ok(bit_depth)
    } else {
        jxl_u32(br, [8, 10, 12, 1], [0, 0, 0, 6])
    }
}

/// Skip a extensions bundle. The image-header form in FFmpeg requires at
/// least one spare bit after the extensions payload; the frame-header form
/// does not. `require_spare_bit` selects between them.
pub(crate) fn skip_extensions(br: &mut BitReader<'_>, require_spare_bit: bool) -> Result<()> {
    let extensions = jxl_u64(br)?;
    if br.bits_left() == 0 {
        return Err(JxlError::Truncated);
    }
    if extensions == 0 {
        return Ok(());
    }
    let mut extensions_len: u64 = 0;
    for i in 0..64 {
        if extensions & (1u64 << i) != 0 {
            let len = jxl_u64(br)?;
            extensions_len = extensions_len
                .checked_add(len)
                .ok_or(JxlError::InvalidData("extensions length overflow"))?;
        }
        if br.bits_left() == 0 {
            return Err(JxlError::Truncated);
        }
    }
    let too_long = extensions_len > i32::MAX as u64
        || (require_spare_bit && br.bits_left() <= extensions_len)
        || (!require_spare_bit && br.bits_left() < extensions_len);
    if too_long {
        return Err(JxlError::Truncated);
    }
    br.skip_bits(extensions_len)
}

/// Parse the JPEG XL image header from `br`, leaving the reader positioned
/// immediately after the header (including the zero padding check when no
/// ICC profile follows, exactly as FFmpeg does).
pub(crate) fn parse_image_header(br: &mut BitReader<'_>) -> Result<ImageMetadata> {
    if br.get_bits(16)? as u16
        != (CODESTREAM_SIGNATURE[0] as u16 | ((CODESTREAM_SIGNATURE[1] as u16) << 8))
    {
        return Err(JxlError::InvalidData("missing codestream signature"));
    }

    let (mut width, mut height) = read_size_header(br, true)?;
    let (coded_width, coded_height) = (width, height);

    let all_default = br.get_bits1()? != 0;
    let extra_fields = if !all_default {
        br.get_bits1()? != 0
    } else {
        false
    };

    let mut animation: Option<AnimationInfo> = None;
    if extra_fields {
        let orientation = br.get_bits(3)?;
        if orientation > 3 {
            std::mem::swap(&mut width, &mut height);
        }
        if br.get_bits1()? != 0 {
            // Intrinsic size: variable length, must be walked but discarded.
            let _ = read_size_header(br, false)?;
        }
        if br.get_bits1()? != 0 {
            read_preview_header(br)?;
        }
        if br.get_bits1()? != 0 {
            let offset_bits = br.bit_pos();
            let timebase_den = jxl_u32(br, [100, 1000, 1, 1], [0, 0, 10, 30])?;
            let timebase_num = jxl_u32(br, [1, 1001, 1, 1], [0, 0, 8, 10])?;
            let _ = jxl_u32(br, [0, 0, 0, 0], [0, 3, 16, 32])?;
            let have_timecodes = br.get_bits1()? != 0;
            animation = Some(AnimationInfo {
                offset_bits,
                timebase_num,
                timebase_den,
                have_timecodes,
            });
        }
    }

    let mut bit_depth: u32 = 0;
    let mut have_alpha = false;
    let mut alpha_associated = false;
    let mut extra_channels: Vec<ExtraChannelInfo> = Vec::new();
    let mut xyb_encoded = true;
    let mut have_icc_profile = false;
    let mut color_space = ColorSpace::Rgb;
    let mut white_point = WhitePoint::D65;
    let mut primaries = Primaries::Srgb;
    let mut transfer = TransferCharacteristic::Srgb;

    if !all_default {
        bit_depth = get_bit_depth(br)?;

        // modular_16bit_buffers ("16-bit buffers sufficient"): FFmpeg's
        // probe rejects 0, but libjxl decodes such files with wider
        // buffers - the modular decoder here works in i32 throughout,
        // so the bit is consumed and ignored.
        let _ = br.get_bits1()?;

        let num_extra = jxl_u32(br, [0, 1, 2, 1], [0, 0, 4, 12])?;
        if num_extra > 4 {
            return Err(JxlError::InvalidData("too many extra channels"));
        }
        for _ in 0..num_extra {
            let (info, alpha, alpha_assoc) = read_extra_channel(br)?;
            if alpha {
                have_alpha = true;
                alpha_associated = alpha_assoc;
            }
            extra_channels.push(info);
        }

        xyb_encoded = br.get_bits1()? != 0;

        // Colour encoding bundle.
        if br.get_bits1()? == 0 {
            have_icc_profile = br.get_bits1()? != 0;
            let cs_raw = jxl_enum(br)?;
            if cs_raw > 63 {
                return Err(JxlError::InvalidData("colour space enum out of range"));
            }
            color_space = ColorSpace::from_raw(cs_raw);
            if !have_icc_profile {
                if !matches!(color_space, ColorSpace::Xyb) {
                    let wp_raw = jxl_enum(br)?;
                    if wp_raw > 63 {
                        return Err(JxlError::InvalidData("white point enum out of range"));
                    }
                    white_point = WhitePoint::from_raw(wp_raw);
                    if matches!(white_point, WhitePoint::Custom) {
                        for _ in 0..2 {
                            let _ = jxl_u32(br, [0, 524288, 1048576, 2097152], [19, 19, 20, 21])?;
                        }
                    }
                    if !matches!(color_space, ColorSpace::Gray) {
                        let pr_raw = jxl_enum(br)?;
                        if pr_raw > 63 {
                            return Err(JxlError::InvalidData("primaries enum out of range"));
                        }
                        primaries = Primaries::from_raw(pr_raw);
                        if matches!(primaries, Primaries::Custom) {
                            for _ in 0..6 {
                                let _ =
                                    jxl_u32(br, [0, 524288, 1048576, 2097152], [19, 19, 20, 21])?;
                            }
                        }
                    }
                }

                // Transfer characteristics.
                if br.get_bits1()? != 0 {
                    transfer = TransferCharacteristic::Gamma(br.get_bits(24)?);
                } else {
                    let tr_raw = jxl_enum(br)?;
                    if tr_raw > 63 {
                        return Err(JxlError::InvalidData("transfer enum out of range"));
                    }
                    transfer = TransferCharacteristic::from_raw_enum(tr_raw);
                }

                // Rendering intent.
                if jxl_enum(br)? > 63 {
                    return Err(JxlError::InvalidData("rendering intent enum out of range"));
                }
            }
        }

        // Tone mapping bundle, only present with extra_fields.
        if extra_fields && br.get_bits1()? == 0 {
            br.skip_bits(16 + 16 + 1 + 16)?;
        }

        skip_extensions(br, true)?;
    }

    if bit_depth == 0 {
        bit_depth = 8;
    }

    // Default transform bundle.
    if br.get_bits1()? == 0 {
        if xyb_encoded && br.get_bits1()? == 0 {
            br.skip_bits(16 * 16)?;
        }
        if br.get_bits1()? != 0 {
            br.skip_bits(16 * 15)?;
        }
        if br.get_bits1()? != 0 {
            br.skip_bits(16 * 55)?;
        }
        if br.get_bits1()? != 0 {
            br.skip_bits(16 * 210)?;
        }
    }

    if !have_icc_profile {
        // Zero padding to the byte boundary following the header, exactly as
        // FFmpeg checks it (the -1 keeps a byte-aligned position at zero
        // remaining bits).
        let count = br.bit_pos();
        let bits_remaining = 7 - ((count - 1) & 0x7);
        if bits_remaining > 0 && br.get_bits(bits_remaining as u32)? != 0 {
            return Err(JxlError::InvalidData("non-zero padding after image header"));
        }
    }

    Ok(ImageMetadata {
        width,
        height,
        coded_width,
        coded_height,
        bit_depth,
        all_default,
        have_alpha,
        alpha_associated,
        xyb_encoded,
        have_icc_profile,
        animation,
        extra_channels,
        color_space,
        white_point,
        primaries,
        transfer,
    })
}

/// Read one ExtraChannelInfo bundle, returning the info plus whether it is
/// the alpha channel and its association flag.
fn read_extra_channel(br: &mut BitReader<'_>) -> Result<(ExtraChannelInfo, bool, bool)> {
    let default_alpha = br.get_bits1()? != 0;
    let (channel_type, alpha_associated);
    let mut dim_shift = 0u32;
    if !default_alpha {
        let type_raw = jxl_enum(br)?;
        if type_raw > 63 {
            return Err(JxlError::InvalidData("extra channel type out of range"));
        }
        if type_raw == 4 {
            // ExtraChannelType::Black
            return Err(JxlError::InvalidData("black extra channel not allowed"));
        }
        let _ = get_bit_depth(br)?;
        dim_shift = jxl_u32(br, [0, 3, 4, 1], [0, 0, 0, 3])?;
        let name_len = 8 * jxl_u32(br, [0, 0, 16, 48], [0, 4, 5, 10])? as u64;
        if br.bits_left() < name_len {
            return Err(JxlError::Truncated);
        }
        br.skip_bits(name_len)?;
        channel_type = ExtraChannelType::from_raw(type_raw);
        alpha_associated = if channel_type.is_alpha() {
            br.get_bits1()? != 0
        } else {
            false
        };
    } else {
        channel_type = ExtraChannelType::Alpha;
        alpha_associated = false;
    }

    if matches!(channel_type, ExtraChannelType::SpotColor) {
        br.skip_bits(16 * 4)?;
    }
    if matches!(channel_type, ExtraChannelType::Cfa) {
        let _ = jxl_u32(br, [1, 0, 3, 19], [0, 2, 4, 8])?;
    }

    let is_alpha = channel_type.is_alpha();
    Ok((
        ExtraChannelInfo {
            channel_type,
            alpha_associated,
            dim_shift,
        },
        is_alpha,
        alpha_associated,
    ))
}

/// Parse a bare JPEG XL codestream header (starting with the FF 0A
/// signature). Returns the metadata and the number of bits consumed, the
/// same pair FFmpeg's ff_jpegxl_parse_codestream_header returns (there as a
/// bit count return value).
pub fn parse_codestream_header(input: &[u8]) -> Result<(ImageMetadata, u64)> {
    let mut br = BitReader::new(input);
    let meta = parse_image_header(&mut br)?;
    Ok((meta, br.bit_pos()))
}
