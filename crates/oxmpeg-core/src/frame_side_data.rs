use crate::color_primaries::ColorPrimaries;
use crate::color_trc::ColorTransferCharacteristic;
use crate::frame::{ColorRange, ColorSpace};

/// Frame side data types, matching FFmpeg's `AVFrameSideDataType` from `libavutil/frame.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FrameSideDataType {
    /// The data is the AVPanScan struct defined in libavcodec.
    Panscan = 0,
    /// ATSC A53 Part 4 Closed Captions.
    /// A53 CC bitstream is stored as uint8_t in data.
    A53Cc = 1,
    /// Stereoscopic 3d metadata.
    Stereo3d = 2,
    /// The data is the AVMatrixEncoding enum.
    MatrixEncoding = 3,
    /// Metadata relevant to a downmix procedure.
    DownmixInfo = 4,
    /// ReplayGain information.
    ReplayGain = 5,
    /// 3x3 transformation matrix describing an affine transformation
    /// for correct presentation.
    DisplayMatrix = 6,
    /// Active Format Description data consisting of a single byte.
    Afd = 7,
    /// Motion vectors exported by some codecs.
    MotionVectors = 8,
    /// Recommends skipping the specified number of samples.
    SkipSamples = 9,
    /// Audio service type.
    AudioServiceType = 10,
    /// Mastering display metadata associated with a video frame.
    MasteringDisplayMetadata = 11,
    /// The GOP timecode in 25 bit timecode format.
    GopTimecode = 12,
    /// Spherical mapping metadata.
    Spherical = 13,
    /// Content light level (based on CTA-861.3).
    ContentLightLevel = 14,
    /// ICC profile as an opaque octet buffer following ISO 15076-1.
    IccProfile = 15,
    /// SMPTE ST 12-1 timecode.
    S12mTimecode = 16,
    /// HDR dynamic metadata (SMPTE 2094-40:2016).
    DynamicHdrPlus = 17,
    /// Regions Of Interest.
    RegionsOfInterest = 18,
    /// Encoding parameters for a video frame.
    VideoEncParams = 19,
    /// User data unregistered metadata (`H.26[45]` UDU SEI message).
    SeiUnregistered = 20,
    /// Film grain parameters for a frame.
    FilmGrainParams = 21,
    /// Bounding boxes for object detection and classification.
    DetectionBboxes = 22,
    /// Dolby Vision RPU raw data, suitable for passing to x265 or other libraries.
    DoviRpuBuffer = 23,
    /// Parsed Dolby Vision metadata.
    DoviMetadata = 24,
    /// HDR Vivid dynamic metadata (CUVA 005.1-2021).
    DynamicHdrVivid = 25,
    /// Ambient viewing environment metadata (H.274).
    AmbientViewingEnvironment = 26,
    /// Encoder-specific hinting information about changed/unchanged portions of a frame.
    VideoHint = 27,
    /// Raw LCEVC payload data.
    Lcevc = 28,
    /// View ID for multi-view video streams (e.g. stereoscopic 3D content).
    ViewId = 29,
    /// 3D reference displays information.
    ThreeDReferenceDisplays = 30,
    /// Extensible image file format metadata (EXIF).
    Exif = 31,
}

/// Side data associated with a frame, matching FFmpeg's `AVFrameSideData`.
#[derive(Debug, Clone)]
pub struct FrameSideData {
    pub data_type: FrameSideDataType,
    pub data: Vec<u8>,
}

/// Codec tag for the AV1/AOM variant of [`FilmGrainParams`].
const FILM_GRAIN_CODEC_AV1: u8 = 1;
/// Version of the [`FilmGrainParams`] byte encoding.
const FILM_GRAIN_PARAMS_VERSION: u8 = 1;

/// AV1 film grain parameters carried by a
/// [`FrameSideDataType::FilmGrainParams`] side-data entry.
///
/// Mirrors the AV1 fields of FFmpeg's `AVFilmGrainParams`
/// (`libavutil/film_grain_params.h`) as exported by FFmpeg's `av1dec` and
/// `libdav1d` decoders when grain is not applied to the pixels. The byte
/// payload is produced by [`FilmGrainParams::to_bytes`] and read back with
/// [`FilmGrainParams::from_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilmGrainParams {
    /// Seed for the grain synthesis process.
    pub seed: u64,
    /// Display width of the frame the parameters belong to.
    pub width: u32,
    /// Display height of the frame the parameters belong to.
    pub height: u32,
    /// Horizontal chroma subsampling (1 = subsampled).
    pub subsampling_x: u8,
    /// Vertical chroma subsampling (1 = subsampled).
    pub subsampling_y: u8,
    /// Video signal range.
    pub color_range: ColorRange,
    /// Video signal primaries.
    pub color_primaries: ColorPrimaries,
    /// Video signal transfer characteristic.
    pub color_trc: ColorTransferCharacteristic,
    /// Video signal matrix coefficients.
    pub color_space: ColorSpace,
    /// Luma bit depth, or 0 when unknown.
    ///
    /// FFmpeg leaves this 0 for AV1; the frame's pixel format carries the
    /// real depth.
    pub bit_depth_luma: u8,
    /// Chroma bit depth, or 0 when unknown.
    pub bit_depth_chroma: u8,
    /// AV1/AOM-specific parameters.
    pub aom: FilmGrainAomParams,
}

/// AV1/AOM-specific film grain parameters, mirroring FFmpeg's
/// `AVFilmGrainAOMParams`.
///
/// Field values match FFmpeg; integer types are narrowed to the ranges the
/// AV1 specification allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilmGrainAomParams {
    /// Number of points in the piecewise linear luma scaling function.
    pub num_y_points: u8,
    /// Luma scaling function points as `[value, scaling]`.
    pub y_points: [[u8; 2]; 14],
    /// Derive the chroma scaling function from luma.
    pub chroma_scaling_from_luma: bool,
    /// Number of points for the Cb and Cr scaling functions.
    pub num_uv_points: [u8; 2],
    /// Chroma scaling function points as `[value, scaling]`, per plane.
    pub uv_points: [[[u8; 2]; 10]; 2],
    /// Shift applied to the chroma components (8..=11 for AV1).
    pub scaling_shift: u8,
    /// Auto-regression lag.
    pub ar_coeff_lag: u8,
    /// Luma auto-regression coefficients.
    pub ar_coeffs_y: [i8; 24],
    /// Chroma auto-regression coefficients, per plane.
    pub ar_coeffs_uv: [[i8; 25]; 2],
    /// Range of the auto-regressive coefficients (6..=9 for AV1).
    pub ar_coeff_shift: u8,
    /// Down shift applied to generated gaussian numbers.
    pub grain_scale_shift: u8,
    /// Luma/chroma multipliers for the component scaling function.
    pub uv_mult: [i16; 2],
    /// Luma multipliers for the component scaling function.
    pub uv_mult_luma: [i16; 2],
    /// Offsets for the component scaling function ([-256, 255] for AV1).
    pub uv_offset: [i16; 2],
    /// Overlap film grain blocks.
    pub overlap_flag: bool,
    /// Clip to limited color levels after applying grain.
    pub limit_output_range: bool,
}

impl Default for FilmGrainAomParams {
    fn default() -> Self {
        Self {
            num_y_points: 0,
            y_points: [[0; 2]; 14],
            chroma_scaling_from_luma: false,
            num_uv_points: [0; 2],
            uv_points: [[[0; 2]; 10]; 2],
            scaling_shift: 8,
            ar_coeff_lag: 0,
            ar_coeffs_y: [0; 24],
            ar_coeffs_uv: [[0; 25]; 2],
            ar_coeff_shift: 6,
            grain_scale_shift: 0,
            uv_mult: [0; 2],
            uv_mult_luma: [0; 2],
            uv_offset: [0; 2],
            overlap_flag: false,
            limit_output_range: false,
        }
    }
}

impl FilmGrainParams {
    /// Serialize into the opaque `FrameSideData::data` payload.
    ///
    /// Layout (little-endian, fixed size):
    ///
    /// | Field | Encoding |
    /// |---|---|
    /// | version | `u8`, currently 1 |
    /// | codec | `u8`, 1 = AV1/AOM |
    /// | seed | `u64` |
    /// | width, height | `u32` each |
    /// | subsampling_x, subsampling_y | `u8` each |
    /// | color_range, color_primaries, color_trc, color_space | `i32` each (FFmpeg enum values) |
    /// | bit_depth_luma, bit_depth_chroma | `u8` each |
    /// | aom.num_y_points | `u8` |
    /// | aom.y_points | 14 x (`u8` value, `u8` scaling) |
    /// | aom.chroma_scaling_from_luma | `u8`, 0 or 1 |
    /// | aom.num_uv_points | 2 x `u8` |
    /// | aom.uv_points | 2 x 10 x (`u8` value, `u8` scaling) |
    /// | aom.scaling_shift, aom.ar_coeff_lag | `u8` each |
    /// | aom.ar_coeffs_y | 24 x `i8` |
    /// | aom.ar_coeffs_uv | 2 x 25 x `i8` |
    /// | aom.ar_coeff_shift, aom.grain_scale_shift | `u8` each |
    /// | aom.uv_mult, aom.uv_mult_luma, aom.uv_offset | 2 x `i16` each |
    /// | aom.overlap_flag, aom.limit_output_range | `u8` each, 0 or 1 |
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(202);
        out.push(FILM_GRAIN_PARAMS_VERSION);
        out.push(FILM_GRAIN_CODEC_AV1);
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.push(self.subsampling_x);
        out.push(self.subsampling_y);
        out.extend_from_slice(&(self.color_range as i32).to_le_bytes());
        out.extend_from_slice(&(self.color_primaries as i32).to_le_bytes());
        out.extend_from_slice(&(self.color_trc as i32).to_le_bytes());
        out.extend_from_slice(&(self.color_space as i32).to_le_bytes());
        out.push(self.bit_depth_luma);
        out.push(self.bit_depth_chroma);

        let aom = &self.aom;
        out.push(aom.num_y_points);
        for point in &aom.y_points {
            out.extend_from_slice(point);
        }
        out.push(u8::from(aom.chroma_scaling_from_luma));
        out.extend_from_slice(&aom.num_uv_points);
        for plane in &aom.uv_points {
            for point in plane {
                out.extend_from_slice(point);
            }
        }
        out.push(aom.scaling_shift);
        out.push(aom.ar_coeff_lag);
        out.extend(aom.ar_coeffs_y.iter().map(|&c| c as u8));
        for plane in &aom.ar_coeffs_uv {
            out.extend(plane.iter().map(|&c| c as u8));
        }
        out.push(aom.ar_coeff_shift);
        out.push(aom.grain_scale_shift);
        for value in aom.uv_mult {
            out.extend_from_slice(&value.to_le_bytes());
        }
        for value in aom.uv_mult_luma {
            out.extend_from_slice(&value.to_le_bytes());
        }
        for value in aom.uv_offset {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.push(u8::from(aom.overlap_flag));
        out.push(u8::from(aom.limit_output_range));
        out
    }

    /// Parse a payload produced by [`FilmGrainParams::to_bytes`].
    ///
    /// Returns `None` for an unknown version or codec tag, truncated data, or
    /// trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut reader = ByteReader::new(bytes);
        if reader.u8()? != FILM_GRAIN_PARAMS_VERSION || reader.u8()? != FILM_GRAIN_CODEC_AV1 {
            return None;
        }
        let seed = reader.u64()?;
        let width = reader.u32()?;
        let height = reader.u32()?;
        let subsampling_x = reader.u8()?;
        let subsampling_y = reader.u8()?;
        let color_range = color_range_from_code(reader.i32()?);
        let color_primaries = color_primaries_from_code(reader.i32()?);
        let color_trc = color_trc_from_code(reader.i32()?);
        let color_space = color_space_from_code(reader.i32()?);
        let bit_depth_luma = reader.u8()?;
        let bit_depth_chroma = reader.u8()?;

        let num_y_points = reader.u8()?;
        let mut y_points = [[0u8; 2]; 14];
        for point in &mut y_points {
            point[0] = reader.u8()?;
            point[1] = reader.u8()?;
        }
        let chroma_scaling_from_luma = reader.u8()? != 0;
        let num_uv_points = [reader.u8()?, reader.u8()?];
        let mut uv_points = [[[0u8; 2]; 10]; 2];
        for plane in &mut uv_points {
            for point in plane {
                point[0] = reader.u8()?;
                point[1] = reader.u8()?;
            }
        }
        let scaling_shift = reader.u8()?;
        let ar_coeff_lag = reader.u8()?;
        let mut ar_coeffs_y = [0i8; 24];
        for coeff in &mut ar_coeffs_y {
            *coeff = reader.i8()?;
        }
        let mut ar_coeffs_uv = [[0i8; 25]; 2];
        for plane in &mut ar_coeffs_uv {
            for coeff in plane {
                *coeff = reader.i8()?;
            }
        }
        let ar_coeff_shift = reader.u8()?;
        let grain_scale_shift = reader.u8()?;
        let uv_mult = [reader.i16()?, reader.i16()?];
        let uv_mult_luma = [reader.i16()?, reader.i16()?];
        let uv_offset = [reader.i16()?, reader.i16()?];
        let overlap_flag = reader.u8()? != 0;
        let limit_output_range = reader.u8()? != 0;
        if !reader.is_empty() {
            return None;
        }

        Some(Self {
            seed,
            width,
            height,
            subsampling_x,
            subsampling_y,
            color_range,
            color_primaries,
            color_trc,
            color_space,
            bit_depth_luma,
            bit_depth_chroma,
            aom: FilmGrainAomParams {
                num_y_points,
                y_points,
                chroma_scaling_from_luma,
                num_uv_points,
                uv_points,
                scaling_shift,
                ar_coeff_lag,
                ar_coeffs_y,
                ar_coeffs_uv,
                ar_coeff_shift,
                grain_scale_shift,
                uv_mult,
                uv_mult_luma,
                uv_offset,
                overlap_flag,
                limit_output_range,
            },
        })
    }
}

fn color_range_from_code(code: i32) -> ColorRange {
    match code {
        1 => ColorRange::Mpeg,
        2 => ColorRange::Jpeg,
        _ => ColorRange::Unspecified,
    }
}

fn color_primaries_from_code(code: i32) -> ColorPrimaries {
    u16::try_from(code)
        .map(ColorPrimaries::from_code_point)
        .unwrap_or(ColorPrimaries::Unspecified)
}

fn color_trc_from_code(code: i32) -> ColorTransferCharacteristic {
    u16::try_from(code)
        .map(ColorTransferCharacteristic::from_code_point)
        .unwrap_or(ColorTransferCharacteristic::Unspecified)
}

fn color_space_from_code(code: i32) -> ColorSpace {
    u16::try_from(code)
        .map(ColorSpace::from_code_point)
        .unwrap_or(ColorSpace::Unspecified)
}

/// Bounds-checked reader over a [`FilmGrainParams`] payload.
struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn i8(&mut self) -> Option<i8> {
        Some(i8::from_ne_bytes([self.u8()?]))
    }

    fn i16(&mut self) -> Option<i16> {
        Some(i16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_side_data_type_discriminants() {
        // Verify key discriminant values match FFmpeg's enum.
        assert_eq!(FrameSideDataType::Panscan as u32, 0);
        assert_eq!(FrameSideDataType::A53Cc as u32, 1);
        assert_eq!(FrameSideDataType::DisplayMatrix as u32, 6);
        assert_eq!(FrameSideDataType::MasteringDisplayMetadata as u32, 11);
        assert_eq!(FrameSideDataType::ContentLightLevel as u32, 14);
        assert_eq!(FrameSideDataType::FilmGrainParams as u32, 21);
        assert_eq!(FrameSideDataType::DoviRpuBuffer as u32, 23);
        assert_eq!(FrameSideDataType::DoviMetadata as u32, 24);
        assert_eq!(FrameSideDataType::DynamicHdrVivid as u32, 25);
        assert_eq!(FrameSideDataType::AmbientViewingEnvironment as u32, 26);
        assert_eq!(FrameSideDataType::VideoHint as u32, 27);
        assert_eq!(FrameSideDataType::Lcevc as u32, 28);
        assert_eq!(FrameSideDataType::ViewId as u32, 29);
        assert_eq!(FrameSideDataType::ThreeDReferenceDisplays as u32, 30);
        assert_eq!(FrameSideDataType::Exif as u32, 31);
    }

    #[test]
    fn test_frame_side_data_creation() {
        let sd = FrameSideData {
            data_type: FrameSideDataType::A53Cc,
            data: vec![0x01, 0x02, 0x03],
        };
        assert_eq!(sd.data_type, FrameSideDataType::A53Cc);
        assert_eq!(sd.data.len(), 3);
    }

    #[test]
    fn test_frame_side_data_clone() {
        let sd = FrameSideData {
            data_type: FrameSideDataType::IccProfile,
            data: vec![0xFF; 100],
        };
        let sd2 = sd.clone();
        assert_eq!(sd2.data_type, FrameSideDataType::IccProfile);
        assert_eq!(sd2.data.len(), 100);
    }

    fn sample_film_grain_params() -> FilmGrainParams {
        FilmGrainParams {
            seed: 0xDEAD_BEEF_1234_5678,
            width: 176,
            height: 144,
            subsampling_x: 1,
            subsampling_y: 1,
            color_range: ColorRange::Jpeg,
            color_primaries: ColorPrimaries::Bt2020,
            color_trc: ColorTransferCharacteristic::Smpte2084,
            color_space: ColorSpace::Bt2020Ncl,
            bit_depth_luma: 0,
            bit_depth_chroma: 0,
            aom: FilmGrainAomParams {
                num_y_points: 3,
                y_points: [
                    [12, 34],
                    [56, 78],
                    [90, 123],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                    [0; 2],
                ],
                chroma_scaling_from_luma: true,
                num_uv_points: [2, 1],
                uv_points: [
                    [
                        [5, 6],
                        [7, 8],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                    ],
                    [
                        [9, 10],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                        [0; 2],
                    ],
                ],
                scaling_shift: 10,
                ar_coeff_lag: 2,
                ar_coeffs_y: [
                    1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17, -18, 19,
                    -20, 21, -22, 23, -24,
                ],
                ar_coeffs_uv: [
                    [
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                        22, 23, 24, 25,
                    ],
                    [
                        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17,
                        -18, -19, -20, -21, -22, -23, -24, -25,
                    ],
                ],
                ar_coeff_shift: 7,
                grain_scale_shift: 3,
                uv_mult: [-128, 127],
                uv_mult_luma: [-1, 1],
                uv_offset: [-256, 255],
                overlap_flag: true,
                limit_output_range: false,
            },
        }
    }

    #[test]
    fn test_film_grain_params_roundtrip() {
        let params = sample_film_grain_params();
        let bytes = params.to_bytes();
        assert_eq!(bytes.len(), 202);
        assert_eq!(FilmGrainParams::from_bytes(&bytes), Some(params));
    }

    #[test]
    fn test_film_grain_params_rejects_bad_payloads() {
        let bytes = sample_film_grain_params().to_bytes();

        // Wrong version.
        let mut bad = bytes.clone();
        bad[0] = 0xFF;
        assert_eq!(FilmGrainParams::from_bytes(&bad), None);

        // Wrong codec tag.
        let mut bad = bytes.clone();
        bad[1] = 2;
        assert_eq!(FilmGrainParams::from_bytes(&bad), None);

        // Truncated.
        assert_eq!(FilmGrainParams::from_bytes(&bytes[..bytes.len() - 1]), None);

        // Trailing garbage.
        let mut bad = bytes.clone();
        bad.push(0);
        assert_eq!(FilmGrainParams::from_bytes(&bad), None);

        // Empty.
        assert_eq!(FilmGrainParams::from_bytes(&[]), None);
    }
}
