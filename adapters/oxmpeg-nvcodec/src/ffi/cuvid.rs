#![allow(unsafe_code)] // FFI type definitions mirroring the ffnvcodec C headers
#![allow(non_snake_case)] // field names mirror the C headers verbatim
#![allow(non_camel_case_types)] // type names mirror the C headers verbatim
//! NVDEC decode API types.
//!
//! Hand-written from `ffnvcodec/dynlink_cuviddec.h` and
//! `ffnvcodec/dynlink_nvcuvid.h` (MIT). The proprietary `libnvcuvid.so.1` is
//! loaded at runtime, never linked.
//!
//! `tcu_ulong` in the headers is `unsigned long`, modelled as [`c_ulong`].
//! Bitfields are modelled as the underlying integer plus documented masks,
//! which keeps the C layout exactly.

use core::ffi::{c_int, c_short, c_uint, c_ulong, c_ushort, c_void};

use crate::ffi::cuda::{CUcontext, CUresult, CUstream, CUvideoctxlock};

/// `cudaVideoCodec` (`dynlink_cuviddec.h`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaVideoCodec(pub c_int);

impl CudaVideoCodec {
    pub const MPEG1: Self = Self(0);
    pub const MPEG2: Self = Self(1);
    pub const MPEG4: Self = Self(2);
    pub const VC1: Self = Self(3);
    pub const H264: Self = Self(4);
    pub const JPEG: Self = Self(5);
    pub const H264_SVC: Self = Self(6);
    pub const H264_MVC: Self = Self(7);
    pub const HEVC: Self = Self(8);
    pub const VP8: Self = Self(9);
    pub const VP9: Self = Self(10);
    pub const AV1: Self = Self(11);
}

/// `cudaVideoChromaFormat`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaVideoChromaFormat(pub c_int);

impl CudaVideoChromaFormat {
    pub const MONOCHROME: Self = Self(0);
    pub const YUV420: Self = Self(1);
    pub const YUV422: Self = Self(2);
    pub const YUV444: Self = Self(3);
}

/// `cudaVideoSurfaceFormat`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaVideoSurfaceFormat(pub c_int);

impl CudaVideoSurfaceFormat {
    pub const NV12: Self = Self(0);
    pub const P016: Self = Self(1);
    pub const YUV444: Self = Self(2);
    pub const YUV444_16BIT: Self = Self(3);
    pub const NV16: Self = Self(4);
    pub const P216: Self = Self(5);
    pub const NV12_OPAQUE: Self = Self(6);
    pub const P016_OPAQUE: Self = Self(7);
    pub const YUV444_OPAQUE: Self = Self(8);
    pub const YUV444_16BIT_OPAQUE: Self = Self(9);
    pub const NV16_OPAQUE: Self = Self(10);
    pub const P216_OPAQUE: Self = Self(11);
}

/// `cudaVideoDeinterlaceMode`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaVideoDeinterlaceMode(pub c_int);

impl CudaVideoDeinterlaceMode {
    pub const WEAVE: Self = Self(0);
    pub const BOB: Self = Self(1);
    pub const ADAPTIVE: Self = Self(2);
}

/// `CUvideodecoder` (`void *`).
pub type CUvideodecoder = *mut c_void;
/// `CUvideoparser` (`void *`).
pub type CUvideoparser = *mut c_void;
/// `CUvideotimestamp` (`long long`).
pub type CUvideotimestamp = i64;

/// `CUVIDDECODECAPS` from `dynlink_cuviddec.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDDECODECAPS {
    pub eCodecType: CudaVideoCodec,
    pub eChromaFormat: CudaVideoChromaFormat,
    pub nBitDepthMinus8: c_uint,
    pub reserved1: [c_uint; 3],
    pub bIsSupported: u8,
    pub nNumNVDECs: u8,
    pub nOutputFormatMask: c_ushort,
    pub nMaxWidth: c_uint,
    pub nMaxHeight: c_uint,
    pub nMaxMBCount: c_uint,
    pub nMinWidth: c_ushort,
    pub nMinHeight: c_ushort,
    pub bIsHistogramSupported: u8,
    pub nCounterBitDepth: u8,
    pub nMaxHistogramBins: c_ushort,
    pub bIsDecodeStatsSupported: u8,
    pub reserved4: [u8; 3],
    pub reserved3: [c_uint; 9],
}

impl CUVIDDECODECAPS {
    /// A zeroed caps query for one codec/chroma/bit-depth combination.
    pub fn new(
        codec: CudaVideoCodec,
        chroma: CudaVideoChromaFormat,
        bit_depth_minus8: c_uint,
    ) -> Self {
        Self {
            eCodecType: codec,
            eChromaFormat: chroma,
            nBitDepthMinus8: bit_depth_minus8,
            ..Self::default()
        }
    }
}

/// A rectangle used by `CUVIDDECODECREATEINFO` (`short` fields).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuvidRect {
    pub left: c_short,
    pub top: c_short,
    pub right: c_short,
    pub bottom: c_short,
}

/// `CUVIDDECODECREATEINFO` from `dynlink_cuviddec.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: c_ulong,
    pub ulHeight: c_ulong,
    pub ulNumDecodeSurfaces: c_ulong,
    pub CodecType: CudaVideoCodec,
    pub ChromaFormat: CudaVideoChromaFormat,
    pub ulCreationFlags: c_ulong,
    pub bitDepthMinus8: c_ulong,
    pub ulIntraDecodeOnly: c_ulong,
    pub ulMaxWidth: c_ulong,
    pub ulMaxHeight: c_ulong,
    pub Reserved1: c_ulong,
    pub display_area: CuvidRect,
    pub OutputFormat: CudaVideoSurfaceFormat,
    pub DeinterlaceMode: CudaVideoDeinterlaceMode,
    pub ulTargetWidth: c_ulong,
    pub ulTargetHeight: c_ulong,
    pub ulNumOutputSurfaces: c_ulong,
    pub vidLock: CUvideoctxlock,
    pub target_rect: CuvidRect,
    pub enableHistogram: c_ulong,
    pub enableDecodeFeatures: c_ulong,
    pub Reserved2: [c_ulong; 3],
}

/// The `CodecSpecific` union of [`CUVIDPICPARAMS`].
///
/// Only the largest member, `unsigned int CodecReserved[1024]`, is represented.
/// It fixes the union size at 4096 bytes; the union's alignment is 8 because
/// `CUVIDH264PICPARAMS` contains 64-bit members. Codec-specific views (H.264,
/// HEVC, ...) are added together with the decode path in M1.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy)]
pub struct CUVIDPICPARAMS_CODECSPECIFIC {
    pub CodecReserved: [c_uint; 1024],
}

impl Default for CUVIDPICPARAMS_CODECSPECIFIC {
    fn default() -> Self {
        Self {
            CodecReserved: [0; 1024],
        }
    }
}

/// `CUVIDPICPARAMS` from `dynlink_cuviddec.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDPICPARAMS {
    pub PicWidthInMbs: c_int,
    pub FrameHeightInMbs: c_int,
    pub CurrPicIdx: c_int,
    pub field_pic_flag: c_int,
    pub bottom_field_flag: c_int,
    pub second_field: c_int,
    pub nBitstreamDataLen: c_uint,
    pub pBitstreamData: *const u8,
    pub nNumSlices: c_uint,
    pub pSliceDataOffsets: *const c_uint,
    pub ref_pic_flag: c_int,
    pub intra_pic_flag: c_int,
    pub timestamp: CUvideotimestamp,
    pub Reserved: [c_uint; 28],
    pub CodecSpecific: CUVIDPICPARAMS_CODECSPECIFIC,
}

/// `CUVIDPROCPARAMSEXT` from `dynlink_cuviddec.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDPROCPARAMSEXT {
    pub decode_stats_size: c_uint,
    pub reserved1: [c_uint; 31],
    pub decode_stats_dptr: *mut u64,
    pub reserved_ptr: [*mut c_void; 15],
}

/// `CUVIDPROCPARAMS` from `dynlink_cuviddec.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUVIDPROCPARAMS {
    pub progressive_frame: c_int,
    pub second_field: c_int,
    pub top_field_first: c_int,
    pub unpaired_field: c_int,
    pub reserved_flags: c_uint,
    pub reserved_zero: c_uint,
    pub raw_input_dptr: u64,
    pub raw_input_pitch: c_uint,
    pub raw_input_format: c_uint,
    pub raw_output_dptr: u64,
    pub raw_output_pitch: c_uint,
    pub Reserved1: c_uint,
    pub output_stream: CUstream,
    pub Reserved: [c_uint; 46],
    pub histogram_dptr: *mut u64,
    pub pCuvidProcExt: *mut CUVIDPROCPARAMSEXT,
}

impl Default for CUVIDPROCPARAMS {
    fn default() -> Self {
        Self {
            progressive_frame: 0,
            second_field: 0,
            top_field_first: 0,
            unpaired_field: 0,
            reserved_flags: 0,
            reserved_zero: 0,
            raw_input_dptr: 0,
            raw_input_pitch: 0,
            raw_input_format: 0,
            raw_output_dptr: 0,
            raw_output_pitch: 0,
            Reserved1: 0,
            output_stream: core::ptr::null_mut(),
            Reserved: [0; 46],
            histogram_dptr: core::ptr::null_mut(),
            pCuvidProcExt: core::ptr::null_mut(),
        }
    }
}

/// Frame rate as `numerator / denominator`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuvideoFrameRate {
    pub numerator: c_uint,
    pub denominator: c_uint,
}

/// Display rectangle used by [`CUVIDEOFORMAT`] (`int` fields).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuvideoDisplayArea {
    pub left: c_int,
    pub top: c_int,
    pub right: c_int,
    pub bottom: c_int,
}

/// Display aspect ratio.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuvideoAspectRatio {
    pub x: c_int,
    pub y: c_int,
}

/// `video_signal_description` of [`CUVIDEOFORMAT`].
///
/// `flags` packs the C bitfields: bits 0-2 `video_format`,
/// bit 3 `video_full_range_flag`, bits 4-7 `reserved_zero_bits`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuvideoSignalDescription {
    pub flags: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

/// `CUVIDEOFORMAT` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDEOFORMAT {
    pub codec: CudaVideoCodec,
    pub frame_rate: CuvideoFrameRate,
    pub progressive_sequence: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub min_num_decode_surfaces: u8,
    pub coded_width: c_uint,
    pub coded_height: c_uint,
    pub display_area: CuvideoDisplayArea,
    pub chroma_format: CudaVideoChromaFormat,
    pub bitrate: c_uint,
    pub display_aspect_ratio: CuvideoAspectRatio,
    pub video_signal_description: CuvideoSignalDescription,
    pub seqhdr_data_length: c_uint,
}

/// `CUVIDEOFORMATEX` from `dynlink_nvcuvid.h`.
///
/// The anonymous union is represented by its `raw_seqhdr_data` member, which is
/// also its largest member (1024 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUVIDEOFORMATEX {
    pub format: CUVIDEOFORMAT,
    pub raw_seqhdr_data: [u8; 1024],
}

impl Default for CUVIDEOFORMATEX {
    fn default() -> Self {
        Self {
            format: CUVIDEOFORMAT::default(),
            raw_seqhdr_data: [0; 1024],
        }
    }
}

/// `CUVIDOPERATINGPOINTINFO` from `dynlink_nvcuvid.h`.
///
/// The union is represented by its largest member, `CodecReserved[1024]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUVIDOPERATINGPOINTINFO {
    pub codec: CudaVideoCodec,
    pub CodecReserved: [u8; 1024],
}

impl Default for CUVIDOPERATINGPOINTINFO {
    fn default() -> Self {
        Self {
            codec: CudaVideoCodec::default(),
            CodecReserved: [0; 1024],
        }
    }
}

/// `CUSEIMESSAGE` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUSEIMESSAGE {
    pub sei_message_type: u8,
    pub reserved: [u8; 3],
    pub sei_message_size: c_uint,
}

/// `CUVIDSEIMESSAGEINFO` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDSEIMESSAGEINFO {
    pub pSEIData: *mut c_void,
    pub pSEIMessage: *mut CUSEIMESSAGE,
    pub sei_message_count: c_uint,
    pub picIdx: c_uint,
}

/// `CUVIDPARSERDISPINFO` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDPARSERDISPINFO {
    pub picture_index: c_int,
    pub progressive_frame: c_int,
    pub top_field_first: c_int,
    pub repeat_first_field: c_int,
    pub timestamp: CUvideotimestamp,
}

/// `PFNVIDSEQUENCECALLBACK`.
pub type PFNVIDSEQUENCECALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int>;
/// `PFNVIDDECODECALLBACK`.
pub type PFNVIDDECODECALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPICPARAMS) -> c_int>;
/// `PFNVIDDISPLAYCALLBACK`.
pub type PFNVIDDISPLAYCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int>;
/// `PFNVIDOPPOINTCALLBACK`.
pub type PFNVIDOPPOINTCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDOPERATINGPOINTINFO) -> c_int>;
/// `PFNVIDSEIMSGCALLBACK`.
pub type PFNVIDSEIMSGCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDSEIMESSAGEINFO) -> c_int>;

/// `CUVIDPARSERPARAMS` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDPARSERPARAMS {
    pub CodecType: CudaVideoCodec,
    pub ulMaxNumDecodeSurfaces: c_uint,
    pub ulClockRate: c_uint,
    pub ulErrorThreshold: c_uint,
    pub ulMaxDisplayDelay: c_uint,
    /// Bitfield: bit 0 `bAnnexb`, bit 1 `bMemoryOptimize`, bits 2-31 `uReserved`.
    pub flags: c_uint,
    pub uReserved1: [c_uint; 4],
    pub pUserData: *mut c_void,
    pub pfnSequenceCallback: PFNVIDSEQUENCECALLBACK,
    pub pfnDecodePicture: PFNVIDDECODECALLBACK,
    pub pfnDisplayPicture: PFNVIDDISPLAYCALLBACK,
    pub pfnGetOperatingPoint: PFNVIDOPPOINTCALLBACK,
    pub pfnGetSEIMsg: PFNVIDSEIMSGCALLBACK,
    pub pvReserved2: [*mut c_void; 5],
    pub pExtVideoInfo: *mut CUVIDEOFORMATEX,
}

impl CUVIDPARSERPARAMS {
    /// `bAnnexb`.
    pub const FLAG_ANNEXB: c_uint = 1 << 0;
    /// `bMemoryOptimize`.
    pub const FLAG_MEMORY_OPTIMIZE: c_uint = 1 << 1;
}

/// `CUVIDSOURCEDATAPACKET` from `dynlink_nvcuvid.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: c_ulong,
    pub payload_size: c_ulong,
    pub payload: *const u8,
    pub timestamp: CUvideotimestamp,
}

impl CUVIDSOURCEDATAPACKET {
    /// `CUVID_PKT_ENDOFSTREAM`: this is the last packet of the stream.
    pub const FLAG_ENDOFSTREAM: c_ulong = 0x01;
    /// `CUVID_PKT_TIMESTAMP`: `timestamp` is valid.
    pub const FLAG_TIMESTAMP: c_ulong = 0x02;
    /// `CUVID_PKT_DISCONTINUITY`: signal a discontinuity.
    pub const FLAG_DISCONTINUITY: c_ulong = 0x04;
    /// `CUVID_PKT_ENDOFPICTURE`: the packet contains exactly one frame or field.
    pub const FLAG_ENDOFPICTURE: c_ulong = 0x08;
}

/// `cuvidGetDecoderCaps`.
pub type CuvidGetDecoderCaps = unsafe extern "C" fn(caps: *mut CUVIDDECODECAPS) -> CUresult;
/// `cuvidCreateDecoder`.
pub type CuvidCreateDecoder = unsafe extern "C" fn(
    decoder: *mut CUvideodecoder,
    info: *mut CUVIDDECODECREATEINFO,
) -> CUresult;
/// `cuvidDestroyDecoder`.
pub type CuvidDestroyDecoder = unsafe extern "C" fn(decoder: CUvideodecoder) -> CUresult;
/// `cuvidDecodePicture`.
pub type CuvidDecodePicture =
    unsafe extern "C" fn(decoder: CUvideodecoder, params: *mut CUVIDPICPARAMS) -> CUresult;
/// `cuvidMapVideoFrame64`.
pub type CuvidMapVideoFrame64 = unsafe extern "C" fn(
    decoder: CUvideodecoder,
    pic_idx: c_int,
    dev_ptr: *mut u64,
    pitch: *mut c_uint,
    proc_params: *mut CUVIDPROCPARAMS,
) -> CUresult;
/// `cuvidUnmapVideoFrame64`.
pub type CuvidUnmapVideoFrame64 =
    unsafe extern "C" fn(decoder: CUvideodecoder, dev_ptr: u64) -> CUresult;
/// `cuvidCreateVideoParser`.
pub type CuvidCreateVideoParser =
    unsafe extern "C" fn(parser: *mut CUvideoparser, params: *mut CUVIDPARSERPARAMS) -> CUresult;
/// `cuvidParseVideoData`.
pub type CuvidParseVideoData =
    unsafe extern "C" fn(parser: CUvideoparser, packet: *mut CUVIDSOURCEDATAPACKET) -> CUresult;
/// `cuvidDestroyVideoParser`.
pub type CuvidDestroyVideoParser = unsafe extern "C" fn(parser: CUvideoparser) -> CUresult;
/// `cuvidCtxLockCreate`.
pub type CuvidCtxLockCreate =
    unsafe extern "C" fn(lock: *mut CUvideoctxlock, ctx: CUcontext) -> CUresult;
/// `cuvidCtxLockDestroy`.
pub type CuvidCtxLockDestroy = unsafe extern "C" fn(lock: CUvideoctxlock) -> CUresult;

#[cfg(all(test, target_pointer_width = "64", target_family = "unix"))]
mod layout {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    // Expected values were extracted from the installed ffnvcodec headers by
    // compiling sizeof/alignof/offsetof against them on x86_64 Linux (LP64).

    #[test]
    fn enum_values_match_header() {
        assert_eq!(CudaVideoCodec::H264.0, 4);
        assert_eq!(CudaVideoCodec::HEVC.0, 8);
        assert_eq!(CudaVideoCodec::VP8.0, 9);
        assert_eq!(CudaVideoCodec::VP9.0, 10);
        assert_eq!(CudaVideoCodec::AV1.0, 11);
        assert_eq!(CudaVideoChromaFormat::MONOCHROME.0, 0);
        assert_eq!(CudaVideoChromaFormat::YUV420.0, 1);
        assert_eq!(CudaVideoChromaFormat::YUV422.0, 2);
        assert_eq!(CudaVideoChromaFormat::YUV444.0, 3);
    }

    #[test]
    fn decoder_caps_layout() {
        assert_eq!(size_of::<CUVIDDECODECAPS>(), 88);
        assert_eq!(align_of::<CUVIDDECODECAPS>(), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, bIsSupported), 24);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nNumNVDECs), 25);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nOutputFormatMask), 26);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxWidth), 28);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxHeight), 32);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxMBCount), 36);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMinWidth), 40);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMinHeight), 42);
        assert_eq!(offset_of!(CUVIDDECODECAPS, bIsDecodeStatsSupported), 48);
        assert_eq!(offset_of!(CUVIDDECODECAPS, reserved3), 52);
    }

    #[test]
    fn decoder_create_info_layout() {
        assert_eq!(size_of::<CUVIDDECODECREATEINFO>(), 176);
        assert_eq!(align_of::<CUVIDDECODECREATEINFO>(), 8);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, ulWidth), 0);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, CodecType), 24);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, ChromaFormat), 28);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, bitDepthMinus8), 40);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, display_area), 80);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, OutputFormat), 88);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, vidLock), 120);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, target_rect), 128);
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, Reserved2), 152);
    }

    #[test]
    fn pic_params_layout() {
        assert_eq!(size_of::<CUVIDPICPARAMS>(), 4280);
        assert_eq!(align_of::<CUVIDPICPARAMS>(), 8);
        assert_eq!(size_of::<CUVIDPICPARAMS_CODECSPECIFIC>(), 4096);
        assert_eq!(align_of::<CUVIDPICPARAMS_CODECSPECIFIC>(), 8);
        assert_eq!(offset_of!(CUVIDPICPARAMS, pBitstreamData), 32);
        assert_eq!(offset_of!(CUVIDPICPARAMS, pSliceDataOffsets), 48);
        assert_eq!(offset_of!(CUVIDPICPARAMS, timestamp), 64);
        assert_eq!(offset_of!(CUVIDPICPARAMS, Reserved), 72);
        assert_eq!(offset_of!(CUVIDPICPARAMS, CodecSpecific), 184);
    }

    #[test]
    fn proc_params_layout() {
        assert_eq!(size_of::<CUVIDPROCPARAMS>(), 264);
        assert_eq!(align_of::<CUVIDPROCPARAMS>(), 8);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, output_stream), 56);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, Reserved), 64);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, histogram_dptr), 248);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, pCuvidProcExt), 256);
        assert_eq!(size_of::<CUVIDPROCPARAMSEXT>(), 256);
        assert_eq!(align_of::<CUVIDPROCPARAMSEXT>(), 8);
    }

    #[test]
    fn video_format_layout() {
        assert_eq!(size_of::<CUVIDEOFORMAT>(), 64);
        assert_eq!(align_of::<CUVIDEOFORMAT>(), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, frame_rate), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, coded_width), 16);
        assert_eq!(offset_of!(CUVIDEOFORMAT, display_area), 24);
        assert_eq!(offset_of!(CUVIDEOFORMAT, chroma_format), 40);
        assert_eq!(offset_of!(CUVIDEOFORMAT, video_signal_description), 56);
        assert_eq!(offset_of!(CUVIDEOFORMAT, seqhdr_data_length), 60);
        assert_eq!(size_of::<CUVIDEOFORMATEX>(), 1088);
        assert_eq!(align_of::<CUVIDEOFORMATEX>(), 4);
    }

    #[test]
    fn parser_params_layout() {
        assert_eq!(size_of::<CUVIDPARSERDISPINFO>(), 24);
        assert_eq!(align_of::<CUVIDPARSERDISPINFO>(), 8);
        assert_eq!(size_of::<CUVIDPARSERPARAMS>(), 136);
        assert_eq!(align_of::<CUVIDPARSERPARAMS>(), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, ulMaxNumDecodeSurfaces), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, uReserved1), 24);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pUserData), 40);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnSequenceCallback), 48);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnDecodePicture), 56);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnDisplayPicture), 64);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnGetOperatingPoint), 72);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnGetSEIMsg), 80);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pvReserved2), 88);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pExtVideoInfo), 128);
    }

    #[test]
    fn source_data_packet_layout() {
        assert_eq!(size_of::<CUVIDSOURCEDATAPACKET>(), 32);
        assert_eq!(align_of::<CUVIDSOURCEDATAPACKET>(), 8);
        assert_eq!(offset_of!(CUVIDSOURCEDATAPACKET, payload_size), 8);
        assert_eq!(offset_of!(CUVIDSOURCEDATAPACKET, payload), 16);
        assert_eq!(offset_of!(CUVIDSOURCEDATAPACKET, timestamp), 24);
    }
}
