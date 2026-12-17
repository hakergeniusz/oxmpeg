#![allow(unsafe_code)] // dlopen/dlsym and direct driver calls require unsafe
//! Runtime loading of the NVIDIA CUDA driver and NVDEC libraries.
//!
//! `libcuda.so.1` and `libnvcuvid.so.1` are opened lazily with `dlopen` on the
//! first use. Absence of either library (or of a required symbol) is not an
//! error: the probe simply reports no capabilities, so the crate stays usable
//! on machines without an NVIDIA GPU.

use core::ffi::{CStr, c_char, c_int};
use core::ptr;
use std::sync::OnceLock;

use libloading::Library;
use tracing::debug;

use crate::ffi::cuda::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CUcontext, CUdevice, CuCtxCreate, CuCtxDestroy, CuCtxPopCurrent, CuCtxPushCurrent,
    CuCtxSynchronize, CuDeviceGet, CuDeviceGetAttribute, CuDeviceGetCount, CuDeviceGetName,
    CuDriverGetVersion, CuGetErrorName, CuInit, CuMemcpy2D,
};
use crate::ffi::cuvid::{
    CUVIDDECODECAPS, CudaVideoChromaFormat, CuvidCreateDecoder, CuvidCreateVideoParser,
    CuvidCtxLockCreate, CuvidCtxLockDestroy, CuvidDecodePicture, CuvidDestroyDecoder,
    CuvidDestroyVideoParser, CuvidGetDecoderCaps, CuvidMapVideoFrame64, CuvidParseVideoData,
    CuvidUnmapVideoFrame64,
};
use crate::{CodecCaps, NvCodec, NvDecCapabilities};

/// Resolved CUDA driver entry points.
#[allow(dead_code)] // entry points resolved for the M1 decode path; the M0 probe uses only the caps/context symbols
pub(crate) struct CudaApi {
    pub(crate) cu_init: CuInit,
    pub(crate) cu_driver_get_version: Option<CuDriverGetVersion>,
    pub(crate) cu_device_get_count: CuDeviceGetCount,
    pub(crate) cu_device_get: CuDeviceGet,
    pub(crate) cu_device_get_name: Option<CuDeviceGetName>,
    pub(crate) cu_device_get_attribute: Option<CuDeviceGetAttribute>,
    pub(crate) cu_ctx_create: CuCtxCreate,
    pub(crate) cu_ctx_destroy: CuCtxDestroy,
    pub(crate) cu_ctx_push_current: Option<CuCtxPushCurrent>,
    pub(crate) cu_ctx_pop_current: Option<CuCtxPopCurrent>,
    pub(crate) cu_get_error_name: Option<CuGetErrorName>,
    pub(crate) cu_ctx_synchronize: CuCtxSynchronize,
    pub(crate) cu_memcpy2d: CuMemcpy2D,
}

/// Resolved NVDEC entry points.
#[allow(dead_code)] // entry points resolved for the M1 decode path; the M0 probe uses only cuvidGetDecoderCaps
pub(crate) struct CuvidApi {
    pub(crate) cuvid_get_decoder_caps: CuvidGetDecoderCaps,
    pub(crate) cuvid_create_decoder: CuvidCreateDecoder,
    pub(crate) cuvid_destroy_decoder: CuvidDestroyDecoder,
    pub(crate) cuvid_decode_picture: CuvidDecodePicture,
    pub(crate) cuvid_map_video_frame: CuvidMapVideoFrame64,
    pub(crate) cuvid_unmap_video_frame: CuvidUnmapVideoFrame64,
    pub(crate) cuvid_create_video_parser: CuvidCreateVideoParser,
    pub(crate) cuvid_parse_video_data: CuvidParseVideoData,
    pub(crate) cuvid_destroy_video_parser: CuvidDestroyVideoParser,
    pub(crate) cuvid_ctx_lock_create: Option<CuvidCtxLockCreate>,
    pub(crate) cuvid_ctx_lock_destroy: Option<CuvidCtxLockDestroy>,
}

/// Loaded libraries plus their resolved symbols.
///
/// The `Library` handles are kept alive here for the whole process lifetime;
/// the function pointers stored in `cuda`/`cuvid` are only valid while they
/// are loaded.
pub(crate) struct NvLibraries {
    _libcuda: Library,
    _libnvcuvid: Library,
    pub(crate) cuda: CudaApi,
    pub(crate) cuvid: CuvidApi,
}

static LIBRARIES: OnceLock<Option<NvLibraries>> = OnceLock::new();

/// Returns the loaded libraries, or `None` when the NVIDIA stack is absent.
pub(crate) fn libraries() -> Option<&'static NvLibraries> {
    LIBRARIES.get_or_init(load_libraries).as_ref()
}

fn load_libraries() -> Option<NvLibraries> {
    // SAFETY: both handles are stored in `NvLibraries` and stay open for the
    // rest of the process, so every symbol pointer below remains valid. Each
    // requested symbol is given the exact fn-pointer type from `crate::ffi`,
    // which mirrors the ffnvcodec headers, and a failed lookup returns None
    // instead of dereferencing anything.
    unsafe {
        let libcuda = match Library::new("libcuda.so.1") {
            Ok(lib) => lib,
            Err(err) => {
                debug!("libcuda.so.1 not loadable: {err}");
                return None;
            }
        };
        let libnvcuvid = match Library::new("libnvcuvid.so.1") {
            Ok(lib) => lib,
            Err(err) => {
                debug!("libnvcuvid.so.1 not loadable: {err}");
                return None;
            }
        };

        let cu_init: CuInit = *libcuda.get(b"cuInit\0").ok()?;
        let cu_device_get_count: CuDeviceGetCount = *libcuda.get(b"cuDeviceGetCount\0").ok()?;
        let cu_device_get: CuDeviceGet = *libcuda.get(b"cuDeviceGet\0").ok()?;
        let cu_ctx_create: CuCtxCreate = *libcuda.get(b"cuCtxCreate_v2\0").ok()?;
        let cu_ctx_destroy: CuCtxDestroy = *libcuda.get(b"cuCtxDestroy_v2\0").ok()?;
        let cu_ctx_synchronize: CuCtxSynchronize = *libcuda.get(b"cuCtxSynchronize\0").ok()?;
        let cu_memcpy2d: CuMemcpy2D = *libcuda.get(b"cuMemcpy2D_v2\0").ok()?;

        let cuvid_get_decoder_caps: CuvidGetDecoderCaps =
            *libnvcuvid.get(b"cuvidGetDecoderCaps\0").ok()?;
        let cuvid_create_decoder: CuvidCreateDecoder =
            *libnvcuvid.get(b"cuvidCreateDecoder\0").ok()?;
        let cuvid_destroy_decoder: CuvidDestroyDecoder =
            *libnvcuvid.get(b"cuvidDestroyDecoder\0").ok()?;
        let cuvid_decode_picture: CuvidDecodePicture =
            *libnvcuvid.get(b"cuvidDecodePicture\0").ok()?;
        let cuvid_map_video_frame: CuvidMapVideoFrame64 =
            *libnvcuvid.get(b"cuvidMapVideoFrame64\0").ok()?;
        let cuvid_unmap_video_frame: CuvidUnmapVideoFrame64 =
            *libnvcuvid.get(b"cuvidUnmapVideoFrame64\0").ok()?;
        let cuvid_create_video_parser: CuvidCreateVideoParser =
            *libnvcuvid.get(b"cuvidCreateVideoParser\0").ok()?;
        let cuvid_parse_video_data: CuvidParseVideoData =
            *libnvcuvid.get(b"cuvidParseVideoData\0").ok()?;
        let cuvid_destroy_video_parser: CuvidDestroyVideoParser =
            *libnvcuvid.get(b"cuvidDestroyVideoParser\0").ok()?;

        // Optional symbols: newer drivers export them, older ones may not.
        let cu_driver_get_version: Option<CuDriverGetVersion> = libcuda
            .get(b"cuDriverGetVersion\0")
            .ok()
            .map(|symbol| *symbol);
        let cu_device_get_name: Option<CuDeviceGetName> =
            libcuda.get(b"cuDeviceGetName\0").ok().map(|symbol| *symbol);
        let cu_device_get_attribute: Option<CuDeviceGetAttribute> = libcuda
            .get(b"cuDeviceGetAttribute\0")
            .ok()
            .map(|symbol| *symbol);
        let cu_ctx_push_current: Option<CuCtxPushCurrent> = libcuda
            .get(b"cuCtxPushCurrent_v2\0")
            .ok()
            .map(|symbol| *symbol);
        let cu_ctx_pop_current: Option<CuCtxPopCurrent> = libcuda
            .get(b"cuCtxPopCurrent_v2\0")
            .ok()
            .map(|symbol| *symbol);
        let cu_get_error_name: Option<CuGetErrorName> =
            libcuda.get(b"cuGetErrorName\0").ok().map(|symbol| *symbol);
        let cuvid_ctx_lock_create: Option<CuvidCtxLockCreate> = libnvcuvid
            .get(b"cuvidCtxLockCreate\0")
            .ok()
            .map(|symbol| *symbol);
        let cuvid_ctx_lock_destroy: Option<CuvidCtxLockDestroy> = libnvcuvid
            .get(b"cuvidCtxLockDestroy\0")
            .ok()
            .map(|symbol| *symbol);

        Some(NvLibraries {
            _libcuda: libcuda,
            _libnvcuvid: libnvcuvid,
            cuda: CudaApi {
                cu_init,
                cu_driver_get_version,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_name,
                cu_device_get_attribute,
                cu_ctx_create,
                cu_ctx_destroy,
                cu_ctx_push_current,
                cu_ctx_pop_current,
                cu_get_error_name,
                cu_ctx_synchronize,
                cu_memcpy2d,
            },
            cuvid: CuvidApi {
                cuvid_get_decoder_caps,
                cuvid_create_decoder,
                cuvid_destroy_decoder,
                cuvid_decode_picture,
                cuvid_map_video_frame,
                cuvid_unmap_video_frame,
                cuvid_create_video_parser,
                cuvid_parse_video_data,
                cuvid_destroy_video_parser,
                cuvid_ctx_lock_create,
                cuvid_ctx_lock_destroy,
            },
        })
    }
}

/// Queries the capabilities of the first NVIDIA GPU.
///
/// Returns `None` when the NVIDIA libraries, a GPU or a working CUDA context
/// are unavailable.
pub(crate) fn probe() -> Option<NvDecCapabilities> {
    let libraries = libraries()?;
    probe_device(libraries)
}

fn probe_device(libraries: &NvLibraries) -> Option<NvDecCapabilities> {
    let cuda = &libraries.cuda;
    let cuvid = &libraries.cuvid;

    // SAFETY: every call below goes through a symbol resolved with its exact
    // ffnvcodec signature. The device ordinal is bounded by
    // `cuDeviceGetCount`, all out-params point to initialized local storage,
    // and the CUDA context created here is destroyed before returning.
    unsafe {
        if !(cuda.cu_init)(0).is_success() {
            debug!("cuInit failed");
            return None;
        }

        let mut device_count: c_int = 0;
        if !(cuda.cu_device_get_count)(&mut device_count).is_success() || device_count <= 0 {
            debug!("no CUDA device present");
            return None;
        }

        let mut device: CUdevice = 0;
        if !(cuda.cu_device_get)(&mut device, 0).is_success() {
            debug!("cuDeviceGet(0) failed");
            return None;
        }

        let mut name_buf = [0 as c_char; 128];
        let device_name = match cuda.cu_device_get_name {
            Some(get_name) if (get_name)(name_buf.as_mut_ptr(), 128, device).is_success() => {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            }
            _ => String::from("unknown"),
        };

        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        if let Some(get_attribute) = cuda.cu_device_get_attribute {
            let _ = (get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            );
            let _ = (get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            );
        }

        let driver_version = cuda.cu_driver_get_version.and_then(|get_version| {
            let mut version: c_int = 0;
            (get_version)(&mut version).is_success().then_some(version)
        });

        let mut context: CUcontext = ptr::null_mut();
        if !(cuda.cu_ctx_create)(&mut context, 0, device).is_success() {
            debug!("cuCtxCreate failed");
            return None;
        }

        let codecs = query_codecs(cuvid);
        let _ = (cuda.cu_ctx_destroy)(context);

        Some(NvDecCapabilities {
            device_name,
            compute_capability: (major, minor),
            cuda_driver_version: driver_version,
            codecs,
        })
    }
}

fn query_codecs(cuvid: &CuvidApi) -> Vec<CodecCaps> {
    NvCodec::ALL
        .into_iter()
        .map(|codec| query_codec(cuvid, codec))
        .collect()
}

fn query_codec(cuvid: &CuvidApi, codec: NvCodec) -> CodecCaps {
    let mut caps = CodecCaps::unsupported(codec);
    let mut base: Option<CUVIDDECODECAPS> = None;

    // 4:2:0 8-bit is queried first so `base` holds the common case.
    let chromas = [
        CudaVideoChromaFormat::YUV420,
        CudaVideoChromaFormat::YUV422,
        CudaVideoChromaFormat::YUV444,
        CudaVideoChromaFormat::MONOCHROME,
    ];
    for chroma in chromas {
        for bit_depth_minus8 in [0u32, 2, 4] {
            let mut query =
                CUVIDDECODECAPS::new(codec.cuda_video_codec(), chroma, bit_depth_minus8);
            // SAFETY: `query` is a valid, fully initialized CUVIDDECODECAPS
            // owned by this frame, and the function pointer was resolved from
            // libnvcuvid with exactly this signature.
            let result = unsafe { (cuvid.cuvid_get_decoder_caps)(&mut query) };
            if !result.is_success() || query.bIsSupported == 0 {
                continue;
            }

            caps.supported = true;
            caps.chroma_mask |= 1 << chroma.0;
            caps.bit_depth_mask |= 1 << bit_depth_minus8;
            caps.max_width = caps.max_width.max(query.nMaxWidth);
            caps.max_height = caps.max_height.max(query.nMaxHeight);
            caps.max_mb_count = caps.max_mb_count.max(query.nMaxMBCount);
            caps.min_width = caps.min_width.min(query.nMinWidth);
            caps.min_height = caps.min_height.min(query.nMinHeight);
            base.get_or_insert(query);
        }
    }

    if let Some(base) = base {
        caps.output_format_mask = base.nOutputFormatMask;
        caps.num_nvdecs = base.nNumNVDECs;
    } else {
        caps.min_width = 0;
        caps.min_height = 0;
    }

    caps
}
