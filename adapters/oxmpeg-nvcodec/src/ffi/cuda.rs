#![allow(unsafe_code)] // FFI type definitions mirroring the ffnvcodec C headers
#![allow(non_snake_case)] // field names mirror the C headers verbatim
#![allow(non_camel_case_types)] // type names mirror the C headers verbatim
//! Minimal CUDA driver API surface needed by the NVDEC adapter.
//!
//! Hand-written from `ffnvcodec/dynlink_cuda.h` (MIT). The proprietary
//! `libcuda.so.1` is loaded at runtime, never linked.

use core::ffi::{c_char, c_int, c_uint, c_void};

/// `CUresult` from `dynlink_cuda.h` (`enum cudaError_enum`, an `int`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CUresult(pub c_int);

impl CUresult {
    /// `CUDA_SUCCESS`.
    pub const SUCCESS: Self = Self(0);

    /// Returns `true` when the driver call succeeded.
    pub fn is_success(self) -> bool {
        self == Self::SUCCESS
    }
}

/// `CUdevice` (`int`).
pub type CUdevice = c_int;

/// `CUdeviceptr`: `unsigned long long` on 64-bit, `unsigned int` on 32-bit.
#[cfg(target_pointer_width = "64")]
pub type CUdeviceptr = u64;
/// `CUdeviceptr`: `unsigned long long` on 64-bit, `unsigned int` on 32-bit.
#[cfg(target_pointer_width = "32")]
pub type CUdeviceptr = u32;

/// Opaque `CUcontext` handle.
pub type CUcontext = *mut c_void;
/// Opaque `CUstream` handle.
pub type CUstream = *mut c_void;
/// Opaque `CUarray` handle.
pub type CUarray = *mut c_void;
/// Opaque `CUvideoctxlock` handle.
pub type CUvideoctxlock = *mut c_void;

/// `CUmemorytype` from `dynlink_cuda.h`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUmemorytype(pub c_int);

impl CUmemorytype {
    pub const HOST: Self = Self(0x01);
    pub const DEVICE: Self = Self(0x02);
    pub const ARRAY: Self = Self(0x03);
    pub const UNIFIED: Self = Self(0x04);
}

/// `CUDA_MEMCPY2D` from `dynlink_cuda.h`, used by `cuMemcpy2D_v2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUDA_MEMCPY2D {
    pub srcXInBytes: usize,
    pub srcY: usize,
    pub srcMemoryType: CUmemorytype,
    pub srcHost: *const c_void,
    pub srcDevice: CUdeviceptr,
    pub srcArray: CUarray,
    pub srcPitch: usize,
    pub dstXInBytes: usize,
    pub dstY: usize,
    pub dstMemoryType: CUmemorytype,
    pub dstHost: *mut c_void,
    pub dstDevice: CUdeviceptr,
    pub dstArray: CUarray,
    pub dstPitch: usize,
    pub WidthInBytes: usize,
    pub Height: usize,
}

impl Default for CUDA_MEMCPY2D {
    fn default() -> Self {
        Self {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: CUmemorytype::HOST,
            srcHost: core::ptr::null(),
            srcDevice: 0,
            srcArray: core::ptr::null_mut(),
            srcPitch: 0,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: CUmemorytype::HOST,
            dstHost: core::ptr::null_mut(),
            dstDevice: 0,
            dstArray: core::ptr::null_mut(),
            dstPitch: 0,
            WidthInBytes: 0,
            Height: 0,
        }
    }
}

// Values of `CUdevice_attribute` used by the probe.
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`.
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`.
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// `cuInit`.
pub type CuInit = unsafe extern "C" fn(flags: c_uint) -> CUresult;
/// `cuDriverGetVersion`.
pub type CuDriverGetVersion = unsafe extern "C" fn(version: *mut c_int) -> CUresult;
/// `cuDeviceGetCount`.
pub type CuDeviceGetCount = unsafe extern "C" fn(count: *mut c_int) -> CUresult;
/// `cuDeviceGet`.
pub type CuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
/// `cuDeviceGetName`.
pub type CuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
/// `cuDeviceGetAttribute`.
pub type CuDeviceGetAttribute =
    unsafe extern "C" fn(value: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
/// `cuCtxCreate_v2`.
pub type CuCtxCreate =
    unsafe extern "C" fn(ctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
/// `cuCtxDestroy_v2`.
pub type CuCtxDestroy = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
/// `cuCtxPushCurrent_v2`.
pub type CuCtxPushCurrent = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
/// `cuCtxPopCurrent_v2`.
pub type CuCtxPopCurrent = unsafe extern "C" fn(ctx: *mut CUcontext) -> CUresult;
/// `cuGetErrorName`.
pub type CuGetErrorName =
    unsafe extern "C" fn(error: CUresult, name: *mut *const c_char) -> CUresult;
/// `cuCtxSynchronize`.
pub type CuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
/// `cuMemcpy2D_v2`.
pub type CuMemcpy2D = unsafe extern "C" fn(copy: *const CUDA_MEMCPY2D) -> CUresult;

#[cfg(test)]
mod layout {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn scalar_layout_matches_header() {
        // enum cudaError_enum is an int-sized C enum.
        assert_eq!(size_of::<CUresult>(), 4);
        assert_eq!(align_of::<CUresult>(), 4);
        // CUdeviceptr is pointer-sized on both branches of the header.
        assert_eq!(size_of::<CUdeviceptr>(), size_of::<usize>());
        // CUcontext/CUstream/CUarray are object pointers.
        assert_eq!(size_of::<CUcontext>(), size_of::<usize>());
        assert_eq!(size_of::<CUstream>(), size_of::<usize>());
    }

    #[test]
    fn success_constant() {
        assert!(CUresult::SUCCESS.is_success());
        assert!(!CUresult(1).is_success());
    }

    #[test]
    fn device_attribute_values() {
        assert_eq!(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 75);
        assert_eq!(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 76);
    }

    #[test]
    fn memcpy2d_layout() {
        // Values from sizeof/offsetof against dynlink_cuda.h on x86_64 Linux.
        assert_eq!(size_of::<CUDA_MEMCPY2D>(), 128);
        assert_eq!(align_of::<CUDA_MEMCPY2D>(), 8);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcXInBytes), 0);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcY), 8);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcMemoryType), 16);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcHost), 24);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcDevice), 32);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcArray), 40);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, srcPitch), 48);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstXInBytes), 56);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstY), 64);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstMemoryType), 72);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstHost), 80);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstDevice), 88);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstArray), 96);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, dstPitch), 104);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, WidthInBytes), 112);
        assert_eq!(core::mem::offset_of!(CUDA_MEMCPY2D, Height), 120);
        assert_eq!(CUmemorytype::HOST.0, 1);
        assert_eq!(CUmemorytype::DEVICE.0, 2);
        assert_eq!(CUmemorytype::ARRAY.0, 3);
    }
}
