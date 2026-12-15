#![allow(unsafe_code)] // FFI type definitions mirroring the ffnvcodec C headers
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
}
