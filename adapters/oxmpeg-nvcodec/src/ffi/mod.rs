#![allow(unsafe_code)] // FFI type definitions mirroring the ffnvcodec C headers
//! Hand-written FFI definitions for the NVIDIA CUDA driver and NVDEC APIs.
//!
//! These mirror the MIT-licensed `ffnvcodec` headers shipped with the NVIDIA
//! driver. Only the types and entry points used by the adapter are declared;
//! nothing is linked at build time, symbols are resolved at runtime by
//! `crate::loader` (behind the `nvdec` feature).
//!
//! Layouts describe the LP64 Linux ABI and are checked against constants taken
//! from the C headers by the `layout` tests in each module.

pub mod cuda;
pub mod cuvid;
