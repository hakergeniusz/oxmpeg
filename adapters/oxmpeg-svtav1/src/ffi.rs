//! FFI definitions for the system SVT-AV1 encoder library (4.3.0).
//!
//! Layouts were measured against `/usr/include/svt-av1/` on this machine
//! (see the `offsets` probe in the M1 investigation):
//! `EbSvtAv1EncConfiguration` is 664 bytes, `EbBufferHeaderType` 144,
//! `EbSvtIOFormat` 40 and `EbComponentType` 24. The configuration struct
//! has ~120 fields; we mirror it as an opaque, 8-byte aligned byte array
//! plus named offsets for the fields this adapter writes, instead of
//! hand-typing every field and risking padding drift. The library fills
//! in defaults via `svt_av1_enc_init_handle`; we only override fields,
//! exactly like FFmpeg's `libsvtav1` wrapper does.

use std::ffi::{c_char, c_void};
use std::ptr;

use libloading::Library;
use oxmpeg_core::error::{Error, Result};

/// `EbErrorType` is a C enum (32-bit). Error values use the high bit.
pub type EbErrorType = u32;
pub const EB_ERROR_NONE: EbErrorType = 0;
pub const EB_ERROR_BAD_PARAMETER: EbErrorType = 0x8000_1005;
pub const EB_NO_ERROR_EMPTY_QUEUE: EbErrorType = 0x8000_2033;
pub const EB_NO_ERROR_FRAME_SKIPPED: EbErrorType = 0x8000_2035;

/// `EB_BUFFERFLAG_EOS` from `EbSvtAv1Enc.h`.
pub const EB_BUFFERFLAG_EOS: u32 = 0x0000_0001;

/// `EbAv1PictureType` values used by this adapter.
pub const EB_AV1_KEY_PICTURE: u32 = 3;
pub const EB_AV1_NON_REF_PICTURE: u32 = 4;
pub const EB_AV1_INVALID_PICTURE: u32 = 0xFF;

/// `EB_YUV420` from `EbSvtAv1Formats.h` (`EbColorFormat`).
pub const EB_YUV420: u32 = 1;

/// `EbComponentType` (`EbSvtAv1.h`): size, private and application pointers.
// ABI mirror of the C struct: fields are written for the library and
// only some are read back, hence dead_code is expected here.
#[allow(dead_code)]
#[repr(C)]
pub struct EbComponentType {
    pub size: u32,
    pub p_component_private: *mut c_void,
    pub p_application_private: *mut c_void,
}

/// `EbSvtIOFormat` (`EbSvtAv1.h`): plane pointers and strides.
/// Note the field order: `cr_stride` precedes `cb_stride`.
// ABI mirror of the C struct: fields are written for the library and
// only some are read back, hence dead_code is expected here.
#[allow(dead_code)]
#[repr(C)]
pub struct EbSvtIOFormat {
    pub luma: *mut u8,
    pub cb: *mut u8,
    pub cr: *mut u8,
    pub y_stride: u32,
    pub cr_stride: u32,
    pub cb_stride: u32,
}

/// `EbBufferHeaderType` (`EbSvtAv1.h`).
// ABI mirror of the C struct: fields are written for the library and
// only some are read back, hence dead_code is expected here.
#[allow(dead_code)]
#[repr(C)]
pub struct EbBufferHeaderType {
    pub size: u32,
    pub p_buffer: *mut u8,
    pub n_filled_len: u32,
    pub n_alloc_len: u32,
    pub p_app_private: *mut c_void,
    pub wrapper_ptr: *mut c_void,
    pub n_tick_count: u32,
    pub dts: i64,
    pub pts: i64,
    pub temporal_layer_index: u8,
    pub qp: u32,
    pub avg_qp: u32,
    pub pic_type: u32,
    pub luma_sse: u64,
    pub cr_sse: u64,
    pub cb_sse: u64,
    pub flags: u32,
    pub luma_ssim: f64,
    pub cr_ssim: f64,
    pub cb_ssim: f64,
    pub metadata: *mut c_void,
}

const _: () = {
    assert!(std::mem::size_of::<EbComponentType>() == 24);
    assert!(std::mem::offset_of!(EbComponentType, p_component_private) == 8);
    assert!(std::mem::size_of::<EbSvtIOFormat>() == 40);
    assert!(std::mem::offset_of!(EbSvtIOFormat, luma) == 0);
    assert!(std::mem::offset_of!(EbSvtIOFormat, cb) == 8);
    assert!(std::mem::offset_of!(EbSvtIOFormat, cr) == 16);
    assert!(std::mem::offset_of!(EbSvtIOFormat, y_stride) == 24);
    assert!(std::mem::offset_of!(EbSvtIOFormat, cr_stride) == 28);
    assert!(std::mem::offset_of!(EbSvtIOFormat, cb_stride) == 32);
    assert!(std::mem::size_of::<EbBufferHeaderType>() == 144);
    assert!(std::mem::offset_of!(EbBufferHeaderType, p_buffer) == 8);
    assert!(std::mem::offset_of!(EbBufferHeaderType, n_filled_len) == 16);
    assert!(std::mem::offset_of!(EbBufferHeaderType, n_alloc_len) == 20);
    assert!(std::mem::offset_of!(EbBufferHeaderType, n_tick_count) == 40);
    assert!(std::mem::offset_of!(EbBufferHeaderType, dts) == 48);
    assert!(std::mem::offset_of!(EbBufferHeaderType, pts) == 56);
    assert!(std::mem::offset_of!(EbBufferHeaderType, temporal_layer_index) == 64);
    assert!(std::mem::offset_of!(EbBufferHeaderType, qp) == 68);
    assert!(std::mem::offset_of!(EbBufferHeaderType, pic_type) == 76);
    assert!(std::mem::offset_of!(EbBufferHeaderType, flags) == 104);
    assert!(std::mem::offset_of!(EbBufferHeaderType, metadata) == 136);
};

/// Offsets of the `EbSvtAv1EncConfiguration` fields this adapter writes.
/// Measured with a C `offsetof` dump against SVT-AV1 4.3.0 headers.
pub mod cfg_offset {
    pub const ENC_MODE: usize = 0;
    pub const SOURCE_WIDTH: usize = 20;
    pub const SOURCE_HEIGHT: usize = 24;
    pub const FRAME_RATE_NUMERATOR: usize = 36;
    pub const FRAME_RATE_DENOMINATOR: usize = 40;
    pub const ENCODER_BIT_DEPTH: usize = 44;
    pub const ENCODER_COLOR_FORMAT: usize = 48;
    pub const RATE_CONTROL_MODE: usize = 112;
    pub const QP: usize = 116;
    pub const TARGET_BIT_RATE: usize = 124;
    pub const AQ_MODE: usize = 332;
    pub const FORCE_KEY_FRAMES: usize = 373;
}

/// Opaque mirror of `EbSvtAv1EncConfiguration` (664 bytes in SVT-AV1 4.3.0).
#[repr(C, align(8))]
pub struct EbSvtAv1EncConfiguration {
    bytes: [u8; 664],
}

const _: () = assert!(std::mem::size_of::<EbSvtAv1EncConfiguration>() == 664);

impl EbSvtAv1EncConfiguration {
    /// A zeroed configuration. `svt_av1_enc_init_handle` overwrites it
    /// with the library defaults.
    pub fn zeroed() -> Self {
        Self { bytes: [0; 664] }
    }

    pub fn set_u8(&mut self, offset: usize, value: u8) {
        self.bytes[offset] = value;
    }

    pub fn set_i8(&mut self, offset: usize, value: i8) {
        self.bytes[offset] = value as u8;
    }

    pub fn set_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
}

impl Default for EbSvtAv1EncConfiguration {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl Default for EbBufferHeaderType {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for every field here
        // (null pointers, zero scalars and floats).
        unsafe { std::mem::zeroed() }
    }
}

impl Default for EbSvtIOFormat {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for every field here.
        unsafe { std::mem::zeroed() }
    }
}

type GetVersionFn = unsafe extern "C" fn() -> *const c_char;
type InitHandleFn =
    unsafe extern "C" fn(*mut *mut EbComponentType, *mut EbSvtAv1EncConfiguration) -> EbErrorType;
type SetParameterFn =
    unsafe extern "C" fn(*mut EbComponentType, *mut EbSvtAv1EncConfiguration) -> EbErrorType;
type ComponentFn = unsafe extern "C" fn(*mut EbComponentType) -> EbErrorType;
type StreamHeaderFn =
    unsafe extern "C" fn(*mut EbComponentType, *mut *mut EbBufferHeaderType) -> EbErrorType;
type StreamHeaderReleaseFn = unsafe extern "C" fn(*mut EbBufferHeaderType) -> EbErrorType;
type SendPictureFn =
    unsafe extern "C" fn(*mut EbComponentType, *mut EbBufferHeaderType) -> EbErrorType;
type GetPacketFn =
    unsafe extern "C" fn(*mut EbComponentType, *mut *mut EbBufferHeaderType, u8) -> EbErrorType;
type ReleaseOutBufferFn = unsafe extern "C" fn(*mut *mut EbBufferHeaderType);

/// Dynamically loaded SVT-AV1 encoder library.
///
/// The function pointers are copied out of `libloading::Symbol`s; they
/// stay valid as long as `library` is alive, which is guaranteed by the
/// field order in the owning encoder (it deinitializes the SVT handle in
/// its `Drop` impl, before any field is dropped).
pub struct SvtLib {
    // Held only to keep the dlopen handle (and thus every resolved
    // function pointer) valid for the lifetime of this struct.
    _library: Library,
    pub get_version: GetVersionFn,
    pub init_handle: InitHandleFn,
    pub set_parameter: SetParameterFn,
    pub init: ComponentFn,
    pub stream_header: StreamHeaderFn,
    pub stream_header_release: StreamHeaderReleaseFn,
    pub send_picture: SendPictureFn,
    pub get_packet: GetPacketFn,
    pub release_out_buffer: ReleaseOutBufferFn,
    pub deinit: ComponentFn,
    pub deinit_handle: ComponentFn,
}

impl SvtLib {
    /// Load the system SVT-AV1 encoder library
    /// (`libSvtAv1Enc.so.4`, falling back to `libSvtAv1Enc.so`) and resolve
    /// all entry points. Fails with [`Error::Other`] when the library or a
    /// symbol is absent; never panics.
    pub fn load() -> Result<Self> {
        Self::load_from(&["libSvtAv1Enc.so.4", "libSvtAv1Enc.so"])
    }

    pub fn load_from(names: &[&str]) -> Result<Self> {
        let mut last_err = None;
        for name in names {
            // SAFETY: dlopen of a fixed system library name; the caller
            // controls `names` and loading libSvtAv1Enc (a plain encoder
            // library with no unsound constructors) is the documented
            // use of this API.
            match unsafe { Library::new(name) } {
                Ok(library) => return Self::resolve(library, name),
                Err(e) => last_err = Some(e),
            }
        }
        Err(Error::Other(format!(
            "SVT-AV1 encoder library not found (tried {names:?}): {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        )))
    }

    fn resolve(library: Library, loaded_name: &str) -> Result<Self> {
        // SAFETY: `get` only reads the symbol table of the loaded library.
        // Copying the function pointer out is sound because this struct
        // owns the `Library` handle for its whole lifetime. A signature
        // mismatch cannot be detected at runtime; the signatures here are
        // taken from the SVT-AV1 4.3.0 headers and are ABI-stable.
        macro_rules! sym {
            ($name:literal, $ty:ty) => {
                match unsafe { library.get::<$ty>($name.as_bytes()) } {
                    Ok(s) => *s,
                    Err(e) => {
                        return Err(Error::Other(format!(
                            "SVT-AV1 library {loaded_name} is missing symbol {}: {e}",
                            $name
                        )))
                    }
                }
            };
        }
        Ok(Self {
            get_version: sym!("svt_av1_get_version", GetVersionFn),
            init_handle: sym!("svt_av1_enc_init_handle", InitHandleFn),
            set_parameter: sym!("svt_av1_enc_set_parameter", SetParameterFn),
            init: sym!("svt_av1_enc_init", ComponentFn),
            stream_header: sym!("svt_av1_enc_stream_header", StreamHeaderFn),
            stream_header_release: sym!("svt_av1_enc_stream_header_release", StreamHeaderReleaseFn),
            send_picture: sym!("svt_av1_enc_send_picture", SendPictureFn),
            get_packet: sym!("svt_av1_enc_get_packet", GetPacketFn),
            release_out_buffer: sym!("svt_av1_enc_release_out_buffer", ReleaseOutBufferFn),
            deinit: sym!("svt_av1_enc_deinit", ComponentFn),
            deinit_handle: sym!("svt_av1_enc_deinit_handle", ComponentFn),
            _library: library,
        })
    }

    /// Version string reported by the library (e.g. `v4.3.0`), if readable.
    pub fn version_string(&self) -> Option<String> {
        // SAFETY: `svt_av1_get_version` returns a pointer to a static,
        // NUL-terminated string for the lifetime of the library.
        let ptr = unsafe { (self.get_version)() };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: see above; the string is NUL terminated.
        let cstr = unsafe { std::ffi::CStr::from_ptr(ptr) };
        Some(cstr.to_string_lossy().into_owned())
    }
}

/// Null handle constant for `EbComponentType*`.
pub fn null_component() -> *mut EbComponentType {
    ptr::null_mut()
}
