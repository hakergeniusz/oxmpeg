//! Errors returned by the JPEG XL header parser.
//!
//! The variants mirror the failure classes of FFmpeg's
//! ff_jpegxl_parse_codestream_header / ff_jpegxl_collect_codestream_header
//! (AVERROR_INVALIDDATA and AVERROR_BUFFER_TOO_SMALL), split so callers can
//! tell a truncated probe buffer apart from garbage input.

use std::fmt;

/// Error type for JPEG XL parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JxlError {
    /// The input ended before the field being read was complete
    /// (FFmpeg AVERROR_BUFFER_TOO_SMALL).
    Truncated,
    /// Bytes were present but violated the JPEG XL / ISOBMFF rules checked by
    /// this parser (FFmpeg AVERROR_INVALIDDATA). The message names the field.
    InvalidData(&'static str),
    /// A structurally valid prefix that this milestone does not handle yet,
    /// e.g. a frame header hidden behind an entropy-coded ICC profile.
    Unsupported(&'static str),
}

impl fmt::Display for JxlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JxlError::Truncated => write!(f, "JPEG XL input truncated"),
            JxlError::InvalidData(msg) => write!(f, "invalid JPEG XL data: {msg}"),
            JxlError::Unsupported(msg) => write!(f, "unsupported JPEG XL data: {msg}"),
        }
    }
}

impl std::error::Error for JxlError {}

impl From<JxlError> for oxmpeg_core::error::Error {
    fn from(err: JxlError) -> Self {
        match err {
            JxlError::Truncated => oxmpeg_core::error::Error::Eof,
            JxlError::InvalidData(_) | JxlError::Unsupported(_) => {
                oxmpeg_core::error::Error::InvalidData
            }
        }
    }
}

/// Result alias for JPEG XL parsing.
pub type Result<T> = std::result::Result<T, JxlError>;
