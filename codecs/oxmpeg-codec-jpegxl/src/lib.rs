//! JPEG XL header parser for oxmpeg - milestone M1 slice.
//!
//! Pure-Rust, no FFI. This crate currently parses only what precedes any
//! entropy-coded data:
//!
//! - bare codestreams (FF 0A signature) and ISOBMFF containers
//!   (signature box, ftyp, jxlc, indexed jxlp, largesize and size-0 boxes),
//! - the image header: size (xsize/ysize), orientation, intrinsic and
//!   preview sizes, animation header, bit depth, extra channels incl.
//!   alpha, colour encoding bundle (colour space / white point / primaries
//!   / transfer characteristics, with the ICC-profile flag recorded),
//! - the first frame header prefix: type, encoding (VarDCT vs modular),
//!   flags, upsampling, group size shift, pass count, crop rectangle,
//!   blend modes, duration, last-frame flag and frame name.
//!
//! It deliberately stops at the first entropy-coded byte: an entropy-coded
//! ICC profile after the image header (then frame is reported as None), the
//! permuted TOC, and all group/frame payloads are milestone M2 work (ANS
//! entropy decoding). See SPEC.md next to this crate's manifest for the
//! full milestone plan; no pixel decoding is implemented yet and no
//! Decoder is registered with the oxmpeg registry.

#![forbid(unsafe_code)]

pub mod bitstream;
pub mod container;
pub mod error;
pub mod frame;
pub mod header;

#[cfg(test)]
pub(crate) mod fixtures;

pub use container::{BoxInfo, CollectedCodestream, collect_codestream, is_jpegxl};
pub use error::{JxlError, Result};
pub use frame::{Crop, FrameEncoding, FrameHeaderPrefix, FrameType};
pub use header::{
    AnimationInfo, ColorSpace, ExtraChannelInfo, ExtraChannelType, ImageMetadata, Primaries,
    TransferCharacteristic, WhitePoint, parse_codestream_header,
};

use bitstream::BitReader;

/// How the input was framed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// Bare codestream starting with FF 0A.
    BareCodestream,
    /// ISOBMFF container (JXL signature box).
    IsobmffContainer,
}

/// Result of parsing a complete JPEG XL input (bare or container).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFile {
    /// Bare codestream or ISOBMFF container.
    pub kind: InputKind,
    /// Image header metadata.
    pub metadata: ImageMetadata,
    /// First frame header prefix, when it can be reached without entropy
    /// decoding (i.e. the image header carries no ICC profile).
    pub frame: Option<FrameHeaderPrefix>,
    /// Top-level boxes for container inputs; empty for bare codestreams.
    pub boxes: Vec<BoxInfo>,
    /// Length of the assembled codestream in bytes (the input length for
    /// bare codestreams).
    pub codestream_len: usize,
    /// Bits consumed by the image header (FFmpeg header_skip equivalent).
    pub header_bits: u64,
}

fn parse_with_frame(codestream: &[u8], kind: InputKind, boxes: Vec<BoxInfo>) -> Result<ParsedFile> {
    let mut br = BitReader::new(codestream);
    let metadata = header::parse_image_header(&mut br)?;
    let header_bits = br.bit_pos();

    let frame = if metadata.have_icc_profile {
        // The ICC profile between the image header and the first frame is
        // entropy-coded (ANS). Skipping it is M2 work; report no frame
        // rather than guessing a bit position.
        None
    } else {
        Some(frame::parse_frame_header_prefix(&mut br, &metadata)?)
    };

    Ok(ParsedFile {
        kind,
        metadata,
        frame,
        boxes,
        codestream_len: codestream.len(),
        header_bits,
    })
}

/// Parse a complete JPEG XL input: a bare codestream or an ISOBMFF
/// container. Garbage and truncated inputs are rejected with an error;
/// this function never panics on arbitrary bytes.
pub fn parse_input(input: &[u8]) -> Result<ParsedFile> {
    if input.len() >= 2 && input[..2] == header::CODESTREAM_SIGNATURE {
        return parse_with_frame(input, InputKind::BareCodestream, Vec::new());
    }
    if input.len() >= container::CONTAINER_SIGNATURE.len()
        && input[..container::CONTAINER_SIGNATURE.len()] == container::CONTAINER_SIGNATURE
    {
        let collected = collect_codestream(input)?;
        return parse_with_frame(
            &collected.codestream,
            InputKind::IsobmffContainer,
            collected.boxes,
        );
    }
    Err(JxlError::InvalidData(
        "not a JPEG XL codestream or container",
    ))
}

/// Parse only the ISOBMFF container structure, without the codestream
/// header. Equivalent to the first half of FFmpeg's jpegxl parser.
pub fn parse_container(input: &[u8]) -> Result<CollectedCodestream> {
    collect_codestream(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    #[test]
    fn gray_lossless_modular_header_and_frame() {
        let parsed = parse_input(GRAY_LOSSLESS_MODULAR).unwrap();
        assert_eq!(parsed.kind, InputKind::BareCodestream);
        assert_eq!((parsed.metadata.width, parsed.metadata.height), (32, 24));
        assert_eq!(
            (parsed.metadata.coded_width, parsed.metadata.coded_height),
            (32, 24)
        );
        assert_eq!(parsed.metadata.color_space, ColorSpace::Gray);
        assert!(!parsed.metadata.have_alpha);
        let frame = parsed.frame.expect("frame prefix without ICC");
        assert_eq!(frame.encoding, FrameEncoding::Modular);
        assert_eq!(frame.effective_width, 32);
        assert_eq!(frame.effective_height, 24);
        assert!(frame.is_last);
    }

    #[test]
    fn gray_lossy_vardct_header_and_frame() {
        let parsed = parse_input(GRAY_LOSSY_VARDCT).unwrap();
        assert_eq!((parsed.metadata.width, parsed.metadata.height), (32, 24));
        assert_eq!(parsed.metadata.color_space, ColorSpace::Gray);
        let frame = parsed.frame.expect("frame prefix without ICC");
        assert_eq!(frame.encoding, FrameEncoding::VarDct);
    }

    #[test]
    fn rgb_container_header_and_boxes() {
        let parsed = parse_input(RGB16_CONTAINER_LOSSLESS).unwrap();
        assert_eq!(parsed.kind, InputKind::IsobmffContainer);
        assert_eq!((parsed.metadata.width, parsed.metadata.height), (16, 16));
        let types: Vec<String> = parsed.boxes.iter().map(|b| b.type_str()).collect();
        assert_eq!(types, ["JXL ", "ftyp", "jxlc"]);
        assert!(parsed.codestream_len > 0);
        let frame = parsed.frame.expect("frame prefix without ICC");
        assert_eq!(frame.encoding, FrameEncoding::Modular);
    }

    #[test]
    fn rgba_header_reports_alpha() {
        let (meta, _bits) = parse_codestream_header(RGBA_LOSSLESS_HEAD).unwrap();
        assert_eq!((meta.width, meta.height), (64, 48));
        assert!(meta.have_alpha, "RGBA sample must declare an alpha channel");
        assert_eq!(meta.num_extra_channels(), 1);
    }

    #[test]
    fn rgb_lossless_and_lossy_modes_differ_in_frame_header() {
        let (_meta, _bits) = parse_codestream_header(RGB_LOSSLESS_HEAD).unwrap();
        let lossless = parse_input(RGB_LOSSLESS_HEAD).unwrap();
        assert_eq!(
            lossless.frame.expect("frame prefix").encoding,
            FrameEncoding::Modular
        );
        let lossy = parse_input(RGB_LOSSY_HEAD).unwrap();
        assert_eq!(
            lossy.frame.expect("frame prefix").encoding,
            FrameEncoding::VarDct
        );
        assert_eq!((lossy.metadata.width, lossy.metadata.height), (64, 48));
    }

    #[test]
    fn garbage_is_rejected_cleanly() {
        for junk in [
            &b""[..],
            b"\x00",
            b"\xff",
            b"\xff\x0b" as &[u8],
            b"not a jpeg xl file at all",
            b"\x00\x00\x00\x0cjxlc" as &[u8],
        ] {
            assert!(parse_input(junk).is_err(), "junk {junk:?} must be rejected");
        }
    }

    #[test]
    fn every_truncation_is_rejected_or_parsed_without_panic() {
        for fixture in [
            GRAY_LOSSLESS_MODULAR,
            GRAY_LOSSY_VARDCT,
            RGB16_CONTAINER_LOSSLESS,
            RGB_LOSSLESS_HEAD,
            RGB_LOSSY_HEAD,
            RGBA_LOSSLESS_HEAD,
        ] {
            for end in 0..fixture.len() {
                // Must not panic; Ok is acceptable only for prefixes that
                // still contain a complete header plus frame prefix.
                let _ = parse_input(&fixture[..end]);
                let _ = parse_codestream_header(&fixture[..end]);
            }
        }
    }

    #[test]
    fn byte_mutations_never_panic() {
        // Deterministic single- and multi-byte mutation sweep over the
        // embedded fixtures: flip, zero, and XOR every byte, plus a simple
        // LCG-driven multi-byte fuzz. The parser may accept or reject, but
        // it must never panic (index out of bounds, overflow in debug, ...).
        let mut checked: u64 = 0;
        for fixture in [
            GRAY_LOSSLESS_MODULAR,
            GRAY_LOSSY_VARDCT,
            RGB16_CONTAINER_LOSSLESS,
            RGB_LOSSLESS_HEAD,
            RGB_LOSSY_HEAD,
            RGBA_LOSSLESS_HEAD,
        ] {
            for pos in 0..fixture.len() {
                for replacement in [
                    0x00u8,
                    0xff,
                    fixture[pos].wrapping_add(1),
                    fixture[pos] ^ 0x5a,
                ] {
                    let mut mutated = fixture.to_vec();
                    mutated[pos] = replacement;
                    let _ = parse_input(&mutated);
                    checked += 1;
                }
            }
            // LCG multi-byte fuzz, 400 rounds per fixture.
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (fixture.len() as u64);
            for _ in 0..400 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut mutated = fixture.to_vec();
                let flips = 1 + ((state >> 33) % 8) as usize;
                for _ in 0..flips {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let pos = ((state >> 33) as usize) % mutated.len();
                    let val = (state >> 17) as u8;
                    mutated[pos] = val;
                }
                let _ = parse_input(&mutated);
                let _ = parse_codestream_header(&mutated);
                checked += 1;
            }
        }
        assert!(checked > 1000, "mutation sweep must actually run");
    }

    #[test]
    fn container_signature_box_is_required() {
        let mut bad = RGB16_CONTAINER_LOSSLESS.to_vec();
        bad[11] = 0x0b; // corrupt the last signature byte
        assert!(parse_input(&bad).is_err());
    }

    /// Cross-check against the full cjxl-generated sample set when the
    /// parent environment provides it (JXL_M0_SAMPLES_DIR). Skipped (not
    /// failed) when unset, so the committed test suite stays hermetic.
    #[test]
    fn external_cjxl_samples_if_provided() {
        let Ok(dir) = std::env::var("JXL_M0_SAMPLES_DIR") else {
            eprintln!("JXL_M0_SAMPLES_DIR unset; skipping external sample check");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let cases: &[(&str, u32, u32, bool, Option<FrameEncoding>)] = &[
            (
                "rgb-lossless-modular.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::Modular),
            ),
            (
                "rgb-lossy-vardct.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::VarDct),
            ),
            (
                "rgb-lossy-vardct-container.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::VarDct),
            ),
            (
                "rgb-lossless-modular-container.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::Modular),
            ),
            (
                "gray-lossless-modular.jxl",
                32,
                24,
                false,
                Some(FrameEncoding::Modular),
            ),
            (
                "gray-lossy-vardct.jxl",
                32,
                24,
                false,
                Some(FrameEncoding::VarDct),
            ),
            (
                "rgba-lossless-modular.jxl",
                64,
                48,
                true,
                Some(FrameEncoding::Modular),
            ),
            (
                "rgba-lossy-vardct.jxl",
                64,
                48,
                true,
                Some(FrameEncoding::VarDct),
            ),
            (
                "rgb16-lossless-modular.jxl",
                16,
                16,
                false,
                Some(FrameEncoding::Modular),
            ),
            (
                "rgb-lossless-modular-jxlp-synthetic.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::Modular),
            ),
            (
                "rgb-lossless-modular-largesize-synthetic.jxl",
                64,
                48,
                false,
                Some(FrameEncoding::Modular),
            ),
        ];
        for &(name, w, h, alpha, encoding) in cases {
            let data = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let parsed = parse_input(&data).unwrap_or_else(|e| panic!("parse {name}: {e}"));
            assert_eq!(
                (parsed.metadata.width, parsed.metadata.height),
                (w, h),
                "{name} size"
            );
            assert_eq!(parsed.metadata.have_alpha, alpha, "{name} alpha");
            if let Some(enc) = encoding {
                assert_eq!(
                    parsed.frame.expect("frame").encoding,
                    enc,
                    "{name} encoding"
                );
            }
        }
    }
}
