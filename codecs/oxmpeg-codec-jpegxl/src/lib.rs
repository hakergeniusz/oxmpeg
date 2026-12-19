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
//! M2a adds the entropy foundation ported from the same FFmpeg file: the
//! distribution bundle reader (hybrid-Uint configs, clustering, prefix-code
//! and ANS histograms), the rANS symbol decoder with its LZ77 window, and
//! the two consumers FFmpeg has - an entropy-coded ICC profile after the
//! image header, and the permuted TOC. Frame headers are therefore parsed
//! completely (prefix + TOC) and frame bodies are skipped, so multi-frame
//! input reaches the last frame header.
//!
//! M2b adds modular still decoding (`modular::decode_input`): DC-global,
//! DC and AC modular groups with MA-tree predictors (including the
//! weighted predictor), RCT, palette and squeeze transforms, for
//! single regular non-XYB frames up to 16-bit integer samples. VarDCT
//! and other unsupported configurations are rejected cleanly with
//! `JxlError::Unsupported`. No Decoder is registered with the oxmpeg
//! registry yet. See SPEC.md next to this crate's manifest for the full
//! milestone plan.
//!
//! M3 (first slice) adds VarDCT section decoding
//! (`vardct::decode_vardct_sections`): DC-global scalar fields
//! (DC quant, quantizer, block-context map, CfL DC factors), DC-group
//! quantized DC coefficients and AC metadata (strategies, quantizer
//! field, sharpness), AC-global quantization encodings / coefficient
//! orders / histogram bundles, and quantized AC coefficients, with
//! ANS final-state verification throughout. Pixel rendering (dequant
//! matrices, inverse DCT, filters, colour conversion) is not included
//! yet, so `decode_input` still reports VarDCT as unsupported.

#![forbid(unsafe_code)]

pub mod bitstream;
pub mod container;
pub mod entropy;
pub mod error;
pub mod frame;
pub mod header;
pub mod modular;
pub mod vardct;
pub mod vlc;

#[cfg(test)]
pub(crate) mod fixtures;

pub use container::{BoxInfo, CollectedCodestream, collect_codestream, is_jpegxl};
pub use entropy::{HybridUintConf, IccInfo};
pub use error::{JxlError, Result};
pub use frame::{
    Crop, FrameEncoding, FrameHeader, FrameHeaderPrefix, FrameType, LoopFilterInfo, Toc,
};
pub use header::{
    AnimationInfo, ColorSpace, ExtraChannelInfo, ExtraChannelType, ImageMetadata, Primaries,
    TransferCharacteristic, WhitePoint, parse_codestream_header,
};
pub use modular::{DecodedImage, decode_input};
pub use vardct::{
    AcCoeffBlock, AcGlobalInfo, AcMetadataInfo, AcPassInfo, BlockCtxMapInfo, ColorCorrelationInfo,
    DcGlobalInfo, DcGroupInfo, DcImage, DcQuantInfo, QuantEncodingInfo, QuantizerInfo, SectionUse,
    VarDctSections, decode_vardct_sections,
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
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedFile {
    /// Bare codestream or ISOBMFF container.
    pub kind: InputKind,
    /// Image header metadata.
    pub metadata: ImageMetadata,
    /// Embedded ICC profile when the image header carried one: it is
    /// entropy-coded and skipped here, exactly as FFmpeg's parser does.
    pub icc: Option<IccInfo>,
    /// Every frame header reached, up to and including the last frame.
    pub frames: Vec<FrameHeader>,
    /// Top-level boxes for container inputs; empty for bare codestreams.
    pub boxes: Vec<BoxInfo>,
    /// Length of the assembled codestream in bytes (the input length for
    /// bare codestreams).
    pub codestream_len: usize,
    /// Bits consumed by the image header (FFmpeg header_skip equivalent).
    pub header_bits: u64,
    /// Bit position after the last frame's body; equals
    /// `codestream_len * 8` for a complete codestream.
    pub bits_consumed: u64,
}

/// Hard limit on frames parsed from one codestream: a valid animation is
/// bounded by its animation header, while a malformed stream could otherwise
/// produce millions of empty frames.
const MAX_FRAMES: usize = 1 << 16;

fn parse_with_frame(codestream: &[u8], kind: InputKind, boxes: Vec<BoxInfo>) -> Result<ParsedFile> {
    let mut br = BitReader::new(codestream);
    let metadata = header::parse_image_header(&mut br)?;
    let header_bits = br.bit_pos();

    let icc = if metadata.have_icc_profile {
        // The ICC profile between the image header and the first frame is
        // entropy-coded; skip it exactly like FFmpeg's parser.
        let info = entropy::skip_icc_profile(&mut br)?;
        br.align_to_byte();
        Some(info)
    } else {
        None
    };

    let mut frames = Vec::new();
    let bits_consumed;
    loop {
        if frames.len() >= MAX_FRAMES {
            return Err(JxlError::InvalidData("too many frames"));
        }
        let frame = frame::parse_frame_header(&mut br, &metadata)?;
        let body_length = frame.toc.body_length;
        let is_last = frame.prefix.is_last;
        frames.push(frame);
        if is_last {
            if br.bits_left() < body_length {
                return Err(JxlError::Truncated);
            }
            bits_consumed = br.bit_pos() + body_length;
            break;
        }
        // FFmpeg requires room for the next frame header after the body.
        if br.bits_left() <= body_length {
            return Err(JxlError::Truncated);
        }
        br.skip_bits(body_length)?;
    }
    // align_to_byte can step past the end of a truncated codestream.
    if bits_consumed > codestream.len() as u64 * 8 {
        return Err(JxlError::Truncated);
    }

    Ok(ParsedFile {
        kind,
        metadata,
        icc,
        frames,
        boxes,
        codestream_len: codestream.len(),
        header_bits,
        bits_consumed,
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
        let frame = &parsed.frames[0].prefix;
        assert_eq!(frame.encoding, FrameEncoding::Modular);
        assert_eq!(frame.effective_width, 32);
        assert_eq!(frame.effective_height, 24);
        assert!(frame.is_last);
        // One group, one pass: a single TOC entry holding the whole body.
        assert_eq!(parsed.frames[0].toc.entries.len(), 1);
        assert_eq!(parsed.frames.len(), 1);
        assert_eq!(parsed.bits_consumed, parsed.codestream_len as u64 * 8);
    }

    #[test]
    fn gray_lossy_vardct_header_and_frame() {
        let parsed = parse_input(GRAY_LOSSY_VARDCT).unwrap();
        assert_eq!((parsed.metadata.width, parsed.metadata.height), (32, 24));
        assert_eq!(parsed.metadata.color_space, ColorSpace::Gray);
        let frame = &parsed.frames[0].prefix;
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
        let frame = &parsed.frames[0].prefix;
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
        // These fixtures are 64-byte prefixes, so parse only the frame
        // header prefix instead of a complete frame.
        fn frame_prefix(data: &[u8]) -> (ImageMetadata, FrameHeaderPrefix) {
            let mut br = BitReader::new(data);
            let meta = header::parse_image_header(&mut br).unwrap();
            let prefix = frame::parse_frame_header_prefix(&mut br, &meta).unwrap();
            (meta, prefix)
        }
        let (meta, lossless) = frame_prefix(RGB_LOSSLESS_HEAD);
        assert_eq!(lossless.encoding, FrameEncoding::Modular);
        let (meta_lossy, lossy) = frame_prefix(RGB_LOSSY_HEAD);
        assert_eq!(lossy.encoding, FrameEncoding::VarDct);
        assert_eq!((meta.width, meta.height), (64, 48));
        assert_eq!((meta_lossy.width, meta_lossy.height), (64, 48));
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

    /// Cross-check against the cjxl-generated sample set when the parent
    /// environment provides it (JXL_M0_SAMPLES_DIR). Skipped (not failed)
    /// when unset, so the committed test suite stays hermetic.
    ///
    /// Each row records the M1 prefix position (bits_before_toc), so this
    /// test also proves the M2a wiring did not change any header field, plus
    /// the TOC facts measured against the reference tools: frame count,
    /// whether the TOC permutation was used and the ICC profile size when
    /// one is embedded.
    #[test]
    fn external_cjxl_samples_if_provided() {
        let Ok(dir) = std::env::var("JXL_M0_SAMPLES_DIR") else {
            eprintln!("JXL_M0_SAMPLES_DIR unset; skipping external sample check");
            return;
        };
        let dir = std::path::Path::new(&dir);

        struct Case {
            name: &'static str,
            width: u32,
            height: u32,
            alpha: bool,
            encoding: FrameEncoding,
            /// Bit position at the permuted-TOC bit of the first frame, as
            /// measured on the M1 commit (0 = no M1 value, ICC sample).
            bits_before_toc: u64,
            /// Number of frames parsed up to the last one.
            frames: usize,
            /// Whether the first frame's TOC carries an entropy-coded
            /// permutation.
            permuted: bool,
            /// Reconstructed ICC profile size, when one is embedded.
            icc_output: Option<u64>,
        }

        const CASES: &[Case] = &[
            Case {
                name: "rgb-lossless-modular.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb-lossy-vardct.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::VarDct,
                bits_before_toc: 90,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb-lossy-vardct-container.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::VarDct,
                bits_before_toc: 90,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb-lossless-modular-container.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "gray-lossless-modular.jxl",
                width: 32,
                height: 24,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "gray-lossy-vardct.jxl",
                width: 32,
                height: 24,
                alpha: false,
                encoding: FrameEncoding::VarDct,
                bits_before_toc: 90,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgba-lossless-modular.jxl",
                width: 64,
                height: 48,
                alpha: true,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 87,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgba-lossy-vardct.jxl",
                width: 64,
                height: 48,
                alpha: true,
                encoding: FrameEncoding::VarDct,
                bits_before_toc: 94,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb16-lossless-modular.jxl",
                width: 16,
                height: 16,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb-lossless-modular-jxlp-synthetic.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb-lossless-modular-largesize-synthetic.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 83,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb512-modular.jxl",
                width: 512,
                height: 512,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 91,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            Case {
                name: "rgb512-vardct.jxl",
                width: 512,
                height: 512,
                alpha: false,
                encoding: FrameEncoding::VarDct,
                bits_before_toc: 98,
                frames: 1,
                permuted: false,
                icc_output: None,
            },
            // Progressive file: an LF modular frame then the VarDCT frame,
            // both with a permuted TOC; parsing reaches the second header.
            Case {
                name: "rgb512-vardct-progressive.jxl",
                width: 512,
                height: 512,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 102,
                frames: 2,
                permuted: true,
                icc_output: None,
            },
            Case {
                name: "rgb512-modular-grouporder.jxl",
                width: 512,
                height: 512,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 91,
                frames: 1,
                permuted: true,
                icc_output: None,
            },
            // ICC-carrying file: the profile is entropy-coded; the first
            // frame starts only after it (67507 bits in). 22944 is the size
            // of the sRGB.icc profile the file was encoded with.
            Case {
                name: "rgb-icc-srgb.jxl",
                width: 64,
                height: 48,
                alpha: false,
                encoding: FrameEncoding::Modular,
                bits_before_toc: 67507,
                frames: 1,
                permuted: false,
                icc_output: Some(22944),
            },
        ];

        for case in CASES {
            let name = case.name;
            let data = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let parsed = parse_input(&data).unwrap_or_else(|e| panic!("parse {name}: {e}"));
            assert_eq!(
                (parsed.metadata.width, parsed.metadata.height),
                (case.width, case.height),
                "{name} size"
            );
            assert_eq!(parsed.metadata.have_alpha, case.alpha, "{name} alpha");
            assert_eq!(parsed.frames.len(), case.frames, "{name} frame count");
            let first = &parsed.frames[0];
            if case.bits_before_toc != 0 {
                assert_eq!(
                    first.prefix.bits_before_toc, case.bits_before_toc,
                    "{name} prefix position unchanged since M1"
                );
            }
            assert_eq!(first.prefix.encoding, case.encoding, "{name} encoding");
            assert_eq!(first.toc.permuted, case.permuted, "{name} TOC permutation");
            if case.permuted {
                assert!(
                    parsed
                        .frames
                        .iter()
                        .any(|f| f.toc.permuted && !f.toc.permutation.is_empty()),
                    "{name} decodes a TOC permutation"
                );
            }
            assert_eq!(
                parsed.icc.map(|icc| icc.output_size),
                case.icc_output,
                "{name} ICC size"
            );
            let last = parsed.frames.last().unwrap();
            assert!(last.prefix.is_last, "{name} ends with the last frame");
            assert_eq!(
                parsed.bits_consumed,
                parsed.codestream_len as u64 * 8,
                "{name} consumes the whole codestream"
            );
            for frame in &parsed.frames {
                let entry_bits: u64 = frame.toc.entries.iter().map(|&e| 8 * u64::from(e)).sum();
                assert_eq!(entry_bits, frame.toc.body_length, "{name} TOC sizes");
            }
        }
    }

    /// Truncation and mutation sweep over the entropy-coded samples (ICC
    /// profile, permuted TOCs, multiple frames). Env-gated like the checks
    /// above; the parser may accept or reject, but it must never panic.
    #[test]
    fn external_mutations_never_panic_if_provided() {
        let Ok(dir) = std::env::var("JXL_M0_SAMPLES_DIR") else {
            eprintln!("JXL_M0_SAMPLES_DIR unset; skipping external mutation sweep");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let mut checked: u64 = 0;
        for name in [
            "rgb-icc-srgb.jxl",
            "rgb512-modular-grouporder.jxl",
            "rgb512-vardct-progressive.jxl",
            "rgb512-modular.jxl",
        ] {
            let fixture =
                std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let step = (fixture.len() / 400).max(1);
            for end in (0..fixture.len()).step_by(step) {
                let _ = parse_input(&fixture[..end]);
                checked += 1;
            }
            // Deterministic multi-byte fuzz.
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (fixture.len() as u64);
            for _ in 0..400 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut mutated = fixture.clone();
                let flips = 1 + ((state >> 33) % 8) as usize;
                for _ in 0..flips {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let pos = ((state >> 33) as usize) % mutated.len();
                    mutated[pos] = (state >> 17) as u8;
                }
                let _ = parse_input(&mutated);
                checked += 1;
            }
        }
        assert!(checked > 1000, "external mutation sweep must actually run");
    }
}
