// RIFF/WEBP container parsing for still WebP images.
//
// Translated from the chunk loop in FFmpeg's libavcodec/webp.c
// (`webp_decode_frame`): RIFF/WEBP header, VP8X canvas size and flags,
// VP8 (lossy) / VP8L (lossless) image chunks, ALPH alpha chunk, and
// ICCP/EXIF/XMP metadata chunks. Animation chunks (ANIM/ANMF) and the
// VP8X animation flag are reported through `animated` so the caller can
// reject them cleanly; animated WebP is a separate milestone.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_core::error::{Error, Result};

/// VP8X flag: animation bitstream present.
pub const VP8X_FLAG_ANIMATION: u8 = 0x02;
/// VP8X flag: XMP metadata present.
pub const VP8X_FLAG_XMP_METADATA: u8 = 0x04;
/// VP8X flag: EXIF metadata present.
pub const VP8X_FLAG_EXIF_METADATA: u8 = 0x08;
/// VP8X flag: alpha channel present.
pub const VP8X_FLAG_ALPHA: u8 = 0x10;
/// VP8X flag: ICC profile present.
pub const VP8X_FLAG_ICC: u8 = 0x20;

/// Parsed VP8X extended header: canvas size and feature flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8xInfo {
    pub flags: u8,
    pub width: u32,
    pub height: u32,
}

impl Vp8xInfo {
    #[must_use]
    pub fn has_animation(self) -> bool {
        self.flags & VP8X_FLAG_ANIMATION != 0
    }
    #[must_use]
    pub fn has_alpha(self) -> bool {
        self.flags & VP8X_FLAG_ALPHA != 0
    }
    #[must_use]
    pub fn has_icc(self) -> bool {
        self.flags & VP8X_FLAG_ICC != 0
    }
    #[must_use]
    pub fn has_exif(self) -> bool {
        self.flags & VP8X_FLAG_EXIF_METADATA != 0
    }
    #[must_use]
    pub fn has_xmp(self) -> bool {
        self.flags & VP8X_FLAG_XMP_METADATA != 0
    }
}

/// ALPH chunk: one header byte followed by the alpha bitstream.
/// `compression`: 0 = raw bytes, 1 = VP8L (without signature);
/// values above 1 are unsupported and ignored by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlphaChunk<'a> {
    /// Alpha filtering method (0 none, 1 horizontal, 2 vertical, 3 gradient).
    pub filter: u8,
    /// Alpha compression method (0 raw, 1 VP8L).
    pub compression: u8,
    /// Alpha data after the header byte.
    pub data: &'a [u8],
}

impl AlphaChunk<'_> {
    #[must_use]
    pub fn is_supported(self) -> bool {
        self.compression <= 1
    }
}

/// The pieces of a still WebP file, as byte ranges into the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedWebp<'a> {
    /// VP8X header, if the file uses the extended container.
    pub vp8x: Option<Vp8xInfo>,
    /// Lossy VP8 keyframe bitstream from a `VP8 ` chunk.
    pub vp8: Option<&'a [u8]>,
    /// Lossless bitstream from a `VP8L` chunk (signature byte included).
    pub vp8l: Option<&'a [u8]>,
    /// Alpha chunk, if present.
    pub alpha: Option<AlphaChunk<'a>>,
    /// ICC profile bytes from an `ICCP` chunk.
    pub iccp: Option<&'a [u8]>,
    /// Raw EXIF bytes from an `EXIF` chunk.
    pub exif: Option<&'a [u8]>,
    /// Raw XMP bytes from an `XMP ` chunk.
    pub xmp: Option<&'a [u8]>,
    /// True when the file carries animation (VP8X flag, ANIM or ANMF chunk).
    pub animated: bool,
}

fn le24(data: &[u8]) -> u32 {
    u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16)
}

/// Parse a complete WebP file held in memory.
///
/// Mirrors FFmpeg's chunk walk: the RIFF size bounds the parse, chunk
/// payloads are padded to an even boundary, a chunk that runs past the
/// RIFF end stops the walk (trailing junk), and only the first copy of
/// each chunk kind is kept.
pub fn parse(data: &[u8]) -> Result<ParsedWebp<'_>> {
    if data.len() < 12 {
        return Err(Error::InvalidData);
    }
    if &data[0..4] != b"RIFF" {
        return Err(Error::InvalidData.with_context("webp: missing RIFF tag"));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    // RIFF size counts everything after its own 8-byte header.
    let limit = riff_size
        .checked_add(8)
        .ok_or(Error::InvalidData.with_context("webp: RIFF size overflow"))?;
    if limit > data.len() {
        return Err(Error::InvalidData.with_context("webp: truncated RIFF chunk"));
    }
    if &data[8..12] != b"WEBP" {
        return Err(Error::InvalidData.with_context("webp: missing WEBP tag"));
    }

    let mut out = ParsedWebp {
        vp8x: None,
        vp8: None,
        vp8l: None,
        alpha: None,
        iccp: None,
        exif: None,
        xmp: None,
        animated: false,
    };

    let mut offset = 12usize;
    while offset + 8 <= limit {
        let chunk_type = &data[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or(Error::InvalidData.with_context("webp: chunk size overflow"))?;
        if payload_end > limit {
            // Running out of data: FFmpeg stops the walk here, which
            // surfaces as "image data not found" if nothing decoded yet.
            break;
        }
        let payload = &data[payload_start..payload_end];

        match chunk_type {
            b"VP8X" => {
                if out.vp8x.is_some()
                    || out.vp8.is_some()
                    || out.vp8l.is_some()
                    || payload.len() < 10
                {
                    return Err(
                        Error::InvalidData.with_context("webp: duplicate or truncated VP8X chunk")
                    );
                }
                let flags = payload[0];
                let info = Vp8xInfo {
                    flags,
                    width: le24(&payload[4..7]) + 1,
                    height: le24(&payload[7..10]) + 1,
                };
                if info.has_animation() {
                    out.animated = true;
                }
                out.vp8x = Some(info);
            }
            b"VP8 " => {
                if out.vp8.is_none() {
                    out.vp8 = Some(payload);
                }
            }
            b"VP8L" => {
                if out.vp8l.is_none() {
                    out.vp8l = Some(payload);
                }
            }
            b"ALPH" => {
                if out.alpha.is_none() {
                    if payload.is_empty() {
                        return Err(Error::InvalidData.with_context("webp: empty ALPHA chunk"));
                    }
                    let header = payload[0];
                    out.alpha = Some(AlphaChunk {
                        filter: (header >> 2) & 0x03,
                        compression: header & 0x03,
                        data: &payload[1..],
                    });
                }
            }
            b"ICCP" => {
                if out.iccp.is_none() {
                    out.iccp = Some(payload);
                }
            }
            b"EXIF" => {
                if out.exif.is_none() {
                    out.exif = Some(payload);
                }
            }
            b"XMP " => {
                if out.xmp.is_none() {
                    out.xmp = Some(payload);
                }
            }
            b"ANIM" | b"ANMF" => {
                out.animated = true;
            }
            _ => {}
        }

        offset = payload_end + (chunk_size & 1);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (kind, payload) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parses_vp8x_canvas_and_flags() {
        // flags=alpha|icc, canvas 640x480 stored minus one, odd EXIF-like
        // 3-byte payload exercises padding.
        let mut vp8x = vec![0x30u8, 0, 0, 0];
        vp8x.extend_from_slice(&639u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&479u32.to_le_bytes()[..3]);
        let data = riff(&[(b"VP8X", &vp8x), (b"VP8 ", &[1, 2, 3])]);
        let parsed = parse(&data).unwrap();
        let info = parsed.vp8x.unwrap();
        assert_eq!((info.width, info.height), (640, 480));
        assert!(info.has_alpha());
        assert!(info.has_icc());
        assert!(!info.has_animation());
        assert_eq!(parsed.vp8, Some(&[1, 2, 3][..]));
        assert!(!parsed.animated);
    }

    #[test]
    fn parses_alpha_header_bits() {
        // filter=3 (gradient), compression=1 (VP8L): 0b00001101.
        let data = riff(&[(b"ALPH", &[0x0d, 9, 9]), (b"VP8 ", &[7])]);
        let parsed = parse(&data).unwrap();
        let alpha = parsed.alpha.unwrap();
        assert_eq!((alpha.filter, alpha.compression), (3, 1));
        assert!(alpha.is_supported());
        assert_eq!(alpha.data, &[9, 9][..]);
    }

    #[test]
    fn animation_flag_and_chunk_mark_animated() {
        let mut vp8x = vec![VP8X_FLAG_ANIMATION, 0, 0, 0];
        vp8x.extend_from_slice(&0u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&0u32.to_le_bytes()[..3]);
        let data = riff(&[(b"VP8X", &vp8x), (b"ANIM", &[0, 0, 0, 0, 0, 0])]);
        assert!(parse(&data).unwrap().animated);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(parse(b"RIFF").is_err());
        assert!(parse(b"RIFX\x04\0\0\0WEBP").is_err());
        let mut truncated = riff(&[(b"VP8 ", &[1, 2])]);
        truncated.truncate(14);
        assert!(parse(&truncated).is_err());
    }
}
