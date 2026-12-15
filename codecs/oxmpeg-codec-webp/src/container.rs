// RIFF/WEBP container parsing for still and animated WebP images.
//
// Translated from the chunk loop in FFmpeg's libavcodec/webp.c
// (`webp_decode_frame`): RIFF/WEBP header, VP8X canvas size and flags,
// VP8 (lossy) / VP8L (lossless) image chunks, ALPH alpha chunk, and
// ICCP/EXIF/XMP metadata chunks. Animation chunks are parsed as well:
// the ANIM chunk (background colour, loop count) and each ANMF frame
// chunk (position, dimensions, duration, disposal/blending flags and
// its VP8/VP8L/ALPH sub-chunks), mirroring `webp_anim_decode_frame`
// and the animated WebP demuxer. The still-image decoder keeps
// rejecting animated files; the animated decoder consumes ANMF
// packets (or a whole animated file) through `parse_anmf`.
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

/// ANMF flag: restore the frame rectangle to the background colour
/// after the frame has been displayed (disposal method 1).
pub const ANMF_FLAG_DISPOSE: u8 = 1 << 0;
/// ANMF flag: do not alpha-blend this frame, overwrite the rectangle
/// (blending method 1).
pub const ANMF_FLAG_NO_BLEND: u8 = 1 << 1;

/// Parsed ANIM chunk: canvas background colour and loop count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimInfo {
    /// Background colour in file order: blue, green, red, alpha bytes.
    pub background_bgra: [u8; 4],
    /// Loop count: 0 means loop forever.
    pub loop_count: u16,
}

/// One sub-chunk of an ANMF frame, in file order. Unknown sub-chunks
/// are skipped by the parser, exactly as the FFmpeg decoder skips them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnmfSubChunk<'a> {
    /// ALPH alpha chunk (header byte removed).
    Alpha(AlphaChunk<'a>),
    /// Lossy VP8 keyframe bitstream from a `VP8 ` sub-chunk.
    Vp8(&'a [u8]),
    /// Lossless bitstream from a `VP8L` sub-chunk (signature included).
    Vp8l(&'a [u8]),
}

/// A parsed ANMF frame chunk: 16-byte header plus its sub-chunks.
/// Offsets are already multiplied by two and dimensions already have
/// the stored "minus one" undone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnmfFrame<'a> {
    /// Frame X offset on the canvas (stored value times two).
    pub x: u32,
    /// Frame Y offset on the canvas (stored value times two).
    pub y: u32,
    /// Frame width in pixels (stored value plus one).
    pub width: u32,
    /// Frame height in pixels (stored value plus one).
    pub height: u32,
    /// Frame duration in milliseconds, as stored.
    pub duration: u32,
    /// ANMF flags byte: `ANMF_FLAG_DISPOSE` / `ANMF_FLAG_NO_BLEND`.
    pub flags: u8,
    /// Sub-chunks in file order (ALPH normally precedes the image).
    pub subchunks: Vec<AnmfSubChunk<'a>>,
}

/// Parse one ANMF chunk payload (16-byte header plus sub-chunks).
///
/// Mirrors `webp_anim_decode_frame` in FFmpeg's webp.c: header fields
/// are little-endian 24-bit values, sub-chunk sizes are padded to an
/// even boundary inside the payload, and a sub-chunk that runs past
/// the end of the payload stops the walk (trailing junk).
pub fn parse_anmf(payload: &[u8]) -> Result<AnmfFrame<'_>> {
    if payload.len() < 16 {
        return Err(Error::InvalidData.with_context("webp: truncated ANMF chunk"));
    }
    let le24_at = |at: usize| -> u32 {
        u32::from(payload[at])
            | (u32::from(payload[at + 1]) << 8)
            | (u32::from(payload[at + 2]) << 16)
    };
    let frame = AnmfFrame {
        x: le24_at(0) * 2,
        y: le24_at(3) * 2,
        width: le24_at(6) + 1,
        height: le24_at(9) + 1,
        duration: le24_at(12),
        flags: payload[15],
        subchunks: Vec::new(),
    };
    let mut frame = frame;
    let mut offset = 16usize;
    // FFmpeg walks while more than 8 bytes remain (a header alone with
    // no payload does not count as a sub-chunk there either).
    while payload.len() - offset > 8 {
        let chunk_type = &payload[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            payload[offset + 4],
            payload[offset + 5],
            payload[offset + 6],
            payload[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let padded = chunk_size + (chunk_size & 1);
        if padded > payload.len() - data_start {
            break;
        }
        let data = &payload[data_start..data_start + chunk_size];
        match chunk_type {
            b"ALPH" => {
                if data.is_empty() {
                    return Err(Error::InvalidData.with_context("webp: empty ALPHA chunk"));
                }
                let header = data[0];
                frame.subchunks.push(AnmfSubChunk::Alpha(AlphaChunk {
                    filter: (header >> 2) & 0x03,
                    compression: header & 0x03,
                    data: &data[1..],
                }));
            }
            b"VP8 " => frame.subchunks.push(AnmfSubChunk::Vp8(data)),
            b"VP8L" => frame.subchunks.push(AnmfSubChunk::Vp8l(data)),
            _ => {}
        }
        offset = data_start + padded;
    }
    Ok(frame)
}

/// The pieces of a still WebP file, as byte ranges into the input.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// ANIM chunk (background colour and loop count), if present.
    pub anim: Option<AnimInfo>,
    /// ANMF frame chunks, in file order.
    pub frames: Vec<AnmfFrame<'a>>,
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
        anim: None,
        frames: Vec::new(),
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
            b"ANIM" => {
                out.animated = true;
                if out.anim.is_none() && payload.len() >= 6 {
                    out.anim = Some(AnimInfo {
                        background_bgra: [payload[0], payload[1], payload[2], payload[3]],
                        loop_count: u16::from_le_bytes([payload[4], payload[5]]),
                    });
                }
            }
            b"ANMF" => {
                out.animated = true;
                let frame = parse_anmf(payload)?;
                out.frames.push(frame);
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

    fn anmf_payload(
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        dur: u32,
        flags: u8,
        subs: &[(&[u8; 4], &[u8])],
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        for v in [x / 2, y / 2, w - 1, h - 1, dur] {
            payload.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        payload.push(flags);
        for (kind, data) in subs {
            payload.extend_from_slice(*kind);
            payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
            payload.extend_from_slice(data);
            if data.len() % 2 == 1 {
                payload.push(0);
            }
        }
        payload
    }

    #[test]
    fn parses_anmf_header_and_subchunks() {
        // ALPH header 0x01 (filter 0, VP8L) + 2 data bytes, then VP8
        // with an odd 3-byte payload exercising sub-chunk padding.
        let payload = anmf_payload(
            6,
            4,
            11,
            9,
            150,
            0x03,
            &[(b"ALPH", &[0x01, 7, 8]), (b"VP8 ", &[1, 2, 3])],
        );
        let frame = parse_anmf(&payload).unwrap();
        assert_eq!((frame.x, frame.y, frame.width, frame.height), (6, 4, 11, 9));
        assert_eq!(frame.duration, 150);
        assert_eq!(frame.flags, ANMF_FLAG_DISPOSE | ANMF_FLAG_NO_BLEND);
        assert_eq!(frame.subchunks.len(), 2);
        match frame.subchunks[0] {
            AnmfSubChunk::Alpha(alpha) => {
                assert_eq!(alpha.data, &[7, 8][..]);
                assert_eq!(alpha.compression, 1);
            }
            other => panic!("unexpected first subchunk: {other:?}"),
        }
        assert_eq!(frame.subchunks[1], AnmfSubChunk::Vp8(&[1, 2, 3][..]));
        assert!(parse_anmf(&payload[..10]).is_err());
    }

    #[test]
    fn parses_anim_background_and_loop() {
        let mut vp8x = vec![VP8X_FLAG_ANIMATION, 0, 0, 0];
        vp8x.extend_from_slice(&31u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&20u32.to_le_bytes()[..3]);
        // Background BGRA bytes B=0x30 G=0x20 R=0x10 A=0xFF, loop = 0.
        let anim = [0x30u8, 0x20, 0x10, 0xFF, 0, 0];
        let frame = anmf_payload(0, 0, 4, 4, 100, 2, &[(b"VP8L", &[0x2F, 1])]);
        let data = riff(&[(b"VP8X", &vp8x), (b"ANIM", &anim), (b"ANMF", &frame)]);
        let parsed = parse(&data).unwrap();
        assert!(parsed.animated);
        let info = parsed.anim.unwrap();
        assert_eq!(info.background_bgra, [0x30, 0x20, 0x10, 0xFF]);
        assert_eq!(info.loop_count, 0);
        assert_eq!(parsed.frames.len(), 1);
        assert_eq!(
            parsed.frames[0].subchunks[0],
            AnmfSubChunk::Vp8l(&[0x2F, 1][..])
        );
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
