//! Xing/Info and VBRI header parsing.
//!
//! Translated from FFmpeg's `libavformat/mp3dec.c` (`mp3_parse_info_tag`,
//! `mp3_parse_vbri_tag`) and the LAME tag layout documented there. The tag
//! lives in the first MPEG audio frame and describes the stream (frame count,
//! byte size, encoder delay/padding); it is metadata, not audio.

use crate::mpa::MpaHeader;

const XING_FLAG_FRAMES: u32 = 0x01;
const XING_FLAG_SIZE: u32 = 0x02;
const XING_FLAG_TOC: u32 = 0x04;
const XING_FLAC_QSCALE: u32 = 0x08;

/// Offset of the Xing tag inside the frame (`xing_offtbl`), indexed by
/// `[lsf == 1][nb_channels == 1]`.
const XING_OFF_TBL: [[usize; 2]; 2] = [[32, 17], [17, 9]];

/// Fields of the Xing/Info or VBRI header the demuxer consumes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VbrInfo {
    /// `Info` tag: constant bitrate stream.
    pub is_cbr: bool,
    /// Total number of frames, Xing frame included (`mp3->frames`).
    pub frames: u32,
    /// Total stream size in bytes (`mp3->header_filesize`).
    pub bytes: u32,
    /// Encoder string from the LAME extension, when its CRC matches.
    pub encoder: Option<String>,
    /// Encoder delay in samples (`mp3->start_pad`).
    pub start_pad: u32,
    /// Encoder padding in samples (`mp3->end_pad`).
    pub end_pad: u32,
}

fn be32(data: &[u8]) -> u32 {
    u32::from_be_bytes([data[0], data[1], data[2], data[3]])
}

fn be16(data: &[u8]) -> u16 {
    u16::from_be_bytes([data[0], data[1]])
}

/// CRC-16/ARC (`AV_CRC_16_ANSI_LE`, the `ff_crcA001_update` checksum).
fn crc_a001(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xA001
            } else {
                crc >> 1
            };
        }
    }
    crc
}

/// Parse the Xing/Info tag of the first frame, if present.
pub fn parse_xing(frame: &[u8], hdr: &MpaHeader) -> Option<VbrInfo> {
    let offset = 4 + XING_OFF_TBL[hdr.lsf as usize][usize::from(hdr.nb_channels == 1)];
    if frame.len() < offset + 8 {
        return None;
    }
    let tag = be32(&frame[offset..]);
    let mut info = VbrInfo {
        is_cbr: tag == u32::from_be_bytes(*b"Info"),
        ..VbrInfo::default()
    };
    if tag != u32::from_be_bytes(*b"Xing") && !info.is_cbr {
        return None;
    }

    let flags = be32(&frame[offset + 4..]);
    let mut pos = offset + 8;
    if flags & XING_FLAG_FRAMES != 0 {
        if frame.len() < pos + 4 {
            return Some(info);
        }
        info.frames = be32(&frame[pos..]);
        pos += 4;
    }
    if flags & XING_FLAG_SIZE != 0 {
        if frame.len() < pos + 4 {
            return Some(info);
        }
        info.bytes = be32(&frame[pos..]);
        pos += 4;
    }
    if flags & XING_FLAG_TOC != 0 {
        pos += 100;
    }
    if flags & XING_FLAC_QSCALE != 0 {
        pos += 4;
    }

    // LAME extension. Every field is consumed in order so that the Info tag
    // CRC can be checked over the bytes FFmpeg's avio checksum covered.
    const LAME_EXT_LEN: usize = 9 + 1 + 1 + 4 + 2 + 2 + 1 + 1 + 3 + 1 + 1 + 2 + 4 + 2;
    if frame.len() < pos + LAME_EXT_LEN + 2 {
        return Some(info);
    }
    let version = &frame[pos..pos + 9];
    pos += 9;
    pos += 1; // Info tag revision + VBR method
    pos += 1; // lowpass filter value
    pos += 4; // ReplayGain peak
    pos += 2; // radio ReplayGain
    pos += 2; // audiophile ReplayGain
    pos += 1; // encoding flags + ATH type
    pos += 1; // ABR/minimal bitrate
    let delay =
        u32::from(frame[pos]) << 16 | u32::from(frame[pos + 1]) << 8 | u32::from(frame[pos + 2]);
    pos += 3;
    pos += 1; // misc
    pos += 1; // MP3 gain
    pos += 2; // preset and surround info
    pos += 4; // music length
    pos += 2; // music CRC
    let name: String = version
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as char)
        .collect();
    // The delay/padding fields are trusted by encoder name; the CRC only
    // gates the exported encoder metadata (and ReplayGain in FFmpeg).
    if name.starts_with("LAME") || name.starts_with("Lavf") || name.starts_with("Lavc") {
        info.start_pad = delay >> 12;
        info.end_pad = delay & 4095;
    }
    if crc_a001(&frame[..pos]) == be16(&frame[pos..]) {
        info.encoder = Some(name);
    }
    Some(info)
}

/// Parse the VBRI tag (always 32 bytes after the end of the MPEG audio
/// header), if present.
pub fn parse_vbri(frame: &[u8]) -> Option<VbrInfo> {
    if frame.len() < 54 || &frame[36..40] != b"VBRI" {
        return None;
    }
    if be16(&frame[40..]) != 1 {
        return None;
    }
    // Skip delay and quality before the size and frame count.
    Some(VbrInfo {
        is_cbr: false,
        bytes: be32(&frame[46..]),
        frames: be32(&frame[50..]),
        ..VbrInfo::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_mp3_128_44_stereo() -> MpaHeader {
        crate::mpa::decode_header(0xFFFB_9000).unwrap()
    }

    /// A Xing frame with frames/size fields and a LAME extension whose Info
    /// tag CRC is correct.
    fn lame_xing_frame(frames: u32, bytes: u32, start_pad: u32, end_pad: u32) -> Vec<u8> {
        let hdr = header_mp3_128_44_stereo();
        let size = hdr.frame_size as usize;
        let mut frame = vec![0u8; size];
        frame[..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        let off = 4 + 32;
        frame[off..off + 4].copy_from_slice(b"Xing");
        frame[off + 4..off + 8].copy_from_slice(&(XING_FLAG_FRAMES | XING_FLAG_SIZE).to_be_bytes());
        frame[off + 8..off + 12].copy_from_slice(&frames.to_be_bytes());
        frame[off + 12..off + 16].copy_from_slice(&bytes.to_be_bytes());
        let mut pos = off + 16;
        frame[pos..pos + 9].copy_from_slice(b"LAME3.100");
        pos += 9;
        pos += 1; // revision/method
        pos += 1; // lowpass
        pos += 4; // peak
        pos += 2; // radio gain
        pos += 2; // audiophile gain
        pos += 1; // flags/ATH
        pos += 1; // abr
        let delay = (start_pad << 12) | end_pad;
        frame[pos] = (delay >> 16) as u8;
        frame[pos + 1] = (delay >> 8) as u8;
        frame[pos + 2] = delay as u8;
        pos += 3;
        pos += 1 + 1 + 2 + 4 + 2;
        let crc = crc_a001(&frame[..pos]);
        frame[pos..pos + 2].copy_from_slice(&crc.to_be_bytes());
        frame
    }

    #[test]
    fn parses_xing_with_lame_extension() {
        let frame = lame_xing_frame(500, 200_000, 576, 100);
        let info = parse_xing(&frame, &header_mp3_128_44_stereo()).unwrap();
        assert!(!info.is_cbr);
        assert_eq!(info.frames, 500);
        assert_eq!(info.bytes, 200_000);
        assert_eq!(info.encoder.as_deref(), Some("LAME3.100"));
        assert_eq!(info.start_pad, 576);
        assert_eq!(info.end_pad, 100);
    }

    #[test]
    fn bad_crc_hides_the_encoder_but_keeps_the_pads() {
        let mut frame = lame_xing_frame(500, 200_000, 576, 100);
        let hdr = header_mp3_128_44_stereo();
        let off = 4 + 32;
        // Corrupt the Info tag CRC: the fields before it stay valid.
        let crc_pos = off + 16 + 9 + 1 + 1 + 4 + 2 + 2 + 1 + 1 + 3 + 1 + 1 + 2 + 4 + 2;
        frame[crc_pos] ^= 0xff;
        let info = parse_xing(&frame, &hdr).unwrap();
        assert_eq!(info.frames, 500);
        assert_eq!(info.encoder, None);
        // Pads are read from the delay field regardless of the CRC.
        assert_eq!(info.start_pad, 576);
        assert_eq!(info.end_pad, 100);
    }

    #[test]
    fn info_tag_marks_cbr() {
        let hdr = header_mp3_128_44_stereo();
        let mut frame = vec![0u8; hdr.frame_size as usize];
        frame[..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        let off = 4 + 32;
        frame[off..off + 4].copy_from_slice(b"Info");
        frame[off + 4..off + 8].copy_from_slice(&XING_FLAG_FRAMES.to_be_bytes());
        frame[off + 8..off + 12].copy_from_slice(&42u32.to_be_bytes());
        let info = parse_xing(&frame, &hdr).unwrap();
        assert!(info.is_cbr);
        assert_eq!(info.frames, 42);
    }

    #[test]
    fn parses_vbri() {
        let hdr = header_mp3_128_44_stereo();
        let mut frame = vec![0u8; hdr.frame_size as usize];
        frame[..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        frame[36..40].copy_from_slice(b"VBRI");
        frame[40..42].copy_from_slice(&1u16.to_be_bytes());
        frame[46..50].copy_from_slice(&123_456u32.to_be_bytes());
        frame[50..54].copy_from_slice(&321u32.to_be_bytes());
        let info = parse_vbri(&frame).unwrap();
        assert_eq!(info.bytes, 123_456);
        assert_eq!(info.frames, 321);
    }

    #[test]
    fn no_tag_returns_none() {
        let hdr = header_mp3_128_44_stereo();
        let mut frame = vec![0u8; hdr.frame_size as usize];
        frame[..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        assert!(parse_xing(&frame, &hdr).is_none());
        assert!(parse_vbri(&frame).is_none());
    }
}
