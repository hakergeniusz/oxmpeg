//! FLAC frame boundary detection.
//!
//! FFmpeg reference: `libavcodec/flac_parser.c`. A frame is accepted when its
//! header passes the CRC-8 check (`ff_flac_decode_frame_header`) and the
//! CRC-16 footer of the preceding candidate frame validates against the next
//! header (`av_crc(AV_CRC_16_ANSI, ...) == 0`).

use oxmpeg_codec_flac_native::crc::{crc16_ansi, crc16_update};
use oxmpeg_codec_flac_native::{FrameInfo, parse_frame_header};
use oxmpeg_core::error::{Error, Result};

/// A complete frame located in the input buffer.
#[derive(Debug)]
pub struct ScannedFrame {
    /// Frame length in bytes.
    pub len: usize,
    /// Parsed frame header.
    pub info: FrameInfo,
}

/// Parse a frame header at `pos`, if enough data is buffered.
///
/// Returns `None` for anything that is not a complete, CRC-8-valid header;
/// the caller rescans the same position once more data arrives.
pub fn header_at(buf: &[u8], pos: usize) -> Option<FrameInfo> {
    if pos >= buf.len() {
        return None;
    }
    parse_frame_header(&buf[pos..]).ok()
}

/// Find the first plausible frame start at or after `from`.
///
/// Used to resynchronise after junk (padding, an ID3v1 tag, a broken frame).
pub fn find_frame_start(buf: &[u8], from: usize) -> Option<usize> {
    let mut pos = from;
    while pos + 1 < buf.len() {
        if buf[pos] == 0xff && (buf[pos + 1] & 0xfe) == 0xf8 && header_at(buf, pos).is_some() {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

/// Length of the file tail that is not FLAC frame data: an ID3v1 tag.
fn trailing_tag_len(buf: &[u8]) -> usize {
    if buf.len() >= 128 && &buf[buf.len() - 128..buf.len() - 125] == b"TAG" {
        128
    } else {
        0
    }
}

/// Scan one frame starting at `buf[start]`.
///
/// Returns `Ok(None)` when more data is needed (not at EOF yet), the frame
/// length and header otherwise. At EOF the frame ends at the last position
/// whose running CRC-16 is zero, which is the true frame end for an intact
/// frame, so trailing tags and padding are never swallowed.
pub fn scan_frame(buf: &[u8], start: usize, eof: bool) -> Result<Option<ScannedFrame>> {
    if start + 2 > buf.len() {
        return if eof {
            Err(Error::InvalidData)
        } else {
            Ok(None)
        };
    }
    let Some(info) = header_at(buf, start) else {
        return if eof {
            Err(Error::InvalidData)
        } else {
            Ok(None)
        };
    };

    let mut pos = start + info.header_size.max(1);
    while pos + 1 < buf.len() {
        if buf[pos] == 0xff
            && (buf[pos + 1] & 0xfe) == 0xf8
            && header_at(buf, pos).is_some()
            && crc16_ansi(&buf[start..pos]) == 0
        {
            return Ok(Some(ScannedFrame {
                len: pos - start,
                info,
            }));
        }
        pos += 1;
    }
    if !eof {
        return Ok(None);
    }

    let end = buf.len() - trailing_tag_len(&buf[start..]);
    let mut crc = 0u16;
    let mut last_zero = None;
    for (i, &byte) in buf[start..end].iter().enumerate() {
        crc = crc16_update(crc, byte);
        if i + 1 >= info.header_size + 2 && crc == 0 {
            last_zero = Some(start + i + 1);
        }
    }
    if crc == 0 {
        return Ok(Some(ScannedFrame {
            len: end - start,
            info,
        }));
    }
    // Corrupt footer: hand out everything up to the last CRC-16 match, or the
    // whole tail when nothing matched, and let the decoder report the damage.
    let len = last_zero.unwrap_or(end).saturating_sub(start);
    Ok(Some(ScannedFrame { len, info }))
}

#[cfg(test)]
mod tests {
    use oxmpeg_codec_flac_native::crc::crc8_atm;

    use super::*;

    /// Build a valid FLAC frame: header (mono, 44100 Hz, 16 bps, blocksize
    /// code 8 = 256), a payload of non-sync bytes and the CRC-16 footer.
    fn frame(fill: u8) -> Vec<u8> {
        let mut header = vec![0xff, 0xf8, 0x89, 0x08, 0x00];
        header.push(crc8_atm(&header));
        let mut data = header;
        data.extend(std::iter::repeat_n(fill, 100));
        let crc = crc16_ansi(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        data
    }

    #[test]
    fn scans_a_single_frame_at_eof() {
        let data = frame(0x55);
        let scanned = scan_frame(&data, 0, true).unwrap().unwrap();
        assert_eq!(scanned.len, data.len());
        assert_eq!(scanned.info.blocksize, 256);
        assert_eq!(scanned.info.samplerate, 44100);
        assert_eq!(scanned.info.channels, 1);
    }

    #[test]
    fn scans_consecutive_frames() {
        let a = frame(0x55);
        let b = frame(0x33);
        let mut data = a.clone();
        data.extend_from_slice(&b);

        let first = scan_frame(&data, 0, false).unwrap().unwrap();
        assert_eq!(first.len, a.len());
        let second = scan_frame(&data, first.len, true).unwrap().unwrap();
        assert_eq!(second.len, b.len());
    }

    #[test]
    fn needs_more_data_until_eof() {
        let data = frame(0x55);
        // Without the footer the frame is incomplete and not at EOF.
        assert!(
            scan_frame(&data[..data.len() - 1], 0, false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn skips_trailing_id3v1_tag() {
        let data = frame(0x55);
        let mut with_tag = data.clone();
        let mut tag = [0u8; 128];
        tag[..3].copy_from_slice(b"TAG");
        with_tag.extend_from_slice(&tag);
        let scanned = scan_frame(&with_tag, 0, true).unwrap().unwrap();
        assert_eq!(scanned.len, data.len());
    }

    #[test]
    fn finds_frame_start_after_junk() {
        let data = frame(0x55);
        let mut junk = vec![0u8; 7];
        junk.extend_from_slice(&data);
        assert_eq!(find_frame_start(&junk, 0), Some(7));
    }
}
