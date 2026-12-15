//! FLAC metadata blocks shared by the demuxer and the muxer.
//!
//! FFmpeg reference: `libavformat/flacdec.c` (`flac_parse_block_header`),
//! `libavformat/flacenc_header.c` (`ff_flac_write_header`),
//! `libavcodec/flac.c` (`ff_flac_parse_streaminfo`) and
//! `libavformat/vorbis/comment/{reader,writer}.c`.

use oxmpeg_codec_flac_native::StreamInfo;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;

/// STREAMINFO metadata block (`FLAC_METADATA_TYPE_STREAMINFO`).
pub const METADATA_TYPE_STREAMINFO: u8 = 0;
/// PADDING metadata block.
pub const METADATA_TYPE_PADDING: u8 = 1;
/// APPLICATION metadata block.
pub const METADATA_TYPE_APPLICATION: u8 = 2;
/// SEEKTABLE metadata block.
pub const METADATA_TYPE_SEEKTABLE: u8 = 3;
/// VORBIS_COMMENT metadata block.
pub const METADATA_TYPE_VORBIS_COMMENT: u8 = 4;
/// CUESHEET metadata block.
pub const METADATA_TYPE_CUESHEET: u8 = 5;
/// PICTURE metadata block.
pub const METADATA_TYPE_PICTURE: u8 = 6;
/// Invalid metadata block type (`FLAC_METADATA_TYPE_INVALID`).
pub const METADATA_TYPE_INVALID: u8 = 127;

/// Size of the STREAMINFO metadata payload (`FLAC_STREAMINFO_SIZE`).
pub const STREAMINFO_SIZE: usize = 34;
/// Size of one SEEKTABLE entry (`SEEKPOINT_SIZE`).
pub const SEEKPOINT_SIZE: usize = 18;
/// Largest payload a metadata block header can express (24-bit length).
pub const MAX_METADATA_SIZE: usize = (1 << 24) - 1;

/// A parsed FLAC metadata block header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHeader {
    /// Last-metadata-block flag.
    pub last: bool,
    /// Block type.
    pub kind: u8,
    /// Payload size in bytes (24-bit).
    pub size: usize,
}

/// Parse a 4-byte metadata block header (`flac_parse_block_header`).
pub fn parse_block_header(buf: &[u8]) -> Option<BlockHeader> {
    if buf.len() < 4 {
        return None;
    }
    Some(BlockHeader {
        last: buf[0] & 0x80 != 0,
        kind: buf[0] & 0x7f,
        size: ((buf[1] as usize) << 16) | ((buf[2] as usize) << 8) | buf[3] as usize,
    })
}

/// Serialize a 4-byte metadata block header.
pub fn write_block_header(out: &mut [u8; 4], last: bool, kind: u8, size: usize) -> Result<()> {
    if size > MAX_METADATA_SIZE {
        return Err(Error::InvalidArgument);
    }
    out[0] = (if last { 0x80 } else { 0 }) | (kind & 0x7f);
    out[1] = (size >> 16) as u8;
    out[2] = (size >> 8) as u8;
    out[3] = size as u8;
    Ok(())
}

/// Pack a STREAMINFO payload into its 34-byte representation.
///
/// Layout (`ff_flac_write_header` writes it verbatim):
/// min/max blocksize (16+16), min/max framesize (24+24), sample rate (20),
/// channels-1 (3), bits per sample-1 (5), total samples (36), MD5 (128).
pub fn pack_streaminfo(si: &StreamInfo) -> [u8; STREAMINFO_SIZE] {
    let mut out = [0u8; STREAMINFO_SIZE];
    out[0..2].copy_from_slice(&si.min_blocksize.to_be_bytes());
    out[2..4].copy_from_slice(&si.max_blocksize.to_be_bytes());
    out[4] = (si.min_framesize >> 16) as u8;
    out[5] = (si.min_framesize >> 8) as u8;
    out[6] = si.min_framesize as u8;
    out[7] = (si.max_framesize >> 16) as u8;
    out[8] = (si.max_framesize >> 8) as u8;
    out[9] = si.max_framesize as u8;
    let packed: u64 = ((si.samplerate as u64 & 0xf_ffff) << 44)
        | (((si.channels.wrapping_sub(1)) as u64 & 0x7) << 41)
        | (((si.bps.wrapping_sub(1)) as u64 & 0x1f) << 36)
        | (si.samples & 0xf_ffff_ffff);
    out[10..18].copy_from_slice(&packed.to_be_bytes());
    out[18..34].copy_from_slice(&si.md5);
    out
}

/// Extract the STREAMINFO from demuxer extradata.
///
/// FFmpeg's `ff_flac_is_extradata_valid` accepts either the raw 34-byte
/// STREAMINFO payload or a full `fLaC` header followed by metadata blocks.
pub fn streaminfo_from_extradata(extradata: &[u8]) -> Option<StreamInfo> {
    if extradata.len() < STREAMINFO_SIZE {
        return None;
    }
    if &extradata[..4] == b"fLaC" {
        let mut pos = 4usize;
        loop {
            let header = parse_block_header(extradata.get(pos..)?)?;
            pos += 4;
            let payload = extradata.get(pos..pos.checked_add(header.size)?)?;
            if header.kind == METADATA_TYPE_STREAMINFO {
                if header.size != STREAMINFO_SIZE {
                    return None;
                }
                return StreamInfo::parse(payload).ok();
            }
            pos += header.size;
            if header.last {
                return None;
            }
        }
    }
    StreamInfo::parse(&extradata[..STREAMINFO_SIZE]).ok()
}

/// Parse a VORBIS_COMMENT payload into `metadata`.
///
/// Mirrors `ff_vorbis_comment_read`: the vendor string is skipped, keys keep
/// their original case, empty keys or values are ignored, and duplicate keys
/// are joined with `;` like `AV_DICT_APPEND` does.
pub fn parse_vorbis_comment(data: &[u8], metadata: &mut Metadata) {
    if data.len() < 8 {
        return;
    }
    let mut pos = 0usize;
    let vendor_len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    pos += 4;
    if data.len() - pos < vendor_len + 4 {
        return;
    }
    pos += vendor_len;
    let count = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    pos += 4;
    for _ in 0..count {
        if data.len() - pos < 4 {
            break;
        }
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if data.len() - pos < len {
            break;
        }
        let entry = &data[pos..pos + len];
        pos += len;
        let Some(eq) = entry.iter().position(|&b| b == b'=') else {
            continue;
        };
        if eq == 0 || eq + 1 == entry.len() {
            continue;
        }
        let key = String::from_utf8_lossy(&entry[..eq]).into_owned();
        let value = String::from_utf8_lossy(&entry[eq + 1..]).into_owned();
        match metadata.get(&key) {
            Some(old) => metadata.set(&key, format!("{old};{value}")),
            None => metadata.set(&key, value),
        }
    }
}

/// Serialize a VORBIS_COMMENT payload (`ff_vorbis_comment_write`).
pub fn write_vorbis_comment(vendor: &str, entries: &[(String, String)]) -> Result<Vec<u8>> {
    if vendor.len() > u32::MAX as usize || entries.len() > u32::MAX as usize {
        return Err(Error::InvalidArgument);
    }
    let mut out = Vec::with_capacity(64 + vendor.len());
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor.as_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (key, value) in entries {
        let len = key.len() + 1 + value.len();
        if len > u32::MAX as usize {
            return Err(Error::InvalidArgument);
        }
        out.extend_from_slice(&(len as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(b'=');
        out.extend_from_slice(value.as_bytes());
    }
    Ok(out)
}

/// FFmpeg's `ff_vorbis_comment_metadata_conv`: canonical Vorbis field name for
/// a generic metadata key, or `None` when the key is already canonical.
pub fn metadata_conv_key(key: &str) -> Option<&'static str> {
    match key.to_ascii_lowercase().as_str() {
        "album_artist" => Some("ALBUMARTIST"),
        "track" => Some("TRACKNUMBER"),
        "disc" => Some("DISCNUMBER"),
        "disc_subtitle" => Some("DISCSUBTITLE"),
        "comment" => Some("DESCRIPTION"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_streaminfo() -> StreamInfo {
        StreamInfo {
            min_blocksize: 4096,
            max_blocksize: 4608,
            min_framesize: 1234,
            max_framesize: 0x12345,
            samplerate: 44100,
            channels: 2,
            bps: 16,
            samples: 0x1_2345_6789,
            md5: [0xab; 16],
        }
    }

    #[test]
    fn streaminfo_pack_roundtrips() {
        let si = sample_streaminfo();
        let packed = pack_streaminfo(&si);
        let parsed = StreamInfo::parse(&packed).unwrap();
        assert_eq!(parsed.min_blocksize, si.min_blocksize);
        assert_eq!(parsed.max_blocksize, si.max_blocksize);
        assert_eq!(parsed.min_framesize, si.min_framesize);
        assert_eq!(parsed.max_framesize, si.max_framesize);
        assert_eq!(parsed.samplerate, si.samplerate);
        assert_eq!(parsed.channels, si.channels);
        assert_eq!(parsed.bps, si.bps);
        assert_eq!(parsed.samples, si.samples);
        assert_eq!(parsed.md5, si.md5);
    }

    #[test]
    fn extradata_accepts_raw_and_full_header() {
        let si = sample_streaminfo();
        let packed = pack_streaminfo(&si);
        assert_eq!(
            streaminfo_from_extradata(&packed).unwrap().samplerate,
            44100
        );

        let mut full = b"fLaC".to_vec();
        full.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
        full.extend_from_slice(&packed);
        full.extend_from_slice(&[0x81, 0x00, 0x00, 0x08]);
        full.extend_from_slice(&[0u8; 8]);
        assert_eq!(streaminfo_from_extradata(&full).unwrap().samplerate, 44100);
        assert!(streaminfo_from_extradata(&[0u8; 8]).is_none());
    }

    #[test]
    fn block_header_roundtrips() {
        let mut buf = [0u8; 4];
        write_block_header(&mut buf, true, METADATA_TYPE_VORBIS_COMMENT, 0x123456).unwrap();
        assert_eq!(
            parse_block_header(&buf),
            Some(BlockHeader {
                last: true,
                kind: METADATA_TYPE_VORBIS_COMMENT,
                size: 0x123456
            })
        );
    }

    #[test]
    fn vorbis_comment_roundtrips_and_joins_duplicates() {
        let entries = vec![
            ("ARTIST".to_string(), "A".to_string()),
            ("TITLE".to_string(), "T".to_string()),
        ];
        let payload = write_vorbis_comment("oxmpeg", &entries).unwrap();

        let mut metadata = Metadata::new();
        parse_vorbis_comment(&payload, &mut metadata);
        assert_eq!(metadata.get("ARTIST"), Some("A"));
        assert_eq!(metadata.get("title"), Some("T"));

        let dup = write_vorbis_comment(
            "v",
            &[
                ("X".to_string(), "1".to_string()),
                ("X".to_string(), "2".to_string()),
            ],
        )
        .unwrap();
        let mut metadata = Metadata::new();
        parse_vorbis_comment(&dup, &mut metadata);
        assert_eq!(metadata.get("X"), Some("1;2"));
    }

    #[test]
    fn vorbis_comment_ignores_malformed_entries() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_le_bytes()); // empty vendor
        payload.extend_from_slice(&3u32.to_le_bytes());
        for entry in [&b"=v"[..], b"k=", b"K=v"] {
            payload.extend_from_slice(&(entry.len() as u32).to_le_bytes());
            payload.extend_from_slice(entry);
        }
        let mut metadata = Metadata::new();
        parse_vorbis_comment(&payload, &mut metadata);
        assert_eq!(metadata.len(), 1);
        assert_eq!(metadata.get("K"), Some("v"));
    }

    #[test]
    fn metadata_key_conversion() {
        assert_eq!(metadata_conv_key("album_artist"), Some("ALBUMARTIST"));
        assert_eq!(metadata_conv_key("Track"), Some("TRACKNUMBER"));
        assert_eq!(metadata_conv_key("title"), None);
    }
}
