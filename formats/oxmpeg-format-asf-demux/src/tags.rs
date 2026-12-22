//! Codec tag tables and metadata conversion for ASF, translated from
//! FFmpeg's `libavformat/riff.c` and `libavformat/asf.c`.
//!
//! Only tags whose codec has an `oxmpeg_core::codec_id::CodecId` variant are
//! listed; unknown tags map to `CodecId::None` exactly as FFmpeg leaves the
//! codec ID unset.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::metadata::Metadata;

/// Map a WAVE format tag to a `CodecId` (`ff_wav_codec_get_id()`).
pub fn wav_tag_to_codec_id(tag: u16, bits: u32) -> CodecId {
    match tag {
        // WAVE_FORMAT_PCM: ff_get_pcm_codec_id(bps, 0, 0, ~1)
        0x0001 => match bits {
            8 => CodecId::PcmU8,
            16 => CodecId::PcmS16le,
            24 => CodecId::PcmS24le,
            32 => CodecId::PcmS32le,
            _ => CodecId::None,
        },
        // WAVE_FORMAT_IEEE_FLOAT
        0x0003 => match bits {
            32 => CodecId::PcmF32le,
            64 => CodecId::PcmF64le,
            _ => CodecId::None,
        },
        0x0002 => CodecId::AdpcmMs,
        0x0006 => CodecId::PcmAlaw,
        0x0007 => CodecId::PcmMulaw,
        0x0011 => CodecId::AdpcmImaWav,
        0x0050 => CodecId::Mp2,
        0x0055 => CodecId::Mp3,
        0x00ff => CodecId::Aac,
        0x0160 => CodecId::Wmav1,
        0x0161 => CodecId::Wmav2,
        0x2000 => CodecId::Ac3,
        _ => CodecId::None,
    }
}

/// Map a BITMAPINFOHEADER compression fourcc to a `CodecId`
/// (`ff_codec_get_id(ff_codec_bmp_tags, tag)`), restricted to the codecs
/// Oxmpeg knows.
pub fn bmp_tag_to_codec_id(tag: u32) -> CodecId {
    match &tag.to_le_bytes() {
        b"WMV1" => CodecId::Wmv1,
        b"WMV2" => CodecId::Wmv2,
        b"WMV3" => CodecId::Wmv3,
        b"WVC1" | b"WMVA" => CodecId::Vc1,
        b"H264" | b"h264" | b"X264" | b"x264" | b"avc1" | b"DAVC" | b"SMV2" | b"VSSH" | b"Q264"
        | b"V264" | b"GAVC" | b"UMSV" | b"tshd" | b"INMC" => CodecId::H264,
        b"HEVC" => CodecId::Hevc,
        b"FMP4" | b"DIVX" | b"DX50" | b"XVID" | b"MP4S" | b"M4S2" | b"ZMP4" | b"DIV1" | b"BLZ0"
        | b"mp4v" | b"UMP4" | b"WV1F" | b"SEDG" | b"RMP4" | b"3IV2" | b"WAWV" | b"FFDS"
        | b"FVFW" | b"DCOD" | b"MVXM" | b"PM4V" | b"SMP4" | b"DXGM" | b"VIDM" | b"M4T3"
        | b"GEOX" | b"G264" => CodecId::Mpeg4,
        b"MJPG" => CodecId::Mjpeg,
        _ => CodecId::None,
    }
}

/// `ff_asf_metadata_conv`: ASF tag name -> generic metadata key.
pub const METADATA_CONV: &[(&str, &str)] = &[
    ("WM/AlbumArtist", "album_artist"),
    ("WM/AlbumTitle", "album"),
    ("Author", "artist"),
    ("Description", "comment"),
    ("WM/Composer", "composer"),
    ("WM/EncodedBy", "encoded_by"),
    ("WM/EncodingSettings", "encoder"),
    ("WM/Genre", "genre"),
    ("WM/Language", "language"),
    ("WM/OriginalFilename", "filename"),
    ("WM/PartOfSet", "disc"),
    // SetSubTitle can be found in this mapping:
    // https://learn.microsoft.com/en-gb/windows/win32/wmformat/id3-tag-support
    ("WM/SetSubTitle", "disc_subtitle"),
    ("WM/Publisher", "publisher"),
    ("WM/Tool", "encoder"),
    ("WM/TrackNumber", "track"),
    ("WM/MediaStationCallSign", "service_provider"),
    ("WM/MediaStationName", "service_name"),
    //  ("Year"               , "date"        ) TODO: conversion year<->date
];

/// Apply [`METADATA_CONV`] to a metadata dictionary (`ff_metadata_conv`).
///
/// The native key is kept and the generic key is added, matching
/// `metadata_conv()` in libavformat/metadata.c.
pub fn convert_metadata(metadata: &mut Metadata) {
    for &(native, generic) in METADATA_CONV {
        if let Some(value) = metadata.get(native) {
            let value = value.to_string();
            metadata.set(generic, value);
        }
    }
}
