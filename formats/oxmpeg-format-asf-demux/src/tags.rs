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

/// RFC 1766 primary language tag -> ISO 639-2/B bibliographic code.
///
/// Mirrors FFmpeg's `ff_convert_lang_to(primary, AV_LANG_ISO639_2_BIBL)` from
/// `libavformat/avlanguage.c`. The two-letter RFC 1766 primary tag (country
/// code ignored) is looked up in the ISO 639-1 table and mapped to its
/// three-letter bibliographic equivalent (e.g. `"en"` -> `"eng"`,
/// `"de"` -> `"ger"`). Returns `None` when FFmpeg has no equivalent for the
/// code; the caller must then not set the `language` metadata, matching
/// FFmpeg's `if (iso6392)` guard in `asf_read_header`.
///
/// The table is generated from FFmpeg's `lang_table`
/// (`libavformat/avlanguage.c`) and is sorted by the two-letter code.
/// Comparison is case-sensitive like FFmpeg's `strcmp`-based `bsearch`.
pub fn rfc1766_to_iso639_2(primary: &str) -> Option<String> {
    ISO639_1_TO_BIBL
        .iter()
        .find(|(two, _)| two.as_bytes() == primary.as_bytes())
        .map(|(_, three)| three.to_string())
}

/// ISO 639-1 (two-letter) -> ISO 639-2/B bibliographic (three-letter) codes,
/// generated from FFmpeg's `ff_iso639_lang_bibliographic`/`lang_table`.
const ISO639_1_TO_BIBL: &[(&str, &str)] = &[
    ("aa", "aar"),
    ("ab", "abk"),
    ("ae", "ave"),
    ("af", "afr"),
    ("ak", "aka"),
    ("am", "amh"),
    ("an", "arg"),
    ("ar", "ara"),
    ("as", "asm"),
    ("av", "ava"),
    ("ay", "aym"),
    ("az", "aze"),
    ("ba", "bak"),
    ("be", "bel"),
    ("bg", "bul"),
    ("bh", "bih"),
    ("bi", "bis"),
    ("bm", "bam"),
    ("bn", "ben"),
    ("bo", "tib"),
    ("br", "bre"),
    ("bs", "bos"),
    ("ca", "cat"),
    ("ce", "che"),
    ("ch", "cha"),
    ("co", "cos"),
    ("cr", "cre"),
    ("cs", "cze"),
    ("cu", "chu"),
    ("cv", "chv"),
    ("cy", "wel"),
    ("da", "dan"),
    ("de", "ger"),
    ("dv", "div"),
    ("dz", "dzo"),
    ("ee", "ewe"),
    ("el", "gre"),
    ("en", "eng"),
    ("eo", "epo"),
    ("es", "spa"),
    ("et", "est"),
    ("eu", "baq"),
    ("fa", "per"),
    ("ff", "ful"),
    ("fi", "fin"),
    ("fj", "fij"),
    ("fo", "fao"),
    ("fr", "fre"),
    ("fy", "fry"),
    ("ga", "gle"),
    ("gd", "gla"),
    ("gl", "glg"),
    ("gn", "grn"),
    ("gu", "guj"),
    ("gv", "glv"),
    ("ha", "hau"),
    ("he", "heb"),
    ("hi", "hin"),
    ("ho", "hmo"),
    ("hr", "hrv"),
    ("ht", "hat"),
    ("hu", "hun"),
    ("hy", "arm"),
    ("hz", "her"),
    ("ia", "ina"),
    ("id", "ind"),
    ("ie", "ile"),
    ("ig", "ibo"),
    ("ii", "iii"),
    ("ik", "ipk"),
    ("in", "ind"),
    ("io", "ido"),
    ("is", "ice"),
    ("it", "ita"),
    ("iu", "iku"),
    ("iw", "heb"),
    ("ja", "jpn"),
    ("ji", "yid"),
    ("jv", "jav"),
    ("jw", "jav"),
    ("ka", "geo"),
    ("kg", "kon"),
    ("ki", "kik"),
    ("kj", "kua"),
    ("kk", "kaz"),
    ("kl", "kal"),
    ("km", "khm"),
    ("kn", "kan"),
    ("ko", "kor"),
    ("kr", "kau"),
    ("ks", "kas"),
    ("ku", "kur"),
    ("kv", "kom"),
    ("kw", "cor"),
    ("ky", "kir"),
    ("la", "lat"),
    ("lb", "ltz"),
    ("lg", "lug"),
    ("li", "lim"),
    ("ln", "lin"),
    ("lo", "lao"),
    ("lt", "lit"),
    ("lu", "lub"),
    ("lv", "lav"),
    ("mg", "mlg"),
    ("mh", "mah"),
    ("mi", "mao"),
    ("mk", "mac"),
    ("ml", "mal"),
    ("mn", "mon"),
    ("mo", "rum"),
    ("mr", "mar"),
    ("ms", "may"),
    ("mt", "mlt"),
    ("my", "bur"),
    ("na", "nau"),
    ("nb", "nob"),
    ("nd", "nde"),
    ("ne", "nep"),
    ("ng", "ndo"),
    ("nl", "dut"),
    ("nn", "nno"),
    ("no", "nor"),
    ("nr", "nbl"),
    ("nv", "nav"),
    ("ny", "nya"),
    ("oc", "oci"),
    ("oj", "oji"),
    ("om", "orm"),
    ("or", "ori"),
    ("os", "oss"),
    ("pa", "pan"),
    ("pi", "pli"),
    ("pl", "pol"),
    ("ps", "pus"),
    ("pt", "por"),
    ("qu", "que"),
    ("rm", "roh"),
    ("rn", "run"),
    ("ro", "rum"),
    ("ru", "rus"),
    ("rw", "kin"),
    ("sa", "san"),
    ("sc", "srd"),
    ("sd", "snd"),
    ("se", "sme"),
    ("sg", "sag"),
    ("si", "sin"),
    ("sk", "slo"),
    ("sl", "slv"),
    ("sm", "smo"),
    ("sn", "sna"),
    ("so", "som"),
    ("sq", "alb"),
    ("sr", "srp"),
    ("ss", "ssw"),
    ("st", "sot"),
    ("su", "sun"),
    ("sv", "swe"),
    ("sw", "swa"),
    ("ta", "tam"),
    ("te", "tel"),
    ("tg", "tgk"),
    ("th", "tha"),
    ("ti", "tir"),
    ("tk", "tuk"),
    ("tl", "tgl"),
    ("tn", "tsn"),
    ("to", "ton"),
    ("tr", "tur"),
    ("ts", "tso"),
    ("tt", "tat"),
    ("tw", "twi"),
    ("ty", "tah"),
    ("ug", "uig"),
    ("uk", "ukr"),
    ("ur", "urd"),
    ("uz", "uzb"),
    ("ve", "ven"),
    ("vi", "vie"),
    ("vo", "vol"),
    ("wa", "wln"),
    ("wo", "wol"),
    ("xh", "xho"),
    ("yi", "yid"),
    ("yo", "yor"),
    ("za", "zha"),
    ("zh", "chi"),
    ("zu", "zul"),
];
