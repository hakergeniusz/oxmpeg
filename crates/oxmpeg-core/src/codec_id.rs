/// Codec identifier, matching FFmpeg's AVCodecID discriminants for the
/// codecs we care about. Extend as needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CodecId {
    None = 0,

    // Video codecs
    Mpeg1video = 1,
    Mpeg2video = 2,
    H261 = 3,
    H263 = 4,
    Rv10 = 5,
    Rv20 = 6,
    Mjpeg = 7,
    Mpeg4 = 12,
    Wmv1 = 17, // AV_CODEC_ID_WMV1
    Wmv2 = 18, // AV_CODEC_ID_WMV2
    Rawvideo = 13,
    H264 = 27,
    Theora = 30,    // AV_CODEC_ID_THEORA
    Vp8 = 139,      // AV_CODEC_ID_VP8
    Vp9 = 167,      // AV_CODEC_ID_VP9
    Webp = 171,     // AV_CODEC_ID_WEBP
    WebpAnim = 273, // AV_CODEC_ID_WEBP_ANIM
    Hevc = 173,     // AV_CODEC_ID_HEVC
    Av1 = 225,      // AV_CODEC_ID_AV1
    Ffv1 = 33,      // AV_CODEC_ID_FFV1
    Vc1 = 70,       // AV_CODEC_ID_VC1
    Wmv3 = 71,      // AV_CODEC_ID_WMV3
    Prores = 147,   // AV_CODEC_ID_PRORES
    JpegXl = 255,   // AV_CODEC_ID_JPEGXL
    Png = 61,       // AV_CODEC_ID_PNG (FFmpeg codec_id.h positional enum)
    Tiff = 96,      // AV_CODEC_ID_TIFF (right before AV_CODEC_ID_GIF)
    Bmp = 78,       // AV_CODEC_ID_BMP
    Gif = 97,       // AV_CODEC_ID_GIF
    Apng = 207,     // AV_CODEC_ID_APNG (verified against system libavcodec)

    // Audio codecs — start at 0x10000 per FFmpeg
    PcmS16le = 0x10000,
    PcmS16be = 0x10001,
    PcmU16le = 0x10002,
    PcmU16be = 0x10003,
    PcmS8 = 0x10004,
    PcmU8 = 0x10005,
    PcmMulaw = 0x10006,
    PcmAlaw = 0x10007,
    PcmS32le = 0x10008,
    PcmS32be = 0x10009,
    PcmU32le = 0x1000A,
    PcmU32be = 0x1000B,
    PcmS24le = 0x1000C,
    PcmS24be = 0x1000D,
    PcmU24le = 0x1000E,
    PcmU24be = 0x1000F,
    PcmDvd = 0x10013,
    PcmF32be = 0x10014,
    PcmF32le = 0x10015,
    PcmF64be = 0x10016,
    PcmF64le = 0x10017,
    PcmDvda = 0x10025,

    // ADPCM codecs — start at 0x11000 per FFmpeg
    AdpcmImaWav = 0x11001,
    AdpcmMs = 0x11006,

    Mp1 = 0x1502A,
    Mp2 = 0x15000,
    Mp3 = 0x15001,
    Aac = 0x15002,
    Wmav1 = 0x15007, // AV_CODEC_ID_WMAV1
    Wmav2 = 0x15008, // AV_CODEC_ID_WMAV2
    Ac3 = 0x15003,
    Dts = 0x15004,
    Eac3 = 0x15028,
    Vorbis = 0x15005,
    Flac = 0x1500C,
    Alac = 0x15010,
    Tta = 0x15016, // AV_CODEC_ID_TTA
    Mlp = 0x1501d,
    WavPack = 0x15019,
    Speex = 0x15023,
    TrueHd = 0x1502c,
    Opus = 0x1503C,

    // Subtitle codecs — start at 0x17000
    SubDvdSubtitle = 0x17000,
    SubDvbSubtitle = 0x17001,
    SubText = 0x17002,
    SubXsub = 0x17003,
    SubSsa = 0x17004,
    SubMovText = 0x17005,
    SubPgs = 0x17006, // AV_CODEC_ID_HDMV_PGS_SUBTITLE
    SubSrt = 0x17008,
    SubEia608 = 0x1700A, // AV_CODEC_ID_EIA_608
    SubWebvtt = 0x17012,
    SubHdmvText = 0x17017, // AV_CODEC_ID_HDMV_TEXT_SUBTITLE
    SubTtml = 0x17018,     // AV_CODEC_ID_TTML
    // oxmpeg extension: FFmpeg routes CEA-708 through its EIA-608 caption
    // decoder, so it has no id of its own. FFmpeg's last subtitle id is
    // IVTV_VBI (0x1701A) and DvdNav already takes 0x1701B here, so CEA-708
    // takes the next free value 0x1701C.
    SubCea708 = 0x1701C,

    // Dummy codec for streams carrying only metadata (ffmetadata demuxer).
    Ffmetadata = 0x21000, // AV_CODEC_ID_FFMETADATA
    DvdNav = 0x1701b,     // AV_CODEC_ID_DVD_NAV
}

impl CodecId {
    pub fn name(self) -> &'static str {
        match self {
            CodecId::None => "none",
            CodecId::Mpeg1video => "mpeg1video",
            CodecId::Mpeg2video => "mpeg2video",
            CodecId::H261 => "h261",
            CodecId::H263 => "h263",
            CodecId::Rv10 => "rv10",
            CodecId::Rv20 => "rv20",
            CodecId::Mjpeg => "mjpeg",
            CodecId::Mpeg4 => "mpeg4",
            CodecId::Wmv1 => "wmv1",
            CodecId::Wmv2 => "wmv2",
            CodecId::Rawvideo => "rawvideo",
            CodecId::H264 => "h264",
            CodecId::Theora => "theora",
            CodecId::Vp8 => "vp8",
            CodecId::Vp9 => "vp9",
            CodecId::Webp => "webp",
            CodecId::WebpAnim => "webp_anim",
            CodecId::Av1 => "av1",
            CodecId::Hevc => "hevc",
            CodecId::Ffv1 => "ffv1",
            CodecId::Vc1 => "vc1",
            CodecId::Wmv3 => "wmv3",
            CodecId::Prores => "prores",
            CodecId::JpegXl => "jpegxl",
            CodecId::Png => "png",
            CodecId::Tiff => "tiff",
            CodecId::Bmp => "bmp",
            CodecId::Gif => "gif",
            CodecId::Apng => "apng",
            CodecId::PcmS16le => "pcm_s16le",
            CodecId::PcmS16be => "pcm_s16be",
            CodecId::PcmU16le => "pcm_u16le",
            CodecId::PcmU16be => "pcm_u16be",
            CodecId::PcmS8 => "pcm_s8",
            CodecId::PcmU8 => "pcm_u8",
            CodecId::PcmMulaw => "pcm_mulaw",
            CodecId::PcmAlaw => "pcm_alaw",
            CodecId::PcmS32le => "pcm_s32le",
            CodecId::PcmS32be => "pcm_s32be",
            CodecId::PcmU32le => "pcm_u32le",
            CodecId::PcmU32be => "pcm_u32be",
            CodecId::PcmS24le => "pcm_s24le",
            CodecId::PcmS24be => "pcm_s24be",
            CodecId::PcmU24le => "pcm_u24le",
            CodecId::PcmU24be => "pcm_u24be",
            CodecId::PcmF32le => "pcm_f32le",
            CodecId::PcmF32be => "pcm_f32be",
            CodecId::PcmF64le => "pcm_f64le",
            CodecId::PcmF64be => "pcm_f64be",
            CodecId::PcmDvd => "pcm_dvd",
            CodecId::PcmDvda => "pcm_dvda",
            CodecId::AdpcmImaWav => "adpcm_ima_wav",
            CodecId::AdpcmMs => "adpcm_ms",
            CodecId::Mp1 => "mp1",
            CodecId::Mp2 => "mp2",
            CodecId::Mp3 => "mp3",
            CodecId::Aac => "aac",
            CodecId::Wmav1 => "wmav1",
            CodecId::Wmav2 => "wmav2",
            CodecId::Ac3 => "ac3",
            CodecId::Dts => "dts",
            CodecId::Eac3 => "eac3",
            CodecId::Mlp => "mlp",
            CodecId::TrueHd => "truehd",
            CodecId::Vorbis => "vorbis",
            CodecId::Flac => "flac",
            CodecId::Alac => "alac",
            CodecId::Tta => "tta",
            CodecId::WavPack => "wavpack",
            CodecId::Opus => "opus",
            CodecId::Speex => "speex",
            CodecId::SubDvdSubtitle => "dvd_subtitle",
            CodecId::SubDvbSubtitle => "dvb_subtitle",
            CodecId::SubText => "text",
            CodecId::SubXsub => "xsub",
            CodecId::SubSsa => "ssa",
            CodecId::SubMovText => "mov_text",
            CodecId::SubPgs => "hdmv_pgs_subtitle",
            CodecId::SubSrt => "srt",
            CodecId::SubEia608 => "eia_608",
            CodecId::SubWebvtt => "webvtt",
            CodecId::SubHdmvText => "hdmv_text_subtitle",
            CodecId::SubTtml => "ttml",
            CodecId::SubCea708 => "cea708",
            CodecId::Ffmetadata => "ffmetadata",
            CodecId::DvdNav => "dvd_nav",
        }
    }

    /// Look up a codec ID by its string name (inverse of `name()`).
    /// Also accepts common aliases (e.g. "libx264" -> H264, "libvpx-vp9" -> Vp9).
    pub fn from_name(name: &str) -> Option<Self> {
        // Check canonical names first (same strings as name() returns).
        let id = match name {
            "none" => Self::None,
            "mpeg1video" => Self::Mpeg1video,
            "mpeg2video" => Self::Mpeg2video,
            "h261" => Self::H261,
            "h263" => Self::H263,
            "rv10" => Self::Rv10,
            "rv20" => Self::Rv20,
            "mjpeg" | "jpeg" => Self::Mjpeg,
            "mpeg4" => Self::Mpeg4,
            "wmv1" => Self::Wmv1,
            "wmv2" => Self::Wmv2,
            "rawvideo" => Self::Rawvideo,
            "h264" | "libx264" | "libx264rgb" => Self::H264,
            "theora" => Self::Theora,
            "vp8" | "libvpx" => Self::Vp8,
            "vp9" | "libvpx-vp9" => Self::Vp9,
            "webp" => Self::Webp,
            "webp_anim" => Self::WebpAnim,
            "av1" | "libaom-av1" | "librav1e" | "libsvtav1" => Self::Av1,
            "hevc" | "h265" | "libx265" => Self::Hevc,
            "ffv1" => Self::Ffv1,
            "vc1" => Self::Vc1,
            "wmv3" => Self::Wmv3,
            "prores" => Self::Prores,
            "jpegxl" | "libjxl" | "jxl" => Self::JpegXl,
            "png" => Self::Png,
            "tiff" | "tif" => Self::Tiff,
            "bmp" => Self::Bmp,
            "gif" => Self::Gif,
            "apng" => Self::Apng,
            "pcm_s16le" => Self::PcmS16le,
            "pcm_s16be" => Self::PcmS16be,
            "pcm_u16le" => Self::PcmU16le,
            "pcm_u16be" => Self::PcmU16be,
            "pcm_s8" => Self::PcmS8,
            "pcm_u8" => Self::PcmU8,
            "pcm_mulaw" => Self::PcmMulaw,
            "pcm_alaw" => Self::PcmAlaw,
            "pcm_s32le" => Self::PcmS32le,
            "pcm_s32be" => Self::PcmS32be,
            "pcm_u32le" => Self::PcmU32le,
            "pcm_u32be" => Self::PcmU32be,
            "pcm_s24le" => Self::PcmS24le,
            "pcm_s24be" => Self::PcmS24be,
            "pcm_u24le" => Self::PcmU24le,
            "pcm_u24be" => Self::PcmU24be,
            "pcm_f32le" => Self::PcmF32le,
            "pcm_f32be" => Self::PcmF32be,
            "pcm_f64le" => Self::PcmF64le,
            "pcm_f64be" => Self::PcmF64be,
            "pcm_dvd" => Self::PcmDvd,
            "pcm_dvda" => Self::PcmDvda,
            "adpcm_ima_wav" => Self::AdpcmImaWav,
            "adpcm_ms" => Self::AdpcmMs,
            "mp1" => Self::Mp1,
            "mp2" => Self::Mp2,
            "mp3" | "libmp3lame" => Self::Mp3,
            "aac" | "libfdk_aac" => Self::Aac,
            "wmav1" => Self::Wmav1,
            "wmav2" => Self::Wmav2,
            "ac3" => Self::Ac3,
            "dts" => Self::Dts,
            "eac3" => Self::Eac3,
            "mlp" => Self::Mlp,
            "truehd" => Self::TrueHd,
            "vorbis" | "libvorbis" => Self::Vorbis,
            "flac" => Self::Flac,
            "alac" => Self::Alac,
            "tta" => Self::Tta,
            "wavpack" => Self::WavPack,
            "opus" | "libopus" => Self::Opus,
            "speex" | "libspeex" => Self::Speex,
            "dvd_subtitle" => Self::SubDvdSubtitle,
            "dvb_subtitle" => Self::SubDvbSubtitle,
            "text" => Self::SubText,
            "xsub" => Self::SubXsub,
            "ssa" | "ass" => Self::SubSsa,
            "mov_text" => Self::SubMovText,
            "hdmv_pgs_subtitle" | "pgs" => Self::SubPgs,
            "srt" | "subrip" => Self::SubSrt,
            "eia_608" | "cea608" | "cc608" => Self::SubEia608,
            "webvtt" => Self::SubWebvtt,
            "hdmv_text_subtitle" | "hdmv_text" => Self::SubHdmvText,
            "ttml" => Self::SubTtml,
            "cea708" | "dtvcc" => Self::SubCea708,
            "ffmetadata" => Self::Ffmetadata,
            "dvd_nav" => Self::DvdNav,
            _ => return None,
        };
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::CodecId;

    #[test]
    fn names_round_trip() {
        let all = [
            CodecId::None,
            CodecId::Mpeg1video,
            CodecId::Mpeg2video,
            CodecId::H261,
            CodecId::H263,
            CodecId::Rv10,
            CodecId::Rv20,
            CodecId::Mjpeg,
            CodecId::Mpeg4,
            CodecId::Wmv1,
            CodecId::Wmv2,
            CodecId::Rawvideo,
            CodecId::H264,
            CodecId::Theora,
            CodecId::Vp8,
            CodecId::Vp9,
            CodecId::Webp,
            CodecId::WebpAnim,
            CodecId::Hevc,
            CodecId::Av1,
            CodecId::Ffv1,
            CodecId::Vc1,
            CodecId::Wmv3,
            CodecId::Prores,
            CodecId::JpegXl,
            CodecId::Png,
            CodecId::Tiff,
            CodecId::Bmp,
            CodecId::Gif,
            CodecId::Apng,
            CodecId::PcmS16le,
            CodecId::PcmS16be,
            CodecId::PcmU16le,
            CodecId::PcmU16be,
            CodecId::PcmS8,
            CodecId::PcmU8,
            CodecId::PcmMulaw,
            CodecId::PcmAlaw,
            CodecId::PcmS32le,
            CodecId::PcmS32be,
            CodecId::PcmU32le,
            CodecId::PcmU32be,
            CodecId::PcmS24le,
            CodecId::PcmS24be,
            CodecId::PcmU24le,
            CodecId::PcmU24be,
            CodecId::PcmF32be,
            CodecId::PcmF32le,
            CodecId::PcmF64be,
            CodecId::PcmF64le,
            CodecId::PcmDvd,
            CodecId::PcmDvda,
            CodecId::AdpcmImaWav,
            CodecId::AdpcmMs,
            CodecId::Mp1,
            CodecId::Mp2,
            CodecId::Mp3,
            CodecId::Aac,
            CodecId::Wmav1,
            CodecId::Wmav2,
            CodecId::Ac3,
            CodecId::Dts,
            CodecId::Eac3,
            CodecId::Mlp,
            CodecId::TrueHd,
            CodecId::Vorbis,
            CodecId::Flac,
            CodecId::Alac,
            CodecId::Tta,
            CodecId::WavPack,
            CodecId::Opus,
            CodecId::Speex,
            CodecId::SubDvdSubtitle,
            CodecId::SubDvbSubtitle,
            CodecId::SubText,
            CodecId::SubXsub,
            CodecId::SubSsa,
            CodecId::SubMovText,
            CodecId::SubPgs,
            CodecId::SubSrt,
            CodecId::SubEia608,
            CodecId::SubWebvtt,
            CodecId::SubHdmvText,
            CodecId::SubTtml,
            CodecId::SubCea708,
            CodecId::Ffmetadata,
            CodecId::DvdNav,
        ];
        for id in all {
            assert_eq!(
                CodecId::from_name(id.name()),
                Some(id),
                "name {:?} must round-trip",
                id.name()
            );
        }
    }

    #[test]
    fn tiff_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_TIFF sits directly before AV_CODEC_ID_GIF in
        // codec_id.h; oxmpeg pins GIF at 97.
        assert_eq!(CodecId::Tiff as u32, 96);
        assert_eq!(CodecId::Tiff.name(), "tiff");
        assert_eq!(CodecId::from_name("tiff"), Some(CodecId::Tiff));
        assert_eq!(CodecId::from_name("tif"), Some(CodecId::Tiff));
    }

    #[test]
    fn wmv_wma_match_ffmpeg_avcodec_id() {
        // Values from libavcodec/codec_id.h (FFmpeg 6.1 source tree):
        // AV_CODEC_ID_WMV1/WMV2 follow AV_CODEC_ID_MSMPEG4V3 in the video
        // block; AV_CODEC_ID_WMAV1/WMAV2 follow AV_CODEC_ID_MP3.
        assert_eq!(CodecId::Wmv1 as u32, 17);
        assert_eq!(CodecId::Wmv2 as u32, 18);
        assert_eq!(CodecId::Wmav1 as u32, 0x15007);
        assert_eq!(CodecId::Wmav2 as u32, 0x15008);
    }

    #[test]
    fn webp_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_WEBP follows AV_CODEC_ID_G2M after VP9 in codec_id.h.
        assert_eq!(CodecId::Webp as u32, 171);
        assert_eq!(CodecId::Webp.name(), "webp");
        assert_eq!(CodecId::from_name("webp"), Some(CodecId::Webp));
    }

    #[test]
    fn webp_anim_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_WEBP_ANIM per libavcodec/codec_id.h (verified against
        // the installed libavcodec headers).
        assert_eq!(CodecId::WebpAnim as u32, 273);
        assert_eq!(CodecId::WebpAnim.name(), "webp_anim");
        assert_eq!(CodecId::from_name("webp_anim"), Some(CodecId::WebpAnim));
    }

    #[test]
    fn pgs_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_HDMV_PGS_SUBTITLE is the 7th entry of the subtitle block
        // that starts at AV_CODEC_ID_FIRST_SUBTITLE = 0x17000.
        assert_eq!(CodecId::SubPgs as u32, 0x17006);
        assert_eq!(CodecId::SubPgs.name(), "hdmv_pgs_subtitle");
    }

    #[test]
    fn hdmv_text_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_HDMV_TEXT_SUBTITLE sits directly before
        // AV_CODEC_ID_TTML (0x17018) in codec_id.h.
        assert_eq!(CodecId::SubHdmvText as u32, 0x17017);
        assert_eq!(CodecId::SubHdmvText.name(), "hdmv_text_subtitle");
        assert_eq!(
            CodecId::from_name("hdmv_text_subtitle"),
            Some(CodecId::SubHdmvText)
        );
    }

    #[test]
    fn ttml_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_TTML sits after HDMV_TEXT_SUBTITLE in the subtitle
        // block that starts at AV_CODEC_ID_FIRST_SUBTITLE = 0x17000.
        assert_eq!(CodecId::SubTtml as u32, 0x17018);
        assert_eq!(CodecId::SubTtml.name(), "ttml");
        assert_eq!(CodecId::from_name("ttml"), Some(CodecId::SubTtml));
    }

    #[test]
    fn closed_caption_codec_ids() {
        // AV_CODEC_ID_EIA_608 is the 11th entry of the subtitle block that
        // starts at AV_CODEC_ID_FIRST_SUBTITLE = 0x17000.
        assert_eq!(CodecId::SubEia608 as u32, 0x1700A);
        assert_eq!(CodecId::SubEia608.name(), "eia_608");
        assert_eq!(CodecId::from_name("eia_608"), Some(CodecId::SubEia608));
        assert_eq!(CodecId::from_name("cea608"), Some(CodecId::SubEia608));
        // CEA-708 has no FFmpeg id; 0x1701B is DvdNav in this enum.
        assert_eq!(CodecId::SubCea708 as u32, 0x1701C);
        assert_eq!(CodecId::SubCea708.name(), "cea708");
        assert_eq!(CodecId::from_name("dtvcc"), Some(CodecId::SubCea708));
    }

    #[test]
    fn jpegxl_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_JPEGXL = 255 in current FFmpeg (libavcodec/codec_id.h,
        // verified by compiling against the system header). The neighbouring
        // WebP slot (170) is deliberately not claimed here.
        assert_eq!(CodecId::JpegXl as u32, 255);
        assert_eq!(CodecId::JpegXl.name(), "jpegxl");
        assert_eq!(CodecId::from_name("libjxl"), Some(CodecId::JpegXl));
        assert_eq!(CodecId::from_name("jxl"), Some(CodecId::JpegXl));
    }

    #[test]
    fn apng_matches_ffmpeg_avcodec_id() {
        // AV_CODEC_ID_APNG = 207 (libavcodec/codec_id.h, between SMVJPEG and
        // DAALA), verified by compiling against the system header.
        assert_eq!(CodecId::Apng as u32, 207);
        assert_eq!(CodecId::Apng.name(), "apng");
        assert_eq!(CodecId::from_name("apng"), Some(CodecId::Apng));
    }

    #[test]
    fn pgs_accepts_short_alias() {
        assert_eq!(CodecId::from_name("pgs"), Some(CodecId::SubPgs));
        assert_eq!(
            CodecId::from_name("hdmv_pgs_subtitle"),
            Some(CodecId::SubPgs)
        );
    }
}
