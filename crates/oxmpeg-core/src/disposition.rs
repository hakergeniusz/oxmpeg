//! Stream disposition flags, mirroring FFmpeg's `AV_DISPOSITION_*`
//! (libavformat/avformat.h).

use bitflags::bitflags;

bitflags! {
    /// Properties of a stream that hint how players should treat it.
    ///
    /// The attached-picture flag marks cover art: a video stream whose single
    /// packet is a still image (JPEG, PNG, ...) rather than timed video.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Disposition: u32 {
        const DEFAULT          = 1 << 0;
        const DUB              = 1 << 1;
        const ORIGINAL         = 1 << 2;
        const COMMENT          = 1 << 3;
        const LYRICS           = 1 << 4;
        const KARAOKE          = 1 << 5;
        const FORCED           = 1 << 6;
        const HEARING_IMPAIRED = 1 << 7;
        const VISUAL_IMPAIRED  = 1 << 8;
        const CLEAN_EFFECTS    = 1 << 9;
        /// Cover art / attached picture (FFmpeg's
        /// `AV_DISPOSITION_ATTACHED_PIC`).
        const ATTACHED_PIC     = 1 << 10;
        const TIMED_THUMBNAILS = 1 << 11;
        const NON_DIEGETIC     = 1 << 12;
        const CAPTIONS         = 1 << 16;
        const DESCRIPTIONS     = 1 << 17;
        const METADATA         = 1 << 18;
        const DEPENDENT        = 1 << 19;
        const STILL_IMAGE      = 1 << 20;
        const MULTILAYER       = 1 << 21;
    }
}

impl Disposition {
    /// Parse one FFmpeg disposition name (the `-disposition` AVOption
    /// constants), e.g. `attached_pic`.
    pub fn from_ffmpeg_name(name: &str) -> Option<Self> {
        Some(match name {
            "default" => Self::DEFAULT,
            "dub" => Self::DUB,
            "original" => Self::ORIGINAL,
            "comment" => Self::COMMENT,
            "lyrics" => Self::LYRICS,
            "karaoke" => Self::KARAOKE,
            "forced" => Self::FORCED,
            "hearing_impaired" => Self::HEARING_IMPAIRED,
            "visual_impaired" => Self::VISUAL_IMPAIRED,
            "clean_effects" => Self::CLEAN_EFFECTS,
            "attached_pic" => Self::ATTACHED_PIC,
            "timed_thumbnails" => Self::TIMED_THUMBNAILS,
            "non_diegetic" => Self::NON_DIEGETIC,
            "captions" => Self::CAPTIONS,
            "descriptions" => Self::DESCRIPTIONS,
            "metadata" => Self::METADATA,
            "dependent" => Self::DEPENDENT,
            "still_image" => Self::STILL_IMAGE,
            "multilayer" => Self::MULTILAYER,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attached_pic_matches_ffmpeg_value() {
        // AV_DISPOSITION_ATTACHED_PIC is (1 << 10).
        assert_eq!(Disposition::ATTACHED_PIC.bits(), 1 << 10);
    }

    #[test]
    fn names_roundtrip_the_documented_set() {
        for name in [
            "default",
            "forced",
            "attached_pic",
            "timed_thumbnails",
            "still_image",
        ] {
            assert!(Disposition::from_ffmpeg_name(name).is_some(), "{name}");
        }
        assert_eq!(Disposition::from_ffmpeg_name("nope"), None);
    }
}
