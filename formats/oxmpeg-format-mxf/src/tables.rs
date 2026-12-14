// UL tables translated from FFmpeg's libavformat/mxf.c (LGPL-2.1-or-later).
// Only rows that map to a CodecId or media type Oxmpeg knows are kept;
// unknown essence types resolve to CodecId::None, like FFmpeg's sentinel row.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;

/// Byte 7 of a UL is a version byte and is ignored when matching,
/// mirroring `mxf_match_uid()` in mxfdec.c.
pub fn mxf_match_uid(table_uid: &[u8; 16], uid: &[u8; 16], len: usize) -> bool {
    for i in 0..len.min(16) {
        if i != 7 && table_uid[i] != uid[i] {
            return false;
        }
    }
    true
}

pub struct CodecUl {
    pub uid: [u8; 16],
    pub matching_len: usize,
    pub codec_id: CodecId,
}

pub struct ContainerUl {
    pub uid: [u8; 16],
    pub matching_len: usize,
    pub codec_id: CodecId,
    /// Byte position of the FrameWrapped/ClipWrapped indicator, 0 = none.
    pub wrapping_indicator_pos: usize,
    pub wrapping_indicator_type: WrappingIndicatorType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrappingIndicatorType {
    Normal,
    D10D11Wrap,
    RawAWrap,
    RawVWrap,
    J2kWrap,
}

/// `ff_mxf_codec_uls` rows for codecs present in Oxmpeg.
pub const CODEC_ULS: &[CodecUl] = &[
    // PictureEssenceCoding
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01,
            0x11, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
    }, // MP@ML Long GoP
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02,
            0x01, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
    }, // D-10 50Mbps PAL
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x03,
            0x03, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
    }, // MP@HL Long GoP
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x04,
            0x02, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
    }, // 422P@HL I-Frame
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x20,
            0x02, 0x03,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg4,
    }, // XDCAM proxy
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x01, 0x7F, 0x00,
            0x00, 0x00,
        ],
        matching_len: 13,
        codec_id: CodecId::Rawvideo,
    }, // uncompressed
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x01, 0x01, 0x02,
            0x01, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Rawvideo,
    }, // uncompressed 422 8-bit
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::H264,
    }, // AVC Intra
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x11, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::H264,
    }, // SPS/PPS in-band
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x02, 0x01, 0x02, 0x11,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Prores,
    }, // Avid MC7 ProRes
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Prores,
    }, // Apple ProRes
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09,
            0x01, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Ffv1,
    }, // FFV1 V0
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09,
            0x02, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Ffv1,
    }, // FFV1 V1
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09,
            0x04, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Ffv1,
    }, // FFV1 V3
    // SoundEssenceCompression
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x02, 0x02, 0x02, 0x03, 0x03,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
    }, // MPEG-2 AAC ADTS (legacy)
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
        matching_len: 13,
        codec_id: CodecId::PcmS16le,
    }, // uncompressed
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x7F, 0x00,
            0x00, 0x00,
        ],
        matching_len: 13,
        codec_id: CodecId::PcmS16le,
    },
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x07, 0x04, 0x02, 0x02, 0x01, 0x7E, 0x00,
            0x00, 0x00,
        ],
        matching_len: 13,
        codec_id: CodecId::PcmS16be,
    }, // Omneon
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x04, 0x04, 0x02, 0x02, 0x02, 0x03, 0x01,
            0x01, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::PcmAlaw,
    },
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x02, 0x03, 0x02,
            0x01, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Ac3,
    },
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x02, 0x03, 0x02,
            0x05, 0x00,
        ],
        matching_len: 15,
        codec_id: CodecId::Mp2,
    },
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x02, 0x02, 0x02, 0x04, 0x03,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
    }, // MPEG-2 AAC SMPTE 381-4
    CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x02, 0x02, 0x02, 0x04, 0x04,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
    }, // MPEG-4 AAC SMPTE 381-4
];

/// Picture essence container ULs (`mxf_picture_essence_container_uls`).
pub const PICTURE_CONTAINER_ULS: &[ContainerUl] = &[
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x0c,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::None,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::J2kWrap,
    }, // JPEG 2000 (no CodecId in Oxmpeg yet)
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x10,
            0x60, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::H264,
        wrapping_indicator_pos: 15,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // H.264
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x1c,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Prores,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // ProRes
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x04,
            0x60, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
        wrapping_indicator_pos: 15,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // MPEG-ES
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x01,
            0x04, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::Mpeg2video,
        wrapping_indicator_pos: 15,
        wrapping_indicator_type: WrappingIndicatorType::D10D11Wrap,
    }, // SMPTE D-10
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x23,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Ffv1,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    },
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x05,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Rawvideo,
        wrapping_indicator_pos: 15,
        wrapping_indicator_type: WrappingIndicatorType::RawVWrap,
    }, // uncompressed picture
];

/// Sound essence container ULs (`mxf_sound_essence_container_uls`).
pub const SOUND_CONTAINER_ULS: &[ContainerUl] = &[
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x06,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::PcmS16le,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::RawAWrap,
    }, // BWF
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x04,
            0x40, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::Mp2,
        wrapping_indicator_pos: 15,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // MPEG-ES
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x01,
            0x01, 0x01,
        ],
        matching_len: 14,
        codec_id: CodecId::PcmS16le,
        wrapping_indicator_pos: 13,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // D-10 Mapping
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x02, 0x02, 0x02, 0x03, 0x03,
            0x01, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
        wrapping_indicator_pos: 0,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // MPEG-2 AAC ADTS (legacy)
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x16,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // AAC ADIF
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x17,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // AAC ADTS
    ContainerUl {
        uid: [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x18,
            0x00, 0x00,
        ],
        matching_len: 14,
        codec_id: CodecId::Aac,
        wrapping_indicator_pos: 14,
        wrapping_indicator_type: WrappingIndicatorType::Normal,
    }, // AAC LATM/LOAS
];

/// Intra-only essence container UL (`mxf_intra_only_essence_container_uls`,
/// SMPTE D-10 mappings, CodecId::Mpeg2video).
pub const INTRA_ONLY_CONTAINER_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x01, 0x00, 0x00,
];

/// Intra-only picture essence coding ULs (`mxf_intra_only_picture_essence_coding_uls`).
pub const INTRA_ONLY_CODING_ULS: &[CodecUl] = &[CodecUl {
    uid: [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32, 0x00,
        0x00,
    ],
    matching_len: 14,
    codec_id: CodecId::H264,
}];

/// `ff_mxf_data_definition_uls` (SMPTE RP224).
pub fn data_definition_media_type(ul: &[u8; 16]) -> MediaType {
    const VIDEO: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x01, 0x00, 0x00,
        0x00,
    ];
    const AUDIO: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x02, 0x00, 0x00,
        0x00,
    ];
    const LEGACY_PIC: [u8; 16] = [
        0x80, 0x7D, 0x00, 0x60, 0x08, 0x14, 0x3E, 0x6F, 0x6F, 0x3C, 0x8C, 0xE1, 0x6C, 0xEF, 0x11,
        0xD2,
    ];
    const LEGACY_SND: [u8; 16] = [
        0x80, 0x7D, 0x00, 0x60, 0x08, 0x14, 0x3E, 0x6F, 0x78, 0xE1, 0xEB, 0xE1, 0x6C, 0xEF, 0x11,
        0xD2,
    ];
    if mxf_match_uid(&VIDEO, ul, 13) || mxf_match_uid(&LEGACY_PIC, ul, 16) {
        MediaType::Video
    } else if mxf_match_uid(&AUDIO, ul, 13) || mxf_match_uid(&LEGACY_SND, ul, 16) {
        MediaType::Audio
    } else {
        MediaType::Data
    }
}

/// `ff_mxf_pixel_format_uls` for rawvideo fallback.
pub fn pixel_format_ul(ul: &[u8; 16]) -> PixelFormat {
    const UYVY: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x01, 0x01, 0x02, 0x01,
        0x01,
    ];
    const YUYV: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x01, 0x01, 0x02, 0x01,
        0x02,
    ];
    if mxf_match_uid(&UYVY, ul, 16) {
        PixelFormat::Uyvy422
    } else if mxf_match_uid(&YUYV, ul, 16) {
        PixelFormat::Yuyv422
    } else {
        PixelFormat::None
    }
}

pub fn lookup_codec_ul(ul: &[u8; 16]) -> CodecId {
    for row in CODEC_ULS {
        if mxf_match_uid(&row.uid, ul, row.matching_len) {
            return row.codec_id;
        }
    }
    CodecId::None
}

pub fn lookup_container_ul<'a>(table: &'a [ContainerUl], ul: &[u8; 16]) -> Option<&'a ContainerUl> {
    table
        .iter()
        .find(|row| mxf_match_uid(&row.uid, ul, row.matching_len))
}
