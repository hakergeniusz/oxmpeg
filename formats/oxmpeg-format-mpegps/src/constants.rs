//! Start codes and stream types from FFmpeg's `libavformat/mpeg.h`, copied
//! verbatim.

#![allow(dead_code)]

pub const PACK_START_CODE: u32 = 0x1ba;
pub const SYSTEM_HEADER_START_CODE: u32 = 0x1bb;
pub const SEQUENCE_END_CODE: u32 = 0x1b7;
pub const PACKET_START_CODE_MASK: u32 = 0xffffff00;
pub const PACKET_START_CODE_PREFIX: u32 = 0x100;
pub const ISO_11172_END_CODE: u32 = 0x1b9;

/* mpeg2 */
pub const PROGRAM_STREAM_MAP: u32 = 0x1bc;
pub const PRIVATE_STREAM_1: u32 = 0x1bd;
pub const PADDING_STREAM: u32 = 0x1be;
pub const PRIVATE_STREAM_2: u32 = 0x1bf;

pub const AUDIO_ID: u32 = 0xc0;
pub const VIDEO_ID: u32 = 0xe0;
pub const AC3_ID: u32 = 0x80;
pub const DTS_ID: u32 = 0x88;
pub const LPCM_ID: u32 = 0xa0;
pub const SUB_ID: u32 = 0x20;

pub const STREAM_TYPE_VIDEO_MPEG1: u8 = 0x01;
pub const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
pub const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
pub const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
pub const STREAM_TYPE_PRIVATE_SECTION: u8 = 0x05;
pub const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
pub const STREAM_TYPE_AUDIO_AAC: u8 = 0x0f;
pub const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
pub const STREAM_TYPE_VIDEO_H264: u8 = 0x1b;
pub const STREAM_TYPE_VIDEO_HEVC: u8 = 0x24;
pub const STREAM_TYPE_VIDEO_VVC: u8 = 0x33;
pub const STREAM_TYPE_VIDEO_CAVS: u8 = 0x42;

pub const STREAM_TYPE_AUDIO_AC3: u8 = 0x81;
