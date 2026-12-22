//! Conformance tests for `oxmpeg-format-matroska-mux`.
//!
//! Covers factory registration, a byte-for-byte comparison with an
//! `ffmpeg -f matroska` reference (single PCM audio frame), structural
//! checks of CodecID / DocType entries for the other supported codecs, and
//! subtitle track muxing (TrackType 0x11, CodecPrivate, BlockGroup durations)
//! with a mux -> demux round trip and an ffprobe/ffmpeg cross-check.

mod common;

// Ensure both muxer registrations are linked into the test binary.
use oxmpeg_format_matroska_mux as _;
// Link the Matroska/WebM demuxer for the round-trip tests.
use oxmpeg_format_webm as _;

use std::io::SeekFrom;
use std::process::Command;
use std::sync::{Arc, Mutex};

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::{
    find_demuxer_by_name, find_muxer_by_name, guess_muxer_by_extension, muxers,
};

/// `ffmpeg -bitexact -i tone.wav -map_metadata -1 -c:a copy -bitexact
///    -f matroska -y ref.mkv`
///
/// `tone.wav` is an 8 kHz mono 16-bit PCM file with 200 samples (25 ms).
/// `-map_metadata -1` suppresses the encoder SimpleTag so the output is
/// fully deterministic; `-bitexact` fixes track UIDs to 1 and uses "Lavf"
/// as MuxingApp/WritingApp. CRC-32 elements are left at their default
/// (enabled). The reference is 858 bytes long.
const FFMPEG_PCM_MATROSKA: &[u8] = &[
    0x1a, 0x45, 0xdf, 0xa3, 0xa3, 0x42, 0x86, 0x81, 0x01, 0x42, 0xf7, 0x81, 0x01, 0x42, 0xf2, 0x81,
    0x04, 0x42, 0xf3, 0x81, 0x08, 0x42, 0x82, 0x88, 0x6d, 0x61, 0x74, 0x72, 0x6f, 0x73, 0x6b, 0x61,
    0x42, 0x87, 0x81, 0x04, 0x42, 0x85, 0x81, 0x02, 0x18, 0x53, 0x80, 0x67, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x03, 0x26, 0x11, 0x4d, 0x9b, 0x74, 0xc0, 0xbf, 0x84, 0x21, 0x3d, 0xac, 0x6c, 0x4d,
    0xbb, 0x8b, 0x53, 0xab, 0x84, 0x15, 0x49, 0xa9, 0x66, 0x53, 0xac, 0x81, 0xa1, 0x4d, 0xbb, 0x8b,
    0x53, 0xab, 0x84, 0x16, 0x54, 0xae, 0x6b, 0x53, 0xac, 0x81, 0xcc, 0x4d, 0xbb, 0x8c, 0x53, 0xab,
    0x84, 0x12, 0x54, 0xc3, 0x67, 0x53, 0xac, 0x82, 0x01, 0x24, 0x4d, 0xbb, 0x8c, 0x53, 0xab, 0x84,
    0x1c, 0x53, 0xbb, 0x6b, 0x53, 0xac, 0x82, 0x03, 0x0a, 0xec, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x49, 0xa9, 0x66, 0xa6, 0xbf, 0x84, 0xac, 0xfa, 0x99, 0x79,
    0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40, 0x4d, 0x80, 0x84, 0x4c, 0x61, 0x76, 0x66, 0x57, 0x41,
    0x84, 0x4c, 0x61, 0x76, 0x66, 0x44, 0x89, 0x88, 0x40, 0x39, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x16, 0x54, 0xae, 0x6b, 0xd3, 0xbf, 0x84, 0x2e, 0xb5, 0x38, 0x24, 0xae, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x44, 0xd7, 0x81, 0x01, 0x73, 0xc5, 0x88, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x9c, 0x81, 0x00, 0x22, 0xb5, 0x9c, 0x83, 0x75, 0x6e, 0x64, 0x88, 0x81, 0x00, 0x86,
    0x8d, 0x41, 0x5f, 0x50, 0x43, 0x4d, 0x2f, 0x49, 0x4e, 0x54, 0x2f, 0x4c, 0x49, 0x54, 0x83, 0x81,
    0x02, 0xe1, 0x91, 0x9f, 0x81, 0x01, 0xb5, 0x88, 0x40, 0xbf, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x62, 0x64, 0x81, 0x10, 0x55, 0xee, 0x81, 0x00, 0x12, 0x54, 0xc3, 0x67, 0xbb, 0xbf, 0x84, 0xb3,
    0x0c, 0x9d, 0x17, 0x73, 0x73, 0xb2, 0x63, 0xc0, 0x8b, 0x63, 0xc5, 0x88, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x67, 0xc8, 0xa1, 0x45, 0xa3, 0x88, 0x44, 0x55, 0x52, 0x41, 0x54, 0x49,
    0x4f, 0x4e, 0x44, 0x87, 0x93, 0x30, 0x30, 0x3a, 0x30, 0x30, 0x3a, 0x30, 0x30, 0x2e, 0x30, 0x32,
    0x35, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x00, 0x1f, 0x43, 0xb6, 0x75, 0x41, 0xa0, 0xbf, 0x84,
    0x56, 0x3a, 0xaa, 0x7a, 0xe7, 0x81, 0x00, 0xa3, 0x41, 0x94, 0x81, 0x00, 0x00, 0x80, 0x00, 0x00,
    0x3b, 0x0d, 0xe6, 0x18, 0x9f, 0x21, 0x5e, 0x26, 0x94, 0x26, 0x3b, 0x22, 0xd5, 0x19, 0x61, 0x0e,
    0x3a, 0x01, 0xee, 0xf3, 0x0f, 0xe8, 0x05, 0xdf, 0xe1, 0xd9, 0x3f, 0xd9, 0x32, 0xdd, 0x43, 0xe5,
    0x7d, 0xf0, 0x8d, 0xfd, 0xe5, 0x0a, 0xf5, 0x16, 0x4e, 0x20, 0xd5, 0x25, 0xe3, 0x26, 0x58, 0x23,
    0x9f, 0x1b, 0xa1, 0x10, 0xad, 0x03, 0x4a, 0xf6, 0x0c, 0xea, 0x66, 0xe0, 0x7e, 0xda, 0x04, 0xd9,
    0x27, 0xdc, 0x87, 0xe3, 0x45, 0xee, 0x1b, 0xfb, 0x85, 0x08, 0xee, 0x14, 0xdd, 0x1e, 0x26, 0x25,
    0x0b, 0x27, 0x51, 0x24, 0x4d, 0x1d, 0xd1, 0x12, 0x1c, 0x06, 0xaf, 0xf8, 0x1e, 0xec, 0xe7, 0xe1,
    0x40, 0xdb, 0xf0, 0xd8, 0x40, 0xdb, 0xe7, 0xe1, 0x1e, 0xec, 0xaf, 0xf8, 0x1c, 0x06, 0xd1, 0x12,
    0x4d, 0x1d, 0x51, 0x24, 0x0b, 0x27, 0x26, 0x25, 0xdd, 0x1e, 0xee, 0x14, 0x85, 0x08, 0x1b, 0xfb,
    0x45, 0xee, 0x87, 0xe3, 0x27, 0xdc, 0x04, 0xd9, 0x7e, 0xda, 0x66, 0xe0, 0x0c, 0xea, 0x4a, 0xf6,
    0xad, 0x03, 0xa1, 0x10, 0x9f, 0x1b, 0x58, 0x23, 0xe3, 0x26, 0xd5, 0x25, 0x4e, 0x20, 0xf5, 0x16,
    0xe5, 0x0a, 0x8d, 0xfd, 0x7d, 0xf0, 0x43, 0xe5, 0x32, 0xdd, 0x3f, 0xd9, 0xe1, 0xd9, 0x05, 0xdf,
    0x0f, 0xe8, 0xee, 0xf3, 0x3a, 0x01, 0x61, 0x0e, 0xd5, 0x19, 0x3b, 0x22, 0x94, 0x26, 0x5e, 0x26,
    0x9f, 0x21, 0xe6, 0x18, 0x3b, 0x0d, 0x00, 0x00, 0xc5, 0xf2, 0x1a, 0xe7, 0x61, 0xde, 0xa2, 0xd9,
    0x6c, 0xd9, 0xc5, 0xdd, 0x2b, 0xe6, 0x9f, 0xf1, 0xc6, 0xfe, 0x12, 0x0c, 0xf1, 0x17, 0xfb, 0x20,
    0x1f, 0x26, 0xc1, 0x26, 0xce, 0x22, 0xbd, 0x1a, 0x83, 0x0f, 0x73, 0x02, 0x1b, 0xf5, 0x0b, 0xe9,
    0xb2, 0xdf, 0x2b, 0xda, 0x1d, 0xd9, 0xa8, 0xdc, 0x61, 0xe4, 0x5f, 0xef, 0x53, 0xfc, 0xb6, 0x09,
    0xf4, 0x15, 0x9a, 0x1f, 0x82, 0x25, 0xfc, 0x26, 0xd9, 0x23, 0x79, 0x1c, 0xbb, 0x11, 0xe5, 0x04,
    0x7b, 0xf7, 0x12, 0xeb, 0x23, 0xe1, 0xda, 0xda, 0xf5, 0xd8, 0xaf, 0xdb, 0xb3, 0xe2, 0x2f, 0xed,
    0xe4, 0xf9, 0x51, 0x07, 0xe2, 0x13, 0x19, 0x1e, 0xc0, 0x24, 0x10, 0x27, 0xc0, 0x24, 0x19, 0x1e,
    0xe2, 0x13, 0x51, 0x07, 0xe4, 0xf9, 0x2f, 0xed, 0xb3, 0xe2, 0xaf, 0xdb, 0xf5, 0xd8, 0xda, 0xda,
    0x23, 0xe1, 0x12, 0xeb, 0x7b, 0xf7, 0xe5, 0x04, 0xbb, 0x11, 0x79, 0x1c, 0xd9, 0x23, 0xfc, 0x26,
    0x82, 0x25, 0x9a, 0x1f, 0xf4, 0x15, 0xb6, 0x09, 0x53, 0xfc, 0x5f, 0xef, 0x61, 0xe4, 0xa8, 0xdc,
    0x1d, 0xd9, 0x2b, 0xda, 0xb2, 0xdf, 0x0b, 0xe9, 0x1b, 0xf5, 0x73, 0x02, 0x83, 0x0f, 0xbd, 0x1a,
    0xce, 0x22, 0xc1, 0x26, 0x1f, 0x26, 0xfb, 0x20, 0xf1, 0x17, 0x12, 0x0c, 0xc6, 0xfe, 0x9f, 0xf1,
    0x2b, 0xe6, 0xc5, 0xdd, 0x6c, 0xd9, 0xa2, 0xd9, 0x61, 0xde, 0x1a, 0xe7, 0xc5, 0xf2, 0x1c, 0x53,
    0xbb, 0x6b, 0x97, 0xbf, 0x84, 0xa7, 0xcb, 0xd4, 0x8c, 0xbb, 0x8f, 0xb3, 0x81, 0x00, 0xb7, 0x8a,
    0xf7, 0x81, 0x01, 0xf1, 0x82, 0x01, 0x64, 0xf0, 0x81, 0x09,
];

fn pcm_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 8000;
    params.channel_layout = ChannelLayout::unspec(1);
    params.bits_per_raw_sample = 16;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);
    stream
}

fn media_stream(codec_id: CodecId, media_type: MediaType, extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(codec_id, media_type);
    match media_type {
        MediaType::Video => {
            params.width = 320;
            params.height = 240;
        }
        MediaType::Audio => {
            params.sample_rate = 48000;
            params.channel_layout = ChannelLayout::unspec(2);
        }
        _ => {}
    }
    params.extradata = extradata.to_vec();
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);
    stream
}

/// Extract the frame bytes carried by the first SimpleBlock of a Matroska
/// file: SimpleBlock id (0xA3), a two-byte size vint, then the block header
/// (track vint, signed 16-bit timestamp, flags byte).
fn first_simple_block_payload(file: &[u8]) -> &[u8] {
    // The reference's only SimpleBlock: id 0xA3, size 404 (2-byte vint),
    // track 1, relative timestamp 0, keyframe flag 0x80.
    let header = [0xa3, 0x41, 0x94, 0x81, 0x00, 0x00, 0x80];
    let pos = file
        .windows(header.len())
        .position(|w| w == header)
        .expect("no SimpleBlock in reference");
    let payload = &file[pos + header.len()..pos + 3 + 404];
    assert_eq!(payload.len(), 400);
    payload
}

#[test]
fn muxer_is_registered() {
    for (name, ext, video) in [
        ("matroska", "mkv", CodecId::H264),
        ("webm", "webm", CodecId::Vp9),
    ] {
        let factory = find_muxer_by_name(name).unwrap_or_else(|| panic!("{name} not registered"));
        let desc = factory.descriptor();
        assert_eq!(desc.name, name);
        assert_eq!(desc.extensions, ext);
        assert_eq!(desc.video_codec, video);
        assert!(factory.create().is_ok());
        assert!(muxers().any(|f| f.descriptor().name == name));
    }
    assert_eq!(
        guess_muxer_by_extension("mkv").map(|f| f.descriptor().name),
        Some("matroska")
    );
    assert_eq!(
        guess_muxer_by_extension("webm").map(|f| f.descriptor().name),
        Some("webm")
    );
}

#[test]
fn bitexact_against_ffmpeg_matroska() {
    let payload = first_simple_block_payload(FFMPEG_PCM_MATROSKA);

    let tmp = TempDir::new("matroska_mux_bitexact");
    let path = tmp.path("oxmpeg_fate_matroska_mux_bitexact.mkv");
    let mut out = OutputContext::create(&path, "matroska", &[pcm_stream()]).unwrap();
    let mut packet = Packet::from_slice(payload);
    packet.pts = 0;
    packet.dts = 0;
    packet.duration = 25;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    let produced = std::fs::read(&path).unwrap();
    assert_eq!(
        produced, FFMPEG_PCM_MATROSKA,
        "Matroska output must be byte-for-byte identical to `ffmpeg -f matroska`"
    );
}

#[test]
fn track_entries_match_ffmpeg_codec_ids() {
    let cases = [
        (CodecId::H264, MediaType::Video, "V_MPEG4/ISO/AVC"),
        (CodecId::Vp9, MediaType::Video, "V_VP9"),
        (CodecId::Av1, MediaType::Video, "V_AV1"),
        (CodecId::Aac, MediaType::Audio, "A_AAC"),
    ];
    let tmp = TempDir::new("matroska_mux_codec_ids");
    for (codec_id, media_type, expected) in cases {
        let path = tmp.path(&format!("oxmpeg_fate_matroska_mux_{}.mkv", codec_id.name()));
        let mut out = OutputContext::create(
            &path,
            "matroska",
            &[media_stream(codec_id, media_type, b"\x12\x10")],
        )
        .unwrap();
        let mut packet = Packet::from_slice(b"frame data");
        packet.pts = 0;
        packet.duration = 33;
        packet.flags = PacketFlags::KEY;
        out.write_packet(&packet).unwrap();
        out.finish().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(
            bytes
                .windows(expected.len())
                .any(|w| w == expected.as_bytes()),
            "missing CodecID {expected} for {codec_id:?}"
        );
        assert!(
            bytes.windows(2).any(|w| w == [0x63, 0xa2]),
            "expected CodecPrivate element for {codec_id:?}"
        );
    }
}

#[test]
fn webm_uses_webm_doctype_without_crc() {
    let tmp = TempDir::new("matroska_mux_webm");
    let path = tmp.path("oxmpeg_fate_matroska_mux_webm.webm");
    let mut out = OutputContext::create(
        &path,
        "webm",
        &[media_stream(CodecId::Vp9, MediaType::Video, &[])],
    )
    .unwrap();
    let mut packet = Packet::from_slice(b"frame");
    packet.pts = 0;
    packet.duration = 40;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], &[0x1a, 0x45, 0xdf, 0xa3]);
    assert!(bytes.windows(4).any(|w| w == b"webm"));
    // WebM mode disables CRC-32, as in FFmpeg's mkv_init().
    assert!(!bytes.windows(2).any(|w| w == [0xbf, 0x84]));
}

/// A minimal but realistic ASS header, as carried in Matroska CodecPrivate.
const ASS_HEADER: &[u8] = b"[Script Info]\nScriptType: v4.00+\nPlayResX: 384\nPlayResY: 288\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour\nStyle: Default,Arial,16,&Hffffff\n\n[Events]\nFormat: Layer, Start, End, Style, Text\n";

fn subtitle_stream(codec_id: CodecId, extradata: &[u8]) -> Stream {
    media_stream(codec_id, MediaType::Subtitle, extradata)
}

fn packet(stream_index: usize, pts: i64, duration: i64, data: &[u8]) -> Packet {
    let mut packet = Packet::from_slice(data);
    packet.stream_index = stream_index;
    packet.pts = pts;
    packet.dts = pts;
    packet.duration = duration;
    packet.flags = PacketFlags::KEY;
    packet
}

/// A Matroska subtitle track entry carries TrackType 0x11 and the CodecID
/// FFmpeg uses for the codec (`ff_mkv_codec_tags`).
#[test]
fn subtitle_track_entries_match_ffmpeg_codec_ids() {
    let cases = [
        (CodecId::SubSrt, "S_TEXT/UTF8"),
        (CodecId::SubSsa, "S_TEXT/ASS"),
        (CodecId::SubWebvtt, "D_WEBVTT/SUBTITLES"),
        (CodecId::SubDvbSubtitle, "S_DVBSUB"),
    ];
    let tmp = TempDir::new("matroska_mux_subtitle_ids");
    for (codec_id, expected) in cases {
        let path = tmp.path(&format!("oxmpeg_fate_mkv_sub_{}.mkv", codec_id.name()));
        let extradata = if codec_id == CodecId::SubSsa {
            ASS_HEADER
        } else {
            &[]
        };
        let mut out =
            OutputContext::create(&path, "matroska", &[subtitle_stream(codec_id, extradata)])
                .unwrap();
        out.write_packet(&packet(0, 0, 1000, b"subtitle text"))
            .unwrap();
        out.finish().unwrap();

        let bytes = std::fs::read(&path).unwrap();
        assert!(
            bytes
                .windows(expected.len())
                .any(|w| w == expected.as_bytes()),
            "missing CodecID {expected} for {codec_id:?}"
        );
        // TrackType is 0x11 (subtitle): ID 0x83, size 0x81, value 0x11.
        assert!(
            bytes.windows(3).any(|w| w == [0x83, 0x81, 0x11]),
            "missing subtitle TrackType for {codec_id:?}"
        );
        if codec_id == CodecId::SubSsa {
            assert!(
                bytes.windows(2).any(|w| w == [0x63, 0xa2]),
                "ASS header must be written as CodecPrivate"
            );
            assert!(
                bytes.windows(ASS_HEADER.len()).any(|w| w == ASS_HEADER),
                "CodecPrivate must carry the ASS header verbatim"
            );
        }
    }
}

/// Mux video + SRT + ASS + WebVTT tracks, then demux them back with the
/// WebM/Matroska demuxer: stream parameters, extradata, payloads, timestamps
/// and the BlockGroup durations must survive.
#[test]
fn subtitle_tracks_roundtrip_through_demuxer() {
    let tmp = TempDir::new("matroska_mux_subtitle_roundtrip");
    let path = tmp.path("oxmpeg_fate_mkv_sub_roundtrip.mkv");
    let webvtt_header = b"WEBVTT\n\n";
    let streams = [
        media_stream(CodecId::Vp9, MediaType::Video, &[]),
        subtitle_stream(CodecId::SubSrt, &[]),
        subtitle_stream(CodecId::SubSsa, ASS_HEADER),
        subtitle_stream(CodecId::SubWebvtt, webvtt_header),
    ];
    let mut out = OutputContext::create(&path, "matroska", &streams).unwrap();
    out.write_packet(&packet(0, 0, 40, b"video-0")).unwrap();
    out.write_packet(&packet(1, 0, 1000, b"Hello, world!"))
        .unwrap();
    out.write_packet(&packet(0, 40, 40, b"video-1")).unwrap();
    out.write_packet(&packet(
        2,
        500,
        1500,
        b"Dialogue: 0,0:00:00.50,0:00:02.00,Default,,0,0,0,,Hi there",
    ))
    .unwrap();
    out.write_packet(&packet(1, 1000, 1000, b"Second cue"))
        .unwrap();
    // WebVTT is forced into a BlockGroup even without a duration. The
    // codec payload is cue text; the muxer adds the id/settings lines.
    out.write_packet(&packet(3, 2000, 0, b"Third cue")).unwrap();
    out.finish().unwrap();

    let mut input = InputContext::open(&path).unwrap();
    assert_eq!(input.nb_streams(), 4);
    let params: Vec<_> = input
        .streams
        .iter()
        .map(|s| s.codec_params.clone())
        .collect();
    assert_eq!(params[0].media_type, MediaType::Video);
    assert_eq!(params[1].media_type, MediaType::Subtitle);
    assert_eq!(params[1].codec_id, CodecId::SubSrt);
    assert_eq!(params[2].codec_id, CodecId::SubSsa);
    assert_eq!(params[2].extradata, ASS_HEADER);
    assert_eq!(params[3].codec_id, CodecId::SubWebvtt);
    assert_eq!(params[3].extradata, webvtt_header);

    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }

    let srt: Vec<_> = packets.iter().filter(|p| p.stream_index == 1).collect();
    assert_eq!(srt.len(), 2);
    assert_eq!(srt[0].data.data(), b"Hello, world!");
    assert_eq!((srt[0].pts, srt[0].duration), (0, 1000));
    assert_eq!(srt[1].data.data(), b"Second cue");
    assert_eq!((srt[1].pts, srt[1].duration), (1000, 1000));

    let ass: Vec<_> = packets.iter().filter(|p| p.stream_index == 2).collect();
    assert_eq!(ass.len(), 1);
    assert_eq!(
        ass[0].data.data(),
        b"Dialogue: 0,0:00:00.50,0:00:02.00,Default,,0,0,0,,Hi there"
    );
    assert_eq!((ass[0].pts, ass[0].duration), (500, 1500));

    let vtt: Vec<_> = packets.iter().filter(|p| p.stream_index == 3).collect();
    assert_eq!(vtt.len(), 1);
    // The demuxer splits the D_WEBVTT block into id/settings side data
    // (empty here) plus a text-only payload (matroska_parse_webvtt).
    assert_eq!(vtt[0].data.data(), b"Third cue");
    assert!(vtt[0].side_data.is_empty());
    assert_eq!((vtt[0].pts, vtt[0].duration), (2000, 0));
}

/// Cross-check the muxer output with FFmpeg: ffprobe must list the subtitle
/// stream as subrip, and ffmpeg must extract the cues back to SRT.
#[test]
fn subtitle_mux_validated_by_ffprobe_and_ffmpeg() {
    let have_ffprobe = Command::new("ffprobe")
        .args(["-version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let have_ffmpeg = Command::new("ffmpeg")
        .args(["-version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !have_ffprobe || !have_ffmpeg {
        eprintln!("SKIP: ffprobe/ffmpeg not available");
        return;
    }

    let tmp = TempDir::new("matroska_mux_subtitle_ffmpeg");
    let path = tmp.path("oxmpeg_fate_mkv_sub_ffmpeg.mkv");
    let streams = [
        media_stream(CodecId::Vp9, MediaType::Video, &[]),
        subtitle_stream(CodecId::SubSrt, &[]),
    ];
    let mut out = OutputContext::create(&path, "matroska", &streams).unwrap();
    out.write_packet(&packet(0, 0, 500, b"video-0")).unwrap();
    out.write_packet(&packet(1, 0, 1000, b"Hello, world!"))
        .unwrap();
    out.write_packet(&packet(0, 500, 500, b"video-1")).unwrap();
    out.write_packet(&packet(1, 1000, 1000, b"Second cue"))
        .unwrap();
    out.finish().unwrap();

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name",
            "-of",
            "csv=p=0",
            &path,
        ])
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let streams_out = String::from_utf8_lossy(&probe.stdout);
    assert!(
        streams_out
            .lines()
            .any(|l| l == "video,vp9" || l == "vp9,video" || l.contains("vp9")),
        "ffprobe should list the video stream: {streams_out}"
    );
    assert!(
        streams_out.lines().any(|l| l.contains("subrip")),
        "ffprobe should list the SubRip subtitle stream: {streams_out}"
    );

    let extract = Command::new("ffmpeg")
        .args([
            "-v", "error", "-i", &path, "-map", "0:s:0", "-f", "srt", "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        extract.status.success(),
        "ffmpeg subtitle extraction failed: {}",
        String::from_utf8_lossy(&extract.stderr)
    );
    let srt = String::from_utf8_lossy(&extract.stdout);
    assert!(srt.contains("Hello, world!"), "missing first cue: {srt}");
    assert!(srt.contains("Second cue"), "missing second cue: {srt}");
    assert!(
        srt.contains("00:00:01,000 --> 00:00:02,000"),
        "missing second cue timing: {srt}"
    );
}

#[test]
fn attachment_mux_roundtrips_and_validated_by_ffprobe_and_ffmpeg() {
    let data: &[u8] = b"OTTO\x00 fake font bytes \x01\x02\x03";
    let tmp = TempDir::new("matroska_mux_attachment");
    let path = tmp.path("oxmpeg_fate_mkv_attachment.mkv");

    let attachment = {
        let mut params = CodecParameters::new(CodecId::None, MediaType::Attachment);
        params.extradata = data.to_vec();
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 1000);
        stream.metadata.set("filename", "myfont.ttf");
        stream.metadata.set("mimetype", "font/ttf");
        stream.metadata.set("title", "My Font");
        stream
    };

    let streams = [pcm_stream(), attachment];
    let mut out = OutputContext::create(&path, "matroska", &streams).unwrap();
    let mut packet = Packet::from_slice(&[0u8; 400]);
    packet.pts = 0;
    packet.dts = 0;
    packet.duration = 25;
    packet.flags = PacketFlags::KEY;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    // Our demuxer reads the attachment back: an Attachment stream with the
    // file bytes in extradata and the original metadata.
    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.nb_streams(), 2);
    let read_back = &input.streams[1];
    assert_eq!(read_back.codec_params.media_type, MediaType::Attachment);
    assert_eq!(read_back.codec_params.extradata, data);
    assert_eq!(read_back.metadata.get("filename"), Some("myfont.ttf"));
    assert_eq!(read_back.metadata.get("mimetype"), Some("font/ttf"));
    assert_eq!(read_back.metadata.get("title"), Some("My Font"));
    // Drop the input before ffprobe opens the same file.
    drop(input);

    let have_ffprobe = Command::new("ffprobe")
        .args(["-version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !have_ffprobe {
        eprintln!("SKIP: ffprobe not available");
        return;
    }
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type:stream_tags=filename,mimetype",
            "-of",
            "csv=p=0",
            &path,
        ])
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probed = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probed
            .lines()
            .any(|l| l == "attachment,myfont.ttf,font/ttf"),
        "ffprobe should list the attachment with its tags: {probed}"
    );

    // ffmpeg extracts the attachment byte-identically.
    let have_ffmpeg = Command::new("ffmpeg")
        .args(["-version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !have_ffmpeg {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    let extracted = tmp.path("extracted.ttf");
    let dump = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-dump_attachment:t",
            &extracted,
            "-i",
            &path,
            "-map",
            "0:a",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        dump.status.success(),
        "ffmpeg attachment dump failed: {}",
        String::from_utf8_lossy(&dump.stderr)
    );
    assert_eq!(std::fs::read(&extracted).unwrap(), data);
}

// ---------------------------------------------------------------------------
// Live / streaming WebM output
// ---------------------------------------------------------------------------

/// Non-seekable sink whose bytes can be read back while the muxer keeps
/// writing - a pipe that never blocks.
struct SharedPipe {
    data: Arc<Mutex<Vec<u8>>>,
}

impl IoContext for SharedPipe {
    fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
        Ok(0)
    }
    fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
        self.data.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn seek(&mut self, _pos: SeekFrom) -> oxmpeg_core::error::Result<u64> {
        Err(Error::Other("not seekable".into()))
    }
    fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.data.lock().unwrap().len() as u64)
    }
    fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.data.lock().unwrap().len() as u64)
    }
    fn is_seekable(&self) -> bool {
        false
    }
}

/// Seekable in-memory reader used to demux snapshots of the growing stream.
struct MemoryReader {
    data: Vec<u8>,
    pos: usize,
}

impl IoContext for MemoryReader {
    fn read(&mut self, buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn write(&mut self, _buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
        Err(Error::Other("read-only".into()))
    }
    fn seek(&mut self, pos: SeekFrom) -> oxmpeg_core::error::Result<u64> {
        self.pos = match pos {
            SeekFrom::Start(p) => p as usize,
            SeekFrom::End(off) => (self.data.len() as i64 + off).max(0) as usize,
            SeekFrom::Current(off) => (self.pos as i64 + off).max(0) as usize,
        };
        Ok(self.pos as u64)
    }
    fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.pos as u64)
    }
    fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.data.len() as u64)
    }
    fn is_seekable(&self) -> bool {
        true
    }
}

/// Demux a WebM snapshot with the Oxmpeg demuxer, returning every packet.
fn demux_webm(data: &[u8]) -> Vec<Packet> {
    demux_webm_full(data).1
}

/// Like [`demux_webm`], but also returns the header streams so tests can
/// inspect codec parameters such as initial_padding / seek_preroll.
fn demux_webm_full(data: &[u8]) -> (Vec<Stream>, Vec<Packet>) {
    let factory = find_demuxer_by_name("webm").expect("webm demuxer registered");
    let mut demuxer = factory.create().unwrap();
    let mut io = BufferedIo::new(Box::new(MemoryReader {
        data: data.to_vec(),
        pos: 0,
    }));
    let header = demuxer.read_header(&mut io).expect("read_header");
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet(&mut io) {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    (header.streams, packets)
}

/// Muxed Opus with a CodecDelay: the demuxer restores the same fields and
/// timestamps, and FFmpeg reads the same packet times from the file.
#[test]
fn opus_codec_delay_roundtrips_and_matches_ffmpeg() {
    let tmp = TempDir::new("matroska_mux_opus_delay");
    let path = tmp.path("oxmpeg_fate_opus_delay.webm");

    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.sample_rate = 48_000;
    params.channel_layout = ChannelLayout::unspec(2);
    // 10 ms of encoder delay, written as Matroska CodecDelay.
    params.initial_padding = 480;
    // Minimal OpusHead (version 1, stereo, pre-skip 480, 48 kHz) so
    // FFmpeg's Opus parser accepts the stream.
    params.extradata = b"OpusHead\x01\x02\xe0\x01\x80\xbb\x00\x00\x00\x00\x00".to_vec();
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);

    let mut out = OutputContext::create(&path, "webm", &[stream]).unwrap();
    for i in 0..3i64 {
        let mut pkt = Packet::from_slice(&[0u8; 8]);
        pkt.pts = i * 20;
        pkt.dts = pkt.pts;
        pkt.duration = 20;
        pkt.flags = PacketFlags::KEY;
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    let (streams, packets) = demux_webm_full(&data);
    // CodecDelay (10 ms) and SeekPreRoll (80 ms for Opus), in samples.
    assert_eq!(streams[0].codec_params.initial_padding, 480);
    assert_eq!(streams[0].codec_params.seek_preroll, 3840);
    // The muxer adds the delay to block timestamps and the demuxer
    // subtracts it again, so the packet times are unchanged.
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert_eq!(pts, [0, 20, 40]);

    if common::require_interop_ffmpeg("ffprobe") {
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                &path,
            ])
            .output()
            .expect("run ffprobe");
        assert!(
            probe.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let ffmpeg_pts: Vec<f64> = String::from_utf8_lossy(&probe.stdout)
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| line.trim().parse().expect("pts_time"))
            .collect();
        assert_eq!(ffmpeg_pts.len(), pts.len());
        for (i, (ours, theirs)) in pts.iter().zip(&ffmpeg_pts).enumerate() {
            // Our clock is 1 ms; allow one tick of rounding against FFmpeg's
            // exact 1/48000 audio clock.
            let ours_s = *ours as f64 / 1000.0;
            assert!(
                (ours_s - theirs).abs() <= 0.001 + f64::EPSILON,
                "packet {i}: oxmpeg {ours_s} s vs ffmpeg {theirs} s"
            );
        }
    }
}

/// Number of packets ffprobe reports for `path`.
fn ffprobe_packet_count(path: &str) -> usize {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            path,
        ])
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count()
}

/// WebM live output: the Segment and every Cluster keep an unknown size, no
/// Cues/Duration are written, and both the Oxmpeg demuxer and ffprobe can
/// read every packet from the file while it is still growing.
#[test]
fn webm_live_output_is_readable_while_growing() {
    let factory = find_muxer_by_name("webm").expect("webm muxer registered");
    let mut muxer = factory.create().unwrap();
    let sink = Arc::new(Mutex::new(Vec::new()));
    let mut io = BufferedIo::new(Box::new(SharedPipe {
        data: Arc::clone(&sink),
    }));

    let stream = media_stream(CodecId::Vp9, MediaType::Video, &[]);
    muxer.write_header(&mut io, &[stream]).unwrap();

    let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0x30 + i as u8; 200 + i * 37]).collect();
    // Two packets per Cluster, then a 1.5 s jump rolls the Cluster over, so
    // the growing stream is read across unknown-size Cluster boundaries.
    let timestamps = [0i64, 40, 1500, 1540, 3040];
    for (i, payload) in payloads.iter().enumerate() {
        muxer
            .write_packet(&mut io, &packet(0, timestamps[i], 40, payload))
            .unwrap();
        // No trailer, no extra flush: write_packet already pushed the block
        // through, so the snapshot is exactly what a live reader sees.
        let snapshot = sink.lock().unwrap().clone();
        let demuxed = demux_webm(&snapshot);
        assert_eq!(
            demuxed.len(),
            i + 1,
            "packet {i} is not readable from the growing stream"
        );
        assert_eq!(demuxed[i].data.data(), payload.as_slice());
        assert_eq!(demuxed[i].pts, timestamps[i]);
    }

    // ffprobe on the partial file (all packets written, no trailer yet).
    let tmp = TempDir::new("webm_live_growing");
    let path = tmp.path("oxmpeg_fate_webm_live_partial.webm");
    std::fs::write(&path, &*sink.lock().unwrap()).unwrap();
    if common::require_interop_ffmpeg("ffprobe") {
        assert_eq!(
            ffprobe_packet_count(&path),
            5,
            "ffprobe on the partial file"
        );
    }

    muxer.write_trailer(&mut io).unwrap();
    let full = sink.lock().unwrap().clone();

    // Structural live invariants: unknown Segment and Cluster sizes, and no
    // SeekHead / Cues / Duration that a live writer could not have patched.
    let segment_id = [0x18, 0x53, 0x80, 0x67];
    let pos = full
        .windows(4)
        .position(|w| w == segment_id)
        .expect("Segment ID");
    assert_eq!(
        &full[pos + 4..pos + 12],
        &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        "live Segment must keep an unknown size"
    );
    let cluster_id = [0x1f, 0x43, 0xb6, 0x75];
    let mut clusters = 0;
    for window in full.windows(12) {
        if window[..4] == cluster_id {
            assert_eq!(
                &window[4..12],
                &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
                "live Cluster must keep an unknown size"
            );
            clusters += 1;
        }
    }
    assert_eq!(clusters, 3, "1.5 s jumps roll the live Cluster over");
    assert!(
        !full.windows(4).any(|w| w == [0x1c, 0x53, 0xbb, 0x6b]),
        "no Cues"
    );
    assert!(
        !full.windows(4).any(|w| w == [0x11, 0x4d, 0x9b, 0x74]),
        "no SeekHead"
    );
    assert!(
        !full.windows(2).any(|w| w == [0x44, 0x89]),
        "no Duration in live output"
    );

    // The finished live file still demuxes completely.
    let demuxed = demux_webm(&full);
    assert_eq!(demuxed.len(), payloads.len());
    for (i, p) in demuxed.iter().enumerate() {
        assert_eq!(p.data.data(), payloads[i].as_slice());
    }

    let final_path = tmp.path("oxmpeg_fate_webm_live_final.webm");
    std::fs::write(&final_path, &full).unwrap();
    if common::require_interop_ffmpeg("ffprobe") {
        assert_eq!(
            ffprobe_packet_count(&final_path),
            5,
            "ffprobe on the final file"
        );
    }
}

/// `live=1` forces the streaming layout on a seekable file output, and the
/// result is still a valid WebM that the demuxer reads back.
#[test]
fn webm_live_option_forces_streaming_on_file_output() {
    let tmp = TempDir::new("webm_live_option");
    let path = tmp.path("oxmpeg_fate_webm_live_option.webm");
    let mut out = OutputContext::create_with_options(
        &path,
        "webm",
        &[media_stream(CodecId::Vp9, MediaType::Video, &[])],
        &[("live".to_string(), "1".to_string())],
        &[],
    )
    .unwrap();
    for i in 0..3 {
        out.write_packet(&packet(0, i * 40, 40, &[0x77; 64]))
            .unwrap();
    }
    out.finish().unwrap();

    let bytes = std::fs::read(&path).unwrap();
    let segment_id = [0x18, 0x53, 0x80, 0x67];
    let pos = bytes
        .windows(4)
        .position(|w| w == segment_id)
        .expect("Segment ID");
    assert_eq!(
        &bytes[pos + 4..pos + 12],
        &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]
    );
    assert!(!bytes.windows(4).any(|w| w == [0x1c, 0x53, 0xbb, 0x6b]));

    let demuxed = demux_webm(&bytes);
    assert_eq!(demuxed.len(), 3);
    if common::require_interop_ffmpeg("ffprobe") {
        assert_eq!(ffprobe_packet_count(&path), 3);
    }
}
