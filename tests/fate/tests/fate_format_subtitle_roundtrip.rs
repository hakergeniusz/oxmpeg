//! End-to-end subtitle pipeline gate: text subtitles survive
//! mux -> demux -> decode with text and timestamps intact, and the
//! resulting Matroska files agree with FFmpeg in both directions
//! (Oxmpeg mux -> FFmpeg extract, FFmpeg mux -> Oxmpeg demux/decode).
//!
//! Payloads use the packet formats FFmpeg carries in Matroska:
//! bare text for S_TEXT/UTF8, id/settings/text lines for
//! D_WEBVTT/SUBTITLES, and readorder,layer,rest for S_TEXT/ASS
//! (libavformat/assdec.c read_dialogue), with timing in the block
//! timestamps/durations.
//!
//! Known gaps this test deliberately does not cover (tracked in the
//! task report, not half-implemented here):
//! - MP4 subtitle tracks beyond mov_text/tx3g (no wvtt/stpp mapping in
//!   the Oxmpeg MP4 muxer or demuxer; see fate_format_mp4_mux for the
//!   mov_text gate).
//! - .srt/.vtt/.ass text-file demuxers/muxers.
//! - CLI subtitle stream mapping (the unmerged agent/subtitle-cli
//!   branch adds it for Matroska/WebM only).

mod common;

use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_subtitle_mux as _;
use oxmpeg_format_webm as _;
// Link the subtitle codec adapters into the test binary.
use oxmpeg_ass_oxideav as _;
use oxmpeg_subtitle_oxideav as _;

use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

/// ASS header as carried in Matroska CodecPrivate (FFmpeg assdec form).
const ASS_HEADER: &[u8] = b"[Script Info]\nTitle: Oxmpeg subtitle gate\nScriptType: v4.00+\nPlayResX: 384\nPlayResY: 288\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,16,&Hffffff,&Hff0000,&H0,&H0,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

#[derive(Clone, Copy)]
struct Cue {
    pts_ms: i64,
    duration_ms: i64,
    /// Plain cue text lines as a player/renderer would see them.
    text: &'static str,
}

const CUES: [Cue; 3] = [
    Cue {
        pts_ms: 1000,
        duration_ms: 2500,
        text: "Hello Oxmpeg\nsecond line",
    },
    Cue {
        pts_ms: 5250,
        duration_ms: 1750,
        text: "Second cue",
    },
    Cue {
        pts_ms: 3_723_004,
        duration_ms: 2002,
        text: "Late cue",
    },
];

/// Per-codec cues. ASS timestamps are centiseconds in the source
/// format, so its late cue uses centisecond-exact times; SRT and
/// WebVTT keep millisecond precision.
fn cues_for(codec_id: CodecId) -> Vec<Cue> {
    match codec_id {
        CodecId::SubSsa => vec![
            CUES[0],
            CUES[1],
            Cue {
                pts_ms: 3_723_000,
                duration_ms: 2010,
                text: "Late cue",
            },
        ],
        _ => CUES.to_vec(),
    }
}

fn subtitle_stream_with_time_base(
    codec_id: CodecId,
    extradata: &[u8],
    time_base: Rational,
) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
    params.extradata = extradata.to_vec();
    let mut stream = Stream::new(0, params);
    stream.time_base = time_base;
    stream
}

fn subtitle_stream(codec_id: CodecId, extradata: &[u8]) -> Stream {
    subtitle_stream_with_time_base(codec_id, extradata, Rational::new(1, 1000))
}

fn packet(pts_ms: i64, duration_ms: i64, data: &[u8]) -> Packet {
    let mut packet = Packet::from_slice(data);
    packet.stream_index = 0;
    packet.pts = pts_ms;
    packet.dts = pts_ms;
    packet.duration = duration_ms;
    packet.flags = PacketFlags::KEY;
    packet
}

/// Carrier frame consumed by the registered subtitle encoder adapter.
fn subtitle_frame(cue: &Cue) -> Frame {
    let mut frame = Frame::new_video(0, 0, PixelFormat::None);
    frame.pts = cue.pts_ms * 1000;
    frame.duration = cue.duration_ms * 1000;
    frame.time_base = Rational::new(1, 1_000_000);
    let FrameData::Video(video) = &mut frame.data else {
        unreachable!("carrier frame is video")
    };
    video.planes = vec![FramePlane {
        buffer: Buffer::from_slice(cue.text.as_bytes()),
        offset: 0,
        linesize: cue.text.len(),
    }];
    frame
}

/// Encode cues with the registered WebVTT encoder.
fn encode_webvtt_cues(cues: &[Cue]) -> Vec<Packet> {
    let mut builder = EncoderBuilder::new(CodecId::SubWebvtt, MediaType::Subtitle);
    builder.time_base = Rational::new(1, 1_000_000);
    let mut encoder = builder.open().expect("open WebVTT encoder");
    let mut packets = Vec::new();
    for cue in cues {
        encoder
            .send_frame(Some(&subtitle_frame(cue)))
            .expect("encode WebVTT cue");
        packets.push(encoder.receive_packet().expect("receive WebVTT packet"));
    }
    encoder.send_frame(None).expect("flush WebVTT encoder");
    packets
}

/// Mux already-encoded packets into Matroska.
fn mux_packets_mkv(path: &str, codec_id: CodecId, time_base: Rational, packets: &[Packet]) {
    let stream = subtitle_stream_with_time_base(codec_id, &[], time_base);
    let mut out =
        OutputContext::create(path, "matroska", &[stream]).expect("create Matroska output");
    for packet in packets {
        out.write_packet(packet).expect("write encoded packet");
    }
    out.finish().expect("finish Matroska output");
}

/// Payload accepted by the Matroska muxer for one cue. WebVTT packets
/// carry cue text only, matching FFmpeg's WebVTT codec encoder; the Matroska
/// muxer owns the id/settings/text block framing.
fn muxer_input_payload(codec_id: CodecId, cue: &Cue, index: usize) -> Vec<u8> {
    match codec_id {
        CodecId::SubSrt | CodecId::SubWebvtt => cue.text.as_bytes().to_vec(),
        CodecId::SubSsa => {
            let text = cue.text.replace('\n', "\\N");
            format!("{index},0,Default,,0,0,0,,{text}").into_bytes()
        }
        _ => unreachable!("subtitle cases only"),
    }
}

/// Raw payload stored in a Matroska block. FFmpeg's Matroska demuxer
/// represents D_WEBVTT/SUBTITLES as an id line, a settings line, and text.
fn stored_matroska_payload(codec_id: CodecId, cue: &Cue, index: usize) -> Vec<u8> {
    match codec_id {
        CodecId::SubSrt => cue.text.as_bytes().to_vec(),
        CodecId::SubWebvtt => format!("\n\n{}", cue.text).into_bytes(),
        CodecId::SubSsa => {
            let text = cue.text.replace('\n', "\\N");
            format!("{index},0,Default,,0,0,0,,{text}").into_bytes()
        }
        _ => unreachable!("subtitle cases only"),
    }
}

fn mux_subtitle_mkv(path: &str, codec_id: CodecId, cues: &[Cue]) {
    let extradata: &[u8] = if codec_id == CodecId::SubSsa {
        ASS_HEADER
    } else {
        &[]
    };
    let mut out = OutputContext::create(path, "matroska", &[subtitle_stream(codec_id, extradata)])
        .expect("create matroska output");
    for (i, cue) in cues.iter().enumerate() {
        let payload = muxer_input_payload(codec_id, cue, i);
        out.write_packet(&packet(cue.pts_ms, cue.duration_ms, &payload))
            .expect("write subtitle packet");
    }
    out.finish().expect("finish matroska output");
}

/// Demux a file, returning (codec params, stream time base, packets).
fn demux_packets(path: &str) -> (CodecParameters, Rational, Vec<Packet>) {
    let mut input = InputContext::open(path).expect("open demuxer");
    assert_eq!(input.nb_streams(), 1, "expected one subtitle stream");
    let params = input.streams[0].codec_params.clone();
    let time_base = input.streams[0].time_base;
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    (params, time_base, packets)
}

/// Text carried by a subtitle decoder frame (plane 0 of the carrier
/// frame the oxideav adapters emit; see their crate docs).
fn carrier_text(frame: &oxmpeg_core::frame::Frame) -> String {
    let video = frame.video().expect("subtitle carrier frame");
    let plane = video.planes.first().expect("carrier plane");
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let end = start.saturating_add(plane.linesize).min(bytes.len());
    String::from_utf8_lossy(&bytes[start..end]).into_owned()
}

/// Decode packets with the registered subtitle decoder for codec_id.
/// time_base is the demuxed stream time base (milliseconds), passed
/// through CodecParameters so decoders rescale to microseconds.
fn decode_cues(
    codec_id: CodecId,
    time_base: Rational,
    packets: &[Packet],
) -> Vec<(i64, i64, String)> {
    let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
    params.time_base = time_base;
    let mut dec = DecoderBuilder::new(params).open().expect("open decoder");
    let mut out = Vec::new();
    for pkt in packets {
        dec.send_packet(Some(pkt)).expect("send subtitle packet");
        while let Ok(frame) = dec.receive_frame() {
            out.push((frame.pts, frame.duration, carrier_text(&frame)));
        }
    }
    dec.send_packet(None).expect("flush decoder");
    while let Ok(frame) = dec.receive_frame() {
        out.push((frame.pts, frame.duration, carrier_text(&frame)));
    }
    out
}

fn assert_cue_texts(decoded: &[(i64, i64, String)], cues: &[Cue], codec_id: CodecId) {
    assert_eq!(
        decoded.len(),
        cues.len(),
        "decoded cue count for {codec_id:?}"
    );
    for ((pts_us, duration_us, text), cue) in decoded.iter().zip(cues.iter()) {
        assert_eq!(*pts_us, cue.pts_ms * 1000, "cue pts for {codec_id:?}");
        assert_eq!(
            *duration_us,
            cue.duration_ms * 1000,
            "cue duration for {codec_id:?}"
        );
        for line in cue.text.lines() {
            assert!(
                text.contains(line),
                "decoded text for {codec_id:?} missing {line:?}: {text:?}"
            );
        }
    }
}

/// Pure-Oxmpeg round trip for every text subtitle codec Matroska can
/// carry here: packets -> Matroska mux -> Matroska demux -> subtitle
/// decode, checking payloads, timestamps and cue text.
#[test]
fn subtitle_matroska_mux_demux_decode_roundtrip() {
    let tmp = TempDir::new("subtitle_roundtrip");
    for codec_id in [CodecId::SubSrt, CodecId::SubWebvtt, CodecId::SubSsa] {
        let cues = cues_for(codec_id);
        let path = tmp.path(&format!("oxmpeg_fate_sub_{}.mkv", codec_id.name()));
        mux_subtitle_mkv(&path, codec_id, &cues);

        let (params, time_base, packets) = demux_packets(&path);
        assert_eq!(params.codec_id, codec_id);
        assert_eq!(params.media_type, MediaType::Subtitle);
        if codec_id == CodecId::SubSsa {
            assert_eq!(params.extradata, ASS_HEADER, "ASS CodecPrivate");
        }
        assert_eq!(packets.len(), cues.len());
        for (pkt, (i, cue)) in packets.iter().zip(cues.iter().enumerate()) {
            assert_eq!(pkt.pts, cue.pts_ms, "packet pts {i}");
            assert_eq!(pkt.dts, cue.pts_ms, "packet dts {i}");
            assert_eq!(pkt.duration, cue.duration_ms, "packet duration {i}");
            if codec_id == CodecId::SubWebvtt {
                // The demuxer splits D_WEBVTT blocks into id/settings
                // side data plus text-only data (matroska_parse_webvtt);
                // the muxed id and settings are empty here.
                assert_eq!(pkt.data.data(), cue.text.as_bytes(), "packet payload {i}");
                assert!(pkt.side_data.is_empty(), "side data {i}");
            } else {
                assert_eq!(
                    pkt.data.data(),
                    stored_matroska_payload(codec_id, cue, i).as_slice(),
                    "packet payload {i}"
                );
            }
        }

        let decoded = decode_cues(codec_id, time_base, &packets);
        assert_cue_texts(&decoded, &cues, codec_id);
    }
}

/// D_WEBVTT blocks carry `<id>\n<settings>\n<text>`; the Matroska
/// demuxer must split them into WebvttIdentifier/WebvttSettings side
/// data and a text-only payload, mirroring FFmpeg's
/// matroska_parse_webvtt().
#[test]
fn webvtt_matroska_demux_splits_id_and_settings() {
    let tmp = TempDir::new("webvtt_side_data");
    let path = tmp.path("oxmpeg_webvtt_side_data.mkv");
    let mut out = OutputContext::create(
        &path,
        "matroska",
        &[subtitle_stream(CodecId::SubWebvtt, &[])],
    )
    .expect("create matroska output");
    // The Matroska muxer owns the D_WEBVTT block framing: cue text in the
    // payload, identifier and settings as packet side data.
    let mut webvtt = packet(1000, 2500, b"Hello\nworld");
    webvtt.side_data.push(PacketSideData {
        data_type: PacketSideDataType::WebvttIdentifier,
        data: b"cue-1".to_vec(),
    });
    webvtt.side_data.push(PacketSideData {
        data_type: PacketSideDataType::WebvttSettings,
        data: b"align:start position:10%".to_vec(),
    });
    out.write_packet(&webvtt).expect("write webvtt packet");
    out.finish().expect("finish matroska output");

    let (params, _time_base, packets) = demux_packets(&path);
    assert_eq!(params.codec_id, CodecId::SubWebvtt);
    assert_eq!(packets.len(), 1);
    let pkt = &packets[0];
    assert_eq!(pkt.data.data(), b"Hello\nworld");
    assert_eq!(pkt.side_data.len(), 2);
    assert_eq!(
        pkt.side_data[0].data_type,
        PacketSideDataType::WebvttIdentifier
    );
    assert_eq!(pkt.side_data[0].data, b"cue-1");
    assert_eq!(
        pkt.side_data[1].data_type,
        PacketSideDataType::WebvttSettings
    );
    assert_eq!(pkt.side_data[1].data, b"align:start position:10%");
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .args(["-version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Run system ffmpeg extracting the first subtitle stream as SRT.
/// Returns None when ffmpeg is unavailable.
fn ffmpeg_extract_srt(path: &str) -> Option<String> {
    if !ffmpeg_available() {
        return None;
    }
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-map", "0:s:0", "-f", "srt", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg extraction failed for {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn assert_extracted_srt(srt: &str, cues: &[Cue]) {
    for cue in cues {
        for line in cue.text.lines() {
            // ASS extraction renders the line-break escape as a real line.
            assert!(srt.contains(line), "extracted SRT missing {line:?}: {srt}");
        }
    }
    assert!(
        srt.contains("00:00:01,000 --> 00:00:03,500"),
        "first cue timing: {srt}"
    );
    assert!(
        srt.contains("00:00:05,250 --> 00:00:07,000"),
        "second cue timing: {srt}"
    );
}

/// Cross-checks against system FFmpeg in both directions. Skipped
/// when ffmpeg is not installed, like the Matroska mux suite.
#[test]
fn subtitle_matroska_ffmpeg_interop() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    let tmp = TempDir::new("subtitle_ffmpeg_interop");

    // Oxmpeg mux -> FFmpeg extract. ASS times are centisecond-exact in
    // the source cues (3723004 ms rounds to 3723.00 s), hence the
    // separate expected late-cue timing for ASS.
    for codec_id in [CodecId::SubSrt, CodecId::SubWebvtt, CodecId::SubSsa] {
        let cues = cues_for(codec_id);
        let path = tmp.path(&format!("oxmpeg_fate_sub_{}.mkv", codec_id.name()));
        mux_subtitle_mkv(&path, codec_id, &cues);
        let srt = ffmpeg_extract_srt(&path).expect("ffmpeg available");
        assert_extracted_srt(&srt, &cues);
        if codec_id == CodecId::SubSsa {
            assert!(
                srt.contains("01:02:03,000 --> 01:02:05,010"),
                "ASS late cue timing: {srt}"
            );
        } else {
            assert!(
                srt.contains("01:02:03,004 --> 01:02:05,006"),
                "late cue timing for {codec_id:?}: {srt}"
            );
        }
    }

    // FFmpeg mux (from text fixtures, stream copy) -> Oxmpeg
    // demux + decode.
    let srt_fixture = "1\n00:00:01,000 --> 00:00:03,500\nHello Oxmpeg\nsecond line\n\n2\n00:00:05,250 --> 00:00:07,000\nSecond cue\n\n3\n01:02:03,004 --> 01:02:05,006\nLate cue\n";
    let vtt_fixture = "WEBVTT\n\n00:00:01.000 --> 00:00:03.500\nHello Oxmpeg\nsecond line\n\n00:00:05.250 --> 00:00:07.000\nSecond cue\n\n01:02:03.004 --> 01:02:05.006\nLate cue\n";
    let ass_fixture = "[Script Info]\nTitle: Oxmpeg subtitle gate\nScriptType: v4.00+\nPlayResX: 384\nPlayResY: 288\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Effect, Text\nStyle: Default,Arial,16,&Hffffff,&Hff0000,&H0,&H0,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.50,Default,,0,0,0,,Hello Oxmpeg\\Nsecond line\nDialogue: 0,0:00:05.25,0:00:07.00,Default,,0,0,0,,Second cue\nDialogue: 0,1:02:03.00,1:02:05.01,Default,,0,0,0,,Late cue\n";
    let cases: [(&str, &str, CodecId, [Cue; 3]); 3] = [
        (
            "in.srt",
            srt_fixture,
            CodecId::SubSrt,
            [
                Cue {
                    pts_ms: 1000,
                    duration_ms: 2500,
                    text: "Hello Oxmpeg\nsecond line",
                },
                Cue {
                    pts_ms: 5250,
                    duration_ms: 1750,
                    text: "Second cue",
                },
                Cue {
                    pts_ms: 3_723_004,
                    duration_ms: 2002,
                    text: "Late cue",
                },
            ],
        ),
        (
            "in.vtt",
            vtt_fixture,
            CodecId::SubWebvtt,
            [
                Cue {
                    pts_ms: 1000,
                    duration_ms: 2500,
                    text: "Hello Oxmpeg\nsecond line",
                },
                Cue {
                    pts_ms: 5250,
                    duration_ms: 1750,
                    text: "Second cue",
                },
                Cue {
                    pts_ms: 3_723_004,
                    duration_ms: 2002,
                    text: "Late cue",
                },
            ],
        ),
        (
            "in.ass",
            ass_fixture,
            CodecId::SubSsa,
            [
                Cue {
                    pts_ms: 1000,
                    duration_ms: 2500,
                    text: "Hello Oxmpeg\nsecond line",
                },
                Cue {
                    pts_ms: 5250,
                    duration_ms: 1750,
                    text: "Second cue",
                },
                Cue {
                    pts_ms: 3_723_000,
                    duration_ms: 2010,
                    text: "Late cue",
                },
            ],
        ),
    ];
    for (fixture_name, fixture_text, codec_id, cues) in cases {
        let fixture = tmp.path(fixture_name);
        std::fs::write(&fixture, fixture_text).expect("write fixture");
        let mkv = tmp.path(&format!("ff_{fixture_name}.mkv"));
        let mux = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"])
            .arg(&fixture)
            .args(["-c:s", "copy"])
            .arg(&mkv)
            .output()
            .expect("run ffmpeg mux");
        assert!(
            mux.status.success(),
            "ffmpeg mux of {fixture_name} failed: {}",
            String::from_utf8_lossy(&mux.stderr)
        );

        let (params, time_base, packets) = demux_packets(&mkv);
        assert_eq!(params.codec_id, codec_id, "codec for {fixture_name}");
        assert_eq!(params.media_type, MediaType::Subtitle);
        assert_eq!(packets.len(), cues.len(), "packet count for {fixture_name}");
        for (pkt, cue) in packets.iter().zip(cues.iter()) {
            assert_eq!(pkt.pts, cue.pts_ms, "packet pts for {fixture_name}");
            assert_eq!(
                pkt.duration, cue.duration_ms,
                "packet duration for {fixture_name}"
            );
        }

        let decoded = decode_cues(codec_id, time_base, &packets);
        assert_cue_texts(&decoded, &cues, codec_id);
    }
}

/// The WebVTT codec encoder owns cue text, while the Matroska muxer
/// owns the D_WEBVTT/SUBTITLES id/settings/text block structure. This test
/// covers that composition in both directions against system FFmpeg.
#[test]
fn subtitle_encoder_matroska_ffmpeg_composition() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    let tmp = TempDir::new("subtitle_encoder_matroska_composition");
    let cues = &CUES[..2];

    // Encoder output -> Matroska mux -> FFmpeg extract.
    let encoded = encode_webvtt_cues(cues);
    for (packet, cue) in encoded.iter().zip(cues.iter()) {
        assert_eq!(
            packet.data.data(),
            cue.text.as_bytes(),
            "WebVTT codec encoder must emit cue text without a file timing line"
        );
        assert_eq!(packet.pts, cue.pts_ms * 1000);
        assert_eq!(packet.duration, cue.duration_ms * 1000);
    }

    let encoded_mkv = tmp.path("encoder_to_matroska.mkv");
    mux_packets_mkv(
        &encoded_mkv,
        CodecId::SubWebvtt,
        Rational::new(1, 1_000_000),
        &encoded,
    );

    let (_, _, stored) = demux_packets(&encoded_mkv);
    assert_eq!(stored.len(), cues.len());
    for (packet, cue) in stored.iter().zip(cues.iter()) {
        // The demuxer splits D_WEBVTT blocks into id/settings side data
        // (empty here) plus text-only data (matroska_parse_webvtt).
        assert_eq!(
            packet.data.data(),
            cue.text.as_bytes(),
            "stored D_WEBVTT/SUBTITLES payload"
        );
        assert!(packet.side_data.is_empty(), "stored D_WEBVTT side data");
    }

    let srt = ffmpeg_extract_srt(&encoded_mkv).expect("ffmpeg available");
    assert_extracted_srt(&srt, cues);

    // FFmpeg mux -> Matroska demux -> decoder. A cue identifier and
    // settings exercise FFmpeg's full id/settings/text block structure.
    let fixture = tmp.path("ffmpeg_input.vtt");
    std::fs::write(
        &fixture,
        "WEBVTT\n\ncue-1\n00:00:01.000 --> 00:00:03.500 align:start\nHello Oxmpeg\nsecond line\n",
    )
    .expect("write WebVTT fixture");
    let ffmpeg_mkv = tmp.path("ffmpeg_to_matroska.mkv");
    let mux = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&fixture)
        .args(["-c:s", "copy"])
        .arg(&ffmpeg_mkv)
        .output()
        .expect("run ffmpeg mux");
    assert!(
        mux.status.success(),
        "ffmpeg mux failed: {}",
        String::from_utf8_lossy(&mux.stderr)
    );

    let (params, time_base, packets) = demux_packets(&ffmpeg_mkv);
    assert_eq!(params.codec_id, CodecId::SubWebvtt);
    assert_eq!(packets.len(), 1);
    // The demuxer splits the D_WEBVTT block back into id/settings side
    // data and a text-only payload (matroska_parse_webvtt).
    let payload = std::str::from_utf8(packets[0].data.data()).expect("UTF-8 WebVTT payload");
    assert_eq!(payload, "Hello Oxmpeg\nsecond line", "WebVTT text body");
    assert_eq!(packets[0].side_data.len(), 2);
    assert_eq!(
        packets[0].side_data[0].data_type,
        PacketSideDataType::WebvttIdentifier
    );
    assert_eq!(packets[0].side_data[0].data, b"cue-1");
    assert_eq!(
        packets[0].side_data[1].data_type,
        PacketSideDataType::WebvttSettings
    );
    assert_eq!(packets[0].side_data[1].data, b"align:start");

    let expected = [Cue {
        pts_ms: 1000,
        duration_ms: 2500,
        text: "Hello Oxmpeg\nsecond line",
    }];
    let decoded = decode_cues(CodecId::SubWebvtt, time_base, &packets);
    assert_cue_texts(&decoded, &expected, CodecId::SubWebvtt);
}

/// MP4 subtitles: the muxer accepts a SubSrt stream, converts packets to
/// tx3g samples, and the demuxer exposes the track back as SubMovText.
/// (Full styling and FFmpeg interop gates live in fate_format_mp4_mux.)
#[test]
fn subtitle_mp4_mux_converts_srt() {
    let tmp = TempDir::new("subtitle_mp4_srt");
    let path = tmp.path("oxmpeg_fate_sub.mp4");
    let mut out = OutputContext::create(&path, "mp4", &[subtitle_stream(CodecId::SubSrt, &[])])
        .expect("create mp4 output");
    out.write_packet(&packet(1000, 2500, b"Hello Oxmpeg"))
        .expect("write subtitle packet");
    out.finish().expect("finish mp4 output");

    let (params, time_base, packets) = demux_packets(&path);
    assert_eq!(params.codec_id, CodecId::SubMovText);
    assert_eq!(params.media_type, MediaType::Subtitle);
    assert_eq!(time_base, Rational::new(1, 1000));
    // Leading empty sample, the cue, and the final empty end sample.
    assert_eq!(packets.len(), 3, "packet count");
    // tx3g sample: 2-byte length + bare text (no styles on this cue).
    let mut expected = vec![0u8, 12];
    expected.extend_from_slice(b"Hello Oxmpeg");
    assert_eq!(packets[1].data.data(), &expected[..]);
    assert_eq!(packets[1].pts, 1000);
    assert_eq!(packets[1].duration, 2500);
}

// ---------------------------------------------------------------------------
// ASS/SSA styling roundtrip through Matroska
// ---------------------------------------------------------------------------

/// A styled ASS header, the part Matroska carries in CodecPrivate: script
/// info plus three styles with different fonts, colours, alignments and
/// margins.
const STYLED_ASS_HEADER: &[u8] = b"[Script Info]
Title: ASS roundtrip fixture
ScriptType: v4.00+
WrapStyle: 0
PlayResX: 640
PlayResY: 480
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,10,10,10,1
Style: TopTitle,Times New Roman,28,&H0000FFFF,&H00FF00FF,&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,3,2,8,20,20,20,1
Style: Sign,DejaVu Sans,18,&H00FF00FF,&H000000FF,&H00000000,&H00000000,0,-1,0,0,90,110,1,5,1,1,0,5,40,40,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
";

/// Canonical `S_TEXT/ASS` block payloads (FFmpeg assdec form) with their
/// millisecond timestamps: layer, style, speaker, margins, effect and text
/// all differ between events.
const STYLED_ASS_EVENTS: [(&[u8], i64, i64); 3] = [
    (
        b"0,0,Default,,0,0,0,,Hello, world - with a comma",
        1000,
        2500,
    ),
    (
        b"1,1,TopTitle,Speaker,10,20,30,,{\\pos(320,40)}Top title{\\b1} bold{\\b0}",
        4000,
        2000,
    ),
    (
        b"2,2,Sign,,0,0,0,Fade,,A sign\\Nwith a line break",
        7250,
        2500,
    ),
];

/// Decode and re-encode canonical ASS payloads, returning the encoded
/// packets and the header the encoder exposes as extradata.
fn encode_ass_events(header: &[u8], events: &[(&[u8], i64, i64)]) -> (Vec<Packet>, Vec<u8>) {
    let mut params = CodecParameters::new(CodecId::SubSsa, MediaType::Subtitle);
    params.time_base = Rational::new(1, 1000);
    params.extradata = header.to_vec();
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("open ASS decoder");

    let mut builder = EncoderBuilder::new(CodecId::SubSsa, MediaType::Subtitle);
    builder.time_base = Rational::new(1, 1_000_000);
    builder.extradata = header.to_vec();
    let mut encoder = builder.open().expect("open ASS encoder");

    let mut encoded = Vec::new();
    for &(payload, pts_ms, duration_ms) in events {
        decoder
            .send_packet(Some(&packet(pts_ms, duration_ms, payload)))
            .expect("decode ASS event");
        let frame = decoder.receive_frame().expect("ASS frame");
        encoder.send_frame(Some(&frame)).expect("encode ASS event");
        encoded.push(encoder.receive_packet().expect("ASS packet"));
    }
    let extradata = encoder.extradata().expect("ASS encoder exposes header");
    (encoded, extradata)
}

/// ASS -> Matroska -> ASS: the CodecPrivate header (styles, fonts, colours,
/// positions), every event payload and its timing must survive, and the ASS
/// file written back must still carry the styles and the dialogue fields.
#[test]
fn ass_styles_survive_matroska_roundtrip() {
    let tmp = TempDir::new("ass_styles_roundtrip");

    // Decode -> encode keeps each payload byte for byte and the header.
    let (encoded, header) = encode_ass_events(STYLED_ASS_HEADER, &STYLED_ASS_EVENTS);
    assert_eq!(header, STYLED_ASS_HEADER, "ASS encoder extradata");
    for (pkt, &(payload, _, _)) in encoded.iter().zip(STYLED_ASS_EVENTS.iter()) {
        assert_eq!(
            pkt.data.data(),
            payload,
            "ASS payload must survive decode+encode"
        );
    }

    // Mux to Matroska: styles go into CodecPrivate.
    let mkv = tmp.path("styled.mkv");
    let stream =
        subtitle_stream_with_time_base(CodecId::SubSsa, &header, Rational::new(1, 1_000_000));
    let mut out = OutputContext::create(&mkv, "matroska", &[stream]).expect("create Matroska");
    for pkt in &encoded {
        out.write_packet(pkt).expect("write ASS packet");
    }
    out.finish().expect("finish Matroska");

    // Demux: CodecPrivate comes back as extradata and blocks are untouched.
    let (params, time_base, packets) = demux_packets(&mkv);
    assert_eq!(params.codec_id, CodecId::SubSsa);
    assert_eq!(
        params.extradata, STYLED_ASS_HEADER,
        "the ASS header with [V4+ Styles] must live in CodecPrivate"
    );
    assert_eq!(packets.len(), STYLED_ASS_EVENTS.len());
    for (pkt, &(payload, pts_ms, duration_ms)) in packets.iter().zip(STYLED_ASS_EVENTS.iter()) {
        assert_eq!(pkt.data.data(), payload, "stored ASS payload");
        assert_eq!((pkt.pts, pkt.duration), (pts_ms, duration_ms), "ASS timing");
    }

    // Write the demuxed stream back as an ASS file.
    let ass = tmp.path("back.ass");
    let stream = subtitle_stream_with_time_base(CodecId::SubSsa, &params.extradata, time_base);
    let mut out = OutputContext::create(&ass, "ass", &[stream]).expect("create ASS output");
    for pkt in &packets {
        out.write_packet(pkt).expect("write ASS file packet");
    }
    out.finish().expect("finish ASS file");
    let text = std::fs::read_to_string(&ass).expect("read ASS output");

    for style in ["Style: Default,", "Style: TopTitle,", "Style: Sign,"] {
        assert!(text.contains(style), "missing {style:?} in:\n{text}");
    }
    for line in [
        "Dialogue: 0,0:00:01.00,0:00:03.50,Default,,0,0,0,,Hello, world - with a comma",
        "Dialogue: 1,0:00:04.00,0:00:06.00,TopTitle,Speaker,10,20,30,,{\\pos(320,40)}Top title{\\b1} bold{\\b0}",
        "Dialogue: 2,0:00:07.25,0:00:09.75,Sign,,0,0,0,Fade,,A sign\\Nwith a line break",
    ] {
        assert!(text.contains(line), "missing {line:?} in:\n{text}");
    }
}
