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
//! - Subtitle encoders emit file-format packets (SRT/WebVTT timing
//!   lines, ASS Dialogue lines) rather than Matroska packet formats,
//!   so encoder -> Matroska composition is not asserted here.

mod common;

use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_webm as _;
// Link the subtitle codec adapters into the test binary.
use oxmpeg_ass_oxideav as _;
use oxmpeg_subtitle_oxideav as _;

use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideDataType};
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

fn subtitle_stream(codec_id: CodecId, extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
    params.extradata = extradata.to_vec();
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);
    stream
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

/// The Matroska packet payload FFmpeg produces for one cue.
fn matroska_payload(codec_id: CodecId, cue: &Cue, index: usize) -> Vec<u8> {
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
        let payload = matroska_payload(codec_id, cue, i);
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
                    matroska_payload(codec_id, cue, i).as_slice(),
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
    out.write_packet(&packet(
        1000,
        2500,
        b"cue-1\nalign:start position:10%\nHello\nworld",
    ))
    .expect("write webvtt packet");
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
