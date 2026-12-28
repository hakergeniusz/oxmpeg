//! Conformance tests for `oxmpeg-format-subtitle-mux`.
//!
//! Each test feeds the muxer the same packets FFmpeg's matching subtitle
//! demuxer produces for a small generated input file, and compares the output
//! byte for byte with a golden file captured from FFmpeg. When `ffmpeg` is on
//! PATH the golden file is also regenerated live and checked again, so a
//! muxer regression and a stale golden are both caught.
//!
//! The golden files were produced with (FFmpeg n9.1):
//!
//! ```text
//! ffmpeg -i in.srt  -c:s copy out.srt
//! ffmpeg -i in.vtt  -c:s copy out.vtt
//! ffmpeg -i in.ass  -c:s copy out.ass
//! ```
//!
//! There is no subtitle demuxer in oxmpeg yet, so the packet lists are built
//! by the small demuxer-shaped helpers below instead of by demuxing an MKV.

mod common;

// Link the muxer registrations into this test binary.
use oxmpeg_format_subtitle_mux as _;

use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::OutputContext;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension};

/// SubRip input, in the shape `srtdec.c` turns into two packets.
const SRT_INPUT: &str = "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n";

/// WebVTT input: a plain cue and a cue with an identifier and settings.
const VTT_INPUT: &str = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello\n\n\
cue-two\n00:00:04.500 --> 00:00:06.250 align:start position:10%\nWorld,\nline two\n";

/// ASS input with Script Info, a V4+ Styles section and two dialogues.
const ASS_INPUT: &str = "[Script Info]\n; A comment\nTitle: Test\nScriptType: v4.00+\n\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello\n\
Dialogue: 1,0:00:04.50,0:00:06.25,Default,Bob,0,0,0,,{\\i1}World{\\i0},\\Nline two\n";

/// `ffmpeg -i in.srt -c:s copy out.srt`
const SRT_GOLDEN: &[u8] = b"1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n\n";

/// `ffmpeg -i in.vtt -c:s copy out.vtt`
const VTT_GOLDEN: &[u8] = b"WEBVTT\n\n00:01.000 --> 00:03.000\nHello\n\n\
cue-two\n00:04.500 --> 00:06.250 align:start position:10%\nWorld,\nline two\n";

/// `ffmpeg -i in.ass -c:s copy out.ass`
const ASS_GOLDEN: &[u8] = ASS_INPUT.as_bytes();

fn subtitle_stream(codec_id: CodecId, time_base: Rational, extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
    params.extradata = extradata.to_vec();
    let mut stream = Stream::new(0, params);
    stream.time_base = time_base;
    stream
}

fn packet(text: &[u8], pts: i64, duration: i64) -> Packet {
    let mut packet = Packet::from_slice(text);
    packet.pts = pts;
    packet.dts = pts;
    packet.duration = duration;
    packet
}

/// Mux `packets` into `format` and return the file bytes.
fn mux(format: &str, stream: Stream, packets: &[Packet]) -> Vec<u8> {
    let tmp = TempDir::new(&format!("subtitle_{format}"));
    let path = tmp.path(&format!("out.{format}"));
    let mut out = OutputContext::create(&path, format, &[stream]).unwrap();
    for packet in packets {
        out.write_packet(packet).unwrap();
    }
    out.finish().unwrap();
    std::fs::read(&path).unwrap()
}

/// Clock value of `HH:MM:SS,mmm` / `HH:MM:SS.mmm` in milliseconds.
fn parse_clock(clock: &str) -> i64 {
    let (hms, fraction) = clock
        .split_once(',')
        .or_else(|| clock.split_once('.'))
        .expect("clock separator");
    let fields: Vec<i64> = hms.split(':').map(|f| f.parse().unwrap()).collect();
    let seconds: i64 = match fields.as_slice() {
        [m, s] => m * 60 + s,
        [h, m, s] => h * 3600 + m * 60 + s,
        other => panic!("bad clock {other:?}"),
    };
    seconds * 1000 + fraction.parse::<i64>().unwrap()
}

/// Packets `srtdec.c` emits for a clean SRT file.
fn srt_packets(input: &str) -> Vec<Packet> {
    input
        .split("\n\n")
        .filter(|block| !block.trim().is_empty())
        .map(|block| {
            let mut lines = block.lines();
            let _index = lines.next().unwrap();
            let timing = lines.next().unwrap();
            let text = lines.collect::<Vec<_>>().join("\n");
            let (start, end) = timing.split_once(" --> ").unwrap();
            let start = parse_clock(start);
            packet(text.as_bytes(), start, parse_clock(end) - start)
        })
        .collect()
}

/// Packets `webvttdec.c` emits for a clean WebVTT file.
fn vtt_packets(input: &str) -> Vec<Packet> {
    input
        .split("\n\n")
        .filter(|chunk| !chunk.trim().is_empty() && !chunk.starts_with("WEBVTT"))
        .map(|chunk| {
            let mut lines: Vec<&str> = chunk.lines().collect();
            let identifier = if lines[0].contains("-->") {
                None
            } else {
                Some(lines.remove(0))
            };
            let timing = lines.remove(0);
            let text = lines.join("\n");
            let (start, rest) = timing.split_once(" --> ").unwrap();
            let (end, settings) = match rest.split_once(' ') {
                Some((end, settings)) => (end, Some(settings)),
                None => (rest, None),
            };
            let start = parse_clock(start);
            let mut packet = packet(text.as_bytes(), start, parse_clock(end) - start);
            if let Some(identifier) = identifier {
                packet.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttIdentifier,
                    data: identifier.as_bytes().to_vec(),
                });
            }
            if let Some(settings) = settings {
                packet.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttSettings,
                    data: settings.as_bytes().to_vec(),
                });
            }
            packet
        })
        .collect()
}

/// ASS clock (`H:MM:SS.cc`) in centiseconds.
fn parse_ass_clock(clock: &str) -> i64 {
    let (hms, centiseconds) = clock.split_once('.').expect("ASS clock separator");
    let fields: Vec<i64> = hms.split(':').map(|f| f.parse().unwrap()).collect();
    (fields[0] * 3600 + fields[1] * 60 + fields[2]) * 100 + centiseconds.parse::<i64>().unwrap()
}

/// Header extradata and packets `assdec.c` emits for an ASS file.
fn ass_packets(input: &str) -> (Vec<u8>, Vec<Packet>) {
    let mut header = String::new();
    let mut packets = Vec::new();
    let mut readorder = 0u32;
    for line in input.lines() {
        let Some(rest) = line.strip_prefix("Dialogue: ") else {
            header.push_str(line);
            header.push('\n');
            continue;
        };
        let fields: Vec<&str> = rest.splitn(10, ',').collect();
        let layer = fields[0];
        let start = parse_ass_clock(fields[1]);
        let end = parse_ass_clock(fields[2]);
        let tail = fields[3..].join(",");
        packets.push(packet(
            format!("{readorder},{layer},{tail}").as_bytes(),
            start,
            end - start,
        ));
        readorder += 1;
    }
    (header.into_bytes(), packets)
}

/// Re-mux `input` with FFmpeg, or `None` when no ffmpeg is installed.
fn ffmpeg_remux(tmp: &TempDir, input_name: &str, input: &[u8], format: &str) -> Option<Vec<u8>> {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return None;
    }
    let in_path = tmp.path(input_name);
    let out_path = tmp.path(&format!("ffmpeg-out.{format}"));
    std::fs::write(&in_path, input).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&in_path)
        .args(["-c:s", "copy", "-f", format])
        .arg(&out_path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed for {input_name}");
    Some(std::fs::read(&out_path).unwrap())
}

#[test]
fn muxers_are_registered() {
    for (name, extension, codec) in [
        ("srt", "srt", CodecId::SubSrt),
        ("webvtt", "vtt", CodecId::SubWebvtt),
        ("ass", "ass", CodecId::SubSsa),
        ("ass", "ssa", CodecId::SubSsa),
        ("ttml", "ttml", CodecId::SubTtml),
    ] {
        let factory = find_muxer_by_name(name).unwrap_or_else(|| panic!("{name} muxer"));
        assert_eq!(factory.descriptor().subtitle_codec, codec);
        assert_eq!(
            guess_muxer_by_extension(extension).map(|f| f.descriptor().name),
            Some(name)
        );
    }
}

#[test]
fn srt_muxer_matches_ffmpeg() {
    let packets = srt_packets(SRT_INPUT);
    assert_eq!(packets.len(), 2);
    let ours = mux(
        "srt",
        subtitle_stream(CodecId::SubSrt, Rational::new(1, 1000), &[]),
        &packets,
    );
    assert_eq!(
        ours, SRT_GOLDEN,
        "SRT output differs from the FFmpeg golden"
    );

    let tmp = TempDir::new("subtitle_srt_ffmpeg");
    if let Some(reference) = ffmpeg_remux(&tmp, "in.srt", SRT_INPUT.as_bytes(), "srt") {
        assert_eq!(ours, reference, "SRT output differs from live ffmpeg");
    }
}

#[test]
fn webvtt_muxer_matches_ffmpeg() {
    let packets = vtt_packets(VTT_INPUT);
    assert_eq!(packets.len(), 2);
    let ours = mux(
        "webvtt",
        subtitle_stream(CodecId::SubWebvtt, Rational::new(1, 1000), &[]),
        &packets,
    );
    assert_eq!(
        ours, VTT_GOLDEN,
        "WebVTT output differs from the FFmpeg golden"
    );

    let tmp = TempDir::new("subtitle_vtt_ffmpeg");
    if let Some(reference) = ffmpeg_remux(&tmp, "in.vtt", VTT_INPUT.as_bytes(), "webvtt") {
        assert_eq!(ours, reference, "WebVTT output differs from live ffmpeg");
    }
}

/// TTML has no demuxer in FFmpeg (only the muxer, `ttmlenc.c`), so instead of
/// a golden byte comparison this checks the document structure, the escaped
/// text and well-formedness with `xmllint` when it is installed.
#[test]
fn ttml_muxer_writes_well_formed_document() {
    let packets = [
        packet(b"Hello & <world>\nsecond line", 1000, 2000),
        packet(b"Late cue", 3_723_004, 2_002),
    ];
    let ours = mux(
        "ttml",
        subtitle_stream(CodecId::SubTtml, Rational::new(1, 1000), &[]),
        &packets,
    );
    let text = String::from_utf8(ours).expect("TTML output is UTF-8");
    assert!(
        text.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n"),
        "{text}"
    );
    assert!(text.contains("begin=\"00:00:01.000\""), "{text}");
    assert!(
        text.contains("end=\"00:00:03.000\">Hello &amp; &lt;world&gt;<br/>second line</p>"),
        "{text}"
    );
    assert!(text.contains("begin=\"01:02:03.004\""), "{text}");
    assert!(text.ends_with("    </div>\n  </body>\n</tt>\n"), "{text}");

    let tmp = TempDir::new("subtitle_ttml_xml");
    let path = tmp.path("out.ttml");
    std::fs::write(&path, &text).unwrap();
    if Command::new("xmllint").arg("--version").output().is_ok() {
        let status = Command::new("xmllint")
            .arg("--noout")
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success(), "xmllint rejected:\n{text}");
    } else {
        eprintln!("SKIP: xmllint not available");
    }
}

/// ffmpeg must read the WebVTT we write (escaped arrow, generated cue
/// settings, STYLE block) and carry the cue metadata through a remux.
#[test]
fn ffmpeg_reads_our_webvtt_cue_metadata() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }

    let mut params = CodecParameters::new(CodecId::SubWebvtt, MediaType::Subtitle);
    params.width = 1000;
    params.height = 1000;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 1000);
    stream.metadata.set("webvtt_style", "::cue { color: red }");

    let mut first = packet(b"before --> after", 1000, 2000);
    first.side_data.push(PacketSideData {
        data_type: PacketSideDataType::WebvttIdentifier,
        data: b"id-1".to_vec(),
    });
    first.side_data.push(PacketSideData {
        data_type: PacketSideDataType::SubtitlePosition,
        data: [100i32, 600, 500, 700]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    });
    let packets = [first, packet(b"second", 4500, 1500)];

    let ours = mux("webvtt", stream, &packets);
    let text = String::from_utf8_lossy(&ours).into_owned();
    assert!(
        text.starts_with("WEBVTT\n\nSTYLE\n::cue { color: red }\n"),
        "{text}"
    );
    assert!(
        text.contains("id-1\n00:01.000 --> 00:03.000 align:start line:60% position:10%"),
        "{text}"
    );
    assert!(text.contains("before --&gt; after"), "{text}");

    let tmp = TempDir::new("subtitle_vtt_metadata_ffmpeg");
    let in_path = tmp.path("ours.vtt");
    let out_path = tmp.path("ffmpeg.vtt");
    std::fs::write(&in_path, &ours).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&in_path)
        .args(["-c:s", "copy", "-f", "webvtt"])
        .arg(&out_path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg could not read our WebVTT");

    let remuxed = String::from_utf8(std::fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(remuxed.matches(" --> ").count(), 2, "{remuxed}");
    assert!(remuxed.contains("id-1"), "{remuxed}");
    assert!(
        remuxed.contains("align:start line:60% position:10%"),
        "{remuxed}"
    );
    assert!(remuxed.contains("before --&gt; after"), "{remuxed}");
}

#[test]
fn ass_muxer_matches_ffmpeg() {
    let (extradata, packets) = ass_packets(ASS_INPUT);
    assert_eq!(packets.len(), 2);
    let ours = mux(
        "ass",
        subtitle_stream(CodecId::SubSsa, Rational::new(1, 100), &extradata),
        &packets,
    );
    assert_eq!(
        ours, ASS_GOLDEN,
        "ASS output differs from the FFmpeg golden"
    );

    let tmp = TempDir::new("subtitle_ass_ffmpeg");
    if let Some(reference) = ffmpeg_remux(&tmp, "in.ass", ASS_INPUT.as_bytes(), "ass") {
        assert_eq!(ours, reference, "ASS output differs from live ffmpeg");
    }
}
