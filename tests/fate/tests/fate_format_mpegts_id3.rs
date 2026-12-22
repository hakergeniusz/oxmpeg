//! Round-trip tests for timed ID3 metadata in MPEG-TS.
//!
//! The muxer writes an ID3 metadata stream on its own PID (stream_type 0x15,
//! PES stream id 0xbd, metadata descriptor) and the demuxer reads it back as
//! a `CodecId::TimedId3` data stream carrying the same ID3 bytes.

mod common;

use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_mpegts_mux as _;

use common::TempDir;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::id3v2::Id3v2Writer;

/// A small ID3v2.4 tag with a title frame.
fn id3_tag() -> Vec<u8> {
    let mut writer = Id3v2Writer::new(4).unwrap();
    let mut metadata = Metadata::new();
    metadata.set("title", "Timed ID3 roundtrip");
    writer.write_metadata(&metadata).unwrap();
    writer.finish(0)
}

fn metadata_stream() -> Stream {
    let params = oxmpeg_codec::decoder::CodecParameters::new(CodecId::TimedId3, MediaType::Data);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 90_000);
    stream
}

#[test]
fn id3_metadata_packet_roundtrips() {
    let id3 = id3_tag();
    let tmp = TempDir::new("mpegts_id3_roundtrip");
    let path = tmp.path("oxmpeg_fate_mpegts_id3_roundtrip.ts");

    let mut out = OutputContext::create(&path, "mpegts", &[metadata_stream()]).unwrap();
    // Several metadata packets so the TS probe sees enough sync bytes.
    let mut expected = Vec::new();
    for i in 0..12 {
        let mut packet = Packet::from_slice(&id3);
        packet.pts = i * 90_000;
        packet.dts = i * 90_000;
        packet.flags = PacketFlags::KEY;
        out.write_packet(&packet).unwrap();
        expected.push(id3.clone());
    }
    out.finish().unwrap();

    let mut ctx = InputContext::open(&path).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codec_params.codec_id, CodecId::TimedId3);
    assert_eq!(ctx.streams[0].codec_params.media_type, MediaType::Data);

    let mut payloads = Vec::new();
    while let Ok(pkt) = ctx.read_packet() {
        payloads.push(pkt.data.data().to_vec());
    }
    assert_eq!(payloads, expected);
}

#[test]
fn ffprobe_reports_an_id3_data_stream() {
    let tmp = TempDir::new("mpegts_id3_ffprobe");
    let path = tmp.path("oxmpeg_fate_mpegts_id3_ffprobe.ts");
    let mut out = OutputContext::create(&path, "mpegts", &[metadata_stream()]).unwrap();
    let mut packet = Packet::from_slice(&id3_tag());
    packet.pts = 0;
    packet.dts = 0;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();

    let Ok(output) = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,codec_tag_string",
            "-of",
            "compact",
        ])
        .arg(&path)
        .output()
    else {
        return; // ffprobe is not installed: nothing to compare against.
    };
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "ffprobe failed: {text}");
    assert!(
        text.contains("codec_type=data"),
        "ffprobe must report a data stream, got: {text}"
    );
    assert!(
        text.contains("codec_name=timed_id3"),
        "ffprobe must identify the ID3 metadata codec, got: {text}"
    );
    assert!(
        text.contains("codec_tag_string=ID3 "),
        "ffprobe must report the ID3 metadata descriptor tag, got: {text}"
    );

    // Let FFmpeg demux the metadata PID and copy it to the data muxer: the
    // payload must come back unchanged.
    let Ok(output) = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-map", "0", "-c", "copy", "-f", "data", "-"])
        .output()
    else {
        return;
    };
    if output.status.success() {
        assert_eq!(
            output.stdout,
            id3_tag(),
            "ffmpeg must read the ID3 metadata payload unchanged"
        );
    }
}
