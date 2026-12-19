//! FLV mux -> demux roundtrip with the AMF keyframe index.
//!
//! The muxer writes `flvflags add_keyframe_index` metadata (filepositions and
//! times) and shifts the media data to make room for it. This test muxes a
//! real file, checks the index does not break header parsing (duration is
//! read back from onMetaData), and that every packet survives.

// Link the registry entries into the test binary.
use oxmpeg_format_flv_demux as _;
use oxmpeg_format_flv_mux as _;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "oxmpeg_flv_index_roundtrip_{}_{}.flv",
        std::process::id(),
        name
    ))
}

fn video_stream() -> Stream {
    let mut par = CodecParameters::new(CodecId::H264, MediaType::Video);
    par.width = 64;
    par.height = 48;
    // AVCDecoderConfigurationRecord: version 1, profile 66, one SPS.
    par.extradata = vec![
        0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42, 0x00, 0x00, 0x03,
    ];
    let mut stream = Stream::new(0, par);
    stream.time_base = Rational::new(1, 1000);
    stream.duration = 1000;
    stream
}

#[test]
fn keyframe_indexed_file_roundtrips_through_the_demuxer() {
    let path = temp_path("roundtrip");
    // (dts, payload, keyframe)
    let written: Vec<(i64, Vec<u8>, bool)> = vec![
        (0, b"\x00\x00\x00\x02\x65\xaa".to_vec(), true),
        (200, b"\x00\x00\x00\x02\x41\xbb".to_vec(), false),
        (400, b"\x00\x00\x00\x02\x65\xcc".to_vec(), true),
        (600, b"\x00\x00\x00\x02\x41\xdd".to_vec(), false),
        (800, b"\x00\x00\x00\x02\x65\xee".to_vec(), true),
    ];

    {
        let mut out = OutputContext::create_with_options(
            path.to_str().unwrap(),
            "flv",
            &[video_stream()],
            &[("flvflags".to_string(), "add_keyframe_index".to_string())],
            &[],
        )
        .unwrap();
        for (dts, data, key) in &written {
            let mut p = Packet::from_slice(data);
            p.stream_index = 0;
            p.pts = *dts;
            p.dts = *dts;
            p.duration = 200;
            if *key {
                p.flags = PacketFlags::KEY;
            }
            out.write_packet(&p).unwrap();
        }
        out.finish().unwrap();
    }

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    // onMetaData carries the patched duration: last pts + duration = 1.0 s.
    assert_eq!(ctx.duration, 1_000_000);
    assert_eq!(ctx.nb_streams(), 1);

    let mut read = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => read.push((p.dts, p.data.data().to_vec())),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    let expected: Vec<_> = written
        .iter()
        .map(|(dts, data, _)| (*dts, data.clone()))
        .collect();
    assert_eq!(read, expected, "payloads and timestamps must roundtrip");

    // ffprobe agrees on the container and duration when available.
    if std::process::Command::new("ffprobe")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration,format_name",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("format_name=flv"), "ffprobe output: {text}");
        assert!(text.contains("duration=1.000000"), "ffprobe output: {text}");
    }

    std::fs::remove_file(&path).unwrap();
}
