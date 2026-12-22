//! FLV mux -> demux roundtrip.
//!
//! The Oxmpeg FLV muxer writes the header, onMetaData (with duration and
//! filesize patched in the trailer), sequence headers and media tags; the
//! demuxer reads them back. This checks packet payloads and timestamps survive
//! the roundtrip, that ffprobe sees the duration written into onMetaData, that
//! seeking works on a file without an AMF keyframe index, and (when ffmpeg is
//! available) that a real `-flvflags add_keyframe_index` file seeks through
//! its index.

use oxmpeg_format_flv_demux as _;
use oxmpeg_format_flv_mux as _;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{SeekFlags, Stream};

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "oxmpeg_flv_roundtrip_{}_{}.flv",
        std::process::id(),
        name
    ))
}

fn video_stream() -> Stream {
    let mut par = CodecParameters::new(CodecId::H264, MediaType::Video);
    par.width = 64;
    par.height = 48;
    // AVCDecoderConfigurationRecord: version 1, profile 66, 1 SPS, no PPS.
    par.extradata = vec![
        0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42, 0x00, 0x00, 0x03,
    ];
    let mut stream = Stream::new(0, par);
    stream.time_base = Rational::new(1, 1000); // FLV tags are in ms
    stream.duration = 2;
    stream
}

fn audio_stream() -> Stream {
    let mut par = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    par.sample_rate = 44100;
    par.channel_layout = ChannelLayout::stereo();
    par.bit_rate = 32_000;
    par.bits_per_coded_sample = 16;
    par.extradata = vec![0x12, 0x10]; // AudioSpecificConfig
    let mut stream = Stream::new(1, par);
    stream.time_base = Rational::new(1, 1000);
    stream.duration = 123;
    stream
}

#[test]
fn mux_demux_roundtrip() {
    let path = temp_path("roundtrip");
    // (stream index, dts, payload, keyframe)
    let written: Vec<(usize, i64, Vec<u8>, bool)> = vec![
        (0, 0, b"\x00\x00\x00\x02\x65\xaa".to_vec(), true),
        (1, 0, b"\x01\x02".to_vec(), true),
        (0, 200, b"\x00\x00\x00\x02\x41\xbb".to_vec(), false),
        (1, 23, b"\x03\x04".to_vec(), true),
    ];

    {
        let mut out = OutputContext::create(
            path.to_str().unwrap(),
            "flv",
            &[video_stream(), audio_stream()],
        )
        .unwrap();
        for (stream_index, dts, data, key) in &written {
            let mut p = Packet::from_slice(data);
            p.stream_index = *stream_index;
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

    // ffprobe reads the duration from onMetaData: the last video packet ends
    // at 200 + 200 ms, so the trailer patches 0.4 s.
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
        assert!(text.contains("duration=0.400000"), "ffprobe output: {text}");
    }

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ctx.nb_streams(), 2);
    assert_eq!(ctx.streams[0].codec_params.codec_id, CodecId::H264);
    assert_eq!(ctx.streams[1].codec_params.codec_id, CodecId::Aac);
    assert!(!ctx.streams[0].codec_params.extradata.is_empty());
    assert_eq!(ctx.streams[1].codec_params.extradata, vec![0x12, 0x10]);
    assert_eq!(ctx.streams[0].time_base, Rational::new(1, 1000));

    let mut read = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => read.push((p.stream_index, p.dts, p.data.data().to_vec())),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    let expected: Vec<_> = written
        .iter()
        .map(|(i, dts, data, _)| (*i, *dts, data.clone()))
        .collect();
    assert_eq!(read, expected, "payloads and timestamps must roundtrip");

    // Seek without an AMF index: BACKWARD anchors on the preceding key packet
    // of the stream (the keyframe at 0), forward on the first packet at or
    // after the target (the video packet at 200).
    ctx.seek(0, 100, SeekFlags::BACKWARD).unwrap();
    let p = ctx.read_packet().unwrap();
    assert_eq!((p.stream_index, p.dts), (0, 0));

    ctx.seek(0, 100, SeekFlags::empty()).unwrap();
    let p = ctx.read_packet().unwrap();
    assert_eq!((p.stream_index, p.dts), (0, 200));

    std::fs::remove_file(&path).unwrap();
}

/// End-to-end seek through an index written by FFmpeg itself
/// (`-flvflags add_keyframe_index`). Skipped when ffmpeg/libx264 are not
/// available.
#[test]
fn seek_with_real_ffmpeg_keyframe_index() {
    let ffmpeg_works = std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ffmpeg_works {
        return;
    }
    let src = temp_path("idx_src");
    let path = temp_path("idx");
    let generated = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=10",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "5",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-f",
            "flv",
        ])
        .arg(&src)
        .status();
    if !generated.is_ok_and(|s| s.success()) {
        return;
    }
    let remuxed = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&src)
        .args(["-c", "copy", "-flvflags", "add_keyframe_index"])
        .arg(&path)
        .status();
    if !remuxed.is_ok_and(|s| s.success()) {
        return;
    }

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut keyframes = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => {
                if p.flags.contains(PacketFlags::KEY) {
                    keyframes.push(p.dts);
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    assert!(keyframes.len() >= 3, "keyframes: {keyframes:?}");

    // Seek into the middle of the second GOP: without the index the cursor
    // would stop at the next packet, while the index jumps to the next
    // keyframe.
    let target = keyframes[1] + (keyframes[2] - keyframes[1]) / 2;
    ctx.seek(0, target, SeekFlags::empty()).unwrap();
    let p = ctx.read_packet().unwrap();
    assert!(
        p.flags.contains(PacketFlags::KEY),
        "seek must land on a keyframe"
    );
    assert_eq!(p.dts, keyframes[2], "seek must use the AMF keyframe index");

    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(&src).unwrap();
}

/// Enhanced-RTMP HEVC: the sequence tag carries hvcC with the `hvc1` fourcc
/// extended header, and coded-frame payloads survive mux -> demux unchanged.
#[test]
fn hevc_mux_demux_roundtrip_payload_parity() {
    let path = temp_path("hevc_roundtrip");

    // Minimal hvcC record: 23-byte header, no arrays, lengthSizeMinusOne = 3.
    let mut hvcc = vec![0u8; 23];
    hvcc[0] = 1; // configurationVersion
    hvcc[1] = 0x01; // Main profile
    hvcc[12] = 93; // level_idc
    hvcc[21] = 0x0f; // lengthSizeMinusOne = 3

    let mut par = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    par.width = 64;
    par.height = 48;
    par.extradata = hvcc.clone();
    let mut stream = Stream::new(0, par);
    stream.time_base = Rational::new(1, 1000);
    stream.duration = 80;

    let frame_a: &[u8] = &[0, 0, 0, 4, 0x26, 0x01, 0xaa, 0xbb];
    let frame_b: &[u8] = &[0, 0, 0, 3, 0x02, 0x01, 0xcc];
    let mut a = Packet::from_slice(frame_a);
    a.pts = 0;
    a.dts = 0;
    a.duration = 40;
    a.flags = PacketFlags::KEY;
    let mut b = Packet::from_slice(frame_b);
    b.pts = 80;
    b.dts = 40;
    b.duration = 40; // pts != dts -> CodedFrames plus 3-byte composition time

    {
        let mut out = OutputContext::create(path.to_str().unwrap(), "flv", &[stream]).unwrap();
        out.write_packet(&a).unwrap();
        out.write_packet(&b).unwrap();
        out.finish().unwrap();
    }

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codec_params.codec_id, CodecId::Hevc);
    assert_eq!(ctx.streams[0].codec_params.extradata, hvcc);
    let mut read = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => read.push((p.pts, p.dts, p.data.data().to_vec())),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    assert_eq!(read, [(0, 0, frame_a.to_vec()), (80, 40, frame_b.to_vec())]);
}
