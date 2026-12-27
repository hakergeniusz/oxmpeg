//! Unit, roundtrip and external-tool tests for the ASF muxer.
//!
//! The roundtrip tests write a file with the muxer and read it back with the
//! ASF demuxer, comparing packet payloads and timestamps.  When `ffprobe` /
//! `ffmpeg` are available the files are also validated with them (same
//! pattern as the ASF demuxer tests).

use std::path::{Path, PathBuf};
use std::process::Command;

use mjpeg_native::encode_still;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{SeekFlags, Stream};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension};
use oxmpeg_format_asf_demux as _; // register the ASF demuxer

use super::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(dir).join(format!(
        "oxmpeg_asf_mux_{}_{}_{}",
        std::process::id(),
        name,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ))
}

fn tool_available(tool: &str) -> bool {
    Command::new(tool)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Run ffprobe and return its key=value output, or None when unavailable.
fn ffprobe(path: &Path) -> Option<String> {
    if !tool_available("ffprobe") {
        return None;
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=format_name,duration",
            "-show_entries",
            "stream=codec_name,codec_type,channels,sample_rate,width,height",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .expect("failed to run ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Decode the file with ffmpeg into raw output; returns None when ffmpeg is
/// unavailable.
fn ffmpeg_decode(path: &Path, format: &str) -> Option<Vec<u8>> {
    if !tool_available("ffmpeg") {
        return None;
    }
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", format, "-"])
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "ffmpeg reported errors on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(out.stdout)
}

fn pcm_stream() -> Stream {
    let mut par = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    par.sample_rate = 8000;
    par.channel_layout = ChannelLayout::unspec(1);
    par.block_align = 2;
    par.bits_per_coded_sample = 16;
    par.bit_rate = 8000 * 2 * 8;
    par.codec_tag = 1;
    let mut stream = Stream::new(0, par);
    stream.time_base = Rational::new(1, 1000);
    stream
}

/// Ten 40 ms PCM packets (320 samples each), timestamps in milliseconds.
fn pcm_packets() -> Vec<Packet> {
    (0..10)
        .map(|i| {
            let data: Vec<u8> = (0..640u32)
                .map(|j| ((i * 37 + i64::from(j) * 3).wrapping_mul(11) & 0xff) as u8)
                .collect();
            let mut pkt = Packet::new();
            pkt.stream_index = 0;
            pkt.pts = i * 40;
            pkt.dts = i * 40;
            pkt.duration = 40;
            pkt.flags = PacketFlags::KEY;
            pkt.data = Buffer::from_slice(&data);
            pkt
        })
        .collect()
}

fn read_all_packets(input: &mut InputContext) -> Vec<Packet> {
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
    }
    packets
}

fn mux(path: &Path, stream: &Stream, packets: &[Packet]) {
    let mut out =
        OutputContext::create(path.to_str().unwrap(), "asf", std::slice::from_ref(stream)).unwrap();
    for pkt in packets {
        out.write_packet(pkt).unwrap();
    }
    out.finish().unwrap();
}

// ---------------------------------------------------------------------------
// Registration and options
// ---------------------------------------------------------------------------

#[test]
fn registered_as_asf() {
    assert!(find_muxer_by_name("asf").is_some());
    assert!(guess_muxer_by_extension("asf").is_some());
    assert!(guess_muxer_by_extension("wma").is_some());
    assert!(guess_muxer_by_extension("wmv").is_some());
}

#[test]
fn packet_size_option_is_validated() {
    let mut m = AsfMuxer::new();
    assert_eq!(m.packet_size, DEFAULT_PACKET_SIZE);
    m.set_option("packet_size", "1000").unwrap();
    assert_eq!(m.packet_size, 1000);
    assert!(m.set_option("packet_size", "10").is_err());
    assert!(m.set_option("packet_size", "70000").is_err());
    assert!(m.set_option("packet_size", "junk").is_err());
    assert!(m.set_option("unknown", "1").is_err());
}

// ---------------------------------------------------------------------------
// Roundtrip: mux -> our demuxer
// ---------------------------------------------------------------------------

#[test]
fn pcm_roundtrip_through_our_demuxer() {
    let path = temp_path("pcm.wma");
    let stream = pcm_stream();
    let packets = pcm_packets();
    mux(&path, &stream, &packets);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "asf");
    assert_eq!(input.nb_streams(), 1);
    let st = input.stream(0).unwrap();
    assert_eq!(st.codec_params.codec_id, CodecId::PcmS16le);
    assert_eq!(st.codec_params.media_type, MediaType::Audio);
    assert_eq!(st.codec_params.sample_rate, 8000);
    assert_eq!(st.codec_params.channel_layout.nb_channels, 1);
    assert_eq!(st.time_base, Rational::new(1, 1000));
    assert_eq!(st.duration, 400);
    assert_eq!(input.duration, 400_000);

    let got = read_all_packets(&mut input);
    assert_eq!(got.len(), packets.len());
    for (i, (g, e)) in got.iter().zip(packets.iter()).enumerate() {
        assert_eq!(g.stream_index, 0);
        assert_eq!(g.data.data(), e.data.data(), "packet {i} payload differs");
        assert_eq!(g.dts, e.dts, "packet {i} dts differs");
        assert_eq!(g.pts, e.dts, "packet {i} pts differs");
        assert!(g.flags.contains(PacketFlags::KEY));
    }
    drop(input);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn fragmented_large_packet_roundtrip() {
    // One media object much larger than a data packet must be split into
    // fragments and reassembled by the demuxer.
    let path = temp_path("frag.wma");
    let stream = pcm_stream();
    let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
    let mut pkt = Packet::new();
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 40;
    pkt.flags = PacketFlags::KEY;
    pkt.data = Buffer::from_slice(&data);
    mux(&path, &stream, &[pkt]);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let got = read_all_packets(&mut input);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].data.data(), data.as_slice());
    assert_eq!(got[0].dts, 0);
    drop(input);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn small_payloads_are_packed_into_few_packets() {
    // 100 tiny packets must not become 100 padded 3200-byte data packets.
    let path = temp_path("packed.wma");
    let stream = pcm_stream();
    let packets: Vec<Packet> = (0..100)
        .map(|i| {
            let mut pkt = Packet::new();
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            pkt.flags = PacketFlags::KEY;
            pkt.data = Buffer::from_slice(&[(i % 251) as u8; 32]);
            pkt
        })
        .collect();
    mux(&path, &stream, &packets);

    let bytes = std::fs::read(&path).unwrap();
    // Header Object preamble (30 bytes), then File Properties Object:
    // GUID (16) + size (8) + file id (16) + file size (8) + creation time (8)
    // + number of packets (8).
    let nb_packets = u64::from_le_bytes(bytes[86..94].try_into().unwrap());
    assert!(
        nb_packets < 100,
        "payloads were not packed: {nb_packets} packets"
    );

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let got = read_all_packets(&mut input);
    assert_eq!(got.len(), packets.len());
    for (g, e) in got.iter().zip(packets.iter()) {
        assert_eq!(g.data.data(), e.data.data());
        assert_eq!(g.dts, e.dts);
    }
    drop(input);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn metadata_roundtrip() {
    let path = temp_path("meta.wma");
    let stream = pcm_stream();
    let packets = pcm_packets();
    {
        let mut out = OutputContext::create_with_options(
            path.to_str().unwrap(),
            "asf",
            std::slice::from_ref(&stream),
            &[],
            &[
                ("title".to_string(), "Muxer Test".to_string()),
                ("WM/AlbumTitle".to_string(), "The Album".to_string()),
            ],
        )
        .unwrap();
        for pkt in &packets {
            out.write_packet(pkt).unwrap();
        }
        out.finish().unwrap();
    }
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.metadata.get("title"), Some("Muxer Test"));
    // The demuxer keeps the native tag and adds the generic one.
    assert_eq!(input.metadata.get("WM/AlbumTitle"), Some("The Album"));
    assert_eq!(input.metadata.get("album"), Some("The Album"));
    assert_eq!(read_all_packets(&mut input).len(), packets.len());
    drop(input);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn seek_uses_written_simple_index() {
    let path = temp_path("seek.wma");
    let stream = pcm_stream();
    // 3 seconds of audio: 75 packets of 40 ms.
    let packets: Vec<Packet> = (0..75)
        .map(|i| {
            let mut pkt = Packet::new();
            pkt.stream_index = 0;
            pkt.pts = i * 40;
            pkt.dts = i * 40;
            pkt.duration = 40;
            pkt.flags = PacketFlags::KEY;
            pkt.data = Buffer::from_slice(&[(i % 251) as u8; 640]);
            pkt
        })
        .collect();
    mux(&path, &stream, &packets);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    input.seek(0, 2000, SeekFlags::BACKWARD).expect("seek");
    let first = input.read_packet().unwrap();
    assert!(
        first.dts <= 2000,
        "seek went past the target: {}",
        first.dts
    );
    let mut last = first.dts;
    let mut reached_target = last > 1500;
    loop {
        match input.read_packet() {
            Ok(p) => {
                assert!(p.dts >= last, "dts not monotonic after seek");
                last = p.dts;
                reached_target |= p.dts >= 2000;
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read after seek failed: {e}"),
        }
    }
    assert!(reached_target, "playback never reached the target");
    drop(input);
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// External tools: ffprobe reads it, ffmpeg decodes it
// ---------------------------------------------------------------------------

#[test]
fn ffprobe_reads_pcm_asf() {
    let path = temp_path("probe.wma");
    let stream = pcm_stream();
    mux(&path, &stream, &pcm_packets());

    if let Some(info) = ffprobe(&path) {
        assert!(info.contains("format_name=asf"), "{info}");
        assert!(info.contains("codec_name=pcm_s16le"), "{info}");
        assert!(info.contains("codec_type=audio"), "{info}");
        assert!(info.contains("sample_rate=8000"), "{info}");
        assert!(info.contains("channels=1"), "{info}");
        let duration: f64 = info
            .lines()
            .find_map(|l| l.strip_prefix("duration="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        assert!((duration - 0.4).abs() < 0.05, "duration {duration}");
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ffmpeg_decodes_pcm_asf() {
    let path = temp_path("decode.wma");
    let stream = pcm_stream();
    let packets = pcm_packets();
    mux(&path, &stream, &packets);

    if let Some(decoded) = ffmpeg_decode(&path, "s16le") {
        let expected: Vec<u8> = packets
            .iter()
            .flat_map(|p| p.data.data().to_vec())
            .collect();
        assert_eq!(decoded, expected, "decoded PCM differs");
    }
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// Video: MJPEG
// ---------------------------------------------------------------------------

fn mjpeg_stream() -> Stream {
    let mut par = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    par.width = 64;
    par.height = 48;
    par.pixel_format = PixelFormat::Yuv420p;
    par.bits_per_coded_sample = 24;
    par.codec_tag = u32::from_le_bytes(*b"MJPG");
    let mut stream = Stream::new(0, par);
    stream.time_base = Rational::new(1, 1000);
    stream
}

fn mjpeg_frame(w: u32, h: u32) -> Vec<u8> {
    let mut frame = Frame::new_video(w, h, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let dims = [
        (w, h),
        (w.div_ceil(2), h.div_ceil(2)),
        (w.div_ceil(2), h.div_ceil(2)),
    ];
    for (plane, (pw, ph)) in dims.into_iter().enumerate() {
        let mut data = Vec::with_capacity((pw * ph) as usize);
        for y in 0..ph {
            for x in 0..pw {
                data.push(((x * 3 + y * 5 + plane as u32 * 41) % 256) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: pw as usize,
        });
    }
    encode_still(&frame, 90).unwrap()
}

#[test]
fn mjpeg_roundtrip_through_our_demuxer() {
    let path = temp_path("mjpeg.wmv");
    let stream = mjpeg_stream();
    let frame = mjpeg_frame(64, 48);
    let packets: Vec<Packet> = (0..3)
        .map(|i| {
            let mut pkt = Packet::new();
            pkt.stream_index = 0;
            pkt.pts = i * 100;
            pkt.dts = i * 100;
            pkt.duration = 100;
            pkt.flags = PacketFlags::KEY;
            pkt.data = Buffer::from_slice(&frame);
            pkt
        })
        .collect();
    mux(&path, &stream, &packets);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let st = input.stream(0).unwrap();
    assert_eq!(st.codec_params.codec_id, CodecId::Mjpeg);
    assert_eq!(st.codec_params.media_type, MediaType::Video);
    assert_eq!(st.codec_params.width, 64);
    assert_eq!(st.codec_params.height, 48);
    let got = read_all_packets(&mut input);
    assert_eq!(got.len(), 3);
    for (g, e) in got.iter().zip(packets.iter()) {
        assert_eq!(g.data.data(), e.data.data());
        assert_eq!(g.dts, e.dts);
        assert!(g.flags.contains(PacketFlags::KEY));
    }
    drop(input);

    if let Some(info) = ffprobe(&path) {
        assert!(info.contains("codec_name=mjpeg"), "{info}");
        assert!(info.contains("width=64"), "{info}");
        assert!(info.contains("height=48"), "{info}");
    }
    // ffmpeg must be able to decode every JPEG frame.
    let _ = ffmpeg_decode(&path, "null");
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// Audio + video in one file
// ---------------------------------------------------------------------------

#[test]
fn audio_video_roundtrip() {
    let path = temp_path("av.wmv");
    let audio = pcm_stream();
    let mut video = mjpeg_stream();
    video.index = 1;
    let frame = mjpeg_frame(64, 48);
    let mut packets = Vec::new();
    for i in 0..5 {
        let mut a = Packet::new();
        a.stream_index = 0;
        a.pts = i * 40;
        a.dts = i * 40;
        a.duration = 40;
        a.flags = PacketFlags::KEY;
        a.data = Buffer::from_slice(&[(i * 3) as u8; 640]);
        packets.push(a);

        let mut v = Packet::new();
        v.stream_index = 1;
        v.pts = i * 40;
        v.dts = i * 40;
        v.duration = 40;
        v.flags = PacketFlags::KEY;
        v.data = Buffer::from_slice(&frame);
        packets.push(v);
    }
    {
        let mut out = OutputContext::create(
            path.to_str().unwrap(),
            "asf",
            &[audio.clone(), video.clone()],
        )
        .unwrap();
        for pkt in &packets {
            out.write_packet(pkt).unwrap();
        }
        out.finish().unwrap();
    }
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.nb_streams(), 2);
    assert_eq!(
        input.stream(0).unwrap().codec_params.codec_id,
        CodecId::PcmS16le
    );
    assert_eq!(
        input.stream(1).unwrap().codec_params.codec_id,
        CodecId::Mjpeg
    );
    let got = read_all_packets(&mut input);
    assert_eq!(got.len(), packets.len());
    for (g, e) in got.iter().zip(packets.iter()) {
        assert_eq!(g.stream_index, e.stream_index);
        assert_eq!(g.data.data(), e.data.data());
        assert_eq!(g.dts, e.dts);
    }
    drop(input);
    let _ = std::fs::remove_file(&path);
}

fn read_file_properties_creation_time(bytes: &[u8]) -> u64 {
    // Header Object: GUID(16) + size(8) + nb_objects(4) + r1(1) + r2(1) = 30
    // File Properties: GUID(16) + size(8) + file_id(16) + file_size(8) + creation_time(8)
    let off = 30 + 16 + 8 + 16 + 8;
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

#[test]
fn creation_time_metadata_absent_uses_epoch() {
    let path = temp_path("ctime_absent.asf");
    {
        let mut out =
            OutputContext::create(path.to_str().unwrap(), "asf", &[pcm_stream()]).unwrap();
        let mut pkt = Packet::new();
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 40;
        pkt.flags = PacketFlags::KEY;
        pkt.data = Buffer::from_slice(&[0u8; 640]);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        read_file_properties_creation_time(&bytes),
        super::FILETIME_EPOCH
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn creation_time_metadata_present_iso8601() {
    let path = temp_path("ctime_iso.asf");
    {
        let mut out = OutputContext::create_with_metadata_and_chapters(
            path.to_str().unwrap(),
            "asf",
            &[pcm_stream()],
            &[(
                "creation_time".to_owned(),
                "2024-01-02T03:04:05.000000Z".to_owned(),
            )],
            &[],
        )
        .unwrap();
        let mut pkt = Packet::new();
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 40;
        pkt.flags = PacketFlags::KEY;
        pkt.data = Buffer::from_slice(&[0u8; 640]);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    // 2024-01-02T03:04:05Z = 1_704_164_645 seconds since Unix epoch.
    let expected = 1_704_164_645u64 * 10_000_000 + super::FILETIME_EPOCH;
    assert_eq!(read_file_properties_creation_time(&bytes), expected);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn creation_time_metadata_present_unix_timestamp() {
    let path = temp_path("ctime_unix.asf");
    {
        let mut out = OutputContext::create_with_metadata_and_chapters(
            path.to_str().unwrap(),
            "asf",
            &[pcm_stream()],
            &[("creation_time".to_owned(), "1704164645".to_owned())],
            &[],
        )
        .unwrap();
        let mut pkt = Packet::new();
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 40;
        pkt.flags = PacketFlags::KEY;
        pkt.data = Buffer::from_slice(&[0u8; 640]);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    let expected = 1_704_164_645u64 * 10_000_000 + super::FILETIME_EPOCH;
    assert_eq!(read_file_properties_creation_time(&bytes), expected);
    let _ = std::fs::remove_file(&path);
}

fn find_guid(bytes: &[u8], guid: &Guid) -> Option<usize> {
    bytes.windows(16).position(|w| w == guid)
}

fn read_u32le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u64le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn header_extension_data_len(bytes: &[u8]) -> Option<u32> {
    let off = find_guid(bytes, &super::ASF_HEAD1_GUID)?;
    // object body starts at off+24: head2_guid(16) + reserved(2) + ext_data_len(4)
    Some(read_u32le(bytes, off + 24 + 16 + 2))
}

fn header_extension_objects(bytes: &[u8]) -> Vec<Guid> {
    let off = match find_guid(bytes, &super::ASF_HEAD1_GUID) {
        Some(v) => v,
        None => return Vec::new(),
    };
    let ext_len = read_u32le(bytes, off + 24 + 16 + 2) as usize;
    let mut pos = off + 24 + 16 + 2 + 4;
    let end = pos + ext_len;
    let mut out = Vec::new();
    while pos + 24 <= end && pos + 24 <= bytes.len() {
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&bytes[pos..pos + 16]);
        let size = read_u64le(bytes, pos + 16) as usize;
        if size < 24 || pos + size > bytes.len() {
            break;
        }
        out.push(guid);
        pos += size;
    }
    out
}

fn audio_stream(language: &str) -> Stream {
    let mut st = pcm_stream();
    st.metadata.set("language", language);
    st
}

#[test]
fn header_extension_empty_when_no_languages_or_sar() {
    let path = temp_path("ext_empty.asf");
    {
        let mut out =
            OutputContext::create(path.to_str().unwrap(), "asf", &[pcm_stream()]).unwrap();
        let mut pkt = Packet::new();
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 40;
        pkt.flags = PacketFlags::KEY;
        pkt.data = Buffer::from_slice(&[0u8; 640]);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(header_extension_data_len(&bytes), Some(0));
    assert!(header_extension_objects(&bytes).is_empty());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn language_list_and_stream_language_index_roundtrip() {
    let path = temp_path("lang.asf");
    let mut s0 = audio_stream("en");
    s0.index = 0;
    let mut s1 = audio_stream("fr");
    s1.index = 1;
    // keep distinct stream params
    s1.codec_params.bit_rate = 128_000;
    {
        let mut out =
            OutputContext::create(path.to_str().unwrap(), "asf", &[s0.clone(), s1.clone()])
                .unwrap();
        for si in 0..2u32 {
            let mut pkt = Packet::new();
            pkt.stream_index = si as usize;
            pkt.pts = 0;
            pkt.dts = 0;
            pkt.duration = 40;
            pkt.flags = PacketFlags::KEY;
            pkt.data = Buffer::from_slice(&[0u8; 640]);
            out.write_packet(&pkt).unwrap();
        }
        out.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    let objs = header_extension_objects(&bytes);
    assert!(objs.contains(&super::ASF_LANGUAGE_GUID));
    assert!(objs.contains(&super::ASF_EXT_STREAM_HEADER));
    assert!(objs.contains(&super::ASF_GROUP_MUTUAL_EXCLUSION_OBJECT));

    let ictx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ictx.streams.len(), 2);
    assert_eq!(ictx.stream(0).unwrap().metadata.get("language"), Some("en"));
    assert_eq!(ictx.stream(1).unwrap().metadata.get("language"), Some("fr"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn aspect_ratio_metadata_written_for_video_sar() {
    let path = temp_path("sar.asf");
    let mut video = mjpeg_stream();
    video.sample_aspect_ratio = Rational::new(16, 9);
    let frame = mjpeg_frame(64, 48);
    let mut pkt = Packet::new();
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 40;
    pkt.flags = PacketFlags::KEY;
    pkt.data = Buffer::from_slice(&frame);
    mux(&path, &video, &[pkt]);

    let bytes = std::fs::read(&path).unwrap();
    let objs = header_extension_objects(&bytes);
    assert!(objs.contains(&super::ASF_METADATA_HEADER));
    let needle_x: Vec<u8> = "AspectRatioX"
        .encode_utf16()
        .flat_map(|u| u.to_le_bytes())
        .collect();
    let needle_y: Vec<u8> = "AspectRatioY"
        .encode_utf16()
        .flat_map(|u| u.to_le_bytes())
        .collect();
    assert!(
        bytes
            .windows(needle_x.len())
            .any(|w| w == needle_x.as_slice())
    );
    assert!(
        bytes
            .windows(needle_y.len())
            .any(|w| w == needle_y.as_slice())
    );

    // Demuxer must accept the file (it consumes AspectRatioX/Y records).
    let ictx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ictx.streams.len(), 1);
    assert_eq!(
        ictx.stream(0).unwrap().codec_params.codec_id,
        CodecId::Mjpeg
    );
    let _ = std::fs::remove_file(&path);
}
