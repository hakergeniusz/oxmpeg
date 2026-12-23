//! Conformance tests for `oxmpeg-format-avi-mux`.
//!
//! Covers registration, a real A/V mux that `ffprobe` and `ffmpeg` accept, a
//! packet-level comparison against FFmpeg's demuxer, a byte-identical
//! mux/demux/mux round trip, and remuxing an existing FATE AVI sample.

mod common;

// Link the muxer and demuxer inventory registrations into this test binary.
use oxmpeg_format_avi_demux as _;
use oxmpeg_format_avi_mux as _;

use std::path::Path;
use std::process::Command;

use adler2::Adler32;
use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension, muxers};

/// FFmpeg's `av_adler32_update(0, ...)`: s1 = s2 = 0, not RFC 1950's s1 = 1.
fn adler32(data: &[u8]) -> u32 {
    let mut hasher = Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

#[derive(Debug, PartialEq, Eq)]
struct Pkt {
    stream: usize,
    size: usize,
    crc: u32,
}

fn oxmpeg_packets(path: &Path) -> Vec<Pkt> {
    let mut input = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("opening {}: {e}", path.display()));
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(Pkt {
                stream: p.stream_index,
                size: p.data.size(),
                crc: adler32(p.data.data()),
            }),
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    packets
}

fn ffmpeg_packets(path: &Path) -> Vec<Pkt> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-bitexact",
            "-i",
            path.to_str().unwrap(),
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            Pkt {
                stream: fields[0].parse().unwrap(),
                size: fields[4].parse().unwrap(),
                crc: u32::from_str_radix(fields[5].trim_start_matches("0x"), 16).unwrap(),
            }
        })
        .collect()
}

fn rawvideo_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::Rawvideo, MediaType::Video);
    params.width = 16;
    params.height = 16;
    params.pixel_format = PixelFormat::Rgb24;
    params.bits_per_coded_sample = 24;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 25);
    stream
}

fn pcm_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 48000;
    params.channel_layout = ChannelLayout::unspec(2);
    params.block_align = 4;
    params.bit_rate = 48000 * 4 * 8;
    params.bits_per_coded_sample = 16;
    params.codec_tag = 1;
    let mut stream = Stream::new(1, params);
    stream.time_base = Rational::new(1, 48000);
    stream
}

fn mpeg4_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::Mpeg4, MediaType::Video);
    params.width = 32;
    params.height = 24;
    params.codec_tag = u32::from_le_bytes(*b"FMP4");
    params.bits_per_coded_sample = 24;
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 25);
    stream
}

fn packet(stream_index: usize, payload: &[u8], dts: i64) -> Packet {
    let mut packet = Packet::from_slice(payload);
    packet.stream_index = stream_index;
    packet.dts = dts;
    packet.pts = dts;
    packet.duration = 1;
    packet
}

/// Five raw RGB frames and five PCM packets, interleaved video-first.
fn av_packets() -> Vec<Packet> {
    let mut packets = Vec::new();
    for i in 0..5u8 {
        let frame: Vec<u8> = (0..16 * 16 * 3)
            .map(|j| (j as u8).wrapping_add(i))
            .collect();
        packets.push(packet(0, &frame, i64::from(i)));
        let audio: Vec<u8> = (0..1024 * 4u32)
            .map(|j| (j.wrapping_mul(37) & 0xff) as u8)
            .collect();
        packets.push(packet(1, &audio, i64::from(i) * 1024));
    }
    packets
}

fn demux_all(path: &Path) -> (Vec<Stream>, Vec<Packet>) {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let streams = input.streams.clone();
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    (streams, packets)
}

/// Concatenated packet payloads per stream, used to compare demux results
/// independently of packet boundaries.
fn concat_by_stream(packets: &[Packet]) -> Vec<Vec<u8>> {
    let nb_streams = packets
        .iter()
        .map(|p| p.stream_index + 1)
        .max()
        .unwrap_or(0);
    let mut out = vec![Vec::new(); nb_streams];
    for packet in packets {
        out[packet.stream_index].extend_from_slice(packet.data.data());
    }
    out
}

fn write_avi(path: &str, streams: &[Stream], packets: &[Packet]) {
    let mut out = OutputContext::create(path, "avi", streams).unwrap();
    for packet in packets {
        out.write_packet(packet).unwrap();
    }
    out.finish().unwrap();
}

/// Offsets of the top-level `LIST movi` and `idx1` chunk headers.
fn movi_and_idx1_offsets(bytes: &[u8]) -> (Option<usize>, Option<usize>) {
    let mut movi = None;
    let mut idx1 = None;
    let mut pos = 12; // past 'RIFF' + size + 'AVI '
    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if tag == b"LIST" && bytes.get(pos + 8..pos + 12) == Some(b"movi") {
            movi = Some(pos);
        } else if tag == b"idx1" {
            idx1 = Some(pos);
        }
        pos += 8 + size + (size & 1);
    }
    (movi, idx1)
}

#[test]
fn muxer_is_registered() {
    let factory = find_muxer_by_name("avi").expect("avi muxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "avi");
    assert_eq!(desc.long_name, "AVI (Audio Video Interleaved)");
    assert_eq!(desc.extensions, "avi");
    assert_eq!(desc.mime_types, "video/x-msvideo");
    assert!(factory.create().is_ok());
    assert_eq!(
        guess_muxer_by_extension("avi").map(|f| f.descriptor().name),
        Some("avi")
    );
    assert!(muxers().any(|f| f.descriptor().name == "avi"));
}

#[test]
fn av_mux_is_read_by_our_demuxer_and_ffmpeg() {
    let tmp = TempDir::new("avi_mux_av");
    let path = tmp.path("oxmpeg_fate_avi_mux_av.avi");
    let streams = [rawvideo_stream(), pcm_stream()];
    let packets = av_packets();
    write_avi(&path, &streams, &packets);

    // Our demuxer returns the packets we wrote, interleaved.
    let (demuxed_streams, demuxed) = demux_all(Path::new(&path));
    assert_eq!(demuxed_streams.len(), 2);
    assert_eq!(demuxed.len(), packets.len());
    for (written, read) in packets.iter().zip(&demuxed) {
        assert_eq!(read.stream_index, written.stream_index);
        assert_eq!(read.data.data(), written.data.data());
    }

    // ffprobe sees both streams with the right parameters.
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
            &path,
        ])
        .output()
        .expect("failed to run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8_lossy(&probe.stdout);
    for expected in [
        "codec_name=rawvideo",
        "codec_name=pcm_s16le",
        "width=16",
        "height=16",
        "sample_rate=48000",
        "channels=2",
    ] {
        assert!(
            text.contains(expected),
            "ffprobe output missing {expected}:\n{text}"
        );
    }

    // ffprobe reports the duration derived from avih dwTotalFrames: five
    // 25 fps frames are 0.2 s.
    let duration_probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            &path,
        ])
        .output()
        .expect("failed to run ffprobe");
    let duration: f64 = String::from_utf8_lossy(&duration_probe.stdout)
        .trim()
        .parse()
        .expect("ffprobe duration");
    assert!(
        (duration - 0.2).abs() < 0.01,
        "unexpected AVI duration {duration}"
    );

    // FFmpeg's demuxer extracts the same packets; it may reorder packets
    // across streams (it interleaves by DTS), so compare each stream's
    // sequence in order.
    let mut ours = oxmpeg_packets(Path::new(&path));
    let mut theirs = ffmpeg_packets(Path::new(&path));
    ours.sort_by_key(|p| p.stream);
    theirs.sort_by_key(|p| p.stream);
    assert_eq!(
        ours, theirs,
        "same packets per stream (FFmpeg may reorder across streams)"
    );
}

#[test]
fn vprp_matches_ffmpeg_for_yuv420p() {
    let tmp = TempDir::new("avi_mux_vprp");
    let path = tmp.path("oxmpeg_vprp.avi");
    let raw = tmp.path("frame.yuv");
    let reference = tmp.path("ffmpeg_vprp.avi");

    // One 16x16 yuv420p frame: luma plus two 8x8 chroma planes.
    let frame: Vec<u8> = (0..16 * 16 + 2 * 8 * 8).map(|i| (i % 251) as u8).collect();
    std::fs::write(&raw, &frame).unwrap();

    let mut params = CodecParameters::new(CodecId::Rawvideo, MediaType::Video);
    params.width = 16;
    params.height = 16;
    params.pixel_format = PixelFormat::Yuv420p;
    params.bits_per_coded_sample = 12;
    params.codec_tag = u32::from_le_bytes(*b"I420");
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 25);
    stream.sample_aspect_ratio = Rational::new(4, 3);
    write_avi(&path, &[stream], &[packet(0, &frame, 0)]);

    // Same frame through FFmpeg's AVI muxer with an explicit 4:3 aspect.
    let status = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "16x16", "-r",
            "25", "-i", &raw, "-c:v", "rawvideo", "-aspect", "4:3", &reference,
        ])
        .status()
        .expect("failed to run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the reference AVI");

    let ours = vprp_payload(Path::new(&path));
    let theirs = vprp_payload(Path::new(&reference));
    assert_eq!(
        ours, theirs,
        "vprp payload differs\nours:   {ours:02x?}\nffmpeg: {theirs:02x?}"
    );

    // Both the oxmpeg and the FFmpeg file read back as 4:3.
    for file in [&path, &reference] {
        let (streams, _) = demux_all(Path::new(file));
        assert_eq!(
            streams[0].sample_aspect_ratio,
            Rational::new(4, 3),
            "sample aspect ratio of {file}"
        );
    }
}

/// First `vprp` chunk payload in a RIFF file.
fn vprp_payload(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let pos = bytes
        .windows(4)
        .position(|w| w == b"vprp")
        .unwrap_or_else(|| panic!("no vprp chunk in {}", path.display()));
    let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
    bytes[pos + 8..pos + 8 + size].to_vec()
}

#[test]
fn movi_alignment_is_opt_in_and_ffmpeg_reads_it() {
    let tmp = TempDir::new("avi_mux_align");
    let streams = [rawvideo_stream(), pcm_stream()];
    let packets = av_packets();

    let plain_path = tmp.path("oxmpeg_avi_align_plain.avi");
    write_avi(&plain_path, &streams, &packets);

    let aligned_path = tmp.path("oxmpeg_avi_align_2048.avi");
    let options = vec![("movi_alignment".to_string(), "2048".to_string())];
    let mut out =
        OutputContext::create_with_options(&aligned_path, "avi", &streams, &options, &[]).unwrap();
    for packet in &packets {
        out.write_packet(packet).unwrap();
    }
    out.finish().unwrap();

    // The aligned file puts the movi payload and the index on 2048-byte
    // boundaries (DVD/optical sector size).
    let aligned = std::fs::read(&aligned_path).unwrap();
    let (movi, idx1) = movi_and_idx1_offsets(&aligned);
    let (movi, idx1) = (movi.unwrap(), idx1.unwrap());
    assert_eq!(movi % 2048, 0, "movi LIST at {movi} is not aligned");
    assert_eq!(idx1 % 2048, 0, "idx1 at {idx1} is not aligned");

    // Both our demuxer and ffprobe still read it.
    let (_, demuxed) = demux_all(Path::new(&aligned_path));
    assert_eq!(concat_by_stream(&packets), concat_by_stream(&demuxed));
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1",
            &aligned_path,
        ])
        .output()
        .expect("failed to run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8_lossy(&probe.stdout);
    assert!(text.contains("codec_type=video"), "{text}");
    assert!(text.contains("codec_type=audio"), "{text}");

    // FFmpeg's own AVI muxer does not align movi/idx1 (measured with the
    // ffmpeg on this machine). That is why `movi_alignment` defaults to 0:
    // the default output matches FFmpeg, and the padding is opt-in. This is
    // a property of the installed FFmpeg, not of this code, so it is only
    // reported: if FFmpeg ever starts aligning, the default-off parity
    // claim needs re-measuring, not a test failure.
    let ffmpeg_path = tmp.path("ffmpeg_avi.avi");
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-i",
            &plain_path,
            "-c",
            "copy",
            &ffmpeg_path,
        ])
        .status()
        .expect("failed to run ffmpeg");
    assert!(status.success());
    let ffmpeg_out = std::fs::read(&ffmpeg_path).unwrap();
    let (ff_movi, ff_idx1) = movi_and_idx1_offsets(&ffmpeg_out);
    let (ff_movi, ff_idx1) = (ff_movi.unwrap(), ff_idx1.unwrap());
    if ff_movi % 2048 == 0 || ff_idx1 % 2048 == 0 {
        eprintln!(
            "note: installed FFmpeg aligns AVI chunks (movi at {ff_movi}, idx1 at {ff_idx1}); \
             re-measure the default-off parity claim"
        );
    }
}

#[test]
fn remux_roundtrip_preserves_streams() {
    let tmp = TempDir::new("avi_mux_remux");
    let path = tmp.path("oxmpeg_fate_avi_mux_first.avi");
    let streams = [mpeg4_stream(), pcm_stream()];
    let packets: Vec<Packet> = (0..4)
        .flat_map(|i: u8| {
            let video = vec![i, i + 1, i + 2, i + 3];
            let audio: Vec<u8> = (0..512).map(|j| (j as u8).wrapping_mul(i + 1)).collect();
            [
                packet(0, &video, i64::from(i)),
                packet(1, &audio, i64::from(i) * 128),
            ]
        })
        .collect();
    write_avi(&path, &streams, &packets);

    let (streams2, demuxed) = demux_all(Path::new(&path));
    assert_eq!(streams2.len(), streams.len());
    for (a, b) in streams.iter().zip(&streams2) {
        assert_eq!(a.codec_params.codec_id, b.codec_params.codec_id);
        assert_eq!(a.codec_params.media_type, b.codec_params.media_type);
    }
    let path2 = tmp.path("oxmpeg_fate_avi_mux_second.avi");
    write_avi(&path2, &streams2, &demuxed);

    let (_, packets2) = demux_all(Path::new(&path2));
    assert_eq!(concat_by_stream(&demuxed), concat_by_stream(&packets2));

    // The muxer is deterministic: the second pass reproduces the first file's
    // header byte for byte. The idx1 differs only because the demuxer (like
    // FFmpeg's) marks every audio packet as a keyframe.
    let first = std::fs::read(&path).unwrap();
    let second = std::fs::read(&path2).unwrap();
    let movi_offset = |bytes: &[u8]| bytes.windows(4).position(|w| w == b"movi").unwrap();
    assert_eq!(
        &first[..movi_offset(&first)],
        &second[..movi_offset(&second)],
        "headers must be identical across a mux/demux/mux cycle"
    );
}

#[test]
fn metadata_roundtrips_through_mux_and_demux() {
    let tmp = TempDir::new("avi_mux_metadata");
    let path = tmp.path("metadata.avi");

    let mut streams = [mpeg4_stream(), pcm_stream()];
    streams[0].metadata.set("title", "Camera");

    let packets: Vec<Packet> = (0..2u8)
        .flat_map(|i| {
            let video = vec![i, i + 1, i + 2, i + 3];
            let audio: Vec<u8> = (0..512).map(|j| (j as u8).wrapping_mul(i + 1)).collect();
            [
                packet(0, &video, i64::from(i)),
                packet(1, &audio, i64::from(i) * 128),
            ]
        })
        .collect();

    let metadata: Vec<(String, String)> = [
        ("title", "Hello"),
        ("artist", "Someone"),
        ("comment", "A comment"),
        ("date", "2026-12-22"),
    ]
    .iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .collect();
    let mut out =
        OutputContext::create_with_options(&path, "avi", &streams, &[], &metadata).unwrap();
    for p in &packets {
        out.write_packet(p).unwrap();
    }
    out.finish().unwrap();

    // The demuxer converts the on-disk fourccs back to the standard keys
    // (avidec.c's metadata conversions), so the metadata survives the cycle.
    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.metadata.get("title"), Some("Hello"));
    assert_eq!(input.metadata.get("artist"), Some("Someone"));
    assert_eq!(input.metadata.get("comment"), Some("A comment"));
    assert_eq!(input.metadata.get("date"), Some("2026-12-22"));
    assert_eq!(input.streams[0].metadata.get("title"), Some("Camera"));

    // ffprobe reads the same tags: INAM/IART/ICMT/ICRD from LIST INFO and the
    // `strn` stream name.
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "default=noprint_wrappers=1",
            &path,
        ])
        .output()
        .expect("failed to run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8_lossy(&probe.stdout);
    for expected in [
        "TAG:title=Hello",
        "TAG:artist=Someone",
        "TAG:comment=A comment",
        "TAG:date=2026-12-22",
        "TAG:title=Camera",
    ] {
        assert!(
            text.contains(expected),
            "ffprobe output missing {expected}:\n{text}"
        );
    }
}

#[test]
fn remux_fate_sample_roundtrips() {
    let Some(sample) = fate_sample("h264/ref_10.avi") else {
        eprintln!("FATE sample h264/ref_10.avi not available, skipping");
        return;
    };
    let tmp = TempDir::new("avi_mux_fate_sample");
    let path = tmp.path("oxmpeg_fate_avi_mux_sample.avi");
    let (streams, packets) = demux_all(&sample);
    write_avi(&path, &streams, &packets);

    let (streams2, packets2) = demux_all(Path::new(&path));
    assert_eq!(streams.len(), streams2.len());
    for (a, b) in streams.iter().zip(&streams2) {
        assert_eq!(a.codec_params.codec_id, b.codec_params.codec_id);
        assert_eq!(a.codec_params.media_type, b.codec_params.media_type);
    }
    // Packet boundaries may legitimately change: the remux recomputes strh
    // dwSampleSize from strf block_align, which can differ from the original
    // stream's value. The payload per stream must be preserved exactly.
    assert_eq!(concat_by_stream(&packets), concat_by_stream(&packets2));
    // FFmpeg agrees the remuxed file is readable.
    assert!(
        Command::new("ffprobe")
            .args(["-v", "error", &path])
            .status()
            .expect("failed to run ffprobe")
            .success()
    );
}

/// Every `strh` payload in a RIFF/AVI file, in file order.
fn strh_payloads(bytes: &[u8]) -> Vec<Vec<u8>> {
    fn walk(bytes: &[u8], start: usize, end: usize, out: &mut Vec<Vec<u8>>) {
        let mut pos = start;
        while pos + 8 <= end {
            let tag = &bytes[pos..pos + 4];
            let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let payload = pos + 8;
            if tag == b"LIST" {
                walk(bytes, payload + 4, payload + size, out);
            } else if tag == b"strh" {
                out.push(bytes[payload..payload + size].to_vec());
            }
            pos = payload + size + (size & 1);
        }
    }
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"AVI ");
    let top_end = 8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let mut out = Vec::new();
    walk(bytes, 12, top_end, &mut out);
    out
}

fn strh_u32(payload: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(payload[offset..offset + 4].try_into().unwrap())
}

/// `strh` fields for a video+audio AVI must match FFmpeg's byte for byte:
/// `dwQuality` is -1 for every stream and `dwSampleSize` is `block_align` for
/// audio (0 for video), the two fields this test was written for, plus the
/// trailer-patched `dwLength`/`dwSuggestedBufferSize`.
#[test]
fn strh_matches_ffmpeg_for_av() {
    if !common::require_interop_ffmpeg("ffmpeg") {
        eprintln!("ffmpeg not available, skipping");
        return;
    }
    let tmp = TempDir::new("avi_strh_compare");
    let reference = tmp.path("oxmpeg_strh_reference.avi");
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x24:rate=25:duration=0.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "pcm_s16le",
            "-ac",
            "2",
            "-bitexact",
            &reference,
        ])
        .status()
        .expect("failed to run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the reference AVI");

    let (streams, packets) = demux_all(Path::new(&reference));
    assert_eq!(streams.len(), 2);
    let ours = tmp.path("oxmpeg_strh_remux.avi");
    write_avi(&ours, &streams, &packets);

    let reference_bytes = std::fs::read(&reference).unwrap();
    let our_bytes = std::fs::read(&ours).unwrap();
    let reference_strh = strh_payloads(&reference_bytes);
    let our_strh = strh_payloads(&our_bytes);
    assert_eq!(reference_strh.len(), 2, "one strh per stream");
    assert_eq!(our_strh.len(), 2, "one strh per stream");
    for (index, (theirs, ours)) in reference_strh.iter().zip(&our_strh).enumerate() {
        assert_eq!(
            theirs, ours,
            "strh #{index} differs from FFmpeg's (field offsets: \
             dwInitialFrames=16, dwScale=20, dwRate=24, dwLength=32, \
             dwSuggestedBufferSize=36, dwQuality=40, dwSampleSize=44)"
        );
    }

    // Spell out the fields this test targets, so a future regression points
    // at the meaning and not just a byte offset.
    for (index, payload) in our_strh.iter().enumerate() {
        assert_eq!(strh_u32(payload, 40), u32::MAX, "strh #{index} dwQuality");
    }
    assert_eq!(strh_u32(&our_strh[0], 44), 0, "video dwSampleSize");
    assert_eq!(
        strh_u32(&our_strh[1], 44),
        streams[1].codec_params.block_align,
        "audio dwSampleSize is block_align"
    );
}

fn fate_sample(relative: &str) -> Option<std::path::PathBuf> {
    let dir = std::env::var("FATE_SUITE").unwrap_or_else(|_| "fate-suite".to_string());
    let path = std::path::PathBuf::from(dir).join(relative);
    path.exists().then_some(path)
}
