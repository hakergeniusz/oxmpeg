//! M3 gate: the encoded packets mux through oxmpeg's MPEG audio muxers.
//!
//! The raw MP2 muxer writes the MPEG audio frames verbatim.  The Xing-capable
//! MP3 muxer also accepts MP2 packets: it writes an ID3v2 tag and a Layer II
//! Xing/Info frame, and the audio after it is byte-identical to the raw
//! stream.  ffprobe (when available) must read the duration and bitrate of
//! both outputs.

mod common;

use common::{FRAME, Scratch, concat, encode, find_program, fixture};
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::OutputContext;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format_mp2_mux as _;
use oxmpeg_format_mp3_mux as _;

fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

fn syncsafe(data: &[u8], at: usize) -> usize {
    ((data[at] as usize & 0x7f) << 21)
        | ((data[at + 1] as usize & 0x7f) << 14)
        | ((data[at + 2] as usize & 0x7f) << 7)
        | (data[at + 3] as usize & 0x7f)
}

/// Mux the packets into a file of the given format; returns the scratch dir
/// (kept alive for the path) and the file bytes.
fn mux(
    packets: &[Packet],
    format: &str,
    name: &str,
    rate: u32,
    channels: usize,
    bitrate: i64,
) -> (Scratch, String, Vec<u8>) {
    let dir = Scratch::new(name);
    let path = dir.path("out.bin");
    let mut params = CodecParameters::new(CodecId::Mp2, MediaType::Audio);
    params.sample_rate = rate;
    params.channel_layout = ChannelLayout::unspec(channels as i32);
    params.bit_rate = bitrate;
    let stream = Stream::new(0, params);
    let mut out = OutputContext::create(&path, format, &[stream]).unwrap();
    for p in packets {
        out.write_packet(p).unwrap();
    }
    out.finish().unwrap();
    let data = std::fs::read(&path).unwrap();
    (dir, path, data)
}

/// Locate the Xing/Info tag inside the muxed stream:
/// (tag offset, Xing frame offset, Xing frame length).
fn xing_view(data: &[u8]) -> (usize, usize, usize) {
    let tag_len = if data.starts_with(b"ID3") {
        let mut len = 10 + syncsafe(data, 6);
        if data[5] & 0x10 != 0 {
            len += 10; // footer
        }
        len
    } else {
        0
    };
    let h = common::parse_header(&data[tag_len..]);
    let base = 4 + if h.version_lsf {
        if h.channels == 1 { 9 } else { 17 }
    } else if h.channels == 1 {
        17
    } else {
        32
    };
    (tag_len + base, tag_len, h.frame_bytes)
}

#[test]
fn raw_mp2_muxer_writes_frames_verbatim() {
    let channels = 1usize;
    let rate = 44_100u32;
    let bitrate = 128_000i64;
    let input = fixture(channels, 3 * FRAME, rate, 0, 11);
    let packets = encode(&input, channels, rate, bitrate);
    let raw = concat(&packets);

    let (_dir, _path, data) = mux(&packets, "mp2", "rawmp2", rate, channels, bitrate);
    // No ID3 tag and no Xing header: exactly the MPEG audio frames.
    assert_eq!(data, raw);
    assert_eq!(common::split_frames(&data).len(), 3);
}

#[test]
fn xing_muxer_writes_a_layer2_tag_and_keeps_the_audio() {
    let channels = 2usize;
    let rate = 44_100u32;
    let bitrate = 192_000i64;
    let n_frames = 10usize;
    let input = fixture(channels, n_frames * FRAME, rate, 1, 0xdead_beef);
    let packets = encode(&input, channels, rate, bitrate);
    assert_eq!(packets.len(), n_frames);
    let raw = concat(&packets);

    let (_dir, _path, data) = mux(&packets, "mp3", "xing", rate, channels, bitrate);
    let (tag_off, tag_len, frame_len) = xing_view(&data);
    let magic = &data[tag_off..tag_off + 4];
    // CBR streams are tagged Info, VBR Xing.  The placeholder is only
    // rewritten in the trailer of seekable output, so accept both.
    assert!(magic == b"Xing" || magic == b"Info", "magic {magic:?}");
    assert_eq!(be32(&data, tag_off + 4) & 0x1, 0x1, "frame count flag");
    // The Xing frame is a Layer II frame with the stream's parameters.
    let h = common::parse_header(&data[tag_len..]);
    assert_eq!(h.channels, channels);
    assert_eq!(h.frame_bytes, frame_len);
    // The audio after the tag frame is byte-identical to the raw stream.
    assert_eq!(&data[tag_len + frame_len..], &raw[..]);
}

#[test]
fn ffprobe_reads_duration_and_bitrate() {
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("ffprobe not found; skipping");
        return;
    };
    let channels = 2usize;
    let rate = 44_100u32;
    let bitrate = 192_000i64;
    let n_frames = 100usize;
    let input = fixture(channels, n_frames * FRAME, rate, 1, 5);
    let packets = encode(&input, channels, rate, bitrate);

    for format in ["mp2", "mp3"] {
        let (_dir, path, _data) = mux(&packets, format, "ffprobe", rate, channels, bitrate);
        let out = std::process::Command::new(&ffprobe)
            .args(["-v", "error", "-show_entries", "format=duration,bit_rate"])
            .args(["-show_entries", "stream=codec_name"])
            .args(["-of", "default=noprint_wrappers=1"])
            .arg(&path)
            .output()
            .expect("run ffprobe");
        assert!(out.status.success(), "ffprobe failed for {format}");
        let text = String::from_utf8_lossy(&out.stdout);
        let mut codec = String::new();
        let mut duration = 0.0f64;
        let mut probed_bitrate = 0.0f64;
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key {
                "codec_name" => codec = value.to_string(),
                "duration" => duration = value.parse().unwrap(),
                "bit_rate" => probed_bitrate = value.parse().unwrap(),
                _ => {}
            }
        }
        assert_eq!(codec, "mp2", "format {format}");
        let expected = n_frames as f64 * FRAME as f64 / rate as f64;
        assert!(
            (duration - expected).abs() <= FRAME as f64 / rate as f64,
            "format {format}: duration {duration} vs expected {expected}"
        );
        assert!(
            (probed_bitrate - bitrate as f64).abs() / bitrate as f64 <= 0.03,
            "format {format}: bitrate {probed_bitrate} vs requested {bitrate}"
        );
    }
}
