//! End-to-end tests for the HLS muxer: a short MPEG-1 clip is muxed to an
//! event playlist plus MPEG-TS segments, then the playlist structure and
//! every segment are checked, with ffprobe/ffmpeg cross-checks when the
//! host tools are available.

use std::path::{Path, PathBuf};
use std::process::Command;

// Link the HLS muxer registration into this test binary.
use oxmpeg_format_hls as _;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::OutputContext;
use oxmpeg_format::demuxer::Stream;

/// One 16x16 MPEG-1 I-frame (sequence header + picture), generated with:
///   ffmpeg -f lavfi -i "testsrc2=size=16x16:rate=25" -frames:v 1 \
///       -c:v mpeg1video -bitexact -f mpeg1video raw.m1v
/// Repeating it produces an all-intra stream that decodes independently.
const M1V_I_FRAME: &[u8] = &[
    0x00, 0x00, 0x01, 0xb3, 0x01, 0x00, 0x10, 0x13, 0xff, 0xff, 0xe0, 0x18, 0x00, 0x00, 0x01, 0xb8,
    0x00, 0x08, 0x00, 0x40, 0x00, 0x00, 0x01, 0x00, 0x00, 0x0f, 0xff, 0xf8, 0x00, 0x00, 0x01, 0x01,
    0x13, 0xf9, 0xc1, 0x31, 0x00, 0x0b, 0x80, 0x34, 0x00, 0x74, 0x05, 0x00, 0x4e, 0x01, 0x7e, 0x19,
    0xc9, 0xa1, 0xb8, 0x84, 0x86, 0x00, 0xac, 0xb0, 0xd2, 0x69, 0x34, 0xb2, 0x6a, 0x4a, 0x0c, 0x26,
    0x13, 0x08, 0x44, 0x21, 0xa1, 0xa1, 0xa1, 0xbd, 0x94, 0x80, 0xc2, 0xba, 0x5b, 0x7e, 0xcd, 0xbf,
    0xad, 0x00, 0x23, 0x04, 0x12, 0xb0, 0x04, 0xa0, 0x0d, 0x10, 0x4d, 0x01, 0x38, 0x21, 0x7c, 0x81,
    0x4c, 0x03, 0xb4, 0x80, 0x80, 0x0c, 0x02, 0x17, 0x99, 0x30, 0x0a, 0xe0, 0x13, 0xe2, 0x68, 0x66,
    0xe0, 0x30, 0xe0, 0x30, 0x28, 0x94, 0x02, 0x7c, 0x05, 0x46, 0xa3, 0x70, 0x1b, 0x70, 0xc2, 0x58,
    0xcc, 0x35, 0x86, 0x2e, 0xea, 0x80, 0x18, 0x93, 0x09, 0xa5, 0x10, 0x80, 0x0a, 0x00, 0x35, 0xc5,
    0x80, 0x1f, 0x10, 0x80, 0xa0, 0x20, 0xf6, 0x13, 0x03, 0x40, 0x43, 0xd1, 0x8b, 0x28, 0x04, 0xc1,
    0xa0, 0x27, 0x40, 0x18, 0x02, 0x81, 0xa1, 0xa8, 0xea, 0x25, 0x01, 0x95, 0x0d, 0x4b, 0x06, 0x6e,
    0xd8, 0xb4, 0xe7, 0xd6, 0xf0, 0x0b, 0xc0, 0x60, 0x01, 0xaa, 0x40, 0x0a, 0x52, 0x00, 0x8c, 0x00,
    0xec, 0x0c, 0x80, 0x5d, 0xc6, 0x00, 0x60, 0x08, 0x3c, 0x80, 0x16, 0x15, 0x80, 0xa1, 0x60, 0x21,
    0x28, 0x01, 0xd2, 0x00, 0x40, 0x90, 0x13, 0xe2, 0x13, 0x8c, 0x00, 0xa8, 0x00, 0xe5, 0x40, 0x67,
    0x02, 0x10, 0x50, 0xd0, 0x8c, 0x1a, 0xd0, 0x00, 0xe8, 0x10, 0x13, 0x40, 0x13, 0x00, 0x68, 0x05,
    0x00, 0x41, 0xc8, 0x7c, 0x0a, 0x06, 0x81, 0x50, 0x28, 0x42, 0x02, 0xa9, 0x00, 0xac, 0x00, 0xf0,
    0x98, 0x19, 0xc8, 0x64, 0x30, 0x18, 0x27, 0x13, 0x30, 0x0e, 0x90, 0x01, 0x41, 0x0f, 0xe0, 0x1d,
    0x80, 0xef, 0x60, 0x33, 0xbe, 0x26, 0x96, 0x1a, 0xc7, 0x13, 0x0b, 0x3e, 0xf7, 0x00, 0x15, 0x00,
    0x25, 0x21, 0xe0, 0x1d, 0x00, 0x3e, 0x01, 0xd9, 0x30, 0x07, 0x41, 0x80, 0x50, 0x02, 0xd2, 0x68,
    0x03, 0x82, 0x1e, 0x38, 0x68, 0x67, 0x47, 0x26, 0x01, 0x52, 0x80, 0x35, 0xe5, 0x81, 0x92, 0x17,
    0xe8, 0x21, 0x10, 0xd5, 0x93, 0xf1, 0x48, 0xc5, 0xa1, 0xc0, 0x2d, 0x47, 0x80,
];

/// 90 kHz time base, 25 fps: one frame lasts 3600 ticks.
const TIME_BASE_90K: Rational = Rational::new(1, 90_000);
const FRAME_DURATION: i64 = 3600;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg_hls_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn video_stream() -> Stream {
    let params = CodecParameters::new(CodecId::Mpeg1video, MediaType::Video);
    let mut stream = Stream::new(0, params);
    stream.time_base = TIME_BASE_90K;
    stream
}

/// Write an all-intra MPEG-1 clip, one keyframe per second, for `seconds`.
fn write_clip(out: &mut OutputContext, seconds: i64) {
    let frames = seconds * 25;
    for i in 0..frames {
        let mut packet = Packet::from_slice(M1V_I_FRAME);
        packet.stream_index = 0;
        packet.pts = i * FRAME_DURATION;
        packet.dts = packet.pts;
        packet.duration = FRAME_DURATION;
        if i % 25 == 0 {
            packet.flags = PacketFlags::KEY;
        }
        out.write_packet(&packet).unwrap();
    }
}

/// Playlist lines with their trailing newline removed.
fn playlist_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
}

fn extinf_entries(lines: &[String]) -> Vec<(f64, String)> {
    let mut entries = Vec::new();
    let mut duration = None;
    for line in lines {
        if let Some(value) = line.strip_prefix("#EXTINF:") {
            duration = Some(value.trim_end_matches(',').parse::<f64>().unwrap());
        } else if !line.starts_with('#')
            && let Some(duration) = duration.take()
        {
            entries.push((duration, line.clone()));
        }
    }
    entries
}

fn ffprobe_available() -> bool {
    Command::new("ffprobe")
        .arg("-version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

fn ffmpeg_has_hls_demuxer() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-demuxers"])
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).contains(" hls "))
        .unwrap_or(false)
}

fn assert_ts_segment(path: &Path) {
    let data = std::fs::read(path).unwrap();
    assert!(!data.is_empty(), "{} is empty", path.display());
    assert_eq!(
        data.len() % 188,
        0,
        "{} is not TS packet aligned",
        path.display()
    );
    assert!(
        data.iter()
            .enumerate()
            .all(|(i, b)| i % 188 != 0 || *b == 0x47),
        "{} has a broken TS sync byte",
        path.display()
    );
}

#[test]
fn event_playlist_and_segments_from_mpeg1_clip() {
    let dir = temp_dir("event");
    let playlist = dir.join("index.m3u8");
    let path = playlist.to_str().unwrap();

    let mut out = OutputContext::create(path, "hls", &[video_stream()]).unwrap();
    write_clip(&mut out, 6);
    out.finish().unwrap();

    let lines = playlist_lines(&playlist);
    assert_eq!(lines[0], "#EXTM3U");
    assert_eq!(lines[1], "#EXT-X-VERSION:3");
    assert_eq!(lines[2], "#EXT-X-TARGETDURATION:2");
    assert_eq!(lines[3], "#EXT-X-MEDIA-SEQUENCE:0");
    assert_eq!(lines[4], "#EXT-X-PLAYLIST-TYPE:EVENT");
    assert_eq!(lines.last().unwrap(), "#EXT-X-ENDLIST");

    let entries = extinf_entries(&lines);
    assert_eq!(entries.len(), 3, "playlist: {lines:?}");
    let total: f64 = entries.iter().map(|(duration, _)| duration).sum();
    assert!((total - 6.0).abs() < 0.1, "playlist duration {total}");

    for (i, (duration, filename)) in entries.iter().enumerate() {
        assert_eq!(filename, &format!("segment_{i:03}.ts"));
        assert!(*duration > 0.0);
        assert_ts_segment(&dir.join(filename));
    }

    if ffprobe_available() {
        // Every segment is a readable MPEG-TS file with an MPEG-1 video stream.
        for (_, filename) in &entries {
            let output = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "csv=p=0",
                ])
                .arg(dir.join(filename))
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "ffprobe failed on {filename}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "mpeg1video");
        }

        // The playlist duration is the sum of the EXTINF durations.
        let output = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
            ])
            .arg(&playlist)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "ffprobe failed on the playlist: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let probed: f64 = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .unwrap();
        assert!(
            (probed - total).abs() < 0.1,
            "ffprobe duration {probed} vs {total}"
        );
    }

    if ffmpeg_has_hls_demuxer() {
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&playlist)
            .args(["-f", "null", "-"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "ffmpeg could not play the playlist: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn custom_segment_filename_and_time_splitting() {
    let dir = temp_dir("options");
    let playlist = dir.join("index.m3u8");
    let path = playlist.to_str().unwrap();
    let options = [
        ("hls_time".to_string(), "1".to_string()),
        (
            "hls_segment_filename".to_string(),
            "part_%02d.ts".to_string(),
        ),
    ];

    let mut out =
        OutputContext::create_with_options(path, "hls", &[video_stream()], &options, &[]).unwrap();
    write_clip(&mut out, 3);
    out.finish().unwrap();

    let lines = playlist_lines(&playlist);
    assert_eq!(lines[2], "#EXT-X-TARGETDURATION:1");
    let entries = extinf_entries(&lines);
    assert_eq!(entries.len(), 3, "playlist: {lines:?}");
    for (i, (_, filename)) in entries.iter().enumerate() {
        assert_eq!(filename, &format!("part_{i:02}.ts"));
        assert_ts_segment(&dir.join(filename));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audio_only_output_splits_by_time() {
    let dir = temp_dir("audio");
    let playlist = dir.join("index.m3u8");
    let path = playlist.to_str().unwrap();

    let params = CodecParameters::new(CodecId::Mp2, MediaType::Audio);
    let mut stream = Stream::new(0, params);
    stream.time_base = TIME_BASE_90K;
    let mut out = OutputContext::create(path, "hls", &[stream]).unwrap();

    // Half-second MP2-sized packets; every packet can start a segment
    // because there is no video stream to wait for a keyframe on.
    for i in 0..6 {
        let mut packet = Packet::from_slice(&[0xaa; 96]);
        packet.stream_index = 0;
        packet.pts = i * 45_000;
        packet.dts = packet.pts;
        packet.duration = 45_000;
        out.write_packet(&packet).unwrap();
    }
    out.finish().unwrap();

    let lines = playlist_lines(&playlist);
    let entries = extinf_entries(&lines);
    assert_eq!(entries.len(), 2, "playlist: {lines:?}");
    // Segments start at 0 s and 2 s (the default hls_time is 2 s); the last
    // one ends with the final packet.
    assert!((entries[0].0 - 2.0).abs() < 0.01);
    assert!((entries[1].0 - 1.0).abs() < 0.01);
    for (_, filename) in &entries {
        assert_ts_segment(&dir.join(filename));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
