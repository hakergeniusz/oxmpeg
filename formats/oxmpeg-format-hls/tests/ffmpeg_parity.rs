//! End-to-end HLS tests over a local HTTP server, compared with FFmpeg.
//!
//! A short MPEG-TS HLS stream is generated with ffmpeg, served by
//! `python3 -m http.server` (no Range support, like a plain static server) and
//! opened through `InputContext` by URL. Packet counts, payload sizes,
//! duration and start time are compared against ffprobe on the same URL.
//! Tests skip when ffmpeg/ffprobe/python3 are not installed.

use std::collections::BTreeMap;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// Ensure the demuxer registration is linked into the test binary.
use oxmpeg_format_hls as _;

use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::Stream;

/// A unique scratch directory under TMPDIR, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-hls-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_for_port(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("local HTTP server on port {port} did not start");
}

/// Kills the child server when the test ends or panics.
struct ServerGuard(Child);

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_server(dir: &Path) -> Option<(ServerGuard, u16)> {
    let python = find_program("python3")?;
    let port = free_port();
    let child = Command::new(python)
        .args([
            "-m",
            "http.server",
            &port.to_string(),
            "--bind",
            "127.0.0.1",
            "--directory",
            dir.to_str()?,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    wait_for_port(port);
    Some((ServerGuard(child), port))
}

/// Generate a 4 s A/V HLS stream (MPEG-TS segments) into `dir`.
fn generate_hls(ffmpeg: &str, dir: &Path, extra: &[&str]) {
    std::fs::create_dir_all(dir).unwrap();
    let output = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-c:v",
            "mpeg2video",
            "-q:v",
            "5",
            "-c:a",
            "mp2",
            "-b:a",
            "128k",
            "-f",
            "hls",
            "-hls_time",
            "1",
            "-hls_list_size",
            "0",
            "-hls_segment_filename",
            dir.join("seg%03d.ts").to_str().unwrap(),
        ])
        .args(extra)
        .arg(dir.join("index.m3u8"))
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg hls generation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

struct Demuxed {
    streams: Vec<Stream>,
    packets: Vec<Packet>,
    duration: i64,
    start_time: i64,
}

fn demux(url: &str) -> Demuxed {
    let mut ctx = InputContext::open(url).unwrap();
    let streams = ctx.streams.clone();
    let duration = ctx.duration;
    let start_time = ctx.start_time;
    let mut packets = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet on {url}: {e}"),
        }
    }
    Demuxed {
        streams,
        packets,
        duration,
        start_time,
    }
}

fn media_type_name(media_type: MediaType) -> &'static str {
    match media_type {
        MediaType::Video => "video",
        MediaType::Audio => "audio",
        MediaType::Subtitle => "subtitle",
        MediaType::Data => "data",
        _ => "other",
    }
}

fn oxmpeg_counts(demuxed: &Demuxed) -> BTreeMap<String, i64> {
    let mut counts = BTreeMap::new();
    for packet in &demuxed.packets {
        let name = media_type_name(demuxed.streams[packet.stream_index].codec_params.media_type);
        *counts.entry(name.to_string()).or_insert(0) += 1;
    }
    counts
}

fn oxmpeg_sizes(demuxed: &Demuxed) -> BTreeMap<String, u64> {
    let mut sizes = BTreeMap::new();
    for packet in &demuxed.packets {
        let name = media_type_name(demuxed.streams[packet.stream_index].codec_params.media_type);
        *sizes.entry(name.to_string()).or_insert(0) += packet.data.size() as u64;
    }
    sizes
}

fn ffprobe(ffprobe: &str, args: &[&str], url: &str) -> String {
    let output = Command::new(ffprobe)
        .args(["-v", "error"])
        .args(args)
        .arg(url)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// ffprobe packet counts per media type.
fn ffprobe_counts(ffprobe_bin: &str, url: &str) -> BTreeMap<String, i64> {
    let text = ffprobe(
        ffprobe_bin,
        &[
            "-count_packets",
            "-show_entries",
            "stream=codec_type,nb_read_packets",
            "-of",
            "csv=p=0",
        ],
        url,
    );
    let mut counts = BTreeMap::new();
    for line in text.lines() {
        let mut fields = line.split(',');
        let (Some(kind), Some(count)) = (fields.next(), fields.next()) else {
            continue;
        };
        counts.insert(kind.to_string(), count.parse().unwrap());
    }
    counts
}

/// ffprobe payload bytes per media type.
fn ffprobe_sizes(ffprobe_bin: &str, url: &str) -> BTreeMap<String, u64> {
    let text = ffprobe(
        ffprobe_bin,
        &["-show_entries", "packet=codec_type,size", "-of", "csv=p=0"],
        url,
    );
    let mut sizes = BTreeMap::new();
    for line in text.lines() {
        let mut fields = line.split(',');
        let (Some(kind), Some(size)) = (fields.next(), fields.next()) else {
            continue;
        };
        *sizes.entry(kind.to_string()).or_insert(0) += size.parse::<u64>().unwrap();
    }
    sizes
}

fn ffprobe_float(ffprobe_bin: &str, entry: &str, url: &str) -> f64 {
    let arg = format!("format={entry}");
    let text = ffprobe(ffprobe_bin, &["-show_entries", &arg, "-of", "csv=p=0"], url);
    text.trim().parse().unwrap_or(f64::NAN)
}

fn assert_dts_monotonic(demuxed: &Demuxed) {
    let mut last = vec![i64::MIN; demuxed.streams.len()];
    for packet in &demuxed.packets {
        if packet.dts == NOPTS_VALUE {
            continue;
        }
        let previous = &mut last[packet.stream_index];
        assert!(
            packet.dts >= *previous,
            "dts went backwards on stream {}: {} after {}",
            packet.stream_index,
            packet.dts,
            *previous
        );
        *previous = packet.dts;
    }
}

#[test]
fn http_media_playlist_matches_ffmpeg() {
    let (Some(ffmpeg), Some(ffprobe_bin)) = (find_program("ffmpeg"), find_program("ffprobe"))
    else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("media");
    let hls_dir = scratch.path("hls");
    generate_hls(&ffmpeg, &hls_dir, &[]);
    let Some((_server, port)) = start_server(&hls_dir) else {
        eprintln!("skipping: python3 not installed");
        return;
    };
    let url = format!("http://127.0.0.1:{port}/index.m3u8");

    let demuxed = demux(&url);
    assert_eq!(demuxed.streams.len(), 2, "video + audio stream expected");
    assert_dts_monotonic(&demuxed);
    assert!(
        demuxed.packets.len() > 10,
        "expected packets from several segments, got {}",
        demuxed.packets.len()
    );

    // The TS demuxer emits one packet per PES while FFmpeg splits audio PES
    // into frames with a parser, so audio packet counts differ; every payload
    // byte must still be delivered.
    let our_counts = oxmpeg_counts(&demuxed);
    let ffmpeg_counts = ffprobe_counts(&ffprobe_bin, &url);
    assert_eq!(
        our_counts.get("video"),
        ffmpeg_counts.get("video"),
        "video packet count"
    );
    assert!(
        our_counts.get("audio").copied().unwrap_or(0) > 0,
        "audio packets present"
    );
    assert_eq!(
        oxmpeg_sizes(&demuxed),
        ffprobe_sizes(&ffprobe_bin, &url),
        "payload sizes per media type"
    );

    // The HLS layer must deliver exactly what the per-segment TS demuxers
    // produce, in order: it is a transparent chaining of segments.
    let hls_sequence: Vec<_> = demuxed
        .packets
        .iter()
        .map(|p| {
            (
                media_type_name(demuxed.streams[p.stream_index].codec_params.media_type),
                p.pts,
                p.dts,
                p.data.size(),
            )
        })
        .collect();
    assert_eq!(
        hls_sequence,
        direct_ts_sequence(&hls_dir),
        "segment concatenation"
    );

    let ffmpeg_duration = ffprobe_float(&ffprobe_bin, "duration", &url);
    let our_duration = demuxed.duration as f64 / 1_000_000.0;
    assert!(
        (our_duration - ffmpeg_duration).abs() < 0.1,
        "duration {our_duration} vs ffmpeg {ffmpeg_duration}"
    );

    let ffmpeg_start = ffprobe_float(&ffprobe_bin, "start_time", &url);
    let our_start = demuxed.start_time as f64 / 1_000_000.0;
    assert!(
        (our_start - ffmpeg_start).abs() < 0.1,
        "start_time {our_start} vs ffmpeg {ffmpeg_start}"
    );
}

#[test]
fn http_master_playlist_follows_the_first_variant() {
    let (Some(ffmpeg), Some(ffprobe_bin)) = (find_program("ffmpeg"), find_program("ffprobe"))
    else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("master");
    let hls_dir = scratch.path("hls");
    generate_hls(
        &ffmpeg,
        &hls_dir,
        &[
            "-master_pl_name",
            "master.m3u8",
            "-var_stream_map",
            "v:0,a:0",
        ],
    );
    assert!(hls_dir.join("master.m3u8").exists());
    let Some((_server, port)) = start_server(&hls_dir) else {
        eprintln!("skipping: python3 not installed");
        return;
    };
    let url = format!("http://127.0.0.1:{port}/master.m3u8");

    let demuxed = demux(&url);
    assert_dts_monotonic(&demuxed);
    assert_eq!(
        oxmpeg_sizes(&demuxed),
        ffprobe_sizes(&ffprobe_bin, &url),
        "payload sizes per media type through the master playlist"
    );
    assert_eq!(
        oxmpeg_counts(&demuxed).get("video"),
        ffprobe_counts(&ffprobe_bin, &url).get("video"),
        "video packet count through the master playlist"
    );
}

#[test]
fn discontinuity_keeps_the_timeline_monotonic() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not installed");
        return;
    };
    let scratch = Scratch::new("discontinuity");
    let dir_a = scratch.path("a");
    let dir_b = scratch.path("b");
    generate_hls(&ffmpeg, &dir_a, &[]);
    generate_hls(&ffmpeg, &dir_b, &[]);

    // Splice both media playlists: every segment is copied into one directory
    // and the second stream starts after an EXT-X-DISCONTINUITY tag. The
    // second encode restarts its PTS at the same value as the first.
    let combined = scratch.path("combined");
    std::fs::create_dir_all(&combined).unwrap();
    let mut playlist = String::from(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:0\n",
    );
    let mut expected_packets = 0usize;
    for (dir, prefix) in [(&dir_a, "a"), (&dir_b, "b")] {
        let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
        let mut pending_extinf: Option<String> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("#EXTINF:") {
                pending_extinf = Some(format!("#EXTINF:{rest}"));
            } else if !line.starts_with('#') && !line.is_empty() {
                let name = format!("{prefix}_{line}");
                std::fs::copy(dir.join(line), combined.join(&name)).unwrap();
                playlist.push_str(pending_extinf.take().as_deref().unwrap_or("#EXTINF:1,"));
                playlist.push('\n');
                playlist.push_str(&name);
                playlist.push('\n');
                expected_packets += 1;
            }
        }
        if prefix == "a" {
            playlist.push_str("#EXT-X-DISCONTINUITY\n");
        }
    }
    playlist.push_str("#EXT-X-ENDLIST\n");
    std::fs::write(combined.join("index.m3u8"), playlist).unwrap();
    assert!(expected_packets > 2);

    let Some((_server, port)) = start_server(&combined) else {
        eprintln!("skipping: python3 not installed");
        return;
    };
    let url = format!("http://127.0.0.1:{port}/index.m3u8");

    let demuxed = demux(&url);
    assert_eq!(demuxed.streams.len(), 2);
    assert_dts_monotonic(&demuxed);
    // Both encodes are demuxed: no packets lost at the reset.
    let first_run = demux_single(&dir_a);
    let second_run = demux_single(&dir_b);
    assert_eq!(
        demuxed.packets.len(),
        first_run + second_run,
        "packets from both discontinuity epochs"
    );
}

/// Demux every `.ts` file of `dir` in name order, as (media type, pts, dts,
/// size). This is the ground truth the HLS demuxer must reproduce across
/// segment boundaries.
fn direct_ts_sequence(dir: &Path) -> Vec<(&'static str, i64, i64, usize)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            (path.extension().and_then(|e| e.to_str()) == Some("ts")).then_some(path)
        })
        .collect();
    files.sort();
    let mut out = Vec::new();
    for file in files {
        let mut ctx = InputContext::open(file.to_str().unwrap()).unwrap();
        let streams = ctx.streams.clone();
        loop {
            match ctx.read_packet() {
                Ok(p) => out.push((
                    media_type_name(streams[p.stream_index].codec_params.media_type),
                    p.pts,
                    p.dts,
                    p.data.size(),
                )),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet on {}: {e}", file.display()),
            }
        }
    }
    out
}

/// Count packets of a local (non-HTTP) HLS playlist.
fn demux_single(dir: &Path) -> usize {
    let url = dir.join("index.m3u8");
    let mut ctx = InputContext::open(url.to_str().unwrap()).unwrap();
    let mut count = 0;
    loop {
        match ctx.read_packet() {
            Ok(_) => count += 1,
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    count
}

#[test]
fn seek_reaches_the_requested_position() {
    let (Some(ffmpeg), Some(_ffprobe_bin)) = (find_program("ffmpeg"), find_program("ffprobe"))
    else {
        eprintln!("skipping: ffmpeg/ffprobe not installed");
        return;
    };
    let scratch = Scratch::new("seek");
    let hls_dir = scratch.path("hls");
    generate_hls(&ffmpeg, &hls_dir, &[]);
    let Some((_server, port)) = start_server(&hls_dir) else {
        eprintln!("skipping: python3 not installed");
        return;
    };
    let url = format!("http://127.0.0.1:{port}/index.m3u8");

    let mut ctx = InputContext::open(&url).unwrap();
    let (stream_index, time_base) = ctx
        .streams
        .iter()
        .enumerate()
        .find(|(_, stream)| stream.codec_params.media_type == MediaType::Video)
        .map(|(i, stream)| (i, stream.time_base))
        .expect("video stream");
    let target_us = 2_000_000i64;
    let target_ts = oxmpeg_core::rational::rescale_q(
        target_us,
        oxmpeg_core::rational::Rational::new(1, 1_000_000),
        time_base,
    );
    ctx.seek(
        stream_index,
        target_ts,
        oxmpeg_format::demuxer::SeekFlags::empty(),
    )
    .unwrap();

    // Packets before the target may still be interleaved from other streams;
    // the first packet of the requested stream must land at/after it.
    let mut found = false;
    for _ in 0..200 {
        let packet = ctx.read_packet().unwrap();
        if packet.stream_index != stream_index || packet.dts == NOPTS_VALUE {
            continue;
        }
        let got_us = oxmpeg_core::rational::rescale_q(
            packet.dts,
            time_base,
            oxmpeg_core::rational::Rational::new(1, 1_000_000),
        );
        assert!(
            got_us >= target_us - 200_000 && got_us <= target_us + 2_000_000,
            "first video packet after seek at {got_us} us, target {target_us} us"
        );
        found = true;
        break;
    }
    assert!(found, "no video packet after seek");
}
