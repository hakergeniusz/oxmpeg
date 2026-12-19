//! End-to-end HTTP input tests.
//!
//! A local `python3` server exposes a generated WAV file and the same file is
//! opened through `InputContext` by URL. Demuxed packets and decoded PCM must
//! match the local file byte for byte. Variants cover a range-capable server
//! (seeking reconnects with a `Range` request), a plain server (seeking falls
//! back to reading and discarding) and a flaky server whose first response is
//! truncated (reading must resume instead of reporting EOF).

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// Force the inventory registrations of the WAV demuxer and PCM decoder into
// this test binary.
use oxmpeg_format_wav as _;
use oxmpeg_symphonia as _;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::SeekFlags;

fn audiogen() -> &'static str {
    env!("CARGO_BIN_EXE_oxmpeg-audiogen")
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-http-io-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Generate a short WAV file with the repository's audiogen binary.
fn generate_wav(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    let status = Command::new(audiogen())
        .arg(path.to_str().unwrap())
        .arg("8000")
        .arg("1")
        .status()
        .expect("failed to run oxmpeg-audiogen");
    assert!(status.success(), "audiogen failed");
    path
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

fn python3_available() -> bool {
    Command::new("python3")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// Start `python3 -m http.server` serving `dir` (no Range support, like the
/// stock module).
fn start_plain_server(dir: &Path) -> (ServerGuard, u16) {
    let port = free_port();
    let child = Command::new("python3")
        .args([
            "-m",
            "http.server",
            &port.to_string(),
            "--bind",
            "127.0.0.1",
            "--directory",
            dir.to_str().unwrap(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to start python3 http.server");
    wait_for_port(port);
    (ServerGuard(child), port)
}

/// Start a small Range-capable server. Every request's Range header is
/// appended to `log` so the test can prove a seek really reconnected.
fn start_range_server(dir: &Path, log: &Path) -> (ServerGuard, u16) {
    let port = free_port();
    let script = dir.join("range_server.py");
    std::fs::write(
        &script,
        format!(
            r#"
import http.server, os, re, sys
LOG = {log:?}
ROOT = {root:?}
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        with open(LOG, "a") as f:
            f.write(self.headers.get("Range", "-") + "\n")
        path = os.path.join(ROOT, self.path.lstrip("/"))
        if not os.path.isfile(path):
            self.send_error(404)
            return
        data = open(path, "rb").read()
        start = 0
        match = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        if match:
            start = int(match.group(1))
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % len(data))
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", {port}), Handler).serve_forever()
"#,
            log = log.to_str().unwrap(),
            root = dir.to_str().unwrap(),
            port = port,
        ),
    )
    .unwrap();
    let child = Command::new("python3")
        .arg(&script)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to start range server");
    wait_for_port(port);
    (ServerGuard(child), port)
}

/// Start a server that drops its first response halfway through the body and
/// serves `Range` requests afterwards. Every request's Range header is
/// appended to `log`, so the test can prove the read resumed instead of
/// restarting.
fn start_flaky_server(dir: &Path, log: &Path) -> (ServerGuard, u16) {
    let port = free_port();
    let marker = dir.join("first-request-served");
    let script = dir.join("flaky_server.py");
    std::fs::write(
        &script,
        format!(
            r#"
import http.server, os, re
LOG = {log:?}
ROOT = {root:?}
MARKER = {marker:?}
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        with open(LOG, "a") as f:
            f.write(self.headers.get("Range", "-") + "\n")
        path = os.path.join(ROOT, self.path.lstrip("/"))
        if not os.path.isfile(path):
            self.send_error(404)
            return
        data = open(path, "rb").read()
        first = not os.path.exists(MARKER)
        if first:
            open(MARKER, "w").close()
        match = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        start = int(match.group(1)) if match else 0
        if first:
            # Declare the full length, deliver half, then drop the connection.
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[:len(data) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        if start >= len(data):
            self.send_response(416)
            self.send_header("Content-Range", "bytes */%d" % len(data))
            self.end_headers()
            return
        if match:
            self.send_response(206)
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", {port}), Handler).serve_forever()
"#,
            log = log.to_str().unwrap(),
            root = dir.to_str().unwrap(),
            marker = marker.to_str().unwrap(),
            port = port,
        ),
    )
    .unwrap();
    let child = Command::new("python3")
        .arg(&script)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to start flaky server");
    wait_for_port(port);
    (ServerGuard(child), port)
}

/// Demux every packet of the first stream, keeping stream index, timestamps
/// and payload bytes.
fn demux_all(path: &str) -> Vec<(usize, i64, i64, Vec<u8>)> {
    let mut input = InputContext::open(path).unwrap_or_else(|e| panic!("open {path}: {e:?}"));
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => packets.push((
                packet.stream_index,
                packet.pts,
                packet.dts,
                packet.data.data().to_vec(),
            )),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet from {path}: {e:?}"),
        }
    }
    packets
}

/// Decode packets with the stream parameters of `source`.
fn decode(source: &str, packets: &[Packet]) -> Vec<Vec<u8>> {
    let input = InputContext::open(source).unwrap();
    let params = input.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    let mut out = Vec::new();
    for packet in packets {
        decoder.send_packet(Some(packet)).unwrap();
        loop {
            match decoder.receive_frame() {
                Ok(frame) => out.push(audio_frame_bytes(&frame)),
                Err(Error::Again | Error::Eof) => break,
                Err(e) => panic!("decode: {e:?}"),
            }
        }
    }
    out
}

fn audio_frame_bytes(frame: &Frame) -> Vec<u8> {
    match &frame.data {
        FrameData::Audio(audio) => {
            let mut bytes = Vec::new();
            for plane in &audio.planes {
                let data = plane.buffer.data();
                bytes.extend_from_slice(&data[plane.offset..plane.offset + plane.linesize]);
            }
            bytes
        }
        FrameData::Video(_) => panic!("expected an audio frame"),
    }
}

/// PCM payload of a canonical RIFF/WAVE file (the bytes of its `data` chunk).
fn wav_payload(path: &Path) -> Vec<u8> {
    let file = std::fs::read(path).unwrap();
    assert_eq!(&file[0..4], b"RIFF");
    assert_eq!(&file[8..12], b"WAVE");
    let mut pos = 12;
    while pos + 8 <= file.len() {
        let id = &file[pos..pos + 4];
        let size = u32::from_le_bytes(file[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &file[pos + 8..(pos + 8 + size).min(file.len())];
        if id == b"data" {
            return body.to_vec();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("no data chunk in {}", path.display());
}

#[test]
fn http_input_demuxes_and_decodes_like_local_file() {
    if !python3_available() {
        eprintln!("skipping: python3 is not available");
        return;
    }
    let dir = scratch_dir("plain");
    let wav = generate_wav(&dir, "tone.wav");
    let (_server, port) = start_plain_server(&dir);
    let url = format!("http://127.0.0.1:{port}/tone.wav");

    // Demuxed packets are identical over HTTP and from the local file.
    let local_packets = demux_all(wav.to_str().unwrap());
    let http_packets = demux_all(&url);
    assert!(!local_packets.is_empty());
    assert_eq!(local_packets, http_packets);

    // Decode a few packets and compare with the file's PCM payload.
    let payload = wav_payload(&wav);
    let mut input = InputContext::open(&url).unwrap();
    let mut packets = Vec::new();
    for _ in 0..3 {
        let packet = input.read_packet().unwrap();
        packets.push(packet);
    }
    let decoded: Vec<u8> = decode(&url, &packets).concat();
    assert!(!decoded.is_empty());
    assert_eq!(&decoded[..], &payload[..decoded.len()]);
}

#[test]
fn http_range_seek_reconnects() {
    if !python3_available() {
        eprintln!("skipping: python3 is not available");
        return;
    }
    let dir = scratch_dir("range");
    let wav = generate_wav(&dir, "tone.wav");
    let log = dir.join("requests.log");
    let _ = std::fs::write(&log, b"");
    let (_server, port) = start_range_server(&dir, &log);
    let url = format!("http://127.0.0.1:{port}/tone.wav");

    let mut local = InputContext::open(wav.to_str().unwrap()).unwrap();
    let mut http = InputContext::open(&url).unwrap();

    // Seek one second in (WAV time base is 1/sample_rate) on both inputs.
    let timestamp = 8000;
    local.seek(0, timestamp, SeekFlags::empty()).unwrap();
    http.seek(0, timestamp, SeekFlags::empty()).unwrap();

    let local_packet = local.read_packet().unwrap();
    let http_packet = http.read_packet().unwrap();
    assert_eq!(local_packet.pts, http_packet.pts);
    assert_eq!(local_packet.data.data(), http_packet.data.data());

    // The HTTP seek must have issued a Range request; a plain reconnect would
    // log "-" instead and still return correct bytes by discarding.
    let requests = std::fs::read_to_string(&log).unwrap();
    assert!(
        requests
            .lines()
            .any(|line| line.starts_with("bytes=") && line != "bytes=0-"),
        "no non-zero Range request in:\n{requests}"
    );
}

#[test]
fn http_seek_without_range_support_discards_prefix() {
    if !python3_available() {
        eprintln!("skipping: python3 is not available");
        return;
    }
    let dir = scratch_dir("plain-seek");
    let wav = generate_wav(&dir, "tone.wav");
    // The stock http.server module ignores Range and always answers 200, so
    // the seek has to fall back to reconnecting and reading the prefix.
    let (_server, port) = start_plain_server(&dir);
    let url = format!("http://127.0.0.1:{port}/tone.wav");

    let mut local = InputContext::open(wav.to_str().unwrap()).unwrap();
    let mut http = InputContext::open(&url).unwrap();

    let timestamp = 8000;
    local.seek(0, timestamp, SeekFlags::empty()).unwrap();
    http.seek(0, timestamp, SeekFlags::empty()).unwrap();

    let local_packet = local.read_packet().unwrap();
    let http_packet = http.read_packet().unwrap();
    assert_eq!(local_packet.pts, http_packet.pts);
    assert_eq!(local_packet.data.data(), http_packet.data.data());
}

#[test]
fn http_reconnects_after_dropped_connection() {
    if !python3_available() {
        eprintln!("skipping: python3 is not available");
        return;
    }
    let dir = scratch_dir("flaky");
    let wav = generate_wav(&dir, "tone.wav");
    let log = dir.join("requests.log");
    let _ = std::fs::write(&log, b"");
    let (_server, port) = start_flaky_server(&dir, &log);
    let url = format!("http://127.0.0.1:{port}/tone.wav");

    // The first response is truncated; the read must resume with a Range
    // request and still deliver the complete file.
    let local_packets = demux_all(wav.to_str().unwrap());
    let http_packets = demux_all(&url);
    assert!(!local_packets.is_empty());
    assert_eq!(local_packets, http_packets);

    let requests = std::fs::read_to_string(&log).unwrap();
    assert!(
        requests
            .lines()
            .any(|line| line.starts_with("bytes=") && line != "bytes=0-"),
        "the dropped response was not resumed with a Range request:\n{requests}"
    );
}
