//! End-to-end parity of the raw AC-3 / E-AC-3 demuxer and muxer against
//! FFmpeg.
//!
//! Requires an `ffmpeg`/`ffprobe` on PATH (or `FFMPEG`/`FFPROBE` env
//! vars); the tests return early when they are missing. Source streams are
//! generated with FFmpeg's own AC-3 / E-AC-3 encoders, demuxed with
//! `oxmpeg-format-ac3`, decoded through the oxideav AC-3 adapter and compared
//! sample-for-sample with FFmpeg's decode. Muxing the demuxed packets back out
//! must give FFmpeg the identical PCM.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use md5::{Digest, Md5};

use oxmpeg_ac3_oxideav as _;
use oxmpeg_codec::registry::find_decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format_ac3 as _;

/// Unique scratch directory under `TMPDIR`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-ac3-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn find_program(env_var: &str, name: &str) -> Option<String> {
    if let Ok(path) = std::env::var(env_var) {
        return Some(path);
    }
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

fn run(cmd: &mut Command) -> Vec<u8> {
    let output = cmd.output().expect("spawn command");
    assert!(
        output.status.success(),
        "command failed: {cmd:?}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn pcm_md5(data: &[u8]) -> String {
    let digest = Md5::digest(data);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// FFmpeg's decode of `path` as interleaved 16-bit PCM.
fn ffmpeg_pcm(ffmpeg: &str, path: &Path) -> Vec<u8> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-v",
        "error",
        "-i",
        path.to_str().unwrap(),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]);
    run(&mut cmd)
}

/// Number of audio frames FFmpeg's decoder produces for `path`.
fn ffprobe_frames(ffprobe: &str, path: &Path) -> usize {
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nw=1:nk=1",
        path.to_str().unwrap(),
    ]);
    let out = run(&mut cmd);
    String::from_utf8_lossy(&out).trim().parse().unwrap()
}

fn generate(ffmpeg: &str, path: &Path, codec: &str) {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2",
        "-ac",
        "2",
        "-c:a",
        codec,
        "-b:a",
        "192k",
        path.to_str().unwrap(),
    ]);
    run(&mut cmd);
}

fn demux(path: &Path) -> (Vec<Packet>, Stream) {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let stream = input.stream(0).unwrap().clone();
    let mut packets = Vec::new();
    while let Ok(packet) = input.read_packet() {
        packets.push(packet);
    }
    (packets, stream)
}

fn decode(packets: &[Packet], stream: &Stream) -> Vec<u8> {
    let params = stream.codec_params.clone();
    let factory = find_decoder(params.codec_id).expect("AC-3 decoder registered");
    let mut decoder = factory.create(params).expect("decoder opens");
    for packet in packets {
        decoder.send_packet(Some(packet)).expect("send_packet");
    }
    decoder.send_packet(None).expect("flush");
    let mut pcm = Vec::new();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let FrameData::Audio(audio) = &frame.data {
                    for plane in &audio.planes {
                        let data = plane.buffer.data();
                        pcm.extend_from_slice(&data[plane.offset..plane.offset + plane.linesize]);
                    }
                }
            }
            Err(Error::Eof) | Err(Error::Again) => break,
            Err(err) => panic!("receive_frame: {err:?}"),
        }
    }
    pcm
}

fn mux_to(packets: &[Packet], streams: &[Stream], path: &Path, format: &str) {
    let mut output = OutputContext::create(path.to_str().unwrap(), format, streams).unwrap();
    for packet in packets {
        output.write_packet(packet).unwrap();
    }
    output.finish().unwrap();
}

fn check_codec(ffmpeg: &str, ffprobe: &str, codec: &str, codec_id: CodecId, format: &str) {
    let scratch = Scratch::new(codec);
    let source = PathBuf::from(scratch.path(&format!("source.{}", format)));
    generate(ffmpeg, &source, codec);

    let (packets, stream) = demux(&source);
    assert!(!packets.is_empty(), "demuxed no packets");
    assert_eq!(stream.codec_params.codec_id, codec_id);
    assert_eq!(stream.codec_params.sample_rate, 48_000);
    assert_eq!(stream.codec_params.channel_layout.nb_channels, 2);
    for packet in &packets {
        let data = packet.data.data();
        assert!(data.len() >= 7, "packet shorter than a header");
        assert_eq!(&data[..2], &[0x0b, 0x77], "packet must start at a syncword");
    }

    // One packet per syncframe: FFmpeg's decoder reports the same frame count.
    assert_eq!(
        packets.len(),
        ffprobe_frames(ffprobe, &source),
        "packet count must match FFmpeg's decoded frame count"
    );

    // Decode through the AC-3 adapter and compare with FFmpeg's decode.
    let reference = ffmpeg_pcm(ffmpeg, &source);
    // The oxideav AC-3 decoder is an independent implementation, so its
    // 16-bit output matches FFmpeg's float decoder within rounding, not
    // bit-exactly. The demuxer itself is exact: the packets carry the same
    // bytes FFmpeg's parser produces (frame count checked above) and the
    // remux below is compared byte for byte.
    let decoded = decode(&packets, &stream);
    assert_eq!(
        decoded.len(),
        reference.len(),
        "decoded PCM length differs from FFmpeg"
    );
    let max_diff = decoded
        .chunks_exact(2)
        .zip(reference.chunks_exact(2))
        .map(|(a, b)| {
            (i32::from(i16::from_le_bytes([a[0], a[1]]))
                - i32::from(i16::from_le_bytes([b[0], b[1]])))
            .abs()
        })
        .max()
        .unwrap();
    let signal: f64 = reference
        .chunks_exact(2)
        .map(|b| (f64::from(i16::from_le_bytes([b[0], b[1]]))).powi(2))
        .sum();
    let noise: f64 = decoded
        .chunks_exact(2)
        .zip(reference.chunks_exact(2))
        .map(|(a, b)| {
            (f64::from(i16::from_le_bytes([a[0], a[1]]))
                - f64::from(i16::from_le_bytes([b[0], b[1]])))
            .powi(2)
        })
        .sum();
    let snr_db = 10.0 * (signal / noise).log10();
    assert!(
        max_diff <= 16,
        "decoded PCM deviates from FFmpeg by {max_diff} LSB"
    );
    assert!(
        snr_db >= 60.0,
        "decoded PCM SNR against FFmpeg is only {snr_db:.2} dB"
    );

    // Mux the demuxed packets back and let FFmpeg decode the result.
    let remuxed = PathBuf::from(scratch.path(&format!("remuxed.{}", format)));
    mux_to(&packets, std::slice::from_ref(&stream), &remuxed, format);
    let remuxed_pcm = ffmpeg_pcm(ffmpeg, &remuxed);
    assert_eq!(
        pcm_md5(&remuxed_pcm),
        pcm_md5(&reference),
        "FFmpeg decodes different PCM from the remuxed file"
    );

    // The remuxed file demuxes back to the identical syncframes.
    let (again, _) = demux(&remuxed);
    assert_eq!(again.len(), packets.len());
    for (a, b) in again.iter().zip(packets.iter()) {
        assert_eq!(a.data.data(), b.data.data());
    }
}

#[test]
fn ac3_demux_decode_mux_matches_ffmpeg() {
    let (Some(ffmpeg), Some(ffprobe)) = (
        find_program("FFMPEG", "ffmpeg"),
        find_program("FFPROBE", "ffprobe"),
    ) else {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        return;
    };
    check_codec(&ffmpeg, &ffprobe, "ac3", CodecId::Ac3, "ac3");
}

#[test]
fn eac3_demux_decode_mux_matches_ffmpeg() {
    let (Some(ffmpeg), Some(ffprobe)) = (
        find_program("FFMPEG", "ffmpeg"),
        find_program("FFPROBE", "ffprobe"),
    ) else {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        return;
    };
    check_codec(&ffmpeg, &ffprobe, "eac3", CodecId::Eac3, "eac3");
}
