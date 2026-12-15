//! FATE integration tests for Sony Wave64 demuxing and RF64 muxing.
//!
//! Wave64 is a RIFF-like container with 16-byte GUID chunk ids and 64-bit
//! chunk sizes; RF64 replaces the RIFF header with a ds64 chunk carrying
//! 64-bit sizes. FFmpeg reads and writes both, so the tests cross-validate
//! against the ffmpeg binary when it is available.
//!
//! The oxmpeg side opens files through the registered "wav" demuxer by name
//! instead of probing: raw H.264 probing also claims arbitrary PCM payloads
//! that happen to contain Annex B start codes, and probe ties are resolved by
//! link order.

mod common;

use common::TempDir;
use oxmpeg_format::demuxer::DemuxerHeader;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name};
use std::process::Command;

// Link the WAV demuxer/muxer registrations into this test binary.
use oxmpeg_format_wav as _;

// Sony Wave64 GUIDs (libavformat/w64.c).
const W64_GUID_RIFF: [u8; 16] = [
    b'r', b'i', b'f', b'f', 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00,
];
const W64_GUID_WAVE: [u8; 16] = [
    b'w', b'a', b'v', b'e', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];
const W64_GUID_FMT: [u8; 16] = [
    b'f', b'm', b't', b' ', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];
const W64_GUID_DATA: [u8; 16] = [
    b'd', b'a', b't', b'a', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

fn oxmpeg_audiogen() -> String {
    env!("CARGO_BIN_EXE_oxmpeg-audiogen").to_string()
}

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Generate a synthetic WAV with oxmpeg-audiogen.
fn generate_wav(dir: &TempDir, sample_rate: u32, channels: u32) -> String {
    let path = dir.path("source.wav");
    let status = Command::new(oxmpeg_audiogen())
        .args([&path, &sample_rate.to_string(), &channels.to_string()])
        .status()
        .expect("failed to run oxmpeg-audiogen");
    assert!(status.success(), "oxmpeg-audiogen failed");
    path
}

/// Demux a file with the registered WAV demuxer and return header + PCM.
fn oxmpeg_demux(path: &str) -> (DemuxerHeader, Vec<u8>) {
    let factory = find_demuxer_by_name("wav").expect("wav demuxer not registered");
    let mut io = BufferedIo::new(Box::new(FileIo::open(path).unwrap()));
    let mut demuxer = factory.create().unwrap();
    let header = demuxer
        .read_header(&mut io)
        .unwrap_or_else(|e| panic!("wav demux failed for {path}: {e:?}"));
    let mut pcm = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        pcm.extend_from_slice(packet.data.data());
    }
    (header, pcm)
}

/// Decoded PCM (s16le) as FFmpeg sees it.
fn ffmpeg_decode(path: &str) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-f", "s16le", "-"])
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg could not decode {path}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Build a Wave64 file from a RIFF/WAVE file: same chunks, GUID ids and
/// 64-bit sizes that include the 24-byte chunk header.
fn wav_to_w64(wav: &[u8]) -> Vec<u8> {
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    let mut chunks: Vec<([u8; 16], &[u8])> = Vec::new();
    let mut pos = 12;
    while pos + 8 <= wav.len() {
        let tag = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload = &wav[pos + 8..(pos + 8 + size).min(wav.len())];
        match tag {
            b"fmt " => chunks.push((W64_GUID_FMT, payload)),
            b"data" => chunks.push((W64_GUID_DATA, payload)),
            _ => {}
        }
        pos += 8 + size + (size & 1);
    }
    assert!(chunks.iter().any(|(guid, _)| *guid == W64_GUID_FMT));
    assert!(chunks.iter().any(|(guid, _)| *guid == W64_GUID_DATA));

    let mut out = Vec::new();
    out.extend_from_slice(&W64_GUID_RIFF);
    let riff_size_pos = out.len();
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&W64_GUID_WAVE);
    for (guid, payload) in chunks {
        out.extend_from_slice(&guid);
        out.extend_from_slice(&(24 + payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
    }
    let riff_size = (out.len() - 24) as u64;
    out[riff_size_pos..riff_size_pos + 8].copy_from_slice(&riff_size.to_le_bytes());
    out
}

/// Demux a hand-built Wave64 (GUID chunks) and compare the PCM with both the
/// source WAV and FFmpeg's decode of the Wave64.
#[test]
fn w64_demux_matches_source_wav() {
    let dir = TempDir::new("w64-demux");
    let wav_path = generate_wav(&dir, 44100, 2);
    let wav = std::fs::read(&wav_path).unwrap();
    let w64_path = dir.path("crafted.w64");
    std::fs::write(&w64_path, wav_to_w64(&wav)).unwrap();

    let (_, wav_pcm) = oxmpeg_demux(&wav_path);
    let (header, w64_pcm) = oxmpeg_demux(&w64_path);
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.sample_rate, 44100);
    assert_eq!(header.streams[0].codec_params.block_align, 4);
    assert_eq!(wav_pcm, w64_pcm, "Wave64 demux differs from the source WAV");

    if have_ffmpeg() {
        assert_eq!(
            w64_pcm,
            ffmpeg_decode(&w64_path),
            "Wave64 PCM differs from ffmpeg"
        );
    }
}

/// Convert a WAV to Wave64 with ffmpeg and demux it with oxmpeg.
#[test]
fn w64_from_ffmpeg_demuxes() {
    if !have_ffmpeg() {
        eprintln!("Skipping: ffmpeg not available");
        return;
    }
    let dir = TempDir::new("w64-ffmpeg");
    let wav_path = generate_wav(&dir, 48000, 2);
    let w64_path = dir.path("ffmpeg.w64");
    let status = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-i", &wav_path, "-c", "copy", &w64_path,
        ])
        .status()
        .expect("failed to run ffmpeg");
    assert!(status.success(), "ffmpeg could not write Wave64");

    let (_, pcm) = oxmpeg_demux(&w64_path);
    assert_eq!(
        pcm,
        ffmpeg_decode(&w64_path),
        "Wave64 PCM differs from ffmpeg"
    );
    let (_, wav_pcm) = oxmpeg_demux(&wav_path);
    assert_eq!(pcm, wav_pcm, "Wave64 PCM differs from the source WAV");
}

/// Mux RF64 (rf64=always) and verify FFmpeg can read it back to the same PCM.
#[test]
fn rf64_mux_readable_by_ffmpeg() {
    use oxmpeg_core::error::Error;
    use oxmpeg_format::context::OutputContext;
    use oxmpeg_format::demuxer::Stream;

    let dir = TempDir::new("rf64-mux");
    let wav_path = generate_wav(&dir, 44100, 2);
    let rf64_path = dir.path("out-rf64.wav");

    {
        let factory = find_demuxer_by_name("wav").unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(&wav_path).unwrap()));
        let mut input = factory.create().unwrap();
        let header = input.read_header(&mut io).unwrap();
        let params = header.streams[0].codec_params.clone();

        let mut output = OutputContext::create_with_options(
            &rf64_path,
            "wav",
            &[Stream::new(0, params)],
            &[("rf64".to_string(), "always".to_string())],
            &[],
        )
        .unwrap();
        loop {
            match input.read_packet(&mut io) {
                Ok(packet) => output.write_packet(&packet).unwrap(),
                Err(Error::Eof) => break,
                Err(e) => panic!("demux error: {e}"),
            }
        }
        output.finish().unwrap();
    }

    let bytes = std::fs::read(&rf64_path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");

    // oxmpeg reads it back to the same PCM as the source WAV.
    let (_, wav_pcm) = oxmpeg_demux(&wav_path);
    let (_, rf64_pcm) = oxmpeg_demux(&rf64_path);
    assert_eq!(wav_pcm, rf64_pcm);

    if have_ffmpeg() {
        // FFmpeg's RF64 muxer output must be byte-identical: same ds64
        // fields, same -1 data size, same PCM.
        let ff_path = dir.path("ffmpeg-rf64.wav");
        // +bitexact suppresses the LIST/INFO encoder tag so the files can
        // be compared byte for byte.
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-i",
                &wav_path,
                "-fflags",
                "+bitexact",
                "-rf64",
                "always",
                &ff_path,
            ])
            .status()
            .expect("failed to run ffmpeg");
        assert!(status.success(), "ffmpeg could not write RF64");
        let ours = std::fs::read(&rf64_path).unwrap();
        let theirs = std::fs::read(&ff_path).unwrap();
        assert_eq!(
            ours.len(),
            theirs.len(),
            "RF64 file size differs from ffmpeg"
        );
        if ours != theirs {
            let first = ours
                .iter()
                .zip(&theirs)
                .position(|(a, b)| a != b)
                .unwrap_or(ours.len());
            panic!(
                "RF64 output differs from ffmpeg at byte {first}: ours={:02x?} ffmpeg={:02x?}",
                &ours[first.saturating_sub(4)..(first + 8).min(ours.len())],
                &theirs[first.saturating_sub(4)..(first + 8).min(theirs.len())],
            );
        }

        assert_eq!(
            rf64_pcm,
            ffmpeg_decode(&rf64_path),
            "RF64 PCM differs from ffmpeg"
        );

        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=format_name",
                "-of",
                "csv=p=0",
                &rf64_path,
            ])
            .output()
            .expect("failed to run ffprobe");
        assert!(probe.status.success(), "ffprobe rejected the RF64 file");
        assert!(
            String::from_utf8_lossy(&probe.stdout).contains("wav"),
            "unexpected ffprobe format: {}",
            String::from_utf8_lossy(&probe.stdout)
        );
    }
}

/// RF64 auto mode writes a plain RIFF file (with a JUNK reservation) for
/// small files, and FFmpeg must still accept it.
#[test]
fn rf64_auto_small_stays_riff() {
    use oxmpeg_core::error::Error;
    use oxmpeg_format::context::OutputContext;
    use oxmpeg_format::demuxer::Stream;

    let dir = TempDir::new("rf64-auto");
    let wav_path = generate_wav(&dir, 44100, 2);
    let out_path = dir.path("out-auto.wav");

    {
        let factory = find_demuxer_by_name("wav").unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(&wav_path).unwrap()));
        let mut input = factory.create().unwrap();
        let header = input.read_header(&mut io).unwrap();
        let params = header.streams[0].codec_params.clone();

        assert!(find_muxer_by_name("wav").is_some());
        let mut output = OutputContext::create_with_options(
            &out_path,
            "wav",
            &[Stream::new(0, params)],
            &[("rf64".to_string(), "auto".to_string())],
            &[],
        )
        .unwrap();
        loop {
            match input.read_packet(&mut io) {
                Ok(packet) => output.write_packet(&packet).unwrap(),
                Err(Error::Eof) => break,
                Err(e) => panic!("demux error: {e}"),
            }
        }
        output.finish().unwrap();
    }

    let bytes = std::fs::read(&out_path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[36..40], b"JUNK");

    let (_, wav_pcm) = oxmpeg_demux(&wav_path);
    let (_, out_pcm) = oxmpeg_demux(&out_path);
    assert_eq!(wav_pcm, out_pcm);

    if have_ffmpeg() {
        assert_eq!(
            out_pcm,
            ffmpeg_decode(&out_path),
            "auto-mode PCM differs from ffmpeg"
        );
    }
}
