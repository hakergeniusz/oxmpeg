//! End-to-end AC-3 / E-AC-3 demuxing from ffmpeg-muxed MPEG-TS.
//!
//! Each case generates a short audio TS with the system ffmpeg, demuxes it
//! with the oxmpeg MPEG-TS demuxer, and cross-checks the reported codec
//! against ffprobe. Tests skip cleanly when ffmpeg or ffprobe is unavailable.
//!
//! The `system_b` cases are the interesting ones: DVB signalling puts the
//! audio on a private-data stream (0x06) whose codec is only named by the
//! AC-3 (0x6a) / enhanced AC-3 (0x7a) descriptor.

use std::path::{Path, PathBuf};
use std::process::Command;

// Link the demuxer registration into this test binary.
use oxmpeg_format_mpegts_demux as _;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_format::context::InputContext;

fn fixture_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oxmpeg-ts-ac3-{}-{name}", std::process::id()))
}

/// Whether `program -version` runs successfully.
fn have(program: &str, flag: &str) -> bool {
    Command::new(program)
        .args(["-hide_banner", flag])
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

/// Mux one second of a sine tone with `encoder` into a TS. `extra` carries
/// muxer options such as `-mpegts_flags +system_b`.
fn generate(name: &str, encoder: &str, extra: &[&str]) -> Option<PathBuf> {
    let dir = fixture_dir(name);
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("tone.ts");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:a",
            encoder,
            "-b:a",
            "192k",
        ])
        .args(extra)
        .args(["-f", "mpegts"])
        .arg(&path)
        .status()
        .ok()?;
    status.success().then_some(path)
}

/// The codec name ffprobe reports for the first audio stream.
fn ffprobe_codec(path: &Path) -> Option<String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The codec the oxmpeg demuxer maps the first stream to.
fn oxmpeg_codec(path: &Path) -> (CodecId, MediaType) {
    let ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(ctx.nb_streams(), 1, "one audio stream expected");
    let params = &ctx.stream(0).unwrap().codec_params;
    (params.codec_id, params.media_type)
}

/// Demux the fixture and assert both oxmpeg and ffprobe agree on `codec`.
fn check(name: &str, encoder: &str, extra: &[&str], codec: CodecId, codec_name: &str) {
    if !have("ffmpeg", "-version") || !have("ffprobe", "-version") {
        return;
    }
    let Some(path) = generate(name, encoder, extra) else {
        return;
    };
    assert_eq!(
        oxmpeg_codec(&path),
        (codec, MediaType::Audio),
        "{name}: wrong codec from the PMT"
    );
    assert_eq!(
        ffprobe_codec(&path).as_deref(),
        Some(codec_name),
        "{name}: ffprobe disagrees"
    );
    let _ = std::fs::remove_dir_all(fixture_dir(name));
}

#[test]
fn ffmpeg_muxed_ac3_is_ac3() {
    // ATSC signalling: stream_type 0x81 (plus an AC-3 registration descriptor).
    check("ac3", "ac3", &[], CodecId::Ac3, "ac3");
}

#[test]
fn ffmpeg_muxed_eac3_is_eac3() {
    // ATSC signalling: stream_type 0x87.
    check("eac3", "eac3", &[], CodecId::Eac3, "eac3");
}

#[test]
fn ffmpeg_muxed_ac3_system_b_uses_ac3_descriptor() {
    // DVB signalling: stream_type 0x06 + AC-3 descriptor (0x6a).
    check(
        "ac3-system-b",
        "ac3",
        &["-mpegts_flags", "+system_b"],
        CodecId::Ac3,
        "ac3",
    );
}

#[test]
fn ffmpeg_muxed_eac3_system_b_uses_eac3_descriptor() {
    // DVB signalling: stream_type 0x06 + enhanced AC-3 descriptor (0x7a).
    check(
        "eac3-system-b",
        "eac3",
        &["-mpegts_flags", "+system_b"],
        CodecId::Eac3,
        "eac3",
    );
}
