//! Headless smoke test: the player pipeline demuxes, decodes and draws
//! subtitles from a small Matroska file without opening a window or an audio
//! device.

use std::path::Path;
use std::process::Command;

#[test]
fn player_processes_mkv_with_subtitles_headless() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/subtitles.mkv");
    assert!(fixture.exists(), "missing fixture {}", fixture.display());

    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-play"))
        .arg(&fixture)
        .arg("--sub-test")
        .output()
        .expect("spawn oxmpeg-play");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "oxmpeg-play --sub-test failed: {}\nstdout: {}\nstderr: {stderr}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
    );
    assert!(
        stderr.contains("sub-test: cues="),
        "missing sub-test summary in stderr: {stderr}"
    );
}
