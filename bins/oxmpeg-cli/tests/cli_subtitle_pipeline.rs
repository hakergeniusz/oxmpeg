//! Targeted test: CLI subtitle pipeline with `-map 0:s` selecting the first
//! subtitle stream from a text subtitle file (SRT) and remuxing into Matroska.
//!
//! Verifies that `-map 0:s` works end-to-end with a text subtitle input and a
//! container format that supports text subtitles (Matroska).

use std::process::Command;

const SRT_CONTENT: &str =
    "1\n00:00:01,000 --> 00:00:04,000\nHello world\n\n\
     2\n00:00:05,000 --> 00:00:08,000\nSecond cue\n";

#[test]
fn map_0s_to_matroska_with_copy_codec_succeeds() {
    let dir = std::env::temp_dir().join(format!(
        "oxmpeg-cli-sub-pipeline-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let input = dir.join("in.srt");
    std::fs::write(&input, SRT_CONTENT).unwrap();

    let output = dir.join("out.mkv");

    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-y",
            "-i",
            input.to_str().unwrap(),
            "-map",
            "0:s",
            "-c:s",
            "copy",
            "-f",
            "matroska",
        ])
        .arg(output.to_str().unwrap())
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert!(
        output.exists(),
        "Output file was not created: {}",
        output.display()
    );

    std::fs::remove_dir_all(&dir).unwrap();
}