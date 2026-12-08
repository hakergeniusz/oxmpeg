//! HEVC conformance sweep: Oxmpeg framecrc vs the pinned reference FFmpeg.
//!
//! Port of the scratch Python harness (`hevc_sweep2.py`) used during HEVC
//! parity work. For every vector in the FATE HEVC sets it decodes with both
//! binaries, compares the per-frame CRC sequence and prints a PASS/FAIL line
//! per vector plus a summary.
//!
//! Usage: hevc-sweep [oxmpeg-framecrc] [file names to filter...]

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DEFAULT_OX: &str =
    "/mnt/remote-cache/rust-build-cache/wedeo/target-live/release/oxmpeg-framecrc";
const DEFAULT_REF: &str = "/var/cache/zstd5/ffmpeg-src-w61/ffmpeg_g";
const DEFAULT_ROOT: &str = "/var/cache/zstd5/wedeo-ref/fate-suite";
const EXTS: [&str; 7] = ["bit", "bin", "h265", "hevc", "mp4", "mov", "mkv"];
const TIMEOUT: Duration = Duration::from_secs(180);

/// Run a command, returning (stdout, completed). Kills it after TIMEOUT.
fn run(cmd: &mut Command) -> (String, bool) {
    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::null()).spawn() {
        Ok(c) => c,
        Err(_) => return (String::new(), false),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() < TIMEOUT => std::thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return (String::new(), false);
            }
            Err(_) => return (String::new(), false),
        }
    }
    let out = child.wait_with_output().map(|o| o.stdout).unwrap_or_default();
    (String::from_utf8_lossy(&out).into_owned(), true)
}

/// CRC field of every framecrc data line (skips comments and short lines).
fn crc_lines(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            (parts.len() >= 6).then(|| parts[5].trim().to_string())
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ox = args
        .first()
        .filter(|a| !EXTS.iter().any(|e| a.ends_with(&format!(".{e}"))))
        .cloned()
        .unwrap_or_else(|| DEFAULT_OX.to_string());
    let only: Vec<&String> = if args.first() == Some(&ox) && !args.is_empty() {
        args[1..].iter().collect()
    } else {
        args.iter().collect()
    };
    let root = std::env::var("FATE_SUITE").unwrap_or_else(|_| DEFAULT_ROOT.to_string());
    let reference = std::env::var("REF_FFMPEG").unwrap_or_else(|_| DEFAULT_REF.to_string());

    // Same vector list and order as the Python harness: both directories
    // sorted by their full path string (hevc-conformance sorts before hevc).
    let mut files: Vec<String> = Vec::new();
    for dir in ["hevc-conformance", "hevc"] {
        let d = Path::new(&root).join(dir);
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
            if EXTS.contains(&ext) {
                files.push(p.to_string_lossy().into_owned());
            }
        }
    }
    files.sort();
    if !only.is_empty() {
        files.retain(|f| {
            let name = Path::new(f).file_name().and_then(|n| n.to_str()).unwrap_or("");
            only.iter().any(|o| name == o.as_str())
        });
    }

    let total = files.len();
    let (mut ok, mut errors, mut fails) = (0usize, Vec::new(), Vec::new());
    for (i, f) in files.iter().enumerate() {
        let t0 = Instant::now();
        let name = Path::new(f).file_name().and_then(|n| n.to_str()).unwrap_or(f).to_string();
        let (wl, _) = run(Command::new(&ox).arg(f));
        // Input options (before -i): -reinit_filter 0 keeps streams that change
        // resolution or bit depth mid-sequence comparable (filter reinit
        // ENOMEM truncates output otherwise); -noautorotate neutralizes the
        // Display Matrix so rotated mov/mp4 vectors compare in coded orientation.
        // -an is an output option: the pinned reference build has no audio
        // encoders, so an audio track aborts the whole output before video.
        let (fl, _) = run(Command::new(&reference)
            .args([
                "-bitexact",
                "-v",
                "error",
                "-reinit_filter",
                "0",
                "-noautorotate",
                "-i",
            ])
            .arg(f)
            .args(["-an", "-f", "framecrc", "-"]));
        let wl = crc_lines(&wl);
        let fl = crc_lines(&fl);
        let dt = t0.elapsed().as_secs_f32();
        if !wl.is_empty() && !fl.is_empty() && wl == fl {
            ok += 1;
            println!("[{}/{total}] PASS {name} ({dt:.1}s)", i + 1);
        } else if fl.is_empty() {
            errors.push(name.clone());
            println!("[{}/{total}] REFFAIL {name}", i + 1);
        } else {
            let n = wl.iter().zip(&fl).filter(|(a, b)| a != b).count();
            fails.push(name.clone());
            println!("[{}/{total}] FAIL {name} ({n}/{} frames differ, ox={} ref={} lines)", i + 1, fl.len(), wl.len(), fl.len());
        }
    }
    println!();
    let pct = if total == 0 { 0.0 } else { 100.0 * ok as f64 / total as f64 };
    println!("{ok}/{total} bit-exact ({pct:.1}%)");
    println!("errors: {} {:?}", errors.len(), errors);
    println!("FAILS: {fails:?}");
}
