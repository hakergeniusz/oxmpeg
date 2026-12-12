//! HEVC conformance sweep: Oxmpeg framecrc vs the pinned reference FFmpeg.
//!
//! Port of the scratch Python harness (`hevc_sweep2.py`) used during HEVC
//! parity work. For every vector in the FATE HEVC sets it decodes with both
//! binaries, compares the per-frame CRC sequence and prints a PASS/FAIL line
//! per vector plus a summary.
//!
//! Both binaries are copied to a per-run directory before the sweep and their
//! MD5s are logged, so a concurrent rebuild of a shared target dir cannot swap
//! the decoder out from under the measurement.
//!
//! Usage: hevc-sweep [oxmpeg-framecrc] [file names to filter...]

use std::path::{Path, PathBuf};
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
    let out = child
        .wait_with_output()
        .map(|o| o.stdout)
        .unwrap_or_default();
    (String::from_utf8_lossy(&out).into_owned(), true)
}

/// MD5 of a file via the system `md5sum`; empty string when unavailable.
fn md5_of(path: &Path) -> String {
    Command::new("md5sum")
        .arg(path)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .next()
                .map(str::to_owned)
        })
        .unwrap_or_default()
}

/// Copy a binary into the per-run pin dir; returns the path to execute.
fn pin_binary(src: &Path, dir: &Path, label: &str) -> PathBuf {
    let dest = dir.join(format!("{label}-{}", std::process::id()));
    match std::fs::copy(src, &dest) {
        Ok(_) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755));
            }
            dest
        }
        Err(e) => {
            eprintln!("[pin] WARNING: cannot pin {label} {src:?}: {e}; using the source binary");
            src.to_path_buf()
        }
    }
}

/// Human-readable MD5, or "unavailable" when `md5sum` is missing.
fn shown(md5: &str) -> &str {
    if md5.is_empty() {
        "unavailable"
    } else {
        md5
    }
}

/// Log a pinned binary's path and MD5; returns the recorded MD5.
fn log_pinned(label: &str, src: &Path, pinned: &Path) -> String {
    let md5 = md5_of(pinned);
    println!(
        "[pin] {label}: {} md5={} (source: {})",
        pinned.display(),
        shown(&md5),
        src.display()
    );
    md5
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
    let ox_arg = args
        .first()
        .filter(|a| !EXTS.iter().any(|e| a.ends_with(&format!(".{e}"))))
        .cloned();
    let only: Vec<&String> = if ox_arg.is_some() {
        args[1..].iter().collect()
    } else {
        args.iter().collect()
    };
    let ox_src = PathBuf::from(ox_arg.unwrap_or_else(|| DEFAULT_OX.to_string()));
    let root = std::env::var("FATE_SUITE").unwrap_or_else(|_| DEFAULT_ROOT.to_string());
    let reference_src =
        PathBuf::from(std::env::var("REF_FFMPEG").unwrap_or_else(|_| DEFAULT_REF.to_string()));

    // Pin both binaries for this run: the target dir is shared with other
    // agents, which may rebuild it at any moment.
    let pin_dir = std::env::temp_dir().join(format!("hevc-sweep-pin-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&pin_dir);
    let ox = pin_binary(&ox_src, &pin_dir, "oxmpeg-framecrc");
    let ox_md5 = log_pinned("oxmpeg-framecrc", &ox_src, &ox);
    let reference = pin_binary(&reference_src, &pin_dir, "ffmpeg");
    let ref_md5 = log_pinned("ffmpeg", &reference_src, &reference);

    // Same vector list and order as the Python harness: both directories
    // sorted by their full path string (hevc-conformance sorts before hevc).
    let mut files: Vec<String> = Vec::new();
    for dir in ["hevc-conformance", "hevc"] {
        let d = Path::new(&root).join(dir);
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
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
            let name = Path::new(f)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            only.iter().any(|o| name == o.as_str())
        });
    }

    let total = files.len();
    let (mut ok, mut errors, mut fails) = (0usize, Vec::new(), Vec::new());
    for (i, f) in files.iter().enumerate() {
        let t0 = Instant::now();
        let name = Path::new(f)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(f)
            .to_string();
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
            println!(
                "[{}/{total}] FAIL {name} ({n}/{} frames differ, ox={} ref={} lines)",
                i + 1,
                fl.len(),
                wl.len(),
                fl.len()
            );
        }
    }
    println!();
    let pct = if total == 0 {
        0.0
    } else {
        100.0 * ok as f64 / total as f64
    };
    println!("{ok}/{total} bit-exact ({pct:.1}%)");
    println!("errors: {} {:?}", errors.len(), errors);
    println!("FAILS: {fails:?}");

    // End-of-run integrity check: the pinned copies must be byte-identical.
    let mut problems = Vec::new();
    for (label, pinned, expected) in [
        ("oxmpeg-framecrc", &ox, &ox_md5),
        ("ffmpeg", &reference, &ref_md5),
    ] {
        if expected.is_empty() {
            continue;
        }
        let now = md5_of(pinned);
        if now != *expected {
            problems.push(format!(
                "{label} changed mid-run: {} md5 {expected} -> {now}",
                pinned.display()
            ));
        }
    }
    if !problems.is_empty() {
        for problem in &problems {
            eprintln!("[pin] ERROR: {problem}");
        }
        std::process::exit(3);
    }
    println!();
    println!(
        "[pin] oxmpeg-framecrc: {} md5={}",
        ox.display(),
        shown(&ox_md5)
    );
    println!(
        "[pin] ffmpeg: {} md5={}",
        reference.display(),
        shown(&ref_md5)
    );
    let _ = std::fs::remove_dir_all(&pin_dir);
}
