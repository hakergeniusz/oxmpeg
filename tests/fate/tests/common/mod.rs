//! Helpers shared by the FATE format test binaries.

// Every FATE test binary compiles this module but only uses a subset of the
// helpers, so unused ones here are expected and not a code smell.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// Oldest FFmpeg release the FFmpeg interop assertions are calibrated
/// against: the CI Test job installs n9.1 (`.github/workflows/ci.yml`).
const MIN_INTEROP_FFMPEG: (u32, u32) = (9, 1);

/// Environment variable that turns a missing FFmpeg into a test failure.
///
/// The CI Test job sets it because the interop assertions skip when
/// `ffmpeg`/`ffprobe` is absent - the failure mode that hid eight real
/// failures before PR #7 (issue #40).
pub const REQUIRE_FFMPEG_ENV: &str = "OXMPEG_REQUIRE_FFMPEG";

/// Whether a missing FFmpeg must fail instead of skipping.
pub fn ffmpeg_required() -> bool {
    env_requires_ffmpeg(std::env::var_os(REQUIRE_FFMPEG_ENV).as_deref())
}

/// Non-empty values count as set, so `OXMPEG_REQUIRE_FFMPEG=` is opt-out.
pub fn env_requires_ffmpeg(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty())
}

/// Check that `bin` is an FFmpeg CLI new enough for the interop assertions.
///
/// Returns `false` when the binary cannot be run at all, so local runs
/// without FFmpeg keep skipping; with [`REQUIRE_FFMPEG_ENV`] set (CI) a
/// missing binary panics instead. Panics when it runs but reports an FFmpeg older than
/// [`MIN_INTEROP_FFMPEG`]: the assertions encode FFmpeg 9.1's behaviour, and
/// older releases fail them in misleading ways (issue #40) - 8.0.1 writes no
/// padding edit list and ignores the one Oxmpeg writes (45056 instead of 44100
/// decoded samples for one second of AAC), omits elementary streams from
/// `ffprobe -show_programs`, its native Vorbis encoder decodes at ~12 dB SNR
/// instead of ~138, and its HEVC decoder reconstructs some pictures
/// differently.
pub fn require_interop_ffmpeg(bin: &str) -> bool {
    let Ok(output) = Command::new(bin).arg("-version").output() else {
        assert!(
            !ffmpeg_required(),
            "FFmpeg binary '{bin}' could not be run, but env var {} is set: the CI Test job installs \
             FFmpeg n9.1, so the interop assertions must never skip (issue \
             #40). Install FFmpeg or unset the variable.",
            REQUIRE_FFMPEG_ENV,
        );
        return false;
    };
    if let Some(version) = parse_ffmpeg_version(&output.stdout) {
        assert!(
            version >= MIN_INTEROP_FFMPEG,
            "FFmpeg {}.{} is too old for these interop assertions, which are \
             calibrated against FFmpeg {}.{} (the CI Test job installs n9.1, see issue \
             #40). Install a matching FFmpeg or put one first on PATH.",
            version.0,
            version.1,
            MIN_INTEROP_FFMPEG.0,
            MIN_INTEROP_FFMPEG.1,
        );
    }
    true
}

/// `(major, minor)` from the `ffmpeg version <x>` line, when recognizable.
///
/// Handles `n9.1-36-g...` (static builds), `n8.0.1-3ubuntu2` (distro
/// packages) and the `7:8.0.1` epoch prefix; git snapshots and forks that do
/// not use a numeric release are reported as unknown.
fn parse_ffmpeg_version(stdout: &[u8]) -> Option<(u32, u32)> {
    let text = String::from_utf8_lossy(stdout);
    let token = text.split_whitespace().nth(2)?;
    let token = token.rsplit(':').next()?;
    let token = token.strip_prefix('n').unwrap_or(token);
    let mut parts = token.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// A unique temporary directory owned by a single test, removed on drop.
///
/// Tests run concurrently and `TMPDIR` may be a shared mount used by several
/// agents at once, so each test gets its own directory instead of writing
/// fixed file names straight into `std::env::temp_dir()`.
pub struct TempDir(PathBuf);

impl TempDir {
    /// Create the directory for `test_name` under `TMPDIR`.
    pub fn new(test_name: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-fate-{test_name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self(dir)
    }

    /// Path of `name` inside the directory.
    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
