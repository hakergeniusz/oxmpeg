//! Guards the external FFmpeg toolchain the interop assertions rely on.
//!
//! The FFmpeg-backed assertions skip when `ffmpeg`/`ffprobe` is missing,
//! which is how eight real failures stayed hidden before PR #7 (issue #40).
//! The CI Test job installs FFmpeg n9.1 and sets `OXMPEG_REQUIRE_FFMPEG`, so
//! in CI a missing tool or an older FFmpeg fails here instead of skipping.

mod common;

use std::ffi::OsStr;
use std::process::Command;

/// With `OXMPEG_REQUIRE_FFMPEG` set, both CLIs used by the suite must run,
/// and the FFmpeg must be new enough for the interop assertions. Locally
/// (variable unset) missing tools still skip, like the other FATE tests.
#[test]
fn interop_toolchain_is_usable() {
    for tool in ["ffmpeg", "ffprobe"] {
        let output = Command::new(tool).arg("-version").output();
        let usable = output.as_ref().is_ok_and(|out| out.status.success());
        assert!(
            usable || !common::ffmpeg_required(),
            "{tool} is not runnable, but {} is set (the CI Test job installs \
             FFmpeg n9.1, see issue #40): {output:?}",
            common::REQUIRE_FFMPEG_ENV,
        );
    }
    // Enforces the minimum FFmpeg version when ffmpeg runs.
    common::require_interop_ffmpeg("ffmpeg");
}

#[test]
fn require_ffmpeg_env_is_opt_in() {
    assert!(!common::env_requires_ffmpeg(None));
    assert!(!common::env_requires_ffmpeg(Some(OsStr::new(""))));
    assert!(common::env_requires_ffmpeg(Some(OsStr::new("1"))));
    assert!(common::env_requires_ffmpeg(Some(OsStr::new("true"))));
}
