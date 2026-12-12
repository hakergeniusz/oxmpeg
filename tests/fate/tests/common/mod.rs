//! Helpers shared by the FATE format test binaries.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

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
