use std::io::{Read, Seek, SeekFrom};

use symphonia::core::io::MediaSource;
use oxmpeg_format::io::IoContext;

/// Wraps a oxmpeg `Box<dyn IoContext>` as a symphonia `MediaSource`.
///
/// This is the I/O bridge that allows symphonia's FormatReader to read
/// from oxmpeg's I/O layer.
pub struct OxmpegMediaSource {
    inner: Box<dyn IoContext>,
    /// Cached file size (symphonia's `byte_len()` takes `&self`).
    cached_size: Option<u64>,
    seekable: bool,
}

impl OxmpegMediaSource {
    pub fn new(mut inner: Box<dyn IoContext>) -> Self {
        let cached_size = inner.size().ok();
        let seekable = inner.is_seekable();
        Self {
            inner,
            cached_size,
            seekable,
        }
    }
}

impl Read for OxmpegMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner
            .read(buf)
            .map_err(|e| std::io::Error::other(e.to_string()))
    }
}

impl Seek for OxmpegMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner
            .seek(pos)
            .map_err(|e| std::io::Error::other(e.to_string()))
    }
}

impl MediaSource for OxmpegMediaSource {
    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn byte_len(&self) -> Option<u64> {
        self.cached_size
    }
}
