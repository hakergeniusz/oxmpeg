#![forbid(unsafe_code)]
//! Concat demuxer for oxmpeg: reads an `ffconcat` playlist and plays its
//! files back to back as one virtual input.
//!
//! Translated from FFmpeg's libavformat/concatdec.c. The script syntax is
//! `file 'name'` entries with optional `duration`, `inpoint` and `outpoint`
//! directives, `#` comments and an optional `ffconcat version 1.0` header.
//!
//! ```text
//! ffconcat version 1.0
//! file 'part1.wav'
//! file 'part2.wav'
//! ```
//!
//! The demuxer exposes the first file's streams; when a file ends (or a
//! packet reaches its `outpoint`) the next one is opened and its timestamps
//! are shifted by the accumulated duration. Relative file names are resolved
//! against the playlist's directory, like FFmpeg's `ff_make_absolute_url()`.
//!
//! The demuxer registers through `inventory`, so a binary must link this
//! crate to see the `concat` format.

mod demux;
mod script;

pub use demux::ConcatDemuxer;
pub use script::{ConcatFileSpec, parse_script, parse_time};

use oxmpeg_core::error::Result;
use oxmpeg_format::demuxer::{
    Demuxer, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
};
use oxmpeg_format::registry::DemuxerFactory;

/// The `ffconcat version 1.0` signature that lets the playlist be probed.
const FFCONCAT_MAGIC: &[u8] = b"ffconcat version 1.0";

/// Factory registering the concat demuxer.
pub struct ConcatDemuxerFactory;

impl DemuxerFactory for ConcatDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "concat",
            long_name: "Virtual concatenation script",
            extensions: "",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    /// `concat_probe()`: only playlists starting with the version header are
    /// recognized automatically; anything else needs an explicit `-f concat`.
    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if data.buf.starts_with(FFCONCAT_MAGIC) {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(ConcatDemuxer::new()))
    }
}

inventory::submit!(&ConcatDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_accepts_the_version_header_only() {
        let factory = ConcatDemuxerFactory;
        let probe = |buf: &[u8]| {
            factory.probe(&ProbeData {
                filename: "list.txt",
                buf,
            })
        };
        assert_eq!(
            probe(b"ffconcat version 1.0\nfile 'a.wav'\n"),
            PROBE_SCORE_MAX
        );
        assert_eq!(probe(b"file 'a.wav'\n"), 0);
        assert_eq!(probe(b"ffconcat"), 0);
    }
}
