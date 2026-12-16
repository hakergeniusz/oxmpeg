use oxmpeg_core::error::Result;

use crate::demuxer::{Demuxer, InputFormatDescriptor, ProbeData};
use crate::muxer::{Muxer, OutputFormatDescriptor};

/// Factory for creating demuxer instances. Implementations register via `inventory`.
pub trait DemuxerFactory: Send + Sync {
    fn descriptor(&self) -> &InputFormatDescriptor;

    /// Probe the data and return a score (0 = no match, PROBE_SCORE_MAX = definite match).
    fn probe(&self, data: &ProbeData<'_>) -> i32;

    /// Create a new demuxer instance.
    fn create(&self) -> Result<Box<dyn Demuxer>>;
}

inventory::collect!(&'static dyn DemuxerFactory);

/// Factory for creating muxer instances. Implementations register via `inventory`.
pub trait MuxerFactory: Send + Sync {
    fn descriptor(&self) -> &OutputFormatDescriptor;
    fn create(&self) -> Result<Box<dyn Muxer>>;
}

inventory::collect!(&'static dyn MuxerFactory);

/// FFmpeg's `av_match_ext()`: does `filename` end in one of the
/// comma-separated `extensions`?
fn match_extension(filename: &str, extensions: &str) -> bool {
    let Some(dot) = filename.rfind('.') else {
        return false;
    };
    let ext = &filename[dot + 1..];
    !ext.is_empty()
        && extensions
            .split(',')
            .any(|candidate| candidate.trim().eq_ignore_ascii_case(ext))
}

/// Probe a data source and find the best-matching demuxer.
/// When multiple demuxers return the same probe score, the one with the
/// highest priority wins (native implementations over wrappers).
/// Like `av_probe_input_format3()`, a filename extension only acts as a
/// fallback when no content probe recognizes the data.
pub fn probe(data: &ProbeData<'_>) -> Option<&'static dyn DemuxerFactory> {
    let mut best: Option<(&'static dyn DemuxerFactory, i32, i32)> = None;

    for factory in inventory::iter::<&'static dyn DemuxerFactory>() {
        let score = factory.probe(data);
        if score > 0 {
            let priority = factory.descriptor().priority;
            if let Some((_, best_score, best_priority)) = best {
                if score > best_score || (score == best_score && priority > best_priority) {
                    best = Some((*factory, score, priority));
                }
            } else {
                best = Some((*factory, score, priority));
            }
        }
    }

    if let Some((best, _, _)) = best {
        return Some(best);
    }

    // No content match: FFmpeg still gives a demuxer whose extension matches
    // the filename a fallback score (FFMAX(score, 1) for demuxers with a
    // read_probe), so the demuxer can decide whether the file is usable.
    inventory::iter::<&'static dyn DemuxerFactory>()
        .copied()
        .find(|factory| match_extension(data.filename, factory.descriptor().extensions))
}

/// Find a demuxer factory by name.
pub fn find_demuxer_by_name(name: &str) -> Option<&'static dyn DemuxerFactory> {
    inventory::iter::<&'static dyn DemuxerFactory>()
        .find(|f| f.descriptor().name == name)
        .copied()
}

/// Find a muxer factory by name.
pub fn find_muxer_by_name(name: &str) -> Option<&'static dyn MuxerFactory> {
    inventory::iter::<&'static dyn MuxerFactory>()
        .find(|f| f.descriptor().name == name)
        .copied()
}

/// Iterate over all registered demuxer factories.
pub fn demuxers() -> impl Iterator<Item = &'static dyn DemuxerFactory> {
    inventory::iter::<&'static dyn DemuxerFactory>().copied()
}

/// Iterate over all registered muxer factories.
pub fn muxers() -> impl Iterator<Item = &'static dyn MuxerFactory> {
    inventory::iter::<&'static dyn MuxerFactory>().copied()
}

/// Find the best muxer for a given file extension (e.g. "mp4", "wav").
pub fn guess_muxer_by_extension(ext: &str) -> Option<&'static dyn MuxerFactory> {
    let ext_lower = ext.to_ascii_lowercase();
    inventory::iter::<&'static dyn MuxerFactory>()
        .find(|f| {
            f.descriptor()
                .extensions
                .split(',')
                .any(|e| e.trim() == ext_lower)
        })
        .copied()
}

#[cfg(test)]
mod tests {
    use super::match_extension;

    #[test]
    fn extension_matching_is_case_insensitive_and_comma_separated() {
        assert!(match_extension("in.SRT", "srt"));
        assert!(match_extension("/tmp/a.b/in.vtt", "vtt,webvtt"));
        assert!(match_extension("in.ssa", "ass,ssa"));
        assert!(!match_extension("in.srt", "ass"));
        assert!(!match_extension("no_extension", "srt"));
        assert!(!match_extension("in.", "srt"));
    }
}
