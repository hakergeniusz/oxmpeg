use bitflags::bitflags;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::disposition::Disposition;
use oxmpeg_core::error::Result;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};

use crate::io::BufferedIo;

bitflags! {
    /// Input format flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct InputFormatFlags: u32 {
        const NOFILE       = 1 << 0;
        const NEEDNUMBER   = 1 << 1;
        const NOBINSEARCH  = 1 << 3;
        const NOGENSEARCH  = 1 << 4;
        const NOBYTESEEK   = 1 << 5;
        const SEEK_TO_PTS  = 1 << 26;
    }
}

bitflags! {
    /// Seek flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SeekFlags: u32 {
        const BACKWARD = 1;
        const BYTE     = 2;
        const ANY      = 4;
        const FRAME    = 8;
    }
}

/// Discard level for stream packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum Discard {
    None = -16,
    Default = 0,
    NonRef = 8,
    Bidir = 16,
    NonIntra = 24,
    NonKey = 32,
    All = 48,
}

/// Data used for format probing.
#[derive(Debug)]
pub struct ProbeData<'a> {
    pub filename: &'a str,
    pub buf: &'a [u8],
}

/// Probe score thresholds.
pub const PROBE_SCORE_EXTENSION: i32 = 50;
pub const PROBE_SCORE_MAX: i32 = 100;

/// A stream within a demuxed file.
#[derive(Debug, Clone)]
pub struct Stream {
    pub index: usize,
    pub codec_params: CodecParameters,
    pub time_base: Rational,
    pub duration: i64,
    pub nb_frames: i64,
    pub metadata: Metadata,
    pub discard: Discard,
    /// Sample aspect ratio (FFmpeg's `AVStream::sample_aspect_ratio`).
    /// `0/1` means unknown, matching FFmpeg's default.
    pub sample_aspect_ratio: Rational,
    /// Stream disposition flags (FFmpeg's `AVStream::disposition`), e.g.
    /// [`Disposition::ATTACHED_PIC`] for cover art.
    pub disposition: Disposition,
}

impl Stream {
    pub fn new(index: usize, codec_params: CodecParameters) -> Self {
        Self {
            index,
            codec_params,
            time_base: Rational::new(0, 1),
            duration: 0,
            nb_frames: 0,
            metadata: Metadata::new(),
            discard: Discard::Default,
            sample_aspect_ratio: Rational::new(0, 1),
            disposition: Disposition::empty(),
        }
    }

    /// Whether this stream carries cover art: a still picture attached to
    /// the file rather than timed video (FFmpeg's attached-picture check).
    pub fn is_attached_pic(&self) -> bool {
        self.disposition.contains(Disposition::ATTACHED_PIC)
    }
}

/// A chapter entry, mirroring FFmpeg's `AVChapter`.
///
/// Chapters describe named time ranges of the presentation. `start` and `end`
/// are expressed in `time_base` units; `end` may be [`oxmpeg_core::timestamp::NOPTS_VALUE`]
/// when the container does not store an end time.
#[derive(Debug, Clone)]
pub struct Chapter {
    /// Unique ID used to identify the chapter (FFmpeg's `AVChapter::id`).
    pub id: i64,
    /// Time base in which `start`/`end` are specified.
    pub time_base: Rational,
    /// Chapter start time in `time_base` units.
    pub start: i64,
    /// Chapter end time in `time_base` units, or `NOPTS_VALUE`.
    pub end: i64,
    /// Chapter metadata, e.g. the `title` key.
    pub metadata: Metadata,
}

impl Chapter {
    pub fn new(id: i64, time_base: Rational, start: i64, end: i64) -> Self {
        Self {
            id,
            time_base,
            start,
            end,
            metadata: Metadata::new(),
        }
    }

    /// The chapter title stored under the `title` metadata key.
    pub fn title(&self) -> Option<&str> {
        self.metadata.get("title")
    }

    /// Set the chapter title metadata.
    pub fn set_title(&mut self, title: impl Into<String>) {
        self.metadata.set("title", title);
    }
}

/// Fill in missing chapter end times, mirroring FFmpeg's
/// `compute_chapters_end()` (libavformat/demux.c), which
/// `avformat_find_stream_info()` runs after the demuxer's `read_header()`.
///
/// Chapters keep their container order; a copy sorted by start time (ties
/// broken by id) is only used to find each chapter's successor, exactly like
/// FFmpeg's `timetable` array. A chapter with no stored end gets the next
/// chapter's start; the last one gets `duration` when it is known.
///
/// `duration` and `start_time` are in AV_TIME_BASE units (1/1_000_000 s),
/// like [`InputContext::duration`](crate::context::InputContext). FFmpeg
/// clamps an unknown last end to the start time; here it stays
/// [`NOPTS_VALUE`](oxmpeg_core::timestamp::NOPTS_VALUE) so callers can tell
/// "no end" from a zero-length chapter.
pub fn compute_chapters_end(chapters: &mut [Chapter], duration: i64, start_time: i64) {
    if chapters.is_empty() {
        return;
    }
    let nopts = oxmpeg_core::timestamp::NOPTS_VALUE;
    let max_time = if duration > 0 && start_time < i64::MAX - duration {
        duration + if start_time == nopts { 0 } else { start_time }
    } else {
        0
    };

    let mut timetable: Vec<usize> = (0..chapters.len()).collect();
    timetable.sort_by(|&a, &b| {
        compare_ts(
            chapters[a].start,
            chapters[a].time_base,
            chapters[b].start,
            chapters[b].time_base,
        )
        .then(chapters[a].id.cmp(&chapters[b].id))
    });

    for (pos, &idx) in timetable.iter().enumerate() {
        if chapters[idx].end != nopts {
            continue;
        }
        let time_base = chapters[idx].time_base;
        let start = chapters[idx].start;
        let mut end = if max_time > 0 {
            rescale_q(max_time, Rational::new(1, 1_000_000), time_base)
        } else {
            i64::MAX
        };
        if let Some(&next) = timetable.get(pos + 1) {
            let next_start = rescale_q(chapters[next].start, chapters[next].time_base, time_base);
            if next_start > start && next_start < end {
                end = next_start;
            }
        }
        chapters[idx].end = if end == i64::MAX || end < start {
            nopts
        } else {
            end
        };
    }
}

/// Compare two timestamps expressed in different time bases, like FFmpeg's
/// `av_compare_ts()`. Exact: the products are formed in 128 bits.
fn compare_ts(a: i64, a_tb: Rational, b: i64, b_tb: Rational) -> std::cmp::Ordering {
    if a_tb.den <= 0 || b_tb.den <= 0 || a_tb.num <= 0 || b_tb.num <= 0 {
        return a.cmp(&b);
    }
    let lhs = a as i128 * a_tb.num as i128 * b_tb.den as i128;
    let rhs = b as i128 * b_tb.num as i128 * a_tb.den as i128;
    lhs.cmp(&rhs)
}

/// A program within a container, mirroring the identifying fields of
/// FFmpeg's `AVProgram`.
///
/// Programs group the elementary streams that belong together. MPEG-TS
/// declares them in the PAT (program number -> PMT PID) and PMT (PCR PID and
/// the elementary PIDs of the program).
#[derive(Debug, Clone, Default)]
pub struct Program {
    /// Program ID (FFmpeg's `AVProgram::id`, the PAT program number).
    pub id: u32,
    /// Program number (FFmpeg's `AVProgram::program_num`).
    pub program_num: u32,
    /// PID carrying the program's PMT.
    pub pmt_pid: u16,
    /// PID carrying the program's PCR.
    pub pcr_pid: u16,
    /// Indices into [`DemuxerHeader::streams`] that belong to this program.
    pub stream_indices: Vec<usize>,
    /// Program metadata.
    pub metadata: Metadata,
}

/// One event announced by a container's electronic program guide (EPG), for
/// example a DVB EIT event describing a broadcast episode of a service.
///
/// Times are reported in seconds: `start_time` as Unix epoch seconds and
/// `duration` as a length in seconds. Containers that cannot express a field
/// leave it `None` (or zero for `duration`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgramEvent {
    /// Service (program) the event airs on.
    pub service_id: u16,
    /// Event id, unique per service.
    pub event_id: u16,
    /// Start time in Unix epoch seconds, `None` when the container left it
    /// undefined.
    pub start_time: Option<i64>,
    /// Duration in seconds, `0` when undefined.
    pub duration: i64,
    /// Running status as signalled by the container (DVB: 0 undefined,
    /// 1 not running, 2 starts in a few seconds, 3 pausing, 4 running).
    pub running_status: u8,
    /// Short event title (DVB short event descriptor, name field).
    pub title: Option<String>,
    /// Short event description (DVB short event descriptor, text field).
    pub description: Option<String>,
    /// Extended event description (DVB extended event descriptor).
    pub extended_description: Option<String>,
    /// Primary content genre, packed as `(level1 << 4) | level2` from the
    /// first entry of the DVB content descriptor.
    pub content_genre: Option<u8>,
}

/// Result of reading a demuxer header.
pub struct DemuxerHeader {
    pub streams: Vec<Stream>,
    pub metadata: Metadata,
    pub duration: i64,
    pub start_time: i64,
    /// Chapters declared by the container, in container order.
    pub chapters: Vec<Chapter>,
    /// Programs declared by the container, in declaration order.
    pub programs: Vec<Program>,
}

/// Demuxer trait — the main abstraction for all demuxers.
pub trait Demuxer: Send {
    /// Set the URL the input was opened from before [`Self::read_header`].
    ///
    /// Demuxers that follow references to other resources (HLS playlists and
    /// segments, concat lists) resolve relative paths against it. FFmpeg keeps
    /// the same information in `AVFormatContext::url`. The default ignores it,
    /// for demuxers whose input is a single self-contained stream.
    fn set_input_url(&mut self, _url: &str) {}

    /// Read the file header, returning streams and metadata.
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader>;

    /// Read the next packet from the file.
    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet>;

    /// Current stream parameters, which may be updated during packet reading
    /// (for example ASF payload extension 0x54 updates sample aspect ratio).
    /// Returns `None` when the demuxer does not expose post-header updates.
    fn updated_streams(&self) -> Option<&[Stream]> {
        None
    }

    /// Seek to a timestamp.
    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()>;

    /// Whether this demuxer implements byte-based seeking
    /// (`SeekFlags::BYTE` with a byte offset as the timestamp).
    ///
    /// Mirrors the capability encoded by FFmpeg's `AVFMT_NO_BYTE_SEEK` format
    /// flag: the default is "no", and demuxers that can seek to a byte offset
    /// override it. Players use it to decide whether relative seeks may work
    /// on byte positions (ffplay's `seek_by_bytes` auto-detection).
    fn supports_byte_seek(&self) -> bool {
        false
    }

    /// EPG events announced by the container, in the order they were seen.
    ///
    /// The list is live: demuxers that parse EPG tables while reading packets
    /// (MPEG-TS from EIT sections on PID 0x12) append to it, so callers see
    /// later events after further [`read_packet`](Demuxer::read_packet) calls.
    /// Containers without an EPG return an empty slice.
    fn program_events(&self) -> &[ProgramEvent] {
        &[]
    }

    /// Finish and free demuxer-private state (FFmpeg's `read_close`).
    ///
    /// FFmpeg calls `read_close` exactly once when an input is closed
    /// (`avformat_close_input()`). [`InputContext`](crate::context::InputContext)
    /// mirrors that: it calls this from
    /// [`InputContext::close`](crate::context::InputContext::close) and, if
    /// that did not run, from its `Drop`, before the I/O context is closed.
    ///
    /// Implementations release parser buffers, PID/section filters or
    /// partially assembled packets. The call must be idempotent: a second
    /// call on an already closed demuxer is a no-op. The default does
    /// nothing, for demuxers whose private state is fully owned (and
    /// released) by Rust's `Drop`.
    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }

    /// Set a demuxer-private option, mirroring FFmpeg's `av_opt_set()` on the
    /// demuxer's private context (its AVOption table). The rawvideo demuxer,
    /// for example, takes `pixel_format`, `video_size` and `framerate`
    /// because a headerless stream carries none of them.
    ///
    /// Additive default: a no-op, so every existing demuxer compiles
    /// unchanged. Demuxers that expose options override this and apply the
    /// value before [`Demuxer::read_header`] runs.
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        let _ = (key, value);
        Ok(())
    }
}

/// Descriptor for an input format.
#[derive(Debug, Clone)]
pub struct InputFormatDescriptor {
    pub name: &'static str,
    pub long_name: &'static str,
    pub extensions: &'static str,
    pub mime_types: &'static str,
    pub flags: InputFormatFlags,
    /// Priority for probe tie-breaking. Higher priority wins when multiple
    /// demuxers return the same probe score. Native implementations use 100,
    /// wrapper/adapter implementations use 50.
    pub priority: i32,
}

#[cfg(test)]
mod chapter_end_tests {
    use super::*;
    use oxmpeg_core::timestamp::NOPTS_VALUE;

    fn chapter(id: i64, start_ms: i64, end_ms: i64) -> Chapter {
        Chapter::new(id, Rational::new(1, 1000), start_ms, end_ms)
    }

    #[test]
    fn fills_ends_from_the_next_start_and_the_duration() {
        let mut chapters = vec![chapter(1, 0, NOPTS_VALUE), chapter(2, 1200, NOPTS_VALUE)];
        compute_chapters_end(&mut chapters, 3_000_000, 0);
        assert_eq!(chapters[0].end, 1200);
        // Last end comes from the 3 s duration rescaled to 1/1000.
        assert_eq!(chapters[1].end, 3000);
    }

    #[test]
    fn keeps_container_order_but_uses_start_order_for_ends() {
        let mut chapters = vec![
            chapter(2, 2000, NOPTS_VALUE),
            chapter(1, 1000, NOPTS_VALUE),
            chapter(3, 3000, NOPTS_VALUE),
        ];
        compute_chapters_end(&mut chapters, 0, 0);
        // Order is untouched (ids 2, 1, 3) ...
        assert_eq!(
            chapters.iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![2, 1, 3]
        );
        // ... while each end is the next start in start order.
        assert_eq!(chapters[0].end, 3000); // chapter at 2 s -> 3 s
        assert_eq!(chapters[1].end, 2000); // chapter at 1 s -> 2 s
        // The last one has no duration to fall back on.
        assert_eq!(chapters[2].end, NOPTS_VALUE);
    }

    #[test]
    fn keeps_stored_ends_and_leaves_equal_starts_unknown() {
        let mut chapters = vec![
            chapter(1, 1000, 1500),
            chapter(2, 1000, NOPTS_VALUE),
            chapter(3, 500, NOPTS_VALUE),
        ];
        compute_chapters_end(&mut chapters, 0, 0);
        assert_eq!(chapters[0].end, 1500, "stored end is kept");
        assert_eq!(chapters[2].end, 1000, "end is the next start");
        // The next chapter starts at the same time: no forward end to use.
        assert_eq!(chapters[1].end, NOPTS_VALUE);
    }

    #[test]
    fn empty_list_is_a_no_op() {
        let mut chapters: Vec<Chapter> = Vec::new();
        compute_chapters_end(&mut chapters, 1_000_000, 0);
        assert!(chapters.is_empty());
    }
}
