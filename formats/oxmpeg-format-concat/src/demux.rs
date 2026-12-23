//! Concat demuxer: plays the files of an `ffconcat` playlist back to back.
//!
//! Translated from libavformat/concatdec.c. The script is parsed by
//! [`crate::script`]; this module opens the files in order, exposes the first
//! file's streams and switches to the next file on EOF (or when a packet
//! reaches the file's `outpoint`), shifting timestamps so the result looks
//! like one continuous stream.

use std::cell::Cell;
use std::path::Path;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{compare_ts, rescale_q};
use oxmpeg_core::timestamp::{NOPTS_VALUE, TIME_BASE_Q};
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader, SeekFlags, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::protocol::find_protocol_name;
use tracing::{debug, warn};

use crate::script::{ConcatFileSpec, parse_script};

/// How deeply concat playlists may include one another before the open is
/// rejected. A playlist that lists itself would otherwise recurse without
/// bound, since every file's header is opened to learn its duration.
const MAX_NESTING: u32 = 8;

thread_local! {
    static NESTING: Cell<u32> = const { Cell::new(0) };
}

/// RAII nesting counter for recursively opened playlists.
struct NestingGuard;

impl NestingGuard {
    fn enter() -> Option<Self> {
        NESTING.with(|depth| {
            let value = depth.get();
            if value >= MAX_NESTING {
                None
            } else {
                depth.set(value + 1);
                Some(Self)
            }
        })
    }
}

impl Drop for NestingGuard {
    fn drop(&mut self) {
        NESTING.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// One file of the playlist with its position on the output timeline.
struct ConcatFile {
    spec: ConcatFileSpec,
    /// Resolved URL or path.
    url: String,
    /// Position of this file on the output timeline, in AV_TIME_BASE units.
    start_time: i64,
    /// Nested container start time, in AV_TIME_BASE units.
    file_start_time: i64,
    /// First timestamp of the file that is kept, in AV_TIME_BASE units.
    file_inpoint: i64,
    /// Best-effort duration, in AV_TIME_BASE units, once known.
    duration: Option<i64>,
    /// Largest nested DTS seen, in AV_TIME_BASE units, used to estimate the
    /// duration of a file whose container does not declare one.
    next_dts: Option<i64>,
}

/// The concat demuxer state.
pub struct ConcatDemuxer {
    files: Vec<ConcatFile>,
    /// Index of the file currently open for reading.
    current: Option<usize>,
    input: Option<InputContext>,
    eof: bool,
    /// FFmpeg's `safe` option: restrict file names to plain path components.
    safe: bool,
    /// Streams exposed to the caller (copied from the first file).
    streams: Vec<Stream>,
    /// Total duration when every file's duration is known.
    duration: i64,
    /// Whether every file has a known duration, so cross-file seeking works.
    seekable: bool,
}

impl ConcatDemuxer {
    pub fn new() -> Self {
        Self {
            files: Vec::new(),
            current: None,
            input: None,
            eof: false,
            safe: true,
            streams: Vec::new(),
            duration: 0,
            seekable: false,
        }
    }

    /// Open the file at `fileno`, place it on the timeline and match its
    /// streams against the output streams (`probe_file()` + `open_file()`).
    fn open_file(&mut self, fileno: usize) -> Result<()> {
        self.input = None;

        let url = self.files[fileno].url.clone();
        debug!(url, file = fileno, "concat: opening file");
        let _guard = NestingGuard::enter().ok_or_else(|| {
            Error::InvalidData.with_context(format!(
                "concat: playlists nested more than {MAX_NESTING} levels deep at '{url}'"
            ))
        })?;
        let mut input = InputContext::open(&url)
            .map_err(|e| e.with_context(format!("concat: impossible to open '{url}'")))?;
        input.find_stream_info()?;

        let file_start_time = if input.start_time == NOPTS_VALUE {
            0
        } else {
            input.start_time
        };
        let spec = self.files[fileno].spec.clone();
        let file_inpoint = spec.inpoint.unwrap_or(file_start_time);

        if fileno == 0 {
            self.streams = input.streams.clone();
        } else {
            self.check_streams(fileno, &input)?;
        }

        let duration = self.files[fileno]
            .duration
            .or_else(|| best_effort_duration(&spec, file_start_time, file_inpoint, &input));
        let start_time = if fileno == 0 {
            0
        } else {
            let prev = &self.files[fileno - 1];
            prev.start_time.saturating_add(prev.duration.unwrap_or(0))
        };

        {
            let file = &mut self.files[fileno];
            file.start_time = start_time;
            file.file_start_time = file_start_time;
            file.file_inpoint = file_inpoint;
            file.duration = duration;
            file.next_dts = None;
        }

        // inpoint: seek inside the file like concatdec.c. Demuxers without
        // seeking still work: packets before the inpoint are dropped.
        if spec.inpoint.is_some() {
            let nested_tb = stream_time_base(&input, 0);
            let ts = rescale_q(file_inpoint, TIME_BASE_Q, nested_tb);
            if let Err(e) = input.seek(0, ts, SeekFlags::empty()) {
                warn!(
                    url = %url,
                    error = %e,
                    "concat: inpoint seek failed, dropping packets instead"
                );
            }
        }

        self.current = Some(fileno);
        self.input = Some(input);
        Ok(())
    }

    /// `match_streams()`: the file must expose the same streams as the first
    /// one, otherwise packets would be mislabelled. FFmpeg copies the first
    /// file's parameters over the others; this port refuses the mismatch
    /// instead of silently decoding with the wrong parameters.
    fn check_streams(&self, fileno: usize, input: &InputContext) -> Result<()> {
        let url = &self.files[fileno].url;
        if input.nb_streams() != self.streams.len() {
            warn!(
                url = %url,
                expected = self.streams.len(),
                got = input.nb_streams(),
                "concat: stream count differs from the first file"
            );
        }

        for (i, found) in input.streams.iter().enumerate() {
            let Some(expected) = self.streams.get(i) else {
                warn!(url = %url, stream = i, "concat: extra stream ignored");
                continue;
            };
            if let Some(reason) = stream_mismatch(expected, found) {
                warn!(
                    url = %url,
                    stream = i,
                    reason,
                    "concat: stream parameters differ from the first file"
                );
                return Err(Error::InvalidData.with_context(format!(
                    "concat: stream #{i} of '{url}' does not match the first file: {reason}"
                )));
            }
            if expected.time_base != found.time_base {
                // FFmpeg keeps the first file's time base and does not
                // rescale, so a differing time base silently skews
                // timestamps there too; at least say so here.
                warn!(
                    url = %url,
                    stream = i,
                    expected = ?expected.time_base,
                    got = ?found.time_base,
                    "concat: time base differs from the first file"
                );
            }
        }
        Ok(())
    }

    /// Open the next file after the current one reached EOF or its outpoint.
    fn open_next_file(&mut self) -> Result<()> {
        let Some(fileno) = self.current else {
            self.eof = true;
            return Err(Error::Eof);
        };

        // Learn the duration of a file whose header did not declare one.
        if self.files[fileno].duration.is_none()
            && let Some(next_dts) = self.files[fileno].next_dts
        {
            self.files[fileno].duration =
                Some(next_dts.saturating_sub(self.files[fileno].file_inpoint));
        }

        let next = fileno + 1;
        if next >= self.files.len() {
            self.eof = true;
            return Err(Error::Eof);
        }
        self.open_file(next)
    }

    /// Best-effort duration of a file that has not been opened for reading:
    /// open its header, take the duration and close it again. Failures are not
    /// fatal here; the real open reports them when the file is reached.
    fn probe_duration(&self, fileno: usize) -> Option<i64> {
        let spec = &self.files[fileno].spec;
        if let Some(duration) = spec.duration {
            return Some(duration);
        }
        if let (Some(inpoint), Some(outpoint)) = (spec.inpoint, spec.outpoint) {
            return Some(outpoint.saturating_sub(inpoint));
        }
        let _guard = NestingGuard::enter()?;
        match InputContext::open(&self.files[fileno].url) {
            Ok(input) => {
                let file_start_time = if input.start_time == NOPTS_VALUE {
                    0
                } else {
                    input.start_time
                };
                let file_inpoint = spec.inpoint.unwrap_or(file_start_time);
                best_effort_duration(spec, file_start_time, file_inpoint, &input)
            }
            Err(e) => {
                debug!(
                    url = %self.files[fileno].url,
                    error = %e,
                    "concat: duration probe failed"
                );
                None
            }
        }
    }
}

impl Default for ConcatDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for ConcatDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let script = read_script(io)?;
        let specs = parse_script(&script, self.safe)?;
        if specs.is_empty() {
            return Err(Error::InvalidData.with_context("concat: no files to concat"));
        }

        let base = io.name().map(str::to_owned);
        self.files = specs
            .into_iter()
            .map(|spec| ConcatFile {
                url: resolve_url(base.as_deref(), &spec.url),
                spec,
                start_time: 0,
                file_start_time: 0,
                file_inpoint: 0,
                duration: None,
                next_dts: None,
            })
            .collect();

        for file in &self.files {
            if file.spec.duration.is_some_and(|duration| duration < 0) {
                return Err(Error::InvalidData
                    .with_context(format!("concat: negative duration for '{}'", file.url)));
            }
            if let (Some(inpoint), Some(outpoint)) = (file.spec.inpoint, file.spec.outpoint)
                && inpoint > outpoint
            {
                return Err(Error::InvalidData.with_context(format!(
                    "concat: inpoint is after outpoint for '{}'",
                    file.url
                )));
            }
        }

        self.current = None;
        self.eof = false;
        self.open_file(0)?;

        // Place every file on the timeline. Durations come from the script
        // when given and from each file's header otherwise (the same header
        // reads FFmpeg does for chapter_per_file), so the header can report
        // the total duration and cross-file seeking becomes possible.
        let mut time = 0i64;
        let mut all_known = true;
        for i in 0..self.files.len() {
            if i > 0 {
                self.files[i].start_time = time;
            }
            if self.files[i].duration.is_none() {
                let probed = self.probe_duration(i);
                self.files[i].duration = probed;
            }
            match self.files[i].duration {
                Some(duration) if all_known => time = time.saturating_add(duration),
                _ => all_known = false,
            }
        }
        self.seekable = all_known;
        self.duration = if all_known { time } else { 0 };

        Ok(DemuxerHeader {
            streams: self.streams.clone(),
            metadata: Metadata::new(),
            duration: self.duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if self.eof {
                return Err(Error::Eof);
            }
            let Some(mut input) = self.input.take() else {
                return Err(Error::Eof);
            };
            let fileno = self.current.ok_or(Error::Bug)?;

            match input.read_packet() {
                Ok(mut packet) => {
                    let nested_tb = stream_time_base(&input, packet.stream_index);
                    let file = &self.files[fileno];

                    // inpoint: normally satisfied by the seek, but the loop
                    // still guards files whose demuxer cannot seek.
                    if let Some(inpoint) = file.spec.inpoint
                        && packet.dts != NOPTS_VALUE
                        && compare_ts(packet.dts, nested_tb, inpoint, TIME_BASE_Q).is_lt()
                    {
                        self.input = Some(input);
                        continue;
                    }

                    // outpoint: drop the packet and move on to the next file.
                    if let Some(outpoint) = file.spec.outpoint
                        && packet.dts != NOPTS_VALUE
                        && !compare_ts(packet.dts, nested_tb, outpoint, TIME_BASE_Q).is_lt()
                    {
                        self.input = Some(input);
                        self.open_next_file()?;
                        continue;
                    }

                    let out_index = packet.stream_index;
                    if out_index >= self.streams.len() {
                        self.input = Some(input);
                        continue;
                    }

                    // Shift the file onto the output timeline: the file's
                    // first kept timestamp maps to start_time, so
                    // start_time - file_inpoint is the offset.
                    let delta = rescale_q(
                        file.start_time.saturating_sub(file.file_inpoint),
                        TIME_BASE_Q,
                        nested_tb,
                    );
                    if packet.pts != NOPTS_VALUE {
                        packet.pts = packet.pts.saturating_add(delta);
                    }
                    if packet.dts != NOPTS_VALUE {
                        packet.dts = packet.dts.saturating_add(delta);
                    }

                    // Track the last DTS so a file without a declared
                    // duration can still be placed on the timeline at EOF.
                    if self.files[fileno].duration.is_none() && packet.dts != NOPTS_VALUE {
                        let dts_us = rescale_q(packet.dts, nested_tb, TIME_BASE_Q);
                        let file = &mut self.files[fileno];
                        file.next_dts = Some(file.next_dts.map_or(dts_us, |v| v.max(dts_us)));
                    }

                    debug!(
                        file = fileno,
                        stream = out_index,
                        pts = packet.pts,
                        dts = packet.dts,
                        "concat: packet"
                    );
                    packet.stream_index = out_index;
                    self.input = Some(input);
                    return Ok(packet);
                }
                Err(Error::Eof) => {
                    self.input = Some(input);
                    self.open_next_file()?;
                }
                Err(e) => {
                    self.input = Some(input);
                    return Err(e);
                }
            }
        }
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if flags.intersects(SeekFlags::BYTE | SeekFlags::FRAME) {
            return Err(Error::PatchwelcomeNotImplemented);
        }

        let time_base = self
            .streams
            .get(stream_index)
            .map(|stream| stream.time_base)
            .filter(|tb| tb.num > 0 && tb.den > 0)
            .unwrap_or(TIME_BASE_Q);
        let ts = rescale_q(timestamp, time_base, TIME_BASE_Q);

        // Seeking to the start always works; crossing files needs every
        // file's duration (concat_seek / real_seek).
        let mut target = 0usize;
        if ts > 0 {
            if !self.seekable {
                return Err(Error::Other(
                    "concat: cannot seek across files with unknown durations".into(),
                ));
            }
            for (i, file) in self.files.iter().enumerate() {
                if ts >= file.start_time {
                    target = i;
                } else {
                    break;
                }
            }
        }

        self.eof = false;
        self.open_file(target)?;

        let file = &self.files[target];
        let rel = ts.saturating_sub(file.start_time.saturating_sub(file.file_inpoint));
        let nested_tb = self
            .input
            .as_ref()
            .map(|input| stream_time_base(input, 0))
            .unwrap_or(TIME_BASE_Q);
        let nested_ts = rescale_q(rel, TIME_BASE_Q, nested_tb);
        let seek_result =
            self.input
                .as_mut()
                .ok_or(Error::Bug)?
                .seek(0, nested_ts, SeekFlags::BACKWARD);
        if let Err(e) = seek_result {
            // Fall back to the beginning of the next file, like real_seek().
            if target + 1 < self.files.len() {
                self.open_file(target + 1)?;
            } else {
                return Err(e);
            }
        }
        Ok(())
    }

    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
        self.input = None;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "safe" => {
                self.safe = match value {
                    "0" | "false" | "no" => false,
                    "1" | "true" | "yes" => true,
                    _ => return Err(Error::InvalidArgument),
                };
                Ok(())
            }
            // auto_convert, segment_time_metadata and chapter_per_file have
            // no equivalent in this port yet; accepting them keeps common
            // command lines working.
            _ => Ok(()),
        }
    }
}

/// Time base of a nested stream, falling back to AV_TIME_BASE for malformed
/// headers.
fn stream_time_base(input: &InputContext, index: usize) -> oxmpeg_core::rational::Rational {
    input
        .streams
        .get(index)
        .map(|stream| stream.time_base)
        .filter(|tb| tb.num > 0 && tb.den > 0)
        .unwrap_or(TIME_BASE_Q)
}

/// `get_best_effort_duration()`: the explicit duration, else outpoint minus
/// the inpoint, else the container duration trimmed by the inpoint.
fn best_effort_duration(
    spec: &ConcatFileSpec,
    file_start_time: i64,
    file_inpoint: i64,
    input: &InputContext,
) -> Option<i64> {
    if let Some(duration) = spec.duration {
        return Some(duration);
    }
    if let Some(outpoint) = spec.outpoint {
        return Some(outpoint.saturating_sub(file_inpoint));
    }
    input_duration_us(input)
        .map(|duration| duration.saturating_sub(file_inpoint.saturating_sub(file_start_time)))
}

/// Duration of a nested input in AV_TIME_BASE units.
///
/// Stream durations are preferred over the container duration because they
/// carry their own time base: demuxers (WAV, for example) report the stream
/// duration in stream units even when `DemuxerHeader::duration` copies it
/// unchanged. The container value is only a fallback and is assumed to
/// already be in AV_TIME_BASE units.
fn input_duration_us(input: &InputContext) -> Option<i64> {
    let mut best: Option<i64> = None;
    for stream in &input.streams {
        let tb = stream.time_base;
        if stream.duration <= 0 || tb.num <= 0 || tb.den <= 0 {
            continue;
        }
        let us = rescale_q(stream.duration, tb, TIME_BASE_Q);
        best = Some(best.map_or(us, |value: i64| value.max(us)));
    }
    if best.is_some() {
        return best;
    }
    (input.duration > 0).then_some(input.duration)
}

/// Compare the parameters that decide whether a packet from `found` can be
/// labelled as `expected`'s stream.
fn stream_mismatch(expected: &Stream, found: &Stream) -> Option<String> {
    let a = &expected.codec_params;
    let b = &found.codec_params;
    if a.codec_id != b.codec_id {
        return Some(format!("codec {:?} != {:?}", a.codec_id, b.codec_id));
    }
    if a.media_type != b.media_type {
        return Some(format!(
            "media type {:?} != {:?}",
            a.media_type, b.media_type
        ));
    }
    if a.sample_rate != b.sample_rate {
        return Some(format!(
            "sample rate {} != {}",
            a.sample_rate, b.sample_rate
        ));
    }
    if a.channel_layout.nb_channels != b.channel_layout.nb_channels {
        return Some(format!(
            "channel count {} != {}",
            a.channel_layout.nb_channels, b.channel_layout.nb_channels
        ));
    }
    if a.sample_format != b.sample_format {
        return Some(format!(
            "sample format {:?} != {:?}",
            a.sample_format, b.sample_format
        ));
    }
    if a.width != b.width || a.height != b.height {
        return Some(format!(
            "frame size {}x{} != {}x{}",
            a.width, a.height, b.width, b.height
        ));
    }
    if a.pixel_format != b.pixel_format {
        return Some(format!(
            "pixel format {:?} != {:?}",
            a.pixel_format, b.pixel_format
        ));
    }
    None
}

/// `ff_make_absolute_url()`: keep URLs with a registered protocol, resolve
/// relative paths against the playlist's directory.
fn resolve_url(base: Option<&str>, filename: &str) -> String {
    if find_protocol_name(filename).is_some() {
        return filename.to_string();
    }
    if Path::new(filename).is_absolute() {
        return filename.to_string();
    }
    let Some(base) = base else {
        return filename.to_string();
    };
    if base.is_empty() || base == "-" {
        return filename.to_string();
    }
    match Path::new(base).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            dir.join(filename).to_string_lossy().into_owned()
        }
        _ => filename.to_string(),
    }
}

/// Read the whole playlist. Lines are decoded lossily: the directives are
/// ASCII, and a non-UTF-8 byte in a comment must not abort the parse.
fn read_script(io: &mut BufferedIo) -> Result<String> {
    const CHUNK: usize = 64 * 1024;
    let mut script = Vec::new();
    loop {
        let chunk = io.read_up_to(CHUNK)?;
        if chunk.is_empty() {
            break;
        }
        script.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&script).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_names_against_the_playlist() {
        assert_eq!(
            resolve_url(Some("/tmp/x/list.txt"), "a.wav"),
            "/tmp/x/a.wav"
        );
        assert_eq!(
            resolve_url(Some("http://host/dir/list.txt"), "a.wav"),
            "http://host/dir/a.wav"
        );
        // A bare file name has no directory to resolve against.
        assert_eq!(resolve_url(Some("list.txt"), "a.wav"), "a.wav");
        // Pipes are not directories.
        assert_eq!(resolve_url(Some("pipe:"), "a.wav"), "a.wav");
        // Absolute paths and URLs are kept verbatim.
        assert_eq!(
            resolve_url(Some("/tmp/x/list.txt"), "/etc/a.wav"),
            "/etc/a.wav"
        );
        assert_eq!(
            resolve_url(Some("/tmp/x/list.txt"), "http://host/a.wav"),
            "http://host/a.wav"
        );
        // Without a playlist name nothing can be resolved.
        assert_eq!(resolve_url(None, "a.wav"), "a.wav");
    }
}
