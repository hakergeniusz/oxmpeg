//! HLS demuxer: plays a Media Playlist's segments as one continuous stream.
//!
//! Ported from the core of FFmpeg's `libavformat/hls.c`. The playlist itself
//! arrives through the normal input I/O (so it may be a local `.m3u8` file or
//! an `http://` URL); segments are fetched separately through the registered
//! protocols and demuxed one at a time with the demuxer that probes best for
//! their content (MPEG-TS in practice, exactly like FFmpeg's HLS demuxer
//! opening a sub-demuxer per playlist).
//!
//! Timestamps from separate segments are stitched into one monotonic
//! timeline: when a segment restarts its timestamps (or follows an
//! `#EXT-X-DISCONTINUITY` tag) the per-stream offset is rebased onto the end
//! of the previous packet, so a stream that resets to zero at every segment
//! still demuxes as a continuous file. `#EXTINF` durations drive the reported
//! duration and seeking.
//!
//! Limitations, documented rather than hidden:
//!  - Only the first variant of a Master Playlist is played (no separate
//!    audio renditions are muxed in).
//!  - AES-128 / SAMPLE-AES encrypted segments are not decrypted.
//!  - Streams are those of the first segment; a stream that first appears in
//!    a later segment is not added to the header.
//!  - Live playlists are re-fetched a few times when the loaded list is
//!    exhausted and stop at EOF if nothing new arrived; there is no waiting
//!    for segments.

use std::collections::VecDeque;
use std::io::SeekFrom;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, Program, SeekFlags,
    Stream,
};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::protocol::{ProtocolFlags, open_url};
use oxmpeg_format::registry;
use tracing::debug;

use crate::playlist::{
    AV_TIME_BASE, KeyMethod, MediaPlaylist, ParsedPlaylist, PlaylistType, Segment, parse_playlist,
};

/// Cap on a playlist document (FFmpeg's line buffer is 4 KiB per line and
/// playlists are small; this only guards against a runaway read).
const MAX_PLAYLIST_SIZE: usize = 16 * 1024 * 1024;
/// Cap on one fetched segment; typical HLS segments are a few megabytes.
const MAX_SEGMENT_SIZE: usize = 256 * 1024 * 1024;
/// How many times an exhausted live playlist is re-fetched before EOF.
const MAX_LIVE_RELOADS: u32 = 3;

/// A seekable in-memory `IoContext` over one fetched segment.
///
/// Segments are downloaded whole because the inner demuxer needs a seekable
/// source for its header scan, and plain HTTP servers need not support range
/// requests (FFmpeg avoids this by demuxing straight from the HLS-provided
/// AVIOContext; here the segment is the unit of buffering).
struct MemoryIo {
    data: Vec<u8>,
    pos: u64,
}

impl MemoryIo {
    fn new(data: Vec<u8>) -> Self {
        Self { data, pos: 0 }
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let start = (self.pos as usize).min(self.data.len());
        let n = (self.data.len() - start).min(buf.len());
        buf[..n].copy_from_slice(&self.data[start..start + n]);
        self.pos += n as u64;
        Ok(n)
    }

    fn write(&mut self, _buf: &[u8]) -> Result<usize> {
        Err(Error::InvalidArgument)
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let target = match pos {
            SeekFrom::Start(n) => n as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => self.data.len() as i64 + d,
        };
        if target < 0 {
            return Err(Error::InvalidArgument);
        }
        self.pos = target as u64;
        Ok(self.pos)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

/// Read the entire resource at `url`, optionally only one byte range.
fn fetch_bytes(url: &str, byterange: Option<(u64, u64)>, limit: usize) -> Result<Vec<u8>> {
    let mut io = open_url(url, ProtocolFlags::READ)
        .map_err(|e| e.with_context(format!("failed to open HLS resource '{url}'")))?;
    let mut data = Vec::new();
    match byterange {
        Some((len, offset)) => {
            if offset > 0 {
                if io.is_seekable() {
                    io.seek(SeekFrom::Start(offset))?;
                } else {
                    discard(&mut *io, offset)?;
                }
            }
            read_bytes(&mut *io, &mut data, len as usize, url)?;
            if (data.len() as u64) < len {
                return Err(
                    Error::Eof.with_context(format!("short byte range {len}@{offset} for '{url}'"))
                );
            }
        }
        None => read_to_end(&mut *io, &mut data, limit, url)?,
    }
    Ok(data)
}

fn read_to_end(io: &mut dyn IoContext, out: &mut Vec<u8>, limit: usize, url: &str) -> Result<()> {
    let mut buf = [0u8; 65536];
    loop {
        match io.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                if out.len() + n > limit {
                    return Err(Error::Other(format!(
                        "'{url}' exceeds the {limit} byte limit"
                    )));
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(Error::Eof) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}

fn read_bytes(io: &mut dyn IoContext, out: &mut Vec<u8>, len: usize, url: &str) -> Result<()> {
    let mut buf = [0u8; 65536];
    while out.len() < len {
        let want = (len - out.len()).min(buf.len());
        match io.read(&mut buf[..want]) {
            Ok(0) => return Ok(()),
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(Error::Eof) => return Ok(()),
            Err(e) => return Err(e.with_context(format!("failed to read '{url}'"))),
        }
    }
    Ok(())
}

fn discard(io: &mut dyn IoContext, mut len: u64) -> Result<()> {
    let mut buf = [0u8; 65536];
    while len > 0 {
        let want = (len as usize).min(buf.len());
        let n = io.read(&mut buf[..want])?;
        if n == 0 {
            return Err(Error::Eof);
        }
        len -= n as u64;
    }
    Ok(())
}

/// Fetch and parse a playlist document.
fn fetch_playlist(url: &str) -> Result<String> {
    let data = fetch_bytes(url, None, MAX_PLAYLIST_SIZE)?;
    Ok(String::from_utf8_lossy(&data).into_owned())
}

/// Read the playlist document already opened by the input context.
fn read_playlist_text(io: &mut BufferedIo) -> Result<String> {
    let mut data = Vec::new();
    loop {
        let chunk = io.read_up_to(8192)?;
        if chunk.is_empty() {
            break;
        }
        data.extend_from_slice(&chunk);
        if data.len() > MAX_PLAYLIST_SIZE {
            return Err(Error::Other(format!(
                "HLS playlist exceeds the {MAX_PLAYLIST_SIZE} byte limit"
            )));
        }
    }
    Ok(String::from_utf8_lossy(&data).into_owned())
}

/// Timestamp continuity tracking for one exposed stream.
#[derive(Debug, Default, Clone)]
struct StreamState {
    /// Added to every timestamp of the stream.
    offset: i64,
    /// Raw dts of the previous packet.
    last_raw: Option<i64>,
    /// End of the previous packet on the output timeline.
    last_out_end: Option<i64>,
    /// Discontinuity sequence of the last packet.
    last_disc: Option<u64>,
    /// First packet of a new segment: rebase check pending.
    new_segment: bool,
}

/// One open segment with its own inner demuxer.
struct SegmentReader {
    demuxer: Box<dyn Demuxer>,
    io: BufferedIo,
    discontinuity_seq: u64,
    /// Segment stream index -> exposed stream index (`None` = ignore).
    stream_map: Vec<Option<usize>>,
}

impl SegmentReader {
    fn close(&mut self) {
        let _ = self.demuxer.read_close(&mut self.io);
    }
}

/// HLS demuxer state.
#[derive(Default)]
pub struct HlsDemuxer {
    /// URL the input was opened from, used to resolve relative references.
    input_url: String,
    /// URL of the active Media Playlist (for live reloads and seeking).
    media_url: String,
    segments: Vec<Segment>,
    next_segment: usize,
    /// Media sequence number of the next segment to play.
    next_seq: u64,
    current: Option<SegmentReader>,
    streams: Vec<Stream>,
    programs: Vec<Program>,
    continuity: Vec<StreamState>,
    pending: VecDeque<Packet>,
    finished: bool,
    live_reloads: u32,
    total_duration: i64,
    /// Raw timestamp (AV_TIME_BASE) of the first packet seen: the origin of
    /// the exposed timeline, used to translate a seek target back to the
    /// inner demuxer's raw timestamps.
    timeline_origin_us: i64,
    header_read: bool,
}

impl HlsDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Open one segment: fetch its bytes, probe the format and read its
    /// header. Streams are mapped onto the exposed `global` list when it is
    /// non-empty (first segment establishes it).
    fn open_segment(
        segment: &Segment,
        global: &[Stream],
    ) -> Result<(SegmentReader, DemuxerHeader)> {
        if let Some(key) = &segment.key
            && key.method != KeyMethod::None
        {
            return Err(Error::Other(format!(
                "HLS segment '{}' is encrypted ({:?}); AES-128/SAMPLE-AES decryption \
                 is not supported",
                segment.url, key.method
            )));
        }

        let mut data = Vec::new();
        if let Some(init) = &segment.init_section {
            data = fetch_bytes(&init.url, init.byterange, MAX_SEGMENT_SIZE)?;
        }
        let payload = fetch_bytes(&segment.url, segment.byterange, MAX_SEGMENT_SIZE)?;
        if payload.is_empty() {
            return Err(Error::Eof.with_context(format!("empty HLS segment '{}'", segment.url)));
        }
        data.extend_from_slice(&payload);

        let probe_len = data.len().min(4096);
        let probe = ProbeData {
            filename: segment.url.as_str(),
            buf: &data[..probe_len],
        };
        let factory = registry::probe(&probe).ok_or_else(|| {
            Error::DemuxerNotFound.with_context(format!(
                "could not detect format of HLS segment '{}'",
                segment.url
            ))
        })?;
        let mut demuxer = factory.create()?;
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(data)));
        let header = demuxer
            .read_header(&mut io)
            .map_err(|e| e.with_context(format!("failed to read HLS segment '{}'", segment.url)))?;
        let stream_map = build_stream_map(&header.streams, global);
        Ok((
            SegmentReader {
                demuxer,
                io,
                discontinuity_seq: segment.discontinuity_seq,
                stream_map,
            },
            header,
        ))
    }

    fn open_media_playlist(&mut self, media: &MediaPlaylist, media_url: &str) {
        self.media_url = media_url.to_string();
        self.segments = media.segments.clone();
        self.finished = media.finished;
        self.total_duration = media.total_duration();
        self.next_seq = self
            .segments
            .first()
            .map(|seg| seg.media_sequence)
            .unwrap_or(0);
        debug!(
            segments = self.segments.len(),
            finished = self.finished,
            duration_us = self.total_duration,
            "HLS media playlist loaded"
        );
    }

    /// Open the next segment in the list as the current reader.
    fn open_next(&mut self) -> Result<()> {
        let index = self.next_segment;
        let segment = self.segments.get(index).cloned().ok_or(Error::Eof)?;
        let (reader, header) = Self::open_segment(&segment, &self.streams)?;
        if self.streams.is_empty() {
            self.streams = header.streams;
            self.programs = header.programs;
            self.continuity = vec![StreamState::default(); self.streams.len()];
        }
        self.next_segment = index + 1;
        self.next_seq = segment.media_sequence.saturating_add(1);
        for state in &mut self.continuity {
            state.new_segment = true;
        }
        self.current = Some(reader);
        Ok(())
    }

    fn close_current(&mut self) {
        if let Some(mut reader) = self.current.take() {
            reader.close();
        }
    }

    /// Map a packet from the segment's stream list to the exposed one and
    /// stitch its timestamps into the continuous timeline. `None` drops the
    /// packet (stream not exposed).
    fn map_packet(&mut self, mut packet: Packet) -> Option<Packet> {
        let (stream, discontinuity_seq) = {
            let reader = self.current.as_ref()?;
            let stream = reader
                .stream_map
                .get(packet.stream_index)
                .copied()
                .flatten()?;
            (stream, reader.discontinuity_seq)
        };
        self.adjust_timestamps(stream, discontinuity_seq, &mut packet);
        packet.stream_index = stream;
        Some(packet)
    }

    /// Rebase a stream's timestamps when a segment restarts them (or a
    /// discontinuity was declared), keeping the output timeline monotonic.
    fn adjust_timestamps(&mut self, stream: usize, discontinuity_seq: u64, packet: &mut Packet) {
        let Some(state) = self.continuity.get_mut(stream) else {
            return;
        };
        let raw = if packet.dts != NOPTS_VALUE {
            packet.dts
        } else {
            packet.pts
        };
        if raw == NOPTS_VALUE {
            return;
        }

        if state.new_segment {
            let discontinuity = state
                .last_disc
                .is_some_and(|previous| previous != discontinuity_seq);
            if let Some(end) = state.last_out_end {
                let projected = raw.saturating_add(state.offset);
                if discontinuity || projected < end {
                    // Align the new segment's first timestamp with the end of
                    // the previous one (a reset, a wrap, or EXT-X-DISCONTINUITY).
                    state.offset = end.saturating_sub(raw);
                    debug!(
                        stream,
                        raw,
                        end,
                        offset = state.offset,
                        discontinuity,
                        "HLS timestamp rebase"
                    );
                }
            }
            state.new_segment = false;
        }

        state.last_disc = Some(discontinuity_seq);
        state.last_raw = Some(raw);
        let out = raw.saturating_add(state.offset);
        state.last_out_end = Some(out);

        if packet.dts != NOPTS_VALUE {
            packet.dts = packet.dts.saturating_add(state.offset);
        }
        if packet.pts != NOPTS_VALUE {
            packet.pts = packet.pts.saturating_add(state.offset);
        }
    }

    /// Re-fetch the Media Playlist and append segments that were not played
    /// yet. Returns whether anything was appended.
    fn reload(&mut self) -> Result<bool> {
        if self.live_reloads >= MAX_LIVE_RELOADS {
            return Ok(false);
        }
        self.live_reloads += 1;
        let text = fetch_playlist(&self.media_url)?;
        let ParsedPlaylist::Media(media) = parse_playlist(&text, &self.media_url)? else {
            return Ok(false);
        };
        self.finished = media.finished;
        let mut added = 0usize;
        for segment in media.segments {
            if segment.media_sequence >= self.next_seq {
                self.segments.push(segment);
                added += 1;
            }
        }
        if added == 0 {
            return Ok(false);
        }
        self.live_reloads = 0;
        self.total_duration = self
            .segments
            .iter()
            .fold(0i64, |acc, seg| acc.saturating_add(seg.duration));
        debug!(added, "HLS live playlist reloaded");
        Ok(true)
    }

    fn next_packet(&mut self) -> Result<Packet> {
        if let Some(packet) = self.pending.pop_front() {
            return Ok(packet);
        }
        loop {
            if self.current.is_none() {
                if self.next_segment < self.segments.len() {
                    self.open_next()?;
                } else if !self.finished && self.reload()? {
                    continue;
                } else {
                    return Err(Error::Eof);
                }
            }
            let result = {
                let reader = self.current.as_mut().expect("segment just opened");
                reader.demuxer.read_packet(&mut reader.io)
            };
            match result {
                Ok(packet) => {
                    if let Some(packet) = self.map_packet(packet) {
                        return Ok(packet);
                    }
                }
                Err(Error::Eof) => self.close_current(),
                Err(e) => return Err(e),
            }
        }
    }
}

/// Map each segment stream onto the exposed streams by codec identity,
/// preferring the same position. Returns `None` for streams to drop.
fn build_stream_map(segment: &[Stream], global: &[Stream]) -> Vec<Option<usize>> {
    if global.is_empty() {
        return (0..segment.len()).map(Some).collect();
    }
    let same = |a: &Stream, b: &Stream| {
        a.codec_params.media_type == b.codec_params.media_type
            && a.codec_params.codec_id == b.codec_params.codec_id
    };
    let mut used = vec![false; global.len()];
    let mut map = vec![None; segment.len()];
    for (i, stream) in segment.iter().enumerate() {
        if i < global.len() && !used[i] && same(stream, &global[i]) {
            map[i] = Some(i);
            used[i] = true;
        }
    }
    for (i, stream) in segment.iter().enumerate() {
        if map[i].is_some() {
            continue;
        }
        if let Some(j) = global
            .iter()
            .enumerate()
            .position(|(j, candidate)| !used[j] && same(stream, candidate))
        {
            map[i] = Some(j);
            used[j] = true;
        }
    }
    map
}

impl Demuxer for HlsDemuxer {
    fn set_input_url(&mut self, url: &str) {
        self.input_url = url.to_string();
    }

    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let text = read_playlist_text(io)?;
        let mut base_url = self.input_url.clone();
        let parsed = parse_playlist(&text, &base_url)?;

        let media = match parsed {
            ParsedPlaylist::Media(media) => media,
            ParsedPlaylist::Master(master) => {
                let variant_url = master
                    .first_uri()
                    .ok_or_else(|| {
                        Error::InvalidData
                            .with_context("HLS master playlist has no variant or rendition URI")
                    })?
                    .to_string();
                let text = fetch_playlist(&variant_url)?;
                base_url = variant_url;
                match parse_playlist(&text, &base_url)? {
                    ParsedPlaylist::Media(media) => media,
                    ParsedPlaylist::Master(_) => {
                        return Err(Error::InvalidData
                            .with_context("nested HLS master playlist is not supported"));
                    }
                }
            }
        };

        self.open_media_playlist(&media, &base_url);
        if self.segments.is_empty() {
            return Err(Error::InvalidData.with_context("HLS playlist has no segments"));
        }
        self.open_next()?;
        self.header_read = true;

        // Peek one packet to report the stream start time, buffering it for
        // the first read_packet.
        let start_time = match self.next_packet() {
            Ok(packet) => {
                let ts = if packet.pts != NOPTS_VALUE {
                    packet.pts
                } else {
                    packet.dts
                };
                let tb = self
                    .streams
                    .get(packet.stream_index)
                    .map(|s| s.time_base)
                    .unwrap_or(Rational::new(1, 90_000));
                self.pending.push_back(packet);
                if ts == NOPTS_VALUE {
                    0
                } else {
                    let us = rescale_q(ts, tb, Rational::new(1, AV_TIME_BASE as i32));
                    self.timeline_origin_us = us;
                    us
                }
            }
            Err(_) => 0,
        };

        // FFmpeg only reports a duration once the playlist is complete.
        let duration = if media.finished || media.playlist_type == PlaylistType::Event {
            self.total_duration
        } else {
            0
        };

        Ok(DemuxerHeader {
            streams: self.streams.clone(),
            metadata: Metadata::new(),
            duration,
            start_time,
            chapters: Vec::new(),
            programs: self.programs.clone(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        self.next_packet()
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if flags.contains(SeekFlags::BYTE) {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let time_base = self
            .streams
            .get(stream_index)
            .map(|stream| stream.time_base)
            .unwrap_or(Rational::new(1, 90_000));
        let target_us = rescale_q(timestamp, time_base, Rational::new(1, AV_TIME_BASE as i32));

        let mut start_us = 0i64;
        let mut target = None;
        for (index, segment) in self.segments.iter().enumerate() {
            if target_us < start_us.saturating_add(segment.duration) {
                target = Some((index, start_us));
                break;
            }
            start_us = start_us.saturating_add(segment.duration);
        }
        let Some((index, segment_start_us)) = target else {
            return Err(Error::Eof);
        };

        self.pending.clear();
        self.close_current();
        self.next_segment = index;
        self.open_next()?;
        // A new position restarts the timeline: drop the stitching state.
        self.continuity
            .iter_mut()
            .for_each(|state| *state = StreamState::default());

        // Translate the timeline position into the segment's raw timestamps.
        // This assumes a continuous timeline up to the target (no earlier
        // EXT-X-DISCONTINUITY); the origin is the first packet's timestamp.
        let inner_us = self
            .timeline_origin_us
            .saturating_add(target_us)
            .saturating_sub(segment_start_us)
            .max(0);
        let inner_ts = rescale_q(inner_us, Rational::new(1, AV_TIME_BASE as i32), time_base);
        if let Some(reader) = self.current.as_mut()
            && let Some(segment_stream) = reader
                .stream_map
                .iter()
                .position(|mapped| *mapped == Some(stream_index))
        {
            reader
                .demuxer
                .seek(&mut reader.io, segment_stream, inner_ts, flags)?;
        }
        Ok(())
    }

    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
        self.close_current();
        Ok(())
    }
}

/// Demuxer factory and probe.
struct HlsDemuxerFactory;

impl registry::DemuxerFactory for HlsDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "hls",
            long_name: "Apple HTTP Live Streaming",
            extensions: "m3u8,m3u",
            mime_types: "application/vnd.apple.mpegurl,audio/mpegurl,application/x-mpegurl,audio/x-mpegurl",
            // FFmpeg: AVFMT_NOGENSEARCH | AVFMT_TS_DISCONT | AVFMT_NO_BYTE_SEEK.
            flags: InputFormatFlags::NOGENSEARCH.union(InputFormatFlags::NOBYTESEEK),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // hls_probe(): #EXTM3U at the start plus one identifying tag, and a
        // standard extension (FFmpeg also accepts standard MIME types; the
        // probe data here carries no MIME type).
        if !data.buf.starts_with(b"#EXTM3U") {
            return 0;
        }
        let text = String::from_utf8_lossy(data.buf);
        let has_tag = text.contains("#EXT-X-STREAM-INF:")
            || text.contains("#EXT-X-TARGETDURATION:")
            || text.contains("#EXT-X-MEDIA-SEQUENCE:");
        if !has_tag {
            return 0;
        }
        let path = data
            .filename
            .split(['?', '#'])
            .next()
            .unwrap_or(data.filename)
            .to_ascii_lowercase();
        if path.ends_with(".m3u8") || path.ends_with(".m3u") {
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(HlsDemuxer::new()))
    }
}

inventory::submit!(&HlsDemuxerFactory as &dyn registry::DemuxerFactory);
