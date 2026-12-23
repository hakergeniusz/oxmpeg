#![forbid(unsafe_code)]
//! HTTP Live Streaming (HLS) muxer, translated from FFmpeg's
//! `libavformat/hlsenc.c` and `libavformat/hlsplaylist.c`.
//!
//! The output URL is the playlist (`index.m3u8`). Media segments are
//! MPEG-TS files written next to it (`segment_%03d.ts` by default), one
//! [`MpegTsMuxer`](oxmpeg_format_mpegts_mux) per segment so every segment
//! starts with its own PAT/PMT. Segments are cut on keyframes of the
//! reference stream (the first video stream, otherwise the first stream)
//! once `hls_time` seconds have elapsed. The playlist is an event playlist
//! (`#EXT-X-PLAYLIST-TYPE:EVENT`) rewritten after every segment and closed
//! with `#EXT-X-ENDLIST` on trailer.
//!
//! Supported options: `hls_time` (seconds, default 2) and
//! `hls_segment_filename` (a `%d`-style pattern).
//!
//! The same crate also provides the Apple HTTP Live Streaming demuxer,
//! ported from FFmpeg's `libavformat/hls.c` (RFC 8216): the playlist is
//! parsed into variants or segments, the first variant of a Master Playlist
//! is followed, and each Media Playlist segment is opened in order through the
//! registered protocols and demuxed as one continuous stream.
//!
//! Layout:
//!  - `playlist.rs` - playlist text parsing, tags and relative URL resolution
//!  - `demuxer.rs` - segment sequencing, stream mapping, timestamp stitching

mod demuxer;
mod playlist;

// Link the MPEG-TS demuxer registration: HLS segments are usually TS and are
// demuxed through the format registry.
use oxmpeg_format_mpegts_demux as _;

pub use demuxer::HlsDemuxer;
pub use playlist::{
    AV_TIME_BASE, InitSection, KeyInfo, KeyMethod, MasterPlaylist, MediaPlaylist, ParsedPlaylist,
    PlaylistType, Rendition, Segment, Variant, parse_playlist, resolve_url,
};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, trace};

/// FFmpeg's `hls_time` default.
const DEFAULT_HLS_TIME: f64 = 2.0;
/// Default segment pattern. FFmpeg derives the base name from the output
/// URL; a fixed pattern keeps the playlist and segment names predictable.
const DEFAULT_SEGMENT_FILENAME: &str = "segment_%03d.ts";
/// Version 3 is the first playlist version that allows float `EXTINF`
/// durations, which this muxer writes (FFmpeg without `HLS_ROUND_DURATIONS`).
const PLAYLIST_VERSION: u32 = 3;
const AV_TIME_BASE_I32: i32 = 1_000_000;
const TIME_BASE_US: Rational = Rational::new(1, AV_TIME_BASE_I32);

/// One `#EXTINF` entry of the media playlist.
struct PlaylistEntry {
    filename: String,
    duration: f64,
}

/// The segment currently being written.
struct ActiveSegment {
    muxer: Box<dyn Muxer>,
    io: BufferedIo,
    filename: String,
    /// Reference-stream PTS of the first packet, in microseconds.
    start_us: i64,
    /// Highest PTS+duration seen so far, in microseconds.
    last_end_us: i64,
    packets: u64,
}

/// HLS muxer state. See the module documentation for the output layout.
pub struct HlsMuxer {
    output_url: Option<String>,
    segment_pattern: String,
    hls_time: f64,
    options: Vec<(String, String)>,
    streams: Vec<Stream>,
    stream_info: Vec<(Rational, MediaType)>,
    /// Index of the stream whose keyframes start a new segment.
    reference_stream: usize,
    entries: Vec<PlaylistEntry>,
    active: Option<ActiveSegment>,
    next_index: u64,
    /// Playlist bytes already written when the output is not seekable; the
    /// playlist can then only be extended, never rewritten.
    appended: usize,
}

impl HlsMuxer {
    pub fn new() -> Self {
        Self {
            output_url: None,
            segment_pattern: DEFAULT_SEGMENT_FILENAME.to_string(),
            hls_time: DEFAULT_HLS_TIME,
            options: Vec::new(),
            streams: Vec::new(),
            stream_info: Vec::new(),
            reference_stream: 0,
            entries: Vec::new(),
            active: None,
            next_index: 0,
            appended: 0,
        }
    }

    /// Directory the playlist lives in, used for the segment files.
    fn segment_path(&self, filename: &str) -> PathBuf {
        match self
            .output_url
            .as_deref()
            .map(Path::new)
            .and_then(Path::parent)
        {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(filename),
            _ => PathBuf::from(filename),
        }
    }

    /// `EXT-X-TARGETDURATION`: the longest segment rounded to the nearest
    /// second, never below the configured segment length (FFmpeg's
    /// `hls_window()` recomputes it from the playlist entries).
    fn target_duration(&self) -> u64 {
        let longest = self
            .entries
            .iter()
            .map(|entry| entry.duration)
            .fold(0.0, f64::max);
        (longest.round() as u64)
            .max(self.hls_time.ceil() as u64)
            .max(1)
    }

    fn playlist_text(&self, endlist: bool) -> String {
        let mut text = String::new();
        text.push_str("#EXTM3U\n");
        let _ = writeln!(text, "#EXT-X-VERSION:{PLAYLIST_VERSION}");
        let _ = writeln!(text, "#EXT-X-TARGETDURATION:{}", self.target_duration());
        text.push_str("#EXT-X-MEDIA-SEQUENCE:0\n");
        text.push_str("#EXT-X-PLAYLIST-TYPE:EVENT\n");
        for entry in &self.entries {
            let _ = writeln!(text, "#EXTINF:{:.6},", entry.duration);
            let _ = writeln!(text, "{}", entry.filename);
        }
        if endlist {
            text.push_str("#EXT-X-ENDLIST\n");
        }
        text
    }

    /// Write (seekable output) or extend (pipe) the media playlist.
    fn write_playlist(&mut self, io: &mut BufferedIo, endlist: bool) -> Result<()> {
        let text = self.playlist_text(endlist);
        if io.is_seekable() {
            io.seek(0)?;
            io.write_bytes(text.as_bytes())?;
        } else if self.appended < text.len() {
            io.write_bytes(&text.as_bytes()[self.appended..])?;
        }
        self.appended = text.len();
        io.flush()
    }

    fn open_segment(&mut self, start_us: i64) -> Result<()> {
        let filename = render_segment_name(&self.segment_pattern, self.next_index)?;
        let path = self.segment_path(&filename);
        let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_string_lossy().as_ref())?));
        let mut muxer = oxmpeg_format_mpegts_mux::create_muxer();
        muxer.write_header(&mut io, &self.streams)?;
        trace!(filename, start_us, "HLS segment opened");
        self.active = Some(ActiveSegment {
            muxer,
            io,
            filename,
            start_us,
            last_end_us: start_us,
            packets: 0,
        });
        Ok(())
    }

    /// Finish the active segment and append it to the playlist.
    fn close_segment(&mut self, io: &mut BufferedIo, end_us: i64) -> Result<()> {
        let Some(mut segment) = self.active.take() else {
            return Ok(());
        };
        segment.muxer.write_trailer(&mut segment.io)?;
        segment.io.close()?;
        // FFmpeg's hlsenc derives the duration from the PTS distance to the
        // next segment start (or the accumulated packet durations at the end);
        // packets arrive in decode order, so their maximum PTS is not a
        // reliable segment boundary.
        let end_us = end_us.max(segment.start_us);
        let duration = (end_us - segment.start_us) as f64 / AV_TIME_BASE_I32 as f64;
        debug!(
            filename = segment.filename,
            duration,
            packets = segment.packets,
            "HLS segment closed"
        );
        self.entries.push(PlaylistEntry {
            filename: segment.filename,
            duration,
        });
        self.next_index += 1;
        self.write_playlist(io, false)
    }
}

impl Default for HlsMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Render a `%d`-style segment pattern (`segment_%03d.ts`, `part_%d.ts`).
fn render_segment_name(pattern: &str, index: u64) -> Result<String> {
    let percent = pattern.find('%').ok_or(Error::InvalidArgument)?;
    let rest = &pattern[percent + 1..];
    let digits_end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if rest.as_bytes().get(digits_end) != Some(&b'd') {
        return Err(Error::InvalidArgument);
    }
    let width: usize = if digits_end == 0 {
        0
    } else {
        rest[..digits_end]
            .parse()
            .map_err(|_| Error::InvalidArgument)?
    };
    let mut name = String::with_capacity(pattern.len() + 8);
    name.push_str(&pattern[..percent]);
    let _ = write!(name, "{index:0width$}");
    name.push_str(&rest[digits_end + 1..]);
    Ok(name)
}

impl Muxer for HlsMuxer {
    fn set_output_url(&mut self, url: &str) -> Result<()> {
        self.output_url = Some(url.to_string());
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "hls_time" => {
                let time: f64 = value.parse().map_err(|_| Error::InvalidArgument)?;
                if !time.is_finite() || time <= 0.0 {
                    return Err(Error::InvalidArgument);
                }
                self.hls_time = time;
            }
            "hls_segment_filename" => {
                render_segment_name(value, 0)?;
                self.segment_pattern = value.to_string();
            }
            _ => return Err(Error::OptionNotFound),
        }
        match self.options.iter_mut().find(|(k, _)| k == key) {
            Some(option) => option.1 = value.to_string(),
            None => self.options.push((key.to_string(), value.to_string())),
        }
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }

    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::InvalidArgument);
        }
        if self.output_url.is_none() {
            return Err(Error::InvalidArgument);
        }
        self.streams = streams.to_vec();
        self.stream_info = streams
            .iter()
            .map(|stream| (stream.time_base, stream.codec_params.media_type))
            .collect();
        self.reference_stream = streams
            .iter()
            .position(|stream| stream.codec_params.media_type == MediaType::Video)
            .unwrap_or(0);
        self.write_playlist(io, false)?;
        debug!(
            streams = streams.len(),
            reference_stream = self.reference_stream,
            hls_time = self.hls_time,
            "HLS muxer initialized"
        );
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let stream_index = packet.stream_index;
        if stream_index >= self.streams.len() {
            return Err(Error::StreamNotFound);
        }
        let (time_base, media_type) = self.stream_info[stream_index];
        let pts_us =
            (packet.pts != NOPTS_VALUE).then(|| rescale_q(packet.pts, time_base, TIME_BASE_US));
        let duration_us = if packet.duration > 0 {
            rescale_q(packet.duration, time_base, TIME_BASE_US)
        } else {
            0
        };

        if self.active.is_none() {
            self.open_segment(pts_us.unwrap_or(0))?;
        }

        if let Some(pts_us) = pts_us {
            let is_key = packet.flags.contains(PacketFlags::KEY);
            let split = {
                let segment = self.active.as_ref().expect("segment opened above");
                segment.packets > 0
                    && stream_index == self.reference_stream
                    && (media_type != MediaType::Video || is_key)
                    && pts_us > segment.start_us
                    && (pts_us - segment.start_us) as f64 >= self.hls_time * AV_TIME_BASE_I32 as f64
            };
            if split {
                self.close_segment(io, pts_us)?;
                self.open_segment(pts_us)?;
            }
        }

        let segment = self.active.as_mut().expect("segment opened above");
        segment.muxer.write_packet(&mut segment.io, packet)?;
        segment.packets += 1;
        trace!(
            stream_index,
            pts = packet.pts,
            duration = packet.duration,
            key = packet.flags.contains(PacketFlags::KEY),
            "HLS packet"
        );
        if let Some(pts_us) = pts_us {
            segment.last_end_us = segment.last_end_us.max(pts_us + duration_us);
        }
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        let end_us = self
            .active
            .as_ref()
            .map(|segment| segment.last_end_us)
            .unwrap_or(0);
        self.close_segment(io, end_us)?;
        self.write_playlist(io, true)?;
        io.flush()
    }
}

struct HlsMuxerFactory;

impl MuxerFactory for HlsMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "hls",
            long_name: "Apple HTTP Live Streaming",
            extensions: "m3u8",
            mime_types: "application/vnd.apple.mpegurl",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::NODIMENSIONS),
            audio_codec: CodecId::Aac,
            video_codec: CodecId::H264,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(HlsMuxer::new()))
    }
}

inventory::submit!(&HlsMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_names_expand_the_pattern() {
        assert_eq!(
            render_segment_name("segment_%03d.ts", 7).unwrap(),
            "segment_007.ts"
        );
        assert_eq!(render_segment_name("part_%d.ts", 12).unwrap(), "part_12.ts");
        assert_eq!(
            render_segment_name("a_%05d_b.ts", 3).unwrap(),
            "a_00003_b.ts"
        );
    }

    #[test]
    fn invalid_segment_patterns_are_rejected() {
        assert_eq!(
            render_segment_name("segment.ts", 0),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            render_segment_name("segment_%x.ts", 0),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            render_segment_name("segment_%", 0),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn options_are_applied_and_recorded() {
        let mut muxer = HlsMuxer::new();
        assert_eq!(muxer.hls_time, DEFAULT_HLS_TIME);
        muxer.set_option("hls_time", "6").unwrap();
        muxer
            .set_option("hls_segment_filename", "chunk_%02d.ts")
            .unwrap();
        assert_eq!(muxer.hls_time, 6.0);
        assert_eq!(muxer.segment_pattern, "chunk_%02d.ts");
        assert_eq!(
            muxer.options(),
            &[
                ("hls_time".to_string(), "6".to_string()),
                (
                    "hls_segment_filename".to_string(),
                    "chunk_%02d.ts".to_string()
                ),
            ]
        );
        // Updating an option keeps its position.
        muxer.set_option("hls_time", "4").unwrap();
        assert_eq!(muxer.options()[0].1, "4");
        assert_eq!(muxer.options().len(), 2);
    }

    #[test]
    fn invalid_options_are_rejected() {
        let mut muxer = HlsMuxer::new();
        assert_eq!(
            muxer.set_option("hls_time", "0"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_option("hls_time", "-1"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_option("hls_time", "x"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(muxer.set_option("unknown", "1"), Err(Error::OptionNotFound));
        assert_eq!(muxer.hls_time, DEFAULT_HLS_TIME);
    }

    #[test]
    fn playlist_carries_the_event_structure() {
        let mut muxer = HlsMuxer::new();
        muxer.hls_time = 2.0;
        muxer.entries = vec![
            PlaylistEntry {
                filename: "segment_000.ts".into(),
                duration: 2.0,
            },
            PlaylistEntry {
                filename: "segment_001.ts".into(),
                duration: 2.5,
            },
        ];
        let text = muxer.playlist_text(false);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines,
            vec![
                "#EXTM3U",
                "#EXT-X-VERSION:3",
                "#EXT-X-TARGETDURATION:3",
                "#EXT-X-MEDIA-SEQUENCE:0",
                "#EXT-X-PLAYLIST-TYPE:EVENT",
                "#EXTINF:2.000000,",
                "segment_000.ts",
                "#EXTINF:2.500000,",
                "segment_001.ts",
            ]
        );
        assert!(muxer.playlist_text(true).ends_with("#EXT-X-ENDLIST\n"));
    }

    #[test]
    fn target_duration_is_never_below_hls_time() {
        let mut muxer = HlsMuxer::new();
        muxer.hls_time = 6.0;
        muxer.entries = vec![PlaylistEntry {
            filename: "a.ts".into(),
            duration: 1.4,
        }];
        assert_eq!(muxer.target_duration(), 6);
        muxer.entries.push(PlaylistEntry {
            filename: "b.ts".into(),
            duration: 7.6,
        });
        assert_eq!(muxer.target_duration(), 8);
    }

    #[test]
    fn segment_paths_follow_the_playlist_directory() {
        let mut muxer = HlsMuxer::new();
        assert_eq!(
            muxer.segment_path("segment_000.ts"),
            PathBuf::from("segment_000.ts")
        );
        muxer.output_url = Some("/media/out/index.m3u8".into());
        assert_eq!(
            muxer.segment_path("segment_000.ts"),
            PathBuf::from("/media/out/segment_000.ts")
        );
        muxer.output_url = Some("index.m3u8".into());
        assert_eq!(
            muxer.segment_path("segment_000.ts"),
            PathBuf::from("segment_000.ts")
        );
    }
}
