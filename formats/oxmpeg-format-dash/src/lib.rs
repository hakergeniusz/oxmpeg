#![forbid(unsafe_code)]
//! MPEG-DASH muxer, translated from FFmpeg's `libavformat/dashenc.c`.
//!
//! The output URL is the MPD manifest. Media segments are MPEG-TS files
//! written next to it (`chunk-$Number%05d$.ts` by default), one
//! [`MpegTsMuxer`](oxmpeg_format_mpegts_mux) per segment so every segment
//! starts with its own PAT/PMT. Segments are cut on keyframes of the
//! reference stream (the first video stream, otherwise the first stream)
//! once `seg_duration` seconds have elapsed, mirroring
//! `dash_write_packet()`.
//!
//! The manifest is a static MPD with one `Period`, one `AdaptationSet` per
//! stream and a `SegmentTemplate` with a `SegmentTimeline` of `S` elements,
//! following `write_manifest()` / `write_adaptation_set()` /
//! `output_segment_list()` in `dashenc.c`. It is rewritten after every
//! segment and finalized on trailer, when `mediaPresentationDuration` is
//! exact.
//!
//! Supported options: `seg_duration` (seconds, default 5) and
//! `media_seg_name` (DASH template with `$Number$` / `$Number%0Nd$`).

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
use oxmpeg_format::registry::{MuxerFactory, find_muxer_by_name};
// Linked so the MPEG-TS muxer used for the media segments is registered.
use oxmpeg_format_mpegts_mux as _;
use tracing::{debug, trace};

/// FFmpeg's `seg_duration` default (`dashenc.c`), in seconds.
const DEFAULT_SEG_DURATION: f64 = 5.0;
/// Default media segment template. FFmpeg's default embeds
/// `$RepresentationID$`; this muxer writes one shared MPEG-TS file per
/// segment, so the representation id is not part of the name.
const DEFAULT_MEDIA_SEG_NAME: &str = "chunk-$Number%05d$.ts";
/// FFmpeg's `startNumber` default for templated segment lists.
const START_NUMBER: u64 = 1;
/// MPD timeline timescale: microseconds (`AV_TIME_BASE`).
const TIMESCALE: i64 = 1_000_000;
const AV_TIME_BASE: i32 = 1_000_000;

/// One media segment as listed in the MPD's `SegmentTimeline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SegmentEntry {
    /// Presentation time of the segment start, in microseconds.
    time: i64,
    /// Segment duration, in microseconds.
    duration: i64,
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

/// MPEG-DASH muxer state. See the module documentation for the output layout.
pub struct DashMuxer {
    output_url: Option<String>,
    seg_duration: f64,
    media_pattern: String,
    options: Vec<(String, String)>,
    streams: Vec<Stream>,
    /// Index of the stream whose keyframes start a new segment.
    reference_stream: usize,
    segments: Vec<SegmentEntry>,
    active: Option<ActiveSegment>,
    /// `$Number$` of the next segment; starts at `startNumber`.
    next_number: u64,
    /// Bytes written to media segments so far, for the `bandwidth` attribute.
    media_bytes: u64,
    /// Length of the manifest already written to a seekable output.
    manifest_len: usize,
}

impl DashMuxer {
    pub fn new() -> Self {
        Self {
            output_url: None,
            seg_duration: DEFAULT_SEG_DURATION,
            media_pattern: DEFAULT_MEDIA_SEG_NAME.to_string(),
            options: Vec::new(),
            streams: Vec::new(),
            reference_stream: 0,
            segments: Vec::new(),
            active: None,
            next_number: START_NUMBER,
            media_bytes: 0,
            manifest_len: 0,
        }
    }

    /// Directory the MPD lives in, used for the segment files.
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

    /// End of the presentation so far: the last segment's end.
    fn presentation_duration_us(&self) -> i64 {
        self.segments
            .iter()
            .map(|segment| segment.time + segment.duration)
            .max()
            .unwrap_or(0)
    }

    fn max_segment_duration_us(&self) -> i64 {
        self.segments
            .iter()
            .map(|segment| segment.duration)
            .max()
            .unwrap_or(0)
    }

    /// Average bitrate of the media written so far, for `Representation@bandwidth`.
    fn bandwidth(&self) -> u64 {
        let duration = self.presentation_duration_us();
        if self.media_bytes == 0 || duration <= 0 {
            0
        } else {
            self.media_bytes * 8 * AV_TIME_BASE as u64 / duration as u64
        }
    }

    /// Write (seekable output) or emit once (pipe) the MPD manifest.
    fn write_manifest(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !io.is_seekable() {
            // An MPD cannot be extended in place; a pipe only gets the final
            // manifest from write_trailer().
            return Ok(());
        }
        let mut text = self.manifest_text();
        // The manifest is rewritten with the same prefix, but a falling
        // average bitrate can shorten it; pad so no stale bytes remain.
        if text.len() < self.manifest_len {
            text.push_str(&" ".repeat(self.manifest_len - text.len()));
        }
        io.seek(0)?;
        io.write_bytes(text.as_bytes())?;
        self.manifest_len = text.len();
        io.flush()
    }

    /// Final manifest write: always emitted, seekable or not.
    fn write_final_manifest(&mut self, io: &mut BufferedIo) -> Result<()> {
        if io.is_seekable() {
            return self.write_manifest(io);
        }
        let text = self.manifest_text();
        io.write_bytes(text.as_bytes())?;
        io.flush()
    }

    fn manifest_text(&self) -> String {
        let mut text = String::new();
        text.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
        text.push_str("<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\"\n");
        text.push_str("\tprofiles=\"urn:mpeg:dash:profile:isoff-live:2011\"\n");
        text.push_str("\ttype=\"static\"\n");
        text.push_str("\tmediaPresentationDuration=\"");
        write_time(&mut text, self.presentation_duration_us());
        text.push_str("\"\n");
        text.push_str("\tmaxSegmentDuration=\"");
        write_time(&mut text, self.max_segment_duration_us());
        text.push_str("\"\n");
        text.push_str("\tminBufferTime=\"");
        write_time(&mut text, self.max_segment_duration_us() * 2);
        text.push_str("\">\n");
        text.push_str("\t<ProgramInformation>\n\t</ProgramInformation>\n");
        text.push_str("\t<Period id=\"0\" start=\"PT0.0S\">\n");
        for (index, stream) in self.streams.iter().enumerate() {
            self.write_adaptation_set(&mut text, index, stream);
        }
        text.push_str("\t</Period>\n");
        text.push_str("</MPD>\n");
        text
    }

    fn write_adaptation_set(&self, text: &mut String, index: usize, stream: &Stream) {
        let params = &stream.codec_params;
        let content_type = match params.media_type {
            MediaType::Video => "video",
            MediaType::Audio => "audio",
            _ => "text",
        };
        let _ = write!(
            text,
            "\t\t<AdaptationSet id=\"{}\" contentType=\"{}\" startWithSAP=\"1\" segmentAlignment=\"true\" bitstreamSwitching=\"true\"",
            index + 1,
            content_type
        );
        if params.media_type == MediaType::Video && params.width > 0 && params.height > 0 {
            let _ = write!(
                text,
                " maxWidth=\"{}\" maxHeight=\"{}\"",
                params.width, params.height
            );
        }
        if let Some(lang) = stream.metadata.get("language") {
            let _ = write!(text, " lang=\"{}\"", xml_escape(lang));
        }
        text.push_str(">\n");

        let mime_type = match params.media_type {
            MediaType::Audio => "audio/mp2t",
            _ => "video/mp2t",
        };
        let _ = write!(
            text,
            "\t\t\t<Representation id=\"{}\" mimeType=\"{}\"",
            index, mime_type
        );
        if let Some(codecs) = codec_string(params.codec_id) {
            let _ = write!(text, " codecs=\"{}\"", codecs);
        }
        let bandwidth = self.bandwidth();
        if bandwidth > 0 {
            let _ = write!(text, " bandwidth=\"{}\"", bandwidth);
        }
        match params.media_type {
            MediaType::Video => {
                if params.width > 0 && params.height > 0 {
                    let _ = write!(
                        text,
                        " width=\"{}\" height=\"{}\"",
                        params.width, params.height
                    );
                }
                text.push_str(">\n");
            }
            MediaType::Audio => {
                if params.sample_rate > 0 {
                    let _ = write!(text, " audioSamplingRate=\"{}\"", params.sample_rate);
                }
                text.push_str(">\n");
                if params.channel_layout.nb_channels > 0 {
                    let _ = writeln!(
                        text,
                        "\t\t\t\t<AudioChannelConfiguration schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" value=\"{}\" />",
                        params.channel_layout.nb_channels
                    );
                }
            }
            _ => text.push_str(">\n"),
        }

        let _ = writeln!(
            text,
            "\t\t\t\t<SegmentTemplate timescale=\"{}\" media=\"{}\" startNumber=\"{}\">",
            TIMESCALE,
            xml_escape(&self.media_pattern),
            START_NUMBER
        );
        text.push_str("\t\t\t\t\t<SegmentTimeline>\n");
        self.write_segment_timeline(text);
        text.push_str("\t\t\t\t\t</SegmentTimeline>\n");
        text.push_str("\t\t\t\t</SegmentTemplate>\n");
        text.push_str("\t\t\t</Representation>\n");
        text.push_str("\t\t</AdaptationSet>\n");
    }

    /// `S` entries, merging runs of equal, contiguous durations into `r`.
    fn write_segment_timeline(&self, text: &mut String) {
        let mut i = 0;
        let mut cur_time: Option<i64> = None;
        while i < self.segments.len() {
            let segment = self.segments[i];
            let mut repeat = 0;
            while i + repeat + 1 < self.segments.len() {
                let previous = self.segments[i + repeat];
                let next = self.segments[i + repeat + 1];
                if next.duration == segment.duration
                    && next.time == previous.time + previous.duration
                {
                    repeat += 1;
                } else {
                    break;
                }
            }
            text.push_str("\t\t\t\t\t\t<S ");
            if cur_time != Some(segment.time) {
                let _ = write!(text, "t=\"{}\" ", segment.time);
            }
            let _ = write!(text, "d=\"{}\" ", segment.duration);
            if repeat > 0 {
                let _ = write!(text, "r=\"{}\" ", repeat);
            }
            text.push_str("/>\n");
            cur_time = Some(segment.time + (repeat as i64 + 1) * segment.duration);
            i += repeat + 1;
        }
    }

    fn open_segment(&mut self, start_us: i64) -> Result<()> {
        let filename = render_media_name(&self.media_pattern, self.next_number)?;
        let path = self.segment_path(&filename);
        let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_string_lossy().as_ref())?));
        let factory = find_muxer_by_name("mpegts").ok_or(Error::MuxerNotFound)?;
        let mut muxer = factory.create()?;
        muxer.write_header(&mut io, &self.streams)?;
        trace!(filename, start_us, "DASH segment opened");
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

    /// Finish the active segment, list it in the timeline and rewrite the MPD.
    fn close_segment(&mut self, io: &mut BufferedIo, end_us: i64) -> Result<()> {
        let Some(mut segment) = self.active.take() else {
            return Ok(());
        };
        segment.muxer.write_trailer(&mut segment.io)?;
        segment.io.close()?;
        // Packets arrive in decode order, so the max PTS is not a reliable
        // segment boundary; use the next segment start (or the accumulated
        // packet durations at the end), like FFmpeg's dashenc.
        let end_us = end_us.max(segment.start_us);
        let duration = end_us - segment.start_us;
        let size = std::fs::metadata(self.segment_path(&segment.filename))
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        self.media_bytes += size;
        debug!(
            filename = segment.filename,
            duration,
            packets = segment.packets,
            size,
            "DASH segment closed"
        );
        self.segments.push(SegmentEntry {
            time: segment.start_us,
            duration,
        });
        self.next_number += 1;
        self.write_manifest(io)
    }
}

impl Default for DashMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// The `AV_TIME_BASE`-based `write_time()` of `dashenc.c`: `PT[%dH][%dM]%d.%dS`.
fn write_time(text: &mut String, time_us: i64) {
    let seconds = time_us / AV_TIME_BASE as i64;
    let fractions = time_us % AV_TIME_BASE as i64;
    let minutes = seconds / 60;
    let hours = minutes / 60;
    let seconds = seconds % 60;
    let minutes = minutes % 60;
    text.push_str("PT");
    if hours > 0 {
        let _ = write!(text, "{hours}H");
    }
    if hours > 0 || minutes > 0 {
        let _ = write!(text, "{minutes}M");
    }
    let _ = write!(
        text,
        "{seconds}.{}S",
        fractions / (AV_TIME_BASE as i64 / 10)
    );
}

/// Render a DASH media template: `$Number$` and `$Number%0Nd$` are
/// substituted, every other `$...$` variable is rejected.
fn render_media_name(pattern: &str, number: u64) -> Result<String> {
    let mut name = String::with_capacity(pattern.len() + 8);
    let mut rest = pattern;
    while let Some(dollar) = rest.find('$') {
        name.push_str(&rest[..dollar]);
        let after = &rest[dollar + 1..];
        let end = after.find('$').ok_or(Error::InvalidArgument)?;
        let token = &after[..end];
        if token == "Number" {
            let _ = write!(name, "{number}");
        } else if let Some(spec) = token.strip_prefix("Number%") {
            let digits_end = spec
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(spec.len());
            if spec.as_bytes().get(digits_end) != Some(&b'd') {
                return Err(Error::InvalidArgument);
            }
            let width: usize = if digits_end == 0 {
                0
            } else {
                spec[..digits_end]
                    .parse()
                    .map_err(|_| Error::InvalidArgument)?
            };
            let _ = write!(name, "{number:0width$}");
        } else {
            return Err(Error::InvalidArgument);
        }
        rest = &after[end + 1..];
    }
    name.push_str(rest);
    Ok(name)
}

fn xml_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            _ => escaped.push(c),
        }
    }
    escaped
}

/// RFC 6381 codec strings for the codecs a MPEG-TS DASH output can carry.
fn codec_string(codec_id: CodecId) -> Option<&'static str> {
    match codec_id {
        CodecId::H264 => Some("avc1.42E01E"),
        CodecId::Hevc => Some("hvc1.1.6.L93.B0"),
        CodecId::Vp9 => Some("vp09.00.10.08"),
        CodecId::Av1 => Some("av01.0.08M.08"),
        CodecId::Mpeg1video => Some("mp1v"),
        CodecId::Mpeg2video => Some("mp2v"),
        CodecId::Mpeg4 => Some("mp4v.20.9"),
        CodecId::Aac => Some("mp4a.40.2"),
        CodecId::Mp2 => Some("mp4a.6B"),
        CodecId::Mp3 => Some("mp4a.40.34"),
        _ => None,
    }
}

impl Muxer for DashMuxer {
    fn set_output_url(&mut self, url: &str) -> Result<()> {
        self.output_url = Some(url.to_string());
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "seg_duration" => {
                let duration: f64 = value.parse().map_err(|_| Error::InvalidArgument)?;
                if !duration.is_finite() || duration <= 0.0 {
                    return Err(Error::InvalidArgument);
                }
                self.seg_duration = duration;
            }
            "media_seg_name" => {
                render_media_name(value, START_NUMBER)?;
                self.media_pattern = value.to_string();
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
        self.reference_stream = streams
            .iter()
            .position(|stream| stream.codec_params.media_type == MediaType::Video)
            .unwrap_or(0);
        self.write_manifest(io)?;
        debug!(
            streams = streams.len(),
            reference_stream = self.reference_stream,
            seg_duration = self.seg_duration,
            "DASH muxer initialized"
        );
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let stream_index = packet.stream_index;
        if stream_index >= self.streams.len() {
            return Err(Error::StreamNotFound);
        }
        let stream = &self.streams[stream_index];
        let time_base: Rational = stream.time_base;
        let media_type = stream.codec_params.media_type;
        let pts_us = (packet.pts != NOPTS_VALUE)
            .then(|| rescale_q(packet.pts, time_base, Rational::new(1, AV_TIME_BASE)));
        let duration_us = if packet.duration > 0 {
            rescale_q(packet.duration, time_base, Rational::new(1, AV_TIME_BASE))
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
                    && (pts_us - segment.start_us) as f64 >= self.seg_duration * AV_TIME_BASE as f64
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
            "DASH packet"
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
        self.write_final_manifest(io)
    }
}

struct DashMuxerFactory;

impl MuxerFactory for DashMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "dash",
            long_name: "Dynamic Adaptive Streaming over HTTP",
            extensions: "mpd",
            mime_types: "application/dash+xml",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::NODIMENSIONS),
            audio_codec: CodecId::Aac,
            video_codec: CodecId::H264,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(DashMuxer::new()))
    }
}

inventory::submit!(&DashMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;

    fn video_stream() -> Stream {
        let params = CodecParameters::new(CodecId::Mpeg1video, MediaType::Video);
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 90_000);
        stream
    }

    #[test]
    fn media_names_expand_number_templates() {
        assert_eq!(
            render_media_name("chunk-$Number$.ts", 7).unwrap(),
            "chunk-7.ts"
        );
        assert_eq!(
            render_media_name("chunk-$Number%05d$.ts", 7).unwrap(),
            "chunk-00007.ts"
        );
        assert_eq!(
            render_media_name("a-$Number%02d$-$Number$.ts", 3).unwrap(),
            "a-03-3.ts"
        );
    }

    #[test]
    fn invalid_media_templates_are_rejected() {
        assert_eq!(render_media_name("chunk.ts", 0), Ok("chunk.ts".to_string()));
        assert_eq!(
            render_media_name("chunk-$RepresentationID$.ts", 0),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            render_media_name("chunk-$Number%x$.ts", 0),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            render_media_name("chunk-$Number.ts", 0),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn options_are_applied_and_recorded() {
        let mut muxer = DashMuxer::new();
        assert_eq!(muxer.seg_duration, DEFAULT_SEG_DURATION);
        muxer.set_option("seg_duration", "2").unwrap();
        muxer
            .set_option("media_seg_name", "part-$Number$.ts")
            .unwrap();
        assert_eq!(muxer.seg_duration, 2.0);
        assert_eq!(muxer.media_pattern, "part-$Number$.ts");
        assert_eq!(
            muxer.options(),
            &[
                ("seg_duration".to_string(), "2".to_string()),
                ("media_seg_name".to_string(), "part-$Number$.ts".to_string()),
            ]
        );
        muxer.set_option("seg_duration", "4").unwrap();
        assert_eq!(muxer.options()[0].1, "4");
        assert_eq!(muxer.options().len(), 2);
    }

    #[test]
    fn invalid_options_are_rejected() {
        let mut muxer = DashMuxer::new();
        assert_eq!(
            muxer.set_option("seg_duration", "0"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_option("seg_duration", "-1"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_option("seg_duration", "x"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_option("media_seg_name", "chunk-$ext$.ts"),
            Err(Error::InvalidArgument)
        );
        assert_eq!(muxer.set_option("unknown", "1"), Err(Error::OptionNotFound));
        assert_eq!(muxer.seg_duration, DEFAULT_SEG_DURATION);
    }

    #[test]
    fn manifest_carries_the_dash_structure() {
        let mut muxer = DashMuxer::new();
        muxer.streams = vec![video_stream()];
        muxer.segments = vec![
            SegmentEntry {
                time: 0,
                duration: 2_000_000,
            },
            SegmentEntry {
                time: 2_000_000,
                duration: 2_000_000,
            },
            SegmentEntry {
                time: 4_000_000,
                duration: 1_000_000,
            },
        ];
        muxer.media_bytes = 1_000_000;
        let text = muxer.manifest_text();
        assert!(text.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"));
        assert!(text.contains("\ttype=\"static\"\n"));
        assert!(text.contains("\tmediaPresentationDuration=\"PT5.0S\"\n"));
        assert!(text.contains("\tmaxSegmentDuration=\"PT2.0S\"\n"));
        assert!(text.contains("\tminBufferTime=\"PT4.0S\">\n"));
        assert!(text.contains("\t<Period id=\"0\" start=\"PT0.0S\">\n"));
        assert!(text.contains("\t\t<AdaptationSet id=\"1\" contentType=\"video\""));
        assert!(text.contains("<Representation id=\"0\" mimeType=\"video/mp2t\" codecs=\"mp1v\""));
        assert!(text.contains("bandwidth=\"1600000\""));
        assert!(text.contains(
            "<SegmentTemplate timescale=\"1000000\" media=\"chunk-$Number%05d$.ts\" startNumber=\"1\">"
        ));
        assert!(text.contains("\t\t\t\t\t\t<S t=\"0\" d=\"2000000\" r=\"1\" />\n"));
        assert!(text.contains("\t\t\t\t\t\t<S d=\"1000000\" />\n"));
        assert!(text.ends_with("\t</Period>\n</MPD>\n"));
    }

    #[test]
    fn timeline_starts_a_new_entry_after_a_discontinuity() {
        let mut muxer = DashMuxer::new();
        muxer.segments = vec![
            SegmentEntry {
                time: 0,
                duration: 1_000_000,
            },
            SegmentEntry {
                time: 1_000_000,
                duration: 1_000_000,
            },
            SegmentEntry {
                time: 3_000_000,
                duration: 1_000_000,
            },
        ];
        let mut text = String::new();
        muxer.write_segment_timeline(&mut text);
        assert_eq!(
            text,
            "\t\t\t\t\t\t<S t=\"0\" d=\"1000000\" r=\"1\" />\n\
             \t\t\t\t\t\t<S t=\"3000000\" d=\"1000000\" />\n"
        );
    }

    #[test]
    fn segment_paths_follow_the_manifest_directory() {
        let mut muxer = DashMuxer::new();
        assert_eq!(
            muxer.segment_path("chunk-00001.ts"),
            PathBuf::from("chunk-00001.ts")
        );
        muxer.output_url = Some("/media/out/manifest.mpd".into());
        assert_eq!(
            muxer.segment_path("chunk-00001.ts"),
            PathBuf::from("/media/out/chunk-00001.ts")
        );
        muxer.output_url = Some("manifest.mpd".into());
        assert_eq!(
            muxer.segment_path("chunk-00001.ts"),
            PathBuf::from("chunk-00001.ts")
        );
    }
}
