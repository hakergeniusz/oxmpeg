#![forbid(unsafe_code)]
//! Matroska / WebM muxer, translated from FFmpeg's `libavformat/matroskaenc.c`.
//!
//! The muxer writes a complete EBML structure:
//!
//! ```text
//! EBML
//!   EBMLVersion / EBMLReadVersion / EBMLMaxIDLength / EBMLMaxSizeLength
//!   DocType / DocTypeVersion / DocTypeReadVersion
//! Segment (unknown size, patched in the trailer)
//!   SeekHead           (reserved space, filled in the trailer)
//!   Info               (TimecodeScale, MuxingApp, WritingApp, Duration)
//!   Tracks             (one TrackEntry per stream)
//!   Tags               (per-track DURATION simple tag, seekable output only)
//!   Cluster            (Timecode + SimpleBlock elements)
//!   Attachments        (one AttachedFile per attachment stream)
//!   Cues               (keyframe index, seekable output only)
//! ```
//!
//! Live / streaming output (non-seekable IO, or `live=1`) mirrors FFmpeg's
//! `is_live`/`IS_SEEKABLE` path: the Segment and every Cluster keep an
//! unknown size, blocks are written and flushed as they arrive so a reader
//! can play while the file grows, no SeekHead/Tags/Cues/Duration are
//! written, and clusters roll over at the smaller streaming limits
//! (1 second / 32 KiB instead of 5 seconds / 5 MiB).
//!
//! WebVTT subtitle packets carry cue text only. For
//! D_WEBVTT/SUBTITLES, the muxer owns FFmpeg's id/settings/text block
//! framing: the optional identifier and settings come from packet side
//! data, and the cue text comes from the packet payload.
//!
//! Level-one masters carry a CRC-32 element in Matroska mode, exactly like
//! FFmpeg's `write_crc32` option (which defaults to true for Matroska and is
//! forced off for WebM). The EBML primitives and the CRC live in `ebml`.

mod ebml;

use ebml::*;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideDataType};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, trace, warn};

/// Bytes FFmpeg reserves for the SeekHead at the start of a Segment:
/// `MAX_SEEKHEAD_ENTRIES * MAX_SEEKENTRY_SIZE + 14` with
/// `MAX_SEEKHEAD_ENTRIES = 7` and `MAX_SEEKENTRY_SIZE = 21`.
const SEEKHEAD_RESERVED_SIZE: usize = 7 * 21 + 14;
/// Length field used for the Segment and for reserved TrackEntry sizes.
const LONG_SIZE_BYTES: usize = 8;
/// Default file clock: one millisecond (1_000_000 ns per tick). This is the
/// value FFmpeg uses for WebM and for Matroska streams with modest sample
/// rates, and it matches the stream time bases used by the Oxmpeg pipeline.
const DEFAULT_TIMECODE_SCALE: i64 = 1_000_000;
/// FFmpeg's bitexact application identifiers.
const LIBAVFORMAT_IDENT: &str = "Lavf";
/// Size of a `put_ebml_void()` reservation for a double-precision duration.
const DURATION_PLACEHOLDER_SIZE: usize = 11;
/// FFmpeg's `DURATION_STRING_LENGTH` (includes the trailing NUL byte).
const DURATION_STRING_LENGTH: usize = 19;
/// A level-one CRC-32 placeholder occupies `BF 84 <4 bytes>`; the value
/// starts at byte 2.
const CRC_VALUE_OFFSET: usize = 2;
/// Start a new cluster after five seconds of file time.
const CLUSTER_TIME_LIMIT: i64 = 5000;
/// Start a new cluster after five megabytes of cluster payload.
const CLUSTER_SIZE_LIMIT: i64 = 5 * 1024 * 1024;
/// Live/streaming cluster limits, from FFmpeg's non-seekable defaults:
/// one second and 32 KiB keep latency low when the output cannot be indexed.
const LIVE_CLUSTER_TIME_LIMIT: i64 = 1000;
const LIVE_CLUSTER_SIZE_LIMIT: i64 = 32 * 1024;
/// For video, start a new cluster on a keyframe once 4 KiB have accumulated.
const VIDEO_KEYFRAME_CLUSTER_LIMIT: i64 = 4 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Matroska,
    Webm,
}

impl Mode {
    fn doctype(self) -> &'static str {
        match self {
            Mode::Matroska => "matroska",
            Mode::Webm => "webm",
        }
    }

    /// FFmpeg sets `doctype_version = 4` for Matroska (it supports
    /// SegmentUID), 2 for WebM.
    fn doctype_version(self) -> u64 {
        match self {
            Mode::Matroska => 4,
            Mode::Webm => 2,
        }
    }

    /// FFmpeg's `mkv_init()` forces `write_crc = 0` for WebM.
    fn write_crc(self) -> bool {
        self == Mode::Matroska
    }
}

/// Map a `CodecId` to its Matroska `CodecID` string. These strings come from
/// `ff_mkv_codec_tags[]` in `libavformat/matroska.c`; the WebM subset uses
/// `ff_webm_codec_tags[]`.
fn codec_id_string(codec_id: CodecId, mode: Mode) -> Option<&'static str> {
    if mode == Mode::Webm {
        return match codec_id {
            CodecId::Vp8 => Some("V_VP8"),
            CodecId::Vp9 => Some("V_VP9"),
            CodecId::Av1 => Some("V_AV1"),
            CodecId::Vorbis => Some("A_VORBIS"),
            CodecId::Opus => Some("A_OPUS"),
            CodecId::SubWebvtt => Some("D_WEBVTT/SUBTITLES"),
            _ => None,
        };
    }
    match codec_id {
        CodecId::H264 => Some("V_MPEG4/ISO/AVC"),
        CodecId::Vp8 => Some("V_VP8"),
        CodecId::Vp9 => Some("V_VP9"),
        CodecId::Av1 => Some("V_AV1"),
        CodecId::Hevc => Some("V_MPEGH/ISO/HEVC"),
        CodecId::Mpeg4 => Some("V_MPEG4/ISO/ASP"),
        CodecId::Mpeg2video => Some("V_MPEG2"),
        CodecId::Mpeg1video => Some("V_MPEG1"),
        CodecId::Mjpeg => Some("V_MJPEG"),
        CodecId::Ffv1 => Some("V_FFV1"),
        CodecId::Prores => Some("V_PRORES"),
        CodecId::Rawvideo => Some("V_UNCOMPRESSED"),
        CodecId::Aac => Some("A_AAC"),
        CodecId::Ac3 => Some("A_AC3"),
        CodecId::Opus => Some("A_OPUS"),
        CodecId::Vorbis => Some("A_VORBIS"),
        CodecId::Flac => Some("A_FLAC"),
        CodecId::Mp3 => Some("A_MPEG/L3"),
        CodecId::PcmS16be | CodecId::PcmS24be | CodecId::PcmS32be => Some("A_PCM/INT/BIG"),
        CodecId::PcmS16le | CodecId::PcmS24le | CodecId::PcmS32le | CodecId::PcmU8 => {
            Some("A_PCM/INT/LIT")
        }
        CodecId::PcmF32le | CodecId::PcmF64le => Some("A_PCM/FLOAT/IEEE"),
        CodecId::SubWebvtt => Some("D_WEBVTT/SUBTITLES"),
        CodecId::SubSrt | CodecId::SubText => Some("S_TEXT/UTF8"),
        CodecId::SubSsa => Some("S_TEXT/ASS"),
        CodecId::SubDvdSubtitle => Some("S_VOBSUB"),
        CodecId::SubDvbSubtitle => Some("S_DVBSUB"),
        CodecId::SubPgs => Some("S_HDMV/PGS"),
        _ => None,
    }
}

/// Bit depth reported in the Audio element, matching FFmpeg's
/// `av_get_bits_per_sample()` for the codecs we support.
fn bits_depth(codec_id: CodecId) -> Option<u32> {
    Some(match codec_id {
        CodecId::PcmU8 | CodecId::PcmS8 => 8,
        CodecId::PcmS16le | CodecId::PcmS16be | CodecId::PcmU16le | CodecId::PcmU16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmU24le | CodecId::PcmU24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmU32le | CodecId::PcmU32be => 32,
        CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => return None,
    })
}

/// Build FFmpeg's D_WEBVTT/SUBTITLES id/settings/text payload.
///
/// This mirrors `webm_reformat_vtt()` in FFmpeg's matroskaenc.c: the
/// identifier and settings are optional packet side data, while the packet
/// payload is cue text.
fn webvtt_block_payload(packet: &Packet) -> Vec<u8> {
    let mut payload = Vec::with_capacity(packet.data.size() + 2);
    if let Some(id) = packet
        .side_data
        .iter()
        .find(|side_data| side_data.data_type == PacketSideDataType::WebvttIdentifier)
    {
        payload.extend_from_slice(&id.data);
    }
    payload.push(b'\n');
    if let Some(settings) = packet
        .side_data
        .iter()
        .find(|side_data| side_data.data_type == PacketSideDataType::WebvttSettings)
    {
        payload.extend_from_slice(&settings.data);
    }
    payload.push(b'\n');
    payload.extend_from_slice(packet.data.data());
    payload
}

/// Per-track state, mirroring FFmpeg's `mkv_track`.
#[derive(Debug, Clone)]
struct Track {
    /// Index of the source stream in the muxer's stream list.
    stream_index: usize,
    number: u64,
    uid: u64,
    codec_id_string: &'static str,
    media_type: MediaType,
    time_base: Rational,
    sample_rate: u32,
    channels: u32,
    bit_depth: u32,
    width: u32,
    height: u32,
    extradata: Vec<u8>,
    /// Stream metadata from the muxer's `Stream` (title, language, ...):
    /// title and language go into TrackEntry, the rest into Tags.
    metadata: Metadata,
    last_timestamp: i64,
    duration: i64,
    has_cue: bool,
}

impl Track {
    fn from_stream(
        stream_index: usize,
        number: u64,
        uid: u64,
        stream: &Stream,
        mode: Mode,
    ) -> Result<Self> {
        let par = &stream.codec_params;
        let codec_id_string = codec_id_string(par.codec_id, mode).ok_or(Error::InvalidArgument)?;
        match par.media_type {
            MediaType::Video | MediaType::Audio | MediaType::Subtitle => {}
            _ => return Err(Error::InvalidArgument),
        }
        let channels = par.channel_layout.nb_channels.max(0) as u32;
        let bit_depth = bits_depth(par.codec_id)
            .or(if par.bits_per_raw_sample > 0 {
                Some(par.bits_per_raw_sample)
            } else if par.bits_per_coded_sample > 0 {
                Some(par.bits_per_coded_sample)
            } else {
                None
            })
            .unwrap_or(0);
        Ok(Self {
            stream_index,
            number,
            uid,
            codec_id_string,
            media_type: par.media_type,
            time_base: stream.time_base,
            sample_rate: par.sample_rate,
            channels,
            bit_depth,
            width: par.width,
            height: par.height,
            extradata: par.extradata.clone(),
            metadata: stream.metadata.clone(),
            last_timestamp: 0,
            duration: 0,
            has_cue: false,
        })
    }
}

/// Mime type reported in FileMimeType, mirroring FFmpeg's `get_mimetype()`:
/// the stream's `mimetype` metadata tag wins, then the codec's canonical
/// mime type.
fn attachment_mimetype(stream: &Stream) -> Option<String> {
    if let Some(mimetype) = stream.metadata.get("mimetype") {
        return Some(mimetype.to_string());
    }
    let mimetype = match stream.codec_params.codec_id {
        CodecId::Mjpeg => "image/jpeg",
        CodecId::Png => "image/png",
        CodecId::Gif => "image/gif",
        CodecId::SubText => "text/plain",
        _ => return None,
    };
    Some(mimetype.to_string())
}

/// One `AttachedFile`, mirroring the per-stream state `mkv_write_attachments()`
/// reads from an FFmpeg attachment stream.
#[derive(Debug, Clone)]
struct Attachment {
    /// Index of the source stream in the muxer's stream list.
    stream_index: usize,
    /// FileUID, shared with the track UID namespace (one UID per stream).
    uid: u64,
    filename: String,
    mimetype: String,
    /// FileDescription, from the stream's `title` metadata tag.
    description: Option<String>,
    /// FileData collected from the stream's packets, concatenated in order.
    packet_data: Vec<u8>,
    /// Whether any packet arrived; a zero-length packet still counts.
    has_packets: bool,
    /// CodecPrivate bytes, written when the stream carries no packets (the
    /// FFmpeg attachment representation keeps the file in extradata).
    extradata: Vec<u8>,
}

impl Attachment {
    fn from_stream(stream_index: usize, uid: u64, stream: &Stream) -> Result<Self> {
        // FFmpeg: "Attachment stream %d has no filename tag." -> EINVAL.
        let filename = stream
            .metadata
            .get("filename")
            .ok_or(Error::InvalidArgument)?
            .to_string();
        // FFmpeg: an attachment with no mimetype tag that cannot be deduced
        // from the codec id is EINVAL.
        let mimetype = attachment_mimetype(stream).ok_or(Error::InvalidArgument)?;
        Ok(Self {
            stream_index,
            uid,
            filename,
            mimetype,
            description: stream.metadata.get("title").map(str::to_string),
            packet_data: Vec::new(),
            has_packets: false,
            extradata: stream.codec_params.extradata.clone(),
        })
    }

    fn data(&self) -> &[u8] {
        if self.has_packets {
            &self.packet_data
        } else {
            &self.extradata
        }
    }
}

/// A cue point, mirroring FFmpeg's `mkv_cuepoint`.
#[derive(Debug, Clone)]
struct CuePoint {
    pts: i64,
    /// Index into `MatroskaMuxer::tracks` (not the stream index).
    track_index: usize,
    cluster_pos: u64,
    relative_pos: u64,
    /// CueDuration in file-clock units (subtitles only, 0 when absent).
    duration: i64,
}

/// Matroska muxer state.
struct MatroskaMuxer {
    mode: Mode,
    tracks: Vec<Track>,
    /// Attachment streams (Matroska only); written as AttachedFile elements in
    /// the trailer, once every packet has arrived.
    attachments: Vec<Attachment>,
    /// Streams whose packets are dropped: attachments in WebM mode, which
    /// FFmpeg warns about and ignores.
    ignored_streams: Vec<usize>,
    /// Effective seekability: the IO can seek and `live=1` was not
    /// requested (FFmpeg's `IS_SEEKABLE`). When false the muxer writes the
    /// live/streaming layout described in the module docs.
    seekable: bool,
    /// `live=1` was requested: stream even when the output is seekable.
    live: bool,
    timestamp_scale: i64,

    segment_content_start: u64,
    seekhead_pos: u64,
    info_pos: u64,
    tracks_pos: u64,
    tags_pos: u64,
    chapters_pos: u64,
    attachments_pos: u64,
    cues_pos: u64,
    end_pos: u64,

    info_buf: Vec<u8>,
    tracks_buf: Vec<u8>,
    tags_buf: Vec<u8>,
    cluster: Vec<u8>,
    cluster_crc_offset: Option<usize>,
    cluster_pos: u64,
    cluster_pts: i64,
    cluster_open: bool,
    /// Bytes already streamed out for the current Cluster (live mode only),
    /// tracked because `cluster` is drained after every block.
    cluster_bytes: i64,

    cues: Vec<CuePoint>,
    chapters: Vec<Chapter>,
    duration: i64,
    header_written: bool,
    /// Applied options, for introspection.
    options: Vec<(String, String)>,
    /// Container metadata (`-metadata key=value` without a stream
    /// specifier): `title` goes into Segment Info, the rest into Tags.
    metadata: Metadata,
}

impl MatroskaMuxer {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            tracks: Vec::new(),
            attachments: Vec::new(),
            ignored_streams: Vec::new(),
            seekable: false,
            live: false,
            timestamp_scale: DEFAULT_TIMECODE_SCALE,
            segment_content_start: 0,
            seekhead_pos: 0,
            info_pos: 0,
            tracks_pos: 0,
            tags_pos: 0,
            chapters_pos: 0,
            attachments_pos: 0,
            cues_pos: 0,
            end_pos: 0,
            info_buf: Vec::new(),
            tracks_buf: Vec::new(),
            tags_buf: Vec::new(),
            cluster: Vec::new(),
            cluster_crc_offset: None,
            cluster_pos: 0,
            cluster_pts: 0,
            cluster_open: false,
            cluster_bytes: 0,
            cues: Vec::new(),
            chapters: Vec::new(),
            duration: 0,
            header_written: false,
            options: Vec::new(),
            metadata: Metadata::new(),
        }
    }

    /// Rescale a timestamp from a stream's time base into the file clock.
    fn to_file_time(&self, track_index: usize, ts: i64) -> i64 {
        let Some(track) = self.tracks.get(track_index) else {
            return ts;
        };
        if track.time_base.num == 0 || track.time_base.den == 0 {
            return ts;
        }
        let file_tb = Rational::new(self.timestamp_scale as i32, 1_000_000_000);
        rescale_q(ts, track.time_base, file_tb)
    }

    /// Build the EBML header, identical to FFmpeg's `ebml_write_header()`
    /// apart from the DocType and DocTypeVersion.
    fn build_ebml_header(&self) -> Vec<u8> {
        let mut body = Vec::new();
        put_uint(&mut body, ID_EBML_VERSION, 1);
        put_uint(&mut body, ID_EBML_READ_VERSION, 1);
        put_uint(&mut body, ID_EBML_MAX_ID_LENGTH, 4);
        put_uint(&mut body, ID_EBML_MAX_SIZE_LENGTH, 8);
        put_binary(&mut body, ID_DOCTYPE, self.mode.doctype().as_bytes());
        put_uint(&mut body, ID_DOCTYPE_VERSION, self.mode.doctype_version());
        put_uint(&mut body, ID_DOCTYPE_READ_VERSION, 2);
        let mut buf = Vec::new();
        put_id(&mut buf, ID_EBML);
        put_length(&mut buf, body.len() as u64);
        buf.extend_from_slice(&body);
        buf
    }

    /// Build the Info master with a floating-point Duration element.
    /// Returns the buffer and the offset of the Duration element (FFmpeg's
    /// `mkv->duration_offset`), which is always eleven bytes long.
    ///
    /// `duration` is `None` for live output: FFmpeg's `mkv_write_info()`
    /// skips the Duration element entirely when `is_live`, and a reader
    /// treats the absent element as an unknown duration.
    fn build_info(&self, duration: Option<i64>) -> (Vec<u8>, usize) {
        let mut buf = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut buf);
        }
        put_uint(&mut buf, ID_TIMECODE_SCALE, self.timestamp_scale as u64);
        // FFmpeg's mkv_write_info() writes the container title into Info;
        // every other metadata key goes into Tags.
        if let Some(title) = self.metadata.get("title") {
            put_binary(&mut buf, ID_TITLE, title.as_bytes());
        }
        put_binary(&mut buf, ID_MUXING_APP, LIBAVFORMAT_IDENT.as_bytes());
        put_binary(&mut buf, ID_WRITING_APP, LIBAVFORMAT_IDENT.as_bytes());
        let offset = buf.len();
        if let Some(duration) = duration {
            // FFmpeg writes the duration directly in file-clock ticks.
            put_float(&mut buf, ID_DURATION, duration as f64);
        }
        (buf, offset)
    }

    /// Add a level-one CRC to a buffer built by `build_info()` / `build_tracks()`
    /// / `build_tags()` / `build_cues()`.
    fn finish_crc(buf: &mut [u8]) {
        if buf.first() == Some(&(ID_CRC32 as u8)) && buf.get(1) == Some(&0x84) {
            finalize_crc(buf, CRC_VALUE_OFFSET);
        }
    }

    /// Wrap a level-one master's children with its EBML ID and length.
    /// FFmpeg's `end_ebml_master_crc32()` writes the ID and a minimal-size
    /// vint before the buffered children.
    fn wrap_master(id: u32, body: Vec<u8>) -> Vec<u8> {
        let mut buf = Vec::with_capacity(body.len() + 8);
        put_id(&mut buf, id);
        put_length(&mut buf, body.len() as u64);
        buf.extend_from_slice(&body);
        buf
    }

    /// Build the Tracks master. FFmpeg's `start_ebml_master(pb, id, 0)`
    /// reserves eight bytes for a TrackEntry's size, so we do the same.
    fn build_tracks(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut buf);
        }
        for track in &self.tracks {
            let mut entry = Vec::new();
            put_uint(&mut entry, ID_TRACK_NUMBER, track.number);
            put_uid(&mut entry, ID_TRACK_UID, track.uid);
            put_uint(&mut entry, ID_TRACK_FLAG_LACING, 0);
            // FFmpeg's mkv_write_track(): TrackName from the stream title,
            // TrackLanguage from the stream language ("und" when absent).
            if let Some(title) = track.metadata.get("title") {
                put_binary(&mut entry, ID_TRACK_NAME, title.as_bytes());
            }
            let language = track
                .metadata
                .get("language")
                .filter(|lang| !lang.is_empty())
                .unwrap_or("und");
            put_binary(&mut entry, ID_TRACK_LANGUAGE, language.as_bytes());
            // FFmpeg's default_mode is "passthrough", so no track has
            // AV_DISPOSITION_DEFAULT; FlagDefault is explicitly cleared.
            put_uint(&mut entry, ID_TRACK_FLAG_DEFAULT, 0);
            put_binary(&mut entry, ID_CODEC_ID, track.codec_id_string.as_bytes());

            match track.media_type {
                MediaType::Video => {
                    put_uint(&mut entry, ID_TRACK_TYPE, 1);
                    let mut video = Vec::new();
                    put_uint(&mut video, ID_VIDEO_PIXEL_WIDTH, track.width as u64);
                    put_uint(&mut video, ID_VIDEO_PIXEL_HEIGHT, track.height as u64);
                    // Matroska (but not WebM) writes DisplayUnit = unknown
                    // when there is no sample aspect ratio.
                    if self.mode == Mode::Matroska {
                        put_uint(&mut video, ID_VIDEO_DISPLAY_UNIT, 0);
                    }
                    put_id(&mut entry, ID_TRACK_VIDEO);
                    put_length(&mut entry, video.len() as u64);
                    entry.extend_from_slice(&video);
                }
                MediaType::Audio => {
                    put_uint(&mut entry, ID_TRACK_TYPE, 2);
                    let mut audio = Vec::new();
                    put_uint(&mut audio, ID_AUDIO_CHANNELS, track.channels as u64);
                    put_float(
                        &mut audio,
                        ID_AUDIO_SAMPLING_FREQUENCY,
                        track.sample_rate as f64,
                    );
                    if track.bit_depth > 0 {
                        put_uint(&mut audio, ID_AUDIO_BIT_DEPTH, track.bit_depth as u64);
                    }
                    put_id(&mut entry, ID_TRACK_AUDIO);
                    put_length(&mut entry, audio.len() as u64);
                    entry.extend_from_slice(&audio);
                }
                MediaType::Subtitle => {
                    // MATROSKA_TRACK_TYPE_SUBTITLE.
                    put_uint(&mut entry, ID_TRACK_TYPE, 0x11);
                }
                _ => unreachable!("Track::from_stream only accepts video/audio/subtitle"),
            }

            // AudioSpecificConfig / AVCDecoderConfigurationRecord / AV1 OBUs
            // are carried verbatim in CodecPrivate. FFmpeg derives some of
            // these from extradata; the Oxmpeg pipeline supplies them directly.
            if !track.extradata.is_empty() {
                put_binary(&mut entry, ID_CODEC_PRIVATE, &track.extradata);
            }
            put_uint(&mut entry, ID_TRACK_MAX_BLOCK_ADDITION_ID, 0);
            if track.media_type == MediaType::Video {
                // Reserved space for an eventual HDR10+ BlockAdditionMapping.
                put_void(&mut entry, 11);
            }

            put_id(&mut buf, ID_TRACK_ENTRY);
            put_num(&mut buf, entry.len() as u64, LONG_SIZE_BYTES);
            buf.extend_from_slice(&entry);
        }
        buf
    }

    /// Build the Tags master: one DURATION simple tag per track (patched in
    /// place by the trailer) plus the container and per-stream metadata that
    /// is not written into Info/TrackEntry. The 19-byte DURATION payload
    /// keeps element sizes stable so the trailer can patch values in place.
    fn build_tags(&self) -> (Vec<u8>, Vec<usize>) {
        let mut buf = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut buf);
        }
        let mut duration_offsets = Vec::new();

        // Container metadata: one Tag without a TrackUID target
        // (mkv_write_tags()'s first mkv_write_tag() call).
        let mut global = Vec::new();
        for (key, value) in self.metadata.iter() {
            if tag_name_allowed(key, false) {
                put_simple_tag(&mut global, key, value);
            }
        }
        if !global.is_empty() {
            put_tag(&mut buf, &[], &global);
        }

        for track in &self.tracks {
            let mut targets = Vec::new();
            put_uid(&mut targets, ID_TAG_TRACK_UID, track.uid);

            let mut simple = Vec::new();
            for (key, value) in track.metadata.iter() {
                if tag_name_allowed(key, true) {
                    put_simple_tag(&mut simple, key, value);
                }
            }
            let duration_offset = put_duration_placeholder(&mut simple);

            let tag_start = buf.len();
            put_tag(&mut buf, &targets, &simple);
            let tag_body_len = id_size(ID_TARGETS)
                + length_size(targets.len() as u64)
                + targets.len()
                + simple.len();
            let absolute = tag_start
                + id_size(ID_TAG)
                + length_size(tag_body_len as u64)
                + id_size(ID_TARGETS)
                + length_size(targets.len() as u64)
                + targets.len()
                + duration_offset;
            duration_offsets.push(absolute);
        }
        (buf, duration_offsets)
    }

    /// Build the Chapters master, or an empty buffer when no chapters are
    /// configured. Mirrors FFmpeg's `mkv_write_chapters()`: times are rescaled
    /// from the chapter time base to Matroska's 1/1e9 scale, UIDs are
    /// regenerated when any chapter lacks a unique one, and the EditionEntry
    /// is flagged default outside WebM.
    fn build_chapters(&self) -> Result<Vec<u8>> {
        if self.chapters.is_empty() {
            return Ok(Vec::new());
        }
        let mut body = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut body);
        }

        let mut edition = Vec::new();
        if self.mode != Mode::Webm {
            put_uint(&mut edition, ID_EDITION_FLAG_DEFAULT, 1);
        }

        // mkv_new_chapter_ids_needed(): regenerate every UID if one is zero
        // or a duplicate.
        let create_new_ids = self
            .chapters
            .iter()
            .enumerate()
            .any(|(i, c)| c.id == 0 || self.chapters[..i].iter().any(|prev| prev.id == c.id));

        let scale = Rational::new(1, 1_000_000_000);
        for (i, chapter) in self.chapters.iter().enumerate() {
            let start = rescale_q(chapter.start, chapter.time_base, scale);
            let end = rescale_q(chapter.end, chapter.time_base, scale);
            if start < 0 || start > end || end < 0 {
                return Err(Error::InvalidData);
            }
            let uid = if create_new_ids {
                i as u64 + 1
            } else {
                chapter.id as u64
            };
            let mut atom = Vec::new();
            put_uint(&mut atom, ID_CHAPTER_UID, uid);
            put_uint(&mut atom, ID_CHAPTER_TIME_START, start as u64);
            put_uint(&mut atom, ID_CHAPTER_TIME_END, end as u64);
            let title = chapter.metadata.get("title");
            let language = chapter
                .metadata
                .get("language")
                .map(str::trim)
                .filter(|lang| !lang.is_empty());
            if title.is_some() || language.is_some() {
                let mut display = Vec::new();
                put_binary(&mut display, ID_CHAP_STRING, title.unwrap_or("").as_bytes());
                // ChapLanguage is legacy ISO 639-2 only; BCP 47 tags belong in
                // ChapLanguageBCP47 (ChapLanguageIETF), which demuxers prefer.
                // ChapLanguageBCP47 is minver=4 and not part of WebM (DocTypeVersion 2),
                // so WebM falls back to legacy "und".
                let is_iso639_2 = language.is_some_and(|lang| {
                    lang.len() == 3 && lang.bytes().all(|b| b.is_ascii_alphabetic())
                });
                match language {
                    Some(lang) if !is_iso639_2 => {
                        if self.mode == Mode::Matroska {
                            put_binary(&mut display, ID_CHAP_LANGUAGE_IETF, lang.as_bytes());
                        } else {
                            put_binary(&mut display, ID_CHAP_LANGUAGE, b"und");
                        }
                    }
                    _ => {
                        let lang = language.unwrap_or("und");
                        put_binary(&mut display, ID_CHAP_LANGUAGE, lang.as_bytes());
                    }
                }
                put_id(&mut atom, ID_CHAPTER_DISPLAY);
                put_length(&mut atom, display.len() as u64);
                atom.extend_from_slice(&display);
            }
            put_id(&mut edition, ID_CHAPTER_ATOM);
            put_length(&mut edition, atom.len() as u64);
            edition.extend_from_slice(&atom);
        }

        put_id(&mut body, ID_EDITION_ENTRY);
        put_length(&mut body, edition.len() as u64);
        body.extend_from_slice(&edition);
        Self::finish_crc(&mut body);
        Ok(Self::wrap_master(ID_CHAPTERS, body))
    }

    /// Build the Attachments master from the attachment streams, or an empty
    /// buffer when there are none. Mirrors FFmpeg's `mkv_write_attachments()`:
    /// one AttachedFile per attachment stream with FileDescription (title),
    /// FileName, FileMimeType, FileData and FileUID, wrapped in a level-one
    /// master with a CRC in Matroska mode.
    fn build_attachments(&self) -> Vec<u8> {
        if self.attachments.is_empty() {
            return Vec::new();
        }
        let mut body = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut body);
        }
        for attachment in &self.attachments {
            let mut file = Vec::new();
            if let Some(description) = &attachment.description {
                put_binary(&mut file, ID_FILE_DESCRIPTION, description.as_bytes());
            }
            put_binary(&mut file, ID_FILE_NAME, attachment.filename.as_bytes());
            put_binary(&mut file, ID_FILE_MIME_TYPE, attachment.mimetype.as_bytes());
            put_binary(&mut file, ID_FILE_DATA, attachment.data());
            put_uid(&mut file, ID_FILE_UID, attachment.uid);
            put_id(&mut body, ID_ATTACHED_FILE);
            put_length(&mut body, file.len() as u64);
            body.extend_from_slice(&file);
        }
        Self::finish_crc(&mut body);
        Self::wrap_master(ID_ATTACHMENTS, body)
    }

    /// Format FFmpeg's duration string: `%02d:%02d:%012.9f`, padded to 19
    /// bytes with the trailing NUL that FFmpeg writes.
    fn duration_string(seconds: f64) -> [u8; DURATION_STRING_LENGTH] {
        let total = seconds.max(0.0) as u64;
        let hours = total / 3600;
        let minutes = (total / 60) % 60;
        let secs = seconds - hours as f64 * 3600.0 - minutes as f64 * 60.0;
        let text = format!("{hours:02}:{minutes:02}:{secs:012.9}");
        let mut out = [0u8; DURATION_STRING_LENGTH];
        let n = text.len().min(out.len());
        out[..n].copy_from_slice(&text.as_bytes()[..n]);
        out
    }

    /// Build the SeekHead over the saved level-one element positions.
    fn build_seekhead(&self) -> Vec<u8> {
        let mut body = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut body);
        }
        let mut entries = vec![(ID_INFO, self.info_pos)];
        if self.tracks_pos != 0 {
            entries.push((ID_TRACKS, self.tracks_pos));
        }
        if self.seekable {
            entries.push((ID_TAGS, self.tags_pos));
        }
        if self.chapters_pos != 0 {
            entries.push((ID_CHAPTERS, self.chapters_pos));
        }
        if self.attachments_pos != 0 {
            entries.push((ID_ATTACHMENTS, self.attachments_pos));
        }
        if !self.cues.is_empty() {
            entries.push((ID_CUES, self.cues_pos));
        }
        for (id, pos) in entries {
            let mut seek = Vec::new();
            let mut raw_id = Vec::new();
            put_id(&mut raw_id, id);
            put_binary(&mut seek, ID_SEEK_ID, &raw_id);
            put_uint(
                &mut seek,
                ID_SEEK_POSITION,
                pos.saturating_sub(self.segment_content_start),
            );
            put_id(&mut body, ID_SEEK);
            put_length(&mut body, seek.len() as u64);
            body.extend_from_slice(&seek);
        }
        Self::finish_crc(&mut body);

        let mut buf = Vec::new();
        put_id(&mut buf, ID_SEEKHEAD);
        put_length(&mut buf, body.len() as u64);
        buf.extend_from_slice(&body);
        let current = buf.len();
        if current < SEEKHEAD_RESERVED_SIZE {
            put_void(&mut buf, SEEKHEAD_RESERVED_SIZE - current);
        }
        buf
    }

    /// Flush the current Cluster into `io`, finalizing its size and CRC.
    fn flush_cluster(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.cluster_open {
            return Ok(());
        }
        if !self.seekable {
            // Live Cluster: it was opened with an unknown size and its
            // children were already streamed out, so ending it only means
            // stopping here. The next Cluster element (or EOF) terminates
            // it for the reader.
            self.drain_cluster(io)?;
            io.flush()?;
            self.cluster_open = false;
            self.cluster_bytes = 0;
            return Ok(());
        }
        if self.cluster_crc_offset.take().is_some() {
            Self::finish_crc(&mut self.cluster);
        }
        let payload_len = self.cluster.len();
        self.cluster_pos = io.tell()?;
        let mut header = Vec::new();
        put_id(&mut header, ID_CLUSTER);
        put_length(&mut header, payload_len as u64);
        io.write_bytes(&header)?;
        io.write_bytes(&self.cluster)?;
        self.cluster_open = false;
        self.cluster.clear();
        trace!(
            cluster_pos = self.cluster_pos,
            payload_len, "cluster flushed"
        );
        Ok(())
    }

    /// Start a fresh Cluster for a packet at `ts`.
    fn start_cluster(&mut self, ts: i64) {
        self.cluster.clear();
        self.cluster_bytes = 0;
        if !self.seekable {
            // Unknown-size Cluster, streamed block by block so a reader can
            // play while the file grows. No CRC: it covers the whole Cluster
            // payload, which is only known once the Cluster ends.
            self.cluster_crc_offset = None;
            put_id(&mut self.cluster, ID_CLUSTER);
            put_unknown_size(&mut self.cluster, LONG_SIZE_BYTES);
        } else {
            self.cluster_crc_offset = if self.mode.write_crc() {
                Some(CRC_VALUE_OFFSET)
            } else {
                None
            };
            if self.cluster_crc_offset.is_some() {
                put_crc_placeholder(&mut self.cluster);
            }
        }
        let cluster_ts = ts.max(0);
        put_uint(&mut self.cluster, ID_CLUSTER_TIMECODE, cluster_ts as u64);
        self.cluster_pts = cluster_ts;
        self.cluster_open = true;
    }

    /// Live mode: append the buffered Cluster bytes to the output. The
    /// Cluster has an unknown size, so its children are simply written in
    /// order; the caller flushes the IO afterwards.
    fn drain_cluster(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.cluster.is_empty() {
            io.write_bytes(&self.cluster)?;
            self.cluster_bytes += self.cluster.len() as i64;
            self.cluster.clear();
        }
        Ok(())
    }

    /// Write a SimpleBlock (or a BlockGroup for subtitle durations) into the
    /// current Cluster buffer. Returns the block's offset from the start of
    /// the Cluster content, used by CueRelativePosition.
    ///
    /// `duration` is in file-clock units. Subtitles with a duration are
    /// written as a BlockGroup with an explicit BlockDuration, mirroring
    /// `mkv_write_block()` in FFmpeg.
    fn write_block(
        &mut self,
        packet: &Packet,
        track_index: usize,
        ts: i64,
        keyframe: bool,
        duration: i64,
    ) -> u64 {
        let track = &self.tracks[track_index];
        let relative_pos = self.cluster.len() as u64;
        // The WebM spec requires WebVTT blocks to be BlockGroups even
        // without a duration, so mkv_write_packet_internal() forces them.
        let is_webvtt = track.codec_id_string == "D_WEBVTT/SUBTITLES";
        let webvtt_payload = is_webvtt.then(|| webvtt_block_payload(packet));
        let data = webvtt_payload
            .as_deref()
            .unwrap_or_else(|| packet.data.data());

        let mut block = Vec::new();
        put_num(&mut block, track.number, 1);
        // Blocks carry a signed 16-bit offset from the Cluster timecode.
        block.extend_from_slice(&((ts - self.cluster_pts) as i16).to_be_bytes());

        if (duration > 0 && track.media_type == MediaType::Subtitle) || is_webvtt {
            // A Block inside a BlockGroup has no keyframe flag, only the
            // lacing bits, so the flags byte is zero.
            block.push(0);
            block.extend_from_slice(data);
            let mut group = Vec::new();
            put_id(&mut group, ID_BLOCK);
            put_length(&mut group, block.len() as u64);
            group.extend_from_slice(&block);
            if duration > 0 {
                put_sint(&mut group, ID_BLOCK_DURATION, duration);
            }
            put_id(&mut self.cluster, ID_BLOCK_GROUP);
            put_length(&mut self.cluster, group.len() as u64);
            self.cluster.extend_from_slice(&group);
        } else {
            block.push(if keyframe { 0x80 } else { 0x00 });
            block.extend_from_slice(data);
            put_id(&mut self.cluster, ID_SIMPLE_BLOCK);
            put_length(&mut self.cluster, block.len() as u64);
            self.cluster.extend_from_slice(&block);
        }

        relative_pos
    }

    /// Bind newly created cue points to the Cluster just flushed.
    fn bind_cues_to_cluster(&mut self) {
        let cluster_pos = self.cluster_pos;
        for cue in self.cues.iter_mut().rev() {
            if cue.cluster_pos != 0 {
                break;
            }
            cue.cluster_pos = cluster_pos;
        }
    }

    /// Build the Cues master from the recorded keyframe positions.
    fn build_cues(&self) -> Vec<u8> {
        let mut body = Vec::new();
        if self.mode.write_crc() {
            put_crc_placeholder(&mut body);
        }
        let mut cues = self.cues.clone();
        cues.sort_by_key(|c| (c.pts, c.cluster_pos, c.track_index));
        let mut i = 0;
        while i < cues.len() {
            let group_pts = cues[i].pts;
            let group_cluster = cues[i].cluster_pos;
            let mut point = Vec::new();
            put_uint(&mut point, ID_CUE_TIME, group_pts.max(0) as u64);
            let mut j = i;
            while j < cues.len() && cues[j].pts == group_pts && cues[j].cluster_pos == group_cluster
            {
                let cue = &cues[j];
                let mut positions = Vec::new();
                put_uint(
                    &mut positions,
                    ID_CUE_TRACK,
                    self.tracks[cue.track_index].number,
                );
                put_uint(
                    &mut positions,
                    ID_CUE_CLUSTER_POSITION,
                    cue.cluster_pos.saturating_sub(self.segment_content_start),
                );
                if cue.relative_pos > 0 {
                    put_uint(&mut positions, ID_CUE_RELATIVE_POSITION, cue.relative_pos);
                }
                if cue.duration > 0 {
                    put_uint(&mut positions, ID_CUE_DURATION, cue.duration as u64);
                }
                put_id(&mut point, ID_CUE_TRACK_POSITION);
                put_length(&mut point, positions.len() as u64);
                point.extend_from_slice(&positions);
                j += 1;
            }
            put_id(&mut body, ID_POINT_ENTRY);
            put_length(&mut body, point.len() as u64);
            body.extend_from_slice(&point);
            i = j;
        }
        Self::finish_crc(&mut body);
        let mut buf = Vec::new();
        put_id(&mut buf, ID_CUES);
        put_length(&mut buf, body.len() as u64);
        buf.extend_from_slice(&body);
        buf
    }
}

/// Append one SimpleTag (Name + String) to `buf`, normalizing the name like
/// FFmpeg's `mkv_write_simpletag()`: uppercase, spaces become underscores.
fn put_simple_tag(buf: &mut Vec<u8>, key: &str, value: &str) {
    let name: String = key
        .chars()
        .map(|c| match c {
            ' ' => '_',
            c => c.to_ascii_uppercase(),
        })
        .collect();
    let mut payload = Vec::new();
    put_binary(&mut payload, ID_TAG_NAME, name.as_bytes());
    put_binary(&mut payload, ID_TAG_STRING, value.as_bytes());
    put_id(buf, ID_SIMPLE_TAG);
    put_length(buf, payload.len() as u64);
    buf.extend_from_slice(&payload);
}

/// Append a DURATION SimpleTag whose string is a 19-byte placeholder for the
/// trailer to patch. Returns the placeholder's offset within `buf`.
fn put_duration_placeholder(buf: &mut Vec<u8>) -> usize {
    let mut payload = Vec::new();
    put_binary(&mut payload, ID_TAG_NAME, b"DURATION");
    put_id(&mut payload, ID_TAG_STRING);
    put_num(&mut payload, DURATION_STRING_LENGTH as u64, 1);
    let local = payload.len();
    payload.resize(payload.len() + DURATION_STRING_LENGTH, 0);
    put_id(buf, ID_SIMPLE_TAG);
    put_length(buf, payload.len() as u64);
    let start = buf.len();
    buf.extend_from_slice(&payload);
    start + local
}

/// Append a Tag master with the given Targets payload and already-wrapped
/// SimpleTags.
fn put_tag(buf: &mut Vec<u8>, targets: &[u8], simple_tags: &[u8]) {
    let mut tag = Vec::new();
    put_id(&mut tag, ID_TARGETS);
    put_length(&mut tag, targets.len() as u64);
    tag.extend_from_slice(targets);
    tag.extend_from_slice(simple_tags);
    put_id(buf, ID_TAG);
    put_length(buf, tag.len() as u64);
    buf.extend_from_slice(&tag);
}

/// FFmpeg's `mkv_check_tag_name()`: keys already carried by Info or
/// TrackEntry are not repeated as Tags.
fn tag_name_allowed(name: &str, track_target: bool) -> bool {
    let name = name.to_ascii_lowercase();
    !matches!(
        name.as_str(),
        "title" | "stereo_mode" | "creation_time" | "encoding_tool" | "duration"
    ) && !(track_target && name == "language")
}

impl Muxer for MatroskaMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        self.seekable = io.is_seekable() && !self.live;
        self.tracks.clear();
        self.attachments.clear();
        self.ignored_streams.clear();
        self.attachments_pos = 0;
        // FFmpeg numbers tracks densely (only non-attachment streams get a
        // TrackNumber) while every stream keeps a UID equal to its index + 1
        // in bitexact mode.
        let mut track_number = 0u64;
        for (index, stream) in streams.iter().enumerate() {
            let uid = index as u64 + 1;
            if stream.codec_params.media_type == MediaType::Attachment {
                if self.mode == Mode::Webm {
                    // FFmpeg: "Stream %d will be ignored as WebM doesn't
                    // support attachments."
                    warn!(stream_index = index, "ignoring attachment in WebM output");
                    self.ignored_streams.push(index);
                } else {
                    self.attachments
                        .push(Attachment::from_stream(index, uid, stream)?);
                }
                continue;
            }
            track_number += 1;
            self.tracks.push(Track::from_stream(
                index,
                track_number,
                uid,
                stream,
                self.mode,
            )?);
        }

        io.write_bytes(&self.build_ebml_header())?;
        let mut segment_header = Vec::new();
        put_id(&mut segment_header, ID_SEGMENT);
        put_unknown_size(&mut segment_header, LONG_SIZE_BYTES);
        io.write_bytes(&segment_header)?;
        self.segment_content_start = io.tell()?;

        if self.seekable {
            let mut reserved = Vec::new();
            put_void(&mut reserved, SEEKHEAD_RESERVED_SIZE);
            self.seekhead_pos = self.segment_content_start;
            io.write_bytes(&reserved)?;
        }

        // A seekable output gets an eleven-byte Duration placeholder that the
        // trailer patches. Live output has no known duration yet, and a
        // Duration of 0 would tell a player the stream is empty, so the
        // element is omitted (`Duration: unknown`, as in FFmpeg's is_live).
        let header_duration = self.seekable.then_some(0);
        let (mut info, _) = self.build_info(header_duration);
        Self::finish_crc(&mut info);
        self.info_buf = Self::wrap_master(ID_INFO, info);
        self.info_pos = io.tell()?;
        io.write_bytes(&self.info_buf)?;

        // FFmpeg skips the Tracks element when every stream is an attachment
        // (mkv_write_tracks: nb_attachments == nb_streams).
        self.tracks_pos = 0;
        if !self.tracks.is_empty() {
            let mut tracks = self.build_tracks();
            Self::finish_crc(&mut tracks);
            self.tracks_buf = Self::wrap_master(ID_TRACKS, tracks);
            self.tracks_pos = io.tell()?;
            io.write_bytes(&self.tracks_buf)?;
        }

        if self.seekable {
            let (mut tags, _) = self.build_tags();
            Self::finish_crc(&mut tags);
            self.tags_buf = Self::wrap_master(ID_TAGS, tags);
            self.tags_pos = io.tell()?;
            io.write_bytes(&self.tags_buf)?;
        }

        self.end_pos = io.tell()?;
        self.header_written = true;
        debug!(
            mode = self.mode.doctype(),
            streams = streams.len(),
            tracks = self.tracks.len(),
            attachments = self.attachments.len(),
            timecode_scale = self.timestamp_scale,
            "Matroska header written"
        );
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::Bug);
        }
        let stream_index = packet.stream_index;
        if self.ignored_streams.contains(&stream_index) {
            return Ok(());
        }
        // Attachment data is not a block: collect it for the Attachments
        // element written in the trailer.
        if let Some(attachment) = self
            .attachments
            .iter_mut()
            .find(|a| a.stream_index == stream_index)
        {
            attachment.packet_data.extend_from_slice(packet.data.data());
            attachment.has_packets = true;
            return Ok(());
        }
        let Some(track_index) = self
            .tracks
            .iter()
            .position(|t| t.stream_index == stream_index)
        else {
            return Err(Error::StreamNotFound);
        };
        let ts = self.to_file_time(track_index, packet.pts);
        if ts == i64::MIN || ts == i64::MAX {
            return Err(Error::InvalidArgument);
        }
        let media_type = self.tracks[track_index].media_type;
        // FFmpeg treats every subtitle block as a keyframe
        // (mkv_write_packet_internal).
        let keyframe = media_type == MediaType::Subtitle || packet.flags.contains(PacketFlags::KEY);
        let has_video = self.tracks.iter().any(|t| t.media_type == MediaType::Video);

        if self.cluster_open {
            let delta = ts - self.cluster_pts;
            let cluster_len = self.cluster_bytes + self.cluster.len() as i64;
            let time_limit = if self.seekable {
                CLUSTER_TIME_LIMIT
            } else {
                LIVE_CLUSTER_TIME_LIMIT
            };
            let size_limit = if self.seekable {
                CLUSTER_SIZE_LIMIT
            } else {
                LIVE_CLUSTER_SIZE_LIMIT
            };
            let too_late = !(-32768..32768).contains(&delta);
            let too_long = delta > time_limit;
            let too_big = cluster_len > size_limit;
            let video_keyframe = media_type == MediaType::Video
                && keyframe
                && cluster_len > VIDEO_KEYFRAME_CLUSTER_LIMIT;
            if too_late || too_long || too_big || video_keyframe {
                self.flush_cluster(io)?;
                self.bind_cues_to_cluster();
            }
        }
        if !self.cluster_open {
            self.start_cluster(ts);
            if !self.seekable {
                // Emit the Cluster ID, unknown size and Timecode right away.
                self.drain_cluster(io)?;
            }
        }

        let duration = self.to_file_time(track_index, packet.duration);
        let duration = if duration > 0 { duration } else { 0 };
        let relative_pos = self.write_block(packet, track_index, ts, keyframe, duration);
        if !self.seekable {
            // Stream the block immediately and flush the IO: a reader
            // consuming the growing file sees every packet as soon as it
            // was muxed.
            self.drain_cluster(io)?;
            io.flush()?;
        }
        self.tracks[track_index].last_timestamp = ts;
        let end = ts.saturating_add(duration);
        self.tracks[track_index].duration = self.tracks[track_index].duration.max(end);
        self.duration = self.duration.max(end);

        // FFmpeg indexes every video and subtitle keyframe; for files
        // without video it indexes just the first keyframe of each track.
        let needs_cue = keyframe
            && self.seekable
            && (media_type == MediaType::Video
                || media_type == MediaType::Subtitle
                || (!has_video && !self.tracks[track_index].has_cue));
        if needs_cue {
            self.tracks[track_index].has_cue = true;
            self.cues.push(CuePoint {
                pts: ts,
                track_index,
                cluster_pos: 0, // patched when the Cluster is flushed
                relative_pos,
                // CueDuration lets a player keep a subtitle cue on screen
                // until it ends; FFmpeg only sets it for subtitles.
                duration: if media_type == MediaType::Subtitle {
                    duration
                } else {
                    0
                },
            });
        }
        trace!(
            stream_index,
            ts, duration, keyframe, "Matroska block written"
        );
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.header_written {
            return Err(Error::Bug);
        }
        self.flush_cluster(io)?;
        self.bind_cues_to_cluster();

        // Chapters go out in the trailer, before Cues, exactly like
        // mkv_write_chapters() in FFmpeg. The SeekHead entry for them is
        // added when the SeekHead is rewritten below.
        let chapters = self.build_chapters()?;
        if !chapters.is_empty() {
            self.chapters_pos = io.tell()?;
            io.write_bytes(&chapters)?;
        }

        // Attachments follow, like FFmpeg's mkv_write_attachments() (which
        // runs right after the chapters). Attachment data arrives as packets,
        // so it can only be written now, in the trailer.
        let attachments = self.build_attachments();
        if !attachments.is_empty() {
            self.attachments_pos = io.tell()?;
            io.write_bytes(&attachments)?;
        }

        if !self.seekable {
            // Live output cannot be patched: the Segment and the last
            // Cluster keep their unknown sizes, blocks were already
            // streamed out, and FFmpeg likewise omits the SeekHead, Tags,
            // Cues and Duration for non-seekable output.
            io.flush()?;
            return Ok(());
        }

        // Rebuild Info with the final duration, then write the Cues element.
        let (mut info, duration_offset) = self.build_info(Some(self.duration));
        debug_assert_eq!(info.len() - duration_offset, DURATION_PLACEHOLDER_SIZE);
        Self::finish_crc(&mut info);
        self.info_buf = Self::wrap_master(ID_INFO, info);

        let (mut tags, durations) = self.build_tags();
        for (i, track) in self.tracks.iter().enumerate() {
            if let Some(&offset) = durations.get(i) {
                let seconds = track.duration as f64 * (self.timestamp_scale as f64 / 1e9);
                let text = Self::duration_string(seconds);
                tags[offset..offset + DURATION_STRING_LENGTH].copy_from_slice(&text);
            }
        }
        Self::finish_crc(&mut tags);
        self.tags_buf = Self::wrap_master(ID_TAGS, tags);

        self.cues_pos = io.tell()?;
        let cues = self.build_cues();
        io.write_bytes(&cues)?;
        let end_pos = io.tell()?;
        self.end_pos = end_pos;

        let seekhead = self.build_seekhead();
        if seekhead.len() != SEEKHEAD_RESERVED_SIZE {
            warn!(
                actual = seekhead.len(),
                expected = SEEKHEAD_RESERVED_SIZE,
                "SeekHead reserved region size mismatch"
            );
        }

        io.flush()?;

        // Segment size as an eight-byte vint.
        let mut segment_size = Vec::new();
        put_num(
            &mut segment_size,
            end_pos.saturating_sub(self.segment_content_start),
            LONG_SIZE_BYTES,
        );
        io.seek(self.segment_content_start - LONG_SIZE_BYTES as u64)?;
        io.write_bytes(&segment_size)?;

        io.seek(self.seekhead_pos)?;
        io.write_bytes(&seekhead)?;
        io.seek(self.info_pos)?;
        io.write_bytes(&self.info_buf)?;
        if self.tracks_pos != 0 {
            io.seek(self.tracks_pos)?;
            io.write_bytes(&self.tracks_buf)?;
        }
        io.seek(self.tags_pos)?;
        io.write_bytes(&self.tags_buf)?;

        io.seek(end_pos)?;
        io.flush()?;
        debug!(
            end_pos,
            segment_size = end_pos - self.segment_content_start,
            "Matroska trailer written"
        );
        Ok(())
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        if key != "live" {
            // Unknown keys are ignored, like the trait's default.
            return Ok(());
        }
        self.live = match value {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => return Err(Error::InvalidArgument),
        };
        self.options.retain(|(k, _)| k != key);
        self.options.push((key.to_string(), value.to_string()));
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

// --- Factory registrations ------------------------------------------------

struct MatroskaMuxerFactory;

impl MuxerFactory for MatroskaMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "matroska",
            long_name: "Matroska",
            extensions: "mkv",
            mime_types: "video/x-matroska",
            flags: OutputFormatFlags::GLOBALHEADER
                .union(OutputFormatFlags::VARIABLE_FPS)
                .union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::Vorbis,
            video_codec: CodecId::H264,
            // FFmpeg's matroska muxer declares ASS as its default subtitle
            // codec (`ff_matroska_muxer.p.subtitle_codec`).
            subtitle_codec: CodecId::SubSsa,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MatroskaMuxer::new(Mode::Matroska)))
    }
}

struct WebmMuxerFactory;

impl MuxerFactory for WebmMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "webm",
            long_name: "WebM",
            extensions: "webm",
            mime_types: "video/webm",
            flags: OutputFormatFlags::GLOBALHEADER
                .union(OutputFormatFlags::VARIABLE_FPS)
                .union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::Opus,
            video_codec: CodecId::Vp9,
            // FFmpeg's webm muxer declares WebVTT as its default subtitle
            // codec (`ff_webm_muxer.p.subtitle_codec`).
            subtitle_codec: CodecId::SubWebvtt,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MatroskaMuxer::new(Mode::Webm)))
    }
}

inventory::submit!(&MatroskaMuxerFactory as &dyn MuxerFactory);
inventory::submit!(&WebmMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::packet::PacketSideData;
    use oxmpeg_format::io::IoContext;

    use super::*;

    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
        seekable: bool,
    }

    impl MemoryIo {
        fn new(seekable: bool) -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    shared: Arc::clone(&shared),
                    pos: 0,
                    seekable,
                },
                shared,
            )
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let shared = self.shared.lock().unwrap();
            let remaining = shared.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut shared = self.shared.lock().unwrap();
            let end = self.pos + buf.len();
            if end > shared.len() {
                shared.resize(end, 0);
            }
            shared[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            assert!(self.seekable, "seek on non-seekable MemoryIo");
            let shared = self.shared.lock().unwrap();
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => shared.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }
    }

    fn audio_stream(codec_id: CodecId, rate: u32, channels: i32) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = rate;
        params.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::unspec(channels);
        params.bits_per_raw_sample = 16;
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 1000);
        stream
    }

    fn video_stream(codec_id: CodecId, w: u32, h: u32) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Video);
        params.width = w;
        params.height = h;
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 1000);
        stream
    }

    fn subtitle_stream(codec_id: CodecId, extradata: &[u8]) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
        params.extradata = extradata.to_vec();
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 1000);
        stream
    }

    /// An attachment stream as the demuxer exposes it: the file bytes in
    /// extradata plus filename/mimetype metadata.
    fn attachment_stream(codec_id: CodecId, filename: &str, mimetype: &str, data: &[u8]) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Attachment);
        params.extradata = data.to_vec();
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 1000);
        stream.metadata.set("filename", filename);
        stream.metadata.set("mimetype", mimetype);
        stream
    }

    fn write_file(
        mode: Mode,
        streams: &[Stream],
        packets: &[(usize, i64, i64, &[u8], bool)],
        seekable: bool,
    ) -> Vec<u8> {
        write_file_with_options(mode, streams, packets, seekable, false)
    }

    fn write_file_with_options(
        mode: Mode,
        streams: &[Stream],
        packets: &[(usize, i64, i64, &[u8], bool)],
        seekable: bool,
        live: bool,
    ) -> Vec<u8> {
        let (io, shared) = MemoryIo::new(seekable);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MatroskaMuxer::new(mode);
        if live {
            muxer.set_option("live", "1").unwrap();
        }
        muxer.write_header(&mut io, streams).unwrap();
        for &(index, pts, duration, payload, key) in packets {
            let mut packet = Packet::from_slice(payload);
            packet.stream_index = index;
            packet.pts = pts;
            packet.dts = pts;
            packet.duration = duration;
            if key {
                packet.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    /// Count Cluster elements in `bytes` (their ID is unique enough for the
    /// small payloads used here).
    fn count_clusters(bytes: &[u8]) -> usize {
        bytes
            .windows(4)
            .filter(|w| *w == [0x1f, 0x43, 0xb6, 0x75])
            .count()
    }

    /// Every Cluster must be written with an unknown size in streaming mode:
    /// `1F 43 B6 75` followed by the eight-byte unknown vint.
    fn assert_clusters_unknown_size(bytes: &[u8]) {
        let id = [0x1f, 0x43, 0xb6, 0x75];
        let unknown = [0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        let mut found = 0;
        for window in bytes.windows(12) {
            if window[..4] == id {
                assert_eq!(
                    &window[4..12],
                    &unknown,
                    "Cluster at {found} does not use an unknown size"
                );
                found += 1;
            }
        }
        assert!(found > 0, "no Cluster found");
    }

    #[test]
    fn ebml_header_matches_ffmpeg_layout() {
        let bytes = write_file(
            Mode::Matroska,
            &[audio_stream(CodecId::PcmS16le, 8000, 1)],
            &[],
            true,
        );
        assert_eq!(&bytes[..4], &[0x1a, 0x45, 0xdf, 0xa3], "EBML header ID");
        assert_eq!(bytes[4], 0xa3, "EBML header size is 35");
        assert_eq!(&bytes[5..9], &[0x42, 0x86, 0x81, 0x01]);
        assert_eq!(&bytes[9..13], &[0x42, 0xf7, 0x81, 0x01]);
        assert_eq!(&bytes[13..17], &[0x42, 0xf2, 0x81, 0x04]);
        assert_eq!(&bytes[17..21], &[0x42, 0xf3, 0x81, 0x08]);
        assert_eq!(&bytes[21..24], &[0x42, 0x82, 0x88]);
        assert_eq!(&bytes[24..32], b"matroska");
        assert_eq!(&bytes[32..36], &[0x42, 0x87, 0x81, 0x04]);
        assert_eq!(&bytes[36..40], &[0x42, 0x85, 0x81, 0x02]);
        assert_eq!(&bytes[40..44], &[0x18, 0x53, 0x80, 0x67], "Segment ID");
        // The trailer patches the reserved eight-byte size field.
        let size = u64::from_be_bytes(bytes[44..52].try_into().unwrap());
        assert_eq!(size >> 56, 1, "eight-byte vint marker");
        assert_eq!((size & 0x00ff_ffff_ffff_ffff) as usize, bytes.len() - 52);
    }

    #[test]
    fn segment_size_is_patched() {
        let bytes = write_file(
            Mode::Matroska,
            &[audio_stream(CodecId::PcmS16le, 8000, 1)],
            &[(0, 0, 25, b"abc", true)],
            true,
        );
        let size = u64::from_be_bytes(bytes[44..52].try_into().unwrap());
        assert_eq!(size >> 56, 1, "eight-byte vint marker");
        assert_eq!((size & ((1u64 << 56) - 1)) as usize, bytes.len() - 52);
    }

    #[test]
    fn info_has_timecode_scale_and_duration() {
        let bytes = write_file(
            Mode::Matroska,
            &[audio_stream(CodecId::PcmS16le, 8000, 1)],
            &[(0, 0, 25, b"abc", true)],
            true,
        );
        assert!(
            bytes
                .windows(7)
                .any(|w| w == [0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40])
        );
        assert!(
            bytes
                .windows(11)
                .any(|w| w[..3] == [0x44, 0x89, 0x88] && w[3..] == 25.0f64.to_be_bytes())
        );
    }

    #[test]
    fn codec_ids_for_required_codecs() {
        let cases = [
            (CodecId::H264, "V_MPEG4/ISO/AVC"),
            (CodecId::Vp9, "V_VP9"),
            (CodecId::Av1, "V_AV1"),
            (CodecId::Aac, "A_AAC"),
            (CodecId::PcmS16le, "A_PCM/INT/LIT"),
            (CodecId::PcmF32le, "A_PCM/FLOAT/IEEE"),
        ];
        for (codec_id, expected) in cases {
            let stream = if matches!(codec_id, CodecId::H264 | CodecId::Vp9 | CodecId::Av1) {
                video_stream(codec_id, 640, 360)
            } else {
                audio_stream(codec_id, 48000, 2)
            };
            let bytes = write_file(Mode::Matroska, &[stream], &[], true);
            assert!(
                bytes
                    .windows(expected.len())
                    .any(|w| w == expected.as_bytes()),
                "missing CodecID {expected} for {codec_id:?}"
            );
        }
    }

    #[test]
    fn simple_block_layout() {
        let payload = [0x11, 0x22, 0x33, 0x44];
        let bytes = write_file(
            Mode::Webm,
            &[video_stream(CodecId::Vp9, 32, 16)],
            &[(0, 0, 33, &payload, true)],
            true,
        );
        let marker = [
            0xa3, 0x88, 0x81, // SimpleBlock id, size 8, track 1
            0x00, 0x00, // relative timestamp
            0x80, // keyframe flag
        ];
        let pos = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .unwrap();
        assert_eq!(&bytes[pos + marker.len()..pos + marker.len() + 4], &payload);
    }

    #[test]
    fn webvtt_payload_uses_ffmpeg_id_settings_text_layout() {
        let mut packet = Packet::from_slice(b"Hello\nworld");
        packet.side_data = vec![
            PacketSideData {
                data_type: PacketSideDataType::WebvttIdentifier,
                data: b"cue-1".to_vec(),
            },
            PacketSideData {
                data_type: PacketSideDataType::WebvttSettings,
                data: b"align:start".to_vec(),
            },
        ];
        assert_eq!(
            webvtt_block_payload(&packet),
            b"cue-1\nalign:start\nHello\nworld"
        );

        let plain = Packet::from_slice(b"Hello\nworld");
        assert_eq!(webvtt_block_payload(&plain), b"\n\nHello\nworld");
    }

    /// Subtitle packets with a duration are BlockGroups: a Block with a
    /// zero flags byte (no keyframe bit), a BlockDuration child, and a
    /// CueDuration in the index.
    #[test]
    fn subtitle_blockgroup_layout() {
        let bytes = write_file(
            Mode::Matroska,
            &[subtitle_stream(CodecId::SubSrt, &[])],
            &[(0, 0, 1000, b"Hello", true)],
            true,
        );
        assert!(bytes.windows(11).any(|w| w == b"S_TEXT/UTF8"));
        assert!(bytes.windows(3).any(|w| w == [0x83, 0x81, 0x11]));
        // BlockGroup size 15 = Block (11) + BlockDuration (4).
        let group = [
            0xa0, 0x8f, // BlockGroup, size 15
            0xa1, 0x89, // Block, size 9
            0x81, // track 1
            0x00, 0x00, // relative timestamp 0
            0x00, // flags: no keyframe bit in a Block
            b'H', b'e', b'l', b'l', b'o', // payload
            0x9b, 0x82, 0x03, 0xe8, // BlockDuration 1000
        ];
        assert!(
            bytes.windows(group.len()).any(|w| w == group),
            "missing BlockGroup/Block/BlockDuration layout"
        );
        // The cue point for the subtitle carries the same duration.
        assert!(bytes.windows(4).any(|w| w == [0xb2, 0x82, 0x03, 0xe8]));
    }

    #[test]
    fn webm_has_no_crc_and_uses_webm_doctype() {
        let bytes = write_file(
            Mode::Webm,
            &[video_stream(CodecId::Vp9, 16, 16)],
            &[(0, 0, 40, b"frame", true)],
            true,
        );
        assert_eq!(&bytes[24..28], b"webm");
        assert!(!bytes.windows(6).any(|w| w[0] == 0xbf && w[1] == 0x84));
    }

    #[test]
    fn non_seekable_output_has_unknown_segment_size_and_no_cues() {
        let bytes = write_file(
            Mode::Matroska,
            &[audio_stream(CodecId::PcmS16le, 8000, 1)],
            &[(0, 0, 25, b"abc", true)],
            false,
        );
        assert_eq!(
            &bytes[44..52],
            &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]
        );
        assert!(!bytes.windows(4).any(|w| w == [0x1c, 0x53, 0xbb, 0x6b]));
    }

    #[test]
    fn multiple_clusters_for_large_timestamp_jump() {
        let bytes = write_file(
            Mode::Webm,
            &[video_stream(CodecId::Vp9, 16, 16)],
            &[(0, 0, 40, b"a", true), (0, 100_000, 40, b"b", true)],
            true,
        );
        let cluster_id = [0x1f, 0x43, 0xb6, 0x75];
        assert_eq!(bytes.windows(4).filter(|w| *w == cluster_id).count(), 2);
    }

    /// Non-seekable output uses the live layout: every Cluster is written
    /// with an unknown size and its blocks are streamed immediately.
    #[test]
    fn non_seekable_output_streams_unknown_size_clusters() {
        let bytes = write_file(
            Mode::Webm,
            &[audio_stream(CodecId::Opus, 48000, 2)],
            &[(0, 0, 25, b"abc", true), (0, 25, 25, b"def", true)],
            false,
        );
        assert_clusters_unknown_size(&bytes);
        assert!(!bytes.windows(4).any(|w| w == [0x1c, 0x53, 0xbb, 0x6b]));
    }

    /// `live=1` forces the streaming layout even on a seekable output:
    /// unknown Segment/Cluster sizes, no SeekHead, Tags, Cues or Duration.
    #[test]
    fn live_option_forces_streaming_layout_on_seekable_output() {
        let bytes = write_file_with_options(
            Mode::Webm,
            &[video_stream(CodecId::Vp9, 16, 16)],
            &[(0, 0, 40, b"frame", true), (0, 40, 40, b"more", true)],
            true,
            true,
        );
        // Segment size field: the eight-byte unknown vint (the EBML header
        // length differs between DocTypes, so locate the Segment ID).
        let segment_id = [0x18, 0x53, 0x80, 0x67];
        let pos = bytes
            .windows(4)
            .position(|w| w == segment_id)
            .expect("Segment ID");
        assert_eq!(
            &bytes[pos + 4..pos + 12],
            &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
            "Segment keeps its unknown size"
        );
        assert_clusters_unknown_size(&bytes);
        assert!(
            !bytes.windows(4).any(|w| w == [0x1c, 0x53, 0xbb, 0x6b]),
            "live output must not contain Cues"
        );
        assert!(
            !bytes.windows(4).any(|w| w == [0x11, 0x4d, 0x9b, 0x74]),
            "live output must not contain a SeekHead"
        );
        assert!(
            !bytes.windows(2).any(|w| w == [0x44, 0x89]),
            "live output must not contain a Duration"
        );
    }

    /// In streaming mode every block is flushed as soon as it is muxed, so a
    /// reader of the growing output sees each packet without a trailer.
    #[test]
    fn live_output_is_readable_packet_by_packet() {
        let (io, shared) = MemoryIo::new(false);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MatroskaMuxer::new(Mode::Webm);
        muxer
            .write_header(&mut io, &[video_stream(CodecId::Vp9, 16, 16)])
            .unwrap();
        // SimpleBlock id, one-byte size (36 | marker = 0xA4), track 1.
        let block_marker = [0xa3, 0xa4, 0x81];
        let mut last_len = 0;
        for i in 0..4usize {
            let mut packet = Packet::from_slice(&[0x55; 32]);
            packet.stream_index = 0;
            packet.pts = i as i64 * 10;
            packet.dts = i as i64 * 10;
            packet.duration = 10;
            packet.flags = PacketFlags::KEY;
            muxer.write_packet(&mut io, &packet).unwrap();
            let snapshot = shared.lock().unwrap().clone();
            assert!(
                snapshot.len() > last_len,
                "packet {i} was not flushed to the sink"
            );
            last_len = snapshot.len();
            let blocks = snapshot
                .windows(block_marker.len())
                .filter(|w| *w == block_marker)
                .count();
            assert_eq!(blocks, i + 1, "packet {i} is not readable yet");
        }
        muxer.write_trailer(&mut io).unwrap();
        assert!(shared.lock().unwrap().len() >= last_len);
    }

    /// Streaming clusters roll over at FFmpeg's smaller non-seekable limits
    /// (32 KiB / one second) instead of the 5 MiB / five seconds used for
    /// seekable output.
    #[test]
    fn live_clusters_roll_at_streaming_limits() {
        let payload = [0x42u8; 8 * 1024];
        let by_size = write_file(
            Mode::Webm,
            &[audio_stream(CodecId::Opus, 48000, 2)],
            &[
                (0, 0, 25, &payload, true),
                (0, 25, 25, &payload, true),
                (0, 50, 25, &payload, true),
                (0, 75, 25, &payload, true),
                (0, 100, 25, &payload, true),
            ],
            false,
        );
        assert!(
            count_clusters(&by_size) > 1,
            "32 KiB of blocks must start a new streaming cluster"
        );

        let by_time = write_file(
            Mode::Webm,
            &[audio_stream(CodecId::Opus, 48000, 2)],
            &[
                (0, 0, 25, b"a", true),
                (0, 2_000, 25, b"b", true),
                (0, 4_000, 25, b"c", true),
            ],
            false,
        );
        assert_eq!(
            count_clusters(&by_time),
            3,
            "blocks two seconds apart must each start a new streaming cluster"
        );
    }

    #[test]
    fn live_option_parsing() {
        let mut muxer = MatroskaMuxer::new(Mode::Webm);
        muxer.set_option("live", "1").unwrap();
        assert!(muxer.live);
        assert_eq!(muxer.options(), &[("live".to_string(), "1".to_string())]);
        muxer.set_option("live", "0").unwrap();
        assert!(!muxer.live);
        assert!(matches!(
            muxer.set_option("live", "banana"),
            Err(Error::InvalidArgument)
        ));
        // Unknown keys are ignored like the trait's default.
        muxer.set_option("no_such_option", "1").unwrap();
    }

    /// An attachment stream is not a track: it becomes one AttachedFile in
    /// the Attachments element (written in the trailer) with FileName,
    /// FileMimeType, FileData and FileUID, and no TrackEntry is written for
    /// it.
    #[test]
    fn attachment_stream_is_written_to_attachments() {
        let data = b"OTTO\x00 fake font bytes \x01\x02\x03";
        let bytes = write_file(
            Mode::Matroska,
            &[
                audio_stream(CodecId::PcmS16le, 8000, 1),
                attachment_stream(CodecId::None, "font.ttf", "font/ttf", data),
            ],
            &[(0, 0, 25, b"abc", true)],
            true,
        );
        // Attachments level-one master (0x1941A469). The SeekHead entry also
        // carries the ID, so take the last occurrence: the element itself.
        let attachments = [0x19, 0x41, 0xa4, 0x69];
        let pos = bytes
            .windows(4)
            .rposition(|w| w == attachments)
            .expect("missing Attachments element");
        let after = &bytes[pos..];
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x46, 0x6e, 0x88]);
        expected.extend_from_slice(b"font.ttf");
        assert!(
            after.windows(expected.len()).any(|w| w == expected),
            "missing FileName font.ttf"
        );
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x46, 0x60, 0x88]);
        expected.extend_from_slice(b"font/ttf");
        assert!(
            after.windows(expected.len()).any(|w| w == expected),
            "missing FileMimeType font/ttf"
        );
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x46, 0x5c, 0x99]);
        expected.extend_from_slice(data);
        assert!(
            after.windows(expected.len()).any(|w| w == expected),
            "missing FileData payload"
        );
        // FileUID is a fixed eight-byte UID; the attachment is stream 1.
        assert!(
            after
                .windows(11)
                .any(|w| w == [0x46, 0xae, 0x88, 0, 0, 0, 0, 0, 0, 0, 2]),
            "missing FileUID for stream 1"
        );
    }

    /// With only attachment streams FFmpeg writes no Tracks element
    /// (mkv_write_tracks returns early when nb_attachments == nb_streams).
    #[test]
    fn attachment_only_file_has_no_tracks_element() {
        let bytes = write_file(
            Mode::Matroska,
            &[attachment_stream(
                CodecId::None,
                "a.bin",
                "application/octet-stream",
                b"x",
            )],
            &[],
            true,
        );
        assert!(
            !bytes.windows(4).any(|w| w == [0x16, 0x54, 0xae, 0x6b]),
            "Tracks must be omitted when every stream is an attachment"
        );
        assert!(bytes.windows(4).any(|w| w == [0x19, 0x41, 0xa4, 0x69]));
    }

    /// Attachment packets are collected into FileData in order; when packets
    /// arrive they win over the extradata fallback.
    #[test]
    fn attachment_packets_become_file_data() {
        let bytes = write_file(
            Mode::Matroska,
            &[
                audio_stream(CodecId::PcmS16le, 8000, 1),
                attachment_stream(CodecId::None, "font.ttf", "font/ttf", b"extradata"),
            ],
            &[
                (0, 0, 25, b"abc", true),
                (1, 0, 0, b"part-1 ", false),
                (1, 0, 0, b"part-2", false),
            ],
            true,
        );
        let pos = bytes
            .windows(4)
            .rposition(|w| w == [0x19, 0x41, 0xa4, 0x69])
            .unwrap();
        let after = &bytes[pos..];
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x46, 0x5c, 0x8d]);
        expected.extend_from_slice(b"part-1 part-2");
        assert!(
            after.windows(expected.len()).any(|w| w == expected),
            "FileData must concatenate the attachment packets"
        );
        assert!(
            !after.windows(9).any(|w| w == b"extradata".as_slice()),
            "packet data must win over extradata"
        );
    }

    /// WebM has no attachments: FFmpeg warns and ignores the stream, and so
    /// do we - its packets are dropped instead of becoming blocks.
    #[test]
    fn webm_ignores_attachment_streams() {
        let payload = b"ATTACHMENT-PAYLOAD";
        let bytes = write_file(
            Mode::Webm,
            &[
                video_stream(CodecId::Vp9, 16, 16),
                attachment_stream(CodecId::None, "font.ttf", "font/ttf", payload),
            ],
            &[(0, 0, 40, b"frame", true), (1, 0, 0, payload, false)],
            true,
        );
        assert!(!bytes.windows(4).any(|w| w == [0x19, 0x41, 0xa4, 0x69]));
        assert!(
            !bytes
                .windows(payload.len())
                .any(|w| w == payload.as_slice()),
            "attachment packet must be dropped in WebM output"
        );
        assert!(bytes.windows(5).any(|w| w == b"frame".as_slice()));
    }

    /// FFmpeg rejects an attachment without a filename tag (EINVAL).
    #[test]
    fn attachment_without_filename_is_rejected() {
        let params = CodecParameters::new(CodecId::None, MediaType::Attachment);
        let stream = Stream::new(0, params);
        let (io, _) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MatroskaMuxer::new(Mode::Matroska);
        assert!(matches!(
            muxer.write_header(&mut io, &[stream]),
            Err(Error::InvalidArgument)
        ));
    }

    /// An attachment with no mimetype tag is only accepted when the codec
    /// implies one, mirroring FFmpeg's get_mimetype().
    #[test]
    fn attachment_mimetype_falls_back_to_codec() {
        let mut params = CodecParameters::new(CodecId::Mjpeg, MediaType::Attachment);
        params.extradata = b"jpeg".to_vec();
        let mut stream = Stream::new(0, params);
        stream.metadata.set("filename", "cover.jpg");
        let (io, shared) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MatroskaMuxer::new(Mode::Matroska);
        muxer.write_header(&mut io, &[stream]).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let bytes = shared.lock().unwrap().clone();
        let mut needle = vec![0x46, 0x60, 0x8a];
        needle.extend_from_slice(b"image/jpeg");
        assert!(bytes.windows(needle.len()).any(|w| w == needle));
    }

    fn mux_chapter_bytes(title: Option<&str>, language: Option<&str>) -> Vec<u8> {
        mux_chapter_bytes_mode(Mode::Matroska, CodecId::PcmS16le, title, language)
    }

    fn mux_chapter_bytes_mode(
        mode: Mode,
        codec: CodecId,
        title: Option<&str>,
        language: Option<&str>,
    ) -> Vec<u8> {
        let (io, shared) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MatroskaMuxer::new(mode);
        let streams = [audio_stream(codec, 8000, 1)];
        muxer.write_header(&mut io, &streams).unwrap();

        let mut chapter = Chapter::new(1, Rational::new(1, 1000), 0, 1000);
        if let Some(title) = title {
            chapter.metadata.set("title", title);
        }
        if let Some(lang) = language {
            chapter.metadata.set("language", lang);
        }
        muxer.set_chapters(&[chapter]).unwrap();

        let mut packet = Packet::from_slice(b"audio");
        packet.stream_index = 0;
        packet.pts = 0;
        packet.dts = 0;
        packet.duration = 1;
        packet.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &packet).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    /// Collect ChapterDisplay payloads from the chapter masters only.
    fn chapter_display_elements(bytes: &[u8]) -> Vec<Vec<u8>> {
        fn walk(buf: &[u8], out: &mut Vec<Vec<u8>>) {
            let mut pos = 0;
            while pos < buf.len() {
                let Some(id_len) =
                    (1..=4).find(|n| pos + n <= buf.len() && (buf[pos] & (0x80 >> (n - 1))) != 0)
                else {
                    break;
                };
                let mut id = 0u32;
                for &b in &buf[pos..pos + id_len] {
                    id = (id << 8) | u32::from(b);
                }
                let size_start = pos + id_len;
                if size_start >= buf.len() {
                    break;
                }
                let first = buf[size_start];
                let mut size_len = 1;
                while size_len <= 8 && (first & (0x80 >> (size_len - 1))) == 0 {
                    size_len += 1;
                }
                if size_len > 8 || size_start + size_len > buf.len() {
                    break;
                }
                let mut size = usize::from(first) & (0xFFusize >> size_len);
                for &b in &buf[size_start + 1..size_start + size_len] {
                    size = (size << 8) | usize::from(b);
                }
                let data_start = size_start + size_len;
                let data_end = data_start.saturating_add(size).min(buf.len());
                let payload = &buf[data_start..data_end];
                if id == ID_CHAPTER_DISPLAY {
                    out.push(payload.to_vec());
                }
                if matches!(
                    id,
                    ID_SEGMENT | ID_CHAPTERS | ID_EDITION_ENTRY | ID_CHAPTER_ATOM
                ) {
                    walk(payload, out);
                }
                pos = data_end;
            }
        }

        let mut out = Vec::new();
        walk(bytes, &mut out);
        out
    }

    fn display_children(display: &[u8]) -> Vec<(u32, String)> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < display.len() {
            let id_len = (1..=4)
                .find(|n| display[pos] & (0x80 >> (n - 1)) != 0)
                .unwrap();
            let mut id = 0u32;
            for &b in &display[pos..pos + id_len] {
                id = (id << 8) | u32::from(b);
            }
            let size_start = pos + id_len;
            let first = display[size_start];
            let mut size_len = 1;
            while size_len <= 8 && (first & (0x80 >> (size_len - 1))) == 0 {
                size_len += 1;
            }
            let mut size = usize::from(first) & (0xFFusize >> size_len);
            for &b in &display[size_start + 1..size_start + size_len] {
                size = (size << 8) | usize::from(b);
            }
            let data_start = size_start + size_len;
            out.push((
                id,
                String::from_utf8(display[data_start..data_start + size].to_vec()).unwrap(),
            ));
            pos = data_start + size;
        }
        out
    }

    #[test]
    fn chapter_language_preserved_or_defaults_to_und() {
        let with_lang = mux_chapter_bytes(Some("Intro"), Some("pol"));
        let mut expected_pol = Vec::new();
        put_binary(&mut expected_pol, ID_CHAP_LANGUAGE, b"pol");
        assert!(
            with_lang
                .windows(expected_pol.len())
                .any(|w| w == expected_pol),
            "chapter language metadata should be preserved"
        );

        let without_lang = mux_chapter_bytes(Some("Intro"), None);
        let mut expected_und = Vec::new();
        put_binary(&mut expected_und, ID_CHAP_LANGUAGE, b"und");
        assert!(
            without_lang
                .windows(expected_und.len())
                .any(|w| w == expected_und),
            "missing chapter language should fall back to und"
        );
    }

    #[test]
    fn chapter_bcp47_language_uses_chap_language_ietf() {
        for tag in ["en-US", "zh-Hant"] {
            let bytes = mux_chapter_bytes(Some("Intro"), Some(tag));
            let displays = chapter_display_elements(&bytes);
            assert_eq!(displays.len(), 1);
            let children = display_children(&displays[0]);
            assert_eq!(
                children,
                vec![
                    (ID_CHAP_STRING, "Intro".to_string()),
                    (ID_CHAP_LANGUAGE_IETF, tag.to_string()),
                ]
            );
            let mut ietf_element = Vec::new();
            put_binary(&mut ietf_element, ID_CHAP_LANGUAGE_IETF, tag.as_bytes());
            assert!(bytes.windows(ietf_element.len()).any(|w| w == ietf_element));
            let mut legacy_wrong = Vec::new();
            put_binary(&mut legacy_wrong, ID_CHAP_LANGUAGE, tag.as_bytes());
            assert!(
                !bytes
                    .windows(legacy_wrong.len())
                    .any(|w| w == legacy_wrong.as_slice()),
                "BCP 47 tag must never appear inside legacy 0x437C"
            );
        }
    }

    #[test]
    fn chapter_language_only_writes_chapter_display_and_iso639_2_stays_legacy() {
        let bytes = mux_chapter_bytes(None, Some("en-US"));
        let displays = chapter_display_elements(&bytes);
        assert_eq!(
            displays.len(),
            1,
            "language-only chapter needs ChapterDisplay"
        );
        let children = display_children(&displays[0]);
        assert_eq!(
            children,
            vec![
                (ID_CHAP_STRING, String::new()),
                (ID_CHAP_LANGUAGE_IETF, "en-US".to_string()),
            ]
        );

        for tag in ["pol", "POL", "und"] {
            let bytes = mux_chapter_bytes(None, Some(tag));
            let displays = chapter_display_elements(&bytes);
            assert_eq!(displays.len(), 1);
            let children = display_children(&displays[0]);
            assert_eq!(
                children,
                vec![
                    (ID_CHAP_STRING, String::new()),
                    (ID_CHAP_LANGUAGE, tag.to_string()),
                ]
            );
        }

        let without_title_or_lang = mux_chapter_bytes(None, None);
        assert!(chapter_display_elements(&without_title_or_lang).is_empty());
    }

    #[test]
    fn chapter_webm_mode_never_writes_ietf_and_falls_back_to_und() {
        let bytes = mux_chapter_bytes_mode(Mode::Webm, CodecId::Vp8, Some("Scene"), Some("en-US"));
        let displays = chapter_display_elements(&bytes);
        assert_eq!(displays.len(), 1);
        assert_eq!(
            display_children(&displays[0]),
            vec![
                (ID_CHAP_STRING, "Scene".to_string()),
                (ID_CHAP_LANGUAGE, "und".to_string()),
            ]
        );
        assert!(
            !bytes
                .windows(4)
                .any(|w| w == ID_CHAP_LANGUAGE_IETF.to_be_bytes().as_slice())
        );
    }

    #[test]
    fn chapter_empty_or_whitespace_language_treated_as_missing() {
        for lang in ["", "   "] {
            let bytes = mux_chapter_bytes(Some("Intro"), Some(lang));
            let children = display_children(&chapter_display_elements(&bytes)[0]);
            assert_eq!(
                children,
                vec![
                    (ID_CHAP_STRING, "Intro".to_string()),
                    (ID_CHAP_LANGUAGE, "und".to_string()),
                ]
            );
        }
    }

    #[test]
    fn factories_registered() {
        assert_eq!(
            oxmpeg_format::registry::find_muxer_by_name("matroska")
                .map(|f| f.descriptor().extensions),
            Some("mkv")
        );
        assert_eq!(
            oxmpeg_format::registry::find_muxer_by_name("webm").map(|f| f.descriptor().extensions),
            Some("webm")
        );
    }
}
