#![forbid(unsafe_code)]
// oxmpeg-cli — FFmpeg-style command-line interface.
//
// Supports:
//   oxmpeg-cli -i input.mp4                              (probe, like ffprobe)
//   oxmpeg-cli -i input.mp4 output.wav                   (transcode)
//   oxmpeg-cli -i input.mp4 -c:v av1 output.mp4          (transcode with codec selection)
//   oxmpeg-cli -i input.mp4 -c copy -y output.mkv        (remux, bit-exact)
//   oxmpeg-cli -i a.mp4 -i b.mp4 -map 1:v:0 -c copy out.mkv (multi-input mapping)
//   oxmpeg-cli -i stereo.wav -map_channel 0.0.0 out0.wav (extract one audio channel)
//   oxmpeg-cli -i in.mp4 -filter_complex '[0:v]hflip[v]' -map '[v]' out.mp4
//   oxmpeg-cli -ss 1 -t 2 -vf hflip -i input.mp4 out.mp4 (time window + filters)
//   oxmpeg-cli -f rawvideo -pix_fmt yuv420p -s 64x48 -framerate 30 -i in.yuv -c:v h264 -b:v 100k out.h264 (encode raw YUV)
//   oxmpeg-cli -f rawvideo -pix_fmt yuv420p -s 64x48 -framerate 30 -i in.yuv -c:v hevc -b:v 300k -f hevc out.hevc
//   oxmpeg-cli -codecs / -formats                        (list registered codecs/formats)
//
// Reference: FFmpeg fftools/ffmpeg_opt.c option table, opt_map() and
// opt_filter_complex(), fftools/cmdutils.c parse_time(),
// fftools/ffmpeg_filter.c graph setup.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::time::{Duration, Instant};

// Ensure inventory registrations are linked in.
use mjpeg_native as _;
use oxmpeg_aac_oxideav as _;
use oxmpeg_ac3_oxideav as _;
use oxmpeg_ass_oxideav as _;
use oxmpeg_bsf_aac_adtstoasc as _;
use oxmpeg_bsf_av1_metadata as _;
use oxmpeg_bsf_extract_extradata as _;
use oxmpeg_bsf_h264_mp4toannexb as _;
use oxmpeg_bsf_hevc_mp4toannexb as _;
use oxmpeg_bsf_vp9_superframe as _;
use oxmpeg_codec_aac as _;
use oxmpeg_codec_adpcm as _;
use oxmpeg_codec_bmp as _;
use oxmpeg_codec_flac_native as _;
use oxmpeg_codec_gif as _;
use oxmpeg_codec_h264 as _;
use oxmpeg_codec_hevc as _;
use oxmpeg_codec_hevc_cabac as _;
use oxmpeg_codec_hevc_dsp as _;
use oxmpeg_codec_hevc_ps as _;
use oxmpeg_codec_hevc_refs as _;
use oxmpeg_codec_mjpeg as _;
use oxmpeg_codec_movtext as _;
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_codec_mpegvideo as _;
use oxmpeg_codec_pcm as _;
use oxmpeg_codec_pgs as _;
use oxmpeg_codec_png as _;
use oxmpeg_codec_speex as _;
use oxmpeg_codec_tiff as _;
use oxmpeg_codec_vp8 as _;
use oxmpeg_codec_vp9 as _;
use oxmpeg_codec_wavpack as _;
use oxmpeg_codec_webp as _;
use oxmpeg_encoder_aac as _;
use oxmpeg_encoder_flac as _;
use oxmpeg_encoder_h264 as _;
use oxmpeg_encoder_hevc as _;
use oxmpeg_encoder_mp2 as _;
use oxmpeg_encoder_mp3 as _;
use oxmpeg_ffv1_oxideav as _;
use oxmpeg_filter as _;
use oxmpeg_filter_colorspace as _;
use oxmpeg_filter_copy as _;
use oxmpeg_filter_crop as _;
use oxmpeg_filter_fade as _;
use oxmpeg_filter_format as _;
use oxmpeg_filter_fps as _;
use oxmpeg_filter_graph as _;
use oxmpeg_filter_hflip as _;
use oxmpeg_filter_hue as _;
use oxmpeg_filter_pad as _;
use oxmpeg_filter_setpts as _;
use oxmpeg_filter_transpose as _;
use oxmpeg_filter_vflip as _;
use oxmpeg_filter_volume as _;
use oxmpeg_format_ac3 as _;
use oxmpeg_format_adts as _;
use oxmpeg_format_adts_mux as _;
use oxmpeg_format_aiff as _;
use oxmpeg_format_asf_demux as _;
use oxmpeg_format_asf_mux as _;
use oxmpeg_format_au as _;
use oxmpeg_format_avi_demux as _;
use oxmpeg_format_bmp as _;
use oxmpeg_format_caf as _;
use oxmpeg_format_concat as _;
use oxmpeg_format_dash as _;
use oxmpeg_format_ffmetadata as _;
use oxmpeg_format_flac as _;
use oxmpeg_format_flv_demux as _;
use oxmpeg_format_flv_mux as _;
use oxmpeg_format_gif as _;
use oxmpeg_format_h264 as _;
use oxmpeg_format_hevc as _;
use oxmpeg_format_hls as _;
use oxmpeg_format_ivf as _;
use oxmpeg_format_ivf_mux as _;
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mjpeg_demux as _;
use oxmpeg_format_mjpeg_mux as _;
use oxmpeg_format_mp2_mux as _;
use oxmpeg_format_mp3_demux as _;
use oxmpeg_format_mp3_mux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_mpegps as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_mpegts_mux as _;
use oxmpeg_format_mxf as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_png as _;
use oxmpeg_format_rawvideo as _;
use oxmpeg_format_subtitle_demux as _;
use oxmpeg_format_subtitle_mux as _;
use oxmpeg_format_sup_demux as _;
use oxmpeg_format_tiff as _;
use oxmpeg_format_voc as _;
use oxmpeg_format_wav as _;
use oxmpeg_format_webm as _;
use oxmpeg_format_webp as _;
use oxmpeg_format_wv as _;
use oxmpeg_h264_rusty as _;
use oxmpeg_h265_oxideav as _;
use oxmpeg_mpeg4_oxideav as _;
use oxmpeg_opus_enc as _;
use oxmpeg_prores_oxideav as _;
use oxmpeg_rav1d as _;
use oxmpeg_rav1e as _;
use oxmpeg_sub_image_oxideav as _;
use oxmpeg_subtitle_oxideav as _;
use oxmpeg_symphonia as _;
use oxmpeg_vorbis_enc as _;
use vp9_native as _;

use oxmpeg_codec::bitstream_filter::create_initialized_bitstream_filter_with_options;
use oxmpeg_codec::decoder::{Decoder, DecoderBuilder};
use oxmpeg_codec::descriptor::CodecProperties;
use oxmpeg_codec::encoder::{CodecFlags, Encoder, EncoderBuilder};
use oxmpeg_codec::registry as codec_registry;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::color_primaries::ColorPrimaries;
use oxmpeg_core::color_trc::ColorTransferCharacteristic;
use oxmpeg_core::disposition::Disposition;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{ColorRange, ColorSpace, Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, Rounding, reduce, rescale_q, rescale_q_rnd};
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_filter_graph::{
    FilterFormat, FilterLinkConfig, Graph, can_convert_pixel_format, find_filter_by_name,
};
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{Chapter, SeekFlags, Stream};
use oxmpeg_format::io::Interrupt;
use oxmpeg_format::registry as format_registry;
use tracing::{debug, warn};

// ---------------------------------------------------------------------------
// Codec-private option validation (issue #365)
// ---------------------------------------------------------------------------

/// FFmpeg options that oxmpeg does not implement. Rejected with a clear,
/// option-naming error instead of being silently swallowed as codec-private
/// options (issue #365).
const KNOWN_UNIMPLEMENTED_OPTIONS: &[&str] =
    &["ac", "re", "progress", "itsoffset", "stream_loop", "aspect"];

/// Codec-private option keys that at least one registered encoder or adapter
/// actually reads via `CodecOptions::get`. Anything else reaching the catch-all
/// parser arm is rejected instead of being silently ignored.
const KNOWN_CODEC_OPTIONS: &[&str] = &[
    // Shared / multi-codec.
    "maxrate",
    "bufsize",
    "vbv_maxrate",
    "vbv_bufsize",
    "bitrate",
    "target_bitrate",
    "framerate",
    "fps",
    "qp",
    "crf",
    "preset",
    "threads",
    "q:v",
    "q:a",
    "qscale",
    "two_pass",
    "pass",
    "passlogfile",
    "application",
    "frame_size",
    "bitrate_mode",
    "cbr",
    "vbr",
    "dtx",
    "fec",
    "packet_loss",
    // H.264 encoder / adapters.
    "interlaced",
    "intra",
    "i4x4",
    "i8x8",
    "i8x8_rd",
    "pcm_fallback",
    "p8x8",
    "p8x8_sub",
    "p16x8",
    "b8x8",
    "b16x8",
    "b_l1",
    "b16mix",
    "b8dir",
    "b_weight",
    "p_weight",
    "direct",
    "deblock",
    "deblock_alpha",
    "deblock_beta",
    "deblock_auto",
    "gop",
    "keyint",
    "intra_refresh",
    "intra_refresh_period",
    "bframes",
    "refs_max",
    "b_qp_offset",
    "b_pyramid",
    "entropy",
    "crf_mode",
    "rc_alpha",
    "rc_unit",
    // HEVC encoder / adapters.
    "ctu_size",
    "max_cu_depth",
    "deblock_tc",
    "deblock_search",
    "anchor_qp",
    "intra_part",
    "intra_rd",
    "i_qp_offset",
    "mode",
    "me_subpel",
    // WebP animated encoder (oxmpeg-codec-webp anim_encoder).
    "loop",
    "loop_count",
    "background",
    // DVD subtitle decoder (oxmpeg-codec-dvdsub).
    "ifo_palette",
    "palette",
    // MPEG-4.
    "inverse-transform",
    // VP8 / VP9.
    "multi_ref",
    "loop_filter",
    "tx_select",
    "tx_lambda_pct",
    "rd_lambda",
    "sb_size",
    "part_rd",
    "inter",
    "adapt",
    "golden_interval",
    // FLAC / PNG / MJPEG / RAV1E.
    "lpc_type",
    "ch_mode",
    "lpc_coeff_precision",
    "exact_rice_parameters",
    "prediction_order_method",
    "compression_level",
    "filter",
    "quality",
    "huffman",
    "intra_dc_precision",
    "speed",
    "quantizer",
    "min-keyint",
    "tiles",
];

mod probe;

// ---------------------------------------------------------------------------
// Parsed CLI options
// ---------------------------------------------------------------------------

/// Where an option appeared. FFmpeg's `OPT_INPUT` / `OPT_OUTPUT` flags decide
/// which file an option applies to; with one input, anything before `-i` is an
/// input option and anything after it is an output option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionScope {
    Input(usize),
    Output,
    Global,
}

/// One recognized option, kept so scoping is observable and testable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedOption {
    pub scope: OptionScope,
    pub key: String,
    pub value: String,
}

/// `-map [-]file_id[:stream_specifier]` stream selector, or a labelled
/// `-filter_complex` output link such as `[v]` (FFmpeg opt_map(),
/// fftools/ffmpeg_opt.c:562).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MapTarget {
    /// The Nth video stream of the given input file.
    Video { file: usize, index: u32 },
    /// The Nth audio stream of the given input file.
    Audio { file: usize, index: u32 },
    /// The Nth subtitle stream of the given input file.
    Subtitle { file: usize, index: u32 },
    /// A bare file id: the default (first video, audio and subtitle) streams.
    All { file: usize },
    /// A labelled output of `-filter_complex`, e.g. `[v]`.
    Label(String),
}

impl MapTarget {
    /// Input file index for stream-based maps, `None` for filter labels.
    pub fn file(&self) -> Option<usize> {
        match self {
            MapTarget::Video { file, .. }
            | MapTarget::Audio { file, .. }
            | MapTarget::Subtitle { file, .. }
            | MapTarget::All { file } => Some(*file),
            MapTarget::Label(_) => None,
        }
    }
}

/// Stream specifier of a metadata option, e.g. `a:0` in `-metadata:s:a:0`.
///
/// Subset of FFmpeg's `avformat_match_stream_specifier()`
/// (libavformat/avformat.c): a media type letter and an optional index. The
/// index counts streams of that type when a type is given (`a:0` is the first
/// audio stream) and is the global stream index otherwise.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamSpec {
    /// Media type letter: `v`, `a`, `s`, `d` or `t`; `None` matches every type.
    pub media_type: Option<MediaType>,
    /// Index among the streams of that type, or the global index without one.
    pub index: Option<u32>,
}

impl StreamSpec {
    /// Whether this specifier matches the stream at `position` in `streams`.
    pub fn matches(&self, streams: &[Stream], position: usize) -> bool {
        let Some(stream) = streams.get(position) else {
            return false;
        };
        if let Some(media_type) = self.media_type
            && stream.codec_params.media_type != media_type
        {
            return false;
        }
        match self.index {
            None => true,
            Some(n) => match self.media_type {
                // `a:0` is the first audio stream, like check_stream_specifier().
                Some(media_type) => {
                    streams[..=position]
                        .iter()
                        .filter(|s| s.codec_params.media_type == media_type)
                        .count()
                        == n as usize + 1
                }
                // A bare index is FFmpeg's `st->index`.
                None => stream.index == n as usize,
            },
        }
    }
}

/// Target (or source) of a metadata option, from FFmpeg's `parse_meta_type()`:
/// `[g|s[:stream_spec]|c[:index]|p[:index]]`, empty meaning global.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataSpec {
    /// `g` or no specifier: the format context's metadata.
    Global,
    /// `s[:stream_spec]`: stream metadata.
    Stream(StreamSpec),
    /// `c[:index]`: chapter metadata (index defaults to 0).
    Chapter(Option<usize>),
    /// `p[:index]`: program metadata (index defaults to 0).
    Program(Option<usize>),
}

impl MetadataSpec {
    /// Parse one specifier without its leading `:`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (kind, rest) = match spec.split_once(':') {
            Some((kind, rest)) => (kind, Some(rest)),
            None => (spec, None),
        };
        match kind {
            "" | "g" => {
                if rest.is_some() {
                    return Err(format!("Invalid metadata specifier '{spec}'"));
                }
                Ok(MetadataSpec::Global)
            }
            "s" => Ok(MetadataSpec::Stream(parse_stream_spec(rest.unwrap_or(""))?)),
            "c" | "p" => {
                let index = match rest {
                    None | Some("") => None,
                    Some(text) => Some(
                        text.parse::<usize>()
                            .map_err(|_| format!("Invalid metadata specifier '{spec}'"))?,
                    ),
                };
                if kind == "c" {
                    Ok(MetadataSpec::Chapter(index))
                } else {
                    Ok(MetadataSpec::Program(index))
                }
            }
            other => Err(format!("Invalid metadata type '{other}'")),
        }
    }
}

/// Parse a stream specifier (`[v|a|s|d|t][:index]`) used after `s`.
fn parse_stream_spec(spec: &str) -> Result<StreamSpec, String> {
    if spec.is_empty() {
        return Ok(StreamSpec::default());
    }
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() > 2 {
        return Err(format!("Invalid stream specifier '{spec}'"));
    }
    let media_type = match parts[0] {
        "" => None,
        "v" => Some(MediaType::Video),
        "a" => Some(MediaType::Audio),
        "s" => Some(MediaType::Subtitle),
        "d" => Some(MediaType::Data),
        "t" => Some(MediaType::Attachment),
        other => return Err(format!("Invalid stream specifier '{other}'")),
    };
    let index = match parts.get(1) {
        None => None,
        Some(text) => Some(
            text.parse::<u32>()
                .map_err(|_| format!("Invalid stream index '{text}'"))?,
        ),
    };
    Ok(StreamSpec { media_type, index })
}

/// One `-metadata[:spec] key=value` entry, in command-line order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataOption {
    pub spec: MetadataSpec,
    pub key: String,
    pub value: String,
}

/// One `-map_metadata[:out_spec] input[:in_spec]` entry, in command-line order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataMap {
    /// Output-side specifier from the option name (`-map_metadata:s:a:0`).
    pub out_spec: Option<MetadataSpec>,
    /// Input file index; a negative value turns off the automatic copies.
    pub input: i64,
    /// Input-side specifier from the value (`-map_metadata 0:s:a:0`).
    pub in_spec: Option<MetadataSpec>,
}

/// One `-map_channel` entry, mirroring FFmpeg's `AudioChannelMap`
/// (fftools/ffmpeg_opt.c: opt_map_channel()).
///
/// `-1` means "unset" for `file`/`stream`/`ofile`/`ostream` and "muted
/// channel" for `channel`, exactly like the C struct's sentinels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioChannelMap {
    pub file: i32,
    pub stream: i32,
    pub channel: i32,
    pub ofile: i32,
    pub ostream: i32,
    /// Trailing `?`: an invalid channel is ignored instead of failing.
    pub optional: bool,
}

impl AudioChannelMap {
    /// Whether this is the `-1` muted-channel form (no input channel).
    pub fn is_mute(&self) -> bool {
        self.file == -1 && self.stream == -1 && self.channel == -1
    }
}

/// Upper bound on `-map_channel` output stream ordinals. Every ordinal below
/// a requested one becomes an output stream, so this keeps a typo like
/// `:0.2000000000` from allocating millions of duplicate streams.
const MAX_MAP_CHANNEL_OUTPUT_STREAMS: i32 = 64;

/// One filter in a comma-separated `-vf` / `-af` chain, with named options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterSpec {
    pub name: String,
    pub args: Vec<(String, String)>,
}

/// One `[in]filter[,filter...][out]` chain of a `-filter_complex` graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterChain {
    /// Input link labels, e.g. `0:v` or a previously defined output label.
    pub inputs: Vec<String>,
    pub filters: Vec<FilterSpec>,
    /// Output link labels, e.g. `v` for a later `-map [v]`.
    pub outputs: Vec<String>,
}

/// Parsed `-filter_complex` graph (semicolon-separated chains).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterComplexGraph {
    pub chains: Vec<FilterChain>,
}

impl FilterComplexGraph {
    /// All labelled outputs available to `-map [label]`.
    pub fn output_labels(&self) -> Vec<&str> {
        self.chains
            .iter()
            .flat_map(|chain| chain.outputs.iter().map(String::as_str))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOptions {
    pub inputs: Vec<String>,
    pub output: Option<String>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub subtitle_codec: Option<String>,
    pub format: Option<String>,
    pub bitrate_video: Option<i64>,
    pub bitrate_audio: Option<i64>,
    pub overwrite: bool,
    pub no_overwrite: bool,
    pub frames_video: Option<u64>,
    pub codec_options: Vec<(String, String)>,
    pub loglevel: String,
    // Special modes
    pub list_codecs: bool,
    pub list_formats: bool,
    pub list_decoders: bool,
    pub list_encoders: bool,
    pub list_filters: bool,
    pub list_muxers: bool,
    pub list_demuxers: bool,
    pub list_pix_fmts: bool,
    pub list_version: bool,
    pub list_l: bool,
    pub help: bool,
    pub hide_banner: bool,
    pub stats: bool,
    /// ffprobe-style probe output: `-show_format` / `-show_streams`.
    pub show_format: bool,
    pub show_streams: bool,
    /// `-of` / `-print_format`: `json` or `default` (INI).
    pub output_format: Option<String>,
    pub benchmark: bool,
    pub benchmark_all: bool,
    pub shortest: bool,
    pub copy_video: bool,
    pub copy_audio: bool,
    pub copy_subtitle: bool,
    pub video_disabled: bool,
    pub audio_disabled: bool,
    pub subtitle_disabled: bool,
    // Time / rate / mapping / filters
    /// Input-side `-f` (rawvideo): names the demuxer of the next `-i` file.
    pub input_format: Option<String>,
    /// `-pix_fmt` / `-pixel_format` of a rawvideo input.
    pub input_pixel_format: Option<String>,
    /// `-s` / `-video_size` of a rawvideo input.
    pub input_video_size: Option<(u32, u32)>,
    /// Output-scoped `-s`: the encoder frame size.
    pub output_video_size: Option<(u32, u32)>,
    /// `-ss` after the last `-i`: accurate trim of the output, in AV_TIME_BASE
    /// units. Plain packet dropping, no demuxer seek (FFmpeg's output
    /// `start_time`, applied as a trim filter).
    pub seek_us: Option<i64>,
    /// `-ss` before an `-i`, indexed by input file: fast demuxer seek, in
    /// AV_TIME_BASE units (FFmpeg's input `start_time`, open_input_file()).
    pub input_seek_us: Vec<Option<i64>>,
    /// `-t` after the last `-i`: stop after this many AV_TIME_BASE units from
    /// the output start.
    pub duration_us: Option<i64>,
    /// `-t` before an `-i`, indexed by input file: stop reading the input
    /// after this long.
    pub input_duration_us: Vec<Option<i64>>,
    /// `-to` after the last `-i`: stop writing the output at this absolute
    /// position of the output timeline.
    pub output_to_us: Option<i64>,
    /// `-to` before an `-i`, indexed by input file: stop reading that input
    /// at this absolute position.
    pub input_to_us: Vec<Option<i64>>,
    /// `-copyts`: keep the original timestamps after an input seek instead of
    /// subtracting the seek target.
    pub copy_ts: bool,
    /// `-accurate_seek` / `-noaccurate_seek`: after the demuxer seek, drop
    /// packets before the requested position (default on).
    pub accurate_seek: bool,
    /// `-seek_timestamp`: `-ss` is already an absolute timestamp, so the
    /// input's start_time is not added to it.
    pub seek_timestamp: bool,
    pub frame_rate: Option<String>,
    /// `-subfps`: frame rate of a MicroDVD input without a frame rate header,
    /// and of a MicroDVD output.
    pub subfps: Option<String>,
    /// `-ar` / `-sample_rate`: output audio sample rate.
    pub sample_rate: Option<u32>,
    pub video_filters: Vec<FilterSpec>,
    pub audio_filters: Vec<FilterSpec>,
    /// Parsed graph description from `-filter_complex` / `-lavfi` (or the
    /// file form `-filter_complex_script`).
    pub filter_complex: Option<FilterComplexGraph>,
    /// `-threads`: `None` means auto (let the encoder decide).
    pub thread_count: Option<u32>,
    /// Output video color description (`-color_primaries`, `-color_trc`,
    /// `-colorspace`, `-color_range`), stored on the muxer stream params.
    pub color_primaries: Option<ColorPrimaries>,
    pub color_trc: Option<ColorTransferCharacteristic>,
    pub color_space: Option<ColorSpace>,
    pub color_range: Option<ColorRange>,
    pub maps: Vec<MapTarget>,
    /// `-map_channel` entries in command-line order. Each entry extracts one
    /// input audio channel into an output audio stream (or mutes one).
    pub map_channels: Vec<AudioChannelMap>,
    /// `-metadata[:spec] key=value` entries, in command-line order.
    pub metadata: Vec<MetadataOption>,
    /// `-map_metadata[:spec] input[:spec]` entries, in command-line order.
    pub map_metadata: Vec<MetadataMap>,
    /// `-map_chapters input_index`; `-1` drops chapters, `None` keeps the
    /// first input that has them (FFmpeg's INT_MAX default).
    pub map_chapters: Option<i64>,
    pub movflags: Vec<String>,
    /// `-bsf`: bitstream filter chain applied to every output stream.
    pub bsf: Option<String>,
    /// `-bsf:v`: bitstream filter chain for video streams.
    pub bsf_video: Option<String>,
    /// `-bsf:a`: bitstream filter chain for audio streams.
    pub bsf_audio: Option<String>,
    /// `-bsf:s`: bitstream filter chain for subtitle streams.
    pub bsf_subtitle: Option<String>,
    /// Per-output-stream codec choices from `-c:v:N` / `-c:a:N` / `-c:s:N`
    /// (FFmpeg's stream-qualified codec specifier). The index counts output
    /// streams of that media type in mux order; later entries override
    /// earlier ones.
    pub stream_codecs: Vec<(MediaType, u32, String)>,
    /// Per-output-stream dispositions from `-disposition[:v|a|s][:N] NAME`
    /// (FFmpeg's `-disposition` AVOption).
    pub dispositions: Vec<(Option<MediaType>, Option<u32>, String)>,
    /// Every recognized option with the scope in which it was parsed.
    pub scoped_options: Vec<ScopedOption>,
    /// Set instead of exiting from the parser so tests can inspect errors.
    pub parse_error: Option<String>,
}

impl CliOptions {
    pub fn new() -> Self {
        Self {
            inputs: Vec::new(),
            output: None,
            video_codec: None,
            audio_codec: None,
            subtitle_codec: None,
            format: None,
            bitrate_video: None,
            bitrate_audio: None,
            overwrite: false,
            no_overwrite: false,
            frames_video: None,
            codec_options: Vec::new(),
            loglevel: "warn".to_string(),
            list_codecs: false,
            list_formats: false,
            list_decoders: false,
            list_encoders: false,
            list_filters: false,
            list_muxers: false,
            list_demuxers: false,
            list_pix_fmts: false,
            list_version: false,
            list_l: false,
            help: false,
            hide_banner: false,
            stats: false,
            show_format: false,
            show_streams: false,
            output_format: None,
            benchmark: false,
            benchmark_all: false,
            shortest: false,
            copy_video: false,
            copy_audio: false,
            copy_subtitle: false,
            video_disabled: false,
            audio_disabled: false,
            subtitle_disabled: false,
            input_format: None,
            input_pixel_format: None,
            input_video_size: None,
            output_video_size: None,
            seek_us: None,
            input_seek_us: Vec::new(),
            duration_us: None,
            input_duration_us: Vec::new(),
            output_to_us: None,
            input_to_us: Vec::new(),
            copy_ts: false,
            accurate_seek: true,
            seek_timestamp: false,
            frame_rate: None,
            subfps: None,
            sample_rate: None,
            video_filters: Vec::new(),
            audio_filters: Vec::new(),
            filter_complex: None,
            thread_count: None,
            color_primaries: None,
            color_trc: None,
            color_space: None,
            color_range: None,
            maps: Vec::new(),
            map_channels: Vec::new(),
            metadata: Vec::new(),
            map_metadata: Vec::new(),
            map_chapters: None,
            movflags: Vec::new(),
            bsf: None,
            bsf_video: None,
            bsf_audio: None,
            bsf_subtitle: None,
            stream_codecs: Vec::new(),
            dispositions: Vec::new(),
            scoped_options: Vec::new(),
            parse_error: None,
        }
    }

    fn fail(&mut self, msg: impl Into<String>) {
        if self.parse_error.is_none() {
            self.parse_error = Some(msg.into());
        }
    }

    fn record(&mut self, scope: OptionScope, key: &str, value: &str) {
        self.scoped_options.push(ScopedOption {
            scope,
            key: key.to_string(),
            value: value.to_string(),
        });
    }

    /// Last value of `key` given before `-i`.
    pub fn input_option(&self, key: &str) -> Option<&str> {
        self.scoped_options
            .iter()
            .rev()
            .find(|o| o.key == key && matches!(o.scope, OptionScope::Input(_)))
            .map(|o| o.value.as_str())
    }

    /// Demuxer forced by `-f` before the `index`-th `-i`.
    ///
    /// FFmpeg attaches `-f` to the next input file, so a later `-i` is not
    /// forced by an earlier `-f`. `None` means the format is auto-detected.
    pub fn input_format_for(&self, index: usize) -> Option<&str> {
        self.scoped_options
            .iter()
            .rev()
            .find(|o| o.scope == OptionScope::Input(index) && (o.key == "-f" || o.key == "-format"))
            .map(|o| o.value.as_str())
    }

    /// Last value of `key` given after `-i`.
    pub fn output_option(&self, key: &str) -> Option<&str> {
        self.scoped_options
            .iter()
            .rev()
            .find(|o| o.key == key && o.scope == OptionScope::Output)
            .map(|o| o.value.as_str())
    }

    /// Output value if present, otherwise the input-side value.
    pub fn effective_option(&self, key: &str) -> Option<&str> {
        self.output_option(key).or_else(|| self.input_option(key))
    }

    /// Record `-ss` for input file `file` (per-input fast seek).
    fn set_input_seek(&mut self, file: usize, us: i64) {
        if self.input_seek_us.len() <= file {
            self.input_seek_us.resize(file + 1, None);
        }
        self.input_seek_us[file] = Some(us);
    }

    /// Record `-t` for input file `file` (per-input read limit).
    fn set_input_duration(&mut self, file: usize, us: i64) {
        if self.input_duration_us.len() <= file {
            self.input_duration_us.resize(file + 1, None);
        }
        self.input_duration_us[file] = Some(us);
    }

    /// Record `-to` for input file `file` (per-input absolute stop position).
    fn set_input_to(&mut self, file: usize, us: i64) {
        if self.input_to_us.len() <= file {
            self.input_to_us.resize(file + 1, None);
        }
        self.input_to_us[file] = Some(us);
    }

    /// Stream-qualified codec choice for the `ordinal`-th output stream of
    /// `media_type` (`-c:v:1 copy`); the last matching option wins.
    pub fn stream_codec(&self, media_type: MediaType, ordinal: u32) -> Option<&str> {
        self.stream_codecs
            .iter()
            .rev()
            .find(|(mt, idx, _)| *mt == media_type && *idx == ordinal)
            .map(|(_, _, value)| value.as_str())
    }

    /// Disposition override for the `ordinal`-th output stream of
    /// `media_type` (`-disposition:v:1 attached_pic`); the last matching
    /// option wins. A bare `-disposition` matches every stream.
    pub fn disposition_override(&self, media_type: MediaType, ordinal: u32) -> Option<&str> {
        self.dispositions
            .iter()
            .rev()
            .find(|(mt, idx, _)| {
                mt.is_none_or(|mt| mt == media_type) && idx.is_none_or(|idx| idx == ordinal)
            })
            .map(|(_, _, value)| value.as_str())
    }
}

impl Default for CliOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Scope of the option at value index `i`: options followed by another `-i`
/// belong to the input being opened, everything after the final input is an
/// output option (fftools/ffmpeg_opt.c).
fn scope_at(args: &[String], i: usize, input_index: usize) -> OptionScope {
    if args[i + 1..].iter().any(|a| a == "-i") {
        OptionScope::Input(input_index)
    } else {
        OptionScope::Output
    }
}

/// Parse a stream-qualified codec option such as `-c:v:1` into its media type
/// and the stream ordinal within that type (FFmpeg's `-c:v:1`).
fn parse_stream_codec_spec(arg: &str) -> Option<(MediaType, u32)> {
    let mut parts = arg.strip_prefix("-c:")?.split(':');
    let media_type = match parts.next()? {
        "v" => MediaType::Video,
        "a" => MediaType::Audio,
        "s" => MediaType::Subtitle,
        _ => return None,
    };
    let index = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((media_type, index))
}

/// Parse the stream specifier of `-disposition[:v|a|s][:N]` into a media type
/// and an optional stream ordinal (`None` matches every stream).
fn parse_disposition_spec(arg: &str) -> Result<(Option<MediaType>, Option<u32>), String> {
    let rest = arg
        .strip_prefix("-disposition")
        .ok_or_else(|| format!("not a -disposition option: {arg}"))?;
    let Some(rest) = rest.strip_prefix(':') else {
        return Ok((None, None));
    };
    let mut parts = rest.split(':');
    let media_type = match parts.next().unwrap_or("") {
        "v" => MediaType::Video,
        "a" => MediaType::Audio,
        "s" => MediaType::Subtitle,
        other => {
            return Err(format!(
                "Unsupported disposition stream specifier: '{other}'"
            ));
        }
    };
    let index = match parts.next() {
        Some(index) => Some(
            index
                .parse()
                .map_err(|_| format!("Invalid disposition stream index: '{index}'"))?,
        ),
        None => None,
    };
    if parts.next().is_some() {
        return Err(format!("Invalid disposition stream specifier: {arg}"));
    }
    Ok((Some(media_type), index))
}

/// Parse a `-disposition` value like `attached_pic` or `default+forced` into
/// disposition flags (FFmpeg's `av_opt_set` on the stream disposition).
fn parse_disposition_names(value: &str) -> oxmpeg_core::Result<Disposition> {
    let mut disposition = Disposition::empty();
    for name in value.split('+').filter(|name| !name.is_empty()) {
        let flag = Disposition::from_ffmpeg_name(name)
            .ok_or_else(|| Error::Other(format!("Unknown disposition: '{name}'")))?;
        disposition |= flag;
    }
    Ok(disposition)
}

/// Parse arguments without ever exiting; errors are reported in
/// `CliOptions::parse_error` so they can be asserted in unit tests.
pub fn parse_args_from(args: &[String]) -> CliOptions {
    let mut opts = CliOptions::new();
    let mut i = 0usize;
    let mut input_index = 0usize;

    macro_rules! take_value {
        ($display:expr) => {{
            i += 1;
            if i >= args.len() {
                opts.fail(format!("Option {} requires an argument", $display));
                return opts;
            }
            args[i].clone()
        }};
    }

    while i < args.len() {
        let arg = args[i].as_str();

        // Positional argument: the output file.
        if arg == "-" || !arg.starts_with('-') {
            if opts.output.is_some() {
                opts.fail(format!("Unexpected argument: {arg}"));
                return opts;
            }
            opts.output = Some(arg.to_string());
            i += 1;
            continue;
        }

        match arg {
            "-i" => {
                let value = take_value!("-i");
                opts.record(OptionScope::Input(input_index), "-i", &value);
                opts.inputs.push(value);
                input_index += 1;
            }

            "-c:v" | "-vcodec" | "-codec:v" | "-c:V" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                set_codec(&mut opts, MediaType::Video, &value);
            }
            "-c:a" | "-acodec" | "-codec:a" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                set_codec(&mut opts, MediaType::Audio, &value);
            }
            "-c:s" | "-scodec" | "-codec:s" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                set_codec(&mut opts, MediaType::Subtitle, &value);
            }
            "-c" | "-codec" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                set_codec_all(&mut opts, &value);
            }

            "-f" | "-format" => {
                let value = take_value!(arg);
                let scope = scope_at(args, i, input_index);
                opts.record(scope, arg, &value);
                // Before `-i` this names the input format (rawvideo);
                // after the last `-i` it is the output format.
                if matches!(scope, OptionScope::Input(_)) {
                    opts.input_format = Some(value);
                } else {
                    opts.format = Some(value);
                }
            }

            "-b:v" | "-vb" | "-b" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.bitrate_video = Some(parse_bitrate(&value));
            }
            "-b:a" | "-ab" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.bitrate_audio = Some(parse_bitrate(&value));
            }
            // VBV limits are codec options; normalize bitrate suffixes so
            // `-maxrate 300k` reaches the encoder as plain bits/s.
            "-maxrate" | "-vbv-maxrate" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.codec_options
                    .push(("maxrate".into(), parse_bitrate(&value).to_string()));
            }
            "-bufsize" | "-vbv-bufsize" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.codec_options
                    .push(("bufsize".into(), parse_bitrate(&value).to_string()));
            }

            "-q:v" | "-qscale:v" | "-q" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                // FFmpeg stores qscale as a codec option; `qp` is the name
                // used by the AV1 encoder adapter in Oxmpeg.
                opts.codec_options.push(("q:v".into(), value.clone()));
                opts.codec_options.push(("qp".into(), value));
            }
            "-q:a" | "-qscale:a" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.codec_options.push(("q:a".into(), value));
            }
            "-crf" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.codec_options.push(("crf".into(), value.clone()));
                opts.codec_options.push(("qp".into(), value));
            }
            "-preset" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.codec_options.push(("preset".into(), value));
            }
            "-threads" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                let normalized = if value == "auto" {
                    "0".to_string()
                } else {
                    value.clone()
                };
                match normalized.parse::<u32>() {
                    Ok(count) => opts.thread_count = Some(count),
                    Err(_) => {
                        opts.fail(format!("Invalid threads value: '{value}'"));
                        return opts;
                    }
                }
                // Keep the codec-private option too: encoders that read
                // `options.get_thread_count()` still see `-threads`.
                opts.codec_options.push(("threads".into(), normalized));
            }

            "-frames:v" | "-vframes" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match value.parse::<u64>() {
                    Ok(n) => opts.frames_video = Some(n),
                    Err(_) => {
                        opts.fail(format!("Invalid frame count for option {arg}: '{value}'"));
                        return opts;
                    }
                }
            }

            "-r" | "-framerate" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                if let Err(e) = parse_frame_rate(&value) {
                    opts.fail(format!("Invalid frame rate for option {arg}: {e}"));
                    return opts;
                }
                opts.frame_rate = Some(value);
            }
            "-subfps" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                if let Err(e) = parse_frame_rate(&value) {
                    opts.fail(format!("Invalid frame rate for option {arg}: {e}"));
                    return opts;
                }
                opts.subfps = Some(value);
            }
            "-ar" | "-sample_rate" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match value.parse::<u32>() {
                    Ok(rate) if rate > 0 => opts.sample_rate = Some(rate),
                    _ => {
                        opts.fail(format!("Invalid sample rate for option {arg}: '{value}'"));
                        return opts;
                    }
                }
            }
            "-s" | "-video_size" => {
                let value = take_value!(arg);
                let scope = scope_at(args, i, input_index);
                opts.record(scope, arg, &value);
                match parse_video_size(&value) {
                    Ok(size) => {
                        // FFmpeg's -s is also an output option (the encoder
                        // frame size); -video_size is the input-only alias.
                        if arg == "-s" && scope == OptionScope::Output {
                            opts.output_video_size = Some(size);
                        } else {
                            opts.input_video_size = Some(size);
                        }
                    }
                    Err(e) => {
                        opts.fail(format!("Invalid video size for option {arg}: {e}"));
                        return opts;
                    }
                }
            }
            "-pix_fmt" | "-pixel_format" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.input_pixel_format = Some(value);
            }
            "-color_primaries" | "-color_primaries:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match ColorPrimaries::from_name(&value) {
                    Some(v) => opts.color_primaries = Some(v),
                    None => {
                        opts.fail(format!("Invalid color primaries: '{value}'"));
                        return opts;
                    }
                }
            }
            "-color_trc" | "-color_trc:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match ColorTransferCharacteristic::from_name(&value) {
                    Some(v) => opts.color_trc = Some(v),
                    None => {
                        opts.fail(format!("Invalid color transfer: '{value}'"));
                        return opts;
                    }
                }
            }
            "-colorspace" | "-color_space" | "-colorspace:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match ColorSpace::from_name(&value) {
                    Some(v) => opts.color_space = Some(v),
                    None => {
                        opts.fail(format!("Invalid colorspace: '{value}'"));
                        return opts;
                    }
                }
            }
            "-color_range" | "-color_range:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match value.to_ascii_lowercase().as_str() {
                    "tv" | "mpeg" | "limited" => opts.color_range = Some(ColorRange::Mpeg),
                    "pc" | "jpeg" | "full" => opts.color_range = Some(ColorRange::Jpeg),
                    _ => {
                        opts.fail(format!("Invalid color range: '{value}'"));
                        return opts;
                    }
                }
            }
            "-ss" => {
                let value = take_value!(arg);
                let scope = scope_at(args, i, input_index);
                opts.record(scope, arg, &value);
                match parse_time(&value) {
                    // Before -i this is the input's fast demuxer seek; after
                    // the last -i it trims the output (ffmpeg_opt.c).
                    Ok(us) => match scope {
                        OptionScope::Input(file) => opts.set_input_seek(file, us),
                        _ => opts.seek_us = Some(us),
                    },
                    Err(e) => {
                        opts.fail(format!("Invalid time for option -ss: {e}"));
                        return opts;
                    }
                }
            }
            "-t" => {
                let value = take_value!(arg);
                let scope = scope_at(args, i, input_index);
                opts.record(scope, arg, &value);
                match parse_time(&value) {
                    Ok(us) => match scope {
                        OptionScope::Input(file) => opts.set_input_duration(file, us),
                        _ => opts.duration_us = Some(us),
                    },
                    Err(e) => {
                        opts.fail(format!("Invalid duration for option -t: {e}"));
                        return opts;
                    }
                }
            }
            "-to" => {
                let value = take_value!(arg);
                let scope = scope_at(args, i, input_index);
                opts.record(scope, arg, &value);
                match parse_time(&value) {
                    // Before -i this is that input's absolute stop position;
                    // after the last -i it is a position in the output
                    // timeline (ffmpeg_opt.c: OPT_INPUT | OPT_OUTPUT).
                    Ok(us) => match scope {
                        OptionScope::Input(file) => opts.set_input_to(file, us),
                        _ => opts.output_to_us = Some(us),
                    },
                    Err(e) => {
                        opts.fail(format!("Invalid time for option -to: {e}"));
                        return opts;
                    }
                }
            }
            // -copyts / -seek_timestamp / -accurate_seek: global flags that
            // change how input -ss is applied (ffmpeg_opt.c option table).
            "-copyts" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.copy_ts = true;
            }
            "-seek_timestamp" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.seek_timestamp = true;
            }
            "-accurate_seek" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.accurate_seek = true;
            }
            "-noaccurate_seek" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.accurate_seek = false;
            }

            "-vf" | "-filter:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_filter_chain(&value, true) {
                    Ok(specs) => opts.video_filters.extend(specs),
                    Err(e) => {
                        opts.fail(format!("Invalid filter chain for {arg}: {e}"));
                        return opts;
                    }
                }
            }
            "-af" | "-filter:a" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_filter_chain(&value, false) {
                    Ok(specs) => opts.audio_filters.extend(specs),
                    Err(e) => {
                        opts.fail(format!("Invalid filter chain for {arg}: {e}"));
                        return opts;
                    }
                }
            }

            "-map" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_map_spec(&value) {
                    Ok(target) => opts.maps.push(target),
                    Err(e) => {
                        opts.fail(format!("Invalid stream specifier for -map: {e}"));
                        return opts;
                    }
                }
            }

            // -map_channel is per-output in FFmpeg (OPT_PERFILE|OPT_OUTPUT),
            // so scope_at() records it like -map. Its value may start with
            // '-' for the muted-channel form, which take_value! accepts.
            "-map_channel" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_map_channel_spec(&value) {
                    Ok(map) => opts.map_channels.push(map),
                    Err(e) => {
                        opts.fail(format!("Invalid -map_channel value: {e}"));
                        return opts;
                    }
                }
            }

            // FFmpeg treats -lavfi as an alias of -filter_complex
            // (fftools/ffmpeg_opt.c option table).
            "-filter_complex" | "-lavfi" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_filter_complex(&value) {
                    Ok(graph) => opts.filter_complex = Some(graph),
                    Err(e) => {
                        opts.fail(format!("Invalid filter graph for {arg}: {e}"));
                        return opts;
                    }
                }
            }
            // -filter_complex_script reads the same graph text from a file
            // (FFmpeg opt_filter_complex_script(), fftools/ffmpeg_opt.c).
            // Both options fill the same slot, so the last one wins - this
            // CLI runs a single complex graph, where FFmpeg would append a
            // second graph.
            "-filter_complex_script" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match read_filter_script(&value).and_then(|text| parse_filter_complex(&text)) {
                    Ok(graph) => opts.filter_complex = Some(graph),
                    Err(e) => {
                        opts.fail(format!("Invalid filter graph for {arg}: {e}"));
                        return opts;
                    }
                }
            }
            // -filter_script is the file form of -vf / -af: the bare option
            // and :v target video, :a targets audio (fftools/ffmpeg_opt.c).
            "-filter_script" | "-filter_script:v" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match read_filter_script(&value).and_then(|text| parse_filter_chain(&text, true)) {
                    Ok(specs) => opts.video_filters.extend(specs),
                    Err(e) => {
                        opts.fail(format!("Invalid filter chain for {arg}: {e}"));
                        return opts;
                    }
                }
            }
            "-filter_script:a" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match read_filter_script(&value).and_then(|text| parse_filter_chain(&text, false)) {
                    Ok(specs) => opts.audio_filters.extend(specs),
                    Err(e) => {
                        opts.fail(format!("Invalid filter chain for {arg}: {e}"));
                        return opts;
                    }
                }
            }

            // -metadata[:specifier] key=value: the specifier selects global,
            // stream, chapter or program metadata (FFmpeg parse_meta_type()).
            other if other == "-metadata" || other.starts_with("-metadata:") => {
                let spec = if other == "-metadata" {
                    MetadataSpec::Global
                } else {
                    match MetadataSpec::parse(&other["-metadata:".len()..]) {
                        Ok(spec) => spec,
                        Err(e) => {
                            opts.fail(format!("Invalid metadata specifier in {other}: {e}"));
                            return opts;
                        }
                    }
                };
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), other, &value);
                match value.split_once('=') {
                    Some((k, v)) if !k.is_empty() => {
                        opts.metadata.push(MetadataOption {
                            spec,
                            key: k.to_string(),
                            value: v.to_string(),
                        });
                    }
                    _ => {
                        opts.fail(format!(
                            "Invalid metadata value for -metadata: '{value}' (expected key=value)"
                        ));
                        return opts;
                    }
                }
            }
            // -map_metadata[:out_spec] input[:in_spec] (ffmpeg_opt.c).
            other if other == "-map_metadata" || other.starts_with("-map_metadata:") => {
                let out_spec = if other == "-map_metadata" {
                    None
                } else {
                    match MetadataSpec::parse(&other["-map_metadata:".len()..]) {
                        Ok(spec) => Some(spec),
                        Err(e) => {
                            opts.fail(format!("Invalid metadata specifier in {other}: {e}"));
                            return opts;
                        }
                    }
                };
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), other, &value);
                let (index_text, in_spec_text) = match value.split_once(':') {
                    Some((index, spec)) => (index, Some(spec)),
                    None => (value.as_str(), None),
                };
                let input = match index_text.trim().parse::<i64>() {
                    Ok(index) => index,
                    Err(_) => {
                        opts.fail(format!(
                            "Invalid input file index '{index_text}' for {other} (expected a number)"
                        ));
                        return opts;
                    }
                };
                let in_spec = match in_spec_text {
                    None => None,
                    Some(text) => match MetadataSpec::parse(text) {
                        Ok(spec) => Some(spec),
                        Err(e) => {
                            opts.fail(format!("Invalid metadata specifier in {other}: {e}"));
                            return opts;
                        }
                    },
                };
                opts.map_metadata.push(MetadataMap {
                    out_spec,
                    input,
                    in_spec,
                });
            }
            "-map_chapters" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match value.trim().parse::<i64>() {
                    Ok(index) => opts.map_chapters = Some(index),
                    Err(_) => {
                        opts.fail(format!(
                            "Invalid input file index '{value}' for -map_chapters (expected a number)"
                        ));
                        return opts;
                    }
                }
            }
            "-movflags" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.movflags.extend(
                    value
                        .split('+')
                        .filter(|flag| !flag.is_empty())
                        .map(str::to_string),
                );
            }
            "-bsf" | "-bsf:v" | "-bsf:a" | "-bsf:s" => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                // Like FFmpeg's av_dict_set() on the per-stream-specifier
                // option, a later occurrence replaces the earlier chain.
                match arg {
                    "-bsf" => opts.bsf = Some(value),
                    "-bsf:v" => opts.bsf_video = Some(value),
                    "-bsf:a" => opts.bsf_audio = Some(value),
                    _ => opts.bsf_subtitle = Some(value),
                }
            }

            // Global flags: accepted before or after -i, like FFmpeg.
            "-y" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.overwrite = true;
                opts.no_overwrite = false;
            }
            "-n" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.no_overwrite = true;
                opts.overwrite = false;
            }
            "-hide_banner" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.hide_banner = true;
            }
            "-stats" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.stats = true;
            }
            // ffprobe-style informational output.
            "-show_format" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.show_format = true;
            }
            "-show_streams" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.show_streams = true;
            }
            "-of" | "-print_format" => {
                let value = take_value!(arg);
                opts.record(OptionScope::Global, arg, &value);
                match value.as_str() {
                    "json" | "default" => opts.output_format = Some(value),
                    other => {
                        opts.fail(format!(
                            "Invalid output format '{other}' for {arg}: expected json or default"
                        ));
                        return opts;
                    }
                }
            }
            "-benchmark" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.benchmark = true;
            }
            "-benchmark_all" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.benchmark_all = true;
            }
            "-vn" => {
                opts.record(scope_at(args, i, input_index), arg, "1");
                opts.video_disabled = true;
            }
            "-an" => {
                opts.record(scope_at(args, i, input_index), arg, "1");
                opts.audio_disabled = true;
            }
            "-sn" => {
                opts.record(scope_at(args, i, input_index), arg, "1");
                opts.subtitle_disabled = true;
            }
            "-shortest" => {
                opts.record(scope_at(args, i, input_index), arg, "1");
                opts.shortest = true;
            }
            "-v" | "-loglevel" => {
                let value = take_value!(arg);
                opts.record(OptionScope::Global, arg, &value);
                opts.loglevel = value;
            }

            "-codecs" | "-formats" | "-decoders" | "-encoders" => {
                opts.record(OptionScope::Global, arg, "1");
                match arg {
                    "-codecs" => opts.list_codecs = true,
                    "-formats" => opts.list_formats = true,
                    "-decoders" => opts.list_decoders = true,
                    _ => opts.list_encoders = true,
                }
            }

            "-filters" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_filters = true;
            }
            "-muxers" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_muxers = true;
            }
            "-demuxers" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_demuxers = true;
            }
            "-pix_fmts" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_pix_fmts = true;
            }
            "-version" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_version = true;
            }
            "-L" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.list_l = true;
            }

            "-h" | "-help" | "--help" => {
                opts.record(OptionScope::Global, arg, "1");
                opts.help = true;
            }

            // Stream-qualified codec options: -c:v:1, -c:a:0, -c:s:2 ...
            other if let Some((media_type, index)) = parse_stream_codec_spec(other) => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                opts.stream_codecs.push((media_type, index, value));
            }

            // Stream dispositions: -disposition[:v|a|s][:N] NAME.
            other if other == "-disposition" || other.starts_with("-disposition:") => {
                let value = take_value!(arg);
                opts.record(scope_at(args, i, input_index), arg, &value);
                match parse_disposition_spec(arg) {
                    Ok((media_type, index)) => opts.dispositions.push((media_type, index, value)),
                    Err(e) => {
                        opts.fail(e);
                        return opts;
                    }
                }
            }

            // Codec-private options: -key value (anything starting with -).
            other if other.len() > 1 => {
                let key = other.trim_start_matches('-').to_string();

                // Known FFmpeg options oxmpeg does not implement: reject with a
                // clear message naming the option instead of swallowing it.
                if KNOWN_UNIMPLEMENTED_OPTIONS.contains(&key.as_str()) {
                    opts.fail(format!("Option '-{key}' is not supported"));
                    return opts;
                }

                // Only genuine codec-private options reach the encoder. Anything
                // else (typos like -vff, unsupported globals) is rejected.
                if !KNOWN_CODEC_OPTIONS.contains(&key.as_str()) {
                    opts.fail(format!("Unrecognized option '-{key}'"));
                    return opts;
                }

                i += 1;
                if i >= args.len() || args[i].starts_with('-') {
                    opts.fail(format!("Unrecognized option '{other}': expected a value"));
                    return opts;
                }
                let value = args[i].clone();
                opts.record(scope_at(args, i, input_index), other, &value);
                opts.codec_options.push((key, value));
            }

            _ => {
                opts.fail(format!("Unrecognized option '{arg}'"));
                return opts;
            }
        }
        i += 1;
    }

    // At most one stream of each type can be mapped per input file.
    let mut mapped_video: Vec<(usize, u32)> = Vec::new();
    let mut mapped_audio: Vec<(usize, u32)> = Vec::new();
    let mut mapped_subtitle: Vec<(usize, u32)> = Vec::new();
    let maps = opts.maps.clone();
    for target in &maps {
        match target {
            MapTarget::Video { file, index } => {
                if !note_mapped(&mut mapped_video, *file, *index, "video", &mut opts) {
                    return opts;
                }
            }
            MapTarget::Audio { file, index } => {
                if !note_mapped(&mut mapped_audio, *file, *index, "audio", &mut opts) {
                    return opts;
                }
            }
            MapTarget::Subtitle { file, index } => {
                if !note_mapped(&mut mapped_subtitle, *file, *index, "subtitle", &mut opts) {
                    return opts;
                }
            }
            MapTarget::All { file } => {
                // A bare file id maps the first stream of each type.
                if !note_mapped(&mut mapped_video, *file, 0, "video", &mut opts) {
                    return opts;
                }
                if !note_mapped(&mut mapped_audio, *file, 0, "audio", &mut opts) {
                    return opts;
                }
                if !note_mapped(&mut mapped_subtitle, *file, 0, "subtitle", &mut opts) {
                    return opts;
                }
            }
            MapTarget::Label(_) => {}
        }
    }

    opts
}

/// Record `(file, index)` for one kind of stream map, rejecting a second,
/// different stream for the same file.
fn note_mapped(
    maps: &mut Vec<(usize, u32)>,
    file: usize,
    index: u32,
    kind: &str,
    opts: &mut CliOptions,
) -> bool {
    if let Some(prev) = maps.iter().find(|(f, _)| *f == file) {
        if prev.1 != index {
            opts.fail(format!("Only one {kind} stream can be mapped with -map"));
            return false;
        }
        return true; // Same file and stream: already mapped.
    }
    maps.push((file, index));
    true
}

fn set_codec(opts: &mut CliOptions, media_type: MediaType, value: &str) {
    let slot = match media_type {
        MediaType::Video => &mut opts.video_codec,
        MediaType::Audio => &mut opts.audio_codec,
        _ => &mut opts.subtitle_codec,
    };
    if value == "copy" {
        match media_type {
            MediaType::Video => opts.copy_video = true,
            MediaType::Audio => opts.copy_audio = true,
            _ => opts.copy_subtitle = true,
        }
        *slot = None;
    } else {
        if media_type == MediaType::Subtitle {
            opts.copy_subtitle = false;
        }
        *slot = Some(value.to_string());
    }
}

/// `-c <codec>` applies to every stream type, like FFmpeg's per-type codec
/// matching: `copy` reaches subtitles too, while a video/audio encoder name
/// only applies to streams it can encode.
fn set_codec_all(opts: &mut CliOptions, value: &str) {
    set_codec(opts, MediaType::Video, value);
    set_codec(opts, MediaType::Audio, value);
    if value == "copy"
        || CodecId::from_name(value).map(media_type_for_codec) == Some(MediaType::Subtitle)
    {
        set_codec(opts, MediaType::Subtitle, value);
    }
}

pub fn parse_args() -> CliOptions {
    let args: Vec<String> = env::args().skip(1).collect();

    if args.is_empty() {
        print_usage();
        process::exit(0);
    }

    let opts = parse_args_from(&args);
    if let Some(err) = &opts.parse_error {
        die(err);
    }
    opts
}

// ---------------------------------------------------------------------------
// FFmpeg-style option value parsers
// ---------------------------------------------------------------------------

/// FFmpeg `av_parse_time()` subset: plain seconds, `HH:MM:SS[.frac]`,
/// `MM:SS[.frac]`, and the `ms`, `s`, `m`, `h` suffixes. Returns microseconds
/// (AV_TIME_BASE units), like `InputContext::duration`.
pub fn parse_time(s: &str) -> Result<i64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty time value".to_string());
    }

    let (negative, body) = match s.as_bytes()[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() {
        return Err(format!("'{s}'"));
    }

    let seconds = if body.contains(':') {
        let parts: Vec<&str> = body.split(':').collect();
        if parts.len() != 2 && parts.len() != 3 {
            return Err(format!("'{s}'"));
        }
        let mut total = 0.0f64;
        for part in parts {
            let val: f64 = part.parse().map_err(|_| format!("'{s}'"))?;
            if !val.is_finite() {
                return Err(format!("'{s}'"));
            }
            total = total * 60.0 + val;
        }
        total
    } else {
        let lower = body.to_ascii_lowercase();
        let (number, unit) = if let Some(v) = lower.strip_suffix("ms") {
            (v, 0.001)
        } else if let Some(v) = lower.strip_suffix("us") {
            (v, 0.000_001)
        } else if let Some(v) = lower.strip_suffix('s') {
            (v, 1.0)
        } else if let Some(v) = lower.strip_suffix('m') {
            (v, 60.0)
        } else if let Some(v) = lower.strip_suffix('h') {
            (v, 3600.0)
        } else {
            (body, 1.0)
        };
        let val: f64 = number.parse().map_err(|_| format!("'{s}'"))?;
        if !val.is_finite() {
            return Err(format!("'{s}'"));
        }
        val * unit
    };

    let us = seconds * 1_000_000.0;
    if !us.is_finite() || us > i64::MAX as f64 || us < i64::MIN as f64 {
        return Err(format!("time value out of range: '{s}'"));
    }
    let us = us.round() as i64;
    Ok(if negative { -us } else { us })
}

/// Parse `-video_size` values such as `64x48` (rawvideo input option).
pub fn parse_video_size(s: &str) -> Result<(u32, u32), String> {
    let s = s.trim();
    let (w, h) = s.split_once('x').ok_or_else(|| format!("'{s}'"))?;
    let w: u32 = w.trim().parse().map_err(|_| format!("'{s}'"))?;
    let h: u32 = h.trim().parse().map_err(|_| format!("'{s}'"))?;
    if w == 0 || h == 0 {
        return Err(format!("'{s}'"));
    }
    Ok((w, h))
}

/// Parse `-r` values such as `30`, `30000/1001` or `29.97`.
pub fn parse_frame_rate(s: &str) -> Result<Rational, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty frame rate".to_string());
    }
    let (num, den) = if let Some((n, d)) = s.split_once('/') {
        let n: i64 = n.parse().map_err(|_| format!("'{s}'"))?;
        let d: i64 = d.parse().map_err(|_| format!("'{s}'"))?;
        if n <= 0 || d <= 0 {
            return Err(format!("'{s}'"));
        }
        (n, d)
    } else {
        let v: f64 = s.parse().map_err(|_| format!("'{s}'"))?;
        if !v.is_finite() || v <= 0.0 || v > i32::MAX as f64 {
            return Err(format!("'{s}'"));
        }
        ((v * 1_000_000.0).round() as i64, 1_000_000i64)
    };
    let (num, den, _) = reduce(num, den, i32::MAX as i64);
    if num <= 0 || den <= 0 {
        return Err(format!("frame rate out of range: '{s}'"));
    }
    Ok(Rational::new(num, den))
}

/// FFmpeg `-map [-]file_id[:stream_specifier]`, or a labelled output of
/// `-filter_complex` such as `[v]` (FFmpeg opt_map(),
/// fftools/ffmpeg_opt.c:562).
pub fn parse_map_spec(spec: &str) -> Result<MapTarget, String> {
    if spec.starts_with('-') {
        return Err(format!(
            "negative stream mapping is not supported: '{spec}'"
        ));
    }
    if let Some(inner) = spec.strip_prefix('[') {
        let inner = inner
            .strip_suffix(']')
            .ok_or_else(|| format!("invalid -map label in '{spec}'"))?;
        if inner.is_empty()
            || inner
                .chars()
                .any(|c| "[] ,;:".contains(c) || c.is_whitespace())
        {
            return Err(format!("invalid -map label in '{spec}'"));
        }
        return Ok(MapTarget::Label(inner.to_string()));
    }
    let parts: Vec<&str> = spec.split(':').collect();
    let file: usize = parts[0]
        .parse()
        .map_err(|_| format!("invalid input file index in -map: '{spec}'"))?;
    match parts.len() {
        1 => Ok(MapTarget::All { file }),
        2 | 3 => {
            let index = if parts.len() == 3 {
                parts[2]
                    .parse::<u32>()
                    .map_err(|_| format!("invalid stream index in -map: '{spec}'"))?
            } else {
                0
            };
            match parts[1] {
                "v" => Ok(MapTarget::Video { file, index }),
                "a" => Ok(MapTarget::Audio { file, index }),
                "s" => Ok(MapTarget::Subtitle { file, index }),
                _ => Err(format!("unsupported stream specifier: '{spec}'")),
            }
        }
        _ => Err(format!("unsupported stream specifier: '{spec}'")),
    }
}

/// Parse FFmpeg's `-map_channel` value (fftools/ffmpeg_opt.c:
/// opt_map_channel()):
///
/// `[file.stream.channel|-1][:ofile.ostream][?]`
///
/// The numbers mirror the C struct: `file`/`stream` index the input and its
/// streams, `channel` is the channel inside that audio stream, and
/// `ofile`/`ostream` select the output stream. A trailing `?` makes an invalid
/// channel non-fatal.
pub fn parse_map_channel_spec(spec: &str) -> Result<AudioChannelMap, String> {
    let (body, optional) = match spec.strip_suffix('?') {
        Some(body) => (body, true),
        None => (spec, false),
    };
    if body.is_empty() {
        return Err("empty value".to_string());
    }

    let mut map = AudioChannelMap {
        file: -1,
        stream: -1,
        channel: -1,
        ofile: -1,
        ostream: -1,
        optional,
    };

    // Muted-channel syntax: `-1` or `-1:ofile.ostream`.
    if body == "-1" {
        return Ok(map);
    }
    if let Some(rest) = body.strip_prefix("-1:") {
        let (ofile, ostream) = parse_map_channel_output(rest)?;
        map.ofile = ofile;
        map.ostream = ostream;
        return Ok(map);
    }

    let (input_part, output_part) = match body.split_once(':') {
        Some((input, output)) => (input, Some(output)),
        None => (body, None),
    };
    let input: Vec<&str> = input_part.split('.').collect();
    if input.len() != 3 {
        return Err(format!(
            "syntax error, mapchan usage: [file.stream.channel|-1][:ofile.ostream]: '{spec}'"
        ));
    }
    map.file = parse_map_channel_int(input[0], spec)?;
    map.stream = parse_map_channel_int(input[1], spec)?;
    map.channel = parse_map_channel_int(input[2], spec)?;
    if let Some(output) = output_part {
        let (ofile, ostream) = parse_map_channel_output(output)?;
        map.ofile = ofile;
        map.ostream = ostream;
    }
    Ok(map)
}

fn parse_map_channel_output(spec: &str) -> Result<(i32, i32), String> {
    let parts: Vec<&str> = spec.split('.').collect();
    if parts.len() != 2 {
        return Err(format!(
            "syntax error, mapchan usage: [file.stream.channel|-1][:ofile.ostream]: '{spec}'"
        ));
    }
    Ok((
        parse_map_channel_int(parts[0], spec)?,
        parse_map_channel_int(parts[1], spec)?,
    ))
}

fn parse_map_channel_int(value: &str, spec: &str) -> Result<i32, String> {
    value.parse::<i32>().map_err(|_| {
        format!("syntax error, mapchan usage: [file.stream.channel|-1][:ofile.ostream]: '{spec}'")
    })
}

/// Parse a comma-separated `-vf` / `-af` chain into filter instances with
/// named options. `video == false` only allows the pass-through audio filters
/// that Oxmpeg currently registers.
pub fn parse_filter_chain(chain: &str, video: bool) -> Result<Vec<FilterSpec>, String> {
    if chain.trim().is_empty() {
        return Err("empty filter chain".to_string());
    }
    let mut specs = Vec::new();
    for element in chain.split(',') {
        let element = element.trim();
        if element.is_empty() {
            return Err(format!("empty filter in chain: '{chain}'"));
        }
        let allowed_video = [
            "hflip",
            "vflip",
            "hue",
            "eq",
            "crop",
            "fade",
            "transpose",
            "pad",
            "fps",
            "setpts",
            "format",
            "colorspace",
            "copy",
            "null",
        ];
        let allowed_audio = ["anull", "copy", "volume", "aresample", "asetpts"];
        let allowed = if video {
            &allowed_video[..]
        } else {
            &allowed_audio[..]
        };
        let spec = parse_filter_spec(element)?;
        if !allowed.contains(&spec.name.as_str()) {
            return Err(format!(
                "no such {}filter '{}' in chain '{chain}'",
                if video { "video " } else { "audio " },
                spec.name
            ));
        }
        specs.push(spec);
    }
    Ok(specs)
}

/// Parse one filter instance `name[:arg=value...]` or `name=arg...` with
/// positional `name:arg` values, used by `-vf`/`-af` chains and by
/// `-filter_complex` chains (FFmpeg `avfilter_graph_parse2`,
/// libavfilter/graphparser.c).
fn parse_filter_spec(element: &str) -> Result<FilterSpec, String> {
    let element = element.trim();
    if element.is_empty() {
        return Err("empty filter name".to_string());
    }
    let (name, rest) = match element.split_once('=') {
        Some((n, r)) => (n.trim(), Some(r.trim())),
        None => (element, None),
    };

    let values: Vec<&str> = match rest {
        None => Vec::new(),
        Some("") => return Err(format!("empty arguments for filter '{name}'")),
        Some(r) => r.split(':').map(str::trim).collect(),
    };
    let named = |keys: &[&str]| -> Result<Vec<(String, String)>, String> {
        if values.len() > keys.len() {
            return Err(format!(
                "too many arguments for filter '{name}': expected at most {}",
                keys.len()
            ));
        }
        if values.iter().all(|v| v.contains('=')) {
            let mut out = Vec::new();
            for value in &values {
                let (k, v) = value.split_once('=').expect("checked above");
                let k = k.trim();
                if !keys.contains(&k) {
                    return Err(format!("unknown option '{k}' for filter '{name}'"));
                }
                out.push((k.to_string(), v.trim().to_string()));
            }
            Ok(out)
        } else {
            Ok(keys
                .iter()
                .zip(values.iter())
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect())
        }
    };

    let args = match name {
        "hflip" | "vflip" | "copy" | "null" | "anull" => {
            if !values.is_empty() {
                return Err(format!("filter '{name}' takes no arguments"));
            }
            Vec::new()
        }
        "crop" => named(&["w", "h", "x", "y"])?,
        // vf_fade.c AVOption order: type, start_frame, nb_frames, alpha,
        // start_time, duration, color.
        "fade" => named(&[
            "type",
            "start_frame",
            "nb_frames",
            "alpha",
            "start_time",
            "duration",
            "color",
        ])?,
        "hue" => named(&["h", "s", "H", "b"])?,
        "eq" => named(&[
            "contrast",
            "brightness",
            "saturation",
            "gamma",
            "gamma_r",
            "gamma_g",
            "gamma_b",
            "gamma_weight",
            "eval",
        ])?,
        "pad" => named(&["w", "h", "x", "y", "color"])?,
        "transpose" => {
            let args = named(&["dir"])?;
            if let Some((_, value)) = args.first()
                && value.parse::<i32>().is_err()
            {
                return Err(format!("invalid transpose direction '{value}'"));
            }
            args
        }
        "fps" => {
            let args = named(&["fps"])?;
            if let Some((_, value)) = args.first() {
                parse_frame_rate(value).map_err(|e| format!("invalid fps value: {e}"))?;
            }
            args
        }
        "setpts" => named(&["expr", "strip_fps"])?,
        "asetpts" => named(&["expr"])?,
        "format" => named(&["pix_fmts"])?,
        // FFmpeg's first option is `all`, which this port does not convert
        // (it implies primaries/transfer conversion); space/range and the
        // input overrides are supported.
        "colorspace" => named(&["all", "space", "range", "ispace", "irange"])?,
        // `volume=<gain>` takes a single positional gain (linear factor or
        // `<n>dB`), like FFmpeg's af_volume.
        "volume" => named(&["volume"])?,
        // `aresample=44100:fltp` uses positional osr/osf like FFmpeg's
        // aresample, whose first two options are the output rate and format.
        "aresample" => named(&["osr", "osf"])?,
        // Filters outside the `-vf`/`-af` allowlists are parsed generically:
        // named `key=value` pairs keep their keys, positional values are kept
        // keyed by index so nothing is lost.
        _ => named_any(&values),
    };
    Ok(FilterSpec {
        name: name.to_string(),
        args,
    })
}

fn named_any(values: &[&str]) -> Vec<(String, String)> {
    if !values.is_empty() && values.iter().all(|v| v.contains('=')) {
        values
            .iter()
            .filter_map(|v| v.split_once('='))
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            .collect()
    } else {
        values
            .iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.trim().to_string()))
            .collect()
    }
}

/// Read a filter graph from a file for `-filter_complex_script` and
/// `-filter_script` (FFmpeg `read_file()`, fftools/cmdutils.c).
///
/// A missing file, an unreadable file and an empty (or whitespace-only) file
/// are reported as errors instead of silently producing an empty graph.
fn read_filter_script(path: &str) -> Result<String, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Could not read filter graph from '{path}': {e}"))?;
    if text.trim().is_empty() {
        return Err(format!("filter graph file '{path}' is empty"));
    }
    Ok(text)
}

/// Parse a `-filter_complex` graph: chains separated by `;`, each chain
/// `[in]filter[,filter...][out]` (FFmpeg opt_filter_complex(),
/// fftools/ffmpeg_opt.c:441).
pub fn parse_filter_complex(graph: &str) -> Result<FilterComplexGraph, String> {
    let mut chains = Vec::new();
    for raw in graph.split(';') {
        let chain = raw.trim();
        if chain.is_empty() {
            return Err(format!("empty filter chain in '{graph}'"));
        }
        chains.push(parse_filter_complex_chain(chain)?);
    }
    if chains.is_empty() {
        return Err("empty filter graph".to_string());
    }
    Ok(FilterComplexGraph { chains })
}

/// Scan a `[label]` starting at byte offset `i`, returning the label and the
/// offset just past the closing bracket.
fn scan_chain_label(s: &str, i: usize) -> Result<Option<(String, usize)>, String> {
    if !s[i..].starts_with('[') {
        return Ok(None);
    }
    let rest = &s[i + 1..];
    let Some(end) = rest.find(']') else {
        return Err(format!("unterminated label in '{s}'"));
    };
    let label = &rest[..end];
    if label.is_empty() || label.contains(['[', ']', ',', ';']) {
        return Err(format!("invalid label '[{label}]' in '{s}'"));
    }
    Ok(Some((label.to_string(), i + 1 + end + 1)))
}

fn parse_filter_complex_chain(chain: &str) -> Result<FilterChain, String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut outputs: Vec<String> = Vec::new();
    let mut filters: Vec<FilterSpec> = Vec::new();

    // Leading input labels, e.g. `0:v`.
    let mut i = 0usize;
    while let Some((label, end)) = scan_chain_label(chain, i)? {
        inputs.push(label);
        i = end;
    }
    // Filters run up to the next `[`; output labels follow them.
    let filter_end = chain[i..].find('[').map(|p| i + p).unwrap_or(chain.len());
    let filter_section = chain[i..filter_end].trim();
    if !filter_section.is_empty() {
        for element in filter_section.split(',') {
            if element.trim().is_empty() {
                return Err(format!("empty filter in chain: '{chain}'"));
            }
            filters.push(parse_filter_spec(element)?);
        }
    }
    // Trailing output labels, e.g. `v` for a later `-map [v]`.
    let mut j = filter_end;
    while let Some((label, end)) = scan_chain_label(chain, j)? {
        outputs.push(label);
        j = end;
    }
    if j != chain.len() {
        return Err(format!("unexpected text in filter chain '{chain}'"));
    }
    if filters.is_empty() {
        return Err(format!("empty filter chain: '{chain}'"));
    }
    Ok(FilterChain {
        inputs,
        filters,
        outputs,
    })
}

// ---------------------------------------------------------------------------
// -filter_complex resolution
// ---------------------------------------------------------------------------

/// One input stream visible to `-filter_complex` input-link binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputStreamInfo {
    /// Index of the stream inside its input file.
    pub index: usize,
    pub media_type: MediaType,
}

/// A `-filter_complex` graph resolved to the single-input/single-output path
/// this CLI can execute.
///
/// FFmpeg keeps the whole graph and binds every input pad to a decoder and
/// every output pad to an encoder (`fg_create` + `fg_complex_bind_input`,
/// fftools/ffmpeg_filter.c). Oxmpeg's pipeline carries at most one filter
/// graph per selected stream, so the graph is resolved to the linear path
/// between the source stream and the consumed output; other branches would
/// need multi-source graphs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexGraphPlan {
    /// Input file index the graph source binds to (`0` in `[0:v]`).
    pub source_file: usize,
    /// Stream index inside that input file.
    pub source_stream: usize,
    /// Media type shared by the source pad and the selected output pad.
    pub media_type: MediaType,
    /// Filters along the path from the source to the selected output.
    pub filters: Vec<FilterSpec>,
    /// Label of the selected output, `None` when it was unlabeled.
    pub output_label: Option<String>,
}

/// Parse a `-filter_complex` input link label such as `0:v` or `1:a:2` into
/// the file index, media type and stream index (FFmpeg `[file_id:stream_spec]`,
/// fftools/ffmpeg_filter.c fg_complex_bind_input()).
pub fn parse_stream_label(label: &str) -> Result<(usize, MediaType, usize), String> {
    let parts: Vec<&str> = label.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err(format!(
            "Invalid stream specifier '{label}' in filter graph (expected [file:v|a[:index]])"
        ));
    }
    let file: usize = parts[0]
        .parse()
        .map_err(|_| format!("Invalid file index in filter graph label '[{label}]'"))?;
    let media_type = match parts[1] {
        "v" => MediaType::Video,
        "a" => MediaType::Audio,
        other => {
            return Err(format!(
                "Unsupported stream specifier '{other}' in filter graph label '[{label}]'"
            ));
        }
    };
    let index = match parts.get(2) {
        Some(text) => text
            .parse::<usize>()
            .map_err(|_| format!("Invalid stream index in filter graph label '[{label}]'"))?,
        None => 0,
    };
    Ok((file, media_type, index))
}

/// Resolve a parsed `-filter_complex` graph to the path this CLI runs:
/// one input stream, a chain of filters and one selected output.
///
/// Output selection follows FFmpeg: `-map [label]` picks a labelled output,
/// otherwise every unlabeled output pad becomes an output stream and the last
/// one wins here. Input binding follows `fg_complex_bind_input()`: a label
/// first resolves against another chain's output and then against an input
/// stream (`[file:type[:index]]`); an unlabeled input takes the first unbound
/// input stream of the pad's media type.
pub fn resolve_filter_complex(
    graph: &FilterComplexGraph,
    maps: &[MapTarget],
    inputs: &[Vec<InputStreamInfo>],
) -> oxmpeg_core::Result<ComplexGraphPlan> {
    let fail = |msg: String| Error::Other(msg);

    // Output labels defined by the graph, and the unlabeled output pads in
    // chain order (a chain without a `[label]` ends in one).
    let mut label_defs: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut unlabeled_outputs: Vec<(usize, usize)> = Vec::new();
    for (chain_idx, chain) in graph.chains.iter().enumerate() {
        if chain.outputs.is_empty() {
            unlabeled_outputs.push((chain_idx, 0));
        }
        for (slot, label) in chain.outputs.iter().enumerate() {
            if label_defs
                .insert(label.as_str(), (chain_idx, slot))
                .is_some()
            {
                return Err(fail(format!(
                    "Duplicate output label '[{label}]' in filter graph"
                )));
            }
        }
    }

    // Which output the encoder consumes.
    let mapped: Vec<&str> = maps
        .iter()
        .filter_map(|m| match m {
            MapTarget::Label(label) => Some(label.as_str()),
            _ => None,
        })
        .collect();
    let (target_chain, target_slot, output_label) = match mapped.as_slice() {
        [] => {
            let &(chain_idx, slot) = unlabeled_outputs.last().ok_or_else(|| {
                fail("No unlabeled output in -filter_complex; map one with -map [label]".into())
            })?;
            (chain_idx, slot, None)
        }
        [label] => {
            let &(chain_idx, slot) = label_defs.get(label).ok_or_else(|| {
                fail(format!(
                    "Output with label '{label}' does not exist in any defined filter graph, or was already used elsewhere."
                ))
            })?;
            (chain_idx, slot, Some((*label).to_string()))
        }
        _ => {
            return Err(fail(
                "Only one -filter_complex output can be mapped to an output stream".into(),
            ));
        }
    };
    if target_slot != 0 {
        return Err(fail(format!(
            "Output pad {target_slot} of a filter is not supported; only the first output pad can be mapped"
        )));
    }

    // Walk the selected output back to its source, following labels across
    // chains and collecting the filters on the way.
    let mut chain_path = Vec::new();
    let mut source_label = None;
    let mut current = target_chain;
    let mut visited = HashSet::new();
    loop {
        if !visited.insert(current) {
            return Err(fail(format!(
                "Filter graph contains a cycle or a repeated chain through chain {current}"
            )));
        }
        chain_path.push(current);
        let chain = &graph.chains[current];
        if chain.inputs.len() > 1 {
            return Err(fail(format!(
                "Filter chains with multiple inputs are not supported (chain {current} has {})",
                chain.inputs.len()
            )));
        }
        match chain.inputs.first() {
            Some(label) => match label_defs.get(label.as_str()) {
                Some(&(prev, slot)) => {
                    if slot != 0 {
                        return Err(fail(format!(
                            "Input link '[{label}]' uses output pad {slot}, which is not supported"
                        )));
                    }
                    current = prev;
                }
                None => {
                    source_label = Some(label.clone());
                    break;
                }
            },
            None => break,
        }
    }
    chain_path.reverse();
    let filters: Vec<FilterSpec> = chain_path
        .iter()
        .flat_map(|&chain_idx| graph.chains[chain_idx].filters.iter().cloned())
        .collect();

    // The first filter's input pad decides the media type of the source.
    let first = filters
        .first()
        .ok_or_else(|| fail("Empty filter chain in -filter_complex".into()))?;
    let first_desc = find_filter_by_name(&first.name)
        .ok_or_else(|| fail(format!("No such filter: '{}'", first.name)))?
        .descriptor();
    let input_pad = first_desc
        .inputs
        .first()
        .ok_or_else(|| fail(format!("Filter '{}' has no input pads", first.name)))?;

    let (source_file, source_stream) = match &source_label {
        Some(label) => {
            let (file, label_type, index) = parse_stream_label(label).map_err(fail)?;
            if label_type != input_pad.media_type {
                return Err(fail(format!(
                    "Mismatched pads: input link '[{label}]' is {label_type} but filter '{}' has a {} input pad",
                    first.name, input_pad.media_type
                )));
            }
            let streams = inputs.get(file).ok_or_else(|| {
                fail(format!(
                    "Invalid file index {file} in filtergraph description; only {} input file(s)",
                    inputs.len()
                ))
            })?;
            let stream = streams
                .iter()
                .filter(|s| s.media_type == label_type)
                .nth(index)
                .ok_or_else(|| {
                    fail(format!(
                        "Stream specifier '{label}' in filtergraph description matches no streams"
                    ))
                })?;
            (file, stream.index)
        }
        None => {
            let mut bound = None;
            'search: for (file, streams) in inputs.iter().enumerate() {
                for stream in streams {
                    if stream.media_type == input_pad.media_type {
                        bound = Some((file, stream.index));
                        break 'search;
                    }
                }
            }
            bound.ok_or_else(|| {
                fail(format!(
                    "No {} input stream to feed the filter graph",
                    input_pad.media_type
                ))
            })?
        }
    };

    // The pipeline runs one media type end to end: the sink pad must match
    // the source pad so the same decoder/encoder slot can carry the frames.
    let last = filters.last().expect("filters is not empty");
    let last_desc = find_filter_by_name(&last.name)
        .ok_or_else(|| fail(format!("No such filter: '{}'", last.name)))?
        .descriptor();
    let output_pad = last_desc
        .outputs
        .first()
        .ok_or_else(|| fail(format!("Filter '{}' has no output pads", last.name)))?;
    if output_pad.media_type != input_pad.media_type {
        return Err(fail(format!(
            "Media type conversion in -filter_complex is not supported ({} input, {} output)",
            input_pad.media_type, output_pad.media_type
        )));
    }

    Ok(ComplexGraphPlan {
        source_file,
        source_stream,
        media_type: input_pad.media_type,
        filters,
        output_label,
    })
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    let opts = parse_args();

    init_tracing(&opts.loglevel);

    // Ctrl-C / SIGTERM cancel blocking I/O instead of leaving a read stuck.
    let interrupt = install_interrupt_handler();

    // ffprobe-style probe output is machine-readable: no banner around it.
    if !opts.hide_banner && !(opts.output.is_none() && probe_sections_requested(&opts)) {
        print_banner();
    }
    if opts.help {
        print_usage();
        return;
    }

    // List modes
    if opts.list_codecs {
        cmd_codecs();
        return;
    }
    if opts.list_formats {
        cmd_formats();
        return;
    }
    if opts.list_decoders {
        cmd_decoders();
        return;
    }
    if opts.list_encoders {
        cmd_encoders();
        return;
    }
    if opts.list_filters {
        cmd_filters();
        return;
    }
    if opts.list_muxers {
        cmd_muxers();
        return;
    }
    if opts.list_demuxers {
        cmd_demuxers();
        return;
    }
    if opts.list_pix_fmts {
        cmd_pix_fmts();
        return;
    }
    if opts.list_version {
        cmd_version();
        return;
    }
    if opts.list_l {
        cmd_l();
        return;
    }

    if opts.inputs.is_empty() {
        die("At least one input file is required. Use -i <file>.");
    }

    // No output file = probe mode (like ffprobe / ffmpeg -i with no output)
    if opts.output.is_none() {
        // `-show_format` / `-show_streams` / `-of` switch to ffprobe-style
        // section output, which takes a single input like ffprobe.
        if probe_sections_requested(&opts) {
            let input = &opts.inputs[0];
            if let Err(e) = cmd_probe_sections(input, &opts, &interrupt) {
                eprintln!("Error probing {input}: {e}");
                process::exit(1);
            }
            return;
        }
        for (index, input) in opts.inputs.iter().enumerate() {
            if let Err(e) = cmd_probe(
                input,
                opts.input_format_for(index),
                opts.subfps.as_deref(),
                &interrupt,
            ) {
                eprintln!("Error probing {input}: {e}");
                process::exit(1);
            }
        }
        return;
    }

    // Transcode/remux mode
    let mut benchmark = Benchmark::new(opts.benchmark, opts.benchmark_all);
    if let Err(e) = cmd_transcode(&opts, &interrupt, &mut benchmark) {
        eprintln!("Error: {e}");
        process::exit(1);
    }
    // FFmpeg prints the benchmark report only after a successful transcode
    // (fftools/ffmpeg.c: `if (ret >= 0 && do_benchmark)`).
    benchmark.print();
}

fn init_tracing(level: &str) {
    let filter = match level {
        "quiet" | "-8" => "off",
        "error" => "error",
        "warning" | "warn" => "warn",
        "info" => "info",
        "verbose" | "debug" => "debug",
        "trace" => "trace",
        other => other,
    };

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(filter)),
        )
        .with_target(true)
        .with_writer(io::stderr)
        .init();
}

/// Install SIGINT/SIGTERM handlers that cancel blocking I/O, modeled after
/// FFmpeg's `decode_interrupt_cb()` and `AVIOInterruptCB` (fftools/ffmpeg.c).
/// The flag is never cleared, so the first signal aborts the transcode loop.
fn install_interrupt_handler() -> Interrupt {
    let interrupt = Interrupt::new();
    let flag = interrupt.flag();
    for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        if let Err(e) = signal_hook::flag::register(signal, Arc::clone(&flag)) {
            eprintln!("Could not install handler for signal {signal}: {e}");
        }
    }
    interrupt
}

fn print_banner() {
    eprintln!("ffmpeg version oxmpeg (pure Rust FFmpeg rewrite)");
    eprintln!(
        "  built on {} with the oxmpeg codec/format/filter crates",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!("  configuration: --enable-oxmpeg --disable-ffmpeg-native");
}

fn print_usage() {
    println!("ffmpeg version oxmpeg (pure Rust FFmpeg rewrite)");
    println!();
    println!(
        "usage: oxmpeg-cli [global_options] [input_options] -i input_file [output_options] output_file"
    );
    println!("       oxmpeg-cli -i input_file                    (probe input)");
    println!(
        "       oxmpeg-cli -i input_file -show_format -show_streams -of json (ffprobe-style probe)"
    );
    println!("       (use - or pipe:0 for stdin, - or pipe:1 for stdout)");
    println!("       oxmpeg-cli -codecs | -formats | -decoders | -encoders");
    println!("       oxmpeg-cli -filters | -muxers | -demuxers | -pix_fmts | -version | -L");
    println!();
    println!("Global options:");
    println!("  -y                     overwrite output files without asking");
    println!("  -n                     never overwrite output files");
    println!("  -hide_banner           suppress the startup banner");
    println!("  -stats                 print progress statistics");
    println!("  -benchmark             add timings for benchmarking");
    println!("  -benchmark_all         add timings for each task");
    println!("  -v, -loglevel <level>  set logging level (quiet, error, warn, info, debug, trace)");
    println!("  -show_format           probe: print the format section");
    println!("  -show_streams          probe: print every stream section");
    println!("  -of, -print_format <fmt>  probe output format: json or default (INI)");
    println!("  -h, -help, --help      show this help");
    println!();
    println!("Input / output options:");
    println!("  -i <file>              input file (repeatable for multiple inputs)");
    println!("  -ss <time>             start at time (seconds, HH:MM:SS, or Ns/Nm/Nh/Nms)");
    println!("                         before -i: fast demuxer seek; after -i: accurate trim");
    println!("  -t <duration>          stop after duration");
    println!("  -to <time>             stop at time: before -i an input position, after -i an");
    println!("                         output position (-t wins when both are in one scope)");
    println!("  -copyts                keep input timestamps after an input -ss");
    println!("  -accurate_seek         drop packets before -ss after the seek (default)");
    println!("  -noaccurate_seek       start at the keyframe the seek landed on");
    println!("  -seek_timestamp        treat -ss as an absolute timestamp (do not add start time)");
    println!("  -map <spec>            map input stream: file[:v[:N]|a[:N]|s[:N]], or [label]");
    println!(
        "  -map_channel <spec>    map one audio channel: file.stream.channel[:ofile.ostream], or -1"
    );
    println!("  -filter_complex <gr>   build a filter graph; use -map [label] to select outputs");
    println!("  -filter_complex_script <file>  read the filter graph from a file (last one wins)");
    println!("  -lavfi <gr>            alias of -filter_complex");
    println!("  -filter_script[:v|:a] <file>   read a -vf / -af chain from a file");
    println!("  -c, -codec <codec>     select encoder for all streams ('copy' to remux)");
    println!("  -c:v, -vcodec <codec>  select video encoder ('copy' to remux video)");
    println!("  -c:a, -acodec <codec>  select audio encoder ('copy' to remux audio)");
    println!("  -c:s, -scodec <codec>  select subtitle encoder ('copy' to remux subtitles)");
    println!(
        "  -f <format>            force format: before -i the input demuxer (rawvideo), after it the output container"
    );
    println!(
        "  -f image2              write bitmap subtitle frames as PNG files into the output directory"
    );
    println!("  -b:v, -vb <bitrate>    video bitrate (e.g. 2M, 500k)");
    println!("  -b:a, -ab <bitrate>    audio bitrate");
    println!("  -q:v, -crf <value>     video quality (passed to the encoder)");
    println!("  -preset <name>         encoder preset");
    println!("  -threads <n|auto>      encoder thread count");
    println!("  -color_primaries <p>   output color primaries (e.g. bt709, bt2020)");
    println!("  -color_trc <t>         output transfer characteristic (e.g. bt709, smpte2084)");
    println!("  -colorspace <m>        output matrix coefficients (e.g. bt709, bt2020nc)");
    println!("  -color_range <r>       output color range: tv|mpeg|limited or pc|jpeg|full");
    println!("Input options (before -i):");
    println!("  -f <format>            force the input demuxer by name (e.g. wav, srt)");
    println!("  -f rawvideo            input is raw video frames (needs -video_size)");
    println!("  -s, -video_size <W>x<H> raw frame dimensions");
    println!("  -pix_fmt <fmt>         raw pixel format (yuv420p only)");
    println!(
        "  -r, -framerate <rate>  output frame rate (N, N/D or N.N); before -i, the raw input rate"
    );
    println!(
        "  -subfps <rate>         MicroDVD frame rate: fallback for an input without a header, frame rate for an output"
    );
    println!("  -frames:v, -vframes <n> stop after n video frames");
    println!(
        "  -vf <chain>            video filter chain (hflip,vflip,hue,eq,crop,fade,transpose,pad,fps,setpts,format)"
    );
    println!("  -af <chain>            audio filter chain (anull,copy,volume,aresample,asetpts)");
    println!("  -ar <rate>             output audio sample rate (resamples the audio)");
    println!("  -shortest              finish when the shortest selected stream ends");
    println!("  -vn / -an / -sn        disable video / audio / subtitle streams");
    println!("  -metadata key=value    set output file metadata");
    println!("  -metadata:s[:t[:i]] key=value  set stream metadata (t=v,a,s,d,t; i=index)");
    println!("  -metadata[:spec] k=v set output metadata (spec: g, s[:a:0], c[:0])");
    println!(
        "  -map_metadata[:spec] <i> copy metadata from input i (-1 to drop); spec as -metadata"
    );
    println!("  -map_chapters <i>      copy chapters from input i (-1 to drop)");
    println!("  -movflags +flag        container flags (e.g. +faststart, +frag_keyframe)");
    println!(
        "  -bsf:v <chain>         bitstream filters for video (e.g. extract_extradata=remove=1)"
    );
    println!();
    println!("Codec-private options of the form -key value are passed to the encoder.");
    println!();
    println!("Examples:");
    println!("  oxmpeg-cli -i input.mp4 -c copy -y output.mkv");
    println!("  oxmpeg-cli -ss 1 -t 2 -vf hflip -i input.mp4 out.mp4");
    println!("  oxmpeg-cli -i input.mp4 -map 0:a:0 -c:a pcm_s16le out.wav");
    println!(
        "  oxmpeg-cli -f rawvideo -pix_fmt yuv420p -s 64x48 -framerate 30 -i in.yuv -c:v h264 -b:v 100k -y out.h264"
    );
    println!(
        "  oxmpeg-cli -f rawvideo -pix_fmt yuv420p -s 64x48 -framerate 30 -i in.yuv -c:v hevc -b:v 300k -maxrate 300k -bufsize 60000 -f hevc -y out.hevc"
    );
}

// ---------------------------------------------------------------------------
// Probe (ffprobe equivalent)
// ---------------------------------------------------------------------------

fn format_duration(us: i64) -> String {
    let secs = us as f64 / 1_000_000.0;
    let h = (secs / 3600.0) as u32;
    let m = ((secs % 3600.0) / 60.0) as u32;
    let s = secs % 60.0;
    format!("{h:02}:{m:02}:{s:06.3}")
}

fn cmd_probe(
    path: &str,
    forced_format: Option<&str>,
    subfps: Option<&str>,
    interrupt: &Interrupt,
) -> oxmpeg_core::Result<()> {
    let subfps_options: Vec<(&str, &str)> =
        subfps.map(|fps| vec![("subfps", fps)]).unwrap_or_default();
    let mut ctx = open_input(path, forced_format, &subfps_options, interrupt)?;
    // Complete streams whose parameters the container header does not carry
    // (FFmpeg's avformat_find_stream_info()).
    ctx.find_stream_info()?;
    let format_name = ctx.format_name();

    eprintln!("Input #0, {format_name}, from '{path}':");
    let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let bitrate = if ctx.duration > 0 {
        (file_size as f64 * 8.0 / (ctx.duration as f64 / 1_000_000.0) / 1000.0).round() as i64
    } else {
        0
    };
    eprintln!(
        "  Duration: {}, start: {:.6}, bitrate: {bitrate} kb/s",
        format_duration(ctx.duration),
        ctx.start_time as f64 / 1_000_000.0
    );

    for (key, value) in ctx.metadata.iter() {
        eprintln!("    {key} : {value}");
    }

    for stream in &ctx.streams {
        let cp = &stream.codec_params;
        match cp.media_type {
            MediaType::Video => {
                eprintln!(
                    "    Stream #0:{}: Video: {}, {}, {}x{}, {} kb/s, {} tbr, {} tbn{}",
                    stream.index,
                    cp.codec_id.name(),
                    cp.pixel_format.name(),
                    cp.width,
                    cp.height,
                    cp.bit_rate / 1000,
                    frame_rate_from_time_base(stream.time_base),
                    stream.time_base,
                    if stream.is_attached_pic() {
                        " (attached pic)"
                    } else {
                        ""
                    },
                );
            }
            MediaType::Audio => {
                eprintln!(
                    "    Stream #0:{}: Audio: {}, {} Hz, {} ch, {}, {} kb/s, {} tbn",
                    stream.index,
                    cp.codec_id.name(),
                    cp.sample_rate,
                    cp.channel_layout.nb_channels,
                    cp.sample_format.name(),
                    cp.bit_rate / 1000,
                    stream.time_base,
                );
            }
            other => {
                eprintln!(
                    "    Stream #0:{}: {}: {}, {} tbn",
                    stream.index,
                    other,
                    cp.codec_id.name(),
                    stream.time_base,
                );
            }
        }
    }

    if !ctx.chapters.is_empty() {
        eprintln!("  Chapters:");
        for (i, chapter) in ctx.chapters.iter().enumerate() {
            let to_seconds =
                |ts: i64| ts as f64 * chapter.time_base.num as f64 / chapter.time_base.den as f64;
            if chapter.end == NOPTS_VALUE {
                eprintln!("    Chapter #{i}: start {:.6}", to_seconds(chapter.start));
            } else {
                eprintln!(
                    "    Chapter #{i}: start {:.6}, end {:.6}",
                    to_seconds(chapter.start),
                    to_seconds(chapter.end)
                );
            }
            if !chapter.metadata.is_empty() {
                eprintln!("      Metadata:");
                for (key, value) in chapter.metadata.iter() {
                    eprintln!("        {key:<15} : {value}");
                }
            }
        }
    }

    for program in &ctx.programs {
        eprintln!(
            "  Program {} (PMT PID {:#x}, PCR PID {:#x})",
            program.id, program.pmt_pid, program.pcr_pid
        );
        for &index in &program.stream_indices {
            eprintln!("    Stream #0:{index}");
        }
    }

    Ok(())
}

/// Whether `-show_format`, `-show_streams` or `-of` asked for ffprobe-style
/// section output instead of the human-readable probe.
fn probe_sections_requested(opts: &CliOptions) -> bool {
    opts.show_format || opts.show_streams || opts.output_format.is_some()
}

/// `-show_format -show_streams [-of json|default]`: print the requested
/// sections to stdout, like ffprobe.
fn cmd_probe_sections(
    path: &str,
    opts: &CliOptions,
    interrupt: &Interrupt,
) -> oxmpeg_core::Result<()> {
    let subfps_options: Vec<(&str, &str)> = opts
        .subfps
        .as_deref()
        .map(|fps| vec![("subfps", fps)])
        .unwrap_or_default();
    let mut ctx = open_input(path, opts.input_format_for(0), &subfps_options, interrupt)?;
    ctx.find_stream_info()?;
    let report = probe::build_report(&ctx, path, opts.show_format, opts.show_streams);
    let text = match opts.output_format.as_deref() {
        Some("json") => probe::render_json(&report),
        _ => probe::render_default(&report),
    };
    print!("{text}");
    Ok(())
}

fn frame_rate_from_time_base(tb: Rational) -> String {
    if tb.num == 0 || tb.den == 0 {
        "0".to_string()
    } else {
        format!("{}", tb.invert().to_f64())
    }
}

// ---------------------------------------------------------------------------
// Transcode / remux
// ---------------------------------------------------------------------------

/// Microsecond window `[start, end)` used to skip packets outside `-ss`/`-t`.
///
/// Times are in the packet timeline: after an input `-ss` the demuxer has
/// been seeked and (unless `-copyts`) packet timestamps are shifted by the
/// seek target, so the window is relative to that shifted timeline.
struct TimeWindow {
    start_us: i64,
    end_us: Option<i64>,
}

/// State of the `-ss` input seek for one input file.
#[derive(Debug, Clone, Copy)]
struct InputSeek {
    /// Absolute seek timestamp in AV_TIME_BASE units: the requested time plus
    /// the input start_time, like FFmpeg's `timestamp` in open_input_file().
    target_us: i64,
}

/// Per-input demuxer limits handed to run_pipeline(): the `-ss` seek already
/// applied to the input, indexed by input file in cmd_transcode(). Input `-t`
/// / `-to` limits are applied by time_window() from CliOptions directly.
#[derive(Default, Clone, Copy)]
struct InputLimits {
    seek: Option<InputSeek>,
}

fn nth_stream(input: &InputContext, media_type: MediaType, n: u32) -> Option<usize> {
    input
        .streams
        .iter()
        .filter(|s| s.codec_params.media_type == media_type)
        .nth(n as usize)
        .map(|s| s.index)
}

/// One input file selected for the output, with its chosen streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputSelection {
    /// Index into `CliOptions::inputs` and `cmd_transcode`'s open inputs.
    pub file: usize,
    pub video: Option<usize>,
    pub audio: Option<usize>,
    pub subtitle: Option<usize>,
}

/// Resolve `-map` targets to per-file stream selections, or apply the default
/// first-video/first-audio streams when no `-map` was given (FFmpeg with no
/// mappings, fftools/ffmpeg_opt.c: opt_map()).
///
/// `-map_channel` entries naming an input stream also imply a mapping of that
/// stream (FFmpeg documents `-map_channel` as implying `-map`).
fn select_streams(
    opts: &CliOptions,
    inputs: &[InputContext],
    mux_subtitles: bool,
    channel_maps: &[AudioChannelMap],
) -> oxmpeg_core::Result<Vec<InputSelection>> {
    let mut selections = Vec::new();
    for (file, input) in inputs.iter().enumerate() {
        let mut video = None;
        let mut audio = None;
        let mut subtitle = None;

        let file_maps: Vec<&MapTarget> = opts
            .maps
            .iter()
            .filter(|m| m.file() == Some(file))
            .collect();
        let channel_source = map_channel_source(channel_maps, file)?;

        if !file_maps.is_empty() {
            for target in file_maps.iter() {
                match target {
                    MapTarget::Video { index, .. } => {
                        if opts.video_disabled {
                            return Err(Error::Other(
                                "video stream mapped with -map but disabled with -vn".into(),
                            ));
                        }
                        let idx = nth_stream(input, MediaType::Video, *index).ok_or_else(|| {
                            Error::Other(format!(
                                "Stream specifier '{file}:v:{index}' matches no streams"
                            ))
                        })?;
                        if video.is_some() && video != Some(idx) {
                            return Err(Error::Other("Only one video stream can be mapped".into()));
                        }
                        video = Some(idx);
                    }
                    MapTarget::Audio { index, .. } => {
                        if opts.audio_disabled {
                            return Err(Error::Other(
                                "audio stream mapped with -map but disabled with -an".into(),
                            ));
                        }
                        let idx = nth_stream(input, MediaType::Audio, *index).ok_or_else(|| {
                            Error::Other(format!(
                                "Stream specifier '{file}:a:{index}' matches no streams"
                            ))
                        })?;
                        if audio.is_some() && audio != Some(idx) {
                            return Err(Error::Other("Only one audio stream can be mapped".into()));
                        }
                        audio = Some(idx);
                    }
                    MapTarget::Subtitle { index, .. } => {
                        if opts.subtitle_disabled {
                            return Err(Error::Other(
                                "subtitle stream mapped with -map but disabled with -sn".into(),
                            ));
                        }
                        let idx =
                            nth_stream(input, MediaType::Subtitle, *index).ok_or_else(|| {
                                Error::Other(format!(
                                    "Stream specifier '{file}:s:{index}' matches no streams"
                                ))
                            })?;
                        if subtitle.is_some() && subtitle != Some(idx) {
                            return Err(Error::Other(
                                "Only one subtitle stream can be mapped".into(),
                            ));
                        }
                        subtitle = Some(idx);
                    }
                    MapTarget::All { .. } => {
                        if !opts.video_disabled && video.is_none() {
                            video = nth_stream(input, MediaType::Video, 0);
                        }
                        if !opts.audio_disabled && audio.is_none() {
                            audio = nth_stream(input, MediaType::Audio, 0);
                        }
                        if mux_subtitles && !opts.subtitle_disabled && subtitle.is_none() {
                            subtitle = nth_stream(input, MediaType::Subtitle, 0);
                        }
                    }
                    // Labelled `-map [label]` entries have no input stream;
                    // they resolve against `-filter_complex` outputs.
                    MapTarget::Label(_) => {}
                }
            }
            if let Some(idx) = channel_source {
                if opts.audio_disabled {
                    return Err(Error::Other(
                        "audio stream mapped with -map_channel but disabled with -an".into(),
                    ));
                }
                match audio {
                    Some(prev) if prev != idx => {
                        return Err(Error::Other(format!(
                            "-map_channel selects stream #{file}.{idx} but -map selects #{file}.{prev}: each output stream can only contain channels from a single input stream"
                        )));
                    }
                    _ => audio = Some(idx),
                }
            }
        } else if opts.maps.is_empty() {
            // No -map anywhere: default to the first video/audio stream of
            // every input, like FFmpeg with default mappings. Subtitles are
            // only auto-mapped when the muxer can carry them
            // (map_auto_subtitle() checks the muxer's subtitle encoder).
            for stream in &input.streams {
                match stream.codec_params.media_type {
                    MediaType::Video if !opts.video_disabled && video.is_none() => {
                        video = Some(stream.index);
                    }
                    MediaType::Audio if !opts.audio_disabled && audio.is_none() => {
                        audio = Some(stream.index);
                    }
                    MediaType::Subtitle
                        if mux_subtitles && !opts.subtitle_disabled && subtitle.is_none() =>
                    {
                        subtitle = Some(stream.index);
                    }
                    _ => {}
                }
            }
        }
        // When -map was given but nothing targets this file, no streams are
        // selected from it, matching FFmpeg.

        // -map_channel implies its input stream even when no -map targets
        // this file (FFmpeg documents it as implying -map). This also
        // overrides the default first-audio pick above.
        if file_maps.is_empty()
            && let Some(idx) = channel_source
        {
            if opts.audio_disabled {
                return Err(Error::Other(
                    "audio stream mapped with -map_channel but disabled with -an".into(),
                ));
            }
            audio = Some(idx);
        }

        if video.is_some() || audio.is_some() || subtitle.is_some() {
            selections.push(InputSelection {
                file,
                video,
                audio,
                subtitle,
            });
        }
    }

    if selections.is_empty() {
        return Err(Error::Other("No streams selected for output".into()));
    }
    Ok(selections)
}

/// The input stream selected by `-map_channel` entries for `file`.
///
/// FFmpeg's per-output pan filter can only read channels from one input
/// stream (doc/ffmpeg.texi: "each output stream can only contain channels
/// from a single input stream"), so entries naming different streams of the
/// same file are an error.
fn map_channel_source(maps: &[AudioChannelMap], file: usize) -> oxmpeg_core::Result<Option<usize>> {
    let mut source = None;
    for map in maps {
        if map.is_mute() || map.file != file as i32 {
            continue;
        }
        let idx = usize::try_from(map.stream).map_err(|_| {
            Error::Other(format!(
                "mapchan: invalid input stream index: {}",
                map.stream
            ))
        })?;
        match source {
            Some(prev) if prev != idx => {
                return Err(Error::Other(format!(
                    "mapchan: cannot combine channels of streams #{file}.{prev} and #{file}.{idx}: each output stream can only contain channels from a single input stream"
                )));
            }
            _ => source = Some(idx),
        }
    }
    Ok(source)
}

/// Validate `-map_channel` entries against the opened inputs. An optional
/// entry (trailing `?`) with a nonexistent channel is kept but muted, which is
/// what FFmpeg's pan filter ends up doing (FFmpeg opt_map_channel(),
/// fftools/ffmpeg_opt.c).
fn resolve_map_channels(
    opts: &CliOptions,
    inputs: &[InputContext],
) -> oxmpeg_core::Result<Vec<AudioChannelMap>> {
    let mut resolved = Vec::with_capacity(opts.map_channels.len());
    for map in &opts.map_channels {
        if map.ofile < -1 || map.ofile > 0 {
            return Err(Error::Other(format!(
                "mapchan: invalid output file index: {} (only one output file)",
                map.ofile
            )));
        }
        // Each requested ordinal below this one becomes an output stream, so
        // an unbounded index would allocate that many duplicate streams.
        if map.ostream < -1 || map.ostream >= MAX_MAP_CHANNEL_OUTPUT_STREAMS {
            return Err(Error::Other(format!(
                "mapchan: invalid output stream index: {} (at most {} audio output streams)",
                map.ostream,
                MAX_MAP_CHANNEL_OUTPUT_STREAMS - 1
            )));
        }
        if map.is_mute() {
            resolved.push(*map);
            continue;
        }
        let file = map.file;
        if file < 0 || file as usize >= inputs.len() {
            return Err(Error::Other(format!(
                "mapchan: invalid input file index: {file}"
            )));
        }
        let input = &inputs[file as usize];
        if map.stream < 0 || map.stream as usize >= input.streams.len() {
            return Err(Error::Other(format!(
                "mapchan: invalid input file stream index #{}.{}",
                file, map.stream
            )));
        }
        let stream = &input.streams[map.stream as usize];
        if stream.codec_params.media_type != MediaType::Audio {
            return Err(Error::Other(format!(
                "mapchan: stream #{}.{} is not an audio stream",
                file, map.stream
            )));
        }
        let channels = stream.codec_params.channel_layout.nb_channels;
        if map.channel < 0 || map.channel >= channels {
            if map.optional {
                // FFmpeg keeps the entry; the pan filter then reads a
                // nonexistent channel, which comes out as silence. Model
                // that by muting the channel.
                debug!(
                    "mapchan: invalid audio channel #{}.{}.{}, muting it",
                    file, map.stream, map.channel
                );
                let mut muted = *map;
                muted.channel = -1;
                resolved.push(muted);
                continue;
            }
            return Err(Error::Other(format!(
                "mapchan: invalid audio channel #{}.{}.{}\nTo ignore this, add a trailing '?' to the map_channel.",
                file, map.stream, map.channel
            )));
        }
        resolved.push(*map);
    }
    Ok(resolved)
}

/// Split `-map_channel` entries into per-output-stream channel lists.
///
/// The outer index is the output audio stream's 0-based ordinal (the
/// `ostream` field of an entry, global stream indices being meaningless with
/// a single output file). Each inner vector lists the source channel for
/// every output channel, in `-map_channel` order; `-1` means a muted channel.
/// An empty inner vector means "no mapping": the stream passes through
/// unchanged.
///
/// FFmpeg applies entries without an output specifier to every audio output
/// stream (fftools/ffmpeg_opt.c: new_audio_stream()), so untargeted entries
/// are copied into all groups. Stream 0 always exists (the default audio
/// mapping creates it), and an explicit `:ofile.ostream` creates the stream
/// when it does not.
pub fn audio_channel_groups(
    maps: &[AudioChannelMap],
    file: usize,
    stream_idx: usize,
) -> oxmpeg_core::Result<Vec<Vec<i32>>> {
    let applicable: Vec<&AudioChannelMap> = maps
        .iter()
        .filter(|map| map.is_mute() || (map.file == file as i32 && map.stream == stream_idx as i32))
        .collect();
    if applicable.is_empty() {
        return Ok(vec![Vec::new()]);
    }

    // Every index up to the largest requested one gets a stream, so an
    // explicit `:ofile.ostream` really lands on that stream ordinal; the
    // gaps keep the plain passthrough (empty map), like the streams `-map`
    // would have created in FFmpeg at those indices.
    let last = applicable
        .iter()
        .filter(|map| map.ostream >= 0)
        .map(|map| map.ostream)
        .max()
        .unwrap_or(0);

    let mut groups = Vec::with_capacity(last as usize + 1);
    for id in 0..=last {
        let group: Vec<i32> = applicable
            .iter()
            .filter(|map| map.ostream < 0 || map.ostream == id)
            .map(|map| map.channel)
            .collect();
        groups.push(group);
    }
    Ok(groups)
}

/// FFmpeg's `av_channel_layout_default()` (formerly
/// `av_get_default_channel_layout()`): the first named layout with the
/// requested channel count in `channel_layout_map`
/// (libavutil/channel_layout.c), unspecified otherwise.
fn default_channel_layout(channels: usize) -> ChannelLayout {
    fn native(channels: &[Channel]) -> ChannelLayout {
        ChannelLayout {
            order: ChannelOrder::Native,
            nb_channels: i32::try_from(channels.len()).unwrap_or(i32::MAX),
            channels: channels.to_vec(),
        }
    }
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        // 2.1
        3 => native(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::LowFrequency,
        ]),
        // 4.0
        4 => native(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::BackCenter,
        ]),
        // 5.0
        5 => native(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::BackLeft,
            Channel::BackRight,
        ]),
        // 5.1
        6 => ChannelLayout::surround_5_1(),
        // 6.1
        7 => native(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::BackCenter,
            Channel::SideLeft,
            Channel::SideRight,
        ]),
        // 7.1
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(i32::try_from(n).unwrap_or(i32::MAX)),
    }
}

/// Extract/remix audio channels: output channel `i` is source channel
/// `map[i]`, or silence when it is `-1`. The sample format, rate and
/// timestamps are preserved; only the channel count and layout change, like
/// FFmpeg's `pan` filter inserted for `-map_channel`.
pub fn map_audio_channels(frame: &Frame, map: &[i32]) -> oxmpeg_core::Result<Frame> {
    if map.is_empty() {
        return Ok(frame.clone());
    }
    let audio = frame.audio().ok_or(Error::InvalidData)?;
    let src_channels = if audio.channel_layout.nb_channels > 0 {
        audio.channel_layout.nb_channels as usize
    } else if audio.format.is_planar() {
        audio.planes.len().max(1)
    } else {
        1
    };
    for &channel in map {
        if channel < -1 || (channel >= 0 && channel as usize >= src_channels) {
            return Err(Error::Other(format!(
                "mapchan: invalid audio channel {channel} (stream has {src_channels} channels)"
            )));
        }
    }
    let bytes = audio.format.bytes_per_sample();
    if bytes == 0 {
        return Err(Error::InvalidArgument);
    }
    // Silence in the source sample format: unsigned 8-bit is biased by 128
    // (FFmpeg's swresample fills U8 silence with 0x80), every other format
    // represents silence as all-zero bytes.
    let silence: u8 = match audio.format {
        SampleFormat::U8 | SampleFormat::U8p => 0x80,
        _ => 0,
    };
    let nb_samples = audio.nb_samples as usize;
    let out_channels = map.len();

    let planes: Vec<FramePlane> = if audio.format.is_planar() {
        map.iter()
            .map(|&channel| {
                let data = if channel < 0 {
                    vec![silence; nb_samples * bytes]
                } else {
                    let plane = audio
                        .planes
                        .get(channel as usize)
                        .ok_or(Error::InvalidData)?;
                    audio_plane_bytes(plane, nb_samples * bytes)?.to_vec()
                };
                Ok(FramePlane {
                    buffer: Buffer::from_slice(&data),
                    offset: 0,
                    linesize: data.len(),
                })
            })
            .collect::<oxmpeg_core::Result<_>>()?
    } else {
        let plane = audio.planes.first().ok_or(Error::InvalidData)?;
        let src = audio_plane_bytes(plane, nb_samples * src_channels * bytes)?;
        let mut data = Vec::with_capacity(nb_samples * out_channels * bytes);
        for sample in 0..nb_samples {
            for &channel in map {
                if channel < 0 {
                    data.extend(std::iter::repeat_n(silence, bytes));
                } else {
                    let offset = (sample * src_channels + channel as usize) * bytes;
                    data.extend_from_slice(&src[offset..offset + bytes]);
                }
            }
        }
        vec![FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: data.len(),
        }]
    };

    let mut out = frame.clone();
    if let Some(audio) = out.audio_mut() {
        audio.planes = planes;
        audio.channel_layout = default_channel_layout(out_channels);
    }
    Ok(out)
}

fn audio_plane_bytes(plane: &FramePlane, len: usize) -> oxmpeg_core::Result<&[u8]> {
    let end = plane.offset.checked_add(len).ok_or(Error::InvalidData)?;
    plane
        .buffer
        .data()
        .get(plane.offset..end)
        .ok_or(Error::InvalidData)
}

fn stream_duration_us(stream: &Stream, fallback_us: i64) -> i64 {
    if stream.time_base.num != 0 && stream.time_base.den != 0 && stream.duration > 0 {
        rescale_q(
            stream.duration,
            stream.time_base,
            Rational::new(1, 1_000_000),
        )
    } else {
        fallback_us
    }
}

fn time_window(
    opts: &CliOptions,
    file: usize,
    seek: Option<InputSeek>,
) -> oxmpeg_core::Result<Option<TimeWindow>> {
    // Input -ss trim: after the demuxer seek, accurate_seek drops packets
    // before the target. Timestamps are already shifted unless -copyts, so
    // the threshold is 0 in the default case and the absolute target with
    // -copyts (FFmpeg's trim_start_us, ffmpeg_demux.c).
    let mut start_us = 0i64;
    if let Some(s) = seek
        && opts.accurate_seek
    {
        start_us = if opts.copy_ts { s.target_us } else { 0 };
    }
    // Output -ss: trim from that position in the output timeline.
    if let Some(ss) = opts.seek_us {
        start_us = start_us.max(ss.max(0));
    }

    let mut end_us: Option<i64> = None;
    // Output -t: duration counted from the output -ss position.
    if let Some(t) = opts.duration_us {
        let base = opts.seek_us.map(|s| s.max(0)).unwrap_or(0);
        end_us = Some(base.saturating_add(t.max(0)));
    }
    // Output -to: an absolute position in the output timeline. -t and -to in
    // the same scope cannot be used together: FFmpeg keeps -t and ignores
    // -to (ffmpeg_mux_init.c of_open).
    if let Some(to) = opts.output_to_us {
        if opts.duration_us.is_some() {
            warn!(target: "oxmpeg_cli", "-t and -to cannot be used together; using -t.");
        } else {
            let base = opts.seek_us.unwrap_or(0);
            if to <= base {
                return Err(Error::Other("-to value smaller than -ss; aborting.".into()));
            }
            end_us = Some(end_us.map_or(to, |e| e.min(to)));
        }
    }
    // Input -t / -to: both limit how much of the input is read, and both are
    // durations counted from the input -ss position. -to is a position, so
    // FFmpeg converts it with `recording_time = stop_time - start_time`
    // (ffmpeg_demux.c open_input_file); -t wins when the two share a scope.
    let input_t = opts.input_duration_us.get(file).copied().flatten();
    let input_to = opts.input_to_us.get(file).copied().flatten();
    let input_recording_us = if let Some(t) = input_t {
        if input_to.is_some() {
            warn!(target: "oxmpeg_cli", "-t and -to cannot be used together; using -t.");
        }
        Some(t)
    } else if let Some(to) = input_to {
        let ss = opts.input_seek_us.get(file).copied().flatten().unwrap_or(0);
        if to <= ss {
            return Err(Error::Other("-to value smaller than -ss; aborting.".into()));
        }
        Some(to - ss)
    } else {
        None
    };
    if let Some(t) = input_recording_us {
        // With -copyts the timestamps are not shifted, so the limit is
        // relative to the seek target.
        let end = match seek {
            Some(s) if opts.copy_ts => s.target_us.saturating_add(t.max(0)),
            _ => t.max(0),
        };
        end_us = Some(end_us.map_or(end, |e| e.min(end)));
    }

    // -shortest is not part of this window: it is enforced on the output
    // packets across all pipelines (see ShortestState).

    Ok(
        if start_us == 0 && end_us.is_none() && !(seek.is_some() && opts.accurate_seek) {
            None
        } else {
            Some(TimeWindow { start_us, end_us })
        },
    )
}

/// End timestamp (microseconds, output timeline) of one selected input stream,
/// used as the expected end of its output stream for `-shortest`.
fn selected_stream_end_us(
    opts: &CliOptions,
    input: &InputContext,
    stream_index: usize,
    seek: Option<InputSeek>,
) -> Option<i64> {
    let stream = input.streams.get(stream_index)?;
    let duration = stream_duration_us(stream, input.duration);
    if duration <= 0 {
        return None;
    }
    match seek {
        // -copyts keeps the absolute timestamps, so the stream still ends at
        // the seek target plus its own length.
        Some(s) if opts.copy_ts => Some(s.target_us.saturating_add(duration)),
        // After an input -ss the demuxer is seeked and timestamps are
        // shifted: only the part after the target is left.
        Some(s) => {
            let remaining = duration.saturating_sub(s.target_us);
            (remaining > 0).then_some(remaining)
        }
        None => Some(duration),
    }
}

/// One output stream's progress for `-shortest`.
struct ShortestStream {
    /// Time base of the packets sent to this stream.
    time_base: Rational,
    /// Packets waiting for the shortest stream, in mux order.
    fifo: VecDeque<Packet>,
    /// End timestamp (pts + duration, microseconds) of the newest packet.
    head_us: Option<i64>,
    /// Container duration hint: the stream ends once its head reaches this,
    /// which is how a sequential demux loop sees an EOF that FFmpeg's parallel
    /// demuxer threads detect per stream.
    expected_end_us: Option<i64>,
    /// No more packets are accepted: the stream is at or past the shortest.
    finished: bool,
}

/// Buffering cap per stream, FFmpeg's default `-shortest_buf_duration` (10 s):
/// past it the oldest packets are released, so a stream that never reports its
/// end cannot grow the queue without bound (sq's overflow_heartbeat()).
const SHORTEST_BUF_DURATION_US: i64 = 10_000_000;

/// `-shortest` bookkeeping, following FFmpeg's sync queue
/// (fftools/sync_queue.c): packets are buffered per output stream and released
/// while they end at or before the head of the slowest stream. When the
/// shortest stream ends, its end becomes the deadline, every stream ahead of it
/// is finished, and their remaining packets are dropped.
///
/// FFmpeg runs this queue while input threads deliver packets in parallel. This
/// CLI demuxes one input at a time, so the queue also holds packets of a long
/// input that is processed before a short one until the short stream speaks.
struct ShortestState {
    /// Only an output with several streams is affected: FFmpeg creates no
    /// sync queue for a single stream.
    enabled: bool,
    streams: Vec<ShortestStream>,
    /// Deadline (microseconds): end of the shortest finished stream.
    limit_us: Option<i64>,
    /// Packets released by the last send/flush, ready for the muxer.
    ready: Vec<Packet>,
}

impl ShortestState {
    fn new(enabled: bool, streams: &[Stream], expected_ends: &[Option<i64>]) -> Self {
        Self {
            enabled: enabled && streams.len() > 1,
            streams: streams
                .iter()
                .enumerate()
                .map(|(index, stream)| ShortestStream {
                    time_base: stream.time_base,
                    fifo: VecDeque::new(),
                    head_us: None,
                    expected_end_us: expected_ends.get(index).copied().flatten(),
                    finished: false,
                })
                .collect(),
            limit_us: None,
            ready: Vec::new(),
        }
    }

    /// End timestamp of `packet` in microseconds.
    fn packet_end_us(time_base: Rational, packet: &Packet) -> Option<i64> {
        let pts = if packet.pts != NOPTS_VALUE {
            packet.pts
        } else {
            packet.dts
        };
        if pts == NOPTS_VALUE {
            return None;
        }
        Some(rescale_q(
            pts.saturating_add(packet.duration.max(0)),
            time_base,
            av_time_base_q(),
        ))
    }

    /// Queues a packet for `stream_index`. Mirrors FFmpeg's `sq_send()`: a
    /// finished stream rejects packets, and a stream whose head passes the
    /// shortest finished one is finished too.
    fn send(&mut self, stream_index: usize, packet: &Packet) {
        if !self.enabled {
            self.ready.push(packet.clone());
            return;
        }
        let Some(stream) = self.streams.get(stream_index) else {
            self.ready.push(packet.clone());
            return;
        };
        if stream.finished {
            return;
        }
        let time_base = stream.time_base;
        if let Some(end) = Self::packet_end_us(time_base, packet) {
            let stream = &mut self.streams[stream_index];
            if stream.head_us.is_none_or(|head| end > head) {
                stream.head_us = Some(end);
            }
        }
        self.streams[stream_index].fifo.push_back(packet.clone());

        let stream = &self.streams[stream_index];
        let past_limit = self
            .limit_us
            .is_some_and(|limit| stream.head_us.is_some_and(|head| head >= limit));
        let past_hint = stream.head_us.is_some_and(|head| {
            stream
                .expected_end_us
                .is_some_and(|expected| head >= expected)
        });
        if past_limit || past_hint {
            self.finish_stream(stream_index);
        }
        self.flush();
    }

    /// Releases every buffered packet that is safe to mux.
    fn flush(&mut self) {
        if !self.enabled {
            return;
        }
        let queue_head = self.queue_head();
        for stream_index in 0..self.streams.len() {
            loop {
                let stream = &self.streams[stream_index];
                let Some(front) = stream.fifo.front() else {
                    break;
                };
                let end = Self::packet_end_us(stream.time_base, front);
                let release = match end {
                    // Untimestamped packets pass through (sq: "Frames with no
                    // timestamps are just passed through").
                    None => true,
                    Some(end) => match queue_head {
                        // Release frames that do not end after the slowest
                        // stream's head, or the oldest ones once the stream is
                        // ahead of its own tail by the buffering cap.
                        Some(head) => {
                            end <= head
                                || stream
                                    .head_us
                                    .is_some_and(|head| head - end > SHORTEST_BUF_DURATION_US)
                        }
                        None => stream
                            .head_us
                            .is_some_and(|head| head - end > SHORTEST_BUF_DURATION_US),
                    },
                };
                if !release {
                    break;
                }
                let packet = self.streams[stream_index]
                    .fifo
                    .pop_front()
                    .expect("the front packet exists");
                self.ready.push(packet);
            }
        }
    }

    /// Head timestamp of the whole queue: the smallest head among the streams,
    /// or None while a stream has not sent anything yet (queue_head_update()).
    fn queue_head(&self) -> Option<i64> {
        let mut head: Option<i64> = None;
        for stream in &self.streams {
            match stream.head_us {
                Some(ts) => head = Some(head.map_or(ts, |h: i64| h.min(ts))),
                None if stream.finished => {}
                None => return None,
            }
        }
        head
    }

    /// Marks a stream finished and cuts every stream whose head is at or past
    /// it, like `finish_stream()` in sync_queue.c.
    fn finish_stream(&mut self, stream_index: usize) {
        let stream = &mut self.streams[stream_index];
        stream.finished = true;
        let Some(head) = stream.head_us else {
            return;
        };
        if self.limit_us.is_none_or(|limit| head < limit) {
            self.limit_us = Some(head);
        }
        let limit = self.limit_us.unwrap_or(head);
        for (index, stream) in self.streams.iter_mut().enumerate() {
            if index != stream_index && stream.head_us.is_some_and(|head| head >= limit) {
                stream.finished = true;
            }
        }
    }

    /// Finishes the streams produced by one pipeline once its encoders drained,
    /// then releases what the new deadline allows.
    fn finish_pipeline(&mut self, stream_indices: &[usize]) {
        if !self.enabled {
            return;
        }
        for &index in stream_indices {
            self.finish_stream(index);
        }
        self.flush();
    }

    /// True when every stream of the pipeline is finished: the remaining
    /// packets would only be dropped, so the demux loop can stop.
    fn pipeline_finished(&self, stream_indices: &[usize]) -> bool {
        self.enabled
            && !stream_indices.is_empty()
            && stream_indices.iter().all(|&index| {
                self.streams
                    .get(index)
                    .is_some_and(|stream| stream.finished)
            })
    }

    /// Packets released since the last call.
    fn take_ready(&mut self) -> std::vec::Drain<'_, Packet> {
        self.ready.drain(..)
    }
}

/// Muxer sink with `-shortest` queueing applied to every packet.
struct OutputSink<'a> {
    output: &'a mut OutputContext,
    shortest: &'a mut ShortestState,
}

impl OutputSink<'_> {
    /// Queues the packet and writes whatever the shortest stream allows.
    fn write_packet(&mut self, packet: &Packet) -> oxmpeg_core::Result<()> {
        self.write_packet_as(packet.stream_index, packet)
    }

    /// Same, for a packet whose stream index must be given explicitly (copy
    /// paths carry the demuxer index, which can differ from the muxer's).
    fn write_packet_as(&mut self, stream_index: usize, packet: &Packet) -> oxmpeg_core::Result<()> {
        self.shortest.send(stream_index, packet);
        for packet in self.shortest.take_ready() {
            self.output.write_packet(&packet)?;
        }
        Ok(())
    }

    /// Ends one pipeline's streams and writes everything left before the
    /// shortest stream's deadline.
    fn finish_pipeline(&mut self, stream_indices: &[usize]) -> oxmpeg_core::Result<()> {
        self.shortest.finish_pipeline(stream_indices);
        for packet in self.shortest.take_ready() {
            self.output.write_packet(&packet)?;
        }
        Ok(())
    }
}

/// Rational for AV_TIME_BASE units (1/1_000_000), the timeline `-ss`/`-t`
/// values and `InputContext::start_time` use.
fn av_time_base_q() -> Rational {
    Rational::new(1, 1_000_000)
}

/// Perform the `-ss` input seek on one demuxer, like FFmpeg's
/// open_input_file() (`avformat_seek_file(ic, -1, INT64_MIN, timestamp,
/// timestamp, 0)`).
///
/// The seek target is the requested time plus the input's start_time (unless
/// `-seek_timestamp`), and the seek goes to the default stream (first video,
/// otherwise the first stream), like `av_find_default_stream_index()`.
/// A demuxer that cannot seek is only a warning: FFmpeg still shifts the
/// timestamps and lets the accurate-seek trim drop frames.
fn seek_input(input: &mut InputContext, seek_us: i64, opts: &CliOptions) -> InputSeek {
    let start_time = if opts.seek_timestamp || input.start_time == NOPTS_VALUE {
        0
    } else {
        input.start_time
    };
    let target_us = seek_us.saturating_add(start_time);
    let state = InputSeek { target_us };

    let stream_idx = input
        .streams
        .iter()
        .position(|s| s.codec_params.media_type == MediaType::Video)
        .or_else(|| (!input.streams.is_empty()).then_some(0));
    let Some(stream_idx) = stream_idx else {
        warn!(target: "oxmpeg_cli", "-ss {seek_us}: input has no streams to seek");
        return state;
    };
    let time_base = input.streams[stream_idx].time_base;
    if time_base.num == 0 || time_base.den == 0 {
        warn!(target: "oxmpeg_cli", "-ss {seek_us}: stream #{stream_idx} has no time base");
        return state;
    }
    let timestamp = rescale_q(target_us, av_time_base_q(), time_base);
    match input.seek(stream_idx, timestamp, SeekFlags::empty()) {
        Ok(()) => {
            debug!(
                target: "oxmpeg_cli",
                "-ss {seek_us}: seeked stream #{stream_idx} to {timestamp} ({} us)",
                target_us
            );
        }
        Err(e) => {
            // FFmpeg: "could not seek to position %0.3f" and keeps going.
            warn!(
                target: "oxmpeg_cli",
                "could not seek to position {:.3}: {e}",
                target_us as f64 / 1_000_000.0
            );
        }
    }
    state
}

fn packet_time_us(pkt: &Packet, stream: &Stream) -> Option<i64> {
    // Demux in decode order: DTS is monotonic, and for stream copy FFmpeg
    // also bounds the output window by DTS when discarding packets. Using PTS
    // here would let reordered B-frames with PTS past -t extend the window.
    let ts = if pkt.dts != NOPTS_VALUE {
        pkt.dts
    } else if pkt.pts != NOPTS_VALUE {
        pkt.pts
    } else {
        return None;
    };
    if stream.time_base.num == 0 || stream.time_base.den == 0 {
        return None;
    }
    Some(rescale_q(ts, stream.time_base, Rational::new(1, 1_000_000)))
}

/// End of a packet in AV_TIME_BASE units, from its DTS and duration.
/// `None` when the packet carries no usable duration.
fn packet_end_us(pkt: &Packet, stream: &Stream) -> Option<i64> {
    let start = packet_time_us(pkt, stream)?;
    if pkt.duration <= 0 {
        return None;
    }
    Some(start.saturating_add(rescale_q(pkt.duration, stream.time_base, av_time_base_q())))
}

/// Trim a decoded audio frame to the `-ss`/`-t`/`-to` window.
///
/// FFmpeg inserts an `atrim` filter with `starti`/`durationi` in front of the
/// user graph for the input options and after it for the output options
/// (ffmpeg_filter.c insert_trim). Whole packets cannot express the window,
/// because one PCM packet is thousands of samples long, so the excess samples
/// of a straddling frame are cut here. Video and subtitle frames are left
/// alone: their packets are dropped whole, like FFmpeg's non-filtered paths.
fn trim_audio_frame(
    mut frame: Frame,
    window: &TimeWindow,
    stream_tb: Rational,
) -> oxmpeg_core::Result<Option<Frame>> {
    let Some(audio) = frame.audio() else {
        return Ok(Some(frame));
    };
    let rate = audio.sample_rate;
    let nb_samples = i64::from(audio.nb_samples);
    // The decoder may leave the frame time base unset (the Symphonia adapter
    // stamps only the packet PTS), so fall back to the stream's.
    let tb = if frame.time_base.num > 0 && frame.time_base.den > 0 {
        frame.time_base
    } else {
        stream_tb
    };
    if rate == 0 || nb_samples == 0 || tb.num <= 0 || tb.den <= 0 || frame.pts == NOPTS_VALUE {
        return Ok(Some(frame));
    }
    let us = av_time_base_q();
    let sample_tb = rate_time_base(rate);
    // Window bounds on the frame's timestamp grid: the start rounds up so no
    // sample before -ss survives, the end rounds down.
    let start_ts = rescale_q_rnd(window.start_us, us, tb, Rounding::Up, false);
    let end_ts = window
        .end_us
        .map(|e| rescale_q_rnd(e, us, tb, Rounding::Down, false));
    let frame_end = frame
        .pts
        .saturating_add(rescale_q(nb_samples, sample_tb, tb));

    if let Some(end) = end_ts
        && frame.pts >= end
    {
        return Ok(None);
    }
    if frame_end <= start_ts {
        return Ok(None);
    }
    let skip = if frame.pts < start_ts {
        rescale_q_rnd(start_ts - frame.pts, tb, sample_tb, Rounding::Up, false).min(nb_samples)
    } else {
        0
    };
    let keep = match end_ts {
        Some(end) if frame_end > end => {
            let cut = rescale_q_rnd(end - frame.pts, tb, sample_tb, Rounding::Down, false);
            (cut - skip).clamp(0, nb_samples - skip)
        }
        _ => nb_samples - skip,
    };
    if keep <= 0 {
        return Ok(None);
    }
    if skip == 0 && keep == nb_samples {
        return Ok(Some(frame));
    }

    let skip_n = skip as usize;
    let keep_n = keep as usize;
    let Some(audio) = frame.audio_mut() else {
        return Ok(Some(frame));
    };
    let bytes_per_sample = audio.format.bytes_per_sample();
    let channels = audio.channel_layout.nb_channels.max(1) as usize;
    // Planar layouts store one channel per plane; packed layouts interleave
    // every channel in one plane, so a sample step covers all of them.
    let stride = if audio.format.is_planar() {
        bytes_per_sample
    } else {
        bytes_per_sample * channels
    };
    for plane in &mut audio.planes {
        let start = plane.offset + skip_n * stride;
        let end = start + keep_n * stride;
        let Some(data) = plane.buffer.data().get(start..end) else {
            return Err(Error::InvalidData);
        };
        plane.buffer = Buffer::from_slice(data);
        plane.offset = 0;
        plane.linesize = keep_n * stride;
    }
    audio.nb_samples = keep as u32;

    let pts = frame.pts.saturating_add(rescale_q(skip, sample_tb, tb));
    frame.pts = pts;
    if frame.best_effort_timestamp != NOPTS_VALUE {
        frame.best_effort_timestamp = pts;
    }
    frame.duration = keep;
    Ok(Some(frame))
}

/// Frame geometry at the two ends of a filter graph.
///
/// The source size is what the decoder produces; the sink size is what the
/// encoder requires. When they differ, graph negotiation inserts a scaler
/// (FFmpeg's `configure_output_video_filter()` inserts `scaler_out` for the
/// same reason).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphGeometry {
    /// Frame size produced by the source, advertised as `buffer`'s
    /// `video_size`.
    pub source: Option<(u32, u32)>,
    /// Frame size required by the sink, advertised as `buffersink`'s
    /// `video_size`.
    pub sink: Option<(u32, u32)>,
}

/// Build a linear graph: buffer -> filter -> ... -> buffersink.
///
/// Mirrors FFmpeg's `configure_filtergraph()` (fftools/ffmpeg_filter.c):
/// the buffer source is created with the decoded stream's format and
/// geometry (`configure_input_video_filter` / `configure_input_audio_filter`)
/// and `Graph::config()` negotiates formats and inserts converters
/// (`avfilter_graph_config`).
///
/// `time_base` is used for the links inside the chain; `sink_time_base` for
/// the final link, so an audio sink can request a different sample rate
/// (FFmpeg audio links always have `time_base = 1/sample_rate`).
pub fn build_graph(
    specs: &[FilterSpec],
    time_base: Rational,
    sink_time_base: Rational,
    video: bool,
    source_format: FilterFormat,
    geometry: GraphGeometry,
) -> oxmpeg_core::Result<Option<Graph>> {
    if specs.is_empty() {
        return Ok(None);
    }
    let mut graph = Graph::new();
    let src_name = if video { "buffer" } else { "abuffer" };
    let sink_name = if video { "buffersink" } else { "abuffersink" };
    let media_type = if video {
        MediaType::Video
    } else {
        MediaType::Audio
    };
    let config = FilterLinkConfig {
        media_type,
        time_base,
    };

    // AVBufferSrcParameters: the source advertises the stream's format and
    // frame size so the graph can convert it when a filter wants something
    // else (buffersrc's `pix_fmt` / `video_size` options).
    let mut source_options: Vec<(&str, String)> = match source_format {
        FilterFormat::Pixel(pixel) => vec![("pix_fmt", pixel.name().to_string())],
        FilterFormat::Sample(sample) => vec![("sample_fmt", sample.name().to_string())],
    };
    if video && let Some((width, height)) = geometry.source {
        source_options.push(("video_size", format!("{width}x{height}")));
    }
    let source_options: Vec<(&str, &str)> = source_options
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let mut prev = graph.add_node_with_options("src", src_name, &source_options)?;

    for (n, spec) in specs.iter().enumerate() {
        let options: Vec<(&str, &str)> = spec
            .args
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let node = graph.add_node_with_options(format!("f{n}"), &spec.name, &options)?;
        graph.link(prev, 0, node, 0, config.clone())?;
        prev = node;
    }

    // The sink stands for the encoder, whose frame size is fixed: a filter
    // chain that changes dimensions gets a scaler back to it.
    let sink_options: Vec<(&str, String)> = if video {
        geometry
            .sink
            .map(|(width, height)| vec![("video_size", format!("{width}x{height}"))])
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let sink_options: Vec<(&str, &str)> = sink_options
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let sink = graph.add_node_with_options("sink", sink_name, &sink_options)?;
    graph.link(
        prev,
        0,
        sink,
        0,
        FilterLinkConfig {
            media_type,
            time_base: sink_time_base,
        },
    )?;

    // FFmpeg: avfilter_graph_config(). This is what triggers auto conversion;
    // without it the graph would run with each filter's default format.
    graph.config()?;
    Ok(Some(graph))
}

/// Borrowed metadata of one input file, as `-map_metadata` sees it.
pub struct InputMetadataView<'a> {
    pub format: &'a Metadata,
    pub streams: &'a [Stream],
    pub chapters: &'a [Chapter],
}

/// Maps one output stream back to the input stream it was created from, so
/// stream metadata can be inherited like FFmpeg's `ost->ist` copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSource {
    pub output: usize,
    pub input_file: usize,
    pub input_stream: usize,
}

/// Copy `src` entries into `dst`; with `overwrite` a later entry wins, without
/// it the first one does (FFmpeg's `av_dict_copy()` and `AV_DICT_DONT_OVERWRITE`).
fn merge_metadata(dst: &mut Metadata, src: &Metadata, overwrite: bool) {
    for (key, value) in src.iter() {
        if overwrite || dst.get(key).is_none() {
            dst.set(key, value);
        }
    }
}

/// Apply one `-metadata` entry: a value sets the key, an empty value deletes it
/// (FFmpeg's `av_dict_set(m, key, *val ? val : NULL, 0)`).
fn set_or_remove(metadata: &mut Metadata, key: &str, value: &str) {
    if value.is_empty() {
        metadata.remove(key);
    } else {
        metadata.set(key, value);
    }
}

/// The three "manual" flags of FFmpeg's `copy_meta()`: a metadata map that
/// targets a kind turns off the automatic copy for that kind. `-map_metadata
/// -1` with no specifiers turns all of them off.
fn metadata_manual_flags(maps: &[MetadataMap]) -> (bool, bool, bool) {
    let mut global = false;
    let mut streams = false;
    let mut chapters = false;
    for map in maps {
        global |= matches!(map.out_spec, None | Some(MetadataSpec::Global))
            || matches!(map.in_spec, None | Some(MetadataSpec::Global));
        streams |= matches!(map.out_spec, Some(MetadataSpec::Stream(_)))
            || matches!(map.in_spec, Some(MetadataSpec::Stream(_)));
        chapters |= matches!(map.out_spec, Some(MetadataSpec::Chapter(_)))
            || matches!(map.in_spec, Some(MetadataSpec::Chapter(_)));
        if map.input < 0 && map.out_spec.is_none() && map.in_spec.is_none() {
            global = true;
            streams = true;
            chapters = true;
        }
    }
    (global, streams, chapters)
}

/// Chapters selected for the output: `-map_chapters` picks the input, `-1`
/// drops them, and without it the first input that has chapters wins
/// (FFmpeg's `chapters_input_file` default INT_MAX).
fn select_chapters(
    opts: &CliOptions,
    inputs: &[InputMetadataView<'_>],
    chapters_manual: bool,
) -> oxmpeg_core::Result<Vec<Chapter>> {
    let source = match opts.map_chapters {
        Some(index) if index < 0 => None,
        Some(index) => {
            let index = index as usize;
            if index >= inputs.len() {
                return Err(Error::Other(format!(
                    "Invalid input file index {index} in chapter mapping"
                )));
            }
            Some(index)
        }
        None => inputs.iter().position(|input| !input.chapters.is_empty()),
    };
    let mut chapters: Vec<Chapter> = source
        .map(|index| inputs[index].chapters.to_vec())
        .unwrap_or_default();
    if chapters_manual {
        // FFmpeg copies chapters into a zeroed AVChapter and only copies their
        // metadata when no chapter metadata mapping was requested.
        for chapter in &mut chapters {
            chapter.metadata = Metadata::new();
        }
    }
    Ok(chapters)
}

/// Metadata the given spec reads from one input.
fn metadata_source<'a>(
    spec: &MetadataSpec,
    input: &'a InputMetadataView<'_>,
) -> oxmpeg_core::Result<&'a Metadata> {
    match spec {
        MetadataSpec::Global => Ok(input.format),
        MetadataSpec::Stream(stream_spec) => {
            let position = (0..input.streams.len())
                .find(|&position| stream_spec.matches(input.streams, position))
                .ok_or_else(|| {
                    Error::Other("Stream specifier does not match any input streams".into())
                })?;
            Ok(&input.streams[position].metadata)
        }
        MetadataSpec::Chapter(index) => {
            let index = index.unwrap_or(0);
            input
                .chapters
                .get(index)
                .map(|chapter| &chapter.metadata)
                .ok_or_else(|| {
                    Error::Other(format!(
                        "Invalid chapter index {index} while processing metadata maps"
                    ))
                })
        }
        MetadataSpec::Program(_) => Err(Error::Other(
            "Program metadata is not supported by oxmpeg-cli".into(),
        )),
    }
}

/// Run `apply` on every metadata dictionary the spec targets.
fn apply_to_metadata_target(
    spec: &MetadataSpec,
    global: &mut Metadata,
    output_streams: &mut [Stream],
    chapters: &mut [Chapter],
    apply: impl Fn(&mut Metadata),
) -> oxmpeg_core::Result<()> {
    match spec {
        MetadataSpec::Global => apply(global),
        MetadataSpec::Stream(stream_spec) => {
            // Resolve first: matching needs the slice immutably.
            let positions: Vec<usize> = (0..output_streams.len())
                .filter(|&position| stream_spec.matches(output_streams, position))
                .collect();
            for position in positions {
                apply(&mut output_streams[position].metadata);
            }
        }
        MetadataSpec::Chapter(index) => {
            let index = index.unwrap_or(0);
            let chapter = chapters.get_mut(index).ok_or_else(|| {
                Error::Other(format!(
                    "Invalid chapter index {index} in metadata specifier"
                ))
            })?;
            apply(&mut chapter.metadata);
        }
        MetadataSpec::Program(_) => {
            return Err(Error::Other(
                "Program metadata is not supported by oxmpeg-cli".into(),
            ));
        }
    }
    Ok(())
}

/// Apply one `-map_metadata` entry (FFmpeg's `copy_metadata()`).
fn apply_metadata_map(
    map: &MetadataMap,
    inputs: &[InputMetadataView<'_>],
    output_streams: &mut [Stream],
    global: &mut Metadata,
    chapters: &mut [Chapter],
) -> oxmpeg_core::Result<()> {
    // A negative index only disables the automatic copies.
    if map.input < 0 {
        return Ok(());
    }
    let input = inputs.get(map.input as usize).ok_or_else(|| {
        Error::Other(format!(
            "Invalid input file index {} while processing metadata maps",
            map.input
        ))
    })?;
    let out_spec = map.out_spec.clone().unwrap_or(MetadataSpec::Global);
    let in_spec = map.in_spec.clone().unwrap_or(MetadataSpec::Global);
    let pairs: Vec<(String, String)> = metadata_source(&in_spec, input)?
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    apply_to_metadata_target(&out_spec, global, output_streams, chapters, |target| {
        for (key, value) in &pairs {
            if target.get(key).is_none() {
                target.set(key, value);
            }
        }
    })
}

/// Apply one `-metadata` entry after all mappings, so it always wins.
fn apply_metadata_override(
    entry: &MetadataOption,
    output_streams: &mut [Stream],
    global: &mut Metadata,
    chapters: &mut [Chapter],
) -> oxmpeg_core::Result<()> {
    apply_to_metadata_target(&entry.spec, global, output_streams, chapters, |target| {
        set_or_remove(target, &entry.key, &entry.value)
    })
}

/// Resolve the output's global metadata and chapters from the inputs:
/// explicit `-map_metadata` entries, then the automatic copies (global
/// metadata from the first input, stream metadata from each source stream,
/// chapters from the first input that has them), then `-metadata` overrides.
/// Mirrors FFmpeg's `copy_meta()` + `of_add_metadata()` in ffmpeg_mux_init.c.
pub fn resolve_output_metadata(
    opts: &CliOptions,
    inputs: &[InputMetadataView<'_>],
    output_streams: &mut [Stream],
    stream_sources: &[StreamSource],
) -> oxmpeg_core::Result<(Metadata, Vec<Chapter>)> {
    let (global_manual, streams_manual, chapters_manual) =
        metadata_manual_flags(&opts.map_metadata);

    // Chapters first, so `-map_metadata:c` and `-metadata:c` can address them.
    let mut chapters = select_chapters(opts, inputs, chapters_manual)?;
    let mut global = Metadata::new();

    for map in &opts.map_metadata {
        apply_metadata_map(map, inputs, output_streams, &mut global, &mut chapters)?;
    }

    if !global_manual && let Some(first) = inputs.first() {
        merge_metadata(&mut global, first.format, false);
        // FFmpeg drops tags that describe the old file, not the new one
        // (copy_meta(): creation_time and the muxer identity always, duration
        // once the output is trimmed).
        global.remove("creation_time");
        global.remove("company_name");
        global.remove("product_name");
        global.remove("product_version");
        if opts.duration_us.is_some() {
            global.remove("duration");
        }
    }

    if !streams_manual {
        for source in stream_sources {
            let Some(input) = inputs.get(source.input_file) else {
                continue;
            };
            let Some(in_stream) = input.streams.get(source.input_stream) else {
                continue;
            };
            let Some(out_stream) = output_streams.get_mut(source.output) else {
                continue;
            };
            merge_metadata(&mut out_stream.metadata, &in_stream.metadata, false);
        }
    }

    for entry in &opts.metadata {
        apply_metadata_override(entry, output_streams, &mut global, &mut chapters)?;
    }

    Ok((global, chapters))
}

fn print_stats(enabled: bool, frames: u64, packets: u64, started: Instant, time_us: i64) {
    if !enabled {
        return;
    }
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    eprintln!(
        "frame={frames:>6} packets={packets:>6} fps={:>5.1} time={:08.2} bitrate=   N/A",
        frames as f64 / elapsed,
        time_us as f64 / 1_000_000.0
    );
}

// ---------------------------------------------------------------------------
// Benchmarking (-benchmark / -benchmark_all)
// ---------------------------------------------------------------------------

/// One timed operation of the transcode pipeline, reported by
/// `-benchmark_all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchStage {
    Demux,
    Decode,
    Encode,
    Mux,
}

impl BenchStage {
    /// Every stage, in FFmpeg's demux -> decode -> encode -> mux order.
    const ALL: [BenchStage; 4] = [
        BenchStage::Demux,
        BenchStage::Decode,
        BenchStage::Encode,
        BenchStage::Mux,
    ];

    fn label(self) -> &'static str {
        match self {
            BenchStage::Demux => "demuxing",
            BenchStage::Decode => "decoding",
            BenchStage::Encode => "encoding",
            BenchStage::Mux => "muxing",
        }
    }

    fn index(self) -> usize {
        match self {
            BenchStage::Demux => 0,
            BenchStage::Decode => 1,
            BenchStage::Encode => 2,
            BenchStage::Mux => 3,
        }
    }
}

/// Timings collected for `-benchmark` and `-benchmark_all`.
///
/// Mirrors FFmpeg's BenchmarkTimeStamps: `rtime` is wall clock from a
/// monotonic clock (`Instant`), `utime`/`stime` are the process CPU times.
struct Benchmark {
    /// `-benchmark`: print the final utime/stime/rtime summary.
    summary: bool,
    /// `-benchmark_all`: print the per-operation totals.
    stages_enabled: bool,
    started: Instant,
    start_user: Duration,
    start_sys: Duration,
    last_user: Duration,
    stages: [Duration; BenchStage::ALL.len()],
}

impl Benchmark {
    fn new(summary: bool, stages_enabled: bool) -> Self {
        let (user, sys) = if summary || stages_enabled {
            cpu_times()
        } else {
            (Duration::ZERO, Duration::ZERO)
        };
        Self {
            summary,
            stages_enabled,
            started: Instant::now(),
            start_user: user,
            start_sys: sys,
            last_user: user,
            stages: [Duration::ZERO; BenchStage::ALL.len()],
        }
    }

    /// Close the current stage, charging the CPU time since the previous
    /// boundary to `stage` (FFmpeg's update_benchmark()).
    fn stage(&mut self, stage: BenchStage) {
        if !self.stages_enabled {
            return;
        }
        let (user, _) = cpu_times();
        self.stages[stage.index()] += user.saturating_sub(self.last_user);
        self.last_user = user;
    }

    /// Print the report to stderr at exit, like FFmpeg's main() and
    /// update_benchmark().
    fn print(&self) {
        if self.summary {
            let (user, sys) = cpu_times();
            eprintln!(
                "{}",
                format_bench(
                    self.started.elapsed(),
                    user.saturating_sub(self.start_user),
                    sys.saturating_sub(self.start_sys),
                )
            );
        }
        if self.stages_enabled {
            for stage in BenchStage::ALL {
                let stage_time = self.stages[stage.index()];
                eprintln!("{}", format_bench_stage(stage.label(), stage_time));
            }
        }
    }
}

/// The `-benchmark` summary line: `bench: utime=0.123s stime=0.045s
/// rtime=1.234s` (fftools/ffmpeg.c, "bench: utime=%0.3fs stime=%0.3fs
/// rtime=%0.3fs").
fn format_bench(rtime: Duration, utime: Duration, stime: Duration) -> String {
    format!(
        "bench: utime={:.3}s stime={:.3}s rtime={:.3}s",
        utime.as_secs_f64(),
        stime.as_secs_f64(),
        rtime.as_secs_f64()
    )
}

/// One `-benchmark_all` operation line: `bench: demuxing utime=0.123s`.
fn format_bench_stage(op: &str, utime: Duration) -> String {
    format!("bench: {op} utime={:.3}s", utime.as_secs_f64())
}

/// Process CPU time `(user, system)`.
///
/// FFmpeg reads this with getrusage() (fftools/ffmpeg.c
/// get_benchmark_time_stamps()), but this crate is `#![forbid(unsafe_code)]`,
/// so the libc call is not available. On Linux /proc/self/stat exposes the
/// same utime/stime counters (fields 14 and 15) in clock ticks, which std::fs
/// reads safely; USER_HZ is 100 on the Linux targets this CLI builds for.
/// Elsewhere (no /proc) both are zero and only rtime is measured.
fn cpu_times() -> (Duration, Duration) {
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else {
        return (Duration::ZERO, Duration::ZERO);
    };
    let Some((user_ticks, sys_ticks)) = parse_proc_stat_ticks(&stat) else {
        return (Duration::ZERO, Duration::ZERO);
    };
    const USER_HZ: u64 = 100;
    (
        Duration::from_millis(user_ticks * 1000 / USER_HZ),
        Duration::from_millis(sys_ticks * 1000 / USER_HZ),
    )
}

/// utime and stime (clock ticks) from one /proc/self/stat line.
///
/// The comm field (field 2) may contain spaces and parentheses, so parsing
/// resumes after its closing parenthesis; the remaining fields start at
/// field 3 (state), which puts utime (field 14) at index 11 and stime
/// (field 15) at index 12.
fn parse_proc_stat_ticks(stat: &str) -> Option<(u64, u64)> {
    let (_, rest) = stat.rsplit_once(')')?;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let utime = fields.get(11)?.parse().ok()?;
    let stime = fields.get(12)?.parse().ok()?;
    Some((utime, stime))
}

/// Encode a raw YUV 4:2:0 file (-f rawvideo, see the usage text) to an
/// Annex B H.264 or HEVC stream.
///
/// The input goes through the registered `rawvideo` demuxer
/// (oxmpeg-format-rawvideo): pixel format, frame size and frame rate are
/// demuxer options and every packet is exactly one frame. Packets are written
/// straight to the output; the encoder itself comes from the registry, so
/// -c:v / -b:v / -q:v / codec options behave as on the transcode path. Only
/// yuv420p input is supported (both encoders' pixel format), and the output
/// is always Annex B.
fn cmd_encode_rawvideo(opts: &CliOptions, interrupt: &Interrupt) -> oxmpeg_core::Result<()> {
    use std::io::Write as _;

    if opts.inputs.len() != 1 {
        return Err(Error::Other(
            "rawvideo input needs exactly one -i file".into(),
        ));
    }
    if opts.copy_video {
        return Err(Error::Other(
            "stream copy (-c:v copy) is meaningless for rawvideo input".into(),
        ));
    }
    let (width, height) = opts.input_video_size.ok_or_else(|| {
        Error::Other("rawvideo input requires -video_size WxH (and -pix_fmt yuv420p)".into())
    })?;
    let pixel_format = match opts.input_pixel_format.as_deref() {
        None | Some("yuv420p") => PixelFormat::Yuv420p,
        Some(other) => {
            return Err(Error::Other(format!(
                "rawvideo pixel format '{other}' is not supported (only yuv420p)"
            )));
        }
    };
    let fps = match &opts.frame_rate {
        Some(rate) => {
            parse_frame_rate(rate).map_err(|e| Error::Other(format!("Invalid frame rate: {e}")))?
        }
        None => Rational::new(25, 1),
    };
    if !opts.video_filters.is_empty() {
        eprintln!("Warning: -vf is ignored for rawvideo input");
    }

    let codec_id = match &opts.video_codec {
        Some(name) => CodecId::from_name(name)
            .ok_or_else(|| Error::Other(format!("Unknown video codec: '{name}'")))?,
        None => CodecId::H264,
    };
    let annexb_format = match codec_id {
        CodecId::H264 => "h264",
        CodecId::Hevc => "hevc",
        _ => {
            return Err(Error::Other(format!(
                "rawvideo input can only be encoded to H.264 or HEVC, not '{}'",
                codec_id.name()
            )));
        }
    };

    let output_path = opts.output.as_deref().unwrap();
    // These muxers are Annex B only (no container): refuse a container format
    // instead of silently writing an elementary stream into it.
    if let Some(ref f) = opts.format
        && f != annexb_format
    {
        return Err(Error::Other(format!(
            "rawvideo input with -c:v {} produces Annex B '{annexb_format}' only, not '{f}'",
            codec_id.name()
        )));
    }

    let mut enc_builder = EncoderBuilder::new(codec_id, MediaType::Video);
    enc_builder.width = width;
    enc_builder.height = height;
    enc_builder.pixel_format = pixel_format;
    enc_builder.time_base = fps.invert();
    if let Some(br) = opts.bitrate_video {
        enc_builder.bit_rate = br;
    }
    for (key, value) in &opts.codec_options {
        enc_builder.options.set(key, value);
    }
    // The rate controller works in bits per frame, so hand it the exact
    // input frame rate rather than a derived time base.
    enc_builder
        .options
        .set("framerate", format!("{}/{}", fps.num, fps.den));
    let mut encoder = enc_builder.open()?;

    let input_path = &opts.inputs[0];
    let frame_size =
        oxmpeg_format_rawvideo::frame_size(pixel_format, width, height).ok_or_else(|| {
            Error::Other(format!(
                "rawvideo pixel format '{}' is not supported",
                pixel_format.name()
            ))
        })?;
    // Pipes (`-`, `pipe:0`) have no stat-able size: the demuxer reads until
    // EOF and a trailing partial frame is rejected in the packet loop below.
    let input_is_pipe = input_path.as_str() == "-" || input_path.starts_with("pipe:");
    if !input_is_pipe {
        let file_len = std::fs::metadata(input_path)
            .map_err(|e| Error::Other(format!("Cannot stat '{input_path}': {e}")))?
            .len();
        if file_len == 0 || !file_len.is_multiple_of(frame_size as u64) {
            return Err(Error::Other(format!(
                "input '{input_path}' size {file_len} is not a multiple of the {frame_size}-byte {} frame",
                pixel_format.name()
            )));
        }
    }
    let layouts = oxmpeg_format_rawvideo::plane_layouts(pixel_format, width, height)
        .ok_or_else(|| Error::Other("rawvideo plane layout".into()))?;
    let video_size = format!("{width}x{height}");
    let framerate = format!("{}/{}", fps.num, fps.den);
    let demux_options = [
        ("pixel_format", pixel_format.name()),
        ("video_size", video_size.as_str()),
        ("framerate", framerate.as_str()),
    ];
    // Stream frame by frame: raw inputs can be much larger than memory.
    let mut input = InputContext::open_with_format_and_interrupt(
        input_path,
        "rawvideo",
        &demux_options,
        interrupt.clone(),
    )?;

    let mut output = std::fs::File::create(output_path)
        .map_err(|e| Error::Other(format!("Cannot create '{output_path}': {e}")))?;
    let frame_limit = opts.frames_video.unwrap_or(u64::MAX);
    let mut frames_out = 0u64;
    let mut bytes_out = 0u64;
    let write_packet = |packet: &Packet, output: &mut std::fs::File| -> oxmpeg_core::Result<()> {
        output
            .write_all(packet.data.data())
            .map_err(|e| Error::Other(format!("Cannot write '{output_path}': {e}")))
    };
    while frames_out < frame_limit {
        let packet = match input.read_packet() {
            Ok(packet) => packet,
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        };
        let mut frame = Frame::new_video(width, height, pixel_format);
        frame.pts = frames_out as i64;
        frame.duration = 1;
        frame.time_base = fps.invert();
        frame.video_mut().unwrap().planes =
            oxmpeg_format_rawvideo::frame_planes(packet.data.data(), &layouts).ok_or_else(
                || {
                    Error::Other(format!(
                        "input '{input_path}' ends with a partial {} frame",
                        pixel_format.name()
                    ))
                },
            )?;
        encoder.send_frame(Some(&frame))?;
        while let Ok(packet) = encoder.receive_packet() {
            write_packet(&packet, &mut output)?;
            bytes_out += packet.data.data().len() as u64;
        }
        frames_out += 1;
    }
    encoder.send_frame(None)?;
    while let Ok(packet) = encoder.receive_packet() {
        write_packet(&packet, &mut output)?;
        bytes_out += packet.data.data().len() as u64;
    }

    eprintln!("Output: {output_path}");
    eprintln!("  Video: {frames_out} frames");
    if frames_out > 0 {
        let achieved = bytes_out as f64 * 8.0 * fps.to_f64() / frames_out as f64;
        eprintln!("  Achieved video bitrate: {achieved:.0} bit/s");
    }
    Ok(())
}

/// One filter of a parsed `-bsf` chain: the filter name plus its `key=value`
/// options, e.g. `extract_extradata=remove=1`.
pub type BsfSpec = (String, Vec<(String, String)>);

/// Parse an FFmpeg bitstream-filter list (`av_bsf_list_parse_str` syntax):
/// `filter1[=key=value[:key2=value2]],filter2,...`.
pub fn parse_bsf_chain(spec: &str) -> oxmpeg_core::Result<Vec<BsfSpec>> {
    let mut chain = Vec::new();
    for part in spec.split(',') {
        let (name, option_str) = match part.split_once('=') {
            Some((name, options)) => (name, options),
            None => (part, ""),
        };
        if name.is_empty() {
            return Err(Error::InvalidArgument);
        }
        let mut options = Vec::new();
        if !option_str.is_empty() {
            for pair in option_str.split(':') {
                let (key, value) = pair.split_once('=').ok_or(Error::InvalidArgument)?;
                if key.is_empty() {
                    return Err(Error::InvalidArgument);
                }
                options.push((key.to_string(), value.to_string()));
            }
        }
        chain.push((name.to_string(), options));
    }
    Ok(chain)
}

/// Instantiate the `-bsf*` chains for every output stream and attach them to
/// the output context, like FFmpeg's `mux_init` BSF setup.
fn attach_bitstream_filters(
    output: &mut OutputContext,
    opts: &CliOptions,
    streams: &[Stream],
) -> oxmpeg_core::Result<()> {
    for stream in streams {
        let spec = match stream.codec_params.media_type {
            MediaType::Video => opts.bsf_video.as_deref().or(opts.bsf.as_deref()),
            MediaType::Audio => opts.bsf_audio.as_deref().or(opts.bsf.as_deref()),
            MediaType::Subtitle => opts.bsf_subtitle.as_deref().or(opts.bsf.as_deref()),
            _ => opts.bsf.as_deref(),
        };
        let Some(spec) = spec else {
            continue;
        };
        let mut filters = Vec::new();
        for (name, options) in parse_bsf_chain(spec)? {
            filters.push(create_initialized_bitstream_filter_with_options(
                &name,
                &stream.codec_params,
                &options,
            )?);
        }
        output.add_bitstream_filters(stream.index, filters);
    }
    Ok(())
}

/// Run a metadata-only muxer (`AVFMT_NOSTREAMS`, e.g. ffmetadata): no streams,
/// no packets. Global metadata comes from `-map_metadata` (default: the first
/// input) and chapters from the first input that has them.
fn cmd_mux_metadata_only(
    opts: &CliOptions,
    inputs: &[InputContext],
    output_path: &str,
    format_name: &str,
) -> oxmpeg_core::Result<()> {
    let input_metadata: Vec<InputMetadataView<'_>> = inputs
        .iter()
        .map(|input| InputMetadataView {
            format: &input.metadata,
            streams: &input.streams,
            chapters: &input.chapters,
        })
        .collect();
    let mut output_streams: Vec<Stream> = Vec::new();
    let (metadata, chapters) =
        resolve_output_metadata(opts, &input_metadata, &mut output_streams, &[])?;
    let metadata: Vec<(String, String)> = metadata
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    let output = OutputContext::create_with_metadata_and_chapters(
        output_path,
        format_name,
        &[],
        &metadata,
        &chapters,
    )?;
    output.finish()?;
    eprintln!("Output: {output_path}");
    Ok(())
}

fn cmd_transcode(
    opts: &CliOptions,
    interrupt: &Interrupt,
    benchmark: &mut Benchmark,
) -> oxmpeg_core::Result<()> {
    let output_path = opts.output.as_deref().unwrap();

    // Image-sequence output: a directory target (an existing directory or a
    // path ending in '/') or an explicit `-f image2`. Bitmap subtitle
    // decoders (PGS, DVB, DVD/VobSub) return RGBA video frames, so the CLI
    // writes them as PNG files instead of muxing them into a container.
    let image_dir = image_output_dir(opts, output_path);

    // Check overwrite. Pipes and image directories are not single output
    // files and are never refused (fftools/ffmpeg_mux_init.c skips the check
    // for "-").
    let output_is_pipe = output_path == "-" || output_path.starts_with("pipe:");
    if image_dir.is_none() && !output_is_pipe && !opts.overwrite && Path::new(output_path).exists()
    {
        return Err(Error::Other(format!(
            "File '{output_path}' already exists.{}",
            if opts.no_overwrite {
                " -n was specified, refusing to overwrite"
            } else {
                " Use -y to overwrite."
            }
        )));
    }

    // Raw YUV input is read through the registered rawvideo demuxer and
    // encoded directly (see cmd_encode_rawvideo).
    if opts.input_format.as_deref() == Some("rawvideo") {
        return cmd_encode_rawvideo(opts, interrupt);
    }
    if opts.input_video_size.is_some() || opts.input_pixel_format.is_some() {
        return Err(Error::Other(
            "-s / -video_size and -pix_fmt are only supported for rawvideo input (-f rawvideo)"
                .into(),
        ));
    }

    // Open all inputs. Streams whose parameters the container header does
    // not carry are completed from the first packets, like the
    // avformat_find_stream_info() call in FFmpeg's open_input_file().
    let mut inputs: Vec<InputContext> = Vec::with_capacity(opts.inputs.len());
    let subfps_options: Vec<(&str, &str)> = opts
        .subfps
        .as_deref()
        .map(|fps| vec![("subfps", fps)])
        .unwrap_or_default();
    for (index, path) in opts.inputs.iter().enumerate() {
        let mut input = open_input(
            path,
            opts.input_format_for(index),
            &subfps_options,
            interrupt,
        )?;
        input.find_stream_info()?;
        inputs.push(input);
    }

    // -ss before -i: seek each demuxer once, now that the streams are known
    // and before any packet is read (FFmpeg open_input_file()).
    let mut input_seeks: Vec<Option<InputSeek>> = vec![None; inputs.len()];
    for (file, input) in inputs.iter_mut().enumerate() {
        if let Some(seek_us) = opts.input_seek_us.get(file).copied().flatten() {
            input_seeks[file] = Some(seek_input(input, seek_us, opts));
        }
    }

    if let Some(dir) = image_dir {
        return cmd_subtitle_images(opts, &mut inputs, &dir, interrupt, &input_seeks);
    }

    // Determine output format
    let format_name = if let Some(ref f) = opts.format {
        f.clone()
    } else {
        guess_format_from_path(output_path).ok_or_else(|| {
            Error::Other(format!(
                "Cannot determine format for '{output_path}'. Use -f."
            ))
        })?
    };

    // Metadata-only muxers such as ffmetadata have no streams at all
    // (AVFMT_NOSTREAMS): FFmpeg's default mapping selects nothing for them and
    // only global metadata and chapters reach the muxer. Do the same here
    // instead of trying to open encoders for streams the format cannot carry.
    if format_registry::find_muxer_by_name(&format_name).is_some_and(|factory| {
        factory
            .descriptor()
            .flags
            .contains(oxmpeg_format::muxer::OutputFormatFlags::NOSTREAMS)
    }) {
        return cmd_mux_metadata_only(opts, &inputs, output_path, &format_name);
    }

    // -filter_complex: resolve the graph to the single path this CLI can run
    // and use it in place of -vf/-af (FFmpeg's init_complex_filtergraph() +
    // fg_complex_bind_input(), fftools/ffmpeg_filter.c).
    let mut complex_plan = None;
    if let Some(graph) = &opts.filter_complex {
        if !opts.video_filters.is_empty() || !opts.audio_filters.is_empty() {
            return Err(Error::Other(
                "Simple and complex filtering cannot be used together for the same stream (-vf/-af with -filter_complex)"
                    .into(),
            ));
        }
        if opts.copy_video || opts.copy_audio {
            return Err(Error::Other(
                "Filtering and stream copy cannot be used together (-filter_complex with -c copy)"
                    .into(),
            ));
        }
        if opts.maps.iter().any(|m| !matches!(m, MapTarget::Label(_))) {
            return Err(Error::Other(
                "Mixing -map stream specifiers with -filter_complex is not supported".into(),
            ));
        }
        let input_infos: Vec<Vec<InputStreamInfo>> = inputs
            .iter()
            .map(|input| {
                input
                    .streams
                    .iter()
                    .map(|stream| InputStreamInfo {
                        index: stream.index,
                        media_type: stream.codec_params.media_type,
                    })
                    .collect()
            })
            .collect();
        let plan = resolve_filter_complex(graph, &opts.maps, &input_infos)?;
        if plan.media_type == MediaType::Video && opts.video_disabled {
            return Err(Error::Other(
                "Video is needed by -filter_complex but disabled with -vn".into(),
            ));
        }
        if plan.media_type == MediaType::Audio && opts.audio_disabled {
            return Err(Error::Other(
                "Audio is needed by -filter_complex but disabled with -an".into(),
            ));
        }
        complex_plan = Some(plan);
    }

    // -map_channel entries are validated against the opened inputs, like
    // FFmpeg's opt_map_channel(); an optional entry with a bad channel is
    // muted rather than dropped.
    let channel_maps = resolve_map_channels(opts, &inputs)?;

    // Subtitles are auto-mapped only when the muxer can carry them: FFmpeg's
    // map_auto_subtitle() checks the output format's subtitle codec.
    let mux_subtitles = format_registry::find_muxer_by_name(&format_name)
        .is_some_and(|factory| factory.descriptor().subtitle_codec != CodecId::None);
    let selections = if let Some(plan) = &complex_plan {
        if !channel_maps.is_empty() {
            return Err(Error::Other(
                "Cannot mix -map_channel with -filter_complex".into(),
            ));
        }
        vec![InputSelection {
            file: plan.source_file,
            video: (plan.media_type == MediaType::Video).then_some(plan.source_stream),
            audio: (plan.media_type == MediaType::Audio).then_some(plan.source_stream),
            subtitle: None,
        }]
    } else {
        select_streams(opts, &inputs, mux_subtitles, &channel_maps)?
    };

    // Video filters: -r behaves like an implicit fps filter on transcode.
    let mut video_filter_specs = opts.video_filters.clone();
    let mut audio_filter_specs = opts.audio_filters.clone();
    if let Some(plan) = &complex_plan {
        if plan.media_type == MediaType::Video {
            video_filter_specs = plan.filters.clone();
        } else {
            audio_filter_specs = plan.filters.clone();
        }
    }
    // Build the muxer stream list and the per-input pipelines.
    // The -r/-vf and -ar/-af copy gates are per selected stream and live in
    // build_pipeline, so `-c:v:0 copy -c:v:1 h264` treats each side
    // separately (a copied stream ignores -r/-vf, a transcoded one applies them).
    let mut output_streams: Vec<Stream> = Vec::new();
    let mut pipelines: Vec<SelectionPipeline> = Vec::with_capacity(selections.len());
    for sel in &selections {
        pipelines.push(build_pipeline(
            opts,
            &format_name,
            &video_filter_specs,
            &audio_filter_specs,
            &inputs[sel.file],
            sel,
            &channel_maps,
            &mut output_streams,
        )?);
    }

    // Metadata and chapters are resolved before the header is written, like
    // FFmpeg's copy_meta()/of_add_metadata() running before
    // avformat_write_header(): header-based muxers (Ogg, FLAC) bake them into
    // the file header.
    let input_metadata: Vec<InputMetadataView<'_>> = inputs
        .iter()
        .map(|input| InputMetadataView {
            format: &input.metadata,
            streams: &input.streams,
            chapters: &input.chapters,
        })
        .collect();
    let stream_sources: Vec<StreamSource> = pipelines
        .iter()
        .flat_map(|pipeline| {
            pipeline
                .stream_sources
                .iter()
                .map(|&(output, input_stream)| StreamSource {
                    output,
                    input_file: pipeline.file,
                    input_stream,
                })
        })
        .collect();
    let (global_metadata, chapters) =
        resolve_output_metadata(opts, &input_metadata, &mut output_streams, &stream_sources)?;
    let global_metadata: Vec<(String, String)> = global_metadata
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    // Muxer options (-movflags ...) are applied before the header is written,
    // like FFmpeg's av_dict_set() on the output context.
    let mut muxer_options: Vec<(String, String)> = Vec::new();
    if !opts.movflags.is_empty() {
        muxer_options.push(("movflags".to_string(), opts.movflags.join("+")));
    }
    // `-subfps` is the MicroDVD frame rate for both directions: the demuxer
    // reads headerless files at this rate and the muxer writes frames at it.
    // Other muxers reject unknown options, so only forward it to MicroDVD.
    if let Some(fps) = &opts.subfps
        && format_registry::find_muxer_by_name(&format_name)
            .is_some_and(|factory| factory.descriptor().name == "microdvd")
    {
        muxer_options.push(("subfps".to_string(), fps.clone()));
    }
    let mut output = OutputContext::create_with_options_metadata_and_chapters(
        output_path,
        &format_name,
        &output_streams,
        &muxer_options,
        &global_metadata,
        &chapters,
    )?;
    attach_bitstream_filters(&mut output, opts, &output_streams)?;

    // -shortest: container durations are the only per-stream EOF a sequential
    // demux loop can see, so they bound each output stream's expected end.
    let mut shortest_expected: Vec<Option<i64>> = vec![None; output_streams.len()];
    if opts.shortest {
        for pipeline in &pipelines {
            let input = &inputs[pipeline.file];
            let seek = input_seeks[pipeline.file];
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (stream_index, out_index) in [
                (pipeline.video_stream_idx, pipeline.video_out_stream),
                (pipeline.subtitle_stream_idx, pipeline.subtitle_out_stream),
            ] {
                if let (Some(stream_index), Some(out_index)) = (stream_index, out_index) {
                    pairs.push((stream_index, out_index));
                }
            }
            if let Some(stream_index) = pipeline.audio_stream_idx {
                let audio_outs = pipeline
                    .audio_outputs
                    .iter()
                    .map(|out| out.out_stream)
                    .chain(pipeline.audio_copy_out_stream);
                pairs.extend(audio_outs.map(|out_index| (stream_index, out_index)));
            }
            for (stream_index, out_index) in pairs {
                shortest_expected[out_index] =
                    selected_stream_end_us(opts, input, stream_index, seek);
            }
        }
    }
    let mut shortest = ShortestState::new(opts.shortest, &output_streams, &shortest_expected);

    // Demux -> decode -> (filter) -> encode -> mux, one input at a time.
    let mut total_video_frames = 0u64;
    for pipeline in &mut pipelines {
        let input_path = opts.inputs[pipeline.file].clone();
        let mut sink = OutputSink {
            output: &mut output,
            shortest: &mut shortest,
        };
        total_video_frames += run_pipeline(
            opts,
            &mut inputs[pipeline.file],
            pipeline,
            &mut sink,
            interrupt,
            InputLimits {
                seek: input_seeks[pipeline.file],
            },
            benchmark,
        )
        .map_err(|e| e.with_context_if_failure(format!("while processing '{input_path}'")))?;
    }

    output.finish()?;

    eprintln!("Output: {output_path}");
    if pipelines.iter().any(|p| p.video_stream_idx.is_some()) {
        eprintln!("  Video: {total_video_frames} frames");
    }

    Ok(())
}

/// Image-sequence output target for this run, if any.
///
/// A directory path (an existing directory, or a path ending in '/') selects
/// image output implicitly; `-f image2` forces it. Bitmap subtitle frames are
/// written as PNG files into that directory.
fn image_output_dir(opts: &CliOptions, output_path: &str) -> Option<PathBuf> {
    if output_path == "-" || output_path.starts_with("pipe:") {
        return None;
    }
    if opts.format.as_deref() == Some("image2")
        || output_path.ends_with('/')
        || Path::new(output_path).is_dir()
    {
        Some(PathBuf::from(output_path))
    } else {
        None
    }
}

/// Decode the selected bitmap subtitle streams and write every frame as a
/// PNG image inside `output_dir` (`out_%04d.png`), with a `timestamps.csv`
/// sidecar carrying each frame's PTS and duration in microseconds.
///
/// This is the bitmap counterpart of the container subtitle path: PGS, DVB
/// and DVD subtitle decoders emit RGBA video frames rather than text cues, so
/// there is nothing for a subtitle muxer to carry - the natural output is an
/// image sequence (FFmpeg's image2 equivalent for subtitle bitmaps).
fn cmd_subtitle_images(
    opts: &CliOptions,
    inputs: &mut [InputContext],
    output_dir: &Path,
    interrupt: &Interrupt,
    seeks: &[Option<InputSeek>],
) -> oxmpeg_core::Result<()> {
    if opts.copy_subtitle {
        return Err(Error::Other(
            "image output decodes subtitles; -c:s copy is not supported".into(),
        ));
    }
    if let Some(ref name) = opts.subtitle_codec
        && CodecId::from_name(name) != Some(CodecId::Png)
    {
        return Err(Error::Other(format!(
            "image output writes PNG frames; unsupported subtitle codec '{name}'"
        )));
    }
    if opts.subtitle_disabled {
        return Err(Error::Other("subtitle output is disabled with -sn".into()));
    }

    // With -map the normal selector enforces the specifier; without it,
    // default to the first subtitle stream of every input (video and audio
    // have no meaning for an image sequence of subtitle bitmaps).
    let selections = if opts.maps.is_empty() {
        inputs
            .iter()
            .enumerate()
            .filter_map(|(file, input)| {
                let subtitle = input
                    .streams
                    .iter()
                    .find(|s| s.codec_params.media_type == MediaType::Subtitle)
                    .map(|s| s.index);
                subtitle.map(|subtitle| InputSelection {
                    file,
                    video: None,
                    audio: None,
                    subtitle: Some(subtitle),
                })
            })
            .collect::<Vec<_>>()
    } else {
        select_streams(opts, inputs, true, &[])?
    };
    if selections.is_empty() {
        return Err(Error::Other(
            "No subtitle stream selected for image output".into(),
        ));
    }

    std::fs::create_dir_all(output_dir)
        .map_err(|e| Error::Other(format!("Cannot create '{}': {e}", output_dir.display())))?;

    let frame_limit = opts.frames_video.unwrap_or(u64::MAX);
    let mut frame_index = 0u64;
    let mut timestamps = String::from("file,pts_us,duration_us\n");

    for sel in &selections {
        if sel.video.is_some() || sel.audio.is_some() {
            return Err(Error::Other(
                "image output supports bitmap subtitle streams only (-map 0:s)".into(),
            ));
        }
        let Some(idx) = sel.subtitle else { continue };
        let input = &mut inputs[sel.file];
        let (params, stream_tb) = {
            let stream = &input.streams[idx];
            (stream.codec_params.clone(), stream.time_base)
        };
        let window = time_window(opts, sel.file, seeks.get(sel.file).copied().flatten())?;

        let mut decoder = DecoderBuilder::new(params.clone()).open().map_err(|e| {
            Error::Other(format!(
                "Cannot decode subtitle stream #{idx} ({}): {e}",
                params.codec_id.name()
            ))
        })?;
        if !decoder
            .descriptor()
            .properties
            .contains(CodecProperties::BITMAP_SUB)
        {
            return Err(Error::Other(format!(
                "Subtitle stream #{idx} ({}) is text, not bitmap; image output needs a bitmap subtitle decoder (PGS/DVB/DVD)",
                params.codec_id.name()
            )));
        }

        loop {
            if interrupt.is_cancelled() {
                return Err(Error::Interrupted);
            }
            let packet = match input.read_packet() {
                Ok(packet) => packet,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            if packet.stream_index != idx {
                continue;
            }
            if frame_index >= frame_limit {
                break;
            }
            // -ss / -t: skip packets outside the requested window, like the
            // container path in run_pipeline().
            if let Some(w) = &window
                && let Some(us) = packet_time_us(&packet, &input.streams[idx])
            {
                if us < w.start_us {
                    continue;
                }
                if let Some(end) = w.end_us
                    && us >= end
                {
                    break;
                }
            }
            // Subtitle decoders work in AV_TIME_BASE units (see
            // rescale_subtitle_packet).
            let pkt = rescale_subtitle_packet(&packet, stream_tb);
            decoder.send_packet(Some(&pkt))?;
            loop {
                match decoder.receive_frame() {
                    Ok(frame) => {
                        if frame_index >= frame_limit {
                            break;
                        }
                        write_bitmap_png(&frame, output_dir, frame_index + 1, &mut timestamps)?;
                        frame_index += 1;
                    }
                    Err(Error::Again | Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
        }

        decoder.send_packet(None)?;
        loop {
            match decoder.receive_frame() {
                Ok(frame) => {
                    if frame_index >= frame_limit {
                        break;
                    }
                    write_bitmap_png(&frame, output_dir, frame_index + 1, &mut timestamps)?;
                    frame_index += 1;
                }
                Err(Error::Again | Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
    }

    if frame_index == 0 {
        return Err(Error::Other(
            "No bitmap subtitle frames were decoded".into(),
        ));
    }
    let sidecar = output_dir.join("timestamps.csv");
    std::fs::write(&sidecar, timestamps)
        .map_err(|e| Error::Other(format!("Cannot write '{}': {e}", sidecar.display())))?;

    eprintln!("Output: {}", output_dir.display());
    eprintln!("  Bitmap subtitle frames: {frame_index}");
    Ok(())
}

/// Encode one decoded bitmap subtitle frame as a PNG file
/// (`out_%04d.png`) and append its PTS/duration to the CSV sidecar.
fn write_bitmap_png(
    frame: &Frame,
    output_dir: &Path,
    index: u64,
    timestamps: &mut String,
) -> oxmpeg_core::Result<()> {
    let video = frame
        .video()
        .ok_or_else(|| Error::Other("bitmap subtitle decoder returned a non-image frame".into()))?;
    let name = format!("out_{index:04}.png");
    let path = output_dir.join(&name);

    let mut builder = EncoderBuilder::new(CodecId::Png, MediaType::Video);
    builder.width = video.width;
    builder.height = video.height;
    builder.pixel_format = video.format;
    builder.time_base = if frame.time_base.num != 0 && frame.time_base.den != 0 {
        frame.time_base
    } else {
        Rational::new(1, 1_000_000)
    };
    let mut encoder = builder.open()?;
    encoder.send_frame(Some(frame))?;

    let mut wrote = false;
    loop {
        match encoder.receive_packet() {
            Ok(packet) => {
                std::fs::write(&path, packet.data.data())
                    .map_err(|e| Error::Other(format!("Cannot write '{}': {e}", path.display())))?;
                wrote = true;
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    if !wrote {
        return Err(Error::Other(format!(
            "PNG encoder produced no packet for frame {index}"
        )));
    }

    let pts = if frame.pts == NOPTS_VALUE {
        String::new()
    } else {
        frame.pts.to_string()
    };
    let duration = if frame.duration <= 0 {
        String::new()
    } else {
        frame.duration.to_string()
    };
    timestamps.push_str(&format!("{name},{pts},{duration}\n"));
    Ok(())
}

/// One encoded audio output stream: its encoder, the filter graph feeding it
/// (rate/format conversion included) and the channel extraction applied
/// before the graph.
struct AudioOutput {
    encoder: Box<dyn Encoder>,
    graph: Option<Graph>,
    /// Index in the muxer's stream list (FFmpeg's OutputStream index).
    out_stream: usize,
    /// Source channel per output channel, or `None` for a plain passthrough.
    channel_map: Option<Vec<i32>>,
}

/// Everything needed to process one selected input file: decoders/encoders
/// for its selected streams plus the graphs for `-vf` / `-af`.
struct SelectionPipeline {
    file: usize,
    video_stream_idx: Option<usize>,
    audio_stream_idx: Option<usize>,
    subtitle_stream_idx: Option<usize>,
    video_decoder: Option<Box<dyn Decoder>>,
    video_encoder: Option<Box<dyn Encoder>>,
    audio_decoder: Option<Box<dyn Decoder>>,
    /// One entry per output audio stream: `-map_channel` can split a single
    /// input stream into several mono/multi-channel outputs.
    audio_outputs: Vec<AudioOutput>,
    /// Stream-copy audio target (stream copy never remaps channels).
    audio_copy_out_stream: Option<usize>,
    subtitle_decoder: Option<Box<dyn Decoder>>,
    subtitle_encoder: Option<Box<dyn Encoder>>,
    video_graph: Option<Graph>,
    /// Per-branch stream-copy decisions. Usually the global `-c:v copy` /
    /// `-c:a copy` / `-c:s copy`, but `-c:v:N copy` overrides them for one
    /// output stream.
    video_copy: bool,
    audio_copy: bool,
    subtitle_copy: bool,
    /// Index of the video/audio/subtitle stream in the muxer's stream list,
    /// used to stamp encoded packets (FFmpeg's OutputStream index).
    video_out_stream: Option<usize>,
    subtitle_out_stream: Option<usize>,
    /// `(output stream, input stream)` pairs created from this input, for
    /// default stream metadata inheritance.
    stream_sources: Vec<(usize, usize)>,
}

/// Create decoders/encoders for one selection's streams and append their
/// output streams to `output_streams`.
// The CLI wiring passes the parsed options plus the per-selection pieces;
// bundling them into a struct would only move the same fields around.
#[allow(clippy::too_many_arguments)]
fn build_pipeline(
    opts: &CliOptions,
    format_name: &str,
    video_filter_specs: &[FilterSpec],
    audio_filter_specs: &[FilterSpec],
    input: &InputContext,
    sel: &InputSelection,
    channel_maps: &[AudioChannelMap],
    output_streams: &mut Vec<Stream>,
) -> oxmpeg_core::Result<SelectionPipeline> {
    let video_stream_idx = sel.video;
    let audio_stream_idx = sel.audio;
    let subtitle_stream_idx = sel.subtitle;
    let mut video_decoder = None;
    let mut video_encoder = None;
    let mut audio_decoder = None;
    let mut audio_outputs: Vec<AudioOutput> = Vec::new();
    let mut audio_copy_out_stream = None;
    let mut subtitle_decoder = None;
    let mut subtitle_encoder = None;
    let mut video_graph = None;
    let mut video_out_stream = None;
    let mut subtitle_out_stream = None;
    let mut stream_sources = Vec::new();

    // Stream-qualified options (-c:v:N, -disposition:v:N) are keyed by the
    // ordinal of the output stream within its media type, counted in mux
    // order (FFmpeg's OutputStream index).
    let ordinal = |streams: &[Stream], media_type: MediaType| -> u32 {
        streams
            .iter()
            .filter(|s| s.codec_params.media_type == media_type)
            .count() as u32
    };
    let video_ordinal = ordinal(output_streams, MediaType::Video);
    let audio_ordinal = ordinal(output_streams, MediaType::Audio);
    let subtitle_ordinal = ordinal(output_streams, MediaType::Subtitle);
    let video_codec = opts.stream_codec(MediaType::Video, video_ordinal);
    let audio_codec = opts.stream_codec(MediaType::Audio, audio_ordinal);
    let subtitle_codec = opts.stream_codec(MediaType::Subtitle, subtitle_ordinal);
    let copy_video = match video_codec {
        Some("copy") => true,
        Some(_) => false,
        None => opts.copy_video,
    };
    let copy_audio = match audio_codec {
        Some("copy") => true,
        Some(_) => false,
        None => opts.copy_audio,
    };
    let copy_subtitle = match subtitle_codec {
        Some("copy") => true,
        Some(_) => false,
        None => opts.copy_subtitle,
    };

    // --- Video ---
    if let Some(idx) = video_stream_idx {
        // The video branch appends exactly one muxer stream (copy or encode).
        video_out_stream = Some(output_streams.len());
        let in_stream = &input.streams[idx];
        let in_params = &in_stream.codec_params;

        // -r becomes an fps filter appended after the user's -vf chain; a
        // copied stream keeps its input rate instead. A copied stream
        // cannot take filters at all, so -vf/-r are rejected for it (or
        // ignored with a warning for -r), per stream.
        let mut video_filter_specs = video_filter_specs.to_vec();
        if copy_video {
            if opts.frame_rate.is_some() {
                eprintln!("Warning: -r is ignored with stream copy (-c:v copy)");
            }
            if !video_filter_specs.is_empty() {
                return Err(Error::Other(
                    "-vf cannot be used with stream copy (-c:v copy)".into(),
                ));
            }
        } else if let Some(rate) = &opts.frame_rate {
            let parsed = parse_frame_rate(rate)
                .map_err(|e| Error::Other(format!("Invalid frame rate for -r: {e}")))?;
            video_filter_specs.push(FilterSpec {
                name: "fps".to_string(),
                args: vec![("fps".to_string(), format!("{}/{}", parsed.num, parsed.den))],
            });
        }

        // The output disposition starts from the input's (FFmpeg copies it
        // for video streams in ffmpeg_mux_init.c), then -disposition
        // overrides apply. A copied static PNG is the only input that is
        // unambiguously a single still picture, so it is treated as cover
        // art without an explicit -disposition; a motion MJPEG file holds a
        // movie, not a cover, so JPEG covers need an explicit
        // -disposition:v attached_pic.
        let disposition_override = opts.disposition_override(MediaType::Video, video_ordinal);
        let mut disposition = in_stream.disposition;
        if let Some(spec) = disposition_override {
            disposition = parse_disposition_names(spec)?;
        } else if copy_video && input.format_name() == "png" && in_params.codec_id == CodecId::Png {
            // APNG demuxes as the Apng codec and is not a single picture;
            // a plain PNG is exactly one frame.
            disposition |= Disposition::ATTACHED_PIC;
        }

        if copy_video {
            let mut out_stream = Stream::new(output_streams.len(), in_params.clone());
            out_stream.time_base = in_stream.time_base;
            out_stream.duration = in_stream.duration;
            apply_color_options(&mut out_stream.codec_params, opts);
            stream_sources.push((out_stream.index, idx));
            out_stream.disposition = disposition;
            output_streams.push(out_stream);
        } else {
            let out_codec_id = if let Some(name) = video_codec.filter(|name| *name != "copy") {
                CodecId::from_name(name)
                    .ok_or_else(|| Error::Other(format!("Unknown video codec: '{name}'")))?
            } else if let Some(ref name) = opts.video_codec {
                CodecId::from_name(name)
                    .ok_or_else(|| Error::Other(format!("Unknown video codec: '{name}'")))?
            } else {
                let muxer_factory =
                    format_registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
                let default_codec = muxer_factory.descriptor().video_codec;
                if default_codec == CodecId::None {
                    return Err(Error::Other(format!(
                        "Format '{format_name}' has no default video codec. Use -c:v."
                    )));
                }
                default_codec
            };

            // FFmpeg configure_filtergraph(): the encoder is initialized from
            // the filter graph output. The graph's last node is an explicit
            // scale to the encoder's preferred format, so the frames it
            // produces are guaranteed to be in that format whatever the user
            // chain asked for in between (FFmpeg reaches the same result by
            // negotiating the encoder format into the sink).
            let supported: Vec<PixelFormat> = codec_registry::find_encoder(out_codec_id)
                .map(|factory| factory.descriptor().supported_pixel_formats.to_vec())
                .unwrap_or_default();
            // FFmpeg: the encoder frame size is -s on the output, or the
            // filtered stream's size when unset. This CLI has no dynamic
            // encoder reconfiguration, so the sink always states it.
            let input_size = (in_params.width, in_params.height);
            let out_video_size = opts.output_video_size.unwrap_or(input_size);
            // FFmpeg negotiates the encoder's formats into the filter graph
            // sink, so a format the encoder cannot take (e.g. RGB from a PNG
            // decoder feeding the JPEG encoder) is converted even when the
            // user asked for no filters at all.
            let needs_graph = !video_filter_specs.is_empty()
                || out_video_size != input_size
                || (!supported.is_empty() && !supported.contains(&in_params.pixel_format));
            let out_pixel_format = if !needs_graph {
                in_params.pixel_format
            } else {
                let preferred = if supported.contains(&in_params.pixel_format) {
                    in_params.pixel_format
                } else {
                    // The encoder's preferred format may not be reachable from
                    // the decoded format (dcp has no YUV -> ARGB converter, for
                    // example). Pick the first supported format the scale
                    // converter can actually produce.
                    supported
                        .iter()
                        .copied()
                        .find(|&fmt| can_convert_pixel_format(in_params.pixel_format, fmt))
                        .or_else(|| supported.first().copied())
                        .unwrap_or(in_params.pixel_format)
                };
                let mut specs = video_filter_specs.to_vec();
                specs.push(FilterSpec {
                    name: "scale".to_string(),
                    args: vec![("format".to_string(), preferred.name().to_string())],
                });
                video_graph = build_graph(
                    &specs,
                    in_stream.time_base,
                    in_stream.time_base,
                    true,
                    FilterFormat::Pixel(in_params.pixel_format),
                    GraphGeometry {
                        source: Some(input_size),
                        sink: Some(out_video_size),
                    },
                )?;
                preferred
            };

            let dec = DecoderBuilder::new(decoder_params_with_threads(
                in_params.clone(),
                opts.thread_count,
            ))
            .open()?;
            video_decoder = Some(dec);

            let mut enc_builder = EncoderBuilder::new(out_codec_id, MediaType::Video);
            enc_builder.width = out_video_size.0;
            enc_builder.height = out_video_size.1;
            enc_builder.pixel_format = out_pixel_format;
            enc_builder.time_base = in_stream.time_base;
            // Honor `EncoderBuilder::with_thread_count`; `-threads` also keeps
            // its codec-private entry, which the builder reads as a fallback.
            let threads = opts.thread_count.filter(|&n| n > 0).unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
            });
            enc_builder = enc_builder.with_thread_count(threads);

            if let Some(br) = opts.bitrate_video {
                enc_builder.bit_rate = br;
            }

            // Check if muxer needs GLOBAL_HEADER
            if let Some(muxer_factory) = format_registry::find_muxer_by_name(format_name) {
                let mflags = muxer_factory.descriptor().flags;
                if mflags.contains(oxmpeg_format::muxer::OutputFormatFlags::GLOBALHEADER) {
                    enc_builder.flags |= CodecFlags::GLOBAL_HEADER;
                }
            }

            // Apply codec-private options
            for (key, value) in &opts.codec_options {
                enc_builder.options.set(key, value);
            }

            let enc = enc_builder.open()?;
            let encoder_extradata = enc.extradata();
            video_encoder = Some(enc);

            let mut out_params =
                oxmpeg_codec::decoder::CodecParameters::new(out_codec_id, MediaType::Video);
            out_params.extradata = encoder_extradata.unwrap_or_default();
            out_params.time_base = in_stream.time_base;
            out_params.width = out_video_size.0;
            out_params.height = out_video_size.1;
            out_params.pixel_format = out_pixel_format;
            // The encoder API carries no colour description; inherit the
            // input stream's (what FFmpeg gets from the frames) and let
            // explicit -color_* options override it.
            out_params.color_range = in_params.color_range;
            out_params.color_space = in_params.color_space;
            out_params.color_primaries = in_params.color_primaries;
            out_params.color_trc = in_params.color_trc;
            apply_color_options(&mut out_params, opts);
            let mut out_stream = Stream::new(output_streams.len(), out_params);
            out_stream.time_base = in_stream.time_base;
            out_stream.duration = in_stream.duration;
            stream_sources.push((out_stream.index, idx));
            out_stream.disposition = disposition;
            output_streams.push(out_stream);
        }
    }

    // --- Audio ---
    if let Some(idx) = audio_stream_idx {
        // The audio branch appends one muxer stream when copying, or one
        // encoded output per `-map_channel` group (a single passthrough
        // group when no `-map_channel` applies) otherwise. `build_audio_output`
        // sets up each output's graph, encoder and stream, so both the
        // single-transcode and the channel-splitting cases share this path.
        let in_stream = &input.streams[idx];
        let in_params = &in_stream.codec_params;
        let groups = audio_channel_groups(channel_maps, sel.file, idx)?;
        let map_channel_used = groups.iter().any(|group| !group.is_empty());

        // -ar/-af are applied per stream when it is transcoded; a copied
        // stream keeps its input rate and cannot take filters. -ar is a
        // warning, -af a hard error, mirroring the video side.
        if copy_audio {
            if opts.sample_rate.is_some() {
                eprintln!("Warning: -ar is ignored with stream copy (-c:a copy)");
            }
            if !audio_filter_specs.is_empty() {
                return Err(Error::Other(
                    "-af cannot be used with stream copy (-c:a copy)".into(),
                ));
            }
        }

        // Like video: start from the input stream's disposition, then
        // apply -disposition:a[:N].
        let disposition_override = opts.disposition_override(MediaType::Audio, audio_ordinal);
        let mut disposition = in_stream.disposition;
        if let Some(spec) = disposition_override {
            disposition = parse_disposition_names(spec)?;
        }

        if copy_audio {
            if map_channel_used {
                eprintln!("Warning: -map_channel is ignored with stream copy (-c:a copy)");
            }
            let mut out_stream = Stream::new(output_streams.len(), in_params.clone());
            out_stream.time_base = in_stream.time_base;
            out_stream.duration = in_stream.duration;
            stream_sources.push((out_stream.index, idx));
            out_stream.disposition = disposition;
            let index = out_stream.index;
            output_streams.push(out_stream);
            audio_copy_out_stream = Some(index);
        } else {
            let dec = DecoderBuilder::new(decoder_params_with_threads(
                in_params.clone(),
                opts.thread_count,
            ))
            .open()?;
            audio_decoder = Some(dec);
            for group in groups {
                let out = build_audio_output(
                    opts,
                    format_name,
                    audio_filter_specs,
                    in_stream,
                    group,
                    output_streams,
                )?;
                // Default stream metadata inherits from the source stream,
                // one entry per encoded audio output.
                stream_sources.push((out.out_stream, idx));
                audio_outputs.push(out);
            }
        }
    }
    // --- Subtitle ---
    if let Some(idx) = subtitle_stream_idx {
        // The subtitle branch appends exactly one muxer stream (copy or
        // encode). Subtitle packets carry one cue each; the registry facade
        // (oxmpeg-subtitle-oxideav) carries the cue text in a zero-sized
        // video frame's first plane.
        subtitle_out_stream = Some(output_streams.len());
        let in_stream = &input.streams[idx];
        let in_params = &in_stream.codec_params;

        // Like video: start from the input stream's disposition, then
        // apply -disposition:s[:N].
        let disposition_override = opts.disposition_override(MediaType::Subtitle, subtitle_ordinal);
        let mut disposition = in_stream.disposition;
        if let Some(spec) = disposition_override {
            disposition = parse_disposition_names(spec)?;
        }

        if copy_subtitle {
            let mut out_stream = Stream::new(output_streams.len(), in_params.clone());
            out_stream.time_base = in_stream.time_base;
            out_stream.duration = in_stream.duration;
            stream_sources.push((out_stream.index, idx));
            out_stream.disposition = disposition;
            output_streams.push(out_stream);
        } else {
            let out_codec_id = if let Some(name) = subtitle_codec.filter(|name| *name != "copy") {
                CodecId::from_name(name)
                    .ok_or_else(|| Error::Other(format!("Unknown subtitle codec: '{name}'")))?
            } else if let Some(ref name) = opts.subtitle_codec {
                let id = CodecId::from_name(name)
                    .ok_or_else(|| Error::Other(format!("Unknown subtitle codec: '{name}'")))?;
                if media_type_for_codec(id) != MediaType::Subtitle {
                    return Err(Error::Other(format!(
                        "Codec '{name}' is not a subtitle codec"
                    )));
                }
                id
            } else {
                // The muxer's declared default (FFmpeg's
                // AVOutputFormat.subtitle_codec): ASS for Matroska and the
                // ASS writer, WebVTT for WebM.
                let default = format_registry::find_muxer_by_name(format_name)
                    .map(|factory| factory.descriptor().subtitle_codec)
                    .unwrap_or(CodecId::None);
                if default == CodecId::None {
                    return Err(Error::Other(format!(
                        "Format '{format_name}' has no default subtitle codec. Use -c:s."
                    )));
                }
                default
            };
            if codec_registry::find_encoder(out_codec_id).is_none() {
                return Err(Error::Other(format!(
                    "No subtitle encoder for '{}'; use -c:s copy to remux it",
                    out_codec_id.name()
                )));
            }

            // Subtitle timestamps are microseconds (AV_TIME_BASE), like
            // FFmpeg's AVSubtitle pts and the adapters' carrier frames. The
            // packet loop rescales them from the stream time base before
            // decoding, so the decoder's parameters carry that same base:
            // leaving the demuxer's time base here would rescale twice.
            let subtitle_time_base = Rational::new(1, 1_000_000);
            let mut dec_params = in_params.clone();
            dec_params.time_base = subtitle_time_base;
            let dec = DecoderBuilder::new(dec_params).open().map_err(|e| {
                Error::Other(format!(
                    "Cannot decode subtitle stream #{idx} ({}): {e}; use -c:s copy to remux it",
                    in_params.codec_id.name()
                ))
            })?;
            subtitle_decoder = Some(dec);

            let mut enc_builder = EncoderBuilder::new(out_codec_id, MediaType::Subtitle);
            enc_builder.time_base = subtitle_time_base;
            // ffmpeg_enc.c copies the decoder's subtitle header to the
            // encoder. The ASS encoder re-exposes it as extradata so the
            // muxer keeps the styles in CodecPrivate instead of dropping them.
            if in_params.codec_id == CodecId::SubSsa {
                enc_builder.extradata = in_params.extradata.clone();
            }
            for (key, value) in &opts.codec_options {
                enc_builder.options.set(key, value);
            }
            let enc = enc_builder.open()?;
            let encoder_extradata = enc.extradata();
            subtitle_encoder = Some(enc);

            let mut out_params =
                oxmpeg_codec::decoder::CodecParameters::new(out_codec_id, MediaType::Subtitle);
            out_params.extradata = encoder_extradata.unwrap_or_default();
            out_params.time_base = subtitle_time_base;
            let mut out_stream = Stream::new(output_streams.len(), out_params);
            out_stream.time_base = subtitle_time_base;
            out_stream.duration = if in_stream.time_base.num != 0 && in_stream.time_base.den != 0 {
                rescale_q(in_stream.duration, in_stream.time_base, subtitle_time_base)
            } else {
                in_stream.duration
            };
            stream_sources.push((out_stream.index, idx));
            out_stream.disposition = disposition;
            output_streams.push(out_stream);
        }
    }

    Ok(SelectionPipeline {
        file: sel.file,
        video_stream_idx,
        audio_stream_idx,
        subtitle_stream_idx,
        video_decoder,
        video_encoder,
        audio_decoder,
        audio_outputs,
        audio_copy_out_stream,
        subtitle_decoder,
        subtitle_encoder,
        video_graph,
        video_copy: copy_video,
        audio_copy: copy_audio,
        subtitle_copy: copy_subtitle,
        video_out_stream,
        subtitle_out_stream,
        stream_sources,
    })
}

/// Create one encoded audio output stream, appending it to `output_streams`.
///
/// `channel_map` lists the source channel for every output channel (`-1`
/// mutes); an empty map keeps the input layout. Extraction runs before the
/// `-af` graph, like the `pan` filter FFmpeg inserts for `-map_channel`
/// (fftools/ffmpeg_filter.c: configure_output_audio_filter()).
fn build_audio_output(
    opts: &CliOptions,
    format_name: &str,
    audio_filter_specs: &[FilterSpec],
    in_stream: &Stream,
    channel_map: Vec<i32>,
    output_streams: &mut Vec<Stream>,
) -> oxmpeg_core::Result<AudioOutput> {
    let in_params = &in_stream.codec_params;
    let out_codec_id = if let Some(ref name) = opts.audio_codec {
        CodecId::from_name(name)
            .ok_or_else(|| Error::Other(format!("Unknown audio codec: '{name}'")))?
    } else {
        let muxer_factory =
            format_registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
        let default_codec = muxer_factory.descriptor().audio_codec;
        if default_codec == CodecId::None {
            return Err(Error::Other(format!(
                "Format '{format_name}' has no default audio codec. Use -c:a."
            )));
        }
        default_codec
    };

    let mapped = !channel_map.is_empty();
    let out_layout = if mapped {
        default_channel_layout(channel_map.len())
    } else {
        in_params.channel_layout.clone()
    };

    // FFmpeg's audio links use time_base = 1/sample_rate. The graph's
    // last node is an explicit aresample to the rate and sample format
    // the encoder consumes, so frames really come out converted even
    // when negotiation cannot express rates (there are no sample-rate
    // format lists yet).
    let in_rate = if in_params.sample_rate > 0 {
        in_params.sample_rate
    } else {
        48000
    };
    let out_rate = opts
        .sample_rate
        .or_else(|| aresample_rate(audio_filter_specs))
        .unwrap_or(in_rate);
    let supported: Vec<SampleFormat> = codec_registry::find_encoder(out_codec_id)
        .map(|factory| factory.descriptor().supported_sample_formats.to_vec())
        .unwrap_or_default();
    let mut graph = None;
    let out_sample_format = if audio_filter_specs.is_empty() && out_rate == in_rate {
        in_params.sample_format
    } else {
        let preferred = if supported.contains(&in_params.sample_format) {
            in_params.sample_format
        } else {
            supported
                .first()
                .copied()
                .unwrap_or(in_params.sample_format)
        };
        let mut specs = audio_filter_specs.to_vec();
        specs.push(FilterSpec {
            name: "aresample".to_string(),
            args: vec![
                ("osr".to_string(), out_rate.to_string()),
                ("osf".to_string(), preferred.name().to_string()),
            ],
        });
        graph = build_graph(
            &specs,
            rate_time_base(in_rate),
            rate_time_base(out_rate),
            false,
            FilterFormat::Sample(in_params.sample_format),
            GraphGeometry::default(),
        )?;
        preferred
    };

    let audio_time_base = if out_rate != in_rate {
        rate_time_base(out_rate)
    } else {
        in_stream.time_base
    };
    let mut enc_builder = EncoderBuilder::new(out_codec_id, MediaType::Audio);
    enc_builder.sample_rate = out_rate;
    enc_builder.sample_format = out_sample_format;
    enc_builder.channel_layout = out_layout.clone();
    enc_builder.time_base = audio_time_base;
    // Containers such as MP4 need global headers (ASC for AAC) and
    // raw access units instead of ADTS frames.
    if let Some(muxer_factory) = format_registry::find_muxer_by_name(format_name) {
        let mflags = muxer_factory.descriptor().flags;
        if mflags.contains(oxmpeg_format::muxer::OutputFormatFlags::GLOBALHEADER) {
            enc_builder.flags |= CodecFlags::GLOBAL_HEADER;
        }
    }
    let threads = opts
        .thread_count
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() as u32));
    enc_builder = enc_builder.with_thread_count(threads);

    if let Some(br) = opts.bitrate_audio {
        enc_builder.bit_rate = br;
    }

    // Apply codec-private options (as the video branch does): this is
    // how `-application audio`, `-frame_size`, `-cbr` and friends
    // reach the audio encoder.
    for (key, value) in &opts.codec_options {
        enc_builder.options.set(key, value);
    }

    let enc = enc_builder.open()?;
    let encoder_extradata = enc.extradata();

    let mut out_params =
        oxmpeg_codec::decoder::CodecParameters::new(out_codec_id, MediaType::Audio);
    out_params.extradata = encoder_extradata.unwrap_or_default();
    out_params.time_base = audio_time_base;
    out_params.sample_rate = out_rate;
    out_params.sample_format = out_sample_format;
    out_params.channel_layout = out_layout;
    let out_stream = output_streams.len();
    let mut stream = Stream::new(out_stream, out_params);
    stream.time_base = audio_time_base;
    // The stream duration is in time-base units, so it moves with the
    // time base when a rate change redefines it.
    stream.duration =
        if out_rate != in_rate && in_stream.time_base.num != 0 && in_stream.time_base.den != 0 {
            rescale_q(in_stream.duration, in_stream.time_base, audio_time_base)
        } else {
            in_stream.duration
        };
    output_streams.push(stream);

    Ok(AudioOutput {
        encoder: enc,
        graph,
        out_stream,
        channel_map: mapped.then_some(channel_map),
    })
}

/// Output sample rate requested by the last `aresample` filter in a chain
/// (its `osr` option), if any.
pub fn aresample_rate(specs: &[FilterSpec]) -> Option<u32> {
    specs
        .iter()
        .rev()
        .find(|spec| spec.name == "aresample")
        .and_then(|spec| {
            spec.args
                .iter()
                .find(|(key, _)| key == "osr" || key == "out_sample_rate")
                .and_then(|(_, value)| value.parse().ok())
        })
}

/// Time base of an audio link for a sample rate (FFmpeg audio links always
/// carry `time_base = 1/sample_rate`).
fn rate_time_base(rate: u32) -> Rational {
    Rational::new(1, i32::try_from(rate).unwrap_or(i32::MAX))
}

/// Annotate a decoder failure with the codec and stream it came from.
///
/// Control-flow signals (`Again` while a decoder needs more input) pass
/// through untouched so the drain loops can keep matching on them.
fn decoder_error(err: Error, codec: Option<&'static str>, stream_index: usize) -> Error {
    err.with_context_if_failure(format!(
        "decoder '{}' failed on stream #{stream_index}",
        codec.unwrap_or("unknown")
    ))
}

/// Demux -> decode -> (filter) -> encode -> mux for one selected input,
/// draining filters, decoders and encoders at EOF. Returns the video frame
/// count for the final `Output:` summary.
fn run_pipeline(
    opts: &CliOptions,
    input: &mut InputContext,
    pipeline: &mut SelectionPipeline,
    sink: &mut OutputSink<'_>,
    interrupt: &Interrupt,
    limits: InputLimits,
    bench: &mut Benchmark,
) -> oxmpeg_core::Result<u64> {
    let InputLimits { seek } = limits;
    let video_stream_idx = pipeline.video_stream_idx;
    let audio_stream_idx = pipeline.audio_stream_idx;
    let subtitle_stream_idx = pipeline.subtitle_stream_idx;
    // Muxer stream indices for stamped encoder packets, which can differ from
    // the demuxer's stream indices.
    let video_out_stream_idx = pipeline.video_out_stream.unwrap_or(0);
    let subtitle_out_stream_idx = pipeline.subtitle_out_stream.unwrap_or(0);
    // Muxer streams this pipeline writes, for -shortest bookkeeping.
    let pipeline_out_streams: Vec<usize> =
        [pipeline.video_out_stream, pipeline.subtitle_out_stream]
            .into_iter()
            .flatten()
            .chain(pipeline.audio_outputs.iter().map(|out| out.out_stream))
            .chain(pipeline.audio_copy_out_stream)
            .collect();
    let window = time_window(opts, pipeline.file, seek)?;
    // Selected streams and those that already reached the -t end, to stop
    // only when none of them can still produce an in-window packet.
    let selected_stream_count = [video_stream_idx, audio_stream_idx, subtitle_stream_idx]
        .into_iter()
        .flatten()
        .count();
    let mut streams_past_end: HashSet<usize> = HashSet::new();
    // Codec names for error context; captured before the decoders are
    // borrowed mutably by the loop below.
    let video_decoder_name = pipeline
        .video_decoder
        .as_ref()
        .map(|decoder| decoder.descriptor().name);
    let audio_decoder_name = pipeline
        .audio_decoder
        .as_ref()
        .map(|decoder| decoder.descriptor().name);
    let mut video_frames_out = 0u64;
    let mut packets_out = 0u64;
    let mut last_time_us = 0i64;
    let frame_limit = opts.frames_video.unwrap_or(u64::MAX);
    // Frame-threaded decoders need several packets in flight before their
    // first picture is emitted. Drain only after a small batch so they can
    // overlap work across frames.
    let mut video_pending = 0u32;
    // FFmpeg configures the output scaler from the first decoded frame and
    // auto-scales later frames whose coded size changes.
    let mut video_display_size: Option<(u32, u32)> = None;
    const DECODE_BATCH: u32 = 64;
    let started = Instant::now();

    // Demux -> decode -> (filter) -> encode -> mux
    loop {
        // Ctrl-C also stops a loop that is still draining buffered packets.
        if interrupt.is_cancelled() {
            return Err(Error::Interrupted);
        }
        // -shortest: every stream is past the shortest stream's end, so the
        // remaining packets would only be dropped.
        if sink.shortest.pipeline_finished(&pipeline_out_streams) {
            break;
        }
        let read = input.read_packet();
        bench.stage(BenchStage::Demux);
        let mut packet = match read {
            Ok(pkt) => pkt,
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        };

        let stream_idx = packet.stream_index;
        let selected = Some(stream_idx) == video_stream_idx
            || Some(stream_idx) == audio_stream_idx
            || Some(stream_idx) == subtitle_stream_idx;
        if !selected {
            continue;
        }

        // -ss before -i: timestamps are shifted by the seek target unless
        // -copyts, like FFmpeg's ts_fixup() (ffmpeg_demux.c) adding
        // ifile->ts_offset to pts/dts.
        if let Some(s) = seek
            && !opts.copy_ts
        {
            let time_base = input.streams[stream_idx].time_base;
            let offset = rescale_q(-s.target_us, av_time_base_q(), time_base);
            if packet.pts != NOPTS_VALUE {
                packet.pts += offset;
            }
            if packet.dts != NOPTS_VALUE {
                packet.dts += offset;
            }
        }

        // -ss / -t / -to: skip packets outside the requested window. -t applies
        // to every output stream (FFmpeg limits each one), so the loop only
        // stops once all selected streams passed the end: streams stored in
        // bursts must not lose the ones behind the first. A decoded audio
        // packet that straddles the start is kept so trim_audio_frame() can
        // cut its samples exactly (FFmpeg's atrim); every other stream drops
        // whole packets.
        if let Some(ref w) = window
            && let Some(us) = packet_time_us(&packet, &input.streams[stream_idx])
        {
            if us < w.start_us {
                let trims_audio = Some(stream_idx) == audio_stream_idx
                    && !pipeline.audio_copy
                    && pipeline.audio_decoder.is_some();
                let straddles = trims_audio
                    && packet_end_us(&packet, &input.streams[stream_idx])
                        .is_some_and(|end| end > w.start_us);
                if !straddles {
                    continue;
                }
            }
            if let Some(end) = w.end_us
                && us >= end
            {
                streams_past_end.insert(stream_idx);
                if streams_past_end.len() >= selected_stream_count {
                    break;
                }
                continue;
            }
            last_time_us = us;
        }

        // Video stream
        if Some(stream_idx) == video_stream_idx {
            if video_frames_out >= frame_limit {
                continue;
            }

            if pipeline.video_copy {
                // Stamp the muxer stream index: with several inputs the
                // demuxer index can differ from the output stream's.
                packet.stream_index = video_out_stream_idx;
                sink.write_packet_as(video_out_stream_idx, &packet)?;
                bench.stage(BenchStage::Mux);
                video_frames_out += 1;
                packets_out += 1;
            } else if let (Some(dec), Some(enc)) =
                (&mut pipeline.video_decoder, &mut pipeline.video_encoder)
            {
                let sent = dec.send_packet(Some(&packet));
                bench.stage(BenchStage::Decode);
                sent.map_err(|e| decoder_error(e, video_decoder_name, stream_idx))?;
                video_pending += 1;
                if video_pending >= DECODE_BATCH {
                    video_pending = 0;
                    loop {
                        let decoded = dec.receive_frame();
                        bench.stage(BenchStage::Decode);
                        match decoded {
                            Ok(frame) => {
                                let frames = autoscale_frames(
                                    filter_frames(pipeline.video_graph.as_mut(), frame)?,
                                    &mut video_display_size,
                                )?;
                                for frame in frames {
                                    if video_frames_out >= frame_limit {
                                        break;
                                    }
                                    let sent = enc.send_frame(Some(&frame));
                                    bench.stage(BenchStage::Encode);
                                    sent?;
                                    drain_encoder_to_output(
                                        &mut **enc,
                                        sink,
                                        video_out_stream_idx,
                                        bench,
                                    )?;
                                    video_frames_out += 1;
                                    packets_out += 1;
                                }
                            }
                            Err(Error::Again) => break,
                            Err(e) => {
                                return Err(decoder_error(e, video_decoder_name, stream_idx));
                            }
                        }
                    }
                }
            }
            if packets_out.is_multiple_of(50) {
                print_stats(
                    opts.stats,
                    video_frames_out,
                    packets_out,
                    started,
                    last_time_us,
                );
            }
            continue;
        }

        // Audio stream
        if Some(stream_idx) == audio_stream_idx {
            if pipeline.audio_copy {
                let out_stream = pipeline.audio_copy_out_stream.unwrap_or(0);
                packet.stream_index = out_stream;
                sink.write_packet_as(out_stream, &packet)?;
                bench.stage(BenchStage::Mux);
                packets_out += 1;
            } else if let Some(dec) = &mut pipeline.audio_decoder {
                let sent = dec.send_packet(Some(&packet));
                bench.stage(BenchStage::Decode);
                sent.map_err(|e| decoder_error(e, audio_decoder_name, stream_idx))?;
                loop {
                    let decoded = dec.receive_frame();
                    bench.stage(BenchStage::Decode);
                    match decoded {
                        Ok(frame) => {
                            let frame = match window {
                                Some(ref w) => {
                                    trim_audio_frame(frame, w, input.streams[stream_idx].time_base)?
                                }
                                None => Some(frame),
                            };
                            let Some(frame) = frame else {
                                continue;
                            };
                            packets_out += encode_audio_frame(
                                &mut pipeline.audio_outputs,
                                frame,
                                sink,
                                bench,
                            )?;
                        }
                        Err(Error::Again) => break,
                        Err(e) => {
                            return Err(decoder_error(e, audio_decoder_name, stream_idx));
                        }
                    }
                }
            }
            if packets_out.is_multiple_of(50) {
                print_stats(
                    opts.stats,
                    video_frames_out,
                    packets_out,
                    started,
                    last_time_us,
                );
            }
            continue;
        }

        // Subtitle stream
        if Some(stream_idx) == subtitle_stream_idx {
            if pipeline.subtitle_copy {
                // Stamp the muxer stream index: the demuxer index can differ
                // when -map selects a stream that is not first in the file.
                let mut pkt = packet.clone();
                pkt.stream_index = subtitle_out_stream_idx;
                sink.write_packet(&pkt)?;
                bench.stage(BenchStage::Mux);
                packets_out += 1;
            } else if let (Some(dec), Some(enc)) = (
                &mut pipeline.subtitle_decoder,
                &mut pipeline.subtitle_encoder,
            ) {
                // Subtitle decoders work in AV_TIME_BASE units: FFmpeg's
                // decode.c rescales the packet from pkt_timebase to
                // AV_TIME_BASE_Q before handing it to the decoder.
                let pkt = rescale_subtitle_packet(&packet, input.streams[stream_idx].time_base);
                let sent = dec.send_packet(Some(&pkt));
                bench.stage(BenchStage::Decode);
                sent?;
                drain_subtitle_frames(
                    dec.as_mut(),
                    enc.as_mut(),
                    sink,
                    subtitle_out_stream_idx,
                    bench,
                )?;
            }
        }
    }

    // Drain filters, decoders and encoders.
    if let Some(graph) = pipeline.video_graph.as_mut() {
        graph.close()?;
        for frame in graph.drain() {
            if video_frames_out < frame_limit
                && let Some(enc) = pipeline.video_encoder.as_mut()
            {
                let sent = enc.send_frame(Some(&frame));
                bench.stage(BenchStage::Encode);
                sent?;
                drain_encoder_to_output(&mut **enc, sink, video_out_stream_idx, bench)?;
                video_frames_out += 1;
                packets_out += 1;
            }
        }
    }
    if let (Some(dec), Some(enc)) = (&mut pipeline.video_decoder, &mut pipeline.video_encoder) {
        let stream_index = video_stream_idx.unwrap_or(0);
        let sent = dec.send_packet(None);
        bench.stage(BenchStage::Decode);
        sent.map_err(|e| decoder_error(e, video_decoder_name, stream_index))?;
        loop {
            let decoded = dec.receive_frame();
            bench.stage(BenchStage::Decode);
            match decoded {
                Ok(frame) => {
                    let frames = autoscale_frames(
                        filter_frames(pipeline.video_graph.as_mut(), frame)?,
                        &mut video_display_size,
                    )?;
                    for frame in frames {
                        if video_frames_out < frame_limit {
                            let sent = enc.send_frame(Some(&frame));
                            bench.stage(BenchStage::Encode);
                            sent?;
                            drain_encoder_to_output(&mut **enc, sink, video_out_stream_idx, bench)?;
                            video_frames_out += 1;
                            packets_out += 1;
                        }
                    }
                }
                Err(Error::Eof | Error::Again) => break,
                Err(e) => {
                    return Err(decoder_error(e, video_decoder_name, stream_index));
                }
            }
        }
        let sent = enc.send_frame(None);
        bench.stage(BenchStage::Encode);
        sent?;
        drain_encoder_to_output(&mut **enc, sink, video_out_stream_idx, bench)?;
    }

    for out in &mut pipeline.audio_outputs {
        if let Some(graph) = out.graph.as_mut() {
            graph.close()?;
            for frame in graph.drain() {
                let sent = out.encoder.send_frame(Some(&frame));
                bench.stage(BenchStage::Encode);
                sent?;
                drain_encoder_to_output(&mut *out.encoder, sink, out.out_stream, bench)?;
                packets_out += 1;
            }
        }
    }
    if let Some(dec) = &mut pipeline.audio_decoder {
        let stream_index = audio_stream_idx.unwrap_or(0);
        let stream_tb = input
            .streams
            .get(stream_index)
            .map(|s| s.time_base)
            .unwrap_or_else(av_time_base_q);
        let sent = dec.send_packet(None);
        bench.stage(BenchStage::Decode);
        sent.map_err(|e| decoder_error(e, audio_decoder_name, stream_index))?;
        loop {
            let decoded = dec.receive_frame();
            bench.stage(BenchStage::Decode);
            match decoded {
                Ok(frame) => {
                    let frame = match window {
                        Some(ref w) => trim_audio_frame(frame, w, stream_tb)?,
                        None => Some(frame),
                    };
                    let Some(frame) = frame else {
                        continue;
                    };
                    packets_out +=
                        encode_audio_frame(&mut pipeline.audio_outputs, frame, sink, bench)?;
                }
                Err(Error::Eof | Error::Again) => break,
                Err(e) => {
                    return Err(decoder_error(e, audio_decoder_name, stream_index));
                }
            }
        }
        for out in &mut pipeline.audio_outputs {
            let sent = out.encoder.send_frame(None);
            bench.stage(BenchStage::Encode);
            sent?;
            drain_encoder_to_output(&mut *out.encoder, sink, out.out_stream, bench)?;
        }
    }

    if let (Some(dec), Some(enc)) = (
        &mut pipeline.subtitle_decoder,
        &mut pipeline.subtitle_encoder,
    ) {
        let sent = dec.send_packet(None);
        bench.stage(BenchStage::Decode);
        sent?;
        drain_subtitle_frames(
            dec.as_mut(),
            enc.as_mut(),
            sink,
            subtitle_out_stream_idx,
            bench,
        )?;
        let sent = enc.send_frame(None);
        bench.stage(BenchStage::Encode);
        sent?;
        drain_subtitle_encoder(enc.as_mut(), sink, subtitle_out_stream_idx, 0, bench)?;
    }

    // -shortest: the pipeline is done, so its streams' final end timestamps
    // are known. This tightens the deadline for the pipelines still to run.
    sink.finish_pipeline(&pipeline_out_streams)?;

    print_stats(
        opts.stats,
        video_frames_out,
        packets_out,
        started,
        last_time_us,
    );
    Ok(video_frames_out)
}

/// Push one decoded audio frame through every audio output of a pipeline:
/// channel extraction, the `-af` graph, then the encoder. Returns the number
/// of encoded packets written.
fn encode_audio_frame(
    outputs: &mut [AudioOutput],
    frame: Frame,
    sink: &mut OutputSink<'_>,
    bench: &mut Benchmark,
) -> oxmpeg_core::Result<u64> {
    let mut packets = 0;
    for out in outputs {
        let mapped = match &out.channel_map {
            Some(map) => map_audio_channels(&frame, map)?,
            None => frame.clone(),
        };
        for frame in filter_frames(out.graph.as_mut(), mapped)? {
            let sent = out.encoder.send_frame(Some(&frame));
            bench.stage(BenchStage::Encode);
            sent?;
            drain_encoder_to_output(&mut *out.encoder, sink, out.out_stream, bench)?;
            packets += 1;
        }
    }
    Ok(packets)
}

fn filter_frames(graph: Option<&mut Graph>, frame: Frame) -> oxmpeg_core::Result<Vec<Frame>> {
    match graph {
        Some(graph) => graph.process(frame),
        None => Ok(vec![frame]),
    }
}

/// Replicate FFmpeg's automatic output scaling: the first decoded frame's
/// size configures the graph, and later frames with a different coded size
/// are bicubic-rescaled back to it.
fn autoscale_frames(
    frames: Vec<Frame>,
    display_size: &mut Option<(u32, u32)>,
) -> oxmpeg_core::Result<Vec<Frame>> {
    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        if let Some(video) = frame.video() {
            let size = (video.width, video.height);
            if display_size.is_none() {
                *display_size = Some(size);
            }
            let target = display_size.expect("display size was just set");
            if size != target {
                out.push(oxmpeg_filter_scale::scale_frame(
                    &frame, target.0, target.1,
                )?);
                continue;
            }
        }
        out.push(frame);
    }
    Ok(out)
}

fn drain_encoder_to_output(
    enc: &mut dyn oxmpeg_codec::encoder::Encoder,
    output: &mut OutputSink<'_>,
    stream_index: usize,
    bench: &mut Benchmark,
) -> oxmpeg_core::Result<()> {
    loop {
        let received = enc.receive_packet();
        bench.stage(BenchStage::Encode);
        match received {
            Ok(mut pkt) => {
                // Encoders do not know the output stream index; stamp it here
                // so the muxer routes audio and video to the right tracks.
                pkt.stream_index = stream_index;
                output.write_packet(&pkt)?;
                bench.stage(BenchStage::Mux);
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Rescale a demuxed packet to the subtitle decoders' microsecond time base
/// (FFmpeg's AVSubtitle pts is in AV_TIME_BASE units; libavcodec/decode.c
/// rescales the packet from `pkt_timebase` before decoding).
fn rescale_subtitle_packet(packet: &Packet, tb: Rational) -> Packet {
    if tb.num == 0 || tb.den == 0 {
        return packet.clone();
    }
    let us = Rational::new(1, 1_000_000);
    let mut out = packet.clone();
    if out.pts != NOPTS_VALUE {
        out.pts = rescale_q(out.pts, tb, us);
    }
    if out.dts != NOPTS_VALUE {
        out.dts = rescale_q(out.dts, tb, us);
    }
    if out.duration > 0 {
        out.duration = rescale_q(out.duration, tb, us);
    }
    out
}

/// Decode the cues buffered by the subtitle decoder and re-encode each one.
fn drain_subtitle_frames(
    dec: &mut dyn Decoder,
    enc: &mut dyn Encoder,
    output: &mut OutputSink<'_>,
    stream_index: usize,
    bench: &mut Benchmark,
) -> oxmpeg_core::Result<()> {
    loop {
        let decoded = dec.receive_frame();
        bench.stage(BenchStage::Decode);
        match decoded {
            Ok(frame) => {
                let duration = frame.duration;
                let sent = enc.send_frame(Some(&frame));
                bench.stage(BenchStage::Encode);
                sent?;
                drain_subtitle_encoder(enc, output, stream_index, duration, bench)?;
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Drain encoded subtitle packets, stamping the muxer stream index and
/// filling a missing packet duration from the cue: FFmpeg's
/// do_subtitle_out() sets `pkt->duration` from the subtitle display time in
/// AV_TIME_BASE units.
fn drain_subtitle_encoder(
    enc: &mut dyn Encoder,
    output: &mut OutputSink<'_>,
    stream_index: usize,
    fallback_duration: i64,
    bench: &mut Benchmark,
) -> oxmpeg_core::Result<()> {
    loop {
        let received = enc.receive_packet();
        bench.stage(BenchStage::Encode);
        match received {
            Ok(mut pkt) => {
                if pkt.duration <= 0 {
                    pkt.duration = fallback_duration;
                }
                pkt.stream_index = stream_index;
                output.write_packet(&pkt)?;
                bench.stage(BenchStage::Mux);
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// List commands
// ---------------------------------------------------------------------------

fn cmd_codecs() {
    println!("Codecs:");
    println!(" D..... = Decoding supported");
    println!(" .E.... = Encoding supported");
    println!(" ..V... = Video codec");
    println!(" ..A... = Audio codec");
    println!(" ..S... = Subtitle codec");
    println!(" ------");

    // Collect all known codec IDs from decoders and encoders
    let mut seen = std::collections::BTreeMap::<&str, (bool, bool, &str)>::new();

    for factory in codec_registry::decoders() {
        let desc = factory.descriptor();
        let entry = seen.entry(desc.name).or_insert((false, false, ""));
        entry.0 = true;
        if entry.2.is_empty() {
            entry.2 = desc.long_name;
        }
    }
    for factory in codec_registry::encoders() {
        let desc = factory.descriptor();
        let entry = seen.entry(desc.name).or_insert((false, false, ""));
        entry.1 = true;
        if entry.2.is_empty() {
            entry.2 = desc.long_name;
        }
    }

    for (name, (has_dec, has_enc, long_name)) in &seen {
        let d = if *has_dec { 'D' } else { '.' };
        let e = if *has_enc { 'E' } else { '.' };
        let t = match CodecId::from_name(name).map(media_type_for_codec) {
            Some(MediaType::Video) => 'V',
            Some(MediaType::Audio) => 'A',
            Some(MediaType::Subtitle) => 'S',
            _ => '.',
        };
        println!(" {d}{e}{t}... {name:<20} {long_name}");
    }
}

fn cmd_decoders() {
    println!("Decoders:");
    for factory in codec_registry::decoders() {
        let desc = factory.descriptor();
        println!(
            "  {:<20} {} ({})",
            desc.name, desc.long_name, desc.media_type
        );
    }
}

fn cmd_encoders() {
    println!("Encoders:");
    for factory in codec_registry::encoders() {
        let desc = factory.descriptor();
        println!(
            "  {:<20} {} ({})",
            desc.name, desc.long_name, desc.media_type
        );
    }
}

fn cmd_formats() {
    println!("Formats:");
    println!(" D. = Demuxing supported");
    println!(" .M = Muxing supported");
    println!(" --");

    let mut seen = std::collections::BTreeMap::<&str, (bool, bool, &str)>::new();

    for factory in format_registry::demuxers() {
        let desc = factory.descriptor();
        let entry = seen.entry(desc.name).or_insert((false, false, ""));
        entry.0 = true;
        if entry.2.is_empty() {
            entry.2 = desc.long_name;
        }
    }
    for factory in format_registry::muxers() {
        let desc = factory.descriptor();
        let entry = seen.entry(desc.name).or_insert((false, false, ""));
        entry.1 = true;
        if entry.2.is_empty() {
            entry.2 = desc.long_name;
        }
    }

    for (name, (has_demux, has_mux, long_name)) in &seen {
        let d = if *has_demux { 'D' } else { '.' };
        let m = if *has_mux { 'M' } else { '.' };
        println!(" {d}{m} {name:<20} {long_name}");
    }
}

fn cmd_filters() {
    println!("Filters:");
    let mut names: Vec<&str> = oxmpeg_filter::registry::filters()
        .map(|f| f.descriptor().name)
        .collect();
    names.sort();
    for name in names {
        println!("  {name}");
    }
}

fn cmd_muxers() {
    println!("Muxers:");
    let mut names: Vec<&str> = format_registry::muxers()
        .map(|f| f.descriptor().name)
        .collect();
    names.sort();
    for name in names {
        println!("  {name}");
    }
}

fn cmd_demuxers() {
    println!("Demuxers:");
    let mut names: Vec<&str> = format_registry::demuxers()
        .map(|f| f.descriptor().name)
        .collect();
    names.sort();
    for name in names {
        println!("  {name}");
    }
}

fn cmd_pix_fmts() {
    println!("Pixel formats:");
    let mut names: Vec<&str> = PixelFormat::ALL.iter().map(|f| f.name()).collect();
    names.sort_unstable();
    for name in names {
        println!("  {name}");
    }
}

fn cmd_version() {
    println!("oxmpeg version {}", env!("CARGO_PKG_VERSION"));
}

fn cmd_l() {
    println!(
        "oxmpeg is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation; either version 2.1 of the License, or (at your option) any later version."
    );
    println!("License: LGPL-2.1-or-later");
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn guess_format_from_path(path: &str) -> Option<String> {
    let ext = Path::new(path).extension()?.to_str()?;
    let factory = format_registry::guess_muxer_by_extension(ext)?;
    Some(factory.descriptor().name.to_string())
}

/// Open one input, honouring a per-input `-f <format>`.
///
/// Mirrors FFmpeg's `open_input_file()`: `av_find_input_format()` resolves the
/// forced name (case-insensitive, aliases split on commas) and an unknown name
/// is a fatal `Unknown input format: 'x'`.
fn open_input(
    path: &str,
    forced_format: Option<&str>,
    options: &[(&str, &str)],
    interrupt: &Interrupt,
) -> oxmpeg_core::Result<InputContext> {
    match forced_format {
        Some(name) => {
            if format_registry::find_demuxer_by_name(name).is_none() {
                return Err(Error::Other(format!("Unknown input format: '{name}'")));
            }
            InputContext::open_with_format_and_interrupt(path, name, options, interrupt.clone())
        }
        None => InputContext::open_with_options_and_interrupt(path, options, interrupt.clone()),
    }
}

/// Apply `-threads` (or the machine's parallelism when set to auto) to the
/// decoder parameters. Codecs that support threading, such as rav1d, use it;
/// others ignore the hint.
fn decoder_params_with_threads(
    mut params: oxmpeg_codec::decoder::CodecParameters,
    requested: Option<u32>,
) -> oxmpeg_codec::decoder::CodecParameters {
    let threads = requested
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() as u32));
    params.thread_count = threads;
    params
}

/// Override the stream's colour description with any explicit `-color_*`
/// output options (FFmpeg's `-color_primaries`, `-color_trc`, `-colorspace`
/// and `-color_range`).
fn apply_color_options(params: &mut oxmpeg_codec::decoder::CodecParameters, opts: &CliOptions) {
    if let Some(v) = opts.color_range {
        params.color_range = v;
    }
    if let Some(v) = opts.color_space {
        params.color_space = v;
    }
    if let Some(v) = opts.color_primaries {
        params.color_primaries = v;
    }
    if let Some(v) = opts.color_trc {
        params.color_trc = v;
    }
}

fn parse_bitrate(s: &str) -> i64 {
    let s = s.trim();
    if let Some(prefix) = s.strip_suffix('k').or_else(|| s.strip_suffix('K')) {
        prefix.parse::<i64>().unwrap_or(0) * 1000
    } else if let Some(prefix) = s.strip_suffix('M') {
        prefix.parse::<i64>().unwrap_or(0) * 1_000_000
    } else {
        s.parse::<i64>().unwrap_or(0)
    }
}

/// Classify a codec id for the `-codecs` listing and stream selection.
///
/// The match is exhaustive on purpose: a new `CodecId` variant must be
/// classified here instead of silently falling into the audio arm (which is
/// how PGS was once reported as an audio codec).
fn media_type_for_codec(id: CodecId) -> MediaType {
    match id {
        CodecId::None => MediaType::Data,
        CodecId::Mpeg1video
        | CodecId::Mpeg2video
        | CodecId::H261
        | CodecId::H263
        | CodecId::Rv10
        | CodecId::Rv20
        | CodecId::Mjpeg
        | CodecId::Mpeg4
        | CodecId::Rawvideo
        | CodecId::H264
        | CodecId::Theora
        | CodecId::Vp8
        | CodecId::Vp9
        | CodecId::Webp
        | CodecId::WebpAnim
        | CodecId::Gif
        | CodecId::Hevc
        | CodecId::Av1
        | CodecId::Ffv1
        | CodecId::Prores
        | CodecId::JpegXl
        | CodecId::Vc1
        | CodecId::Wmv3
        | CodecId::Wmv1
        | CodecId::Wmv2 => MediaType::Video,
        CodecId::Png | CodecId::Apng | CodecId::Tiff => MediaType::Video,
        CodecId::Bmp => MediaType::Video,
        CodecId::PcmS16le
        | CodecId::PcmS16be
        | CodecId::PcmU16le
        | CodecId::PcmU16be
        | CodecId::PcmS8
        | CodecId::PcmU8
        | CodecId::PcmMulaw
        | CodecId::PcmAlaw
        | CodecId::PcmS32le
        | CodecId::PcmS32be
        | CodecId::PcmU32le
        | CodecId::PcmU32be
        | CodecId::PcmS24le
        | CodecId::PcmS24be
        | CodecId::PcmU24le
        | CodecId::PcmU24be
        | CodecId::PcmF32be
        | CodecId::PcmF32le
        | CodecId::PcmF64be
        | CodecId::PcmF64le
        | CodecId::PcmDvd
        | CodecId::PcmDvda
        | CodecId::AdpcmImaWav
        | CodecId::AdpcmMs
        | CodecId::AdpcmG726Le
        | CodecId::AdpcmG722
        | CodecId::AdpcmCt
        | CodecId::AdpcmSbpro4
        | CodecId::AdpcmSbpro3
        | CodecId::AdpcmSbpro2
        | CodecId::Mp1
        | CodecId::Mp2
        | CodecId::Mp3
        | CodecId::Aac
        | CodecId::Wmav1
        | CodecId::Wmav2
        | CodecId::Ac3
        | CodecId::Dts
        | CodecId::Eac3
        | CodecId::Mlp
        | CodecId::TrueHd
        | CodecId::Vorbis
        | CodecId::Flac
        | CodecId::Alac
        | CodecId::Tta
        | CodecId::WavPack
        | CodecId::Opus
        | CodecId::Speex => MediaType::Audio,
        CodecId::SubDvdSubtitle
        | CodecId::SubDvbSubtitle
        | CodecId::SubText
        | CodecId::SubXsub
        | CodecId::SubSsa
        | CodecId::SubMovText
        | CodecId::SubPgs
        | CodecId::SubSrt
        | CodecId::SubWebvtt
        | CodecId::SubHdmvText
        | CodecId::SubTtml => MediaType::Subtitle,
        CodecId::Ffmetadata => MediaType::Data,
        CodecId::DvdNav => MediaType::Data,
    }
}

fn die(msg: &str) -> ! {
    eprintln!("Error: {msg}");
    process::exit(1);
}

#[cfg(test)]
mod interrupt_tests {
    use super::*;

    /// Ctrl-C wiring: the signal handler cancels the handle the I/O contexts
    /// were given, which is what turns a blocked read into `Error::Interrupted`.
    #[test]
    fn sigint_cancels_the_interrupt_handle() {
        let interrupt = install_interrupt_handler();
        assert!(!interrupt.is_cancelled());
        signal_hook::low_level::raise(signal_hook::consts::SIGINT).unwrap();
        assert!(interrupt.is_cancelled());
    }
}

#[cfg(test)]
mod media_type_tests {
    use super::*;

    /// Every `CodecId` variant with the media type it must report. The
    /// function's match is exhaustive, so a new variant cannot compile until
    /// it is classified; this table pins what each classification must be.
    #[test]
    fn every_codec_id_is_classified() {
        let cases = [
            (CodecId::None, MediaType::Data),
            // Video.
            (CodecId::Mpeg1video, MediaType::Video),
            (CodecId::Mpeg2video, MediaType::Video),
            (CodecId::H261, MediaType::Video),
            (CodecId::H263, MediaType::Video),
            (CodecId::Rv10, MediaType::Video),
            (CodecId::Rv20, MediaType::Video),
            (CodecId::Mjpeg, MediaType::Video),
            (CodecId::Mpeg4, MediaType::Video),
            (CodecId::Rawvideo, MediaType::Video),
            (CodecId::H264, MediaType::Video),
            (CodecId::Theora, MediaType::Video),
            (CodecId::Vp8, MediaType::Video),
            (CodecId::Vp9, MediaType::Video),
            (CodecId::Webp, MediaType::Video),
            (CodecId::WebpAnim, MediaType::Video),
            (CodecId::Hevc, MediaType::Video),
            (CodecId::Av1, MediaType::Video),
            (CodecId::Ffv1, MediaType::Video),
            (CodecId::Prores, MediaType::Video),
            // Audio.
            (CodecId::PcmS16le, MediaType::Audio),
            (CodecId::PcmS16be, MediaType::Audio),
            (CodecId::PcmU16le, MediaType::Audio),
            (CodecId::PcmU16be, MediaType::Audio),
            (CodecId::PcmS8, MediaType::Audio),
            (CodecId::PcmU8, MediaType::Audio),
            (CodecId::PcmMulaw, MediaType::Audio),
            (CodecId::PcmAlaw, MediaType::Audio),
            (CodecId::PcmS32le, MediaType::Audio),
            (CodecId::PcmS32be, MediaType::Audio),
            (CodecId::PcmU32le, MediaType::Audio),
            (CodecId::PcmU32be, MediaType::Audio),
            (CodecId::PcmS24le, MediaType::Audio),
            (CodecId::PcmS24be, MediaType::Audio),
            (CodecId::PcmU24le, MediaType::Audio),
            (CodecId::PcmU24be, MediaType::Audio),
            (CodecId::PcmF32be, MediaType::Audio),
            (CodecId::PcmF32le, MediaType::Audio),
            (CodecId::PcmF64be, MediaType::Audio),
            (CodecId::PcmF64le, MediaType::Audio),
            (CodecId::PcmDvd, MediaType::Audio),
            (CodecId::PcmDvda, MediaType::Audio),
            (CodecId::AdpcmImaWav, MediaType::Audio),
            (CodecId::AdpcmMs, MediaType::Audio),
            (CodecId::AdpcmCt, MediaType::Audio),
            (CodecId::AdpcmSbpro4, MediaType::Audio),
            (CodecId::AdpcmSbpro3, MediaType::Audio),
            (CodecId::AdpcmSbpro2, MediaType::Audio),
            (CodecId::Mp1, MediaType::Audio),
            (CodecId::Mp2, MediaType::Audio),
            (CodecId::Mp3, MediaType::Audio),
            (CodecId::Aac, MediaType::Audio),
            (CodecId::Ac3, MediaType::Audio),
            (CodecId::Dts, MediaType::Audio),
            (CodecId::Eac3, MediaType::Audio),
            (CodecId::Mlp, MediaType::Audio),
            (CodecId::TrueHd, MediaType::Audio),
            (CodecId::Vorbis, MediaType::Audio),
            (CodecId::Flac, MediaType::Audio),
            (CodecId::Alac, MediaType::Audio),
            (CodecId::Tta, MediaType::Audio),
            (CodecId::WavPack, MediaType::Audio),
            (CodecId::Opus, MediaType::Audio),
            // Subtitles.
            (CodecId::SubDvdSubtitle, MediaType::Subtitle),
            (CodecId::SubDvbSubtitle, MediaType::Subtitle),
            (CodecId::SubText, MediaType::Subtitle),
            (CodecId::SubXsub, MediaType::Subtitle),
            (CodecId::SubSsa, MediaType::Subtitle),
            (CodecId::SubMovText, MediaType::Subtitle),
            (CodecId::SubPgs, MediaType::Subtitle),
            (CodecId::SubSrt, MediaType::Subtitle),
            (CodecId::SubWebvtt, MediaType::Subtitle),
            (CodecId::SubHdmvText, MediaType::Subtitle),
            (CodecId::SubTtml, MediaType::Subtitle),
            (CodecId::DvdNav, MediaType::Data),
        ];
        for (id, expected) in cases {
            assert_eq!(
                media_type_for_codec(id),
                expected,
                "wrong media type for {id:?}"
            );
        }
    }

    /// Regression: the old wildcard arm classified every unlisted codec as
    /// audio, so PGS was listed as an audio codec. Every subtitle codec must
    /// be a subtitle, never audio.
    #[test]
    fn subtitle_codecs_are_never_audio() {
        let subtitle = [
            CodecId::SubDvdSubtitle,
            CodecId::SubDvbSubtitle,
            CodecId::SubText,
            CodecId::SubXsub,
            CodecId::SubSsa,
            CodecId::SubMovText,
            CodecId::SubPgs,
            CodecId::SubSrt,
            CodecId::SubWebvtt,
            CodecId::SubHdmvText,
            CodecId::SubTtml,
        ];
        for id in subtitle {
            assert_eq!(media_type_for_codec(id), MediaType::Subtitle, "{id:?}");
        }
    }
}

#[cfg(test)]
mod color_option_tests {
    use super::*;

    fn parse(args: &[&str]) -> CliOptions {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse_args_from(&args)
    }

    #[test]
    fn color_options_are_parsed() {
        let opts = parse(&[
            "-i",
            "in.mp4",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "out.mp4",
        ]);
        assert!(opts.parse_error.is_none(), "{:?}", opts.parse_error);
        assert_eq!(opts.color_primaries, Some(ColorPrimaries::Bt709));
        assert_eq!(opts.color_trc, Some(ColorTransferCharacteristic::Bt709));
        assert_eq!(opts.color_space, Some(ColorSpace::Bt709));
        assert_eq!(opts.color_range, Some(ColorRange::Mpeg));
    }

    #[test]
    fn invalid_color_option_fails() {
        let opts = parse(&["-i", "in.mp4", "-colorspace", "nope", "out.mp4"]);
        assert!(opts.parse_error.is_some());
    }
}

#[cfg(test)]
mod benchmark_tests {
    use super::*;

    #[test]
    fn summary_line_matches_ffmpeg_format() {
        assert_eq!(
            format_bench(
                Duration::from_millis(1234),
                Duration::from_millis(321),
                Duration::from_millis(45)
            ),
            "bench: utime=0.321s stime=0.045s rtime=1.234s"
        );
    }

    #[test]
    fn stage_line_matches_benchmark_all_format() {
        assert_eq!(
            format_bench_stage("demuxing", Duration::from_millis(250)),
            "bench: demuxing utime=0.250s"
        );
        assert_eq!(
            format_bench_stage("muxing", Duration::from_secs(2)),
            "bench: muxing utime=2.000s"
        );
    }

    #[test]
    fn proc_stat_cpu_fields() {
        // comm contains spaces and parentheses; utime=12 and stime=34 are
        // fields 14 and 15.
        let stat = "1234 (oxmpeg (cli)) S 1 1234 1234 0 -1 4194560 100 0 0 0 12 34 0 0 20 0 1 0 999 1000 10";
        assert_eq!(parse_proc_stat_ticks(stat), Some((12, 34)));
    }

    #[test]
    fn proc_stat_rejects_truncated_line() {
        assert_eq!(parse_proc_stat_ticks("1234 (oxmpeg) S 1 1234"), None);
        assert_eq!(parse_proc_stat_ticks("no comm here"), None);
    }
}

#[cfg(test)]
mod shortest_tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::buffer::Buffer;

    fn stream(index: usize, tb: Rational) -> Stream {
        let mut stream = Stream::new(
            index,
            CodecParameters::new(CodecId::PcmS16le, MediaType::Audio),
        );
        stream.time_base = tb;
        stream
    }

    fn packet(pts: i64, duration: i64, stream_index: usize) -> Packet {
        Packet {
            data: Buffer::new(0),
            pts,
            dts: pts,
            duration,
            stream_index,
            ..Packet::new()
        }
    }

    /// 1 ms time base, two streams.
    fn two_streams(expected: &[Option<i64>; 2]) -> ShortestState {
        let streams = [
            stream(0, Rational::new(1, 1000)),
            stream(1, Rational::new(1, 1000)),
        ];
        ShortestState::new(true, &streams, expected)
    }

    /// Released packets as (pts_ms, stream_index).
    fn ready(state: &mut ShortestState) -> Vec<(i64, usize)> {
        state
            .take_ready()
            .map(|p| (p.pts, p.stream_index))
            .collect()
    }

    #[test]
    fn single_stream_is_not_limited() {
        let streams = [stream(0, Rational::new(1, 1000))];
        let mut state = ShortestState::new(true, &streams, &[Some(500)]);
        assert!(!state.enabled);
        state.send(0, &packet(900, 200, 0));
        assert_eq!(ready(&mut state), [(900, 0)]);
    }

    #[test]
    fn packets_wait_for_every_stream() {
        let mut state = two_streams(&[None, None]);
        state.send(0, &packet(0, 1_000, 0));
        // Stream 1 has not spoken yet: sq waits for one timestamp each.
        assert!(ready(&mut state).is_empty());
        state.send(1, &packet(0, 500, 1));
        // The 500 ms packet is at the queue head; the 1 s one is held back.
        assert_eq!(ready(&mut state), [(0, 1)]);
    }

    #[test]
    fn shortest_stream_cuts_the_long_one() {
        let mut state = two_streams(&[None, None]);
        for i in 0..6 {
            state.send(0, &packet(i * 500, 500, 0)); // video: 0..3 s
            state.send(1, &packet(i * 250, 250, 1)); // audio: 0..1.5 s
        }
        // Everything ending before the 1.5 s audio head got through.
        let released = ready(&mut state);
        assert!(
            released.iter().all(|&(pts, _)| pts <= 1_500),
            "{released:?}"
        );
        state.finish_pipeline(&[1]);
        state.finish_pipeline(&[0]);
        // The video packets ending after the deadline stay buffered forever.
        assert!(ready(&mut state).is_empty());
        assert_eq!(state.streams[0].fifo.len(), 3);
        assert!(state.pipeline_finished(&[0, 1]));
    }

    #[test]
    fn expected_end_finishes_a_stream_early() {
        let mut state = two_streams(&[None, Some(500)]);
        state.send(0, &packet(0, 3_000, 0));
        assert!(ready(&mut state).is_empty());
        // The audio head reaches its container duration: treat it as EOF.
        state.send(1, &packet(0, 500, 1));
        assert_eq!(state.limit_us, Some(500_000));
        assert!(state.streams[0].finished);
        assert!(state.pipeline_finished(&[0, 1]));
    }

    #[test]
    fn unknown_timestamps_pass_through() {
        let mut state = two_streams(&[None, None]);
        state.send(0, &packet(NOPTS_VALUE, 0, 0));
        assert_eq!(ready(&mut state), [(NOPTS_VALUE, 0)]);
    }

    #[test]
    fn buffering_is_capped() {
        let mut state = two_streams(&[None, None]);
        for i in 0..15 {
            state.send(0, &packet(i * 1_000, 1_000, 0));
        }
        // Stream 1 never spoke: past the 10 s cap the oldest packets are
        // released instead of buffering the whole stream (overflow_heartbeat).
        let released = ready(&mut state);
        assert!(!released.is_empty(), "the cap must release old packets");
        assert!(state.streams[0].fifo.len() <= 11);
    }
}

#[cfg(test)]
mod map_channel_tests {
    use super::*;

    fn audio_frame(
        nb_samples: u32,
        format: SampleFormat,
        layout: ChannelLayout,
        planes: &[&[u8]],
    ) -> Frame {
        let mut frame = Frame::new_audio(nb_samples, format, 48000, layout);
        if let Some(audio) = frame.audio_mut() {
            audio.planes = planes
                .iter()
                .map(|data| FramePlane {
                    buffer: Buffer::from_slice(data),
                    offset: 0,
                    linesize: data.len(),
                })
                .collect();
        }
        frame
    }

    fn plane_bytes(frame: &Frame, index: usize) -> Vec<u8> {
        let audio = frame.audio().expect("audio frame");
        let plane = &audio.planes[index];
        plane
            .buffer
            .data()
            .get(plane.offset..plane.offset + plane.linesize)
            .expect("plane in buffer")
            .to_vec()
    }

    /// Regression: muted channels used to be filled with 0x00, but unsigned
    /// 8-bit silence is 0x80 (the format's midpoint, which is what FFmpeg's
    /// swresample writes for a pan-mapped mute).
    #[test]
    fn u8_muted_channel_is_midpoint_silence() {
        let frame = audio_frame(
            4,
            SampleFormat::U8,
            ChannelLayout::stereo(),
            &[&[1, 2, 3, 4, 5, 6, 7, 8]],
        );
        let mapped = map_audio_channels(&frame, &[0, -1]).unwrap();
        assert_eq!(
            plane_bytes(&mapped, 0),
            [1, 0x80, 3, 0x80, 5, 0x80, 7, 0x80]
        );
    }

    #[test]
    fn u8p_muted_channel_is_midpoint_silence() {
        let frame = audio_frame(
            3,
            SampleFormat::U8p,
            ChannelLayout::stereo(),
            &[&[10, 20, 30], &[40, 50, 60]],
        );
        let mapped = map_audio_channels(&frame, &[1, -1]).unwrap();
        assert_eq!(plane_bytes(&mapped, 0), [40, 50, 60]);
        assert_eq!(plane_bytes(&mapped, 1), [0x80, 0x80, 0x80]);
    }

    /// Signed formats keep all-zero silence.
    #[test]
    fn s16_muted_channel_stays_zero() {
        let frame = audio_frame(
            2,
            SampleFormat::S16,
            ChannelLayout::stereo(),
            &[&[1, 0, 2, 0, 3, 0, 4, 0]],
        );
        let mapped = map_audio_channels(&frame, &[-1]).unwrap();
        assert_eq!(plane_bytes(&mapped, 0), [0; 4]);
    }

    /// FFmpeg's `av_channel_layout_default()` walks `channel_layout_map` in
    /// order and picks the first layout with the requested channel count
    /// (libavutil/channel_layout.c, FFmpeg 9.1), so 3 channels is 2.1, 4 is
    /// 4.0, 5 is 5.0, 6 is 5.1, 7 is 6.1 and 8 is 7.1.
    #[test]
    fn default_layout_matches_ffmpeg_channel_map() {
        let cases: &[(usize, &[Channel])] = &[
            (1, &[Channel::FrontCenter]),
            (2, &[Channel::FrontLeft, Channel::FrontRight]),
            (
                3,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::LowFrequency,
                ],
            ),
            (
                4,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::FrontCenter,
                    Channel::BackCenter,
                ],
            ),
            (
                5,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::FrontCenter,
                    Channel::BackLeft,
                    Channel::BackRight,
                ],
            ),
            (
                6,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::FrontCenter,
                    Channel::LowFrequency,
                    Channel::BackLeft,
                    Channel::BackRight,
                ],
            ),
            (
                7,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::FrontCenter,
                    Channel::LowFrequency,
                    Channel::BackCenter,
                    Channel::SideLeft,
                    Channel::SideRight,
                ],
            ),
            (
                8,
                &[
                    Channel::FrontLeft,
                    Channel::FrontRight,
                    Channel::FrontCenter,
                    Channel::LowFrequency,
                    Channel::BackLeft,
                    Channel::BackRight,
                    Channel::SideLeft,
                    Channel::SideRight,
                ],
            ),
        ];
        for &(n, channels) in cases {
            let layout = default_channel_layout(n);
            assert_eq!(layout.nb_channels, n as i32, "{n} channels");
            assert_eq!(layout.channels, channels, "{n} channels");
        }
        let unspecified = default_channel_layout(9);
        assert_eq!(unspecified.order, ChannelOrder::Unspec);
        assert_eq!(unspecified.nb_channels, 9);
    }
}

#[cfg(test)]
mod capability_listing_tests {
    use super::*;

    fn parse(args: &[&str]) -> CliOptions {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse_args_from(&args)
    }

    #[test]
    fn capability_flags_set_modes() {
        for (flag, get) in [
            (
                "-filters",
                (|o: &CliOptions| o.list_filters) as fn(&CliOptions) -> bool,
            ),
            ("-muxers", |o| o.list_muxers),
            ("-demuxers", |o| o.list_demuxers),
            ("-pix_fmts", |o| o.list_pix_fmts),
            ("-version", |o| o.list_version),
            ("-L", |o| o.list_l),
        ] {
            let opts = parse(&[flag]);
            assert!(opts.parse_error.is_none(), "{flag}: {:?}", opts.parse_error);
            assert!(get(&opts), "{flag} did not set its flag");
            assert!(!opts.list_filters || flag == "-filters");
        }
    }

    #[test]
    fn unknown_capability_flag_still_fails() {
        let opts = parse(&["-not_a_real_listing"]);
        assert!(opts.parse_error.is_some());
    }

    #[test]
    fn filter_registry_has_expected_filters() {
        let mut names: Vec<&str> = oxmpeg_filter::registry::filters()
            .map(|f| f.descriptor().name)
            .collect();
        names.sort_unstable();
        for expected in ["scale", "aresample", "crop"] {
            assert!(names.contains(&expected), "missing filter {expected}");
        }
    }

    #[test]
    fn pixel_format_all_is_sorted_unique_and_contains_common_formats() {
        let mut names: Vec<&str> = PixelFormat::ALL.iter().map(|f| f.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PixelFormat::ALL.len());
        for expected in ["yuv420p", "rgb24", "rgba"] {
            assert!(names.contains(&expected), "missing pix fmt {expected}");
        }
    }
}
