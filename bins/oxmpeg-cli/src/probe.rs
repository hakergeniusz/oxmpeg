//! ffprobe-style machine-readable probe output (`-show_format`,
//! `-show_streams`, `-show_programs`, `-of json|default`).
//!
//! Field names and JSON value types follow ffprobe's `ShowFormat` /
//! `ShowStream` writers (fftools/ffprobe.c): fields ffprobe prints through its
//! integer printer (`index`, `channels`, ...) are JSON numbers, fields it
//! prints through its string printer (durations, bit rates, time bases, ...)
//! are JSON strings.
//!
//! [`ProbeSection`] keeps ffprobe's field order for the INI ("default")
//! renderer; [`render_json`] serializes the same representation with
//! `serde_json`.

use oxmpeg_codec::registry as codec_registry;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{ProgramEvent, Stream};
use oxmpeg_format::registry as format_registry;
use serde_json::{Map, Value};

/// One probe value. Values are kept in output order.
#[derive(Debug, Clone, PartialEq)]
pub enum ProbeValue {
    /// A JSON number (ffprobe's integer fields).
    Int(i64),
    /// A JSON string (ffprobe's string fields, including numeric ones it
    /// prints through its string printer).
    Str(String),
    /// A nested object (ffprobe's `disposition` and `tags`).
    Object(Vec<(String, ProbeValue)>),
}

/// One `[PROGRAM]`, `[STREAM]` or `[FORMAT]` section as ordered key/value
/// pairs.
pub type ProbeSection = Vec<(String, ProbeValue)>;

/// Everything requested by `-show_format` / `-show_streams` /
/// `-show_programs`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ProbeReport {
    /// `None` when `-show_streams` was not given.
    pub streams: Option<Vec<ProbeSection>>,
    /// `None` when `-show_format` was not given.
    pub format: Option<ProbeSection>,
    /// One section per EPG event, `None` when `-show_programs` was not given
    /// or the input announced no events.
    pub programs: Option<Vec<ProbeSection>>,
}

/// Collect the requested sections from an opened input.
pub fn build_report(
    ctx: &InputContext,
    path: &str,
    show_format: bool,
    show_streams: bool,
    show_programs: bool,
) -> ProbeReport {
    ProbeReport {
        streams: show_streams.then(|| ctx.streams.iter().map(|s| stream_section(ctx, s)).collect()),
        format: show_format.then(|| format_section(ctx, path)),
        programs: show_programs
            .then(|| {
                ctx.program_events()
                    .iter()
                    .map(program_event_section)
                    .collect::<Vec<_>>()
            })
            .filter(|programs| !programs.is_empty()),
    }
}

/// One EPG event as a `[PROGRAM]` section.
///
/// Fields the container left undefined are omitted (ffprobe's NOPTS fields
/// are absent too), so an event without a title only carries the fields it
/// actually announced.
fn program_event_section(event: &ProgramEvent) -> ProbeSection {
    let mut section = ProbeSection::new();
    section.push((
        "service_id".into(),
        ProbeValue::Int(i64::from(event.service_id)),
    ));
    if let Some(start) = event.start_time {
        section.push(("start".into(), ProbeValue::Int(start)));
    }
    section.push(("duration".into(), ProbeValue::Int(event.duration)));
    if let Some(title) = &event.title {
        section.push(("title".into(), ProbeValue::Str(title.clone())));
    }
    if let Some(description) = &event.description {
        section.push(("description".into(), ProbeValue::Str(description.clone())));
    }
    section
}

fn stream_section(ctx: &InputContext, stream: &Stream) -> ProbeSection {
    let cp = &stream.codec_params;
    let mut section = ProbeSection::new();

    section.push(("index".into(), ProbeValue::Int(stream.index as i64)));
    section.push((
        "codec_name".into(),
        ProbeValue::Str(cp.codec_id.name().into()),
    ));
    if let Some(factory) = codec_registry::find_decoder(cp.codec_id) {
        section.push((
            "codec_long_name".into(),
            ProbeValue::Str(factory.descriptor().long_name.into()),
        ));
    }
    section.push((
        "codec_type".into(),
        ProbeValue::Str(cp.media_type.to_string()),
    ));
    // ffprobe always prints the tag, using av_fourcc2str()'s "[0][0][0][0]"
    // for an unset tag. Most containers do not carry one, so only print it
    // when the demuxer provided it.
    if cp.codec_tag != 0 {
        section.push((
            "codec_tag_string".into(),
            ProbeValue::Str(fourcc_string(cp.codec_tag)),
        ));
        section.push((
            "codec_tag".into(),
            ProbeValue::Str(format!("0x{:04x}", cp.codec_tag)),
        ));
    }

    match cp.media_type {
        MediaType::Video => {
            if cp.width > 0 {
                section.push(("width".into(), ProbeValue::Int(cp.width as i64)));
            }
            if cp.height > 0 {
                section.push(("height".into(), ProbeValue::Int(cp.height as i64)));
            }
            if cp.pixel_format != PixelFormat::None {
                section.push((
                    "pix_fmt".into(),
                    ProbeValue::Str(cp.pixel_format.name().into()),
                ));
            }
        }
        MediaType::Audio => {
            if cp.sample_format != SampleFormat::None {
                section.push((
                    "sample_fmt".into(),
                    ProbeValue::Str(cp.sample_format.name().into()),
                ));
            }
            if cp.sample_rate > 0 {
                section.push((
                    "sample_rate".into(),
                    ProbeValue::Str(cp.sample_rate.to_string()),
                ));
            }
            if cp.channel_layout.nb_channels > 0 {
                section.push((
                    "channels".into(),
                    ProbeValue::Int(cp.channel_layout.nb_channels as i64),
                ));
                section.push((
                    "channel_layout".into(),
                    ProbeValue::Str(channel_layout_name(&cp.channel_layout)),
                ));
            }
        }
        _ => {}
    }

    if stream.time_base.num > 0 && stream.time_base.den > 0 {
        section.push((
            "time_base".into(),
            ProbeValue::Str(stream.time_base.to_string()),
        ));
    }
    // AVStream.start_time is not tracked by the demuxer layer yet; the
    // format-level start time is the closest available value (identical for
    // single-stream files and the common zero-start case).
    section.push((
        "start_time".into(),
        ProbeValue::Str(seconds_string(ctx.start_time)),
    ));
    if let Some(duration) = stream_duration_seconds(stream) {
        section.push(("duration".into(), ProbeValue::Str(format!("{duration:.6}"))));
    }
    if cp.bit_rate > 0 {
        section.push(("bit_rate".into(), ProbeValue::Str(cp.bit_rate.to_string())));
    }
    if stream.nb_frames > 0 {
        section.push((
            "nb_frames".into(),
            ProbeValue::Str(stream.nb_frames.to_string()),
        ));
    }
    section.push((
        "disposition".into(),
        ProbeValue::Object(
            DISPOSITION_FLAGS
                .iter()
                .map(|flag| ((*flag).to_string(), ProbeValue::Int(0)))
                .collect(),
        ),
    ));
    if !stream.metadata.is_empty() {
        section.push(("tags".into(), tags_object(&stream.metadata)));
    }

    section
}

/// Flag names of ffprobe's `disposition` object, in its output order.
const DISPOSITION_FLAGS: &[&str] = &[
    "default",
    "dub",
    "original",
    "comment",
    "lyrics",
    "karaoke",
    "forced",
    "hearing_impaired",
    "visual_impaired",
    "clean_effects",
    "attached_pic",
    "timed_thumbnails",
    "non_diegetic",
    "captions",
    "descriptions",
    "metadata",
    "dependent",
    "still_image",
    "multilayer",
];

fn format_section(ctx: &InputContext, path: &str) -> ProbeSection {
    let mut section: ProbeSection = vec![
        ("filename".into(), ProbeValue::Str(path.into())),
        (
            "nb_streams".into(),
            ProbeValue::Int(ctx.streams.len() as i64),
        ),
        (
            "nb_programs".into(),
            ProbeValue::Int(ctx.programs.len() as i64),
        ),
        (
            "format_name".into(),
            ProbeValue::Str(ctx.format_name().into()),
        ),
    ];
    if let Some(factory) = format_registry::find_demuxer_by_name(ctx.format_name()) {
        section.push((
            "format_long_name".into(),
            ProbeValue::Str(factory.descriptor().long_name.into()),
        ));
    }
    if ctx.start_time != 0 {
        section.push((
            "start_time".into(),
            ProbeValue::Str(seconds_string(ctx.start_time)),
        ));
    }
    // A zero duration means "not known" in the demuxer layer, so it is
    // omitted instead of printed as 0.000000 (ffprobe prints NOPTS as absent).
    let duration = format_duration_us(ctx);
    if duration > 0 {
        section.push(("duration".into(), ProbeValue::Str(seconds_string(duration))));
    }
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size > 0 {
        section.push(("size".into(), ProbeValue::Str(size.to_string())));
        if duration > 0 {
            // ffprobe's format bit_rate is the container size over the
            // duration, truncated to whole bits/s.
            let bit_rate = (size as i128 * 8 * 1_000_000 / duration as i128) as i64;
            section.push(("bit_rate".into(), ProbeValue::Str(bit_rate.to_string())));
        }
    }
    if !ctx.metadata.is_empty() {
        section.push(("tags".into(), tags_object(&ctx.metadata)));
    }

    section
}

fn tags_object(metadata: &oxmpeg_core::metadata::Metadata) -> ProbeValue {
    ProbeValue::Object(
        metadata
            .iter()
            .map(|(key, value)| (key.to_string(), ProbeValue::Str(value.to_string())))
            .collect(),
    )
}

/// Microseconds (AV_TIME_BASE units) as ffprobe's `%.6f` seconds string.
fn seconds_string(us: i64) -> String {
    format!("{:.6}", us as f64 / 1_000_000.0)
}

/// Format duration in AV_TIME_BASE units: the header duration, extended to
/// the end of the longest stream.
///
/// Some demuxers (WAV) fill the header duration with the stream duration in
/// the stream time base instead of microseconds; taking the maximum over the
/// rescaled stream durations keeps the reported length correct, which is what
/// FFmpeg's `update_stream_timings()` does as well.
fn format_duration_us(ctx: &InputContext) -> i64 {
    let stream_max = ctx
        .streams
        .iter()
        .filter(|s| s.duration > 0 && s.time_base.num > 0 && s.time_base.den > 0)
        .map(|s| {
            oxmpeg_core::rational::rescale_q(
                s.duration,
                s.time_base,
                oxmpeg_core::rational::Rational::new(1, 1_000_000),
            )
        })
        .max()
        .unwrap_or(0);
    ctx.duration.max(stream_max)
}

/// Stream duration in seconds: [`Stream::duration`] is expressed in the
/// stream's time base.
fn stream_duration_seconds(stream: &Stream) -> Option<f64> {
    let tb = stream.time_base;
    if stream.duration <= 0 || tb.num <= 0 || tb.den <= 0 {
        return None;
    }
    Some(stream.duration as f64 * tb.num as f64 / tb.den as f64)
}

/// The layout's standard FFmpeg name, or a channel-count description when the
/// layout is unknown (what av_channel_layout_describe falls back to).
fn channel_layout_name(layout: &ChannelLayout) -> String {
    match layout.standard_name() {
        Some(name) => name.to_string(),
        None => format!("{} channels", layout.nb_channels),
    }
}

/// Format a codec tag the way FFmpeg's `av_fourcc_make_string` does (see
/// libavutil/utils.c): alphanumerics and `. -_` as-is, anything else as
/// `[N]`, least significant byte first.
fn fourcc_string(tag: u32) -> String {
    let mut out = String::new();
    for byte in tag.to_le_bytes() {
        let printable = byte.is_ascii_alphanumeric() || b". -_".contains(&byte);
        if printable {
            out.push(byte as char);
        } else {
            out.push_str(&format!("[{byte}]"));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Renderers
// ---------------------------------------------------------------------------

/// ffprobe's `-of json` output.
pub fn render_json(report: &ProbeReport) -> String {
    let mut root = Map::new();
    // ffprobe's section order: programs, streams, format.
    if let Some(programs) = &report.programs {
        root.insert(
            "programs".into(),
            Value::Array(programs.iter().map(section_to_json).collect()),
        );
    }
    if let Some(streams) = &report.streams {
        root.insert(
            "streams".into(),
            Value::Array(streams.iter().map(section_to_json).collect()),
        );
    }
    if let Some(format) = &report.format {
        root.insert("format".into(), section_to_json(format));
    }
    let mut out = serde_json::to_string_pretty(&Value::Object(root))
        .expect("serializing a JSON Value cannot fail");
    out.push('\n');
    out
}

fn section_to_json(section: &ProbeSection) -> Value {
    let mut map = Map::new();
    for (key, value) in section {
        map.insert(key.clone(), value_to_json(value));
    }
    Value::Object(map)
}

fn value_to_json(value: &ProbeValue) -> Value {
    match value {
        ProbeValue::Int(n) => Value::from(*n),
        ProbeValue::Str(s) => Value::from(s.clone()),
        ProbeValue::Object(pairs) => {
            let mut map = Map::new();
            for (key, value) in pairs {
                map.insert(key.clone(), value_to_json(value));
            }
            Value::Object(map)
        }
    }
}

/// ffprobe's `-of default` (INI) output.
pub fn render_default(report: &ProbeReport) -> String {
    let mut out = String::new();
    if let Some(programs) = &report.programs {
        for section in programs {
            out.push_str("[PROGRAM]\n");
            write_ini_pairs(&mut out, section);
            out.push_str("[/PROGRAM]\n");
        }
    }
    if let Some(streams) = &report.streams {
        for section in streams {
            out.push_str("[STREAM]\n");
            write_ini_pairs(&mut out, section);
            out.push_str("[/STREAM]\n");
        }
    }
    if let Some(format) = &report.format {
        out.push_str("[FORMAT]\n");
        write_ini_pairs(&mut out, format);
        out.push_str("[/FORMAT]\n");
    }
    out
}

fn write_ini_pairs(out: &mut String, section: &ProbeSection) {
    for (key, value) in section {
        match value {
            ProbeValue::Int(n) => out.push_str(&format!("{key}={n}\n")),
            ProbeValue::Str(s) => out.push_str(&format!("{key}={s}\n")),
            // ffprobe's default writer prints nested objects as prefixed
            // keys: TAG:<name> for tags, the upper-cased section name for
            // disposition flags.
            ProbeValue::Object(pairs) => {
                let prefix = match key.as_str() {
                    "tags" => "TAG".to_string(),
                    other => other.to_uppercase(),
                };
                for (sub_key, sub_value) in pairs {
                    match sub_value {
                        ProbeValue::Int(n) => {
                            out.push_str(&format!("{prefix}:{sub_key}={n}\n"));
                        }
                        ProbeValue::Str(text) => {
                            out.push_str(&format!("{prefix}:{sub_key}={text}\n"));
                        }
                        ProbeValue::Object(_) => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use serde_json::Value;

    use super::*;

    fn workspace_path(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    fn probe(path: &Path) -> Value {
        let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
        ctx.find_stream_info().unwrap();
        let report = build_report(&ctx, path.to_str().unwrap(), true, true, false);
        serde_json::from_str(&render_json(&report)).unwrap()
    }

    fn wav_fixture() -> PathBuf {
        workspace_path("codecs/oxmpeg-encoder-aac/tests/fixtures/audiogen_stereo_44100.wav")
    }

    fn mp4_fixture() -> PathBuf {
        workspace_path("fuzz/corpus/demux_mp4/late-sei.mp4")
    }

    /// A WAV probe carries the format and audio stream basics.
    #[test]
    fn wav_probe_json_fields() {
        let path = wav_fixture();
        let value = probe(&path);

        assert_eq!(value["format"]["format_name"], "wav");
        assert_eq!(value["format"]["nb_streams"], 1);
        assert_eq!(
            value["format"]["size"],
            path.metadata().unwrap().len().to_string()
        );
        assert_eq!(value["format"]["duration"], "6.000000");
        assert!(value["format"].get("tags").is_none(), "WAV has no metadata");

        let stream = &value["streams"][0];
        assert_eq!(stream["index"], 0);
        assert_eq!(stream["codec_name"], "pcm_s16le");
        assert_eq!(stream["codec_type"], "audio");
        assert_eq!(stream["codec_tag_string"], "[1][0][0][0]");
        assert_eq!(stream["codec_tag"], "0x0001");
        assert_eq!(stream["sample_rate"], "44100");
        assert_eq!(stream["channels"], 2);
        assert_eq!(stream["channel_layout"], "stereo");
        assert_eq!(stream["time_base"], "1/44100");
        assert_eq!(stream["duration"], "6.000000");
        assert_eq!(stream["bit_rate"], "1411200");
        assert!(stream["disposition"].is_object());
        assert_eq!(stream["disposition"]["default"], 0);
    }

    /// An MP4 probe carries the video stream basics.
    #[test]
    fn mp4_probe_json_fields() {
        let path = mp4_fixture();
        let value = probe(&path);

        assert_eq!(value["format"]["format_name"], "mp4");
        assert_eq!(value["format"]["nb_streams"], 1);
        assert_eq!(value["format"]["duration"], "0.400000");

        let stream = &value["streams"][0];
        assert_eq!(stream["index"], 0);
        assert_eq!(stream["codec_name"], "h264");
        assert_eq!(stream["codec_type"], "video");
        assert_eq!(stream["width"], 320);
        assert_eq!(stream["height"], 240);
        assert_eq!(stream["pix_fmt"], "yuv420p");
        assert!(stream["time_base"].is_string());
        assert!(stream["nb_frames"].is_string());
        assert!(stream["disposition"].is_object());
        // Video-only fields must not leak into audio sections and vice versa.
        assert!(stream.get("sample_rate").is_none());
        assert!(stream.get("channels").is_none());
    }

    /// The default (INI) renderer emits ffprobe's section markers and typed
    /// disposition/tag prefixes.
    #[test]
    fn default_output_shape() {
        let path = wav_fixture();
        let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
        ctx.find_stream_info().unwrap();
        let report = build_report(&ctx, path.to_str().unwrap(), true, true, false);
        let text = render_default(&report);

        assert!(text.starts_with("[STREAM]\n"));
        assert!(text.contains("\ncodec_name=pcm_s16le\n"));
        assert!(text.contains("\nDISPOSITION:default=0\n"));
        assert!(text.contains("\n[/STREAM]\n[FORMAT]\n"));
        assert!(text.contains("\nformat_name=wav\n"));
        assert!(text.ends_with("[/FORMAT]\n"));
    }

    /// Only the requested sections appear.
    #[test]
    fn sections_follow_the_flags() {
        let path = wav_fixture();
        let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
        ctx.find_stream_info().unwrap();

        let streams_only = render_json(&build_report(
            &ctx,
            path.to_str().unwrap(),
            false,
            true,
            false,
        ));
        let parsed: Value = serde_json::from_str(&streams_only).unwrap();
        assert!(parsed.get("streams").is_some());
        assert!(parsed.get("format").is_none());

        let format_only = render_json(&build_report(
            &ctx,
            path.to_str().unwrap(),
            true,
            false,
            false,
        ));
        let parsed: Value = serde_json::from_str(&format_only).unwrap();
        assert!(parsed.get("format").is_some());
        assert!(parsed.get("streams").is_none());
    }

    /// JSON strings are escaped (metadata and tags can contain quotes).
    #[test]
    fn json_strings_are_escaped() {
        let report = ProbeReport {
            streams: Some(vec![vec![(
                "tags".into(),
                ProbeValue::Object(vec![(
                    "title".into(),
                    ProbeValue::Str("a\"b\\c\nd\te\u{1}".into()),
                )]),
            )]]),
            format: None,
            programs: None,
        };
        let parsed: Value = serde_json::from_str(&render_json(&report)).unwrap();
        assert_eq!(parsed["streams"][0]["tags"]["title"], "a\"b\\c\nd\te\u{1}");
    }

    /// The fourcc helper matches av_fourcc_make_string for printable and
    /// numeric tags.
    #[test]
    fn fourcc_matches_ffmpeg() {
        assert_eq!(fourcc_string(0), "[0][0][0][0]");
        assert_eq!(fourcc_string(0x0001), "[1][0][0][0]");
        assert_eq!(fourcc_string(u32::from_le_bytes(*b"avc1")), "avc1");
        assert_eq!(fourcc_string(u32::from_le_bytes(*b"mp4a")), "mp4a");
    }

    /// Values that also exist in system ffprobe match it. Known name/shape
    /// differences are documented here and skipped:
    ///  - `format_name`: oxmpeg prints the demuxer's short name ("wav",
    ///    "mp4"); ffprobe prints the demuxer long name
    ///    ("mov,mp4,m4a,3gp,3g2,mj2" for MP4).
    ///  - `channel_layout`: oxmpeg prints it for every audio stream; ffprobe
    ///    9.1 omits it when the demuxer leaves the layout order unspecified.
    ///  - `disposition`: oxmpeg emits every flag cleared because the demuxer
    ///    layer does not track AVStream.disposition; ffprobe marks the default
    ///    track.
    ///  - `start_time`: oxmpeg always prints the format start time per stream
    ///    (per-stream start is not tracked); ffprobe omits it when unknown.
    ///  - `codec_tag_string` / `codec_tag`: oxmpeg derives them from
    ///    CodecParameters::codec_tag and omits them when the demuxer carries
    ///    none (the MP4 demuxer does not set it yet); ffprobe uses the
    ///    container's tag table.
    ///  - format `tags`: oxmpeg only has tags its demuxer parses.
    #[test]
    fn matches_system_ffprobe() {
        if Command::new("ffprobe").arg("-version").output().is_err() {
            eprintln!("skipping: system ffprobe is not installed");
            return;
        }

        // Fields whose values must agree with ffprobe on these fixtures.
        const SHARED_STREAM_FIELDS: &[&str] = &[
            "index",
            "codec_name",
            "codec_type",
            "width",
            "height",
            "pix_fmt",
            "sample_rate",
            "channels",
            "time_base",
        ];

        for path in [wav_fixture(), mp4_fixture()] {
            let ours = probe(&path);
            let output = Command::new("ffprobe")
                .args(["-v", "error", "-show_streams", "-of", "json"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(output.status.success(), "ffprobe failed on {path:?}");
            let theirs: Value = serde_json::from_slice(&output.stdout).unwrap();

            let their_streams = theirs["streams"].as_array().unwrap();
            let our_streams = ours["streams"].as_array().unwrap();
            assert_eq!(our_streams.len(), their_streams.len(), "{path:?}");

            for (i, their_stream) in their_streams.iter().enumerate() {
                for &field in SHARED_STREAM_FIELDS {
                    let Some(their_value) = their_stream.get(field) else {
                        continue;
                    };
                    assert_eq!(
                        &our_streams[i][field], their_value,
                        "stream {i} field {field} differs on {path:?}"
                    );
                }
            }

            // The format section shares the container size and stream count.
            let their_format = Command::new("ffprobe")
                .args(["-v", "error", "-show_format", "-of", "json"])
                .arg(&path)
                .output()
                .unwrap();
            let their_format: Value = serde_json::from_slice(&their_format.stdout).unwrap();
            assert_eq!(ours["format"]["size"], their_format["format"]["size"]);
            assert_eq!(
                ours["format"]["nb_streams"],
                their_format["format"]["nb_streams"]
            );
        }
    }
}
