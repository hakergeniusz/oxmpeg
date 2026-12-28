//! Parser compatibility tests for the FFmpeg-style oxmpeg-cli.
//!
//! `oxmpeg-cli` is a binary-only crate, so `main.rs` is pulled in as a module to
//! exercise `parse_args_from` and the shared value parsers. No media files are
//! used here; the bit-exact remux check is performed manually against FFmpeg.

// main.rs is compiled as a module here; command handlers are driven by the
// binary itself, not by these parser-only tests.
#[allow(dead_code)]
#[path = "../src/main.rs"]
mod cli;

use cli::{
    AudioChannelMap, CliOptions, FilterChain, FilterComplexGraph, FilterSpec, GraphGeometry,
    InputMetadataView, InputStreamInfo, MapTarget, MetadataMap, MetadataOption, MetadataSpec,
    OptionScope, StreamSource, StreamSpec, aresample_rate, audio_channel_groups, build_graph,
    map_audio_channels, parse_args_from, parse_filter_chain, parse_filter_complex,
    parse_frame_rate, parse_map_channel_spec, parse_map_spec, parse_stream_label, parse_time,
    resolve_filter_complex, resolve_output_metadata,
};
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_filter_graph::FilterFormat;
use oxmpeg_format::demuxer::{Chapter, Stream};

fn args(tokens: &[&str]) -> Vec<String> {
    tokens.iter().map(|s| (*s).to_string()).collect()
}

fn ok(tokens: &[&str]) -> CliOptions {
    let opts = parse_args_from(&args(tokens));
    assert!(
        opts.parse_error.is_none(),
        "unexpected parse error: {:?}",
        opts.parse_error
    );
    opts
}

fn err(tokens: &[&str]) -> String {
    let opts = parse_args_from(&args(tokens));
    opts.parse_error
        .unwrap_or_else(|| panic!("expected a parse error for {tokens:?}"))
}

#[test]
fn codec_aliases_and_bitrate_aliases() {
    let opts = ok(&[
        "-vcodec",
        "av1",
        "-acodec",
        "pcm_s16le",
        "-scodec",
        "srt",
        "-vb",
        "2M",
        "-ab",
        "128k",
        "-i",
        "in.mp4",
        "out.mkv",
    ]);
    assert_eq!(opts.video_codec.as_deref(), Some("av1"));
    assert_eq!(opts.audio_codec.as_deref(), Some("pcm_s16le"));
    assert_eq!(opts.subtitle_codec.as_deref(), Some("srt"));
    assert_eq!(opts.bitrate_video, Some(2_000_000));
    assert_eq!(opts.bitrate_audio, Some(128_000));
    assert_eq!(opts.output.as_deref(), Some("out.mkv"));
}

#[test]
fn c_copy_alias_preserves_verified_remux_options() {
    let opts = ok(&["-i", "in.mp4", "-c", "copy", "-y", "out.mkv"]);
    assert!(opts.copy_video);
    assert!(opts.copy_audio);
    assert!(opts.copy_subtitle);
    assert!(opts.overwrite);
    assert_eq!(opts.inputs, vec!["in.mp4"]);
    assert_eq!(opts.output.as_deref(), Some("out.mkv"));
}

#[test]
fn stream_specific_codec_aliases() {
    let opts = ok(&[
        "-i",
        "in.mp4",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "copy",
        "out.mkv",
    ]);
    assert!(opts.copy_video);
    assert_eq!(opts.audio_codec.as_deref(), Some("pcm_s16le"));
    assert!(opts.copy_subtitle);
    assert_eq!(opts.subtitle_codec, None);

    // -c:s <codec> clears a previous copy and selects the encoder.
    let opts = ok(&[
        "-i", "in.mkv", "-c:s", "copy", "-c:s", "srt", "-map", "0:s:0", "out.mkv",
    ]);
    assert!(!opts.copy_subtitle);
    assert_eq!(opts.subtitle_codec.as_deref(), Some("srt"));

    // -c <video codec> does not apply to subtitle streams, -c copy does.
    let opts = ok(&["-i", "in.mkv", "-c", "h264", "out.mkv"]);
    assert_eq!(opts.subtitle_codec, None);
    assert!(!opts.copy_subtitle);
}

#[test]
fn dash_is_accepted_as_input_and_output() {
    let opts = ok(&["-i", "-", "-f", "wav", "-"]);
    assert_eq!(opts.inputs, vec!["-"]);
    assert_eq!(opts.output.as_deref(), Some("-"));
    assert_eq!(opts.format.as_deref(), Some("wav"));
}

#[test]
fn to_is_input_scoped_before_i_and_output_scoped_after() {
    let opts = ok(&["-to", "2", "-ss", "1", "-i", "a.wav", "-to", "3", "out.wav"]);
    assert_eq!(opts.input_to_us, vec![Some(2_000_000)]);
    assert_eq!(opts.output_to_us, Some(3_000_000));
    assert_eq!(opts.input_seek_us, vec![Some(1_000_000)]);

    // Per input: each -to belongs to the next -i.
    let opts = ok(&[
        "-to", "1", "-i", "a.wav", "-to", "2", "-i", "b.wav", "-map", "1:a:0", "out.wav",
    ]);
    assert_eq!(opts.input_to_us, vec![Some(1_000_000), Some(2_000_000)]);
    assert_eq!(opts.output_to_us, None);

    // Same time syntax as -ss/-t.
    let opts = ok(&["-i", "a.wav", "-to", "00:00:01.5", "out.wav"]);
    assert_eq!(opts.output_to_us, Some(1_500_000));
    let msg = err(&["-i", "a.wav", "-to", "nope", "out.wav"]);
    assert!(msg.contains("Invalid time for option -to"), "{msg}");
}

#[test]
fn options_before_i_are_input_scoped_and_after_are_output_scoped() {
    let opts = ok(&[
        "-ss", "00:00:02", "-y", "-i", "in.mp4", "-t", "1.5", "-vf", "hflip", "-n", "out.mkv",
    ]);
    assert_eq!(opts.input_option("-ss"), Some("00:00:02"));
    assert_eq!(opts.input_option("-t"), None);
    assert_eq!(opts.output_option("-t"), Some("1.5"));
    assert_eq!(opts.output_option("-vf"), Some("hflip"));
    assert_eq!(opts.input_seek_us, vec![Some(2_000_000)]);
    assert_eq!(opts.seek_us, None);
    assert_eq!(opts.duration_us, Some(1_500_000));
    assert_eq!(opts.effective_option("-ss"), Some("00:00:02"));

    assert!(
        opts.scoped_options
            .iter()
            .any(|o| { o.key == "-ss" && o.scope == OptionScope::Input(0) })
    );
    assert!(
        opts.scoped_options
            .iter()
            .any(|o| { o.key == "-vf" && o.scope == OptionScope::Output })
    );
    assert_eq!(
        opts.scoped_options
            .iter()
            .filter(|o| o.key == "-y" || o.key == "-n")
            .map(|o| o.scope)
            .collect::<Vec<_>>(),
        vec![OptionScope::Global, OptionScope::Global]
    );
    // The last overwrite flag wins.
    assert!(opts.no_overwrite);
    assert!(!opts.overwrite);
    assert_eq!(
        opts.video_filters,
        vec![FilterSpec {
            name: "hflip".into(),
            args: Vec::new(),
        }]
    );
}

#[test]
fn global_flags_work_in_any_position() {
    for tokens in [
        vec!["-y", "-hide_banner", "-stats", "-i", "in.mp4", "out.mkv"],
        vec!["-i", "in.mp4", "-y", "-hide_banner", "-stats", "out.mkv"],
    ] {
        let opts = ok(&tokens);
        assert!(opts.overwrite);
        assert!(opts.hide_banner);
        assert!(opts.stats);
    }
    let help = ok(&["-i", "in.mp4", "-h"]);
    assert!(help.help);
    let banner = ok(&["-hide_banner", "-codecs"]);
    assert!(banner.hide_banner && banner.list_codecs);
}

#[test]
fn map_specs_supported_and_rejected() {
    assert_eq!(parse_map_spec("0"), Ok(MapTarget::All { file: 0 }));
    assert_eq!(
        parse_map_spec("0:v"),
        Ok(MapTarget::Video { file: 0, index: 0 })
    );
    assert_eq!(
        parse_map_spec("0:v:0"),
        Ok(MapTarget::Video { file: 0, index: 0 })
    );
    assert_eq!(
        parse_map_spec("0:v:2"),
        Ok(MapTarget::Video { file: 0, index: 2 })
    );
    assert_eq!(
        parse_map_spec("0:a"),
        Ok(MapTarget::Audio { file: 0, index: 0 })
    );
    assert_eq!(
        parse_map_spec("0:a:1"),
        Ok(MapTarget::Audio { file: 0, index: 1 })
    );
    assert_eq!(
        parse_map_spec("0:s"),
        Ok(MapTarget::Subtitle { file: 0, index: 0 })
    );
    assert_eq!(
        parse_map_spec("0:s:2"),
        Ok(MapTarget::Subtitle { file: 0, index: 2 })
    );

    // Multi-input: any file index is accepted now.
    assert_eq!(parse_map_spec("1"), Ok(MapTarget::All { file: 1 }));
    assert_eq!(
        parse_map_spec("1:v:0"),
        Ok(MapTarget::Video { file: 1, index: 0 })
    );
    assert_eq!(
        parse_map_spec("2:a:3"),
        Ok(MapTarget::Audio { file: 2, index: 3 })
    );

    // `-map [label]` selects a `-filter_complex` output.
    assert_eq!(parse_map_spec("[v]"), Ok(MapTarget::Label("v".into())));
    assert_eq!(
        parse_map_spec("[out_2]"),
        Ok(MapTarget::Label("out_2".into()))
    );

    for bad in [
        "-0:v", "0:d", "0:v:x", "0:v:1:2", "abc", "0:t:0", "[]", "[a b]", "[v", "1.5",
    ] {
        let e = parse_map_spec(bad).unwrap_err();
        assert!(!e.is_empty(), "empty error for {bad}");
    }
}

#[test]
fn multiple_maps_are_combined_and_conflicts_rejected() {
    let opts = ok(&["-i", "in.mp4", "-map", "0:v:0", "-map", "0:a:1", "out.mkv"]);
    assert_eq!(
        opts.maps,
        vec![
            MapTarget::Video { file: 0, index: 0 },
            MapTarget::Audio { file: 0, index: 1 },
        ]
    );

    // Different files may be mapped independently.
    let opts = ok(&[
        "-i", "a.mp4", "-i", "b.mp4", "-map", "0:v:0", "-map", "1:v:0", "out.mkv",
    ]);
    assert_eq!(
        opts.maps,
        vec![
            MapTarget::Video { file: 0, index: 0 },
            MapTarget::Video { file: 1, index: 0 },
        ]
    );

    let msg = err(&["-i", "in.mp4", "-map", "0:v:0", "-map", "0:v:1", "out.mkv"]);
    assert!(msg.contains("Only one video stream"), "{msg}");
    let msg = err(&["-i", "in.mp4", "-map", "0", "-map", "0:a:2", "out.mkv"]);
    assert!(msg.contains("Only one audio stream"), "{msg}");
}

#[test]
fn map_channel_specs_parse_like_ffmpeg() {
    let map = |file, stream, channel, ofile, ostream, optional| AudioChannelMap {
        file,
        stream,
        channel,
        ofile,
        ostream,
        optional,
    };
    // file.stream.channel[:ofile.ostream]
    assert_eq!(
        parse_map_channel_spec("0.1.0:1.0"),
        Ok(map(0, 1, 0, 1, 0, false))
    );
    assert_eq!(
        parse_map_channel_spec("2.0.5"),
        Ok(map(2, 0, 5, -1, -1, false))
    );
    // The input part here is a stream index, not an audio ordinal: 7 is any
    // stream index, validated against the input later.
    assert_eq!(
        parse_map_channel_spec("0.7.1:0.2"),
        Ok(map(0, 7, 1, 0, 2, false))
    );
    // Muted-channel form: -1 or -1:ofile.ostream
    assert_eq!(
        parse_map_channel_spec("-1"),
        Ok(map(-1, -1, -1, -1, -1, false))
    );
    assert_eq!(
        parse_map_channel_spec("-1:0.1"),
        Ok(map(-1, -1, -1, 0, 1, false))
    );
    // A trailing '?' marks the mapping optional.
    assert_eq!(
        parse_map_channel_spec("0.0.1?"),
        Ok(map(0, 0, 1, -1, -1, true))
    );
    assert!(parse_map_channel_spec("0.0.1:0.0?").unwrap().optional);

    for bad in [
        "",
        "?",
        "0",
        "0.0",
        "0.0.0.0",
        "a.b.c",
        "0.0.0:1",
        "0.0.0:1.2.3",
        "0.0.0:",
        "-1:0",
        "0..0",
    ] {
        assert!(
            parse_map_channel_spec(bad).is_err(),
            "expected a parse error for {bad:?}"
        );
    }
}

#[test]
fn map_channel_options_are_collected_in_order() {
    let opts = ok(&[
        "-i",
        "in.wav",
        "-map_channel",
        "0.0.1",
        // The muted form's value starts with '-', exactly like FFmpeg.
        "-map_channel",
        "-1",
        "-map_channel",
        "0.0.0:0.1",
        "out.wav",
    ]);
    assert_eq!(opts.map_channels.len(), 3);
    assert_eq!(opts.map_channels[0].channel, 1);
    assert!(opts.map_channels[1].is_mute());
    assert_eq!(opts.map_channels[2].ostream, 1);
    assert!(
        opts.scoped_options
            .iter()
            .any(|o| o.key == "-map_channel" && o.scope == OptionScope::Output)
    );
}

#[test]
fn map_channel_groups_split_and_merge_audio_streams() {
    let untargeted = |channel| AudioChannelMap {
        file: 0,
        stream: 0,
        channel,
        ofile: -1,
        ostream: -1,
        optional: false,
    };
    let targeted = |channel, ostream| AudioChannelMap {
        file: 0,
        stream: 0,
        channel,
        ofile: 0,
        ostream,
        optional: false,
    };
    let mute = AudioChannelMap {
        file: -1,
        stream: -1,
        channel: -1,
        ofile: -1,
        ostream: -1,
        optional: false,
    };

    // Untargeted entries all land in the single default stream, in order
    // (FFmpeg's channel swap example).
    assert_eq!(
        audio_channel_groups(&[untargeted(1), untargeted(0)], 0, 0).unwrap(),
        vec![vec![1, 0]]
    );
    // Explicit output stream indices create one stream each.
    assert_eq!(
        audio_channel_groups(&[targeted(0, 0), targeted(1, 1)], 0, 0).unwrap(),
        vec![vec![0], vec![1]]
    );
    // A gap in the indices still yields every stream below it; stream 0
    // passes through unmapped.
    assert_eq!(
        audio_channel_groups(&[targeted(1, 2)], 0, 0).unwrap(),
        vec![vec![], vec![], vec![1]]
    );
    // Muted entries mix with regular ones in option order.
    assert_eq!(
        audio_channel_groups(&[mute, untargeted(0)], 0, 0).unwrap(),
        vec![vec![-1, 0]]
    );
    // Entries of another file or stream do not apply.
    assert_eq!(
        audio_channel_groups(&[targeted(0, 0)], 1, 0).unwrap(),
        vec![Vec::<i32>::new()]
    );
    assert_eq!(
        audio_channel_groups(&[untargeted(0)], 0, 1).unwrap(),
        vec![Vec::<i32>::new()]
    );
}

/// Audio frame with explicit planes, for the channel-map tests.
fn audio_frame(
    format: SampleFormat,
    layout: ChannelLayout,
    nb_samples: u32,
    planes: &[&[u8]],
) -> Frame {
    let mut frame = Frame::new_audio(nb_samples, format, 8000, layout);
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

fn s16_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_ne_bytes()).collect()
}

/// The i16 samples of one plane of a frame built by the helpers above.
fn plane_i16(frame: &Frame, plane: usize) -> Vec<i16> {
    let audio = frame.audio().unwrap();
    let plane = &audio.planes[plane];
    let data = &plane.buffer.data()[plane.offset..plane.offset + plane.linesize];
    data.chunks_exact(2)
        .map(|b| i16::from_ne_bytes([b[0], b[1]]))
        .collect()
}

#[test]
fn map_audio_channels_extracts_reorders_and_mutes() {
    // Packed stereo: L R L R L R.
    let interleaved = s16_bytes(&[1, 2, 3, 4, 5, 6]);
    let frame = audio_frame(
        SampleFormat::S16,
        ChannelLayout::stereo(),
        3,
        &[interleaved.as_slice()],
    );

    let mono = map_audio_channels(&frame, &[1]).unwrap();
    // ChannelLayout has no PartialEq: compare the standard name instead.
    assert_eq!(
        mono.audio().unwrap().channel_layout.standard_name(),
        Some("mono")
    );
    assert_eq!(plane_i16(&mono, 0), vec![2, 4, 6]);
    assert_eq!(mono.audio().unwrap().nb_samples, 3);

    let swapped = map_audio_channels(&frame, &[1, 0]).unwrap();
    assert_eq!(plane_i16(&swapped, 0), vec![2, 1, 4, 3, 6, 5]);
    assert_eq!(
        swapped.audio().unwrap().channel_layout.standard_name(),
        Some("stereo")
    );

    let muted = map_audio_channels(&frame, &[-1]).unwrap();
    assert_eq!(plane_i16(&muted, 0), vec![0, 0, 0]);

    assert!(
        map_audio_channels(&frame, &[2]).is_err(),
        "channel out of range"
    );
    assert!(
        map_audio_channels(&frame, &[-2]).is_err(),
        "negative channel"
    );

    // Planar stereo: one plane per channel.
    let left = s16_bytes(&[1, 3, 5]);
    let right = s16_bytes(&[2, 4, 6]);
    let planar = audio_frame(
        SampleFormat::S16p,
        ChannelLayout::stereo(),
        3,
        &[left.as_slice(), right.as_slice()],
    );
    let mono = map_audio_channels(&planar, &[1]).unwrap();
    assert_eq!(mono.audio().unwrap().planes.len(), 1);
    assert_eq!(plane_i16(&mono, 0), vec![2, 4, 6]);

    let swapped = map_audio_channels(&planar, &[1, 0]).unwrap();
    assert_eq!(plane_i16(&swapped, 0), vec![2, 4, 6]);
    assert_eq!(plane_i16(&swapped, 1), vec![1, 3, 5]);

    let muted = map_audio_channels(&planar, &[-1, 0]).unwrap();
    assert_eq!(plane_i16(&muted, 0), vec![0, 0, 0]);
    assert_eq!(plane_i16(&muted, 1), vec![1, 3, 5]);
}

#[test]
fn multiple_inputs_are_parsed() {
    let opts = ok(&[
        "-i", "a.mp4", "-ss", "1", "-i", "b.mp4", "-map", "1:v:0", "-c", "copy", "out.mkv",
    ]);
    assert_eq!(opts.inputs, vec!["a.mp4", "b.mp4"]);
    assert_eq!(opts.maps, vec![MapTarget::Video { file: 1, index: 0 }]);
    assert!(opts.copy_video && opts.copy_audio);

    // Options after the last `-i` are output options; earlier ones stay input
    // scoped (fftools/ffmpeg_opt.c).
    assert_eq!(opts.input_option("-ss"), Some("1"));
    assert!(
        opts.scoped_options
            .iter()
            .any(|o| o.key == "-ss" && o.scope == OptionScope::Input(1))
    );
    assert!(
        opts.scoped_options
            .iter()
            .any(|o| o.key == "-map" && o.scope == OptionScope::Output)
    );
}

#[test]
fn filter_complex_graphs_are_parsed() {
    // Input labels, filters and output labels on one chain.
    let graph = parse_filter_complex("[0:v]hflip[v]").unwrap();
    assert_eq!(
        graph,
        FilterComplexGraph {
            chains: vec![FilterChain {
                inputs: vec!["0:v".into()],
                filters: vec![FilterSpec {
                    name: "hflip".into(),
                    args: Vec::new(),
                }],
                outputs: vec!["v".into()],
            }],
        }
    );
    assert_eq!(graph.output_labels(), vec!["v"]);

    // Several chains separated by `;`, filters with named options.
    let graph = parse_filter_complex("[0:a]anull,acopy[a];[0:v]crop=320:240").unwrap();
    assert_eq!(graph.chains.len(), 2);
    assert_eq!(graph.chains[0].inputs, vec!["0:a"]);
    assert_eq!(
        graph.chains[0].filters,
        vec![
            FilterSpec {
                name: "anull".into(),
                args: Vec::new(),
            },
            FilterSpec {
                name: "acopy".into(),
                args: Vec::new(),
            },
        ]
    );
    assert_eq!(graph.chains[0].outputs, vec!["a"]);
    assert_eq!(graph.chains[1].inputs, vec!["0:v"]);
    assert_eq!(graph.chains[1].outputs, Vec::<String>::new());
    assert_eq!(
        graph.chains[1].filters,
        vec![FilterSpec {
            name: "crop".into(),
            args: vec![("w".into(), "320".into()), ("h".into(), "240".into())],
        }]
    );
    assert_eq!(graph.output_labels(), vec!["a"]);

    // A chain may end with several output labels.
    let graph = parse_filter_complex("null[o1][o2]").unwrap();
    assert_eq!(graph.chains[0].filters.len(), 1);
    assert_eq!(graph.chains[0].outputs, vec!["o1", "o2"]);
    assert_eq!(graph.output_labels(), vec!["o1", "o2"]);

    for bad in [
        "",
        ";;",
        "[a",
        "hflip,",
        "[a]null[",
        "[]x",
        "hflip[v]garbage",
    ] {
        assert!(
            parse_filter_complex(bad).is_err(),
            "accepted bad filter graph {bad:?}"
        );
    }
}

#[test]
fn filter_complex_is_wired_into_cli_options() {
    let opts = ok(&[
        "-i",
        "in.mp4",
        "-filter_complex",
        "[0:v]hflip[v];[0:a]anull[a]",
        "-map",
        "[v]",
        "out.mp4",
    ]);
    let graph = opts.filter_complex.as_ref().unwrap();
    assert_eq!(graph.output_labels(), vec!["v", "a"]);
    assert_eq!(opts.maps, vec![MapTarget::Label("v".into())]);

    // `-lavfi` is an alias of `-filter_complex`.
    let opts = ok(&["-i", "in.mp4", "-lavfi", "anull", "out.wav"]);
    assert_eq!(opts.filter_complex.as_ref().unwrap().chains.len(), 1);
    assert!(err(&["-i", "in.mp4", "-filter_complex", "[0", "out.mp4"]).contains("filter graph"));
}

/// Input stream tables for `resolve_filter_complex`: one entry per input
/// file, each `(stream index, media type)`.
fn input_infos(files: &[&[(usize, MediaType)]]) -> Vec<Vec<InputStreamInfo>> {
    files
        .iter()
        .map(|streams| {
            streams
                .iter()
                .map(|&(index, media_type)| InputStreamInfo { index, media_type })
                .collect()
        })
        .collect()
}

#[test]
fn complex_graph_binds_labelled_input_and_output() {
    // `-filter_complex '[0:v]hflip[v]' -map '[v]'`: the graph source is input
    // 0's video stream and the encoder consumes the `[v]` output.
    let graph = parse_filter_complex("[0:v]hflip[v]").unwrap();
    let plan = resolve_filter_complex(
        &graph,
        &[MapTarget::Label("v".into())],
        &input_infos(&[&[(0, MediaType::Video)]]),
    )
    .unwrap();
    assert_eq!(plan.source_file, 0);
    assert_eq!(plan.source_stream, 0);
    assert_eq!(plan.media_type, MediaType::Video);
    assert_eq!(
        plan.filters,
        vec![FilterSpec {
            name: "hflip".into(),
            args: Vec::new(),
        }]
    );
    assert_eq!(plan.output_label.as_deref(), Some("v"));

    // `[0:v]` picks the first video stream, not raw stream 0.
    let plan = resolve_filter_complex(
        &graph,
        &[MapTarget::Label("v".into())],
        &input_infos(&[&[(0, MediaType::Audio), (1, MediaType::Video)]]),
    )
    .unwrap();
    assert_eq!(plan.source_stream, 1);

    // A second input file is addressed by its index.
    let graph = parse_filter_complex("[1:a]anull[out]").unwrap();
    let plan = resolve_filter_complex(
        &graph,
        &[MapTarget::Label("out".into())],
        &input_infos(&[
            &[(0, MediaType::Video)],
            &[(0, MediaType::Audio), (1, MediaType::Audio)],
        ]),
    )
    .unwrap();
    assert_eq!(plan.source_file, 1);
    assert_eq!(plan.source_stream, 0);
    assert_eq!(plan.media_type, MediaType::Audio);
}

#[test]
fn complex_graph_defaults_to_last_unlabeled_output() {
    // No labels at all: the first video stream feeds the chain and the last
    // unlabeled output is the one the encoder consumes.
    let graph = parse_filter_complex("format=rgb24,format=yuv420p").unwrap();
    let plan =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(3, MediaType::Video)]])).unwrap();
    assert_eq!(plan.source_file, 0);
    assert_eq!(plan.source_stream, 3);
    assert_eq!(plan.output_label, None);
    assert_eq!(
        plan.filters
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        vec!["format", "format"]
    );

    // An unlabeled input binds to the first stream of the pad's type, across
    // files.
    let plan = resolve_filter_complex(
        &graph,
        &[],
        &input_infos(&[&[(0, MediaType::Audio)], &[(0, MediaType::Video)]]),
    )
    .unwrap();
    assert_eq!(plan.source_file, 1);

    // With several unlabeled outputs the last one wins.
    let graph = parse_filter_complex("[0:v]hflip;[0:v]vflip").unwrap();
    let plan =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(0, MediaType::Video)]])).unwrap();
    assert_eq!(plan.filters.last().unwrap().name, "vflip");

    // A labelled output is never used implicitly (FFmpeg leaves it
    // unconnected and errors).
    let graph = parse_filter_complex("[0:v]hflip[v]").unwrap();
    let err =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(0, MediaType::Video)]])).unwrap_err();
    assert!(err.to_string().contains("No unlabeled output"), "{err}");
}

#[test]
fn complex_graph_follows_labels_across_chains() {
    let graph = parse_filter_complex("[0:v]hflip[a];[a]vflip[b]").unwrap();
    let plan = resolve_filter_complex(
        &graph,
        &[MapTarget::Label("b".into())],
        &input_infos(&[&[(0, MediaType::Video)]]),
    )
    .unwrap();
    assert_eq!(
        plan.filters
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        vec!["hflip", "vflip"]
    );
    assert_eq!(plan.output_label.as_deref(), Some("b"));
}

#[test]
fn complex_graph_rejects_unknown_labels_and_pad_mismatches() {
    let graph = parse_filter_complex("[0:v]hflip[v]").unwrap();
    let err = resolve_filter_complex(
        &graph,
        &[MapTarget::Label("nope".into())],
        &input_infos(&[&[(0, MediaType::Video)]]),
    )
    .unwrap_err();
    assert!(err.to_string().contains("does not exist"), "{err}");

    // Video link into an audio filter: the pads do not match.
    let graph = parse_filter_complex("[0:v]anull").unwrap();
    let err =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(0, MediaType::Video)]])).unwrap_err();
    assert!(err.to_string().contains("Mismatched pads"), "{err}");

    // Unknown input file index.
    let graph = parse_filter_complex("[3:v]hflip").unwrap();
    let err =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(0, MediaType::Video)]])).unwrap_err();
    assert!(err.to_string().contains("Invalid file index 3"), "{err}");

    // No stream of the requested type.
    let graph = parse_filter_complex("[0:a]anull").unwrap();
    let err =
        resolve_filter_complex(&graph, &[], &input_infos(&[&[(0, MediaType::Video)]])).unwrap_err();
    assert!(err.to_string().contains("matches no streams"), "{err}");
}

#[test]
fn stream_labels_parse_like_ffmpeg() {
    assert_eq!(parse_stream_label("0:v"), Ok((0, MediaType::Video, 0)));
    assert_eq!(parse_stream_label("2:a:3"), Ok((2, MediaType::Audio, 3)));
    for bad in ["", "v", "0", "0:x", "a:v", "0:v:1:2"] {
        assert!(parse_stream_label(bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn threads_option_sets_typed_thread_count() {
    let opts = ok(&["-i", "in.mp4", "-threads", "4", "out.mp4"]);
    assert_eq!(opts.thread_count, Some(4));
    let opts = ok(&["-i", "in.mp4", "-threads", "auto", "out.mp4"]);
    assert_eq!(opts.thread_count, Some(0));
    let opts = ok(&["-i", "in.mp4", "out.mp4"]);
    assert_eq!(opts.thread_count, None);
    let msg = err(&["-i", "in.mp4", "-threads", "many", "out.mp4"]);
    assert!(msg.contains("threads"), "{msg}");
}

#[test]
fn time_values_are_parsed_like_ffmpeg() {
    assert_eq!(parse_time("12"), Ok(12_000_000));
    assert_eq!(parse_time("12.5"), Ok(12_500_000));
    assert_eq!(parse_time("00:01:02.5"), Ok(62_500_000));
    assert_eq!(parse_time("1:30"), Ok(90_000_000));
    assert_eq!(parse_time("500ms"), Ok(500_000));
    assert_eq!(parse_time("2m"), Ok(120_000_000));
    assert_eq!(parse_time("1h"), Ok(3_600_000_000));
    assert_eq!(parse_time("-1.5"), Ok(-1_500_000));
    for bad in ["abc", "", "1:2:3:4", "1x", "1.2.3s"] {
        assert!(parse_time(bad).is_err(), "accepted bad time {bad:?}");
    }
}

#[test]
fn frame_rate_values_are_parsed() {
    assert_eq!(parse_frame_rate("30").unwrap().to_string(), "30/1");
    assert_eq!(
        parse_frame_rate("30000/1001").unwrap().to_string(),
        "30000/1001"
    );
    let fps = parse_frame_rate("29.97").unwrap();
    assert!(fps.to_f64() > 29.96 && fps.to_f64() < 29.98);
    for bad in ["0", "-1", "abc", "1/0"] {
        assert!(parse_frame_rate(bad).is_err(), "accepted bad rate {bad:?}");
    }
    let opts = ok(&["-i", "in.mp4", "-r", "30000/1001", "out.mp4"]);
    assert_eq!(opts.frame_rate.as_deref(), Some("30000/1001"));
    assert!(err(&["-i", "in.mp4", "-r", "abc", "out.mp4"]).contains("-r"));
}

#[test]
fn subfps_option_is_parsed() {
    let opts = ok(&["-subfps", "25", "-i", "in.sub", "out.srt"]);
    assert_eq!(opts.subfps.as_deref(), Some("25"));
    assert_eq!(opts.inputs, vec!["in.sub"]);
    assert!(err(&["-subfps", "abc", "-i", "in.sub", "out.srt"]).contains("-subfps"));
    // Unset by default.
    assert_eq!(ok(&["-i", "in.sub", "out.srt"]).subfps, None);
}

#[test]
fn video_filter_chains_are_parsed_into_named_options() {
    assert_eq!(
        parse_filter_chain("hflip,vflip", true).unwrap(),
        vec![
            FilterSpec {
                name: "hflip".into(),
                args: Vec::new()
            },
            FilterSpec {
                name: "vflip".into(),
                args: Vec::new()
            },
        ]
    );
    assert_eq!(
        parse_filter_chain("crop=320:240:10:10", true).unwrap(),
        vec![FilterSpec {
            name: "crop".into(),
            args: vec![
                ("w".into(), "320".into()),
                ("h".into(), "240".into()),
                ("x".into(), "10".into()),
                ("y".into(), "10".into()),
            ],
        }]
    );
    assert_eq!(
        parse_filter_chain("transpose=dir=1", true).unwrap(),
        vec![FilterSpec {
            name: "transpose".into(),
            args: vec![("dir".into(), "1".into())],
        }]
    );
    assert_eq!(
        parse_filter_chain("pad=640:480:0:0:black", true).unwrap(),
        vec![FilterSpec {
            name: "pad".into(),
            args: vec![
                ("w".into(), "640".into()),
                ("h".into(), "480".into()),
                ("x".into(), "0".into()),
                ("y".into(), "0".into()),
                ("color".into(), "black".into()),
            ],
        }]
    );
    assert_eq!(
        parse_filter_chain("fps=30", true).unwrap(),
        vec![FilterSpec {
            name: "fps".into(),
            args: vec![("fps".into(), "30".into())],
        }]
    );
    assert_eq!(
        parse_filter_chain("crop=w=100:h=80", true).unwrap(),
        vec![FilterSpec {
            name: "crop".into(),
            args: vec![("w".into(), "100".into()), ("h".into(), "80".into())],
        }]
    );
    assert_eq!(
        parse_filter_chain("hue=h=90:s=1.5", true).unwrap(),
        vec![FilterSpec {
            name: "hue".into(),
            args: vec![("h".into(), "90".into()), ("s".into(), "1.5".into())],
        }]
    );
    assert_eq!(
        parse_filter_chain("eq=contrast=2:brightness=0.3", true).unwrap(),
        vec![FilterSpec {
            name: "eq".into(),
            args: vec![
                ("contrast".into(), "2".into()),
                ("brightness".into(), "0.3".into()),
            ],
        }]
    );
    assert_eq!(parse_filter_chain("anull,copy", false).unwrap().len(), 2);
}

#[test]
fn setpts_and_asetpts_chains_are_parsed() {
    assert_eq!(
        parse_filter_chain("setpts=PTS*2", true).unwrap(),
        vec![FilterSpec {
            name: "setpts".into(),
            args: vec![("expr".into(), "PTS*2".into())],
        }]
    );
    assert_eq!(
        parse_filter_chain("setpts=expr=PTS-STARTPTS:strip_fps=1", true).unwrap(),
        vec![FilterSpec {
            name: "setpts".into(),
            args: vec![
                ("expr".into(), "PTS-STARTPTS".into()),
                ("strip_fps".into(), "1".into()),
            ],
        }]
    );
    assert_eq!(
        parse_filter_chain("asetpts=PTS*2", false).unwrap(),
        vec![FilterSpec {
            name: "asetpts".into(),
            args: vec![("expr".into(), "PTS*2".into())],
        }]
    );
    // setpts is a video filter and asetpts an audio filter.
    assert!(parse_filter_chain("setpts=PTS", false).is_err());
    assert!(parse_filter_chain("asetpts=PTS", true).is_err());
    // Unknown option names are rejected like av_opt_set().
    assert!(parse_filter_chain("setpts=bogus=1", true).is_err());
}

#[test]
fn unsupported_filter_chains_fail_clearly() {
    for (chain, video) in [
        ("bogus", true),
        ("crop=1:2:3:4:5", true),
        ("transpose=dir=banana", true),
        ("fps=abc", true),
        ("hflip=x", true),
        ("hue=z=1", true),
        ("crop=w=1:bogus=2", true),
        ("hflip", false),
        ("", true),
        ("hflip,,vflip", true),
    ] {
        let e = parse_filter_chain(chain, video).unwrap_err();
        assert!(!e.is_empty(), "empty error for {chain:?}");
    }
    let msg = err(&["-i", "in.mp4", "-vf", "bogus", "out.mp4"]);
    assert!(msg.contains("-vf"), "{msg}");
}

#[test]
fn quality_preset_threads_metadata_and_movflags_are_parsed() {
    let opts = ok(&[
        "-i",
        "in.mp4",
        "-q:v",
        "3",
        "-crf",
        "28",
        "-preset",
        "fast",
        "-threads",
        "4",
        "-metadata",
        "title=demo",
        "-movflags",
        "+faststart",
        "out.mp4",
    ]);
    let has = |key: &str, value: &str| {
        opts.codec_options
            .iter()
            .any(|(k, v)| k == key && v == value)
    };
    assert!(has("q:v", "3"));
    assert!(has("crf", "28"));
    assert!(has("preset", "fast"));
    assert!(has("threads", "4"));
    assert_eq!(
        opts.metadata,
        vec![MetadataOption {
            spec: MetadataSpec::Global,
            key: "title".to_string(),
            value: "demo".to_string(),
        }]
    );
    assert_eq!(opts.movflags, vec!["faststart"]);
    assert_eq!(
        opts.codec_options.iter().filter(|(k, _)| k == "qp").count(),
        2
    );
}

#[test]
fn metadata_and_chapter_mapping_specifiers_are_parsed() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-metadata",
        "title=global",
        "-metadata:g",
        "artist=second",
        "-metadata:s:a:0",
        "title=audio",
        "-metadata:c:1",
        "title=chapter",
        "-map_metadata",
        "1",
        "-map_metadata:g",
        "0",
        "-map_metadata:s:a:0",
        "1",
        "-map_chapters",
        "-1",
        "out.mkv",
    ]);
    assert_eq!(opts.metadata.len(), 4);
    assert_eq!(opts.metadata[0].spec, MetadataSpec::Global);
    assert_eq!(opts.metadata[1].spec, MetadataSpec::Global);
    assert_eq!(
        opts.metadata[2].spec,
        MetadataSpec::Stream(StreamSpec {
            media_type: Some(MediaType::Audio),
            index: Some(0),
        })
    );
    assert_eq!(opts.metadata[3].spec, MetadataSpec::Chapter(Some(1)));
    assert_eq!(opts.map_metadata.len(), 3);
    assert_eq!(
        opts.map_metadata[0],
        MetadataMap {
            out_spec: None,
            input: 1,
            in_spec: None,
        }
    );
    assert_eq!(
        opts.map_metadata[1],
        MetadataMap {
            out_spec: Some(MetadataSpec::Global),
            input: 0,
            in_spec: None,
        }
    );
    assert_eq!(
        opts.map_metadata[2],
        MetadataMap {
            out_spec: Some(MetadataSpec::Stream(StreamSpec {
                media_type: Some(MediaType::Audio),
                index: Some(0),
            })),
            input: 1,
            in_spec: None,
        }
    );
    assert_eq!(opts.map_chapters, Some(-1));
}

#[test]
fn map_metadata_accepts_an_input_side_specifier() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-map_metadata",
        "0:s:a:0",
        "-map_chapters",
        "0",
        "out.mkv",
    ]);
    assert_eq!(
        opts.map_metadata[0],
        MetadataMap {
            out_spec: None,
            input: 0,
            in_spec: Some(MetadataSpec::Stream(StreamSpec {
                media_type: Some(MediaType::Audio),
                index: Some(0),
            })),
        }
    );
    assert_eq!(opts.map_chapters, Some(0));
}

#[test]
fn invalid_metadata_and_chapter_specifiers_are_rejected() {
    for bad in [
        &["-i", "in.mp4", "-metadata:x", "title=t", "out.mkv"][..],
        &["-i", "in.mp4", "-metadata:s:q", "title=t", "out.mkv"][..],
        &["-i", "in.mp4", "-metadata:s:a:zero", "title=t", "out.mkv"][..],
        &["-i", "in.mp4", "-map_metadata:q", "0", "out.mkv"][..],
        &["-i", "in.mp4", "-map_metadata", "nope", "out.mkv"][..],
        &["-i", "in.mp4", "-map_metadata", "0:q", "out.mkv"][..],
        &["-i", "in.mp4", "-map_chapters", "nope", "out.mkv"][..],
    ] {
        let message = err(bad);
        assert!(!message.is_empty(), "empty error for {bad:?}");
    }
}

#[test]
fn map_metadata_is_parsed_with_ffmpeg_semantics() {
    let opts = ok(&[
        "-i",
        "a.mp4",
        "-i",
        "b.mp4",
        "-map_metadata",
        "1",
        "-map_metadata:g",
        "-1",
        "out.mp4",
    ]);
    assert_eq!(
        opts.map_metadata,
        vec![
            MetadataMap {
                out_spec: None,
                input: 1,
                in_spec: None,
            },
            MetadataMap {
                out_spec: Some(MetadataSpec::Global),
                input: -1,
                in_spec: None,
            },
        ]
    );

    // The input specifier may also sit in the value: infile:metadata_spec_in.
    let opts = ok(&["-i", "a.mp4", "-map_metadata", "0:g", "out.mp4"]);
    assert_eq!(opts.map_metadata[0].input, 0);
    assert_eq!(opts.map_metadata[0].in_spec, Some(MetadataSpec::Global));

    let msg = err(&["-i", "a.mp4", "-map_metadata", "x", "out.mp4"]);
    assert!(msg.contains("-map_metadata"), "{msg}");
}

#[test]
fn miscellaneous_flags_are_parsed() {
    let opts = ok(&[
        "-i",
        "in.mp4",
        "-vn",
        "-an",
        "-sn",
        "-shortest",
        "-frames:v",
        "25",
        "-v",
        "info",
        "out.mkv",
    ]);
    assert!(opts.video_disabled);
    assert!(opts.audio_disabled);
    assert!(opts.subtitle_disabled);
    assert!(opts.shortest);
    assert_eq!(opts.frames_video, Some(25));
    assert_eq!(opts.loglevel, "info");
}

#[test]
fn rawvideo_input_options_are_input_scoped() {
    let opts = ok(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "64x48",
        "-framerate",
        "30",
        "-i",
        "in.yuv",
        "-c:v",
        "h264",
        "-b:v",
        "100k",
        "-y",
        "out.h264",
    ]);
    assert_eq!(opts.input_format.as_deref(), Some("rawvideo"));
    assert_eq!(opts.input_pixel_format.as_deref(), Some("yuv420p"));
    assert_eq!(opts.input_video_size, Some((64, 48)));
    assert_eq!(opts.frame_rate.as_deref(), Some("30"));
    assert_eq!(opts.video_codec.as_deref(), Some("h264"));
    assert_eq!(opts.bitrate_video, Some(100_000));
    assert_eq!(opts.output.as_deref(), Some("out.h264"));
    assert!(
        opts.scoped_options
            .iter()
            .any(|o| { o.key == "-f" && o.scope == OptionScope::Input(0) })
    );

    // -s after the last input is the output (encoder) frame size.
    let opts = ok(&["-i", "in.h264", "-s", "176x144", "out.mkv"]);
    assert_eq!(opts.output_video_size, Some((176, 144)));
    assert_eq!(opts.input_video_size, None);
    // -video_size stays the input-only alias.
    let opts = ok(&["-video_size", "64x48", "-i", "in.yuv", "out.h264"]);
    assert_eq!(opts.input_video_size, Some((64, 48)));
    assert_eq!(opts.output_video_size, None);
    // An output -f still names the output format.
    let opts = ok(&["-i", "in.mp4", "-f", "matroska", "out.mkv"]);
    assert_eq!(opts.format.as_deref(), Some("matroska"));
    assert_eq!(opts.input_format, None);
    // Bad sizes are parse errors, like bad frame rates.
    let msg = err(&["-s", "64", "-i", "in.yuv", "out.h264"]);
    assert!(msg.contains("video size"), "{msg}");
    let msg = err(&["-video_size", "0x48", "-i", "in.yuv", "out.h264"]);
    assert!(msg.contains("video size"), "{msg}");
}

/// `-f` is per input file: each `-i` gets the `-f` that precedes it, and the
/// last `-f` after every input is the output format.
#[test]
fn input_format_is_scoped_per_input() {
    let opts = ok(&[
        "-f", "wav", "-i", "a.bin", "-f", "mp3", "-i", "b.bin", "-f", "srt", "out.srt",
    ]);
    assert_eq!(opts.input_format_for(0), Some("wav"));
    assert_eq!(opts.input_format_for(1), Some("mp3"));
    assert_eq!(opts.input_format_for(2), None);
    assert_eq!(opts.format.as_deref(), Some("srt"));
    // The flat field keeps the last input-side value (rawvideo dispatch).
    assert_eq!(opts.input_format.as_deref(), Some("mp3"));

    // `-format` is the long alias and is scoped the same way.
    let opts = ok(&["-format", "wav", "-i", "a.bin", "out.wav"]);
    assert_eq!(opts.input_format_for(0), Some("wav"));
    assert_eq!(opts.format, None);
}

/// End-to-end raw YUV -> H.264 through the CLI binary: `-f rawvideo`
/// with `-s`/`-pix_fmt`/`-framerate` before `-i`, then `-c:v h264 -b:v`.
#[test]
fn rawvideo_to_h264_end_to_end() {
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_h264::decoder::H264Decoder;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::Packet;
    use std::process::Command;

    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-raw-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let output = dir.join("out.h264");
    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "32x32",
            "-framerate",
            "25",
            "-i",
        ])
        .arg(&input)
        .args(["-c:v", "h264", "-b:v", "40k", "-y"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Achieved video bitrate"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The output is Annex B H.264: SPS, PPS, IDR first, then P slices.
    let data = std::fs::read(&output).unwrap();
    let nalus = oxmpeg_codec_h264::nal::split_annex_b(&data);
    let types: Vec<_> = nalus.iter().map(|n| n.nal_type).collect();
    use oxmpeg_codec_h264::nal::NalUnitType;
    assert_eq!(types[0], NalUnitType::Sps);
    assert_eq!(types[1], NalUnitType::Pps);
    assert_eq!(types[2], NalUnitType::Idr);
    assert_eq!(
        types.iter().filter(|t| **t == NalUnitType::Slice).count(),
        FRAMES as usize - 1
    );

    // And it decodes back to the requested number of pictures.
    let mut dec = H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();
    let mut pkt = Packet::from_slice(&data);
    pkt.pts = 0;
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut decoded = 0;
    while dec.receive_frame().is_ok() {
        decoded += 1;
    }
    assert_eq!(decoded, FRAMES);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Raw Annex B NAL payloads (start code excluded, emulation prevention bytes
/// kept), matching what a bitstream filter sees as `H2645NAL.raw_data`.
fn raw_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut pos = 0;
    while let Some(rel) = data[pos..].windows(3).position(|w| w == [0, 0, 1]) {
        let start = pos + rel + 3;
        let end = data[start..]
            .windows(3)
            .position(|w| w == [0, 0, 1])
            .map(|e| start + e)
            .unwrap_or(data.len());
        if start < end {
            nals.push(&data[start..end]);
        }
        pos = end;
    }
    nals
}

/// End-to-end `-bsf:v extract_extradata=remove=1` through the CLI binary:
/// encode raw YUV to Annex B H.264, remux to Matroska with the filter, and
/// check that SPS/PPS disappear from the muxed packets while a control run
/// without the filter keeps them.
#[test]
fn extract_extradata_bsf_removes_parameter_sets_end_to_end() {
    use std::process::Command;

    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-bsf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let encoded = dir.join("encoded.h264");
    let filtered = dir.join("filtered.mkv");
    let control = dir.join("control.mkv");

    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let bin = env!("CARGO_BIN_EXE_oxmpeg-cli");
    let encode = Command::new(bin)
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "32x32",
            "-framerate",
            "25",
            "-i",
        ])
        .arg(&input)
        .args(["-c:v", "h264", "-b:v", "40k", "-y"])
        .arg(&encoded)
        .output()
        .unwrap();
    assert!(
        encode.status.success(),
        "encode failed: {}",
        String::from_utf8_lossy(&encode.stderr)
    );

    let encoded_data = std::fs::read(&encoded).unwrap();
    let nals = raw_annex_b_nals(&encoded_data);
    let sps = nals
        .iter()
        .find(|nal| nal[0] & 0x1f == 7)
        .expect("encoded stream has an SPS");
    let pps = nals
        .iter()
        .find(|nal| nal[0] & 0x1f == 8)
        .expect("encoded stream has a PPS");
    let sps_prefix = &sps[..sps.len().min(16)];
    let pps_prefix = &pps[..pps.len().min(8)];
    let vcl = nals
        .iter()
        .find(|nal| matches!(nal[0] & 0x1f, 1 | 5))
        .expect("encoded stream has a slice");
    let vcl_prefix = &vcl[..vcl.len().min(8)];

    let remux = |bsf: &[&str], output: &std::path::Path| -> Vec<u8> {
        let out = Command::new(bin)
            .arg("-i")
            .arg(&encoded)
            .args(bsf)
            .args(["-c", "copy", "-f", "matroska", "-y"])
            .arg(output)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "remux failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        std::fs::read(output).unwrap()
    };
    let with_bsf = remux(&["-bsf:v", "extract_extradata=remove=1"], &filtered);
    let without_bsf = remux(&[], &control);

    let contains = |data: &[u8], needle: &[u8]| data.windows(needle.len()).any(|w| w == needle);
    assert!(
        contains(&without_bsf, sps_prefix),
        "control run should keep the SPS"
    );
    assert!(
        contains(&without_bsf, pps_prefix),
        "control run should keep the PPS"
    );
    assert!(
        !contains(&with_bsf, sps_prefix),
        "extract_extradata=remove=1 should strip the SPS"
    );
    assert!(
        !contains(&with_bsf, pps_prefix),
        "extract_extradata=remove=1 should strip the PPS"
    );
    // Slice data survives: the muxed stream still carries the encoded slices.
    assert!(
        contains(&with_bsf, vcl_prefix),
        "extract_extradata=remove=1 should keep slice data"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end raw YUV -> HEVC through the CLI binary with a bitrate target
/// and VBV limits: rate control must produce an Annex B stream the HEVC
/// decoder reads back to the requested number of pictures.
#[test]
fn rawvideo_to_hevc_rate_controlled_end_to_end() {
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_hevc::HevcDecoder;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::Packet;
    use std::process::Command;

    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-hevc-raw-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let output = dir.join("out.hevc");
    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "32x32",
            "-framerate",
            "25",
            "-i",
        ])
        .arg(&input)
        .args([
            "-c:v", "hevc", "-b:v", "40k", "-maxrate", "40k", "-bufsize", "8000", "-f", "hevc",
            "-y",
        ])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Achieved video bitrate"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The output is Annex B HEVC: VPS, SPS, PPS, IDR first, then TRAIL_R.
    let data = std::fs::read(&output).unwrap();
    let types: Vec<_> = oxmpeg_codec_hevc_ps::annex_b_split(&data)
        .into_iter()
        .map(|nal| {
            oxmpeg_codec_hevc_ps::parse_nal_header(nal)
                .unwrap()
                .0
                .nal_unit_type
        })
        .collect();
    use oxmpeg_codec_hevc_ps::NalUnitType;
    assert_eq!(types[0], NalUnitType::Vps);
    assert_eq!(types[1], NalUnitType::Sps);
    assert_eq!(types[2], NalUnitType::Pps);
    assert_eq!(types[3], NalUnitType::IdrWRadl);
    assert_eq!(
        types.iter().filter(|t| **t == NalUnitType::TrailR).count(),
        FRAMES as usize - 1
    );

    // And it decodes back to the requested number of pictures.
    let mut dec = HevcDecoder::new(CodecParameters::new(CodecId::Hevc, MediaType::Video)).unwrap();
    let mut pkt = Packet::from_slice(&data);
    pkt.pts = 0;
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut decoded = 0;
    while dec.receive_frame().is_ok() {
        decoded += 1;
    }
    assert_eq!(decoded, FRAMES);
    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end `-f rawvideo` output: encoding raw YUV to Annex B H.264 and
/// then re-muxing it through the rawvideo muxer with `-c:v copy` writes the
/// packet payloads back byte for byte.
#[test]
fn rawvideo_output_copy_end_to_end() {
    use std::process::Command;

    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-raw-mux-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let encoded = dir.join("out.h264");
    let remuxed = dir.join("remuxed.yuv");
    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "32x32",
            "-framerate",
            "25",
            "-i",
        ])
        .arg(&input)
        .args(["-c:v", "h264", "-b:v", "40k", "-y"])
        .arg(&encoded)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The demuxer yields Annex B access units, the muxer writes them raw.
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .arg("-i")
        .arg(&encoded)
        .args(["-c:v", "copy", "-f", "rawvideo", "-y"])
        .arg(&remuxed)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read(&remuxed).unwrap(),
        std::fs::read(&encoded).unwrap(),
        "rawvideo muxer must write packet payloads verbatim"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rawvideo from stdin (`-i -`): the registered demuxer reads through the
/// pipe protocol (no probing, no seeking), producing the same Annex B
/// stream as the identical file input.
#[test]
fn rawvideo_from_stdin_matches_file_input() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-raw-stdin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let from_file = dir.join("from_file.h264");
    let from_stdin = dir.join("from_stdin.h264");
    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "32x32",
        "-framerate",
        "25",
        "-i",
    ];
    let tail = ["-c:v", "h264", "-b:v", "40k", "-y"];

    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .arg(&input)
        .args(tail)
        .arg(&from_file)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI (file) failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mut child = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .arg("-")
        .args(tail)
        .arg(&from_stdin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&raw).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "CLI (stdin) failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdin_bytes = std::fs::read(&from_stdin).unwrap();
    assert!(!stdin_bytes.is_empty(), "stdin encode produced no output");
    assert_eq!(
        stdin_bytes,
        std::fs::read(&from_file).unwrap(),
        "rawvideo from stdin must match the file-input encode byte for byte"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parse_errors_are_reported_instead_of_exiting() {
    let missing_i = err(&["-i"]);
    assert!(missing_i.contains("-i"), "{missing_i}");
    let unknown = err(&["-i", "in.mp4", "-totallyunknown", "out.mkv", "-bogusflag"]);
    assert!(unknown.contains("Unrecognized option"), "{unknown}");
    let metadata = err(&["-i", "in.mp4", "-metadata", "novalue", "out.mkv"]);
    assert!(metadata.contains("key=value"), "{metadata}");
    let frames = err(&["-i", "in.mp4", "-frames:v", "many", "out.mkv"]);
    assert!(frames.contains("frame count"), "{frames}");
    let too_many = err(&["-i", "in.mp4", "out.mkv", "extra.mkv"]);
    assert!(too_many.contains("Unexpected argument"), "{too_many}");
    let threads = err(&["-i", "in.mp4", "-threads", "many", "out.mkv"]);
    assert!(threads.contains("threads"), "{threads}");
}

// ---------------------------------------------------------------------------
// Filter graph construction: config() and auto conversion in the CLI path
// ---------------------------------------------------------------------------

#[test]
fn ar_option_is_parsed_and_scoped() {
    let opts = ok(&["-i", "in.wav", "-ar", "8000", "out.wav"]);
    assert_eq!(opts.sample_rate, Some(8000));
    assert_eq!(opts.output_option("-ar"), Some("8000"));

    let e = err(&["-i", "in.wav", "-ar", "nope", "out.wav"]);
    assert!(e.contains("sample rate"), "{e}");
    let e = err(&["-i", "in.wav", "-ar", "0", "out.wav"]);
    assert!(e.contains("sample rate"), "{e}");

    // -sample_rate is FFmpeg's long alias.
    let opts = ok(&["-i", "in.wav", "-sample_rate", "16000", "out.wav"]);
    assert_eq!(opts.sample_rate, Some(16000));
}

#[test]
fn aresample_rate_reads_the_last_filter() {
    assert_eq!(
        aresample_rate(&parse_filter_chain("aresample=8000", false).unwrap()),
        Some(8000)
    );
    assert_eq!(
        aresample_rate(&parse_filter_chain("anull", false).unwrap()),
        None
    );
    assert_eq!(
        aresample_rate(&parse_filter_chain("aresample=8000,aresample=16000", false).unwrap()),
        Some(16000)
    );
}

/// 16x16 yuv420p frame with neutral chroma and allocated planes.
fn yuv420p_frame(width: u32, height: u32) -> Frame {
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    let chroma_w = width.div_ceil(2) as usize;
    let chroma_h = height.div_ceil(2) as usize;
    let video = frame.video_mut().unwrap();
    for (size, linesize) in [
        (width as usize * height as usize, width as usize),
        (chroma_w * chroma_h, chroma_w),
        (chroma_w * chroma_h, chroma_w),
    ] {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&vec![128u8; size]),
            offset: 0,
            linesize,
        });
    }
    frame
}

#[test]
fn build_graph_configures_negotiation_and_converts() {
    let specs = parse_filter_chain("format=rgb24", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry::default(),
    )
    .unwrap()
    .expect("graph");

    assert!(
        graph.nodes().iter().any(|node| node.filter_name == "scale"),
        "buffer(yuv420p) -> format(rgb24) must insert scale"
    );
    let out = graph.process(yuv420p_frame(16, 16)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].video().unwrap().format, PixelFormat::Rgb24);
}

#[test]
fn build_graph_round_trips_to_the_encoder_format() {
    // What build_pipeline appends for an H.264 encoder: the user chain asks
    // for rgb24 and a trailing scale pins the encoder format yuv420p.
    let specs = vec![
        FilterSpec {
            name: "format".into(),
            args: vec![("pix_fmts".into(), "rgb24".into())],
        },
        FilterSpec {
            name: "scale".into(),
            args: vec![("format".into(), "yuv420p".into())],
        },
    ];
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry::default(),
    )
    .unwrap()
    .expect("graph");

    let scales = graph
        .nodes()
        .iter()
        .filter(|node| node.filter_name == "scale")
        .count();
    assert_eq!(scales, 2, "yuv420p -> rgb24 -> yuv420p needs two scales");

    let out = graph.process(yuv420p_frame(16, 16)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].video().unwrap().format, PixelFormat::Yuv420p);
}

/// Stereo packed S16 frame with a deterministic ramp for the resampler.
fn s16_stereo_frame(pts: i64, nb_samples: u32, sample_rate: u32) -> Frame {
    let mut frame = Frame::new_audio(
        nb_samples,
        SampleFormat::S16,
        sample_rate,
        ChannelLayout::stereo(),
    );
    frame.pts = pts;
    let mut data = Vec::with_capacity(nb_samples as usize * 4);
    for i in 0..nb_samples as i32 {
        for channel in 0..2i32 {
            let value = ((i * 7 + channel * 1000) % 20000 - 10000) as i16;
            data.extend_from_slice(&value.to_ne_bytes());
        }
    }
    frame.audio_mut().unwrap().planes.push(FramePlane {
        buffer: Buffer::from_slice(&data),
        offset: 0,
        linesize: data.len(),
    });
    frame
}

#[test]
fn build_graph_resamples_audio_to_the_requested_rate() {
    let specs = parse_filter_chain("anull,aresample=8000", false).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 48000),
        Rational::new(1, 8000),
        false,
        FilterFormat::Sample(SampleFormat::S16),
        GraphGeometry::default(),
    )
    .unwrap()
    .expect("graph");

    let out = graph.process(s16_stereo_frame(4800, 2048, 48000)).unwrap();
    assert_eq!(out.len(), 1);
    let audio = out[0].audio().unwrap();
    assert_eq!(audio.sample_rate, 8000);
    // 2048 samples at 48 kHz is ~341 samples at 8 kHz.
    assert!(
        (audio.nb_samples as i64 - 341).abs() <= 8,
        "{} samples",
        audio.nb_samples
    );
    // 4800 samples at 48 kHz is 100 ms, i.e. 800 samples at 8 kHz.
    assert!(
        (out[0].pts - 800).abs() <= 1,
        "pts {} not rescaled",
        out[0].pts
    );
}

#[test]
fn build_graph_negotiates_geometry_to_the_sink_size() {
    // A 352x288 source feeding a 176x144 sink: the graph inserts a scaler.
    let specs = parse_filter_chain("format=yuv420p", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((176, 144)),
        },
    )
    .unwrap()
    .expect("graph");

    let scales = graph
        .nodes()
        .iter()
        .filter(|node| node.filter_name == "scale")
        .count();
    assert_eq!(scales, 1, "one auto scaler for the size change");

    let out = graph.process(yuv420p_frame(352, 288)).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (176, 144));
}

#[test]
fn build_graph_does_not_scale_matching_geometry() {
    let specs = parse_filter_chain("format=yuv420p", true).unwrap();
    let graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((352, 288)),
        },
    )
    .unwrap()
    .expect("graph");

    assert!(
        !graph.nodes().iter().any(|node| node.filter_name == "scale"),
        "matching geometry must not insert a scaler"
    );
}

#[test]
fn build_graph_propagates_crop_geometry() {
    // crop=176:144 already produces what the sink wants: no scaler.
    let specs = parse_filter_chain("crop=176:144", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((176, 144)),
        },
    )
    .unwrap()
    .expect("graph");
    assert!(
        !graph
            .nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "crop output already matches the sink size"
    );
    let out = graph.process(yuv420p_frame(352, 288)).unwrap();
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (176, 144));

    // With the encoder still at the source size the cropped frame must be
    // scaled back: the crop geometry propagates to the sink negotiation.
    let specs = parse_filter_chain("crop=176:144", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((352, 288)),
        },
    )
    .unwrap()
    .expect("graph");
    assert!(
        graph
            .nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "the cropped frame must be scaled back to the encoder size"
    );
    let out = graph.process(yuv420p_frame(352, 288)).unwrap();
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (352, 288));
}

#[test]
fn build_graph_propagates_pad_geometry() {
    // pad=400:320 already produces what the sink wants: no scaler.
    let specs = parse_filter_chain("pad=400:320", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((400, 320)),
        },
    )
    .unwrap()
    .expect("graph");
    assert!(
        !graph
            .nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "pad output already matches the sink size"
    );
    let out = graph.process(yuv420p_frame(352, 288)).unwrap();
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (400, 320));
    // The padded border is black; the input sits at the top-left corner.
    let plane = &video.planes[0];
    let data = plane.buffer.data();
    assert_eq!(data[plane.offset + 399], 16, "top row border is black");
    assert_eq!(data[plane.offset + 319 * plane.linesize], 16);
    assert_eq!(data[plane.offset], 128, "input pixel kept at the origin");

    // With the encoder still at the source size the padded frame must be
    // scaled back down.
    let specs = parse_filter_chain("pad=400:320", true).unwrap();
    let mut graph = build_graph(
        &specs,
        Rational::new(1, 25),
        Rational::new(1, 25),
        true,
        FilterFormat::Pixel(PixelFormat::Yuv420p),
        GraphGeometry {
            source: Some((352, 288)),
            sink: Some((352, 288)),
        },
    )
    .unwrap()
    .expect("graph");
    assert!(
        graph
            .nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "the padded frame must be scaled back to the encoder size"
    );
    let out = graph.process(yuv420p_frame(352, 288)).unwrap();
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (352, 288));
}

// ---------------------------------------------------------------------------
// End-to-end through the CLI binary: -af with a rate change
// ---------------------------------------------------------------------------

/// Write a canonical PCM WAV file (16-bit, interleaved).
fn write_wav(path: &std::path::Path, rate: u32, channels: u16, samples: &[i16]) {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

/// Return (channels, sample rate, data size) of a WAV file.
fn read_wav_info(bytes: &[u8]) -> (u16, u32, u32) {
    let mut i = 12; // skip RIFF/WAVE
    let mut channels = 0;
    let mut rate = 0;
    let mut data_len = 0;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        match id {
            b"fmt " => {
                channels = u16::from_le_bytes(bytes[i + 10..i + 12].try_into().unwrap());
                rate = u32::from_le_bytes(bytes[i + 12..i + 16].try_into().unwrap());
            }
            b"data" => data_len = len as u32,
            _ => {}
        }
        i += 8 + len + (len & 1);
    }
    (channels, rate, data_len)
}

/// PCM payload of the first `data` chunk of a WAV file.
fn wav_pcm(bytes: &[u8]) -> Vec<u8> {
    let mut i = 12; // skip RIFF/WAVE
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return bytes[i + 8..i + 8 + len].to_vec();
        }
        i += 8 + len + (len & 1);
    }
    panic!("no data chunk in WAV file");
}

#[test]
fn cli_af_rate_change_works_end_to_end() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-ar-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");

    let samples: Vec<i16> = (0..4800)
        .flat_map(|i| {
            let value = ((i as f64 * 0.1).sin() * 8000.0) as i16;
            [value, value]
        })
        .collect();
    write_wav(&input, 48000, 2, &samples);

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-af", "anull,aresample=8000", "-c:a", "pcm_s16le", "-y"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "oxmpeg-cli failed");

    let bytes = std::fs::read(&output).unwrap();
    let (channels, rate, data_len) = read_wav_info(&bytes);
    assert_eq!(channels, 2);
    assert_eq!(rate, 8000, "output WAV must carry the resampled rate");
    // 0.1 s at 8 kHz stereo 16-bit is 800 * 2 * 2 bytes.
    assert!(
        (data_len as i64 - 800 * 4).abs() < 64,
        "data chunk {data_len} bytes"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_af_asetpts_keeps_audio_samples_end_to_end() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-asetpts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");

    let samples: Vec<i16> = (0..4800)
        .map(|i| ((i as f64 * 0.1).sin() * 8000.0) as i16)
        .collect();
    write_wav(&input, 48000, 1, &samples);

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-af", "asetpts=PTS*2", "-c:a", "pcm_s16le", "-y"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "oxmpeg-cli failed");

    // asetpts rewrites timestamps only: the PCM samples are untouched.
    let bytes = std::fs::read(&output).unwrap();
    let (channels, rate, data_len) = read_wav_info(&bytes);
    assert_eq!((channels, rate), (1, 48000));
    let expected: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(data_len as usize, expected.len());
    let data_start = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
    assert_eq!(
        &bytes[data_start..data_start + data_len as usize],
        &expected[..]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_af_volume_halves_samples_end_to_end() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-volume-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");

    let samples: Vec<i16> = (0..4800)
        .map(|i| ((i as f64 * 0.1).sin() * 8000.0) as i16)
        .collect();
    write_wav(&input, 48000, 1, &samples);

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-af", "volume=0.5", "-c:a", "pcm_s16le", "-y"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "oxmpeg-cli failed");

    // volume=0.5 halves every PCM sample with round-to-nearest-even, like
    // FFmpeg's af_volume (lrint).
    let expected: Vec<u8> = samples
        .iter()
        .flat_map(|&s| ((s as f64 * 0.5).round_ties_even() as i16).to_le_bytes())
        .collect();
    let bytes = std::fs::read(&output).unwrap();
    let (channels, rate, data_len) = read_wav_info(&bytes);
    assert_eq!((channels, rate), (1, 48000));
    assert_eq!(data_len as usize, expected.len());
    let data_start = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
    assert_eq!(
        &bytes[data_start..data_start + data_len as usize],
        &expected[..]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_af_volume_rejects_bad_gain_end_to_end() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-volume-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let samples: Vec<i16> = vec![0; 480];
    write_wav(&input, 48000, 1, &samples);

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-af", "volume=bogus", "-c:a", "pcm_s16le", "-y"])
        .arg(dir.join("out.wav"))
        .status()
        .unwrap();
    assert!(!status.success(), "volume=bogus must fail");
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// End-to-end through the CLI binary: -vf setpts timestamp rewriting
// ---------------------------------------------------------------------------

/// Presentation timestamps stored in the per-frame headers of an IVF file,
/// together with the file's time base.
///
/// IVF is used because it records each packet timestamp verbatim (unlike
/// containers that reconstruct timestamps from frame durations), so the
/// values are exactly what the filter chain produced.
fn ivf_frame_pts(path: &std::path::Path) -> (Rational, Vec<i64>) {
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.starts_with(b"DKIF"), "not an IVF file");
    // Header: 'DKIF', version, size, FourCC, w, h, rate (tb den), scale (tb num).
    let rate = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let scale = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let mut pts = Vec::new();
    let mut pos = 32; // IVF file header
    while pos + 12 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let timestamp = u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().unwrap());
        pts.push(timestamp as i64);
        pos += 12 + size;
    }
    (Rational::new(scale as i32, rate as i32), pts)
}

/// Run system FFmpeg with `-vf <chain> -f framecrc` and return the time base
/// and presentation timestamps of the filtered frames.
///
/// Returns `None` when FFmpeg is missing or fails (the caller skips).
fn ffmpeg_framecrc_pts(input: &std::path::Path, chain: &str) -> Option<(Rational, Vec<i64>)> {
    let output = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(input)
        .args(["-vf", chain, "-f", "framecrc", "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut time_base = None;
    let mut pts = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#tb 0: ") {
            let (num, den) = rest.split_once('/').unwrap();
            time_base = Some(Rational::new(num.parse().unwrap(), den.parse().unwrap()));
        } else if !line.starts_with('#') && !line.is_empty() {
            // stream_index, dts, pts, duration, size, crc
            let pts_field = line.split(',').nth(2).unwrap().trim();
            pts.push(pts_field.parse().unwrap());
        }
    }
    Some((time_base?, pts))
}

/// `-vf setpts` end-to-end: the CLI rewrites timestamps exactly like FFmpeg's
/// `setpts` on the same input.
///
/// The reference timestamps come from `ffmpeg -vf <chain> -f framecrc`, i.e.
/// FFmpeg's own filter output, and the oxmpeg timestamps from an IVF file the
/// CLI wrote after VP9 encoding. The two are compared in seconds because the
/// framecrc encoder rescales frames to the stream frame rate.
#[test]
fn cli_vf_setpts_matches_ffmpeg_timestamps() {
    use std::process::Command;

    // FFmpeg generates the input and the reference timestamps.
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-setpts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.mp4");
    let generated = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.5:size=32x32:rate=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-y",
        ])
        .arg(&input)
        .status();
    let Ok(status) = generated else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    if !status.success() {
        // No libx264 in this FFmpeg build: nothing to compare against.
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    for chain in ["setpts=PTS*2", "setpts=PTS+50,setpts=PTS-STARTPTS"] {
        let ivf = dir.join("out.ivf");
        let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .arg("-i")
            .arg(&input)
            .args(["-vf", chain, "-c:v", "vp9", "-f", "ivf", "-y"])
            .arg(&ivf)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "oxmpeg-cli failed for {chain}: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let (ox_tb, ox_pts) = ivf_frame_pts(&ivf);
        let (ref_tb, ref_pts) =
            ffmpeg_framecrc_pts(&input, chain).expect("ffmpeg reference timestamps");
        let ox_times: Vec<f64> = ox_pts.iter().map(|&p| p as f64 * ox_tb.to_f64()).collect();
        let ref_times: Vec<f64> = ref_pts
            .iter()
            .map(|&p| p as f64 * ref_tb.to_f64())
            .collect();
        assert_eq!(ox_times.len(), ref_times.len(), "frame count for {chain}");
        for (index, (ox, reference)) in ox_times.iter().zip(ref_times.iter()).enumerate() {
            assert!(
                (ox - reference).abs() < 1e-9,
                "frame {index} timestamp for {chain}: oxmpeg {ox} vs ffmpeg {reference}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// End-to-end through the CLI binary: -map_channel
// ---------------------------------------------------------------------------

/// 8 kHz stereo WAV fixture with distinct left/right ramps.
fn stereo_wav_fixture(dir: &std::path::Path) -> (std::path::PathBuf, Vec<i16>, Vec<i16>) {
    let input = dir.join("stereo.wav");
    let left: Vec<i16> = (0..400).map(|i| (i * 13) as i16).collect();
    let right: Vec<i16> = (0..400).map(|i| -(i as i16 * 7) - 1).collect();
    let interleaved: Vec<i16> = left
        .iter()
        .zip(&right)
        .flat_map(|(l, r)| [*l, *r])
        .collect();
    write_wav(&input, 8000, 2, &interleaved);
    (input, left, right)
}

fn run_oxmpeg(args: &[&str]) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        out.status.success(),
        "oxmpeg-cli {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn wav_i16(bytes: &[u8]) -> Vec<i16> {
    wav_pcm(bytes)
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[test]
fn cli_map_channel_splits_stereo_into_two_mono_wavs() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-mapchan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, left, right) = stereo_wav_fixture(&dir);

    for (channel, expected) in [(0usize, &left), (1, &right)] {
        let output = dir.join(format!("ch{channel}.wav"));
        run_oxmpeg(&[
            "-v",
            "error",
            "-i",
            input.to_str().unwrap(),
            "-map_channel",
            &format!("0.0.{channel}"),
            "-c:a",
            "pcm_s16le",
            "-y",
            output.to_str().unwrap(),
        ]);
        let bytes = std::fs::read(&output).unwrap();
        let (channels, rate, _) = read_wav_info(&bytes);
        assert_eq!(channels, 1, "channel {channel} output must be mono");
        assert_eq!(rate, 8000);
        assert_eq!(&wav_i16(&bytes), expected, "channel {channel} samples");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_map_channel_reorders_and_mutes_channels() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-mapchan2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, left, right) = stereo_wav_fixture(&dir);

    // Swap the two channels of a stereo output (FFmpeg's documented example).
    let swapped = dir.join("swapped.wav");
    run_oxmpeg(&[
        "-v",
        "error",
        "-i",
        input.to_str().unwrap(),
        "-map_channel",
        "0.0.1",
        "-map_channel",
        "0.0.0",
        "-c:a",
        "pcm_s16le",
        "-y",
        swapped.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&swapped).unwrap();
    assert_eq!(read_wav_info(&bytes).0, 2);
    let expected: Vec<i16> = right
        .iter()
        .zip(&left)
        .flat_map(|(r, l)| [*r, *l])
        .collect();
    assert_eq!(wav_i16(&bytes), expected);

    // Mute the first channel of a mono output: -1 keeps the slot silent.
    let mono = dir.join("mono.wav");
    write_wav(&mono, 8000, 1, &left);
    let muted = dir.join("muted.wav");
    run_oxmpeg(&[
        "-v",
        "error",
        "-i",
        mono.to_str().unwrap(),
        "-map_channel",
        "-1",
        "-map_channel",
        "0.0.0",
        "-c:a",
        "pcm_s16le",
        "-y",
        muted.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&muted).unwrap();
    assert_eq!(read_wav_info(&bytes).0, 2);
    let got = wav_i16(&bytes);
    let expected: Vec<i16> = left.iter().flat_map(|&s| [0, s]).collect();
    assert_eq!(got, expected);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_map_channel_splits_one_input_into_two_output_streams() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-mapchan3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, left, right) = stereo_wav_fixture(&dir);
    let output = dir.join("out.mkv");
    run_oxmpeg(&[
        "-v",
        "error",
        "-i",
        input.to_str().unwrap(),
        "-map_channel",
        "0.0.0:0.0",
        "-map_channel",
        "0.0.1:0.1",
        "-c:a",
        "pcm_s16le",
        "-y",
        output.to_str().unwrap(),
    ]);

    // No Matroska demuxer in the workspace: read the tracks back with
    // ffprobe/ffmpeg when they are installed.
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(&output)
        .output();
    let probe = match probe {
        Ok(probe) => probe,
        Err(_) => {
            std::fs::remove_dir_all(&dir).unwrap();
            return;
        }
    };
    assert!(
        probe.status.success(),
        "ffprobe rejected the output: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let audio_streams = String::from_utf8_lossy(&probe.stdout)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count();
    assert_eq!(
        audio_streams, 2,
        "one output stream per -map_channel target"
    );

    for (ordinal, expected) in [(0usize, &left), (1, &right)] {
        let decoded = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&output)
            .args(["-map", &format!("0:a:{ordinal}"), "-f", "s16le", "-"])
            .output()
            .expect("spawn ffmpeg");
        assert!(
            decoded.status.success(),
            "ffmpeg could not decode stream {ordinal}: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        let got: Vec<i16> = decoded
            .stdout
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(&got, expected, "stream {ordinal} samples");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_map_channel_matches_ffmpeg_pan() {
    // FFmpeg 5.x removed -map_channel; the pan filter it used to insert is
    // the equivalent command on the installed ffmpeg.
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_err()
    {
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-mapchan4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, left, _right) = stereo_wav_fixture(&dir);

    let reference = dir.join("ref.wav");
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args([
            "-af",
            "pan=mono|c0=c0",
            "-c:a",
            "pcm_s16le",
            "-y",
            reference.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg pan reference failed");

    let output = dir.join("out.wav");
    run_oxmpeg(&[
        "-v",
        "error",
        "-i",
        input.to_str().unwrap(),
        "-map_channel",
        "0.0.0",
        "-c:a",
        "pcm_s16le",
        "-y",
        output.to_str().unwrap(),
    ]);
    assert_eq!(wav_i16(&std::fs::read(&output).unwrap()), left);
    assert_eq!(
        wav_i16(&std::fs::read(&output).unwrap()),
        wav_i16(&std::fs::read(&reference).unwrap())
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// End-to-end through the CLI binary: -filter_complex
// ---------------------------------------------------------------------------

/// Path of a FATE sample when the suite is available (FATE_SUITE env var).
fn fate_sample(rel: &str) -> Option<std::path::PathBuf> {
    let root = std::env::var_os("FATE_SUITE")?;
    let path = std::path::PathBuf::from(root).join(rel);
    path.is_file().then_some(path)
}

/// Run ffmpeg on `input` through `chain` and return the packed yuv420p bytes
/// of the first frame, or None when ffmpeg is missing or fails.
fn ffmpeg_reference_yuv420p(input: &std::path::Path, chain: &str) -> Option<Vec<u8>> {
    let output = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(input)
        .args([
            "-frames:v",
            "1",
            "-vf",
            chain,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
        return None;
    }
    Some(output.stdout)
}

/// Pack the visible bytes of a decoded yuv420p frame, dropping row padding.
fn frame_yuv420p_bytes(frame: &Frame) -> Vec<u8> {
    let video = frame.video().expect("video frame");
    assert_eq!(video.format, PixelFormat::Yuv420p, "expected yuv420p");
    let dims = [
        (video.width, video.height),
        (video.width.div_ceil(2), video.height.div_ceil(2)),
        (video.width.div_ceil(2), video.height.div_ceil(2)),
    ];
    let mut out = Vec::new();
    for (plane, (width, height)) in video.planes.iter().zip(dims) {
        let data = plane.buffer.data();
        for row in 0..height as usize {
            let start = plane.offset + row * plane.linesize;
            out.extend_from_slice(&data[start..start + width as usize]);
        }
    }
    out
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "frame sizes differ");
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64)
        .sum();
    sum as f64 / a.len() as f64
}

/// Decode the first video frame of `path` with the oxmpeg demuxer/decoder
/// registrations linked into this test binary.
fn decode_first_video_frame(path: &std::path::Path) -> Frame {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_format::context::InputContext;

    let mut input = InputContext::open(path.to_str().unwrap()).expect("open filtered output");
    let (stream_index, codec_params) = input
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == MediaType::Video)
        .map(|s| (s.index, s.codec_params.clone()))
        .expect("video stream in filtered output");
    let mut decoder = DecoderBuilder::new(codec_params)
        .open()
        .expect("open decoder");
    loop {
        let packet = match input.read_packet() {
            Ok(packet) => packet,
            Err(_) => break,
        };
        if packet.stream_index != stream_index {
            continue;
        }
        decoder.send_packet(Some(&packet)).expect("send packet");
        if let Ok(frame) = decoder.receive_frame() {
            return frame;
        }
    }
    decoder.send_packet(None).expect("flush decoder");
    decoder.receive_frame().expect("no decoded frame")
}

/// Run one `-filter_complex` graph through the CLI, decode its H.264 output
/// and compare it with ffmpeg doing `reference_chain` via `-vf`.
///
/// The encoder runs at a very high bitrate so its error stays far below the
/// documented MAE tolerance; a filter that does nothing would not.
fn run_filter_complex_case(
    sample: &std::path::Path,
    dir: &std::path::Path,
    graph: &str,
    label: Option<&str>,
    reference_chain: &str,
) {
    let output_path = dir.join(format!("fc-{}.mp4", label.unwrap_or("default")));
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"));
    command
        .args(["-hide_banner", "-v", "error", "-i"])
        .arg(sample);
    command.args(["-frames:v", "1", "-filter_complex", graph]);
    if let Some(label) = label {
        command.args(["-map", &format!("[{label}]")]);
    }
    command
        .args(["-c:v", "h264", "-b:v", "50M", "-y"])
        .arg(&output_path);
    let out = command.output().unwrap();
    assert!(
        out.status.success(),
        "CLI failed for {graph:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let frame = decode_first_video_frame(&output_path);
    let ours = frame_yuv420p_bytes(&frame);

    let Some(reference) = ffmpeg_reference_yuv420p(sample, reference_chain) else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    assert_eq!(ours.len(), reference.len(), "frame sizes differ");
    let mae = mean_abs_diff(&ours, &reference);
    eprintln!("-filter_complex {graph:?} mean abs diff vs ffmpeg: {mae:.3}");
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
}

#[test]
fn cli_filter_complex_works_end_to_end() {
    let Some(sample) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-fc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Unlabeled graph: its last output feeds the encoder.
    run_filter_complex_case(
        &sample,
        &dir,
        "format=rgb24,format=yuv420p",
        None,
        "format=rgb24,format=yuv420p",
    );
    // Labelled graph selected with -map [out].
    run_filter_complex_case(&sample, &dir, "[0:v]hflip[out]", Some("out"), "hflip");

    // Error cases: the binary must reject the graph before running it.
    for (graph, map, needle) in [
        ("[0:v]hflip[", None, "Invalid filter graph"),
        ("[0:v]hflip[v]", Some("nope"), "does not exist"),
        ("[0:v]anull", None, "Mismatched pads"),
    ] {
        let output_path = dir.join("err.mp4");
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"));
        command
            .args(["-hide_banner", "-v", "error", "-i"])
            .arg(&sample);
        command.args(["-filter_complex", graph]);
        if let Some(label) = map {
            command.args(["-map", &format!("[{label}]")]);
        }
        command.args(["-c:v", "h264", "-y"]).arg(&output_path);
        let out = command.output().unwrap();
        assert!(!out.status.success(), "graph {graph:?} was accepted");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(needle),
            "graph {graph:?}: stderr {stderr:?} lacks {needle:?}"
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Encode through the CLI to MP4 and decode the result back with our own
/// decoder: every encoded picture must come out.
///
/// The H.264 encoder emits Annex B access units while the MP4 sample entry
/// carries avcC extradata (length-prefixed NAL units). A muxer that writes the
/// samples verbatim makes the decoder read `00 00 00 01` as a 1-byte NAL and
/// drop the stream entirely, which this test catches as a frame-count
/// mismatch instead of an `Eof` deep inside a filter test.
#[test]
fn h264_mp4_encode_decode_roundtrip() {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_format::context::InputContext;

    const FRAMES: u32 = 5;
    let Some(sample) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-h264-rt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output_path = dir.join("roundtrip.mp4");
    let frame_limit = FRAMES.to_string();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-hide_banner", "-v", "error", "-i"])
        .arg(&sample)
        .args(["-frames:v", frame_limit.as_str(), "-c:v", "h264", "-y"])
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mut input = InputContext::open(output_path.to_str().unwrap()).expect("open mp4");
    let (stream_index, codec_params) = input
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == MediaType::Video)
        .map(|s| (s.index, s.codec_params.clone()))
        .expect("video stream in mp4");
    let mut decoder = DecoderBuilder::new(codec_params)
        .open()
        .expect("open decoder");
    let mut decoded = 0;
    loop {
        let packet = match input.read_packet() {
            Ok(packet) => packet,
            Err(_) => break,
        };
        if packet.stream_index != stream_index {
            continue;
        }
        decoder.send_packet(Some(&packet)).expect("send packet");
        while decoder.receive_frame().is_ok() {
            decoded += 1;
        }
    }
    decoder.send_packet(None).expect("flush decoder");
    while decoder.receive_frame().is_ok() {
        decoded += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(decoded, FRAMES, "every encoded picture must decode back");
}

/// `-filter_complex_script` must parse to exactly the same graph as the same
/// text passed inline, and a two-input overlay graph must resolve identically
/// (this CLI rejects multi-input chains, so the error is the observable).
#[test]
fn filter_complex_script_parses_like_inline() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-fcs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("graph.txt");
    let graph = "[0:v][1:v]overlay=10:10[v]";
    // A plain text file usually ends with a newline; the parser must not care.
    std::fs::write(&script, format!("{graph}\n")).unwrap();
    let path = script.to_str().unwrap();

    let from_file = ok(&[
        "-filter_complex_script",
        path,
        "-i",
        "a.mp4",
        "-i",
        "b.mp4",
        "out.mp4",
    ]);
    let inline = ok(&[
        "-filter_complex",
        graph,
        "-i",
        "a.mp4",
        "-i",
        "b.mp4",
        "out.mp4",
    ]);
    assert_eq!(from_file.filter_complex, inline.filter_complex);
    let parsed = from_file.filter_complex.as_ref().unwrap();

    // Resolving the overlay graph fails the same way from both spellings.
    let inputs = vec![
        vec![InputStreamInfo {
            index: 0,
            media_type: MediaType::Video,
        }],
        vec![InputStreamInfo {
            index: 0,
            media_type: MediaType::Video,
        }],
    ];
    let inline_resolved =
        resolve_filter_complex(inline.filter_complex.as_ref().unwrap(), &[], &inputs);
    let script_resolved = resolve_filter_complex(parsed, &[], &inputs);
    assert_eq!(
        format!("{inline_resolved:?}"),
        format!("{script_resolved:?}"),
        "inline and script graph must resolve identically"
    );

    // Both options share one slot: the last one wins, like repeated -vf.
    let both = ok(&[
        "-filter_complex",
        "[0:v]hflip[a]",
        "-filter_complex_script",
        path,
        "-i",
        "a.mp4",
        "-i",
        "b.mp4",
        "out.mp4",
    ]);
    assert_eq!(both.filter_complex, inline.filter_complex);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Missing, empty and malformed graph files are reported cleanly instead of
/// being silently treated as an empty filter graph.
#[test]
fn filter_complex_script_rejects_missing_and_bad_files() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-fcs-err-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let parse = |path: &std::path::Path| {
        err(&[
            "-filter_complex_script",
            path.to_str().unwrap(),
            "-i",
            "in.mp4",
            "out.mp4",
        ])
    };

    let missing = dir.join("missing.txt");
    let message = parse(&missing);
    assert!(
        message.contains("Could not read filter graph from"),
        "{message}"
    );
    assert!(message.contains("missing.txt"), "{message}");

    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let message = parse(&empty);
    assert!(message.contains("filter graph file"), "{message}");
    assert!(message.contains("is empty"), "{message}");

    let blank = dir.join("blank.txt");
    std::fs::write(&blank, " \n\t\n").unwrap();
    let message = parse(&blank);
    assert!(message.contains("is empty"), "{message}");

    let bad = dir.join("bad.txt");
    std::fs::write(&bad, "[0:v]hflip[").unwrap();
    let message = parse(&bad);
    assert!(message.contains("Invalid filter graph"), "{message}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// `-filter_script` is the file form of `-vf` / `-af`, including `:v` and `:a`.
#[test]
fn filter_script_reads_simple_chains() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-fs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let video = dir.join("video.txt");
    std::fs::write(&video, "hflip,vflip\n").unwrap();
    let video_path = video.to_str().unwrap();

    for option in ["-filter_script", "-filter_script:v"] {
        let opts = ok(&[option, video_path, "-i", "in.mp4", "out.mp4"]);
        let names: Vec<&str> = opts.video_filters.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["hflip", "vflip"], "{option}");
        assert!(opts.audio_filters.is_empty(), "{option}");
    }

    let audio = dir.join("audio.txt");
    std::fs::write(&audio, "anull\n").unwrap();
    let opts = ok(&[
        "-filter_script:a",
        audio.to_str().unwrap(),
        "-i",
        "in.mp4",
        "out.mp4",
    ]);
    assert!(opts.video_filters.is_empty());
    assert_eq!(opts.audio_filters.len(), 1);
    assert_eq!(opts.audio_filters[0].name, "anull");

    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let message = err(&[
        "-filter_script:v",
        empty.to_str().unwrap(),
        "-i",
        "in.mp4",
        "out.mp4",
    ]);
    assert!(message.contains("is empty"), "{message}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Inline `-filter_complex` and `-filter_complex_script` must produce
/// byte-identical encoded output for the same graph.
#[test]
fn filter_complex_script_matches_inline_output_bytes() {
    const W: u32 = 32;
    const H: u32 = 32;
    const FRAMES: u32 = 4;
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-fcs-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.yuv");
    let mut raw = Vec::new();
    for t in 0..FRAMES {
        for y in 0..H {
            for x in 0..W {
                raw.push((x * 3 + y * 5 + t * 7) as u8);
            }
        }
        for _plane in 0..2 {
            for y in 0..(H / 2) {
                for x in 0..(W / 2) {
                    raw.push((x * 2 + y + t * 5) as u8);
                }
            }
        }
    }
    std::fs::write(&input, &raw).unwrap();

    let graph = "[0:v]hflip";
    let script = dir.join("graph.txt");
    std::fs::write(&script, format!("{graph}\n")).unwrap();

    let run = |filter_args: &[&str], out_name: &str| -> Vec<u8> {
        let output = dir.join(out_name);
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args([
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                "32x32",
                "-framerate",
                "25",
                "-i",
            ])
            .arg(&input)
            .args(filter_args)
            .args(["-c:v", "h264", "-b:v", "40k", "-y"])
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI failed for {filter_args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        std::fs::read(&output).unwrap()
    };

    let inline = run(&["-filter_complex", graph], "inline.h264");
    let from_script = run(
        &["-filter_complex_script", script.to_str().unwrap()],
        "script.h264",
    );
    assert!(!inline.is_empty(), "inline encode produced no output");
    assert_eq!(
        inline, from_script,
        "-filter_complex_script must encode the same bytes as inline -filter_complex"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// Error context: the CLI prints the full where/why chain
// ---------------------------------------------------------------------------

/// Run the CLI binary with `args`, returning (success, stderr).
fn run_cli(args: &[&str]) -> (bool, String) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("failed to run oxmpeg-cli");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn missing_input_file_prints_path_and_cause() {
    let path = "/nonexistent/oxmpeg-cli-missing.mkv";
    let (ok, stderr) = run_cli(&["-hide_banner", "-i", path]);
    assert!(!ok, "opening a missing file must fail");
    assert!(
        stderr.contains(path),
        "stderr should name the path: {stderr}"
    );
    assert!(stderr.contains("failed to open"), "stderr: {stderr}");
    assert!(stderr.contains("I/O error"), "stderr: {stderr}");
}

#[test]
fn corrupt_stream_prints_format_and_path() {
    // A RIFF/WAVE header that passes the WAV probe but whose `fmt ` chunk is
    // too small, so read_header fails with InvalidData.
    let mut data = Vec::new();
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&100u32.to_le_bytes());
    data.extend_from_slice(b"WAVE");
    data.extend_from_slice(b"fmt ");
    data.extend_from_slice(&4u32.to_le_bytes());
    data.extend_from_slice(&[0u8; 4]);
    data.resize(64, 0);

    let path = std::env::temp_dir().join(format!(
        "oxmpeg-cli-corrupt-context-{}.wav",
        std::process::id()
    ));
    std::fs::write(&path, &data).unwrap();
    let path_str = path.to_str().unwrap();
    let (ok, stderr) = run_cli(&["-hide_banner", "-i", path_str]);
    std::fs::remove_file(&path).ok();

    assert!(!ok, "a corrupt WAV header must fail");
    assert!(
        stderr.contains("failed to read wav header"),
        "stderr should name the format: {stderr}"
    );
    assert!(
        stderr.contains(path_str),
        "stderr should name the path: {stderr}"
    );
    assert!(
        stderr.contains("Invalid data found when processing input"),
        "stderr should keep the cause: {stderr}"
    );
}

// End-to-end through the CLI binary: subtitle -map / -c:s
// ---------------------------------------------------------------------------

/// Write a Matroska file with one video, one audio and one SubRip track.
///
/// The video/audio payloads are opaque (only the subtitle stream is ever
/// selected), but their parameters are complete so stream probing has
/// nothing to decode.
fn write_subtitle_source_mkv(path: &std::path::Path) {
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::packet::{Packet, PacketFlags};
    use oxmpeg_format::context::OutputContext;
    use oxmpeg_format::demuxer::Stream;

    // VP9 and Opus: codecs both the Matroska muxer and the WebM demuxer know,
    // so the fixture reads back as a normal three-track file.
    let mut video_params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    video_params.width = 32;
    video_params.height = 32;
    video_params.pixel_format = PixelFormat::Yuv420p;
    let mut video = Stream::new(0, video_params);
    video.time_base = Rational::new(1, 1000);

    let mut audio_params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    audio_params.sample_rate = 48000;
    audio_params.sample_format = SampleFormat::S16;
    audio_params.channel_layout = ChannelLayout::mono();
    let mut audio = Stream::new(1, audio_params);
    audio.time_base = Rational::new(1, 1000);

    let sub_params = CodecParameters::new(CodecId::SubSrt, MediaType::Subtitle);
    let mut subtitle = Stream::new(2, sub_params);
    subtitle.time_base = Rational::new(1, 1000);

    let mut out = OutputContext::create(
        path.to_str().unwrap(),
        "matroska",
        &[video, audio, subtitle],
    )
    .unwrap();

    let mut video_pkt = Packet::from_slice(&[0u8; 64]);
    video_pkt.pts = 0;
    video_pkt.dts = 0;
    video_pkt.duration = 1000;
    video_pkt.flags.insert(PacketFlags::KEY);
    out.write_packet(&video_pkt).unwrap();

    let mut audio_pkt = Packet::from_slice(&[0u8; 512]);
    audio_pkt.stream_index = 1;
    audio_pkt.pts = 0;
    audio_pkt.dts = 0;
    audio_pkt.duration = 1000;
    out.write_packet(&audio_pkt).unwrap();

    // Matroska S_TEXT/UTF8 blocks hold the SubRip cue itself (timing line and
    // text, without the numeric index), so the stream decodes as SRT.
    for (pts, duration, text) in SUBTITLE_CUES {
        let mut pkt = Packet::from_slice(text.as_bytes());
        pkt.stream_index = 2;
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = duration;
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();
}

/// (pts ms, duration ms, SRT cue payload) of the fixture's subtitle track.
const SUBTITLE_CUES: [(i64, i64, &str); 2] = [
    (
        1000,
        2000,
        "00:00:01,000 --> 00:00:03,000
Hello oxmpeg",
    ),
    (
        4000,
        1500,
        "00:00:04,000 --> 00:00:05,500
Second cue",
    ),
];

/// Demux `path` and return (codec id, payload) of every subtitle packet.
fn read_subtitle_packets(path: &std::path::Path) -> Vec<(oxmpeg_core::codec_id::CodecId, Vec<u8>)> {
    use oxmpeg_format::context::InputContext;

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    ctx.find_stream_info().unwrap();
    let mut out = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => {
                let stream = &ctx.streams[p.stream_index];
                assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
                out.push((stream.codec_params.codec_id, p.data.data().to_vec()));
            }
            Err(oxmpeg_core::error::Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    out
}

/// Cue text carried by a subtitle frame (plane 0 of a zero-sized video frame,
/// see the oxmpeg-subtitle-oxideav adapter).
fn subtitle_carrier_text(frame: &Frame) -> String {
    let video = frame.video().expect("subtitle carrier frame");
    let plane = video.planes.first().expect("carrier plane");
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let end = start.saturating_add(plane.linesize).min(bytes.len());
    String::from_utf8_lossy(&bytes[start..end]).into_owned()
}

/// Decode every subtitle packet of `path` back to cue text.
fn decode_subtitle_texts(path: &std::path::Path) -> Vec<String> {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_format::context::InputContext;

    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    ctx.find_stream_info().unwrap();
    assert_eq!(ctx.streams.len(), 1, "expected one output stream");
    let mut dec = DecoderBuilder::new(ctx.streams[0].codec_params.clone())
        .open()
        .unwrap();
    let mut texts = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(p) => {
                dec.send_packet(Some(&p)).unwrap();
                while let Ok(frame) = dec.receive_frame() {
                    texts.push(subtitle_carrier_text(&frame));
                }
            }
            Err(oxmpeg_core::error::Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(frame) = dec.receive_frame() {
        texts.push(subtitle_carrier_text(&frame));
    }
    texts
}

/// SRT input: the new text demuxer must register in the CLI so `-map 0:s`
/// selects its subtitle stream, and the SRT muxer must write it back out.
#[test]
fn srt_input_subtitle_mapping_end_to_end() {
    use oxmpeg_core::codec_id::CodecId;
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-srt-in-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.srt");
    std::fs::write(
        &input,
        "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
         2\n00:00:04,500 --> 00:00:06,000\nSecond line\n",
    )
    .unwrap();

    let run = |args: &[&str], output: &std::path::Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(args)
            .arg("-y")
            .arg(output)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // SRT -> SRT through the demuxer and muxer.
    let output = dir.join("out.srt");
    run(
        &["-i", input.to_str().unwrap(), "-map", "0:s", "-c:s", "copy"],
        &output,
    );
    let packets = read_subtitle_packets(&output);
    assert_eq!(packets.len(), 2);
    assert!(packets.iter().all(|(id, _)| *id == CodecId::SubSrt));
    assert_eq!(packets[0].1, b"Hello");
    assert_eq!(packets[1].1, b"Second line");

    // The same mapping remuxes into Matroska.
    let mkv = dir.join("out.mkv");
    run(
        &["-i", input.to_str().unwrap(), "-map", "0:s", "-c:s", "copy"],
        &mkv,
    );
    let packets = read_subtitle_packets(&mkv);
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].1, b"Hello");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Extract the first subtitle stream of `path` with FFmpeg as SRT and return
/// its cue text lines, or None when ffmpeg is missing or fails.
fn ffmpeg_subtitle_texts(path: &std::path::Path) -> Option<Vec<String>> {
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:s:0", "-f", "srt", "-"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut cues = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.contains("-->") || line.parse::<u32>().is_ok() {
            continue;
        }
        cues.push(line.to_string());
    }
    Some(cues)
}

#[test]
fn subtitle_stream_mapping_and_transcoding_end_to_end() {
    use oxmpeg_core::codec_id::CodecId;
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-sub-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.mkv");
    write_subtitle_source_mkv(&input);

    let run = |args: &[&str], output: &std::path::Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(args)
            .arg("-y")
            .arg(output)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // -c:s copy: cue payloads are remuxed unchanged.
    let copied = dir.join("copy.mkv");
    run(
        &[
            "-i",
            input.to_str().unwrap(),
            "-map",
            "0:s:0",
            "-c:s",
            "copy",
        ],
        &copied,
    );
    let packets = read_subtitle_packets(&copied);
    assert_eq!(packets.len(), 2);
    assert!(packets.iter().all(|(id, _)| *id == CodecId::SubSrt));
    for (packet, (_, _, text)) in packets.iter().zip(SUBTITLE_CUES) {
        assert_eq!(packet.1, text.as_bytes(), "copy must be bit-exact");
    }

    // Cross-check the source cues with FFmpeg when it is installed.
    if let Some(cues) = ffmpeg_subtitle_texts(&input) {
        assert_eq!(cues, vec!["Hello oxmpeg", "Second cue"]);
    }

    // -c:s srt: decode to cues and re-encode; the encoder writes the cue body
    // (the muxer owns the index and timing line) and timings survive in the
    // packet timestamps.
    let encoded = dir.join("encoded.mkv");
    run(
        &[
            "-i",
            input.to_str().unwrap(),
            "-map",
            "0:s:0",
            "-c:s",
            "srt",
        ],
        &encoded,
    );
    let packets = read_subtitle_packets(&encoded);
    assert_eq!(packets.len(), 2);
    let first = String::from_utf8_lossy(&packets[0].1).into_owned();
    assert_eq!(first, "Hello oxmpeg");
    let second = String::from_utf8_lossy(&packets[1].1).into_owned();
    assert_eq!(second, "Second cue");
    let texts = decode_subtitle_texts(&encoded);
    assert_eq!(texts, vec!["Hello oxmpeg", "Second cue"], "{texts:?}");

    // -c:s webvtt: converted to the WebVTT text encoder.
    let webvtt = dir.join("webvtt.mkv");
    run(
        &[
            "-i",
            input.to_str().unwrap(),
            "-map",
            "0:s:0",
            "-c:s",
            "webvtt",
        ],
        &webvtt,
    );
    let packets = read_subtitle_packets(&webvtt);
    assert!(packets.iter().all(|(id, _)| *id == CodecId::SubWebvtt));
    let first = String::from_utf8_lossy(&packets[0].1).into_owned();
    assert!(first.contains("Hello oxmpeg"), "{first}");

    // -sn rejects an explicit subtitle map.
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-i",
            input.to_str().unwrap(),
            "-sn",
            "-map",
            "0:s:0",
            "-c:s",
            "copy",
            "-y",
        ])
        .arg(dir.join("disabled.mkv"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("disabled with -sn"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Parse the timing line of an SRT event, returning (start_ms, end_ms).
fn parse_srt_timing(line: &str) -> Option<(i64, i64)> {
    let (left, right) = line.split_once("-->")?;
    let end = right.split_whitespace().next()?;
    Some((parse_srt_timestamp(left.trim())?, parse_srt_timestamp(end)?))
}

fn parse_srt_timestamp(text: &str) -> Option<i64> {
    let normalized = text.replace(',', ".");
    let mut parts = normalized.split(':');
    let hours: i64 = parts.next()?.trim().parse().ok()?;
    let minutes: i64 = parts.next()?.trim().parse().ok()?;
    let seconds: f64 = parts.next()?.trim().parse().ok()?;
    Some((hours * 60 + minutes) * 60 * 1000 + (seconds * 1000.0).round() as i64)
}

/// (start_ms, end_ms, body) of every SRT event, tags stripped.
fn parse_srt_events(text: &str) -> Vec<(i64, i64, String)> {
    fn strip_tags(line: &str) -> String {
        let mut out = String::new();
        let mut in_tag = false;
        for c in line.chars() {
            match c {
                '<' => in_tag = true,
                '>' if in_tag => in_tag = false,
                _ if !in_tag => out.push(c),
                _ => {}
            }
        }
        out
    }

    let mut events = Vec::new();
    let mut current: Option<(i64, i64, Vec<String>)> = None;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            if let Some((start, end, body)) = current.take() {
                events.push((start, end, body.join("\n")));
            }
            continue;
        }
        if let Some((start, end)) = parse_srt_timing(line) {
            if let Some((prev_start, prev_end, body)) = current.take() {
                events.push((prev_start, prev_end, body.join("\n")));
            }
            current = Some((start, end, Vec::new()));
        } else if let Some((_, _, body)) = current.as_mut() {
            body.push(strip_tags(line));
        }
    }
    if let Some((start, end, body)) = current {
        events.push((start, end, body.join("\n")));
    }
    events
}

/// Whether the system FFmpeg is installed.
fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Extract the first subtitle stream of `path` as SRT text with FFmpeg.
fn ffmpeg_extract_srt(path: &std::path::Path) -> Option<String> {
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:s:0", "-f", "srt", "-"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// SRT -> MP4 mov_text -> SRT through the CLI binary, checked against the
/// FFmpeg reference extraction in both directions.
#[test]
fn mov_text_subtitle_transcode_end_to_end() {
    use oxmpeg_core::codec_id::CodecId;
    use std::process::Command;

    const SRT: &str = "1\n00:00:01,000 --> 00:00:02,500\nHello oxmpeg\n\n\
                       2\n00:00:05,250 --> 00:00:07,000\nSecond cue\n\n\
                       3\n00:00:10,004 --> 00:00:12,006\nTwo lines\nsecond line\n";
    let expected = vec![
        (1_000, 2_500, "Hello oxmpeg".to_string()),
        (5_250, 7_000, "Second cue".to_string()),
        (10_004, 12_006, "Two lines\nsecond line".to_string()),
    ];

    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-movtext-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.srt");
    std::fs::write(&input, SRT).unwrap();

    let run = |args: &[&str], output: &std::path::Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(args)
            .arg(output)
            .arg("-y")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // SRT -> MP4 mov_text.
    let mp4 = dir.join("movtext.mp4");
    run(&["-i", input.to_str().unwrap(), "-c:s", "mov_text"], &mp4);
    let data = std::fs::read(&mp4).unwrap();
    assert!(
        data.windows(4).any(|w| w == b"tx3g"),
        "tx3g sample entry missing from the MP4"
    );
    let packets = read_subtitle_packets(&mp4);
    assert!(!packets.is_empty());
    assert!(packets.iter().all(|(id, _)| *id == CodecId::SubMovText));

    // MP4 mov_text -> SRT.
    let back = dir.join("back.srt");
    run(&["-i", mp4.to_str().unwrap(), "-c:s", "srt"], &back);
    let events = parse_srt_events(&std::fs::read_to_string(&back).unwrap());
    assert_eq!(events, expected, "SRT -> mov_text -> SRT");

    // FFmpeg reads the same cues out of the MP4 we wrote.
    if let Some(reference) = ffmpeg_extract_srt(&mp4) {
        assert_eq!(parse_srt_events(&reference), expected, "FFmpeg reference");
    }

    // And FFmpeg's own mov_text MP4 decodes to the same cues.
    if ffmpeg_available() {
        let ff_mp4 = dir.join("ffmpeg.mp4");
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i", input.to_str().unwrap()])
            .args(["-c:s", "mov_text"])
            .arg(&ff_mp4)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg could not write mov_text");
        let from_ffmpeg = dir.join("from_ffmpeg.srt");
        run(
            &["-i", ff_mp4.to_str().unwrap(), "-c:s", "srt"],
            &from_ffmpeg,
        );
        let events = parse_srt_events(&std::fs::read_to_string(&from_ffmpeg).unwrap());
        assert_eq!(events, expected, "FFmpeg mov_text -> SRT");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// -ss input seek vs output trim
// ---------------------------------------------------------------------------

/// PCM payload of a WAV file, whatever chunk layout the writer used.
fn wav_payload(bytes: &[u8]) -> &[u8] {
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        if &bytes[i..i + 4] == b"data" {
            return &bytes[i + 8..(i + 8 + len).min(bytes.len())];
        }
        i += 8 + len + (len & 1);
    }
    &[]
}

/// First video packet PTS in microseconds and the number of video packets of
/// a media file, read with the oxmpeg demuxer.
fn first_video_pts_us(path: &std::path::Path) -> (i64, usize) {
    use oxmpeg_format::context::InputContext;
    let mut ctx = InputContext::open(path.to_str().unwrap()).expect("open output");
    let video = ctx
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == MediaType::Video)
        .map(|s| (s.index, s.time_base))
        .expect("output has a video stream");
    let mut first = None;
    let mut count = 0;
    while let Ok(pkt) = ctx.read_packet() {
        if pkt.stream_index == video.0 && pkt.pts != oxmpeg_core::timestamp::NOPTS_VALUE {
            first.get_or_insert(pkt.pts);
            count += 1;
        }
    }
    let pts = first.expect("at least one video packet");
    (
        oxmpeg_core::rational::rescale_q(pts, video.1, Rational::new(1, 1_000_000)),
        count,
    )
}

#[test]
fn ss_and_t_split_between_input_and_output_scope() {
    let opts = ok(&[
        "-ss", "2", "-t", "3", "-i", "a.mp4", "-ss", "1", "-i", "b.mp4", "-ss", "0.5", "-t",
        "0.25", "out.mkv",
    ]);
    assert_eq!(opts.input_seek_us, vec![Some(2_000_000), Some(1_000_000)]);
    assert_eq!(opts.seek_us, Some(500_000));
    assert_eq!(opts.input_duration_us, vec![Some(3_000_000)]);
    assert_eq!(opts.duration_us, Some(250_000));
}

#[test]
fn copyts_accurate_seek_and_seek_timestamp_flags() {
    let opts = ok(&[
        "-copyts",
        "-noaccurate_seek",
        "-seek_timestamp",
        "-ss",
        "2",
        "-i",
        "in.mp4",
        "out.mkv",
    ]);
    assert!(opts.copy_ts);
    assert!(!opts.accurate_seek);
    assert!(opts.seek_timestamp);

    let opts = ok(&["-accurate_seek", "-i", "in.mp4", "out.mkv"]);
    assert!(opts.accurate_seek);
    assert!(!opts.copy_ts);
    assert!(!opts.seek_timestamp);
}

#[test]
fn input_ss_seeks_the_demuxer_and_output_ss_only_trims() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-seek-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let rate = 8000u32;
    // 10 s stereo ramp: a sample value identifies its position exactly
    // (frame i has value i/4, unique over the file).
    let samples: Vec<i16> = (0..rate as usize * 10)
        .flat_map(|i| {
            let v = (i / 4) as i16;
            [v, -v]
        })
        .collect();
    write_wav(&input, rate, 2, &samples);

    let run = |args: &[&str], out: &std::path::Path| -> String {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(["-v", "debug"])
            .args(args)
            .arg("-i")
            .arg(&input)
            .args(["-f", "wav", "-y"])
            .arg(out)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let pcm = |path: &std::path::Path| -> Vec<i16> {
        wav_payload(&std::fs::read(path).unwrap())
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    };

    // -ss before -i: the demuxer is seeked and the output continues at 2 s.
    let seek_out = dir.join("seek.wav");
    let log = run(&["-ss", "2"], &seek_out);
    assert!(
        log.contains("seeked stream"),
        "input -ss must seek the demuxer, not only drop packets: {log}"
    );
    let got = pcm(&seek_out);
    assert_eq!(got.len(), rate as usize * 8 * 2, "8 s remain after -ss 2");
    assert_eq!(
        &got[..],
        &samples[rate as usize * 2 * 2..],
        "samples must continue exactly at 2 s"
    );

    // -t after the input seek: one second from the seek position.
    let window_out = dir.join("window.wav");
    run(&["-ss", "2", "-t", "1"], &window_out);
    let got = pcm(&window_out);
    // WAV packets are 512 frames, so allow one packet of slack.
    let expected = rate as usize * 2;
    assert!(
        got.len() >= expected && got.len() <= expected + 512 * 2,
        "one second of samples, got {} frames",
        got.len() / 2
    );

    // -ss after -i: no demuxer seek; the old packet-drop trim stays.
    let trim_out = dir.join("trim.wav");
    let log = run(&[], &trim_out);
    assert!(!log.contains("seeked stream"), "no seek without -ss");

    let trim_out2 = dir.join("trim2.wav");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "debug", "-i"])
        .arg(&input)
        .args(["-ss", "2", "-f", "wav", "-y"])
        .arg(&trim_out2)
        .output()
        .unwrap();
    assert!(output.status.success());
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        !log.contains("seeked stream"),
        "output -ss must not seek the demuxer: {log}"
    );
    let got = pcm(&trim_out2);
    // Packet granularity: the first kept packet starts at or after 2 s.
    let first_frame = got[0] as usize * 4;
    assert!(
        (rate as usize * 2..=rate as usize * 2 + 1024).contains(&first_frame),
        "output -ss drops whole packets, first frame {first_frame}"
    );
    assert!(got.len() < rate as usize * 8 * 2 + 1024);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mp4_input_ss_parity_with_ffmpeg() {
    // h264refframeregression.mp4: 7.84 s, 188 frames, keyframes at 0 and 4.8 s.
    let Some(sample) = fate_sample("h264/h264refframeregression.mp4") else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-mp4-seek-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let run_ox = |args: &[&str], name: &str| -> (String, std::path::PathBuf) {
        let out = dir.join(name);
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(["-v", "debug"])
            .args(args)
            .arg("-i")
            .arg(&sample)
            .args(["-c", "copy", "-f", "matroska", "-y"])
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        (String::from_utf8_lossy(&output.stderr).into_owned(), out)
    };

    // Accurate seek (default): demuxer seek, then drop until 2 s. Timestamps
    // are shifted so the first output packet is at (almost) 0.
    let (log, seek_out) = run_ox(&["-ss", "2"], "seek.mkv");
    assert!(
        log.contains("seeked stream"),
        "input -ss must seek the demuxer: {log}"
    );
    let (pts_acc, frames) = first_video_pts_us(&seek_out);
    assert!(
        (-200_000..200_000).contains(&pts_acc),
        "shifted first PTS {pts_acc} us should be near 0"
    );
    assert!(
        (100..160).contains(&frames),
        "6 s of 25 fps remain after 2 s, got {frames}"
    );

    // -copyts: timestamps are not shifted; the trim still starts at 2 s.
    let (_, copyts_out) = run_ox(&["-copyts", "-ss", "2"], "copyts.mkv");
    let (pts_copyts, copyts_frames) = first_video_pts_us(&copyts_out);
    assert!(
        (1_900_000..2_200_000).contains(&pts_copyts),
        "with -copyts the first PTS {pts_copyts} us stays on the original timeline"
    );
    assert_eq!(copyts_frames, frames, "the same frames are trimmed");

    // -copyts -noaccurate_seek: start at the keyframe the seek landed on
    // (0 s here) instead of trimming to 2 s.
    let (_, noacc_out) = run_ox(&["-copyts", "-noaccurate_seek", "-ss", "2"], "noacc.mkv");
    let (pts_noacc, noacc_frames) = first_video_pts_us(&noacc_out);
    assert!(
        pts_noacc < 2_000_000,
        "without accurate seek the first PTS {pts_noacc} us is at the keyframe"
    );
    assert!(
        noacc_frames > frames,
        "noaccurate_seek keeps the frames before 2 s: {noacc_frames} vs {frames}"
    );

    // -t after the input seek: one second at 25 fps.
    let (_, window_out) = run_ox(&["-ss", "2", "-t", "1"], "window.mkv");
    let (_, window_frames) = first_video_pts_us(&window_out);
    assert!(
        (20..30).contains(&window_frames),
        "one second of frames, got {window_frames}"
    );

    // Reference: FFmpeg on the same command, demuxed back with oxmpeg.
    if ffmpeg_available() {
        let ff_out = dir.join("ffmpeg.mkv");
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-ss", "2", "-i"])
            .arg(&sample)
            .args(["-c", "copy", "-f", "matroska", "-y"])
            .arg(&ff_out)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg failed");
        let (ff_pts, _) = first_video_pts_us(&ff_out);
        assert!(
            (pts_acc - ff_pts).abs() < 200_000,
            "first PTS {pts_acc} us vs FFmpeg {ff_pts} us"
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn probe_output_flags_parse() {
    let opts = ok(&[
        "-i",
        "in.wav",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
    ]);
    assert!(opts.show_format);
    assert!(opts.show_streams);
    assert_eq!(opts.output_format.as_deref(), Some("json"));

    // -print_format is ffprobe's long alias; default is the INI writer.
    let opts = ok(&["-i", "in.wav", "-print_format", "default"]);
    assert_eq!(opts.output_format.as_deref(), Some("default"));
    assert!(!opts.show_format && !opts.show_streams);

    let e = err(&["-i", "in.wav", "-of", "xml"]);
    assert!(e.contains("json or default"), "{e}");
}

#[test]
fn probe_json_prints_to_stdout_and_exits_zero() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../codecs/oxmpeg-encoder-aac/tests/fixtures/audiogen_stereo_44100.wav");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-hide_banner",
            "-i",
            path.to_str().unwrap(),
            "-show_streams",
            "-of",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "probe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["streams"][0]["codec_name"], "pcm_s16le");
    assert_eq!(json["streams"][0]["codec_type"], "audio");
    assert_eq!(json["streams"][0]["sample_rate"], "44100");
    assert!(json.get("format").is_none(), "-show_streams only");
}

#[test]
fn probe_default_output_prints_ini_sections() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../codecs/oxmpeg-encoder-aac/tests/fixtures/audiogen_stereo_44100.wav");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-hide_banner",
            "-i",
            path.to_str().unwrap(),
            "-show_format",
            "-show_streams",
            "-of",
            "default",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.starts_with("[STREAM]\n"), "{text}");
    assert!(text.contains("\n[FORMAT]\n"), "{text}");
    assert!(text.contains("\nformat_name=wav\n"), "{text}");
}

// End-to-end: MicroDVD and SCC text subtitle demuxers through the CLI binary.
// ---------------------------------------------------------------------------

/// Demux a `.sub` / `.scc` text subtitle file through the CLI binary and return
/// the SRT it writes.
#[test]
fn converts_microdvd_and_scc_subtitles_to_srt() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-subdemux-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let run = |input: &std::path::Path, output: &std::path::Path, extra: &[&str]| -> String {
        let mut command = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"));
        command.args(extra).arg("-i").arg(input);
        command.arg("-y").arg(output);
        let out = command.output().unwrap();
        assert!(
            out.status.success(),
            "CLI failed for {}: {}",
            input.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        std::fs::read_to_string(output).unwrap()
    };

    // MicroDVD with a frame rate header: 25 fps, frame n = n * 40 ms.
    let sub = dir.join("in.sub");
    std::fs::write(
        &sub,
        "{1}{1}25\n{25}{50}Hello|World\n{75}{100}Second line\n",
    )
    .unwrap();
    let srt = run(&sub, &dir.join("from_sub.srt"), &[]);
    assert!(srt.contains("00:00:01,000 --> 00:00:02,000"), "{srt}");
    assert!(srt.contains("Hello\nWorld"), "{srt}");
    assert!(srt.contains("00:00:03,000 --> 00:00:04,000"), "{srt}");
    assert!(srt.contains("Second line"), "{srt}");

    // Without a frame rate header, -subfps supplies the frame rate.
    let no_fps = dir.join("nofps.sub");
    std::fs::write(
        &no_fps,
        "{25}{50}Headerless\n{75}{100}Event\n{125}{150}Last\n",
    )
    .unwrap();
    let srt = run(&no_fps, &dir.join("from_subfps.srt"), &["-subfps", "25"]);
    assert!(srt.contains("00:00:01,000 --> 00:00:02,000"), "{srt}");
    assert!(srt.contains("Headerless"), "{srt}");

    // SCC: a pop-on caption "Hi" displayed at 1 s and erased at 3 s + 12
    // frames (12 * 33 ms).
    let scc = dir.join("in.scc");
    std::fs::write(
        &scc,
        "Scenarist_SCC V1.0\r\n\r\n\
00:00:01:00\t9420 9420 94ae 94ae 94d0 94d0 c8e9 942f\r\n\r\n\
00:00:03:12\t942c 942c\r\n",
    )
    .unwrap();
    let srt = run(&scc, &dir.join("from_scc.srt"), &[]);
    assert!(srt.contains("00:00:01,000 --> 00:00:03,396"), "{srt}");
    assert!(srt.contains("Hi"), "{srt}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Encode SRT to MicroDVD (`.sub`) and remux MicroDVD to MicroDVD.
#[test]
fn writes_microdvd_subtitles() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-submux-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let run = |args: &[&std::ffi::OsStr]| {
        let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // SRT -> MicroDVD: -subfps sets the frame rate of the output, frame n is
    // n * 40 ms at 25 fps.
    let srt = dir.join("in.srt");
    std::fs::write(
        &srt,
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n\
         2\n00:00:03,000 --> 00:00:04,000\nSecond\nline\n",
    )
    .unwrap();
    let sub = dir.join("out.sub");
    run(&[
        "-subfps".as_ref(),
        "25".as_ref(),
        "-i".as_ref(),
        srt.as_os_str(),
        "-y".as_ref(),
        sub.as_os_str(),
    ]);
    assert_eq!(
        std::fs::read_to_string(&sub).unwrap(),
        "{1}{1}25.000\n{25}{50}Hello\n{75}{100}Second|line\n"
    );

    // MicroDVD -> MicroDVD with -c:s copy: frame numbers, cue text and the
    // frame rate header survive.
    let copied = dir.join("copied.sub");
    run(&[
        "-i".as_ref(),
        sub.as_os_str(),
        "-c:s".as_ref(),
        "copy".as_ref(),
        "-y".as_ref(),
        copied.as_os_str(),
    ]);
    assert_eq!(
        std::fs::read_to_string(&copied).unwrap(),
        "{1}{1}25.000\n{25}{50}Hello\n{75}{100}Second|line\n"
    );

    // -subfps is only forwarded to the MicroDVD muxer; the SRT muxer must
    // not reject it.
    run(&[
        "-subfps".as_ref(),
        "25".as_ref(),
        "-i".as_ref(),
        srt.as_os_str(),
        "-y".as_ref(),
        dir.join("again.srt").as_os_str(),
    ]);

    std::fs::remove_dir_all(&dir).unwrap();
}

// ---------------------------------------------------------------------------
// End-to-end through the CLI binary: -vf colorspace
// ---------------------------------------------------------------------------

#[test]
fn cli_parses_colorspace_filter_options() {
    let specs = parse_filter_chain(
        "colorspace=space=bt709:range=tv:ispace=smpte170m:irange=tv",
        true,
    )
    .expect("colorspace must be in the -vf allowlist");
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].name, "colorspace");
    assert_eq!(
        specs[0].args,
        vec![
            ("space".to_string(), "bt709".to_string()),
            ("range".to_string(), "tv".to_string()),
            ("ispace".to_string(), "smpte170m".to_string()),
            ("irange".to_string(), "tv".to_string()),
        ]
    );
}

/// `-vf colorspace` converts matrix and range end to end on a real sample.
///
/// The filter itself is verified bit-exactly against FFmpeg's yuv2yuv path in
/// `tests/fate/tests/fate_filter_colorspace.rs`. Through the CLI the frame is
/// decoded and re-encoded, so like the neighbouring filter tests the content
/// comparison to FFmpeg uses the documented mean-absolute-error tolerance
/// that covers codec rounding (the H.264 encoder runs at 50 Mbit/s).
#[test]
fn cli_vf_colorspace_works_end_to_end() {
    let Some(sample) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-colorspace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output_path = dir.join("colorspace.mp4");

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-hide_banner", "-v", "error", "-i"])
        .arg(&sample)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "colorspace=space=bt709:range=tv:ispace=smpte170m:irange=tv",
            "-c:v",
            "h264",
            "-b:v",
            "50M",
            "-y",
        ])
        .arg(&output_path)
        .status()
        .unwrap();
    assert!(status.success(), "oxmpeg-cli failed");

    let frame = decode_first_video_frame(&output_path);
    let ours = frame_yuv420p_bytes(&frame);

    // `fast=1` isolates the yuv2yuv path this port implements; matching
    // primaries/trc keep FFmpeg's RGB pipeline a pass-through.
    let chain = "colorspace=fast=1:ispace=smpte170m:irange=tv:iprimaries=bt709:itrc=bt709:\
                 space=bt709:range=tv:primaries=bt709:trc=bt709";
    let Some(reference) = ffmpeg_reference_yuv420p(&sample, chain) else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    assert_eq!(ours.len(), reference.len(), "frame sizes differ");
    let mae = mean_abs_diff(&ours, &reference);
    eprintln!("-vf colorspace mean abs diff vs ffmpeg: {mae:.3}");
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
// Metadata / chapter mapping resolution
// ---------------------------------------------------------------------------

fn metadata(pairs: &[(&str, &str)]) -> Metadata {
    let mut metadata = Metadata::new();
    for (key, value) in pairs {
        metadata.set(*key, *value);
    }
    metadata
}

fn test_stream(index: usize, media_type: MediaType, tags: &[(&str, &str)]) -> Stream {
    let params = CodecParameters::new(CodecId::None, media_type);
    let mut stream = Stream::new(index, params);
    stream.metadata = metadata(tags);
    stream
}

fn test_chapter(id: i64, title: &str) -> Chapter {
    let mut chapter = Chapter::new(id, Rational::new(1, 1000), id * 1000, (id + 1) * 1000);
    chapter.set_title(title);
    chapter
}

/// Two inputs (global/stream/chapter tags) and one output audio stream taken
/// from the second input.
struct MappingFixture {
    in0_global: Metadata,
    in0_streams: Vec<Stream>,
    in0_chapters: Vec<Chapter>,
    in1_global: Metadata,
    in1_streams: Vec<Stream>,
    in1_chapters: Vec<Chapter>,
    outputs: Vec<Stream>,
}

impl MappingFixture {
    fn new() -> Self {
        Self {
            in0_global: metadata(&[("title", "A"), ("artist", "first")]),
            in0_streams: vec![test_stream(0, MediaType::Audio, &[("title", "streamA")])],
            in0_chapters: vec![test_chapter(0, "Intro")],
            in1_global: metadata(&[("title", "B"), ("album", "second")]),
            in1_streams: vec![test_stream(0, MediaType::Audio, &[("title", "streamB")])],
            in1_chapters: vec![test_chapter(5, "BIntro")],
            outputs: vec![test_stream(0, MediaType::Audio, &[])],
        }
    }

    fn resolve(&mut self, opts: &CliOptions) -> oxmpeg_core::Result<(Metadata, Vec<Chapter>)> {
        let inputs = [
            InputMetadataView {
                format: &self.in0_global,
                streams: &self.in0_streams,
                chapters: &self.in0_chapters,
            },
            InputMetadataView {
                format: &self.in1_global,
                streams: &self.in1_streams,
                chapters: &self.in1_chapters,
            },
        ];
        let sources = [StreamSource {
            output: 0,
            input_file: 1,
            input_stream: 0,
        }];
        resolve_output_metadata(opts, &inputs, &mut self.outputs, &sources)
    }
}

#[test]
fn metadata_defaults_copy_global_stream_and_chapters() {
    let opts = ok(&["-i", "a.mkv", "-i", "b.mkv", "out.mkv"]);
    let mut fixture = MappingFixture::new();
    let (global, chapters) = fixture.resolve(&opts).unwrap();

    // Global metadata comes from the first input, stream metadata from the
    // input stream the output stream was created from, chapters from the
    // first input that has them.
    assert_eq!(global.get("title"), Some("A"));
    assert_eq!(global.get("artist"), Some("first"));
    assert_eq!(fixture.outputs[0].metadata.get("title"), Some("streamB"));
    assert_eq!(chapters.len(), 1);
    assert_eq!(chapters[0].title(), Some("Intro"));
}

#[test]
fn map_metadata_selects_another_input() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_metadata",
        "1",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (global, chapters) = fixture.resolve(&opts).unwrap();

    // Only the global copy is remapped; stream metadata and chapters keep
    // their defaults (FFmpeg's metadata_global_manual flag).
    assert_eq!(global.get("title"), Some("B"));
    assert_eq!(global.get("album"), Some("second"));
    assert_eq!(global.get("artist"), None);
    assert_eq!(fixture.outputs[0].metadata.get("title"), Some("streamB"));
    assert_eq!(chapters[0].title(), Some("Intro"));
}

#[test]
fn map_metadata_minus_one_disables_every_copy() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_metadata",
        "-1",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (global, chapters) = fixture.resolve(&opts).unwrap();

    assert!(global.is_empty());
    assert!(fixture.outputs[0].metadata.is_empty());
    // Chapters are still copied, but without their metadata.
    assert_eq!(chapters.len(), 1);
    assert!(chapters[0].metadata.is_empty());
}

#[test]
fn map_metadata_stream_specifier_copies_per_stream() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_metadata:s:a:0",
        "0:s:a:0",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (global, _) = fixture.resolve(&opts).unwrap();

    // A stream-targeted map turns off the default stream copy, so the explicit
    // source (input 0's first audio stream) wins over the stream the output
    // was made from.
    assert_eq!(fixture.outputs[0].metadata.get("title"), Some("streamA"));
    // Its global side is untouched, so the first input still provides it.
    assert_eq!(global.get("title"), Some("A"));
}

#[test]
fn map_metadata_explicit_stream_map_wins_over_default_copy() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_metadata",
        "1",
        "-map_metadata:s:a:0",
        "0:s:a:0",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let _ = fixture.resolve(&opts).unwrap();
    // The explicit stream map copies input 0's tag; the default copy from the
    // second input must not overwrite it.
    assert_eq!(fixture.outputs[0].metadata.get("title"), Some("streamA"));
}

#[test]
fn map_chapters_selects_the_input() {
    let map_b = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_chapters",
        "1",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (_, chapters) = fixture.resolve(&map_b).unwrap();
    assert_eq!(chapters.len(), 1);
    assert_eq!(chapters[0].title(), Some("BIntro"));

    let drop = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_chapters",
        "-1",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (_, chapters) = fixture.resolve(&drop).unwrap();
    assert!(chapters.is_empty());

    let invalid = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_chapters",
        "7",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    assert!(fixture.resolve(&invalid).is_err());
}

#[test]
fn metadata_overrides_win_over_maps_and_later_wins() {
    let opts = ok(&[
        "-i",
        "a.mkv",
        "-i",
        "b.mkv",
        "-map_metadata",
        "1",
        "-metadata",
        "title=Override",
        "-metadata",
        "title=Later",
        "-metadata:s:a:0",
        "artist=StreamTag",
        "-metadata:c:0",
        "title=ChapterOverride",
        "out.mkv",
    ]);
    let mut fixture = MappingFixture::new();
    let (global, chapters) = fixture.resolve(&opts).unwrap();
    assert_eq!(global.get("title"), Some("Later"));
    assert_eq!(global.get("album"), Some("second"));
    assert_eq!(fixture.outputs[0].metadata.get("artist"), Some("StreamTag"));
    assert_eq!(chapters[0].title(), Some("ChapterOverride"));
}

#[test]
fn empty_metadata_value_removes_the_key() {
    let opts = ok(&["-i", "a.mkv", "-metadata", "title=", "out.mkv"]);
    let mut fixture = MappingFixture::new();
    let (global, _) = fixture.resolve(&opts).unwrap();
    assert_eq!(global.get("title"), None);
}

#[test]
fn metadata_maps_to_unknown_input_or_chapter_fail() {
    let bad_input = ok(&["-i", "a.mkv", "-map_metadata", "3", "out.mkv"]);
    let mut fixture = MappingFixture::new();
    assert!(fixture.resolve(&bad_input).is_err());

    let bad_chapter = ok(&["-i", "a.mkv", "-metadata:c:4", "title=x", "out.mkv"]);
    let mut fixture = MappingFixture::new();
    assert!(fixture.resolve(&bad_chapter).is_err());
}

// ---------------------------------------------------------------------------
// Issue #365: unimplemented FFmpeg options must not be silently swallowed
// as codec-private options.
// ---------------------------------------------------------------------------

/// Codec-private options that at least one encoder or adapter reads are
/// accepted and reach `EncoderBuilder::options` unchanged.
#[test]
fn known_codec_private_options_are_kept() {
    let cases = [
        (["-i", "in.mp4", "-qp", "23", "out.mp4"], "qp", "23"),
        (["-i", "in.mp4", "-crf", "23", "out.mp4"], "crf", "23"),
        (
            ["-i", "in.mp4", "-preset", "slow", "out.mp4"],
            "preset",
            "slow",
        ),
        (["-i", "in.mp4", "-gop", "10", "out.mp4"], "gop", "10"),
        (
            ["-i", "in.mp4", "-entropy", "cabac", "out.mp4"],
            "entropy",
            "cabac",
        ),
        (
            ["-i", "in.mp4", "-application", "audio", "out.opus"],
            "application",
            "audio",
        ),
        (
            ["-i", "in.mp4", "-frame_size", "480", "out.opus"],
            "frame_size",
            "480",
        ),
        (
            ["-i", "in.mp4", "-me_subpel", "0", "out.mp4"],
            "me_subpel",
            "0",
        ),
        (["-i", "in.mp4", "-loop", "4", "out.webp"], "loop", "4"),
        (
            ["-i", "in.mp4", "-loop_count", "4", "out.webp"],
            "loop_count",
            "4",
        ),
        (
            ["-i", "in.mp4", "-background", "000000", "out.webp"],
            "background",
            "000000",
        ),
        (
            ["-i", "in.mp4", "-ifo_palette", "0", "out.dvdsub"],
            "ifo_palette",
            "0",
        ),
        (
            ["-i", "in.mp4", "-palette", "1,2,3", "out.dvdsub"],
            "palette",
            "1,2,3",
        ),
    ];
    for (tokens, key, value) in cases {
        let opts = ok(&tokens);
        assert!(
            opts.codec_options
                .iter()
                .any(|(k, v)| k == key && v == value),
            "expected codec option {key}={value} in {tokens:?}, got {:?}",
            opts.codec_options
        );
    }
}

/// Typo / unknown options are rejected instead of being silently swallowed as
/// codec-private options.
#[test]
fn unknown_codec_option_is_rejected() {
    let msg = err(&["-i", "in.mp4", "-vff", "hflip", "out.mp4"]);
    assert!(msg.contains("vff"), "{msg}");

    let msg = err(&["-i", "in.mp4", "-bitexact", "out.mp4"]);
    assert!(msg.contains("bitexact"), "{msg}");
}

/// Known-but-unimplemented FFmpeg options fail with a message naming the
/// option instead of being silently ignored.
#[test]
fn unimplemented_ffmpeg_options_are_rejected() {
    for option in ["ac", "re", "progress", "itsoffset", "stream_loop", "aspect"] {
        let arg = format!("-{option}");
        let msg = err(&["-i", "in.mp4", &arg, "2", "out.mp4"]);
        assert!(
            msg.contains(option),
            "expected error to name {option}, got: {msg}"
        );
    }
}

/// `-ac 2` fails with a message naming the option rather than recording
/// `ac=2` as a no-op codec option.
#[test]
fn ac_is_rejected_named() {
    let msg = err(&["-i", "in.mp4", "-ac", "2", "out.wav"]);
    assert!(msg.contains("ac"), "{msg}");
    assert!(
        !msg.contains("ac=2"),
        "ac=2 must not be silently recorded: {msg}"
    );
}
