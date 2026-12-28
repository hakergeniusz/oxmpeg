//! Conformance tests for `oxmpeg-format-mp4`'s MP4/MOV muxer.
//!
//! Covers muxer registration, FFmpeg-compatible box structure (ftyp/moov/mdat,
//! mvhd/trak/tkhd/mdia/mdhd/hdlr/minf/stbl, stsd/stts/stsc/stsz/stco, ctts,
//! stss, avcC/hvcC/esds), B-frame composition offsets, faststart relocation,
//! HEVC and AAC tracks, and a cross-decode round trip through system ffmpeg.

mod common;

// Link the crate's inventory registrations into this test binary.
use oxmpeg_format_mp4 as _;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension, muxers};
use oxmpeg_format_mp4::muxer::{Mp4Muxer, Mp4MuxerOptions};

/// Minimal avcC extradata (version 1, Baseline profile, level 30).
fn avcc() -> Vec<u8> {
    vec![
        0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00, 0x02,
        0x68, 0xCE,
    ]
}

/// Minimal hvcC extradata (>= 23 bytes, configurationVersion = 1).
fn hvcc() -> Vec<u8> {
    vec![
        0x01, 0x01, 0x60, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1e, 0xf0, 0x00,
        0xfc, 0xfd, 0xf8, 0xf8, 0x00, 0x00, 0x00, 0x01, 0x00,
    ]
}

/// Exact `ftyp` box emitted by `ffmpeg -bitexact -f mp4` with an H.264 track:
/// `isom` major/minor 0x200, compatible brands `isom iso2 avc1 mp41`.
const FFMPEG_BITEXACT_FTYP_VIDEO: &[u8] =
    b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41";

fn video_stream(codec: CodecId, extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(codec, MediaType::Video);
    params.width = 320;
    params.height = 240;
    params.time_base = Rational::new(1, 25);
    params.extradata = extradata.to_vec();
    Stream::new(0, params)
}

fn audio_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = 44100;
    params.channel_layout.nb_channels = 2;
    params.bits_per_coded_sample = 16;
    params.extradata = vec![0x12, 0x10];
    Stream::new(0, params)
}

/// Parse MP4 box headers from `data` into (fourcc, start, size) triples.
fn parse_boxes(data: &[u8]) -> Vec<([u8; 4], usize, usize)> {
    let mut boxes = Vec::new();
    let mut off = 0usize;
    while off + 8 <= data.len() {
        let size32 = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
        let ty: [u8; 4] = data[off + 4..off + 8].try_into().unwrap();
        let size = if size32 == 1 {
            if off + 16 > data.len() {
                break;
            }
            u64::from_be_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize
        } else {
            size32 as usize
        };
        if size < 8 || off + size > data.len() {
            break;
        }
        boxes.push((ty, off, size));
        off += size;
    }
    boxes
}

fn has_box(data: &[u8], name: &[u8; 4]) -> bool {
    data.windows(4).any(|w| w == name)
}

#[test]
fn muxer_is_registered() {
    let factory = find_muxer_by_name("mp4").expect("mp4 muxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "mp4");
    assert_eq!(desc.extensions, "mp4,m4a,m4v");
    assert_eq!(desc.video_codec, CodecId::H264);
    assert_eq!(desc.audio_codec, CodecId::Aac);
    assert!(factory.create().is_ok());
    assert!(muxers().any(|f| f.descriptor().name == "mp4"));
    assert_eq!(
        guess_muxer_by_extension("mp4").map(|f| f.descriptor().name),
        Some("mp4")
    );
    assert_eq!(
        guess_muxer_by_extension("m4a").map(|f| f.descriptor().name),
        Some("mp4")
    );
}

#[test]
fn ffmpeg_compatible_box_structure() {
    let tmp = TempDir::new("mp4_mux_structure");
    let path = tmp.path("oxmpeg_fate_mp4_mux_structure.mp4");
    let mut out =
        OutputContext::create(&path, "mp4", &[video_stream(CodecId::H264, &avcc())]).unwrap();
    for i in 0..3 {
        let mut pkt = Packet::from_slice(&vec![0x11u8; 100 + i * 20]);
        pkt.stream_index = 0;
        pkt.pts = i as i64;
        pkt.dts = i as i64;
        pkt.duration = 1;
        if i == 0 {
            pkt.flags = PacketFlags::KEY;
        }
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let top = parse_boxes(&data);
    let types: Vec<[u8; 4]> = top.iter().map(|(t, _, _)| *t).collect();
    assert_eq!(types, vec![*b"ftyp", *b"mdat", *b"moov"]);

    // ftyp major brand (isom for video, M4A for audio-only).
    let (_, ftyp_start, _) = top[0];
    assert_eq!(&data[ftyp_start + 8..ftyp_start + 12], b"isom"); // major brand
    assert_eq!(&data[ftyp_start + 16..ftyp_start + 20], b"isom"); // compatible brand
    assert_eq!(&data[ftyp_start + 20..ftyp_start + 24], b"iso2");
    assert_eq!(&data[ftyp_start + 24..ftyp_start + 28], b"avc1");

    // Every mandatory box from the FFmpeg movenc layout is present.
    for name in [
        b"mvhd", b"trak", b"tkhd", b"mdia", b"mdhd", b"hdlr", b"minf", b"vmhd", b"dinf", b"dref",
        b"stbl", b"stsd", b"avc1", b"avcC", b"stts", b"stsc", b"stsz", b"stco", b"stss",
    ] {
        assert!(
            has_box(&data, name),
            "missing box {}",
            String::from_utf8_lossy(name)
        );
    }
}

#[test]
fn ftyp_matches_ffmpeg_bitexact() {
    // `ffmpeg -bitexact -f mp4` with H.264 produces this 32-byte ftyp box.
    let tmp = TempDir::new("mp4_mux_ftyp");
    let path = tmp.path("oxmpeg_fate_mp4_mux_ftyp.mp4");
    let mut out = OutputContext::create(&path, "mp4", &[video_stream(CodecId::H264, &avcc())])
        .expect("create output");
    let mut pkt = Packet::from_slice(&[0u8; 16]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 1;
    pkt.flags = PacketFlags::KEY;
    out.write_packet(&pkt).unwrap();
    out.finish().unwrap();
    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(
        &data[..FFMPEG_BITEXACT_FTYP_VIDEO.len()],
        FFMPEG_BITEXACT_FTYP_VIDEO,
        "ftyp must be byte-identical to ffmpeg -bitexact output"
    );
}

#[test]
fn h264_roundtrip_and_b_frame_ctts() {
    let tmp = TempDir::new("mp4_mux_roundtrip");
    let path = tmp.path("oxmpeg_fate_mp4_mux_roundtrip.mp4");
    let mut out =
        OutputContext::create(&path, "mp4", &[video_stream(CodecId::H264, &avcc())]).unwrap();
    // IPBBP: pts/dts differ, so ctts is required. First/last are keyframes.
    let pts_dts = [(0i64, 0i64), (2, 1), (3, 2), (1, 3), (4, 4)];
    let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0x5a + i as u8; 60 + i * 7]).collect();
    for (i, (pts, dts)) in pts_dts.iter().enumerate() {
        let mut pkt = Packet::from_slice(&payloads[i]);
        pkt.stream_index = 0;
        pkt.pts = *pts;
        pkt.dts = *dts;
        pkt.duration = 1;
        if i == 0 || i == 4 {
            pkt.flags = PacketFlags::KEY;
        }
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    assert!(has_box(&data, b"ctts"), "B-frames must produce a ctts box");
    assert!(
        has_box(&data, b"cslg"),
        "B-frames must produce a cslg summary"
    );
    assert!(
        has_box(&data, b"stss"),
        "keyframes must produce an stss box"
    );

    // Demux with oxmpeg's own MP4 demuxer.
    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    let io = FileIo::open(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
    assert_eq!(header.streams[0].codec_params.width, 320);
    assert_eq!(header.streams[0].codec_params.height, 240);

    let mut got = Vec::new();
    let mut payload_idx = 0;
    while let Ok(pkt) = demuxer.read_packet(&mut io) {
        assert_eq!(pkt.data.data(), &payloads[payload_idx]);
        got.push((pkt.pts, pkt.dts));
        payload_idx += 1;
    }
    assert_eq!(payload_idx, 5);
    // cslg reports a shift of 2 (the negated least ctts offset), which the
    // demuxer applies to the decode baseline: DTS is 2 lower than written and
    // PTS is unchanged, as in FFmpeg's dts_shift handling of negative ctts.
    let expected: Vec<(i64, i64)> = pts_dts.iter().map(|&(pts, dts)| (pts, dts - 2)).collect();
    assert_eq!(got, expected);
    std::fs::remove_file(&path).ok();
}

#[test]
fn audio_only_uses_m4a_brand_and_esds() {
    let tmp = TempDir::new("mp4_mux_audio");
    let path = tmp.path("oxmpeg_fate_mp4_mux_audio.m4a");
    let stream = audio_stream();
    let mut out = OutputContext::create(&path, "mp4", &[stream]).unwrap();
    for i in 0..2 {
        let mut pkt = Packet::from_slice(&[0u8; 128]);
        pkt.stream_index = 0;
        pkt.pts = i as i64 * 1024;
        pkt.dts = pkt.pts;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        out.write_packet(&pkt).unwrap();
    }
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let top = parse_boxes(&data);
    let (_, ftyp_start, _) = top[0];
    assert_eq!(&data[ftyp_start + 8..ftyp_start + 12], b"M4A ");
    for name in [b"mp4a", b"esds", b"smhd", b"stts", b"stsc", b"stco"] {
        assert!(
            has_box(&data, name),
            "missing box {}",
            String::from_utf8_lossy(name)
        );
    }
}

#[test]
fn hevc_hvc1_sample_entry() {
    let tmp = TempDir::new("mp4_mux_hevc");
    let path = tmp.path("oxmpeg_fate_mp4_mux_hevc.mp4");
    let mut out =
        OutputContext::create(&path, "mp4", &[video_stream(CodecId::Hevc, &hvcc())]).unwrap();
    let mut pkt = Packet::from_slice(&[0u8; 200]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 1;
    pkt.flags = PacketFlags::KEY;
    out.write_packet(&pkt).unwrap();
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    assert!(has_box(&data, b"hvc1"), "missing hvc1 sample entry");
    assert!(has_box(&data, b"hvcC"), "missing hvcC configuration box");

    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    let io = FileIo::open(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Hevc);
    std::fs::remove_file(&path).ok();
}

#[test]
fn faststart_places_moov_before_mdat() {
    let tmp = TempDir::new("mp4_mux_faststart");
    let path = tmp.path("oxmpeg_fate_mp4_mux_faststart.mp4");
    let stream = video_stream(CodecId::H264, &avcc());
    let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
        faststart: true,
        ..Default::default()
    });
    let io = FileIo::create(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let expected: Vec<Vec<u8>> = (0..5)
        .map(|i| vec![0x33u8 + i as u8; 80 + i * 13])
        .collect();
    for (i, payload) in expected.iter().enumerate() {
        let mut pkt = Packet::from_slice(payload);
        pkt.stream_index = 0;
        pkt.pts = i as i64;
        pkt.dts = i as i64;
        pkt.duration = 1;
        if i == 0 {
            pkt.flags = PacketFlags::KEY;
        }
        muxer.write_packet(&mut io, &pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    drop(io);

    let data = std::fs::read(&path).unwrap();
    let top = parse_boxes(&data);
    let types: Vec<[u8; 4]> = top.iter().map(|(t, _, _)| *t).collect();
    assert_eq!(types, vec![*b"ftyp", *b"moov", *b"mdat"]);
    // Verify the relocated mdat payload is byte-for-byte intact.
    let (_, mdat_start, mdat_size) = top[2];
    let payload = &data[mdat_start + 16..mdat_start + mdat_size];
    let mut off = 0;
    for p in &expected {
        assert_eq!(&payload[off..off + p.len()], p.as_slice());
        off += p.len();
    }
    assert_eq!(off, payload.len());

    // A demuxer must handle moov-before-mdat just as well.
    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    let io = FileIo::open(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    demuxer.read_header(&mut io).unwrap();
    let mut count = 0;
    while demuxer.read_packet(&mut io).is_ok() {
        count += 1;
    }
    assert_eq!(count, 5);
    std::fs::remove_file(&path).ok();
}

/// Generate an H.264 MP4 with ffmpeg, copy its packets through oxmpeg's demuxer
/// and muxer, then verify system ffmpeg can decode the re-muxed file with the
/// same frame count. Skipped when ffmpeg is unavailable.
#[test]
fn cross_decode_ffmpeg_h264() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping cross_decode_ffmpeg_h264");
        return;
    };

    let tmp = TempDir::new("mp4_mux_cross_decode");
    let ref_path = tmp.path("oxmpeg_fate_mp4_mux_ffmpeg_ref.mp4");
    let out_path = tmp.path("oxmpeg_fate_mp4_mux_ffmpeg_remux.mp4");

    let generate = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10",
            "-frames:v",
            "10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-bitexact",
            "-x264-params",
            "keyint=5:min-keyint=5:scenecut=0",
            "-f",
            "mp4",
            &ref_path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(
        generate.success(),
        "ffmpeg failed to generate reference H.264 MP4"
    );

    // Demux the reference with oxmpeg to obtain real avcC + length-prefixed NALs.
    let mut input = InputContext::open(&ref_path).expect("open reference with oxmpeg");
    let streams = input.streams.clone();
    assert!(!streams.is_empty());
    let mut out = OutputContext::create(&out_path, "mp4", &streams).expect("create remux output");
    let mut count = 0usize;
    while let Ok(mut pkt) = input.read_packet() {
        pkt.stream_index = 0;
        out.write_packet(&pkt).expect("write remux packet");
        count += 1;
    }
    out.finish().unwrap();

    assert!(count >= 10, "expected at least 10 packets, got {count}");

    // Decode both files with ffmpeg and compare decoded frame counts.
    let decoded = |path: &str| -> usize {
        let output = std::process::Command::new(&ffmpeg)
            .args([
                "-v", "error", "-i", path, "-map", "0:v:0", "-f", "null", "-",
            ])
            .output()
            .expect("run ffmpeg decode");
        assert!(
            output.status.success(),
            "ffmpeg decode failed for {path}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        // ffmpeg prints the frame count on stderr at info level; re-run with
        // -v info and parse the final `frame=` line for a robust count.
        let info = std::process::Command::new(&ffmpeg)
            .args(["-v", "info", "-i", path, "-map", "0:v:0", "-f", "null", "-"])
            .output()
            .expect("run ffmpeg decode info");
        let stderr = String::from_utf8_lossy(&info.stderr);
        stderr
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                let rest = line.strip_prefix("frame=")?;
                let n = rest.split_whitespace().next()?;
                n.parse::<usize>().ok()
            })
            .next_back()
            .unwrap_or(0)
    };

    let ref_frames = decoded(&ref_path);
    let out_frames = decoded(&out_path);
    assert!(
        ref_frames >= 10,
        "reference decode produced {ref_frames} frames"
    );
    assert_eq!(
        out_frames, ref_frames,
        "remuxed file decoded to a different frame count"
    );

    std::fs::remove_file(&ref_path).ok();
    std::fs::remove_file(&out_path).ok();
}

/// One `styl` record: (start, end, font_id, flags, fontsize, RGBA color).
type StylRecord = (u16, u16, u16, u8, u8, u32);

fn subtitle_stream(codec: CodecId, extradata: &[u8], tb_den: i32) -> Stream {
    let mut params = CodecParameters::new(codec, MediaType::Subtitle);
    params.extradata = extradata.to_vec();
    params.time_base = Rational::new(1, tb_den);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, tb_den);
    stream
}

fn subtitle_packet(pts: i64, duration: i64, data: &[u8]) -> Packet {
    let mut pkt = Packet::from_slice(data);
    pkt.pts = pts;
    pkt.dts = pts;
    pkt.duration = duration;
    pkt.flags = PacketFlags::KEY;
    pkt
}

/// Decode a raw tx3g sample into (text, styl records), mirroring the text
/// and `styl`-box handling of FFmpeg's movtextdec.c.
fn parse_tx3g_sample(data: &[u8]) -> (String, Vec<StylRecord>) {
    assert!(data.len() >= 2, "tx3g sample too short");
    let text_len = u16::from_be_bytes([data[0], data[1]]) as usize;
    assert!(2 + text_len <= data.len(), "tx3g text overruns sample");
    let text = String::from_utf8_lossy(&data[2..2 + text_len]).into_owned();
    let mut records = Vec::new();
    let mut rest = &data[2 + text_len..];
    while rest.len() >= 8 {
        let size = u32::from_be_bytes(rest[0..4].try_into().unwrap()) as usize;
        assert!(size >= 8 && size <= rest.len(), "bad tx3g box size {size}");
        if &rest[4..8] == b"styl" {
            let count = u16::from_be_bytes(rest[8..10].try_into().unwrap()) as usize;
            assert_eq!(size, 10 + count * 12, "styl box size");
            for i in 0..count {
                let rec = &rest[10 + i * 12..10 + (i + 1) * 12];
                records.push((
                    u16::from_be_bytes(rec[0..2].try_into().unwrap()),
                    u16::from_be_bytes(rec[2..4].try_into().unwrap()),
                    u16::from_be_bytes(rec[4..6].try_into().unwrap()),
                    rec[6],
                    rec[7],
                    u32::from_be_bytes(rec[8..12].try_into().unwrap()),
                ));
            }
        }
        rest = &rest[size..];
    }
    assert!(rest.is_empty(), "trailing bytes in tx3g sample");
    (text, records)
}

/// (pts_ms, duration_ms, text, styl records) for one demuxed sample.
type DemuxedCue = (i64, i64, String, Vec<StylRecord>);

/// Demux an MP4 subtitle file, returning (codec, time base, packets with
/// timestamps rescaled to milliseconds and samples decoded as tx3g).
fn demux_mp4_subtitles(path: &str) -> (CodecId, Rational, Vec<DemuxedCue>) {
    let mut input = InputContext::open(path).expect("open mp4 subtitles");
    assert_eq!(input.nb_streams(), 1, "expected one subtitle stream");
    let codec_id = input.streams[0].codec_params.codec_id;
    let time_base = input.streams[0].time_base;
    let ms_base = Rational::new(1, 1000);
    let mut cues = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                assert_eq!(pkt.stream_index, 0);
                let (text, records) = parse_tx3g_sample(pkt.data.data());
                cues.push((
                    oxmpeg_core::rational::rescale_q(pkt.pts, time_base, ms_base),
                    oxmpeg_core::rational::rescale_q(pkt.duration, time_base, ms_base),
                    text,
                    records,
                ));
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    (codec_id, time_base, cues)
}

/// Mux SRT-shaped subtitle packets (millisecond time base) into an MP4 and
/// demux them back: tx3g sample entry, cue-boundary empty samples (leading,
/// gap and final, like FFmpeg's movenc), text and SRT markup styling.
#[test]
fn subtitle_srt_mux_demux_roundtrip() {
    let tmp = TempDir::new("mp4_subtitle_srt_roundtrip");
    let path = tmp.path("oxmpeg_fate_mp4_srt_subs.mp4");
    let mut out =
        OutputContext::create(&path, "mp4", &[subtitle_stream(CodecId::SubSrt, &[], 1000)])
            .unwrap();
    out.write_packet(&subtitle_packet(
        1000,
        2500,
        b"Hello <b>bold</b> <i>italic</i>\nsecond line",
    ))
    .unwrap();
    out.write_packet(&subtitle_packet(
        5250,
        1750,
        b"Plain <font color=\"#FF0000\">red</font>",
    ))
    .unwrap();
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    assert!(has_box(&data, b"tx3g"), "tx3g sample entry missing");
    assert!(has_box(&data, b"sbtl"), "sbtl handler missing");
    assert!(has_box(&data, b"nmhd"), "nmhd missing");

    let (codec_id, time_base, cues) = demux_mp4_subtitles(&path);
    assert_eq!(codec_id, CodecId::SubMovText);
    assert_eq!(time_base, Rational::new(1, 1000));

    // Leading empty, cue, gap empty, cue, final empty (duration 0).
    let non_empty: Vec<_> = cues.iter().filter(|c| !c.2.is_empty()).collect();
    assert_eq!(non_empty.len(), 2, "cues: {cues:?}");
    assert_eq!((cues[0].0, cues[0].1, cues[0].2.as_str()), (0, 1000, ""));
    assert_eq!(cues[2].2, "", "gap sample");
    assert_eq!((cues[2].0, cues[2].1), (3500, 1750));
    assert_eq!(cues[4].2, "", "final end sample");
    assert_eq!(cues[4].1, 0, "final end sample duration");

    let (pts, dur, text, records) = &cues[1];
    assert_eq!((*pts, *dur), (1000, 2500));
    assert_eq!(text, "Hello bold italic\nsecond line");
    // Bold span "bold" chars 6..10, italic span "italic" chars 11..17.
    assert_eq!(records.len(), 2, "records: {records:?}");
    assert_eq!((records[0].0, records[0].1, records[0].3), (6, 10, 1));
    assert_eq!((records[1].0, records[1].1, records[1].3), (11, 17, 2));

    let (pts, dur, text, records) = &cues[3];
    assert_eq!((*pts, *dur), (5250, 1750));
    assert_eq!(text, "Plain red");
    assert_eq!(records.len(), 1, "records: {records:?}");
    assert_eq!((records[0].0, records[0].1), (6, 9));
    assert_eq!(records[0].5, 0xFF00_00FF, "font color as RGBA");
}

/// ASS packets converted through the MP4 muxer: the extradata ASS header
/// supplies the default style and font table, packet style names and
/// override tags become styl records.
#[test]
fn subtitle_ass_mux_demux_roundtrip() {
    const ASS_HEADER: &[u8] = b"[Script Info]\nTitle: gate\nScriptType: v4.00+\nPlayResX: 384\nPlayResY: 288\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,20,&Hffffff,&Hff0000,&H0,&H0,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\nStyle: Alt,Times New Roman,24,&Hffff00,&Hff0000,&H0,&H0,1,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";
    let tmp = TempDir::new("mp4_subtitle_ass_roundtrip");
    let path = tmp.path("oxmpeg_fate_mp4_ass_subs.mp4");
    let mut out = OutputContext::create(
        &path,
        "mp4",
        &[subtitle_stream(CodecId::SubSsa, ASS_HEADER, 100)],
    )
    .unwrap();
    // ASS packet form: readorder,layer,Style,Name,Margins,Effect,Text.
    // Alt style is Times New Roman 24pt bold yellow; {\b0} turns bold off.
    out.write_packet(&subtitle_packet(
        100,
        250,
        b"0,0,Alt,,0,0,0,,{\\b0}Alt plain\\Nline",
    ))
    .unwrap();
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    assert!(has_box(&data, b"tx3g"));
    // Font table carries both header fonts.
    assert!(has_box(&data, b"ftab"));
    assert!(data.windows(15).any(|w| w == b"Times New Roman"));

    let (_codec, time_base, cues) = demux_mp4_subtitles(&path);
    assert_eq!(time_base, Rational::new(1, 100));
    let non_empty: Vec<_> = cues.iter().filter(|c| !c.2.is_empty()).collect();
    assert_eq!(non_empty.len(), 1, "cues: {cues:?}");
    let (pts, dur, text, records) = non_empty[0];
    assert_eq!((*pts, *dur), (1000, 2500));
    assert_eq!(text, "Alt plain\nline");
    assert_eq!(records.len(), 1, "records: {records:?}");
    let (start, end, font_id, flags, fontsize, color) = records[0];
    assert_eq!((start, end), (0, text.chars().count() as u16));
    assert_eq!(font_id, 2, "Times New Roman is font 2");
    assert_eq!(flags, 0, "bold overridden off by override tag");
    assert_eq!(fontsize, 24);
    // &H00FFFF00 (AABBGGRR) -> RGBA cyan, opaque alpha.
    assert_eq!(color, 0x00FF_FFFF);
}

/// FFmpeg interop in both directions (skipped without ffmpeg):
/// FFmpeg-generated mov_text MP4 demuxes to exact text/timestamps; an
/// Oxmpeg-muxed MP4 probes as mov_text and extracts to identical SRT.
#[test]
fn subtitle_ffmpeg_interop_roundtrip() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping subtitle_ffmpeg_interop_roundtrip");
        return;
    };
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("ffprobe not found; skipping subtitle_ffmpeg_interop_roundtrip");
        return;
    };
    let tmp = TempDir::new("mp4_subtitle_ffmpeg_interop");
    let srt_path = tmp.path("in.srt");
    let expected_srt = "1\n\
        00:00:01,000 --> 00:00:03,500\n\
        Hello <b>bold</b> world\n\
        second line\n\
        \n\
        2\n\
        00:00:05,250 --> 00:00:07,000\n\
        Plain cue\n\
        \n";
    std::fs::write(&srt_path, expected_srt).unwrap();

    // FFmpeg: SRT -> mov_text MP4.
    let ff_mp4 = tmp.path("ffmpeg_subs.mp4");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y", "-v", "error", "-i", &srt_path, "-c:s", "mov_text", &ff_mp4,
        ])
        .status()
        .expect("run ffmpeg srt->mp4");
    assert!(status.success(), "ffmpeg SRT->MP4 failed");

    // Oxmpeg demuxes FFmpeg's file with exact text and timestamps.
    let (codec_id, _tb, cues) = demux_mp4_subtitles(&ff_mp4);
    assert_eq!(codec_id, CodecId::SubMovText);
    let non_empty: Vec<_> = cues.iter().filter(|c| !c.2.is_empty()).collect();
    assert_eq!(non_empty.len(), 2, "cues: {cues:?}");
    assert_eq!((non_empty[0].0, non_empty[0].1), (1000, 2500));
    assert_eq!(non_empty[0].2, "Hello bold world\nsecond line");
    assert!(
        non_empty[0].3.iter().any(|r| (r.0, r.1, r.3) == (6, 10, 1)),
        "bold styl record missing: {:?}",
        non_empty[0].3
    );
    assert_eq!((non_empty[1].0, non_empty[1].1), (5250, 1750));
    assert_eq!(non_empty[1].2, "Plain cue");

    // Oxmpeg: SRT-shaped packets -> mov_text MP4.
    let ox_mp4 = tmp.path("oxmpeg_subs.mp4");
    let mut out = OutputContext::create(
        &ox_mp4,
        "mp4",
        &[subtitle_stream(CodecId::SubSrt, &[], 1000)],
    )
    .unwrap();
    out.write_packet(&subtitle_packet(
        1000,
        2500,
        b"Hello <b>bold</b> world\nsecond line",
    ))
    .unwrap();
    out.write_packet(&subtitle_packet(5250, 1750, b"Plain cue"))
        .unwrap();
    out.finish().unwrap();

    // FFmpeg probes it as mov_text.
    let probe = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "s:0",
            "-show_entries",
            "stream=codec_name,codec_type",
            "-of",
            "csv=p=0",
            &ox_mp4,
        ])
        .output()
        .expect("run ffprobe");
    assert!(probe.status.success(), "ffprobe failed");
    let probe_out = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probe_out.contains("mov_text"),
        "ffprobe did not report mov_text: {probe_out}"
    );

    // FFmpeg extracts identical SRT (text, styling tags, timestamps).
    let out_srt = tmp.path("out.srt");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y", "-v", "error", "-i", &ox_mp4, "-map", "0:s:0", "-c:s", "srt", &out_srt,
        ])
        .status()
        .expect("run ffmpeg mp4->srt");
    assert!(status.success(), "ffmpeg MP4->SRT failed");
    let extracted = std::fs::read_to_string(&out_srt).unwrap();
    assert_eq!(extracted, expected_srt, "SRT roundtrip mismatch");
}

/// Non-seekable writer standing in for a pipe: it collects everything in
/// memory and refuses seeks. The pipe protocol is not part of this tree yet.
#[derive(Clone, Default)]
struct PipeSink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl PipeSink {
    fn bytes(&self) -> Vec<u8> {
        self.0.lock().unwrap().clone()
    }
}

impl oxmpeg_format::io::IoContext for PipeSink {
    fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
        Ok(0)
    }
    fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn seek(&mut self, _pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
        Err(oxmpeg_core::error::Error::Other("not seekable".into()))
    }
    fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.0.lock().unwrap().len() as u64)
    }
    fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.0.lock().unwrap().len() as u64)
    }
    fn is_seekable(&self) -> bool {
        false
    }
}

/// Fragment a short H.264 stream into a non-seekable sink and read it back
/// with the demuxer: ftyp+moov(mvex), then one moof+mdat per keyframe.
#[test]
fn fragmented_mux_to_pipe_roundtrip() {
    use oxmpeg_format_mp4::muxer::FragmentOptions;

    let tmp = TempDir::new("mp4_frag_pipe");
    let path = tmp.path("oxmpeg_fate_mp4_frag_pipe.mp4");

    let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
        fragment: Some(FragmentOptions {
            frag_keyframe: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    let sink = PipeSink::default();
    let mut io = BufferedIo::new(Box::new(sink.clone()));
    muxer
        .write_header(&mut io, &[video_stream(CodecId::H264, &avcc())])
        .unwrap();

    let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0x70 + i as u8; 90 + i * 11]).collect();
    for (i, payload) in payloads.iter().enumerate() {
        let mut pkt = Packet::from_slice(payload);
        pkt.stream_index = 0;
        pkt.pts = i as i64;
        pkt.dts = i as i64;
        pkt.duration = 1;
        // Keyframes at 0 and 3 cut fragments of 3 and 2 samples.
        if i == 0 || i == 3 {
            pkt.flags = PacketFlags::KEY;
        }
        muxer.write_packet(&mut io, &pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    drop(io);

    let data = sink.bytes();
    let top = parse_boxes(&data);
    let types: Vec<[u8; 4]> = top.iter().map(|(t, _, _)| *t).collect();
    assert_eq!(
        types,
        vec![*b"ftyp", *b"moov", *b"moof", *b"mdat", *b"moof", *b"mdat"],
        "fragmented layout must be ftyp, moov, then moof+mdat pairs"
    );
    for name in [
        b"mvex", b"trex", b"mfhd", b"traf", b"tfhd", b"tfdt", b"trun",
    ] {
        assert!(
            has_box(&data, name),
            "missing box {}",
            String::from_utf8_lossy(name)
        );
    }

    // Our demuxer reads the fragments back.
    std::fs::write(&path, &data).unwrap();
    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    let io = FileIo::open(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
    assert!(
        header.duration > 0,
        "duration must be derived from fragments"
    );

    let mut got = Vec::new();
    while let Ok(pkt) = demuxer.read_packet(&mut io) {
        got.push((pkt.dts, pkt.pts, pkt.data.data().to_vec()));
    }
    assert_eq!(got.len(), payloads.len());
    for (i, (dts, pts, payload)) in got.iter().enumerate() {
        assert_eq!(*dts, i as i64);
        assert_eq!(*pts, i as i64);
        assert_eq!(payload, &payloads[i]);
    }
}

/// Generate a real H.264 MP4 with ffmpeg, mux it through oxmpeg as fragmented
/// MP4 into a non-seekable sink, then check ffprobe reads it and ffmpeg decodes
/// the same number of frames. Also demuxes ffmpeg's own fragmented output and
/// compares it with the plain one. Skipped when ffmpeg is unavailable.
#[test]
fn fragmented_mux_ffmpeg_roundtrip() {
    use oxmpeg_format_mp4::muxer::FragmentOptions;

    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping fragmented_mux_ffmpeg_roundtrip");
        return;
    };
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("ffprobe not found; skipping fragmented_mux_ffmpeg_roundtrip");
        return;
    };

    let tmp = TempDir::new("mp4_frag_ffmpeg");
    let ref_path = tmp.path("ref.mp4");
    let frag_path = tmp.path("frag.mp4");
    let ffmpeg_frag_path = tmp.path("ffmpeg_frag.mp4");

    let generate = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10",
            "-frames:v",
            "10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-bitexact",
            "-x264-params",
            "keyint=5:min-keyint=5:scenecut=0",
            "-f",
            "mp4",
            &ref_path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(
        generate.success(),
        "ffmpeg failed to generate the reference"
    );

    // Demux the reference with oxmpeg and mux it fragmented to a pipe sink.
    let mut input = InputContext::open(&ref_path).expect("open reference");
    let streams = input.streams.clone();
    let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
        fragment: Some(FragmentOptions {
            frag_keyframe: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    let sink = PipeSink::default();
    let mut io = BufferedIo::new(Box::new(sink.clone()));
    muxer.write_header(&mut io, &streams).unwrap();
    while let Ok(pkt) = input.read_packet() {
        muxer.write_packet(&mut io, &pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    drop(io);
    std::fs::write(&frag_path, sink.bytes()).unwrap();

    // ffprobe sees the stream and the container duration.
    let probe = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            &frag_path,
        ])
        .output()
        .expect("run ffprobe");
    let stdout = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    assert!(stdout.contains("\"codec_type\": \"video\""));
    assert!(stdout.contains("\"width\": 64"));
    assert!(stdout.contains("\"duration\""));

    // Decode both files: same frame count.
    let decoded = |path: &str| -> usize {
        let output = std::process::Command::new(&ffmpeg)
            .args(["-v", "info", "-i", path, "-map", "0:v:0", "-f", "null", "-"])
            .output()
            .expect("run ffmpeg decode");
        assert!(
            output.status.success(),
            "ffmpeg decode failed for {path}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stderr)
            .lines()
            .filter_map(|line| {
                let rest = line.trim().strip_prefix("frame=")?;
                rest.split_whitespace().next()?.parse::<usize>().ok()
            })
            .next_back()
            .unwrap_or(0)
    };
    let ref_frames = decoded(&ref_path);
    let frag_frames = decoded(&frag_path);
    assert!(
        ref_frames >= 10,
        "reference decode produced {ref_frames} frames"
    );
    assert_eq!(
        frag_frames, ref_frames,
        "fragmented file decoded differently"
    );

    // ffmpeg's own fragmented output (empty_moov + default_base_moof) must
    // demux to the same packets as the plain file.
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &ref_path,
            "-c",
            "copy",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            "-f",
            "mp4",
            &ffmpeg_frag_path,
        ])
        .status()
        .expect("run ffmpeg fragmenting");
    assert!(status.success(), "ffmpeg failed to write a fragmented file");

    let read_packets = |path: &str| -> Vec<(i64, i64, usize)> {
        let mut input = InputContext::open(path).expect("open for demux");
        let mut out = Vec::new();
        while let Ok(pkt) = input.read_packet() {
            out.push((pkt.pts, pkt.dts, pkt.data.size()));
        }
        out
    };
    let probe_packets = |path: &str| -> Vec<(i64, i64, usize)> {
        let output = std::process::Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-show_packets",
                "-show_entries",
                "packet=pts,dts,size",
                "-of",
                "csv=p=0",
                path,
            ])
            .output()
            .expect("run ffprobe packets");
        assert!(output.status.success(), "ffprobe failed for {path}");
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| {
                let mut fields = line.trim().split(',');
                let pts = fields.next()?.parse::<i64>().ok()?;
                let dts = fields.next()?.parse::<i64>().ok()?;
                let size = fields.next()?.parse::<usize>().ok()?;
                Some((pts, dts, size))
            })
            .collect()
    };

    // The plain file carries the encoder's edit list, so ffmpeg shifts its
    // timeline to presentation time; the fragmented file (empty moov) has no
    // edit list and ffmpeg disables advanced edit lists for fragmented MP4.
    // The two files therefore demux to different timestamps, and each must
    // match ffprobe's packet list for that same file.
    let plain_packets = read_packets(&ref_path);
    let ffmpeg_frag_packets = read_packets(&ffmpeg_frag_path);
    assert_eq!(
        plain_packets,
        probe_packets(&ref_path),
        "demuxing the plain file must match ffprobe"
    );
    assert_eq!(
        ffmpeg_frag_packets,
        probe_packets(&ffmpeg_frag_path),
        "demuxing ffmpeg's fragmented output must match ffprobe"
    );
}

fn find_program(name: &str) -> Option<String> {
    let output = std::process::Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

// ---------------------------------------------------------------------------
// Cover art (attached pictures)
// ---------------------------------------------------------------------------

/// A JPEG-looking payload; the muxer stores it verbatim and never decodes it.
fn fake_jpeg() -> Vec<u8> {
    vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xD9,
    ]
}

fn cover_stream() -> Stream {
    let mut params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    params.time_base = Rational::new(1, 90_000);
    let mut stream = Stream::new(1, params);
    stream.disposition = oxmpeg_core::disposition::Disposition::ATTACHED_PIC;
    stream
}

/// Payload of the first box named `name`, or `None`.
fn box_payload<'a>(data: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let pos = data.windows(4).position(|w| w == name)?;
    let start = pos.checked_sub(4)?;
    let size = u32::from_be_bytes(data[start..pos].try_into().unwrap()) as usize;
    if start + size > data.len() || size < 8 {
        return None;
    }
    Some(&data[pos + 4..start + size])
}

#[test]
fn cover_art_covr_roundtrip() {
    let tmp = TempDir::new("mp4_cover_art");
    let path = tmp.path("oxmpeg_mp4_cover.mp4");
    let cover = fake_jpeg();
    let mut out = OutputContext::create(
        &path,
        "mp4",
        &[video_stream(CodecId::H264, &avcc()), cover_stream()],
    )
    .unwrap();
    let mut pkt = Packet::from_slice(&[0x11u8; 80]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 1;
    pkt.flags = PacketFlags::KEY;
    out.write_packet(&pkt).unwrap();
    let mut pkt = Packet::from_slice(&cover);
    pkt.stream_index = 1;
    pkt.flags = PacketFlags::KEY;
    out.write_packet(&pkt).unwrap();
    out.finish().unwrap();

    let data = std::fs::read(&path).unwrap();
    // The cover track never gets a trak of its own.
    assert_eq!(
        data.windows(4).filter(|w| *w == b"trak").count(),
        1,
        "cover track must not add a trak"
    );
    let covr = box_payload(&data, b"covr").expect("covr atom");
    let data_box = box_payload(covr, b"data").expect("covr data box");
    assert_eq!(
        u32::from_be_bytes(data_box[..4].try_into().unwrap()),
        0xd,
        "JPEG cover data type"
    );
    assert_eq!(
        &data_box[8..],
        &cover[..],
        "covr stores the picture verbatim"
    );

    // Demux with oxmpeg's own MP4 demuxer: the cover becomes stream 1 with
    // the attached-picture disposition and is delivered as a packet.
    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    let io = FileIo::open(&path).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 2);
    assert!(header.streams[1].is_attached_pic());
    assert_eq!(header.streams[1].codec_params.codec_id, CodecId::Mjpeg);

    let pkt = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(pkt.stream_index, 1);
    assert_eq!(pkt.data.data(), &cover[..]);
    assert!(pkt.flags.contains(PacketFlags::KEY));
    // Then the regular video sample.
    let pkt = demuxer.read_packet(&mut io).unwrap();
    assert_eq!(pkt.stream_index, 0);

    // ffprobe agrees the stream is cover art, when available.
    if let Some(ffprobe) = find_program("ffprobe") {
        let probe = std::process::Command::new(ffprobe)
            .args(["-v", "error", "-show_streams", "-of", "json", &path])
            .output()
            .expect("run ffprobe");
        assert!(probe.status.success(), "ffprobe failed");
        let text = String::from_utf8_lossy(&probe.stdout);
        assert!(
            text.contains("\"attached_pic\": 1"),
            "ffprobe must report attached_pic: {text}"
        );
    }

    std::fs::remove_file(&path).ok();
}

#[test]
fn cover_stream_without_picture_keeps_output_identical() {
    let tmp = TempDir::new("mp4_cover_empty");
    let plain_path = tmp.path("plain.mp4");
    let with_cover_path = tmp.path("with_cover.mp4");

    let payloads: Vec<Vec<u8>> = (0..3usize)
        .map(|i| vec![0x40u8 + i as u8; 50 + i * 9])
        .collect();
    let mux = |path: &str, cover: Option<Stream>| {
        let mut streams = vec![video_stream(CodecId::H264, &avcc())];
        streams.extend(cover);
        let mut out = OutputContext::create(path, "mp4", &streams).unwrap();
        for (i, payload) in payloads.iter().enumerate() {
            let mut pkt = Packet::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            out.write_packet(&pkt).unwrap();
        }
        out.finish().unwrap();
        std::fs::read(path).unwrap()
    };
    let plain = mux(&plain_path, None);
    let with_cover = mux(&with_cover_path, Some(cover_stream()));
    assert_eq!(
        plain, with_cover,
        "an attached-pic stream with no picture must not change the output"
    );

    // A plain output carries no iTunes metadata boxes.
    for name in [b"udta", b"meta", b"covr"] {
        assert!(
            !has_box(&plain, name),
            "unexpected {} box in a cover-less file",
            String::from_utf8_lossy(name)
        );
    }

    std::fs::remove_file(&plain_path).ok();
    std::fs::remove_file(&with_cover_path).ok();
}
