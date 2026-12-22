//! Conformance test for AAC priming trim in MP4.
//!
//! FFmpeg's mov demuxer turns the edit list into AV_PKT_DATA_SKIP_SAMPLES
//! (priming + discard padding) and the generic decode layer applies it. The
//! oxmpeg MP4 demuxer maps the edit list onto packet trim fields, which the
//! native AAC decoder honours. The decoded sample count must match FFmpeg's.

mod common;

use oxmpeg_codec_aac as _;
use oxmpeg_format_adts as _;
use oxmpeg_format_mp4 as _;

use std::path::Path;
use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

fn find_program(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

fn generate(ffmpeg: &str, path: &str) {
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to generate {path}");
}

/// Encode 1 s with the native AAC encoder, mux it into MP4 and check that the
/// edit list makes both decoders return exactly the input length.
#[test]
fn aac_mp4_muxed_by_oxmpeg_decodes_to_input_length() {
    use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::frame::{Frame, FramePlane};
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_encoder_aac::AacEncoder;
    use oxmpeg_format::demuxer::Stream;
    use oxmpeg_format::io::{BufferedIo, FileIo};
    use oxmpeg_format::muxer::Muxer;
    use oxmpeg_format_mp4::muxer::Mp4Muxer;

    const RATE: u32 = 44_100;

    let tmp = TempDir::new("aac_mp4_editlist");
    let path = tmp.path("oxmpeg.m4a");

    // 1 s of a 440 Hz sine, the encoder's only supported rate.
    let samples: Vec<f32> = (0..RATE)
        .map(|i| (440.0 * i as f32 * std::f32::consts::TAU / RATE as f32).sin() * 0.5)
        .collect();

    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::mono();
    b.bit_rate = 128_000;
    let mut enc = AacEncoder::new(&b).expect("open AAC encoder");

    let mut params = oxmpeg_codec::decoder::CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = RATE;
    params.sample_format = SampleFormat::Fltp;
    params.channel_layout = ChannelLayout::mono();
    params.extradata = enc.extradata().expect("AAC encoder exposes ASC extradata");

    let mut muxer = Mp4Muxer::new();
    let mut io = BufferedIo::new(Box::new(FileIo::create(&path).expect("create output")));
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .expect("mux header");

    for chunk in samples.chunks(1024) {
        let mut frame = Frame::new_audio(
            chunk.len() as u32,
            SampleFormat::Fltp,
            RATE,
            ChannelLayout::mono(),
        );
        let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_ne_bytes()).collect();
        frame.audio_mut().unwrap().planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
        enc.send_frame(Some(&frame)).expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            muxer.write_packet(&mut io, &pkt).expect("write packet");
        }
    }
    enc.send_frame(None).expect("drain encoder");
    while let Ok(pkt) = enc.receive_packet() {
        muxer.write_packet(&mut io, &pkt).expect("write packet");
    }
    muxer.write_trailer(&mut io).expect("mux trailer");
    io.flush().unwrap();
    drop(io);

    // Our demuxer maps the edit list onto packet trims and the native AAC
    // decoder honours them: exactly the input length remains.
    let (decoded, trim_start, trim_end) = oxmpeg_decoded_samples(Path::new(&path));
    assert_eq!(trim_start, 0, "no priming delay in this encoder");
    assert!(trim_end > 0, "tail padding trimmed by the edit list");
    assert_eq!(decoded, u64::from(RATE), "exactly one second decoded");

    // FFmpeg reads the same edit list.
    if let Some(ffmpeg) = find_program("ffmpeg") {
        common::require_interop_ffmpeg(&ffmpeg);
        assert_eq!(
            ffmpeg_decoded_samples(&ffmpeg, Path::new(&path)),
            u64::from(RATE),
            "FFmpeg must decode exactly one second"
        );
    }
    if let Some(ffprobe) = find_program("ffprobe") {
        common::require_interop_ffmpeg(&ffprobe);
        let out = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                &path,
            ])
            .output()
            .expect("run ffprobe");
        assert!(out.status.success(), "ffprobe failed");
        let duration: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
        assert!(
            (duration - 1.0).abs() < 0.05,
            "ffprobe duration {duration}, expected 1 s"
        );
    }
}

fn oxmpeg_decoded_samples(path: &Path) -> (u64, u64, u64) {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = input.stream(0).unwrap().codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().unwrap();

    let (mut samples, mut trim_start, mut trim_end) = (0u64, 0u64, 0u64);
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                trim_start += u64::from(pkt.trim_start);
                trim_end += u64::from(pkt.trim_end);
                decoder.send_packet(Some(&pkt)).unwrap();
                while let Ok(frame) = decoder.receive_frame() {
                    samples += u64::from(frame.audio().unwrap().nb_samples);
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    decoder.send_packet(None).unwrap();
    while let Ok(frame) = decoder.receive_frame() {
        samples += u64::from(frame.audio().unwrap().nb_samples);
    }
    (samples, trim_start, trim_end)
}

fn ffmpeg_decoded_samples(ffmpeg: &str, path: &Path) -> u64 {
    let output = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .expect("run ffmpeg decode");
    assert!(output.status.success(), "ffmpeg decode failed");
    // Mono 16-bit output.
    output.stdout.len() as u64 / 2
}

#[test]
fn aac_mp4_priming_is_trimmed() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping aac_mp4_priming_is_trimmed");
        return;
    };
    common::require_interop_ffmpeg(&ffmpeg);
    let tmp = TempDir::new("aac_priming");
    let path = tmp.path("aac.mp4");
    generate(&ffmpeg, &path);

    let (samples, trim_start, trim_end) = oxmpeg_decoded_samples(Path::new(&path));

    // The edit list must be visible as packet trims: AAC priming is 1024
    // samples, and the last frame carries some padding.
    assert_eq!(trim_start, 1024, "priming trim from the edit list");
    assert!(trim_end > 0, "padding trim from the edit list");

    let reference = ffmpeg_decoded_samples(&ffmpeg, Path::new(&path));
    let diff = samples.abs_diff(reference);
    assert!(
        diff <= 1024,
        "decoded {samples} samples, FFmpeg {reference} (diff {diff} > one AAC frame)"
    );
}

/// FAAC writes a `libfaac x.y` string into the fill element of the first
/// ADTS frame. FFmpeg's `decode_fill` treats that as one AAC frame of
/// encoder priming (`avci->skip_samples = 1024`), and `discard_samples`
/// drops it from the output.
#[test]
fn aac_adts_libfaac_priming_is_trimmed() {
    let Some(sample) = oxmpeg_fate::fate_sample("aac/ct_faac-adts.aac") else {
        eprintln!("SKIP: aac/ct_faac-adts.aac not available (set FATE_SUITE)");
        return;
    };

    let (samples, trim_start, trim_end) = oxmpeg_decoded_samples(&sample);

    // No container metadata: the trim comes from the bitstream itself.
    assert_eq!((trim_start, trim_end), (0, 0));
    // The sample has 861 ADTS frames of 1024 per-channel samples; FFmpeg
    // n9.1 decodes 860 of them after trimming the libfaac priming frame.
    assert_eq!(
        samples, 880_640,
        "one libfaac priming frame must be trimmed"
    );
}
