//! Vorbis encode gate: audiogen WAV -> Vorbis encoder adapter -> Ogg mux ->
//! decode with symphonia and FFmpeg, then compare the decoded PCM.
//!
//! Vorbis is lossy, so the gate checks two independent things:
//! 1. both decoders of the same Ogg stream agree (catches a corrupt bitstream),
//! 2. each decoder still resembles the source signal (catches a broken encode).
//!
//! The SNR floors below were measured first on this machine and then rounded
//! down with margin; they are not guesses.

use std::process::Command;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

// Keep all registrations linked into the test binary.
use oxmpeg_codec_pcm as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_wav as _;
use oxmpeg_symphonia as _;
use oxmpeg_vorbis_enc as _;

const SAMPLE_RATE: u32 = 44_100;
const CHANNELS: usize = 2;

/// Measured 10.1 dB (symphonia) / 10.0 dB (FFmpeg) against the source.
const SOURCE_SNR_FLOOR_DB: f64 = 6.0;
/// Measured 29.7 dB between symphonia and FFmpeg on the same stream.
const DECODER_SNR_FLOOR_DB: f64 = 20.0;

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-fate-vorbis-encode-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn generate_wav(path: &std::path::Path) {
    let status = Command::new(env!("CARGO_BIN_EXE_oxmpeg-audiogen"))
        .arg(path.to_str().unwrap())
        .arg(SAMPLE_RATE.to_string())
        .arg(CHANNELS.to_string())
        .status()
        .expect("failed to run oxmpeg-audiogen");
    assert!(status.success(), "audiogen failed");
}

/// Convert one decoded audio frame into interleaved f32 samples.
fn frame_to_f32(audio: &oxmpeg_core::frame::AudioFrameData) -> Vec<f32> {
    use oxmpeg_core::sample_format::SampleFormat;
    let channels = audio.channel_layout.nb_channels.max(1) as usize;
    let nb = audio.nb_samples as usize;
    let plane_bytes = |index: usize| -> &[u8] {
        let plane = &audio.planes[index];
        &plane.buffer.data()[plane.offset..]
    };
    match audio.format {
        SampleFormat::S16 => plane_bytes(0)
            .chunks_exact(2)
            .take(nb * channels)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        SampleFormat::S32 => plane_bytes(0)
            .chunks_exact(4)
            .take(nb * channels)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2147483648.0)
            .collect(),
        SampleFormat::Flt => plane_bytes(0)
            .chunks_exact(4)
            .take(nb * channels)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        SampleFormat::Dbl => plane_bytes(0)
            .chunks_exact(8)
            .take(nb * channels)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        SampleFormat::Fltp | SampleFormat::Dblp => {
            let mut out = vec![0.0f32; nb * channels];
            let width = if audio.format == SampleFormat::Fltp {
                4
            } else {
                8
            };
            for (ch, plane) in audio.planes.iter().take(channels).enumerate() {
                let bytes = &plane.buffer.data()[plane.offset..];
                for (i, s) in bytes.chunks_exact(width).take(nb).enumerate() {
                    out[i * channels + ch] = if width == 4 {
                        f32::from_le_bytes([s[0], s[1], s[2], s[3]])
                    } else {
                        f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32
                    };
                }
            }
            out
        }
        other => panic!("unsupported decoded sample format {other:?}"),
    }
}

/// Decode every packet of `input` and return interleaved f32 samples.
fn decode_to_f32(path: &str) -> Vec<f32> {
    let mut ctx = InputContext::open(path).unwrap();
    let params = ctx.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    let mut out = Vec::new();
    let mut drain = |decoder: &mut dyn oxmpeg_codec::decoder::Decoder| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let Some(audio) = frame.audio() {
                    out.extend(frame_to_f32(audio));
                }
            }
            Err(Error::Again) => break,
            Err(Error::Eof) => break,
            Err(e) => panic!("decode error: {e}"),
        }
    };
    loop {
        match ctx.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).unwrap();
                drain(&mut *decoder);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).unwrap();
    drain(&mut *decoder);
    out
}

/// Decode with FFmpeg. `decoder` selects a specific decoder (e.g. libvorbis).
fn ffmpeg_decode_f32(path: &str, decoder: &str) -> Option<Vec<u8>> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-c:a",
            decoder,
            "-i",
            path,
            "-f",
            "f32le",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            &CHANNELS.to_string(),
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg -c:a {decoder} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(output.stdout)
}

fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn compute_snr_f32(reference: &[f32], test: &[f32]) -> (f64, f64) {
    let n = reference.len().min(test.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut signal_power = 0.0_f64;
    let mut noise_power = 0.0_f64;
    let mut max_err = 0.0_f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let t = test[i] as f64;
        signal_power += r * r;
        let err = (r - t).abs();
        noise_power += err * err;
        max_err = max_err.max(err);
    }
    signal_power /= n as f64;
    noise_power /= n as f64;
    let snr = if noise_power > 0.0 && signal_power > 0.0 {
        10.0 * (signal_power / noise_power).log10()
    } else if noise_power == 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (snr, max_err)
}

/// Best alignment offset of `test` against `reference` by normalized
/// cross-correlation. The window starts after the first second so the silence
/// and fade-in at the beginning do not dominate the score.
fn find_alignment_offset(reference: &[f32], test: &[f32], max_offset: usize) -> usize {
    let start = (SAMPLE_RATE as usize * CHANNELS).min(reference.len() / 4);
    let window = 4000
        .min(reference.len() - start)
        .min(test.len().saturating_sub(start));
    if window == 0 {
        return 0;
    }
    let mut best_offset = 0;
    let mut best_score = f64::NEG_INFINITY;
    let search = max_offset.min(test.len() - start - window);
    for offset in 0..=search {
        let mut dot = 0.0f64;
        let mut norm = 0.0f64;
        for i in 0..window {
            let b = test[start + offset + i] as f64;
            dot += reference[start + i] as f64 * b;
            norm += b * b;
        }
        let score = dot / norm.sqrt().max(1e-30);
        if score > best_score {
            best_score = score;
            best_offset = offset;
        }
    }
    best_offset
}

fn aligned_snr(reference: &[f32], test: &[f32], max_offset: usize) -> (f64, f64, usize) {
    let offset = find_alignment_offset(reference, test, max_offset);
    let compare_len = reference.len().min(test.len() - offset);
    let (snr, max_err) = compute_snr_f32(
        &reference[..compare_len],
        &test[offset..offset + compare_len],
    );
    (snr, max_err, offset)
}

/// Encode the WAV at `wav` into an Ogg Vorbis file at `ogg`.
/// Returns the encoder's audio packet payloads.
fn encode_wav_to_ogg(wav: &str, ogg: &str) -> Vec<Vec<u8>> {
    let mut input = InputContext::open(wav).unwrap();
    let params = input.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params.clone()).open().unwrap();

    let mut builder = EncoderBuilder::new(CodecId::Vorbis, MediaType::Audio);
    builder.sample_rate = SAMPLE_RATE;
    builder.channel_layout = params.channel_layout.clone();
    builder.sample_format = params.sample_format;
    builder.time_base = Rational::new(1, SAMPLE_RATE as i32);
    let mut encoder = oxmpeg_codec::registry::find_encoder(CodecId::Vorbis)
        .expect("Vorbis encoder registered")
        .create(builder)
        .expect("Vorbis encoder opens");

    let mut packets = Vec::new();
    let drain_encoder = |encoder: &mut Box<dyn oxmpeg_codec::encoder::Encoder>,
                         packets: &mut Vec<oxmpeg_core::packet::Packet>| loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Again) => break,
            Err(Error::Eof) => break,
            Err(e) => panic!("encoder error: {e}"),
        }
    };
    let feed = |frame: &oxmpeg_core::frame::Frame,
                encoder: &mut Box<dyn oxmpeg_codec::encoder::Encoder>,
                packets: &mut Vec<oxmpeg_core::packet::Packet>| {
        encoder.send_frame(Some(frame)).unwrap();
        drain_encoder(encoder, packets);
    };

    loop {
        match input.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).unwrap();
                loop {
                    match decoder.receive_frame() {
                        Ok(frame) => feed(&frame, &mut encoder, &mut packets),
                        Err(Error::Again | Error::Eof) => break,
                        Err(e) => panic!("decode error: {e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).unwrap();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => feed(&frame, &mut encoder, &mut packets),
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("decode drain error: {e}"),
        }
    }
    encoder.send_frame(None).unwrap();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof) => break,
            Err(Error::Again) => break,
            Err(e) => panic!("encoder drain error: {e}"),
        }
    }

    let extradata = encoder.extradata().expect("Xiph-laced Vorbis headers");
    let mut stream_params =
        oxmpeg_codec::decoder::CodecParameters::new(CodecId::Vorbis, MediaType::Audio);
    stream_params.sample_rate = SAMPLE_RATE;
    stream_params.channel_layout = params.channel_layout.clone();
    stream_params.extradata = extradata;
    let mut stream = Stream::new(0, stream_params);
    stream.time_base = Rational::new(1, SAMPLE_RATE as i32);
    let mut output = OutputContext::create(ogg, "ogg", &[stream]).unwrap();
    let payloads: Vec<Vec<u8>> = packets.iter().map(|p| p.data.data().to_vec()).collect();
    for pkt in packets {
        output.write_packet(&pkt).unwrap();
    }
    output.finish().unwrap();
    payloads
}

#[test]
fn test_vorbis_encode_ogg_roundtrip() {
    let dir = tmp_dir("roundtrip");
    let wav = dir.join("source.wav");
    let ogg = dir.join("encoded.ogg");
    generate_wav(&wav);
    let encoded_packets = encode_wav_to_ogg(wav.to_str().unwrap(), ogg.to_str().unwrap());
    assert!(!encoded_packets.is_empty(), "encoder emitted no packets");

    // The Ogg muxer must preserve every encoded packet byte-for-byte.
    let mut demuxed = Vec::new();
    {
        let mut ctx = InputContext::open(ogg.to_str().unwrap()).unwrap();
        loop {
            match ctx.read_packet() {
                Ok(pkt) => demuxed.push(pkt.data.data().to_vec()),
                Err(Error::Eof) => break,
                Err(e) => panic!("demux error: {e}"),
            }
        }
    }
    assert_eq!(
        demuxed.len(),
        encoded_packets.len(),
        "Ogg mux/demux changed the packet count"
    );
    for (i, (a, b)) in demuxed.iter().zip(encoded_packets.iter()).enumerate() {
        assert_eq!(a, b, "Ogg mux/demux changed packet {i}");
    }

    let symphonia_pcm = decode_to_f32(ogg.to_str().unwrap());
    let source_pcm = decode_to_f32(wav.to_str().unwrap());
    assert!(!symphonia_pcm.is_empty(), "symphonia decoded no samples");

    // Every input sample must survive: the encoder used to drop half of an
    // interleaved stereo buffer, which halved the decoded duration.
    assert!(
        symphonia_pcm.len() + CHANNELS * 128 >= source_pcm.len(),
        "decoded stream is shorter than the source: decoded={} source={}",
        symphonia_pcm.len(),
        source_pcm.len()
    );

    let (snr, max_err, offset) = aligned_snr(&source_pcm, &symphonia_pcm, 5000);
    eprintln!("source vs symphonia: SNR={snr:.2} dB, max_err={max_err:.3e}, offset={offset}");
    assert!(
        snr > SOURCE_SNR_FLOOR_DB,
        "symphonia decode SNR too low: {snr:.2} dB (floor {SOURCE_SNR_FLOOR_DB} dB)"
    );

    for decoder in ["libvorbis", "vorbis"] {
        let Some(ffmpeg_pcm) = ffmpeg_decode_f32(ogg.to_str().unwrap(), decoder) else {
            eprintln!("Skipping ffmpeg decoder {decoder}: unavailable");
            continue;
        };
        let ffmpeg_pcm = bytes_to_f32(&ffmpeg_pcm);

        let (snr, max_err, offset) = aligned_snr(&symphonia_pcm, &ffmpeg_pcm, 5000);
        eprintln!(
            "symphonia vs ffmpeg {decoder}: SNR={snr:.2} dB, max_err={max_err:.3e}, offset={offset}"
        );
        assert!(
            snr > DECODER_SNR_FLOOR_DB,
            "ffmpeg {decoder} vs symphonia SNR too low: {snr:.2} dB (floor {DECODER_SNR_FLOOR_DB} dB)"
        );

        let (snr, max_err, offset) = aligned_snr(&source_pcm, &ffmpeg_pcm, 5000);
        eprintln!(
            "source vs ffmpeg {decoder}: SNR={snr:.2} dB, max_err={max_err:.3e}, offset={offset}"
        );
        assert!(
            snr > SOURCE_SNR_FLOOR_DB,
            "ffmpeg {decoder} decode SNR too low: {snr:.2} dB (floor {SOURCE_SNR_FLOOR_DB} dB)"
        );
    }
}
