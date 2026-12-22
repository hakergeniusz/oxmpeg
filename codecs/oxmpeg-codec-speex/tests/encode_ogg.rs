//! End-to-end Speex encoder check: encode a sine+noise clip, mux it into Ogg
//! with the Ogg muxer, decode the file with our decoder and with ffmpeg's
//! Speex decoders and report the SNR. External decoders are skipped when the
//! tool is not installed.
//!
//! The decoder output is delayed by one sub-frame (40 samples): `nb_decode`
//! fills its output with the excitation delayed by one sub-frame and filters
//! sub-frame `s` with the LPC of sub-frame `s-1`, so the SNR is measured at
//! the best alignment over a small lag range and reported with that lag.

use std::path::PathBuf;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_speex::{SpeexDecoder, SpeexEncoder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{AudioFrameData, Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ogg::OggDemuxer;

const FRAMES: usize = 50;
/// One sub-frame of codec delay.
const DELAY: usize = 40;
/// Worst acceptable SNR at the best alignment for this noisy test clip. The
/// reference libspeex encoder scores about the same on it.
const MIN_SNR_DB: f64 = 6.0;

fn find_program(name: &str) -> Option<PathBuf> {
    let output = std::process::Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() {
        None
    } else {
        Some(PathBuf::from(path))
    }
}

fn frame_from_i16(samples: &[i16]) -> Frame {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        bytes.extend_from_slice(&s.to_ne_bytes());
    }
    let mut frame = Frame::new_audio(
        samples.len() as u32,
        SampleFormat::S16,
        8000,
        ChannelLayout::unspec(1),
    );
    frame.data = FrameData::Audio(AudioFrameData {
        planes: vec![FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        }],
        nb_samples: samples.len() as u32,
        format: SampleFormat::S16,
        sample_rate: 8000,
        channel_layout: ChannelLayout::unspec(1),
    });
    frame
}

/// The 440 Hz sine plus deterministic noise used by every test here.
fn test_signal() -> Vec<i16> {
    let mut noise_seed = 12345u32;
    let mut input = Vec::with_capacity(FRAMES * 160);
    for f in 0..FRAMES {
        for n in 0..160 {
            let t = (f * 160 + n) as f32;
            noise_seed = noise_seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((noise_seed >> 16) as f32 / 32768.0 - 0.5) * 2000.0;
            let v = 6000.0 * (2.0 * std::f32::consts::PI * 440.0 * t / 8000.0).sin() + noise;
            input.push(v.clamp(-32768.0, 32767.0) as i16);
        }
    }
    input
}

/// The input through the decoder's 80 Hz high-pass, in float scale: the best
/// a decoder can produce for a lossy codec with that post-filter. The
/// coefficients mirror `decoder::highpass` (narrowband, `wide = 0`); the
/// decoder keeps that helper crate-private.
fn highpassed_reference(input: &[i16]) -> Vec<f32> {
    const PCOEF: [f32; 3] = [1.0, -1.92683, 0.93071];
    const ZCOEF: [f32; 3] = [0.96446, -1.92879, 0.96446];
    let mut mem = [0.0f32; 2];
    let mut reference = Vec::with_capacity(input.len());
    for chunk in input.chunks(160) {
        let x: Vec<f32> = chunk.iter().map(|&v| f32::from(v)).collect();
        let mut y = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let yi = ZCOEF[0] * x[i] + mem[0];
            mem[0] = mem[1] + ZCOEF[1] * x[i] - PCOEF[1] * yi;
            mem[1] = ZCOEF[2] * x[i] - PCOEF[2] * yi;
            y[i] = yi;
        }
        reference.extend(y.iter().map(|v| v / 32768.0));
    }
    reference
}

fn snr_at(reference: &[f32], decoded: &[f32], lag: usize) -> f64 {
    let n = (reference.len() - lag).min(decoded.len());
    let mut sig = 0f64;
    let mut noise = 0f64;
    for (r, d) in reference[..n].iter().zip(decoded[lag..].iter()) {
        sig += f64::from(*r) * f64::from(*r);
        let e = f64::from(*r) - f64::from(*d);
        noise += e * e;
    }
    10.0 * (sig / noise).log10()
}

/// Best SNR over the plausible alignment range and the lag that reaches it.
fn best_snr(reference: &[f32], decoded: &[f32]) -> (f64, usize) {
    (0..=2 * DELAY)
        .map(|lag| (snr_at(reference, decoded, lag), lag))
        .fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 { b } else { a })
}

fn encode_packets(input: &[i16]) -> (Vec<Packet>, Vec<u8>) {
    let mut b = EncoderBuilder::new(CodecId::Speex, MediaType::Audio);
    b.sample_rate = 8000;
    b.channel_layout = ChannelLayout::unspec(1);
    b.sample_format = SampleFormat::S16;
    b.time_base = Rational::new(1, 8000);
    let mut enc = SpeexEncoder::new(&b).unwrap();

    let mut packets = Vec::new();
    for chunk in input.chunks(160) {
        enc.send_frame(Some(&frame_from_i16(chunk))).unwrap();
        while let Ok(pkt) = enc.receive_packet() {
            packets.push(pkt);
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(pkt) = enc.receive_packet() {
        packets.push(pkt);
    }
    (packets, enc.extradata().unwrap())
}

fn write_ogg(path: &std::path::Path, packets: &[Packet], extradata: &[u8]) {
    let mut params = CodecParameters::new(CodecId::Speex, MediaType::Audio);
    params.extradata = extradata.to_vec();
    params.sample_rate = 8000;
    params.channel_layout = ChannelLayout::unspec(1);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, 8000);
    stream.duration = (packets.len() * 160) as i64;

    let io = FileIo::create(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let factory = find_muxer_by_name("spx").unwrap();
    let mut muxer = factory.create().unwrap();
    muxer.write_header(&mut io, &[stream]).unwrap();
    for pkt in packets {
        muxer.write_packet(&mut io, pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oxmpeg-speex-{}-{name}", std::process::id()))
}

fn decode_with_our_decoder(packets: &[Packet], extradata: &[u8]) -> Vec<f32> {
    let mut params = CodecParameters::new(CodecId::Speex, MediaType::Audio);
    params.extradata = extradata.to_vec();
    params.sample_rate = 8000;
    params.channel_layout = ChannelLayout::unspec(1);
    let mut dec = SpeexDecoder::new(params).unwrap();
    let mut decoded = Vec::new();
    for pkt in packets {
        dec.send_packet(Some(pkt)).unwrap();
        let frame = dec.receive_frame().unwrap();
        let audio = frame.audio().unwrap();
        let plane = &audio.planes[0];
        let data = &plane.buffer.data()[plane.offset..];
        decoded.extend(
            data.chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap())),
        );
    }
    decoded
}

#[test]
fn ogg_round_trip_through_our_demuxer() {
    let input = test_signal();
    let (packets, extradata) = encode_packets(&input);
    assert_eq!(packets.len(), FRAMES);
    let path = temp_path("roundtrip.spx");
    write_ogg(&path, &packets, &extradata);

    let io = FileIo::open(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(io));
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Speex);
    assert_eq!(header.streams[0].codec_params.sample_rate, 8000);
    let mut decoded_packets = Vec::new();
    while let Ok(p) = demuxer.read_packet(&mut io) {
        decoded_packets.push(p);
    }
    assert_eq!(decoded_packets.len(), FRAMES);
    assert_eq!(
        decoded_packets.iter().map(|p| p.duration).sum::<i64>(),
        (FRAMES * 160) as i64
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn our_decoder_round_trip_snr() {
    let input = test_signal();
    let (packets, extradata) = encode_packets(&input);
    let decoded = decode_with_our_decoder(&packets, &extradata);
    assert_eq!(decoded.len(), input.len());
    let reference = highpassed_reference(&input);
    let (snr, lag) = best_snr(&reference, &decoded);
    eprintln!("our decoder: SNR {snr:.2} dB at lag {lag}");
    assert!(snr > MIN_SNR_DB, "SNR {snr:.2} dB at lag {lag}");
}

#[test]
fn ffmpeg_decodes_our_ogg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        return;
    };
    let input = test_signal();
    let (packets, extradata) = encode_packets(&input);
    let path = temp_path("ffmpeg.spx");
    write_ogg(&path, &packets, &extradata);
    let reference = highpassed_reference(&input);

    let mut ran = 0;
    for decoder in ["speex", "libspeex"] {
        // `-c:a` before `-i` selects the input decoder; the output stays PCM.
        let output = std::process::Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-c:a",
                decoder,
                "-i",
                path.to_str().unwrap(),
                "-f",
                "f32le",
                "-",
            ])
            .output()
            .unwrap();
        if !output.status.success() {
            // This ffmpeg build may lack the given decoder.
            continue;
        }
        ran += 1;
        let decoded: Vec<f32> = output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded.len(), input.len(), "decoder {decoder}");
        let (snr, lag) = best_snr(&reference, &decoded);
        eprintln!("ffmpeg -c:a {decoder}: SNR {snr:.2} dB at lag {lag}");
        assert!(snr > MIN_SNR_DB, "{decoder}: SNR {snr:.2} dB at lag {lag}");
    }
    assert!(
        ran > 0,
        "ffmpeg has neither the speex nor the libspeex decoder"
    );
    let _ = std::fs::remove_file(path);
}
