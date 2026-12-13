//! Roundtrip gate: encode a sine with the adapter, then decode it with
//! oxmpeg's own Opus decoder (rusty-opus through the symphonia adapter).

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;

// Keep the adapter's `inventory` registration linked into the test binary.
use oxmpeg_opus_enc as _;
use oxmpeg_symphonia as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;

fn audio_frame(samples: &[f32]) -> Frame {
    let mut frame = Frame::new_audio(
        samples.len() as u32,
        SampleFormat::Flt,
        RATE,
        ChannelLayout::mono(),
    );
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    if let FrameData::Audio(audio) = &mut frame.data {
        audio.planes = vec![FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        }];
    }
    frame
}

/// 1 s of a 440 Hz sine at half scale.
fn sine(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / RATE as f32).sin())
        .collect()
}

#[test]
fn roundtrip_through_our_opus_decoder() {
    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = ChannelLayout::mono();
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = 64_000;
    let mut encoder = builder.open().expect("Opus encoder is registered");

    let extradata = encoder.extradata().expect("OpusHead extradata");
    assert_eq!(&extradata[..8], b"OpusHead");

    let source = sine(RATE as usize);
    for chunk in source.chunks(FRAME_SIZE) {
        encoder.send_frame(Some(&audio_frame(chunk))).unwrap();
    }
    encoder.send_frame(None).unwrap();

    let mut packets = Vec::new();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(oxmpeg_core::Error::Eof) => break,
            Err(e) => panic!("encoding failed: {e}"),
        }
    }
    assert_eq!(packets.len(), 50, "1 s / 20 ms");

    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata;
    params.sample_rate = RATE;
    params.channel_layout = ChannelLayout::mono();
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("Opus decoder is registered");

    let mut decoded = 0u32;
    let mut energy = 0f64;
    for pkt in &packets {
        decoder.send_packet(Some(pkt)).unwrap();
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                panic!("expected audio");
            };
            decoded += audio.nb_samples;
            let plane = &audio.planes[0];
            let bytes = &plane.buffer.data()[plane.offset..];
            for c in bytes.chunks_exact(4) {
                let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                energy += f64::from(s) * f64::from(s);
            }
        }
    }

    // The decoder removes the 120-sample CELT lookahead declared by pre-skip.
    assert_eq!(decoded, RATE - 120);
    // The signal really came through (half-scale sine RMS ~ 0.35).
    let rms = (energy / f64::from(decoded)).sqrt();
    assert!(rms > 0.2, "decoded RMS {rms} is too low");
}
