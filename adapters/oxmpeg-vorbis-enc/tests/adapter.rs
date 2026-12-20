//! Tests for the pure-Rust Vorbis encoder adapter.

use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_codec::registry::find_encoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;

// Keep the adapter's `inventory` registration linked into the test binary.
use oxmpeg_vorbis_enc as _;

const SAMPLES: usize = 1024;

/// Encode four deterministic stereo blocks with the given codec options and
/// return the Xiph extradata plus every audio packet payload.
fn encode(options: &[(&str, &str)]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut b = EncoderBuilder::new(CodecId::Vorbis, MediaType::Audio);
    b.sample_rate = 44_100;
    b.channel_layout = oxmpeg_core::channel_layout::ChannelLayout::stereo();
    b.sample_format = SampleFormat::Flt;
    b.time_base = Rational::new(1, 44_100);
    for (key, value) in options {
        b.options.set(*key, *value);
    }
    let mut enc = find_encoder(CodecId::Vorbis)
        .unwrap()
        .create(b)
        .expect("encoder opens");
    let extradata = enc.extradata().expect("Xiph-laced headers");

    for n in 0..4u16 {
        let mut data = Vec::with_capacity(SAMPLES * 2 * 4);
        for i in 0..SAMPLES {
            let v = ((i as f32 * 0.03) + n as f32).sin() * 0.4;
            data.extend_from_slice(&v.to_le_bytes());
            data.extend_from_slice(&v.to_le_bytes());
        }
        let mut frame = Frame::new_audio(
            SAMPLES as u32,
            SampleFormat::Flt,
            44_100,
            oxmpeg_core::channel_layout::ChannelLayout::stereo(),
        );
        frame.pts = (n as i64) * SAMPLES as i64;
        if let FrameData::Audio(audio) = &mut frame.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: data.len(),
            }];
        }
        enc.send_frame(Some(&frame)).expect("send_frame");
    }
    enc.send_frame(None).expect("flush");
    let mut packets = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(pkt) => packets.push(pkt.data.data().to_vec()),
            Err(Error::Eof) => break,
            Err(e) => panic!("receive_packet: {e:?}"),
        }
    }
    (extradata, packets)
}

#[test]
fn registered_for_vorbis() {
    let factory = find_encoder(CodecId::Vorbis).expect("Vorbis encoder registered");
    assert_eq!(factory.descriptor().name, "vorbis_oxideav");
}

#[test]
fn produces_xiph_headers_and_audio_packets() {
    let (extradata, packets) = encode(&[]);
    assert_eq!(extradata[0], 2, "three Vorbis headers");
    assert!(extradata.len() > 4);
    assert!(!packets.is_empty(), "no Vorbis audio packets were emitted");
}

/// `-q:a` is FFmpeg's oggenc scale (-1..10); libvorbisenc divides it by 10
/// before `vorbis_encode_setup_vbr`, so q:a 3 must equal the direct quality
/// option 0.3, setup header included.
#[test]
fn q_a_uses_the_oggenc_scale() {
    let from_q_a = encode(&[("q:a", "3")]);
    let from_quality = encode(&[("quality", "0.3")]);
    assert_eq!(from_q_a.0, from_quality.0, "setup header differs");
    assert_eq!(from_q_a.1, from_quality.1, "audio packets differ");
}

/// The quality knob must actually reach the encoder: q:a 6 spends more bits
/// than q:a 3 instead of silently keeping the default.
#[test]
fn q_a_changes_the_encoded_stream() {
    let low = encode(&[("q:a", "3")]);
    let high = encode(&[("q:a", "6")]);
    assert_ne!(low.0, high.0, "q:a 3 and q:a 6 produced the same setup");
    let low_bits: usize = low.1.iter().map(Vec::len).sum();
    let high_bits: usize = high.1.iter().map(Vec::len).sum();
    assert!(
        high_bits > low_bits,
        "q:a 6 ({high_bits} bytes) did not spend more bits than q:a 3 ({low_bits} bytes)"
    );
}
