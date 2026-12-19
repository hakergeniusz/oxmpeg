//! Encode a one-second 440 Hz stereo tone (or silence) to a raw MP3 stream.
//!
//! Run: `cargo run -p oxmpeg-encoder-mp3 --example encode_tone -- out.mp3`

use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_mp3 as _;
use oxmpeg_encoder_mp3::Mp3Encoder;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "out.mp3".into());
    let amp: f64 = std::env::args()
        .nth(2)
        .and_then(|a| a.parse().ok())
        .unwrap_or(0.5);
    let rate = 44_100u32;
    let channels = 2usize;
    let n = rate as usize; // one second
    let mut pcm = Vec::with_capacity(2 * n);
    for i in 0..n {
        let t = i as f64 / rate as f64;
        let v = amp * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
        let s = (v * 32767.0) as i16;
        for c in 0..channels {
            pcm.push(if c == 0 { s } else { s / 2 });
        }
    }

    let mut builder = EncoderBuilder::new(CodecId::Mp3, MediaType::Audio);
    builder.sample_rate = rate;
    builder.sample_format = SampleFormat::S16;
    builder.channel_layout = ChannelLayout::unspec(channels as i32);
    builder.bit_rate = 128_000;
    let mut enc = Mp3Encoder::new(&builder).unwrap();

    let mut frame = Frame::new_audio(
        n as u32,
        SampleFormat::S16,
        rate,
        ChannelLayout::unspec(channels as i32),
    );
    let raw: Vec<u8> = pcm.iter().flat_map(|s| s.to_ne_bytes()).collect();
    if let Some(audio) = frame.audio_mut() {
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&raw),
            offset: 0,
            linesize: 2 * channels,
        });
    }
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(None).unwrap();

    let mut out = Vec::new();
    while let Ok(pkt) = enc.receive_packet() {
        out.extend_from_slice(pkt.data.data());
    }
    std::fs::write(&path, &out).unwrap();
    eprintln!("wrote {path}: {} bytes", out.len());
}
