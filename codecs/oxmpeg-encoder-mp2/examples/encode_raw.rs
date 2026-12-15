//! Encode raw interleaved S16 little-endian PCM from stdin to an MP2 stream on
//! stdout.
//!
//! Usage: encode_raw <channels> <sample_rate> <bit_rate>

use std::io::{Read, Write};

use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_mp2 as _;
use oxmpeg_encoder_mp2::Mp2Encoder;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let channels: u32 = args[1].parse().unwrap();
    let sample_rate: u32 = args[2].parse().unwrap();
    let bit_rate: i64 = args[3].parse().unwrap();

    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).unwrap();
    let n = raw.len() / (2 * channels as usize);

    let mut builder = EncoderBuilder::new(CodecId::Mp2, MediaType::Audio);
    builder.sample_rate = sample_rate;
    builder.sample_format = SampleFormat::S16;
    builder.channel_layout = ChannelLayout::unspec(channels as i32);
    builder.bit_rate = bit_rate;
    let mut enc = Mp2Encoder::new(&builder).unwrap();

    let mut frame = Frame::new_audio(
        n as u32,
        SampleFormat::S16,
        sample_rate,
        ChannelLayout::unspec(channels as i32),
    );
    if let Some(audio) = frame.audio_mut() {
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&raw),
            offset: 0,
            linesize: 2 * channels as usize,
        });
    }
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(None).unwrap();

    let mut out = Vec::new();
    while let Ok(pkt) = enc.receive_packet() {
        out.extend_from_slice(pkt.data.data());
    }
    std::io::stdout().write_all(&out).unwrap();
}
