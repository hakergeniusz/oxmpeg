//! Decode a raw ADTS AAC file and write interleaved f32le PCM to stdout.
//!
//! Usage: `cargo run --example dump_f32 -- input.aac > out.f32`
//! Used by the parity checks against `ffmpeg`.

use std::io::Write;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    let path = std::env::args()
        .nth(1)
        .expect("usage: dump_f32 <input.aac>");
    let data = std::fs::read(&path).expect("read input");
    let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    let mut pos = 0usize;
    while pos + 7 <= data.len() {
        if data[pos] != 0xff || data[pos + 1] & 0xf0 != 0xf0 {
            break;
        }
        let len = (((data[pos + 3] & 0x03) as usize) << 11)
            | ((data[pos + 4] as usize) << 3)
            | ((data[pos + 5] as usize) >> 5);
        if len < 7 || pos + len > data.len() {
            break;
        }
        let pkt = Packet::from_slice(&data[pos..pos + len]);
        dec.send_packet(Some(&pkt)).expect("decode packet");
        while let Ok(frame) = dec.receive_frame() {
            if let FrameData::Audio(audio) = &frame.data {
                let n = audio.nb_samples as usize;
                for i in 0..n {
                    for plane in &audio.planes {
                        let bytes =
                            &plane.buffer.data()[plane.offset + i * 4..plane.offset + i * 4 + 4];
                        out.write_all(bytes).unwrap();
                    }
                }
            }
        }
        pos += len;
    }
}
