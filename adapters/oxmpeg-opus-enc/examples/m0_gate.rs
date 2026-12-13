//! M0 gate helper: encode a 1 s 48 kHz mono sine with the Opus adapter and
//! write the artifacts the external oracle needs.
//!
//! `write <dir>` produces:
//! - `ours.bit` - the packet stream in opus_demo's format
//!   (`[len:u32 BE][final range:u32 BE][payload]` per packet),
//! - `our_dec.raw` - our decoder's output, s16 mono,
//! - `our_dec_cmp.raw` - the same output duplicated to stereo, which is what
//!   `opus_compare` reads as its first file in mono mode.
//!
//! `snr <file.raw> <trim>` computes the SNR of a raw s16 mono decode against
//! the source sine after dropping `trim` samples (the codec lookahead).
//!
//! Run from the repository root:
//! `cargo run -p oxmpeg-opus-enc --example m0_gate -- write /var/cache/zstd5/opus-enc/m0`

use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;

// Keep the inventory registrations of the encoder under test and of the
// symphonia Opus decoder linked into this example binary.
use oxmpeg_opus_enc as _;
use oxmpeg_symphonia as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;
const FREQ: f32 = 440.0;
const AMP: f32 = 0.5;

fn sine(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| AMP * (std::f32::consts::TAU * FREQ * i as f32 / RATE as f32).sin())
        .collect()
}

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

fn to_s16(sample: f32) -> i16 {
    (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

fn write(dir: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dir)?;

    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = ChannelLayout::mono();
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = 64_000;
    let mut encoder = builder.open()?;
    let extradata = encoder.extradata().expect("OpusHead extradata");

    let source = sine(RATE as usize);
    for chunk in source.chunks(FRAME_SIZE) {
        encoder.send_frame(Some(&audio_frame(chunk)))?;
    }
    encoder.send_frame(None)?;

    let mut packets = Vec::new();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(oxmpeg_core::Error::Eof) => break,
            Err(e) => return Err(e.into()),
        }
    }

    let mut bitstream = Vec::new();
    let mut max_size = 0;
    for pkt in &packets {
        max_size = max_size.max(pkt.size());
        bitstream.extend_from_slice(&(pkt.size() as u32).to_be_bytes());
        // Final range: opus_demo only checks it when non-zero, and the
        // adapter does not surface it per packet.
        bitstream.extend_from_slice(&0u32.to_be_bytes());
        bitstream.extend_from_slice(pkt.data.data());
    }
    fs::write(dir.join("ours.bit"), &bitstream)?;

    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata;
    params.sample_rate = RATE;
    params.channel_layout = ChannelLayout::mono();
    let mut decoder = DecoderBuilder::new(params).open()?;

    let mut mono = Vec::new();
    let mut stereo = Vec::new();
    for pkt in &packets {
        decoder.send_packet(Some(pkt))?;
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                return Err("decoder returned a non-audio frame".into());
            };
            let plane = &audio.planes[0];
            let bytes = &plane.buffer.data()[plane.offset..];
            for c in bytes.chunks_exact(4) {
                let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let v = to_s16(s);
                mono.extend_from_slice(&v.to_le_bytes());
                stereo.extend_from_slice(&v.to_le_bytes());
                stereo.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    fs::write(dir.join("our_dec.raw"), &mono)?;
    fs::write(dir.join("our_dec_cmp.raw"), &stereo)?;

    println!(
        "packets={} max_packet={} bytes decoded_samples={}",
        packets.len(),
        max_size,
        mono.len() / 2
    );
    Ok(())
}

fn snr(path: &Path, trim: usize) -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let decoded: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect();
    let decoded = &decoded[trim.min(decoded.len())..];
    let source = sine(RATE as usize);
    let n = decoded.len().min(source.len());

    let mut signal = 0f64;
    let mut noise = 0f64;
    for i in 0..n {
        signal += f64::from(source[i]) * f64::from(source[i]);
        let d = f64::from(source[i] - decoded[i]);
        noise += d * d;
    }
    let snr_db = 10.0 * (signal / noise).log10();
    println!("samples={n} snr={snr_db:.2} dB");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("write") => write(Path::new(&args[2])),
        Some("snr") => snr(Path::new(&args[2]), args[3].parse()?),
        _ => {
            eprintln!("usage: m0_gate write <dir> | m0_gate snr <file.raw> <trim-samples>");
            std::process::exit(2);
        }
    }
}
