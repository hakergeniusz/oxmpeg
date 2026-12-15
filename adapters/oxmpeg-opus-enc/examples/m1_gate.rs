//! M1 gate helper: encode a sine with configurable channels, application,
//! bitrate and CBR/VBR, then write the artifacts the external oracles need.
//!
//! `write <dir> <channels> <application> <bitrate> <cbr|vbr> [seconds]` produces:
//! - `ours.bit` - the packet stream in opus_demo's format
//!   (`[len:u32 BE][final range:u32 BE][payload]` per packet),
//! - `source.raw` - the s16 source, interleaved,
//! - `our_dec.raw` - our decoder's output, s16, interleaved (pre-skip trimmed
//!   by the decoder as declared in OpusHead),
//! - `meta.txt` - packet count, max packet size, OpusHead pre-skip and the
//!   TOC config histogram (SILK / hybrid / CELT packets).
//!
//! `snr <source.raw> <decoded.raw> <channels> <trim>` computes the SNR of an
//! s16 decode against the source after dropping `trim` samples per channel.
//!
//! Run from the repository root:
//! `cargo run -p oxmpeg-opus-enc --example m1_gate -- write /var/cache/zstd5/opus-enc-m1/gate/mono-audio 1 audio 64000 cbr`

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
const AMP: f32 = 0.5;

fn sine(len: usize, freq: f32) -> Vec<f32> {
    (0..len)
        .map(|i| AMP * (std::f32::consts::TAU * freq * i as f32 / RATE as f32).sin())
        .collect()
}

/// Source signal: mono 440 Hz, or stereo with a different tone per channel so a
/// channel swap or a mono downmix cannot pass unnoticed. `noise` replaces the
/// tones with deterministic white noise, which has an unambiguous correlation
/// peak for delay measurements.
fn source(len: usize, channels: usize, kind: &str) -> Vec<f32> {
    if kind == "noise" {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 - 0.5) * AMP
        };
        return (0..len * channels).map(|_| next()).collect();
    }
    if kind == "music" {
        // Harmonic tone with a slow envelope: broadband enough for
        // opus_compare's per-band metric, unlike a pure sine.
        let tone = |f0: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let t = i as f32 / RATE as f32;
                    let env = 0.5 + 0.5 * (std::f32::consts::TAU * 0.7 * t).sin();
                    let mut s = 0.0;
                    for k in 1..=10 {
                        s += (1.0 / k as f32) * (std::f32::consts::TAU * f0 * k as f32 * t).sin();
                    }
                    AMP * env * s / 3.0
                })
                .collect()
        };
        if channels == 1 {
            return tone(220.0);
        }
        let left = tone(220.0);
        let right = tone(330.0);
        return left
            .iter()
            .zip(&right)
            .flat_map(|(&l, &r)| [l, r])
            .collect();
    }
    if kind == "chirp" {
        // Low 50 Hz -> 800 Hz sweep: non-periodic, in the band SILK preserves,
        // and its autocorrelation stays sharp after lossy coding, so the codec
        // delay is measurable.
        let mono: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                AMP * (std::f32::consts::TAU * (50.0 * t + 0.5 * 750.0 * t * t)).sin()
            })
            .collect();
        return mono
            .iter()
            .flat_map(|&s| std::iter::repeat_n(s, channels))
            .collect();
    }
    if channels == 1 {
        return sine(len, 440.0);
    }
    let left = sine(len, 440.0);
    let right = sine(len, 660.0);
    left.iter()
        .zip(&right)
        .flat_map(|(&l, &r)| [l, r])
        .collect()
}

fn channel_layout(channels: usize) -> ChannelLayout {
    if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    }
}

fn audio_frame(samples: &[f32], channels: usize) -> Frame {
    let nb_samples = (samples.len() / channels) as u32;
    let mut frame = Frame::new_audio(
        nb_samples,
        SampleFormat::Flt,
        RATE,
        channel_layout(channels),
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

/// Opus TOC (RFC 6716 §3.1): config = byte >> 3, stereo = bit 2, code = 2 bits.
/// Configs 0-11 are SILK, 12-15 hybrid and 16-31 CELT.
fn toc_kind(toc: u8) -> &'static str {
    match toc >> 3 {
        0..=11 => "silk",
        12..=15 => "hybrid",
        _ => "celt",
    }
}

fn write(
    dir: &Path,
    channels: usize,
    application: &str,
    bitrate: i64,
    cbr: bool,
    seconds: usize,
    kind: &str,
) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dir)?;

    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = channel_layout(channels);
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = bitrate;
    builder = builder
        .option("application", application)
        .option("cbr", if cbr { "1" } else { "0" });
    let mut encoder = builder.open()?;
    let extradata = encoder.extradata().expect("OpusHead extradata");

    let src = source(RATE as usize * seconds, channels, kind);
    for chunk in src.chunks(FRAME_SIZE * channels) {
        encoder.send_frame(Some(&audio_frame(chunk, channels)))?;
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
    let mut toc = [0usize; 3];
    for pkt in &packets {
        max_size = max_size.max(pkt.size());
        match toc_kind(pkt.data.data()[0]) {
            "silk" => toc[0] += 1,
            "hybrid" => toc[1] += 1,
            _ => toc[2] += 1,
        }
        bitstream.extend_from_slice(&(pkt.size() as u32).to_be_bytes());
        // Final range: opus_demo only checks it when non-zero, and the
        // adapter does not surface it per packet.
        bitstream.extend_from_slice(&0u32.to_be_bytes());
        bitstream.extend_from_slice(pkt.data.data());
    }
    fs::write(dir.join("ours.bit"), &bitstream)?;

    let source_s16: Vec<u8> = src.iter().flat_map(|&s| to_s16(s).to_le_bytes()).collect();
    fs::write(dir.join("source.raw"), &source_s16)?;

    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata.clone();
    params.sample_rate = RATE;
    params.channel_layout = channel_layout(channels);
    let mut decoder = DecoderBuilder::new(params).open()?;

    let mut decoded = Vec::new();
    for pkt in &packets {
        decoder.send_packet(Some(pkt))?;
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                return Err("decoder returned a non-audio frame".into());
            };
            for plane in audio.planes.iter().take(channels) {
                let bytes = &plane.buffer.data()[plane.offset..];
                for c in bytes.chunks_exact(4) {
                    let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    decoded.extend_from_slice(&to_s16(s).to_le_bytes());
                }
            }
        }
    }
    fs::write(dir.join("our_dec.raw"), &decoded)?;

    let pre_skip = u16::from_le_bytes([extradata[10], extradata[11]]);
    let head_channels = extradata[9];
    fs::write(
        dir.join("meta.txt"),
        format!(
            "packets={} max_packet={} pre_skip={} head_channels={} toc_silk={} toc_hybrid={} toc_celt={}\n",
            packets.len(),
            max_size,
            pre_skip,
            head_channels,
            toc[0],
            toc[1],
            toc[2]
        ),
    )?;
    println!(
        "packets={} max_packet={} pre_skip={} head_channels={} toc_silk={} toc_hybrid={} toc_celt={} decoded_samples={}",
        packets.len(),
        max_size,
        pre_skip,
        head_channels,
        toc[0],
        toc[1],
        toc[2],
        decoded.len() / 2 / channels
    );
    Ok(())
}

fn snr(source: &Path, decoded: &Path, channels: usize, trim: usize) -> Result<(), Box<dyn Error>> {
    let read = |path: &Path| -> Result<Vec<f32>, Box<dyn Error>> {
        let bytes = fs::read(path)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
            .collect())
    };
    let src = read(source)?;
    let dec = read(decoded)?;
    let dec = &dec[(trim * channels).min(dec.len())..];
    let n = dec.len().min(src.len());

    let mut signal = 0f64;
    let mut noise = 0f64;
    for i in 0..n {
        signal += f64::from(src[i]) * f64::from(src[i]);
        let d = f64::from(src[i] - dec[i]);
        noise += d * d;
    }
    let snr_db = 10.0 * (signal / noise).log10();
    println!("samples={} snr={snr_db:.2} dB", n / channels);
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("write") => {
            let channels = args[3].parse()?;
            let bitrate = args[5].parse()?;
            let cbr = match args[6].as_str() {
                "cbr" => true,
                "vbr" => false,
                other => return Err(format!("cbr must be 'cbr' or 'vbr', got '{other}'").into()),
            };
            let seconds = args.get(7).map_or(Ok(1), |s| s.parse())?;
            let kind = args.get(8).map_or("sine", String::as_str);
            write(
                Path::new(&args[2]),
                channels,
                &args[4],
                bitrate,
                cbr,
                seconds,
                kind,
            )
        }
        Some("snr") => snr(
            Path::new(&args[2]),
            Path::new(&args[3]),
            args[4].parse()?,
            args[5].parse()?,
        ),
        _ => {
            eprintln!(
                "usage: m1_gate write <dir> <channels> <application> <bitrate> <cbr|vbr> [seconds] [sine|music|noise|chirp]\n       m1_gate snr <source.raw> <decoded.raw> <channels> <trim>"
            );
            std::process::exit(2);
        }
    }
}
