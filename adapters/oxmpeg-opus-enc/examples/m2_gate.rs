//! M2 gate helper: multistream surround and the VBR/CVBR/DTX options.
//!
//! `write <dir> <channels> <application> <bitrate> <mode> [seconds] [kind] [dtx]`
//! encodes a test signal and writes:
//! - `ours.ogg` - an Ogg Opus file (OpusHead from the adapter's extradata),
//!   decodable by libopus through `ffmpeg -c:a libopus` or opusfile,
//! - `ours.bit` - the packet stream in opus_demo's format
//!   (`[len:u32 BE][final range:u32 BE][payload]` per packet),
//! - `source.raw` - the s16 source, interleaved in native channel order,
//! - `meta.txt` - packet count, total bytes, max packet size, OpusHead
//!   pre-skip, mapping family, streams/coupled streams and TOC histogram.
//!
//! `rms <file.raw> <channels>` prints the per-channel RMS of an s16 file.
//! `snr <source.raw> <decoded.raw> <channels> <trim>` prints the SNR of an
//! s16 decode against the source after dropping `trim` samples per channel.
//!
//! Run from the repository root:
//! `cargo run -p oxmpeg-opus-enc --example m2_gate -- write /var/cache/zstd5/opus-enc-m2/gate/5.1 6 audio 256000 vbr 2 tones`

use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::find_muxer_by_name;

// Keep the inventory registrations of the encoder under test and of the Ogg
// muxer linked into this example binary.
use oxmpeg_format_ogg as _;
use oxmpeg_opus_enc as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;
const AMP: f32 = 0.5;

fn sine(len: usize, freq: f32, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (std::f32::consts::TAU * freq * i as f32 / RATE as f32).sin())
        .collect()
}

/// Test signal. `tones` (the default) gives every channel its own frequency
/// and amplitude, so a channel swap or downmix shows up in the per-channel
/// RMS; `noise`, `music` and `chirp` are broadband signals for opus_compare.
fn source(len: usize, channels: usize, kind: &str) -> Vec<f32> {
    if kind == "silence" {
        return vec![0.0; len * channels];
    }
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
        // One harmonic tone per channel, interleaved.
        let tones: Vec<Vec<f32>> = (0..channels)
            .map(|c| {
                let f0 = 220.0 + 55.0 * c as f32;
                (0..len)
                    .map(|i| {
                        let t = i as f32 / RATE as f32;
                        let env = 0.5 + 0.5 * (std::f32::consts::TAU * 0.7 * t).sin();
                        let mut s = 0.0;
                        for k in 1..=10 {
                            s += (1.0 / k as f32)
                                * (std::f32::consts::TAU * f0 * k as f32 * t).sin();
                        }
                        AMP * env * s / 3.0
                    })
                    .collect()
            })
            .collect();
        let mut out = Vec::with_capacity(len * channels);
        for i in 0..len {
            for tone in &tones {
                out.push(tone[i]);
            }
        }
        return out;
    }
    if kind == "chirp" {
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
    // tones: distinct frequency and amplitude per channel, in native order.
    let per_channel: Vec<Vec<f32>> = (0..channels)
        .map(|c| sine(len, 220.0 * (c + 1) as f32, 0.4 - 0.05 * c as f32))
        .collect();
    let mut out = Vec::with_capacity(len * channels);
    for i in 0..len {
        for channel in &per_channel {
            out.push(channel[i]);
        }
    }
    out
}

fn channel_layout(channels: usize) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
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

/// Opus TOC (RFC 6716 §3.1): config = byte >> 3. Configs 0-11 are SILK,
/// 12-15 hybrid and 16-31 CELT.
fn toc_kind(toc: u8) -> &'static str {
    match toc >> 3 {
        0..=11 => "silk",
        12..=15 => "hybrid",
        _ => "celt",
    }
}

#[allow(clippy::too_many_arguments)]
fn write(
    dir: &Path,
    channels: usize,
    application: &str,
    bitrate: i64,
    mode: &str,
    seconds: usize,
    kind: &str,
    dtx: bool,
) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dir)?;

    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = channel_layout(channels);
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = bitrate;
    let mode = match mode {
        "cbr" | "vbr" | "cvbr" => mode,
        // Multistream has no rate-control options; its per-stream encoders
        // keep the rusty-opus default.
        "default" if channels > 2 => "default",
        other => return Err(format!("mode must be cbr, vbr or cvbr, got '{other}'").into()),
    };
    builder = builder.option("application", application);
    if mode != "default" {
        builder = builder.option("bitrate_mode", mode);
    }
    if dtx {
        builder = builder.option("dtx", "1");
    }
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
        bitstream.extend_from_slice(&0u32.to_be_bytes());
        bitstream.extend_from_slice(pkt.data.data());
    }
    fs::write(dir.join("ours.bit"), &bitstream)?;

    let source_s16: Vec<u8> = src.iter().flat_map(|&s| to_s16(s).to_le_bytes()).collect();
    fs::write(dir.join("source.raw"), &source_s16)?;

    // Ogg Opus output: the container libopus-based decoders read.
    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata.clone();
    params.sample_rate = RATE;
    params.channel_layout = channel_layout(channels);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, RATE as i32);
    stream.duration = (RATE as usize * seconds) as i64;
    let factory = find_muxer_by_name("ogg").ok_or("no Ogg muxer registered")?;
    let mut muxer = factory.create()?;
    let mut io = BufferedIo::new(Box::new(FileIo::create(
        dir.join("ours.ogg").to_str().ok_or("non-UTF-8 path")?,
    )?));
    muxer.write_header(&mut io, &[stream])?;
    for pkt in &packets {
        muxer.write_packet(&mut io, pkt)?;
    }
    muxer.write_trailer(&mut io)?;

    let pre_skip = u16::from_le_bytes([extradata[10], extradata[11]]);
    let family = extradata[18];
    let (streams, coupled) = if family == 0 {
        (1u8, channels.saturating_sub(1) as u8)
    } else {
        (extradata[19], extradata[20])
    };
    fs::write(
        dir.join("meta.txt"),
        format!(
            "packets={} bytes={} max_packet={} pre_skip={} head_channels={} family={} streams={} coupled={} toc_silk={} toc_hybrid={} toc_celt={}\n",
            packets.len(),
            bitstream.len(),
            max_size,
            pre_skip,
            extradata[9],
            family,
            streams,
            coupled,
            toc[0],
            toc[1],
            toc[2]
        ),
    )?;
    println!(
        "packets={} bytes={} max_packet={} pre_skip={} family={} streams={} coupled={} toc_silk={} toc_hybrid={} toc_celt={}",
        packets.len(),
        bitstream.len(),
        max_size,
        pre_skip,
        family,
        streams,
        coupled,
        toc[0],
        toc[1],
        toc[2]
    );
    Ok(())
}

fn read_s16(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect())
}

fn rms(path: &Path, channels: usize) -> Result<(), Box<dyn Error>> {
    let samples = read_s16(path)?;
    let frames = samples.len() / channels;
    for c in 0..channels {
        let sum: f64 = (0..frames)
            .map(|i| {
                let s = f64::from(samples[i * channels + c]);
                s * s
            })
            .sum();
        print!("ch{c}={:.5} ", (sum / frames as f64).sqrt());
    }
    println!();
    Ok(())
}

fn snr(source: &Path, decoded: &Path, channels: usize, trim: usize) -> Result<(), Box<dyn Error>> {
    let src = read_s16(source)?;
    let dec = read_s16(decoded)?;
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
            let seconds = args.get(7).map_or(Ok(1), |s| s.parse())?;
            let kind = args.get(8).map_or("tones", String::as_str);
            let dtx = args.get(9).is_some_and(|s| s == "dtx");
            write(
                Path::new(&args[2]),
                channels,
                &args[4],
                bitrate,
                &args[6],
                seconds,
                kind,
                dtx,
            )
        }
        Some("rms") => rms(Path::new(&args[2]), args[3].parse()?),
        Some("snr") => snr(
            Path::new(&args[2]),
            Path::new(&args[3]),
            args[4].parse()?,
            args[5].parse()?,
        ),
        _ => {
            eprintln!(
                "usage: m2_gate write <dir> <channels> <application> <bitrate> <cbr|vbr|cvbr|default> [seconds] [tones|music|noise|chirp|silence] [dtx]\n       m2_gate rms <file.raw> <channels>\n       m2_gate snr <source.raw> <decoded.raw> <channels> <trim>"
            );
            std::process::exit(2);
        }
    }
}
