//! Minimal raw-PCM to `.flac` encoder used by the M1 validation
//! script: reads interleaved little-endian PCM (16-bit samples for
//! `--bps 16`, packed 24-bit for `--bps 24`, 32-bit for `--bps 32`),
//! encodes with the native FLAC encoder, and writes a FLAC stream
//! (`fLaC` marker + STREAMINFO block + frame packets).
//!
//! Usage:
//!   flac_encode --input in.raw --output out.flac --sr 44100 \
//!       --channels 2 --bps 16 [--level 5] [--frame-size N] \
//!       [--opt KEY=VALUE]...

use std::process::ExitCode;

use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::PacketSideDataType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_flac::FlacEncoder;

struct Args {
    input: String,
    output: String,
    sample_rate: u32,
    channels: usize,
    bps: u32,
    extra: Vec<(String, String)>,
}

fn parse_args() -> Result<Args, String> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I, S>(args: I) -> Result<Args, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let argv: Vec<String> = args
        .into_iter()
        .map(|arg| arg.as_ref().to_string())
        .collect();
    let mut input = None;
    let mut output = None;
    let mut sample_rate = None;
    let mut channels = None;
    let mut bps = None;
    let mut extra = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let key = argv[i].as_str();
        let value = argv
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key {
            "--input" => input = Some(value.clone()),
            "--output" => output = Some(value.clone()),
            "--sr" => sample_rate = Some(value.parse().map_err(|_| "bad --sr".to_string())?),
            "--channels" => {
                channels = Some(value.parse().map_err(|_| "bad --channels".to_string())?)
            }
            "--bps" => bps = Some(value.parse().map_err(|_| "bad --bps".to_string())?),
            "--level" => {
                let level = value
                    .parse::<i64>()
                    .map_err(|_| "bad --level".to_string())?;
                extra.push(("compression_level".to_string(), level.to_string()));
            }
            "--frame-size" => {
                let frame_size = value
                    .parse::<i64>()
                    .map_err(|_| "bad --frame-size".to_string())?;
                extra.push(("frame_size".to_string(), frame_size.to_string()));
            }
            "--opt" => {
                let (key, val) = value
                    .split_once('=')
                    .ok_or_else(|| "bad --opt (want KEY=VALUE)".to_string())?;
                extra.push((key.to_string(), val.to_string()));
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 2;
    }
    Ok(Args {
        input: input.ok_or("missing --input")?,
        output: output.ok_or("missing --output")?,
        sample_rate: sample_rate.ok_or("missing --sr")?,
        channels: channels.ok_or("missing --channels")?,
        bps: bps.ok_or("missing --bps")?,
        extra,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("flac_encode: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let raw = std::fs::read(&args.input).map_err(|e| format!("read {}: {e}", args.input))?;
    let bytes_per_sample = (args.bps as usize).div_ceil(8);
    let frame_bytes = bytes_per_sample * args.channels;
    if raw.is_empty() || !raw.len().is_multiple_of(frame_bytes) {
        return Err("input length is not a whole number of frames".to_string());
    }
    let (format, samples32): (SampleFormat, Vec<i32>) = match args.bps {
        16 => (
            SampleFormat::S16,
            raw.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32)
                .collect(),
        ),
        24 | 32 => (
            SampleFormat::S32,
            raw.chunks_exact(bytes_per_sample)
                .map(|c| {
                    let mut v: i32 = 0;
                    for (j, &b) in c.iter().enumerate() {
                        v |= (b as i32) << (8 * j);
                    }
                    if args.bps == 24 && c[2] & 0x80 != 0 {
                        v |= -1 << 24;
                    }
                    if args.bps == 24 { v << 8 } else { v }
                })
                .collect(),
        ),
        other => return Err(format!("unsupported --bps {other}")),
    };

    let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
    builder.sample_rate = args.sample_rate;
    builder.sample_format = format;
    builder.channel_layout = ChannelLayout::unspec(args.channels as i32);
    builder.time_base = Rational::new(1, args.sample_rate as i32);
    if args.bps == 24 {
        builder = builder.option("bits_per_raw_sample", "24");
    }
    for (key, value) in &args.extra {
        builder = builder.option(key, value);
    }
    let mut enc = FlacEncoder::new(&builder).map_err(|e| format!("encoder: {e:?}"))?;

    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut streaminfo: Vec<u8> = Vec::new();
    let drain = |enc: &mut FlacEncoder, packets: &mut Vec<Vec<u8>>, streaminfo: &mut Vec<u8>| {
        loop {
            match enc.receive_packet() {
                Ok(packet) => {
                    for side in &packet.side_data {
                        if side.data_type == PacketSideDataType::NewExtradata {
                            *streaminfo = side.data.clone();
                        }
                    }
                    let data = packet.data.data().to_vec();
                    if !data.is_empty() {
                        packets.push(data);
                    }
                }
                Err(Error::Again | Error::Eof) => break,
                Err(e) => panic!("receive_packet: {e:?}"),
            }
        }
    };

    // Feed in chunks of 4096 samples per channel.
    let per_channel = samples32.len() / args.channels;
    let mut pos = 0usize;
    while pos < per_channel {
        let take = (per_channel - pos).min(4096);
        let mut bytes = Vec::with_capacity(take * args.channels * 4);
        match format {
            SampleFormat::S16 => {
                for &s in &samples32[pos * args.channels..(pos + take) * args.channels] {
                    bytes.extend_from_slice(&(s as i16).to_ne_bytes());
                }
            }
            _ => {
                for &s in &samples32[pos * args.channels..(pos + take) * args.channels] {
                    bytes.extend_from_slice(&s.to_ne_bytes());
                }
            }
        }
        let mut frame = Frame::new_audio(
            take as u32,
            format,
            args.sample_rate,
            ChannelLayout::unspec(args.channels as i32),
        );
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = vec![FramePlane {
                linesize: bytes.len(),
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
            }];
        }
        enc.send_frame(Some(&frame))
            .map_err(|e| format!("send: {e:?}"))?;
        drain(&mut enc, &mut packets, &mut streaminfo);
        pos += take;
    }
    enc.send_frame(None).map_err(|e| format!("flush: {e:?}"))?;
    drain(&mut enc, &mut packets, &mut streaminfo);
    if streaminfo.len() != 34 {
        return Err("no STREAMINFO side data emitted".to_string());
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80); // last metadata block, type 0 (STREAMINFO)
    out.extend_from_slice(&(streaminfo.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&streaminfo);
    for packet in &packets {
        out.extend_from_slice(packet);
    }
    std::fs::write(&args.output, &out).map_err(|e| format!("write {}: {e}", args.output))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_flags_reject_nonnumeric_values() {
        for (flag, value) in [("--level", "abc"), ("--frame-size", "abc")] {
            let args = [
                "--input",
                "input.raw",
                "--output",
                "output.flac",
                "--sr",
                "44100",
                "--channels",
                "1",
                "--bps",
                "16",
                flag,
                value,
            ];
            let error = match parse_args_from(args) {
                Ok(_) => panic!("{flag} accepted a nonnumeric value"),
                Err(error) => error,
            };
            assert!(error.contains(flag), "{error}");
        }
    }

    #[test]
    fn opt_flag_forwards_key_value_pairs() {
        let args = parse_args_from([
            "--input",
            "input.raw",
            "--output",
            "output.flac",
            "--sr",
            "44100",
            "--channels",
            "1",
            "--bps",
            "16",
            "--opt",
            "max_prediction_order=12",
            "--opt",
            "frame_size=4608",
        ])
        .unwrap();
        assert_eq!(
            args.extra,
            vec![
                ("max_prediction_order".to_string(), "12".to_string()),
                ("frame_size".to_string(), "4608".to_string()),
            ]
        );

        let error = match parse_args_from([
            "--input",
            "i",
            "--output",
            "o",
            "--sr",
            "1",
            "--channels",
            "1",
            "--bps",
            "16",
            "--opt",
            "novalue",
        ]) {
            Ok(_) => panic!("--opt without '=' was accepted"),
            Err(error) => error,
        };
        assert!(error.contains("--opt"), "{error}");
    }
}
