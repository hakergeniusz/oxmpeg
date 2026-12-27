//! Shared helpers for the MP2 encoder integration tests.
#![allow(dead_code)]

use std::process::Command;

use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_mp2::Mp2Encoder;

pub const FRAME: usize = oxmpeg_encoder_mp2::MPA_FRAME_SIZE;

/// Deterministic test signal, interleaved S16.
///
/// `kind` 0 is a pure sine, 1 a tone + noise mix, 2 noise only.
pub fn fixture(channels: usize, samples: usize, rate: u32, kind: u8, seed: u32) -> Vec<i16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(samples * channels);
    for i in 0..samples {
        let t = i as f64 / rate as f64;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = ((state >> 8) as f64 / (1 << 24) as f64) - 0.5;
        for c in 0..channels {
            let phase = 0.7 * c as f64;
            let v = match kind {
                0 => 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t + phase).sin(),
                1 => {
                    0.35 * (2.0 * std::f64::consts::PI * 440.0 * t + phase).sin()
                        + 0.2 * (2.0 * std::f64::consts::PI * 3000.0 * t + phase).sin()
                        + 0.05 * noise
                }
                _ => 0.25 * noise,
            };
            out.push((v * 32767.0).clamp(-32768.0, 32767.0) as i16);
        }
    }
    out
}

pub fn audio_frame(samples: &[i16], channels: usize, rate: u32) -> Frame {
    let mut frame = Frame::new_audio(
        (samples.len() / channels) as u32,
        SampleFormat::S16,
        rate,
        ChannelLayout::unspec(channels as i32),
    );
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
    frame.audio_mut().unwrap().planes.push(FramePlane {
        buffer: Buffer::from_slice(&bytes),
        offset: 0,
        linesize: 2 * channels,
    });
    frame
}

/// Encode the whole signal; returns the packets in order.
pub fn encode(input: &[i16], channels: usize, rate: u32, bitrate: i64) -> Vec<Packet> {
    encode_opts(
        input,
        channels,
        rate,
        bitrate,
        oxmpeg_encoder_mp2::MpaOptions::default(),
    )
}

/// Encode the whole signal with explicit encoder options.
pub fn encode_opts(
    input: &[i16],
    channels: usize,
    rate: u32,
    bitrate: i64,
    options: oxmpeg_encoder_mp2::MpaOptions,
) -> Vec<Packet> {
    let mut b = EncoderBuilder::new(CodecId::Mp2, MediaType::Audio);
    b.sample_rate = rate;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = ChannelLayout::unspec(channels as i32);
    b.bit_rate = bitrate;
    b.options.set("psy", u8::from(options.psy).to_string());
    b.options
        .set("joint_stereo", u8::from(options.joint_stereo).to_string());
    let mut enc = Mp2Encoder::new(&b).expect("open encoder");

    // Feed in uneven chunks to exercise the internal buffering.
    let mut packets = Vec::new();
    let mut pos = 0;
    let mut chunk = 333;
    while pos < input.len() {
        let end = (pos + chunk * channels).min(input.len());
        enc.send_frame(Some(&audio_frame(&input[pos..end], channels, rate)))
            .expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            assert!(!pkt.data.data().is_empty());
            packets.push(pkt);
        }
        pos = end;
        chunk = if chunk == 333 { 1000 } else { 333 };
    }
    enc.send_frame(None).expect("drain");
    while let Ok(pkt) = enc.receive_packet() {
        packets.push(pkt);
    }
    packets
}

pub fn concat(packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in packets {
        out.extend_from_slice(p.data.data());
    }
    out
}

/// Parsed MPEG audio layer II header fields.
pub struct Header {
    pub version_lsf: bool,
    pub bitrate_index: u32,
    pub sample_rate_index: u32,
    pub padding: bool,
    pub channels: usize,
    pub frame_bytes: usize,
}

pub fn parse_header(frame: &[u8]) -> Header {
    let h = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]);
    assert_eq!(h >> 21, 0x7ff, "sync");
    let version_lsf = (h >> 19) & 1 == 0;
    assert_eq!((h >> 17) & 0b11, 0b10, "layer II");
    assert_eq!((h >> 16) & 1, 1, "no CRC");
    let bitrate_index = (h >> 12) & 0xf;
    let sample_rate_index = (h >> 10) & 0b11;
    let padding = (h >> 9) & 1 == 1;
    let mode = (h >> 6) & 0b11;
    let channels = if mode == 3 { 1 } else { 2 };
    let bitrates_mpeg1 = [
        0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
    ];
    let bitrates_lsf = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
    let rates = [44100, 48000, 32000];
    let bitrate = if version_lsf {
        bitrates_lsf[bitrate_index as usize]
    } else {
        bitrates_mpeg1[bitrate_index as usize]
    };
    let rate = rates[sample_rate_index as usize] >> usize::from(version_lsf);
    let frame_bytes = (bitrate as usize * 1000 * 1152 / (8 * rate)) + usize::from(padding);
    Header {
        version_lsf,
        bitrate_index,
        sample_rate_index,
        padding,
        channels,
        frame_bytes,
    }
}

/// Split a raw stream into frames by walking the headers.
pub fn split_frames(data: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let h = parse_header(&data[pos..]);
        assert!(pos + h.frame_bytes <= data.len(), "truncated frame");
        frames.push(&data[pos..pos + h.frame_bytes]);
        pos += h.frame_bytes;
    }
    assert_eq!(pos, data.len(), "trailing bytes after the last frame");
    frames
}

pub fn bitrate_index(rate: u32, bitrate: i64) -> u32 {
    let lsf = matches!(rate, 16000 | 22050 | 24000);
    let table: &[u32] = if lsf {
        &[0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    } else {
        &[
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ]
    };
    let kbps = (bitrate / 1000) as u32;
    table.iter().position(|&b| b == kbps).unwrap() as u32
}

/// A unique scratch directory under `TMPDIR`, removed on drop.
pub struct Scratch(std::path::PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("oxmpeg-mp2-{name}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

/// Decode an MPEG audio file through oxmpeg (symphonia demuxer + decoder) and
/// return per-channel samples.
pub fn decode_oxmpeg(path: &str) -> Vec<Vec<f64>> {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_format::context::InputContext;

    let mut ctx = InputContext::open(path).unwrap();
    let params = ctx.streams[0].codec_params.clone();
    let channels = params.channel_layout.nb_channels.max(1) as usize;
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    let mut out = vec![Vec::new(); channels];
    let push = |frame: &Frame, out: &mut Vec<Vec<f64>>| {
        let Some(a) = frame.audio() else { return };
        let n = a.nb_samples as usize;
        match a.format {
            SampleFormat::Fltp => {
                for (c, o) in out.iter_mut().enumerate() {
                    let plane = &a.planes[c];
                    let data = &plane.buffer.data()[plane.offset..];
                    for v in data.chunks_exact(4).take(n) {
                        o.push(f32::from_ne_bytes(v.try_into().unwrap()) as f64 * 32768.0);
                    }
                }
            }
            SampleFormat::Flt => {
                let plane = &a.planes[0];
                let data = &plane.buffer.data()[plane.offset..];
                for s in data.chunks_exact(4 * channels).take(n) {
                    for (c, o) in out.iter_mut().enumerate() {
                        let raw = &s[c * 4..(c + 1) * 4];
                        o.push(f32::from_ne_bytes(raw.try_into().unwrap()) as f64 * 32768.0);
                    }
                }
            }
            SampleFormat::S16 => {
                let plane = &a.planes[0];
                let data = &plane.buffer.data()[plane.offset..];
                for s in data.chunks_exact(2 * channels).take(n) {
                    for (c, o) in out.iter_mut().enumerate() {
                        let raw = &s[c * 2..(c + 1) * 2];
                        o.push(i16::from_ne_bytes(raw.try_into().unwrap()) as f64);
                    }
                }
            }
            other => panic!("unexpected decoded sample format {other:?}"),
        }
    };
    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet)).unwrap();
                loop {
                    match decoder.receive_frame() {
                        Ok(frame) => push(&frame, &mut out),
                        Err(Error::Again) => break,
                        Err(e) => panic!("decoder error: {e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).unwrap();
    loop {
        match decoder.receive_frame() {
            Ok(frame) => push(&frame, &mut out),
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("drain error: {e}"),
        }
    }
    out
}

/// Decode an MPEG audio file with the reference ffmpeg CLI.
pub fn decode_ffmpeg(path: &str, channels: usize) -> Option<Vec<Vec<f64>>> {
    let ffmpeg = find_program("ffmpeg")?;
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i", path])
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "-"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mut ch = vec![Vec::new(); channels];
    for s in out.stdout.chunks_exact(2 * channels) {
        for (c, o) in ch.iter_mut().enumerate() {
            o.push(i16::from_le_bytes([s[2 * c], s[2 * c + 1]]) as f64);
        }
    }
    Some(ch)
}

pub fn interleaved_to_channels(samples: &[i16], channels: usize) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new(); channels];
    for s in samples.chunks_exact(channels) {
        for (c, o) in out.iter_mut().enumerate() {
            o.push(s[c] as f64);
        }
    }
    out
}

/// Best alignment and SNR of `dec` against `src`, searching `max_delay`
/// samples.  Returns (delay, snr dB).
pub fn best_snr(src: &[Vec<f64>], dec: &[Vec<f64>], max_delay: usize) -> (usize, f64) {
    let channels = src.len().min(dec.len());
    let n = src
        .iter()
        .chain(dec.iter())
        .map(Vec::len)
        .min()
        .unwrap_or(0);
    // Coarse alignment by maximizing correlation on a slice.  The probe
    // stays well below the signal length so that delays up to `max_delay`
    // remain searchable.
    let probe = n.min(2048);
    let mut best = (0usize, f64::MIN);
    for d in 0..=max_delay.min(n.saturating_sub(probe)) {
        let mut score = 0.0;
        for c in 0..channels {
            for i in (0..probe).step_by(8) {
                score += src[c][i] * dec[c][i + d];
            }
        }
        if score > best.1 {
            best = (d, score);
        }
    }
    let delay = best.0;
    (delay, snr_at(src, dec, delay))
}

/// SNR of dec against src at a fixed delay, in dB.
pub fn snr_at(src: &[Vec<f64>], dec: &[Vec<f64>], delay: usize) -> f64 {
    let channels = src.len().min(dec.len());
    let n = src
        .iter()
        .chain(dec.iter())
        .map(Vec::len)
        .min()
        .unwrap_or(0);
    let mut sig = 0.0;
    let mut err = 0.0;
    for c in 0..channels {
        for i in 0..n - delay {
            sig += src[c][i] * src[c][i];
            let e = src[c][i] - dec[c][i + delay];
            err += e * e;
        }
    }
    10.0 * (sig / err.max(1e-9)).log10()
}
