//! M3 gate: stereo CPE with a common window and M/S.
//!
//! Encodes a deterministic stereo signal (an audiogen-style sequence: fully
//! correlated tones first, then independent noise, unrelated per-channel
//! ramps and an anti-correlated tremolo), checks that mid/side is actually
//! selected on the correlated part, decodes every frame with both the native
//! `AacDecoder` and FFmpeg's reference decoder, and measures the per-channel
//! SNR against the source.

use std::io::SeekFrom;
use std::path::Path;
use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_aac::AacEncoder;
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_adts::AdtsDemuxer;
use oxmpeg_format_adts_mux::AdtsMuxer;

const SAMPLE_RATE: u32 = 44_100;
const BIT_RATE: i64 = 192_000;

/// Deterministic pseudo-random noise in [-1, 1] (LCG, no external state).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32
    }
}

/// Stereo variant of FFmpeg's audiogen signal: correlated tones, independent
/// noise, unrelated per-channel ramps and an anti-correlated tremolo.
fn stereo_fixture() -> (Vec<f32>, Vec<f32>) {
    let mut l = Vec::new();
    let mut r = Vec::new();
    let sr = SAMPLE_RATE as f64;
    let mut push = |a: f64, b: f64| {
        l.push(a as f32);
        r.push(b as f32);
    };

    // 1 s of a 1 kHz sine, identical channels.
    for i in 0..SAMPLE_RATE as usize {
        let v = 0.3 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / sr).sin();
        push(v, v);
    }
    // 1 s of a 100 Hz -> 10 kHz sweep, identical channels.
    let mut phase = 0.0f64;
    for i in 0..SAMPLE_RATE as usize {
        let f = 100.0 + 9900.0 * i as f64 / sr;
        phase += 2.0 * std::f64::consts::PI * f / sr;
        let v = 0.25 * phase.sin();
        push(v, v);
    }
    // 0.5 s quiet noise and 0.5 s loud noise, independent channels.
    let mut seed = Lcg(0x1234_5678_9abc_def0);
    for i in 0..SAMPLE_RATE as usize {
        let amp = if i < SAMPLE_RATE as usize / 2 {
            0.08
        } else {
            0.5
        };
        let a = seed.next() as f64 * amp;
        let b = seed.next() as f64 * amp;
        push(a, b);
    }
    // 1 s of unrelated per-channel ramps.
    let mut pl = 0.0f64;
    let mut pr = 0.0f64;
    for i in 0..SAMPLE_RATE as usize {
        pl += 2.0 * std::f64::consts::PI * (200.0 + 3000.0 * i as f64 / sr) / sr;
        pr += 2.0 * std::f64::consts::PI * (4000.0 - 2500.0 * i as f64 / sr) / sr;
        push(0.2 * pl.sin(), 0.2 * pr.sin());
    }
    // 2 s of a 500 Hz tone with complementary amplitude envelopes.
    let mut phase = 0.0f64;
    let mut ampphase = 0.0f64;
    for _ in 0..2 * SAMPLE_RATE as usize {
        let amp = 0.5 + 0.5 * ampphase.cos();
        let v = phase.sin();
        push(0.35 * amp * v, 0.35 * (1.0 - amp) * v);
        phase += 2.0 * std::f64::consts::PI * 500.0 / sr;
        ampphase += 2.0 * std::f64::consts::PI * 2.0 / sr;
    }
    (l, r)
}

fn audio_frame(l: &[f32], r: &[f32]) -> Frame {
    let mut frame = Frame::new_audio(
        l.len() as u32,
        SampleFormat::Fltp,
        SAMPLE_RATE,
        ChannelLayout::stereo(),
    );
    let audio = frame.audio_mut().unwrap();
    for samples in [l, r] {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
    }
    frame
}

/// Encode the whole signal, returning the raw AAC access units and the
/// per-packet frame log.
fn encode(l: &[f32], r: &[f32]) -> (Vec<Packet>, Vec<oxmpeg_encoder_aac::FrameLog>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::stereo();
    b.bit_rate = BIT_RATE;
    let mut enc = AacEncoder::new(&b).expect("open encoder");

    let mut packets = Vec::new();
    for (cl, cr) in l.chunks(1024).zip(r.chunks(1024)) {
        enc.send_frame(Some(&audio_frame(cl, cr)))
            .expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            packets.push(pkt);
        }
    }
    enc.send_frame(None).expect("flush");
    while let Ok(pkt) = enc.receive_packet() {
        packets.push(pkt);
    }
    (packets, enc.frame_log().to_vec())
}

/// In-memory seekable IO shared with the caller.
struct MemoryIo {
    shared: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new() -> (Self, std::sync::Arc<std::sync::Mutex<Vec<u8>>>) {
        let shared = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Self {
                shared: std::sync::Arc::clone(&shared),
                pos: 0,
            },
            shared,
        )
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let shared = self.shared.lock().unwrap();
        let n = buf.len().min(shared.len().saturating_sub(self.pos));
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        if shared.len() < self.pos + buf.len() {
            shared.resize(self.pos + buf.len(), 0);
        }
        shared[self.pos..self.pos + buf.len()].copy_from_slice(buf);
        self.pos += buf.len();
        Ok(buf.len())
    }
    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        let new = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => shared.len() as i64 + d,
        };
        assert!(new >= 0);
        self.pos = new as usize;
        Ok(self.pos as u64)
    }
    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }
    fn size(&mut self) -> Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }
    fn is_seekable(&self) -> bool {
        true
    }
}

/// Mux the packets into an ADTS stream.
fn mux(packets: &[Packet]) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = SAMPLE_RATE;
    params.sample_format = SampleFormat::Fltp;
    params.channel_layout = ChannelLayout::stereo();
    let stream = Stream::new(0, params);
    let mut muxer = AdtsMuxer::new();
    muxer.write_header(&mut out, &[stream]).expect("mux header");
    for pkt in packets {
        muxer.write_packet(&mut out, pkt).expect("mux packet");
    }
    muxer.write_trailer(&mut out).expect("mux trailer");
    out.flush().expect("flush");
    shared.lock().unwrap().clone()
}

/// Demux an ADTS stream and decode it with the native decoder.  Returns the
/// per-channel decoded samples.
fn demux_decode(adts: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    assert_eq!(header.streams.len(), 1);
    let params = header.streams[0].codec_params.clone();
    assert_eq!(params.sample_rate, SAMPLE_RATE);
    assert_eq!(params.channel_layout.nb_channels, 2);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");

    let mut out = (Vec::new(), Vec::new());
    loop {
        let pkt = match demuxer.read_packet(&mut inp) {
            Ok(p) => p,
            Err(Error::Eof) => break,
            Err(e) => panic!("demux packet: {e:?}"),
        };
        dec.send_packet(Some(&pkt)).expect("decode packet");
        loop {
            match dec.receive_frame() {
                Ok(frame) => {
                    let FrameData::Audio(audio) = &frame.data else {
                        panic!("expected audio frame");
                    };
                    assert_eq!(audio.nb_samples, 1024, "frame must be 1024 samples");
                    assert_eq!(audio.planes.len(), 2, "stereo output must be planar");
                    for (c, out) in [&mut out.0, &mut out.1].into_iter().enumerate() {
                        let plane = &audio.planes[c];
                        let bytes = &plane.buffer.data()[plane.offset..];
                        for v in bytes.chunks_exact(4) {
                            out.push(f32::from_ne_bytes(v.try_into().unwrap()));
                        }
                    }
                }
                Err(Error::Again) => break,
                Err(e) => panic!("decode frame: {e:?}"),
            }
        }
    }
    out
}

/// Minimal canonical PCM WAV reader for 32-bit float stereo (FFmpeg output).
fn read_wav_stereo_f32(path: &Path) -> (Vec<f32>, Vec<f32>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&data[0..4], b"RIFF");
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &data[pos + 8..pos + 8 + size];
        if id == b"data" {
            let mut l = Vec::new();
            let mut r = Vec::new();
            for s in body.chunks_exact(8) {
                l.push(f32::from_le_bytes(s[0..4].try_into().unwrap()));
                r.push(f32::from_le_bytes(s[4..8].try_into().unwrap()));
            }
            return (l, r);
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk in wav file");
}

/// Decode with the reference FFmpeg build, failing on any diagnostic output.
fn ffmpeg_decode(path: &Path) -> Option<(Vec<f32>, Vec<f32>)> {
    let ff = std::env::var("FFMPEG_G")
        .unwrap_or_else(|_| "/var/cache/zstd5/aac1/ffsrc/ffmpeg_g".to_string());
    if !Path::new(&ff).exists() {
        eprintln!("FFmpeg binary not found at {ff}; skipping cross-decoder check");
        return None;
    }
    let raw = path.with_extension("ff.wav");
    let out = Command::new(&ff)
        .arg("-v")
        .arg("error")
        .arg("-y")
        .arg("-i")
        .arg(path)
        .arg("-c:a")
        .arg("pcm_f32le")
        .arg("-f")
        .arg("wav")
        .arg(&raw)
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "ffmpeg wrote to stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let decoded = read_wav_stereo_f32(&raw);
    let _ = std::fs::remove_file(&raw);
    Some(decoded)
}

/// Per-channel SNR against the source with the M1 alignment: the first
/// decoded frame is the priming output, frame k >= 1 reconstructs source
/// frame k.
fn snr_per_channel(input: &[f32], decoded: &[f32]) -> f64 {
    let skip = 1024usize;
    let n = input.len().min(decoded.len()) - skip;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..n {
        let want = input[skip + i] as f64;
        let got = decoded[skip + i] as f64;
        signal += want * want;
        noise += (got - want) * (got - want);
    }
    10.0 * (signal / noise).log10()
}

/// Left channel with sharp noise bursts over a quiet bed, right channel a
/// steady tone: the per-channel block switchers must disagree on some frames,
/// producing a CPE without a common window.
fn disjoint_windows_fixture() -> (Vec<f32>, Vec<f32>) {
    let mut l = Vec::new();
    let mut r = Vec::new();
    let mut seed = Lcg(0x0bad_c0de_1234_5678);
    let sr = SAMPLE_RATE as f64;
    for i in 0..SAMPLE_RATE as usize * 3 {
        let t = i as f64 / sr;
        let bed = 0.02 * (2.0 * std::f64::consts::PI * 220.0 * t).sin();
        let burst = (i % 11_025) < 220; // 5 ms burst every 250 ms
        l.push(if burst { seed.next() } else { bed as f32 });
        r.push((0.05 * (2.0 * std::f64::consts::PI * 300.0 * t).sin()) as f32);
    }
    (l, r)
}

#[test]
fn m3_stereo_disjoint_windows_without_common_window() {
    let (left, right) = disjoint_windows_fixture();
    let (packets, log) = encode(&left, &right);
    let common = log.iter().filter(|l| l.common_window).count();
    let split = log.len() - common;
    eprintln!(
        "common-window frames {common}, split frames {split} of {}",
        log.len()
    );
    assert!(
        split > 0,
        "fixture never produced a CPE without a common window"
    );

    // Both decoders must accept every frame of the split-ICS stream.
    let adts = mux(&packets);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m3");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("disjoint.aac");
    std::fs::write(&aac_path, &adts).unwrap();

    let (dl, dr) = demux_decode(&adts);
    assert_eq!(dl.len(), packets.len() * 1024);
    assert_eq!(dr.len(), packets.len() * 1024);
    let snr_l = snr_per_channel(&left, &dl);
    let snr_r = snr_per_channel(&right, &dr);
    eprintln!("disjoint-window stereo SNR: L {snr_l:.2} dB, R {snr_r:.2} dB");
    assert!(snr_l >= 5.0, "left channel SNR too low: {snr_l:.2} dB");
    assert!(snr_r >= 5.0, "right channel SNR too low: {snr_r:.2} dB");

    if let Some((fl, fr)) = ffmpeg_decode(&aac_path) {
        assert_eq!(fl.len(), dl.len(), "ffmpeg sample count differs");
        assert_eq!(fr.len(), dr.len(), "ffmpeg sample count differs");
    }
}

#[test]
fn m3_stereo_cpe_ms_roundtrip() {
    let (left, right) = stereo_fixture();
    assert_eq!(left.len(), right.len());
    let (packets, log) = encode(&left, &right);
    assert_eq!(packets.len(), left.len().div_ceil(1024));
    assert_eq!(log.len(), packets.len());

    // M/S must be selected on the correlated content (the first ~2 s are
    // identical in both channels).
    let correlated_frames = 2 * SAMPLE_RATE as usize / 1024;
    let ms_frames = log[..correlated_frames]
        .iter()
        .filter(|l| l.ms_mode != 0)
        .count();
    let ms_bands: u32 = log.iter().map(|l| l.ms_bands as u32).sum();
    eprintln!("M/S: {ms_frames}/{correlated_frames} correlated frames, {ms_bands} bands total");
    assert!(
        ms_frames * 2 >= correlated_frames,
        "M/S not selected on correlated content: {ms_frames}/{correlated_frames}"
    );
    assert!(ms_bands > 0, "no M/S band was ever selected");

    // Frame-size corridor: never over the decoder buffer, mean close to the
    // nominal per-frame target.
    let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len() * 8).collect();
    assert!(
        *sizes.iter().max().unwrap() <= 6144 * 2,
        "frame exceeds the stereo decoder buffer"
    );
    let mean = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;
    let target = BIT_RATE as f64 * 1024.0 / SAMPLE_RATE as f64;
    assert!(
        (mean - target).abs() <= 0.125 * target,
        "mean frame size {mean:.0} bits outside 12.5% of {target:.0}"
    );

    let adts = mux(&packets);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m3");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("stereo.aac");
    std::fs::write(&aac_path, &adts).unwrap();

    // Native decoder: every frame must decode and the SNR must hold per
    // channel.
    let (dl, dr) = demux_decode(&adts);
    assert_eq!(dl.len(), packets.len() * 1024);
    assert_eq!(dr.len(), packets.len() * 1024);
    let snr_l = snr_per_channel(&left, &dl);
    let snr_r = snr_per_channel(&right, &dr);
    eprintln!("native stereo SNR: L {snr_l:.2} dB, R {snr_r:.2} dB");
    assert!(snr_l >= 9.0, "left channel SNR too low: {snr_l:.2} dB");
    assert!(snr_r >= 9.0, "right channel SNR too low: {snr_r:.2} dB");

    // Cross-decoder: FFmpeg must accept every frame without diagnostics.
    if let Some((fl, fr)) = ffmpeg_decode(&aac_path) {
        assert_eq!(fl.len(), dl.len(), "ffmpeg sample count differs");
        assert_eq!(fr.len(), dr.len(), "ffmpeg sample count differs");
        let mut max_delta = 0.0f32;
        for (&a, &b) in dl.iter().zip(&fl).chain(dr.iter().zip(&fr)) {
            max_delta = max_delta.max((a - b).abs());
        }
        eprintln!("cross-decoder max delta {max_delta:.3e}");
        assert!(max_delta < 1e-6, "cross-decoder max delta {max_delta}");
    }
}
