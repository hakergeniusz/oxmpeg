//! M2.1 gate: short-window infrastructure.
//!
//! Encodes a deterministic transient fixture (alternating quiet sine and
//! 5 ms full-scale noise bursts), checks that the block switcher produces
//! `EIGHT_SHORT_SEQUENCE`, `LONG_START_SEQUENCE` and `LONG_STOP_SEQUENCE`
//! frames, and decodes every frame with both the native `AacDecoder` and
//! FFmpeg's reference decoder.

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
use oxmpeg_encoder_aac::{
    AacEncoder, EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE,
};
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_adts::AdtsDemuxer;
use oxmpeg_format_adts_mux::AdtsMuxer;

const SAMPLE_RATE: u32 = 44_100;

const BIT_RATE: i64 = 128_000;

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

/// Alternating quiet sine and 5 ms full-scale noise bursts.
fn transient_fixture() -> Vec<f32> {
    let mut out = Vec::new();
    let mut seed = Lcg(0x1234_5678_9abc_def0);
    let burst = SAMPLE_RATE as usize * 5 / 1000;
    for _round in 0..4 {
        // 250 ms of a quiet 440 Hz sine.
        for i in 0..SAMPLE_RATE as usize / 4 {
            let t = i as f64 / SAMPLE_RATE as f64;
            out.push((0.05 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32);
        }
        // 5 ms of full-scale noise.
        for _ in 0..burst {
            out.push(seed.next());
        }
    }
    out
}

fn audio_frame(samples: &[f32]) -> Frame {
    let mut frame = Frame::new_audio(
        samples.len() as u32,
        SampleFormat::Fltp,
        SAMPLE_RATE,
        ChannelLayout::mono(),
    );
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
    let audio = frame.audio_mut().unwrap();
    audio.planes.push(FramePlane {
        buffer: Buffer::from_slice(&bytes),
        offset: 0,
        linesize: bytes.len(),
    });
    frame
}

/// Encode the whole signal, returning the raw AAC access units and the
/// per-packet window decisions.
fn encode(input: &[f32]) -> (Vec<Packet>, Vec<oxmpeg_encoder_aac::FrameLog>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::mono();
    b.bit_rate = BIT_RATE;
    let mut enc = AacEncoder::new(&b).expect("open encoder");

    let mut packets = Vec::new();
    for chunk in input.chunks(1024) {
        enc.send_frame(Some(&audio_frame(chunk)))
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
    params.channel_layout = ChannelLayout::mono();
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
/// decoded samples.
fn demux_decode(adts: &[u8]) -> Vec<f32> {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    let params = header.streams[0].codec_params.clone();
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out = Vec::new();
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
                    let plane = &audio.planes[0];
                    let bytes = &plane.buffer.data()[plane.offset..];
                    for c in bytes.chunks_exact(4) {
                        out.push(f32::from_ne_bytes(c.try_into().unwrap()));
                    }
                }
                Err(Error::Again) => break,
                Err(e) => panic!("decode frame: {e:?}"),
            }
        }
    }
    out
}

/// Decode the ADTS file with the reference FFmpeg build, failing on any
/// diagnostic output.  Returns the number of decoded samples.
fn ffmpeg_decode_count(path: &Path) -> Option<usize> {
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
    let data = std::fs::read(&raw).unwrap();
    let _ = std::fs::remove_file(&raw);
    // Walk the RIFF chunks to the data payload.
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return Some(size / 4);
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk in ffmpeg output");
}

#[test]
fn m2_1_transient_fixture_uses_all_window_sequences_and_decodes() {
    let input = transient_fixture();
    let (packets, log) = encode(&input);

    let expected_frames = input.len().div_ceil(1024);
    assert_eq!(packets.len(), expected_frames, "one packet per input frame");
    assert_eq!(log.len(), packets.len(), "one log entry per packet");

    let has_short = log
        .iter()
        .any(|l| l.window_sequence == EIGHT_SHORT_SEQUENCE);
    let has_start = log.iter().any(|l| l.window_sequence == LONG_START_SEQUENCE);
    let has_stop = log.iter().any(|l| l.window_sequence == LONG_STOP_SEQUENCE);
    assert!(has_short, "no EIGHT_SHORT_SEQUENCE frame: {log:?}");
    assert!(has_start, "no LONG_START_SEQUENCE frame: {log:?}");
    assert!(has_stop, "no LONG_STOP_SEQUENCE frame: {log:?}");
    for l in &log {
        if l.window_sequence == EIGHT_SHORT_SEQUENCE {
            let total: u32 = l.grouping.iter().map(|&g| g as u32).sum();
            assert_eq!(total, 8, "grouping must cover 8 windows: {:?}", l.grouping);
        }
    }

    let adts = mux(&packets);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m2");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("transient.aac");
    std::fs::write(&aac_path, &adts).unwrap();

    let native = demux_decode(&adts);
    assert_eq!(native.len(), packets.len() * 1024);

    // Same alignment as the M1 gate: the first decoded frame is the priming
    // output; frame k >= 1 reconstructs source frame k.
    let skip = 1024usize;
    let n = input.len().min(native.len()) - skip;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..n {
        let want = input[skip + i] as f64;
        let got = native[skip + i] as f64;
        signal += want * want;
        noise += (got - want) * (got - want);
    }
    let snr = 10.0 * (signal / noise).log10();
    eprintln!("M2.1 transient fixture native-decode SNR vs source: {snr:.2} dB over {n} samples");

    if let Some(samples) = ffmpeg_decode_count(&aac_path) {
        assert_eq!(
            samples,
            packets.len() * 1024,
            "ffmpeg decoded sample count differs"
        );
    }
}

fn fixture_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audiogen_mono_44100.wav")
}

/// Minimal canonical PCM WAV reader (mono, 16-bit integer or 32-bit float).
fn read_wav_mono(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12;
    let mut channels = 0u16;
    let mut tag = 0u16;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &data[pos + 8..pos + 8 + size];
        match id {
            b"fmt " => {
                tag = u16::from_le_bytes(body[0..2].try_into().unwrap());
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            }
            b"data" => {
                assert_eq!(channels, 1, "wav must be mono");
                return match tag {
                    1 => body
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as f32 / 32768.0)
                        .collect(),
                    3 => body
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    other => panic!("unsupported wav codec tag {other}"),
                };
            }
            _ => {}
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk in wav file");
}

/// Native-decode SNR against the source, with the M1 gate's alignment.
fn native_snr(input: &[f32], packets: &[Packet]) -> f64 {
    let adts = mux(packets);
    let native = demux_decode(&adts);
    let skip = 1024usize;
    let n = input.len().min(native.len()) - skip;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..n {
        let want = input[skip + i] as f64;
        let got = native[skip + i] as f64;
        signal += want * want;
        noise += (got - want) * (got - want);
    }
    10.0 * (signal / noise).log10()
}

#[test]
fn m2_2_lame_window_decisions_are_documented_and_snr_holds() {
    // Audiogen: M1's baseline fixture. Measured M1 SNR 9.61 dB; M2.2 must not
    // regress it.
    let audiogen = read_wav_mono(&fixture_path());
    let (packets, log) = encode(&audiogen);
    let snr = native_snr(&audiogen, &packets);
    let mut counts = [0usize; 4];
    for l in &log {
        counts[l.window_sequence as usize] += 1;
    }
    let groupings: std::collections::BTreeSet<[u8; 8]> = log
        .iter()
        .filter(|l| l.window_sequence == EIGHT_SHORT_SEQUENCE)
        .map(|l| l.grouping)
        .collect();
    eprintln!(
        "M2.2 audiogen: SNR {snr:.2} dB, sequences [only_long {}, long_start {}, short {}, long_stop {}], groupings {groupings:?}",
        counts[0], counts[1], counts[2], counts[3]
    );
    assert!(
        snr >= 9.5,
        "SNR regressed vs the M1 baseline of 9.61 dB: {snr:.2} dB"
    );

    // Frame-size corridor: never over the decoder buffer, mean close to the
    // nominal per-frame target.
    let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len() * 8).collect();
    assert!(
        *sizes.iter().max().unwrap() <= 6144,
        "frame exceeds 6144 bits"
    );
    let mean = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;
    let target = BIT_RATE as f64 * 1024.0 / SAMPLE_RATE as f64;
    assert!(
        (mean - target).abs() <= 0.125 * target,
        "mean frame size {mean:.0} bits outside 12.5% of {target:.0}"
    );

    // Both decoders must accept every frame.
    let adts = mux(&packets);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m2");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("m2_2.aac");
    std::fs::write(&aac_path, &adts).unwrap();
    if let Some(samples) = ffmpeg_decode_count(&aac_path) {
        assert_eq!(samples, packets.len() * 1024);
    }

    // Transient fixture: block switching must engage and grouping must cover
    // every short frame.
    let transient = transient_fixture();
    let (packets_t, log_t) = encode(&transient);
    let mut counts_t = [0usize; 4];
    for l in &log_t {
        counts_t[l.window_sequence as usize] += 1;
    }
    let groupings_t: std::collections::BTreeSet<[u8; 8]> = log_t
        .iter()
        .filter(|l| l.window_sequence == EIGHT_SHORT_SEQUENCE)
        .map(|l| l.grouping)
        .collect();
    let snr_t = native_snr(&transient, &packets_t);
    eprintln!(
        "M2.2 transient: SNR {snr_t:.2} dB, sequences [only_long {}, long_start {}, short {}, long_stop {}], groupings {groupings_t:?}",
        counts_t[0], counts_t[1], counts_t[2], counts_t[3]
    );
    assert!(counts_t[2] > 0, "no short frames on transient content");
    assert!(counts_t[1] > 0, "no LONG_START frames on transient content");
    assert!(counts_t[3] > 0, "no LONG_STOP frames on transient content");
    for l in &log_t {
        if l.window_sequence == EIGHT_SHORT_SEQUENCE {
            let total: u32 = l.grouping.iter().map(|&g| g as u32).sum();
            assert_eq!(total, 8);
        }
    }
}
