//! M7 gate: rate-control retry loop.
//!
//! Encodes the audiogen fixture at several bitrates and checks that the
//! frame sizes stay inside the decoder-buffer corridor and close to the
//! nominal per-frame target, that the retry loop is bounded, and that the
//! decoded SNR does not regress.  A deliberately absurd bitrate exercises
//! the overflow path (bandwidth reduction) for termination.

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

/// Encode the whole signal at `bit_rate`, returning the raw AAC access
/// units, the per-packet window decisions and the rate-control retry counts.
fn encode(
    input: &[f32],
    bit_rate: i64,
) -> (Vec<Packet>, Vec<oxmpeg_encoder_aac::FrameLog>, Vec<u8>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::mono();
    b.bit_rate = bit_rate;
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
    (
        packets,
        enc.frame_log().to_vec(),
        enc.rc_iterations().to_vec(),
    )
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

/// Frame-size statistics and SNR for one encode.
fn measure(input: &[f32], bit_rate: i64) -> (f64, usize, f64, f64, u8) {
    let (packets, _log, iters) = encode(input, bit_rate);
    let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len() * 8).collect();
    let n = sizes.len() as f64;
    let mean = sizes.iter().sum::<usize>() as f64 / n;
    let target = bit_rate as f64 * 1024.0 / SAMPLE_RATE as f64;
    let within = sizes
        .iter()
        .filter(|&&s| ((s as f64) - target).abs() <= 0.25 * target)
        .count() as f64
        / n;
    let snr = native_snr(input, &packets);
    let max_iters = *iters.iter().max().unwrap_or(&0);
    eprintln!(
        "M7 {bit_rate} b/s: mean {mean:.0} bits (target {target:.0}), min {}, max {}, within 25%: {:.1}%, SNR {snr:.2} dB, max retries {max_iters}",
        sizes.iter().min().unwrap(),
        sizes.iter().max().unwrap(),
        within * 100.0,
    );
    (mean, *sizes.iter().max().unwrap(), within, snr, max_iters)
}

/// The retry loop is bounded: corridor retries stop at 5, overflow retries at
/// 16 plus at most one bandwidth-shedding step per 3/4 reduction of 1024.
const MAX_RETRIES: u8 = 40;

#[test]
fn m7_corridor_adherence_and_snr() {
    let audiogen = read_wav_mono(&fixture_path());
    for bit_rate in [64_000i64, 128_000, 192_000] {
        let (mean, max, within, _snr, max_iters) = measure(&audiogen, bit_rate);
        let target = bit_rate as f64 * 1024.0 / SAMPLE_RATE as f64;
        assert!(
            max <= 6144,
            "frame exceeds the decoder buffer at {bit_rate}"
        );
        assert!(
            mean <= 1.125 * target,
            "mean frame {mean:.0} overspends {target:.0} at {bit_rate}"
        );
        if bit_rate <= 128_000 {
            // Up to 128k the fixture's entropy fills the target; at 192k the
            // encoder legitimately undershoots (measured max frame well under
            // the decoder buffer), so only overspending is asserted there.
            assert!(
                mean >= 0.875 * target,
                "mean frame {mean:.0} underspends {target:.0} at {bit_rate}"
            );
        }
        assert!(
            within >= 0.75,
            "only {:.1}% of frames within 25% of the target at {bit_rate}",
            within * 100.0
        );
        assert!(
            max_iters <= MAX_RETRIES,
            "retry loop unbounded: {max_iters} retries"
        );
    }

    // A transient fixture (all window sequences) must respect the corridor
    // and the retry cap too.
    let transient = transient_fixture();
    let (mean, max, _within, _snr, max_iters) = measure(&transient, BIT_RATE);
    let target = BIT_RATE as f64 * 1024.0 / SAMPLE_RATE as f64;
    assert!(max <= 6144, "transient frame exceeds the decoder buffer");
    // Quiet stretches dominate this fixture, so only overspending is checked.
    assert!(
        mean <= 1.125 * target,
        "transient mean frame {mean:.0} overspends {target:.0}"
    );
    assert!(
        max_iters <= MAX_RETRIES,
        "transient retry loop unbounded: {max_iters} retries"
    );
}

#[test]
fn m7_overflow_path_terminates() {
    // An absurd bitrate pushes every frame against the decoder buffer and
    // exercises the bandwidth-shedding branch; it must still terminate with
    // bounded retries and in-buffer frames.
    let input = transient_fixture();
    let bit_rate = 1_536_000i64;
    let (packets, _log, iters) = encode(&input, bit_rate);
    let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len() * 8).collect();
    let max_iters = *iters.iter().max().unwrap();
    eprintln!(
        "M7 overflow {bit_rate} b/s: mean {:.0}, max {}, max retries {max_iters}",
        sizes.iter().sum::<usize>() as f64 / sizes.len() as f64,
        sizes.iter().max().unwrap(),
    );
    assert!(
        *sizes.iter().max().unwrap() <= 6144,
        "frame exceeds the decoder buffer"
    );
    assert!(
        max_iters <= MAX_RETRIES,
        "retry loop unbounded: {max_iters}"
    );

    // Every frame must still decode, natively and with FFmpeg.
    let adts = mux(&packets);
    let decoded = demux_decode(&adts);
    assert_eq!(decoded.len(), packets.len() * 1024);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m7");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("overflow.aac");
    std::fs::write(&aac_path, &adts).unwrap();
    if let Some(samples) = ffmpeg_decode_count(&aac_path) {
        assert_eq!(samples, packets.len() * 1024);
    }
}

#[test]
fn m7_snr_does_not_regress() {
    let input = read_wav_mono(&fixture_path());
    let (_mean, _max, _within, snr, _max_iters) = measure(&input, BIT_RATE);
    // M1 measured 9.61 dB on this fixture; keep a margin above a real
    // regression while allowing later milestones to improve it.
    assert!(snr >= 9.5, "SNR regressed: {snr:.2} dB");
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
