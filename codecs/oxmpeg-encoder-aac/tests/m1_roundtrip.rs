//! M1 gate: smallest decodable AAC-LC stream.
//!
//! Encodes the repo's `oxmpeg-audiogen` signal (mono 44.1 kHz) at 128 kbit/s,
//! muxes with the ADTS muxer, demuxes with the ADTS demuxer and decodes every
//! frame with the native `AacDecoder`.  When an FFmpeg binary is available
//! (`FFMPEG_G` env var or the default reference build) the stream is also
//! decoded with FFmpeg and both PCM outputs are compared sample by sample.

use std::io::SeekFrom;
use std::path::{Path, PathBuf};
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

fn fixture_path() -> PathBuf {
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

/// Encode the whole signal, returning the raw AAC access units.
fn encode(input: &[f32]) -> Vec<Packet> {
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
    packets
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

/// Mux the packets into an ADTS stream with the new muxer crate.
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

/// Demux an ADTS stream and decode it with the native decoder.
///
/// Returns the decoded mono samples and the total duration announced by the
/// demuxer's packet timeline (last pts + duration).
fn demux_decode(adts: &[u8]) -> (Vec<f32>, usize) {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    assert_eq!(header.streams.len(), 1);
    let params = header.streams[0].codec_params.clone();
    assert_eq!(params.sample_rate, SAMPLE_RATE);
    assert_eq!(params.channel_layout.nb_channels, 1);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");

    let mut out = Vec::new();
    let mut timeline = 0usize;
    loop {
        let pkt = match demuxer.read_packet(&mut inp) {
            Ok(p) => p,
            Err(Error::Eof) => break,
            Err(e) => panic!("demux packet: {e:?}"),
        };
        timeline = timeline.max((pkt.pts + pkt.duration).max(0) as usize);
        dec.send_packet(Some(&pkt)).expect("decode packet");
        loop {
            match dec.receive_frame() {
                Ok(frame) => {
                    let FrameData::Audio(audio) = &frame.data else {
                        panic!("expected audio frame");
                    };
                    assert_eq!(audio.nb_samples, 1024, "frame must be 1024 samples");
                    assert_eq!(audio.planes.len(), 1);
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
    (out, timeline)
}

/// Decode with FFmpeg if a reference binary is available.
fn ffmpeg_decode(path: &Path) -> Option<Vec<f32>> {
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
    let decoded = read_wav_mono(&raw);
    let _ = std::fs::remove_file(&raw);
    Some(decoded)
}

/// Check the stream metadata with the system ffprobe, when it is installed.
fn ffprobe_check(path: &Path, input_samples: usize) {
    let out = match Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-count_packets")
        .arg("-show_entries")
        .arg("stream=codec_name,sample_rate,channels,duration,nb_read_packets")
        .arg("-of")
        .arg("default=noprint_wrappers=1")
        .arg(path)
        .output()
    {
        Ok(o) => o,
        Err(_) => {
            eprintln!("ffprobe not available; skipping metadata check");
            return;
        }
    };
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let mut fields = std::collections::HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            fields.insert(k.to_string(), v.to_string());
        }
    }
    assert_eq!(fields.get("codec_name").map(String::as_str), Some("aac"));
    assert_eq!(fields.get("sample_rate").map(String::as_str), Some("44100"));
    assert_eq!(fields.get("channels").map(String::as_str), Some("1"));

    // Exact duration from the packet count: every ADTS frame carries 1024
    // samples and ffprobe parsed every frame header, so this is a measurement
    // of the stream timeline, not an estimate.  The encoder emits one packet
    // per input frame.
    let packets: usize = fields["nb_read_packets"].parse().unwrap();
    assert_eq!(
        packets,
        input_samples.div_ceil(1024),
        "ffprobe read {packets} packets for {input_samples} input samples"
    );
    let timeline_samples = packets * 1024;

    // ffprobe's ADTS duration, in contrast, is a heuristic: the ADTS header
    // carries no duration, so ffprobe averages the bitrate of the first
    // frames it probes and extrapolates it over the file size.  It tracks how
    // the encoder spreads bits in the first second and can be far off even
    // for a correct stream (the reference FFmpeg encoder is ~18% long on this
    // fixture; PNS's smaller first frame reads ~11% long).  Only a sanity
    // bound against the measured timeline is kept; the exact duration is
    // asserted above and from the demuxer's packet timeline below.
    let duration: f64 = fields["duration"].parse().unwrap();
    let expected = timeline_samples as f64 / SAMPLE_RATE as f64;
    eprintln!("ffprobe duration {duration:.3} s (packet timeline {expected:.3} s; heuristic)");
    assert!(
        (duration - expected).abs() < 0.2 * expected,
        "ffprobe duration {duration} vs packet timeline {expected}"
    );
}

/// The MP4 edit list trims the tail: the last packet carries the padding
/// beyond the real input. There is no priming delay to trim (decoded frame k
/// already reconstructs source frame k).
#[test]
fn m1_packets_carry_padding_trim_without_priming() {
    let input = read_wav_mono(&fixture_path());
    let packets = encode(&input);
    assert!(packets.iter().all(|p| p.trim_start == 0));
    let (last, head) = packets.split_last().unwrap();
    assert!(head.iter().all(|p| p.trim_end == 0));
    let media: u64 = packets.iter().map(|p| p.duration as u64).sum();
    assert_eq!(u64::from(last.trim_end), media - input.len() as u64);
}

#[test]
fn m1_encodes_a_decodable_aac_lc_stream() {
    let input = read_wav_mono(&fixture_path());
    assert!(input.len() > SAMPLE_RATE as usize * 5);

    let packets = encode(&input);
    let expected_frames = input.len().div_ceil(1024);
    assert_eq!(packets.len(), expected_frames, "one packet per input frame");

    let adts = mux(&packets);
    let workdir = std::env::temp_dir().join("oxmpeg-aac-m1");
    std::fs::create_dir_all(&workdir).unwrap();
    let aac_path = workdir.join("audiogen_mono_44100.aac");
    std::fs::write(&aac_path, &adts).unwrap();
    ffprobe_check(&aac_path, input.len());

    // Native decoder through the ADTS demuxer: every frame must decode.
    let (decoded, timeline_samples) = demux_decode(&adts);
    assert_eq!(decoded.len(), packets.len() * 1024);

    // The packet timeline covers the input within one frame.
    assert_eq!(timeline_samples, packets.len() * 1024);
    assert!(
        timeline_samples.abs_diff(input.len()) < 1024,
        "duration off by more than one frame: {timeline_samples} vs {}",
        input.len()
    );

    // The first decoded frame is the decoder's priming output (the encoder
    // emits nothing for its first input frame); frame k >= 1 reconstructs
    // source frame k.  Skip the priming frame and the padded tail.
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
    let snr = 10.0 * (signal / noise).log10();
    eprintln!("native decode SNR vs source: {snr:.2} dB over {n} samples");
    // Measured value; a regression below this is a finding, not a pass.
    assert!(snr > 9.0, "SNR vs source too low: {snr:.2} dB");

    // Cross-decoder comparison.
    if let Some(reference) = ffmpeg_decode(&aac_path) {
        assert_eq!(reference.len(), decoded.len(), "frame count differs");
        let mut max_delta = 0.0f32;
        let mut ref_signal = 0.0f64;
        let mut diff_energy = 0.0f64;
        for (&a, &b) in decoded.iter().zip(&reference) {
            let d = (a - b).abs();
            max_delta = max_delta.max(d);
            ref_signal += (b as f64) * (b as f64);
            diff_energy += (a as f64 - b as f64) * (a as f64 - b as f64);
        }
        let delta_snr = 10.0 * (ref_signal / diff_energy).log10();
        eprintln!("cross-decoder max delta {max_delta:.3e}, SNR {delta_snr:.1} dB");
        assert!(max_delta < 1e-6, "cross-decoder max delta {max_delta}");
    }
}
