//! M8 gate: clipping avoidance.
//!
//! A deliberately hot fixture (the audiogen fixture scaled above full scale)
//! must saturate fewer decoded samples with clipping avoidance than without,
//! and the normal fixture must keep its SNR.  Saturation is counted on the
//! native decoder's float output as |sample| > 1.0, i.e. samples a fixed-point
//! or integer-playback path would clip.

use std::io::SeekFrom;
use std::path::Path;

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

/// Encode the whole signal at `bit_rate`, with clipping avoidance on or off.
fn encode(input: &[f32], bit_rate: i64, clip_avoidance: bool) -> (Vec<Packet>, Vec<u8>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::mono();
    b.bit_rate = bit_rate;
    let mut enc = AacEncoder::new(&b).expect("open encoder");
    enc.set_clip_avoidance_enabled(clip_avoidance);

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
    (packets, enc.rc_iterations().to_vec())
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
        drop(shared);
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

/// Demux an ADTS stream and decode it with the native decoder.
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

/// One encode's measured properties.
#[derive(Debug)]
struct Metrics {
    /// SNR against the source, with the M1 gate's 1024-sample alignment.
    snr_db: f64,
    /// SNR after removing the best global gain, so a deliberate level
    /// reduction is not counted as distortion.
    snr_matched_db: f64,
    /// Decoded samples with |amplitude| > 1.0 (would saturate a fixed-point
    /// or integer playback path).
    saturated: usize,
    /// Largest decoded magnitude.
    peak: f32,
    /// Total payload bits.
    bits: usize,
    /// Maximum rate-control retries over the packets.
    max_iters: u8,
}

fn measure(input: &[f32], bit_rate: i64, clip_avoidance: bool) -> Metrics {
    let (packets, iters) = encode(input, bit_rate, clip_avoidance);
    let adts = mux(&packets);
    let native = demux_decode(&adts);
    let skip = 1024usize;
    let n = input.len().min(native.len()) - skip;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    let mut got_energy = 0.0f64;
    let mut cross = 0.0f64;
    for i in 0..n {
        let want = input[skip + i] as f64;
        let got = native[skip + i] as f64;
        signal += want * want;
        noise += (got - want) * (got - want);
        got_energy += got * got;
        cross += want * got;
    }
    // Least-squares gain, then the residual after removing it.
    let gain = cross / got_energy;
    let mut matched_noise = 0.0f64;
    for i in 0..n {
        let want = input[skip + i] as f64;
        let got = native[skip + i] as f64 * gain;
        matched_noise += (got - want) * (got - want);
    }
    Metrics {
        snr_db: 10.0 * (signal / noise).log10(),
        snr_matched_db: 10.0 * (signal / matched_noise).log10(),
        saturated: native[skip..].iter().filter(|s| s.abs() > 1.0).count(),
        peak: native.iter().fold(0.0f32, |m, s| m.max(s.abs())),
        bits: packets.iter().map(|p| p.data.data().len() * 8).sum(),
        max_iters: *iters.iter().max().unwrap_or(&0),
    }
}

#[test]
fn m8_hot_fixture_saturates_less() {
    let audiogen = read_wav_mono(&fixture_path());
    // Deliberately hot: three times full scale.
    let hot: Vec<f32> = audiogen.iter().map(|v| v * 3.0).collect();
    let off = measure(&hot, BIT_RATE, false);
    let on = measure(&hot, BIT_RATE, true);
    eprintln!("M8 hot  avoidance off: {off:?}");
    eprintln!("M8 hot  avoidance on:  {on:?}");
    eprintln!(
        "M8 hot  gain-matched SNR: off {:.2} dB -> on {:.2} dB",
        off.snr_matched_db, on.snr_matched_db
    );
    assert!(
        on.saturated < off.saturated,
        "clipping avoidance did not reduce saturation: off {} -> on {}",
        off.saturated,
        on.saturated
    );
    assert!(
        on.peak < off.peak,
        "clipping avoidance did not lower the peak: off {:.2} -> on {:.2}",
        off.peak,
        on.peak
    );
    // The attenuation must not blow up the payload: measured +0.9%.
    let ratio = on.bits as f64 / off.bits as f64;
    assert!(
        (0.95..1.05).contains(&ratio),
        "payload changed by {:.1}%",
        (ratio - 1.0) * 100.0
    );
    assert!(on.max_iters <= 40, "retry loop unbounded: {}", on.max_iters);
}

#[test]
fn m8_normal_fixture_snr_unchanged() {
    let audiogen = read_wav_mono(&fixture_path());
    let off = measure(&audiogen, BIT_RATE, false);
    let on = measure(&audiogen, BIT_RATE, true);
    eprintln!("M8 norm avoidance off: {off:?}");
    eprintln!("M8 norm avoidance on:  {on:?}");
    assert!(
        (on.snr_db - off.snr_db).abs() < 0.05,
        "SNR changed: off {:.2} dB -> on {:.2} dB",
        off.snr_db,
        on.snr_db
    );
    assert_eq!(
        on.saturated, off.saturated,
        "saturation changed on the normal fixture"
    );
}
