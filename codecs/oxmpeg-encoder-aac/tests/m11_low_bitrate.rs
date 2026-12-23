//! M11 gate: low-bitrate encodes must not panic.
//!
//! The scalefactor delta chain is limited to +/-60 by the Huffman tables
//! (`SCALE_MAX_DIFF`).  Low bitrates push the rate-control loop into deep
//! quantization; the delta-range checks used to consult the wrong band
//! (a self-map instead of the next non-zero band chain), so a band could be
//! zeroed or turned into intensity/noise while its neighbours ended up 61
//! apart.  Every access unit is decoded with the native decoder and with
//! FFmpeg.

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
use oxmpeg_core::frame::{Frame, FramePlane};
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

fn layout(channels: usize) -> ChannelLayout {
    if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    }
}

fn audio_frame(samples: &[&[f32]]) -> Frame {
    let mut frame = Frame::new_audio(
        samples[0].len() as u32,
        SampleFormat::Fltp,
        SAMPLE_RATE,
        layout(samples.len()),
    );
    let audio = frame.audio_mut().unwrap();
    for plane in samples {
        let bytes: Vec<u8> = plane.iter().flat_map(|s| s.to_ne_bytes()).collect();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
    }
    frame
}

fn encode(channels: &[Vec<f32>], bit_rate: i64) -> Vec<Packet> {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = layout(channels.len());
    b.bit_rate = bit_rate;
    let mut enc = AacEncoder::new(&b).expect("open encoder");

    let mut packets = Vec::new();
    let len = channels[0].len();
    let mut pos = 0;
    while pos < len {
        let end = (pos + 1024).min(len);
        let refs: Vec<&[f32]> = channels.iter().map(|c| &c[pos..end]).collect();
        enc.send_frame(Some(&audio_frame(&refs)))
            .expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            packets.push(pkt);
        }
        pos = end;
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

fn mux(packets: &[Packet], channels: usize) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = SAMPLE_RATE;
    params.sample_format = SampleFormat::Fltp;
    params.channel_layout = layout(channels);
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

/// Demux the ADTS stream and decode every packet with the native decoder.
fn demux_decode(adts: &[u8], channels: usize) -> Vec<Vec<f32>> {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    assert_eq!(header.streams.len(), 1);
    let params = header.streams[0].codec_params.clone();
    assert_eq!(params.sample_rate, SAMPLE_RATE);
    assert_eq!(params.channel_layout.nb_channels as usize, channels);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");

    let mut out = vec![Vec::new(); channels];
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
                    let oxmpeg_core::frame::FrameData::Audio(audio) = &frame.data else {
                        panic!("expected audio frame");
                    };
                    assert_eq!(audio.nb_samples, 1024, "frame must be 1024 samples");
                    assert_eq!(audio.planes.len(), channels, "plane count");
                    for (c, plane) in audio.planes.iter().enumerate() {
                        let bytes = &plane.buffer.data()[plane.offset..];
                        for v in bytes.chunks_exact(4) {
                            out[c].push(f32::from_ne_bytes(v.try_into().unwrap()));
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

/// Decode the ADTS file with FFmpeg, failing on any diagnostic output.
fn ffmpeg_decode(path: &Path) {
    let ff = std::env::var("FFMPEG_G")
        .unwrap_or_else(|_| "/var/cache/zstd5/aac1/ffsrc/ffmpeg_g".to_string());
    if !Path::new(&ff).exists() {
        eprintln!("FFmpeg binary not found at {ff}; skipping cross-decoder check");
        return;
    }
    let out = Command::new(&ff)
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(path)
        .arg("-c:a")
        .arg("pcm_f32le")
        .arg("-f")
        .arg("null")
        .arg("-")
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
}

fn sine(freq: f64, seconds: f64, amp: f64) -> Vec<f32> {
    let n = (SAMPLE_RATE as f64 * seconds) as usize;
    (0..n)
        .map(|i| {
            (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / SAMPLE_RATE as f64).sin()) as f32
        })
        .collect()
}

/// Encode, mux, decode natively and with FFmpeg.
fn roundtrip(channels: &[Vec<f32>], bit_rate: i64) {
    let packets = encode(channels, bit_rate);
    assert!(!packets.is_empty());
    let adts = mux(&packets, channels.len());
    let decoded = demux_decode(&adts, channels.len());
    for (c, out) in decoded.iter().enumerate() {
        assert!(!out.is_empty(), "channel {c} produced no samples");
    }
    let path = std::env::temp_dir().join(format!(
        "oxmpeg-aac-m11-{}ch-{bit_rate}.aac",
        channels.len()
    ));
    std::fs::write(&path, &adts).unwrap();
    ffmpeg_decode(&path);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn m11_stereo_32kbps_does_not_panic() {
    roundtrip(&[sine(440.0, 0.5, 0.5), sine(880.0, 0.5, 0.5)], 32_000);
}

#[test]
fn m11_low_bitrate_variants_do_not_panic() {
    let mono = sine(440.0, 0.5, 0.5);
    for (channels, bit_rate) in [
        (vec![mono.clone()], 16_000),
        (vec![sine(440.0, 0.5, 0.5), sine(880.0, 0.5, 0.5)], 24_000),
        (vec![sine(440.0, 0.5, 0.5), sine(880.0, 0.5, 0.5)], 48_000),
    ] {
        eprintln!("{} channel(s) at {bit_rate} b/s", channels.len());
        roundtrip(&channels, bit_rate);
    }
}
