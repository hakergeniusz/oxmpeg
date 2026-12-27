//! M10 gate: multichannel (5.1) encoding.
//!
//! Encodes a synthesized 5.1 WAV (WAVE_FORMAT_EXTENSIBLE, channel mask
//! FL|FR|FC|LFE|BL|BR) at 384 kbit/s, muxes ADTS, demuxes and decodes every
//! frame with the native `AacDecoder`, and reports per-channel SNR.  When
//! FFmpeg is available the stream is also probed (`ffprobe`) and decoded
//! (`ffmpeg`) and the per-channel SNRs are compared with the native ones.
//!
//! A second test covers the PCE path with a 5.1(side) layout and asserts the
//! exact PCE bytes at the start of the first raw_data_block.

use std::io::{SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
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
const BIT_RATE: i64 = 384_000;
const CHANNELS: usize = 6;
const FRAMES: usize = 2 * 44_100 / 1024;

/// Sine signal of one channel, 0.2 full scale.
fn channel_signal(index: usize, len: usize) -> Vec<f32> {
    let freqs = [440.0f32, 554.0, 660.0, 80.0, 880.0, 990.0];
    (0..len)
        .map(|i| {
            0.2 * (2.0 * std::f32::consts::PI * freqs[index] * i as f32 / SAMPLE_RATE as f32).sin()
        })
        .collect()
}

/// Write a 16-bit WAVE_FORMAT_EXTENSIBLE 5.1 WAV file.
fn write_wav_5_1(path: &Path, channels: &[Vec<f32>; CHANNELS]) {
    let n = channels[0].len();
    let block_align = (CHANNELS * 2) as u32;
    let data_len = (n * CHANNELS * 2) as u32;
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"RIFF");
    // 36 bytes of canonical header plus the 24 extra WAVEFORMATEXTENSIBLE
    // bytes of the 40-byte fmt chunk.
    out.extend_from_slice(&(36 + 24 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&40u32.to_le_bytes()); // chunk size
    out.extend_from_slice(&0xfffeu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
    out.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * block_align).to_le_bytes());
    out.extend_from_slice(&(block_align as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(&22u16.to_le_bytes()); // cbSize
    out.extend_from_slice(&16u16.to_le_bytes()); // valid bits
    out.extend_from_slice(&0x3fu32.to_le_bytes()); // FL|FR|FC|LFE|BL|BR
    // SubFormat: PCM
    out.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ]);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        for ch in channels {
            let v = (ch[i] * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out).expect("write wav");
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

fn artifact(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(dir).expect("create artifact dir");
    dir.join(name)
}

/// Read a 16-bit PCM WAV: returns the channel count, the interleaved
/// samples and the per-channel floats (ground truth).
fn read_wav_16(path: &Path) -> (usize, Vec<i16>, Vec<Vec<f32>>) {
    let wav = std::fs::read(path).expect("read wav");
    assert_eq!(&wav[0..4], b"RIFF");
    let mut pos = 12;
    let mut channels = 0usize;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wav[pos + 8..pos + 8 + size];
        match id {
            b"fmt " => channels = u16::from_le_bytes(body[2..4].try_into().unwrap()) as usize,
            b"data" => {
                let samples: Vec<i16> = body
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
                for (i, s) in samples.iter().enumerate() {
                    planes[i % channels].push(*s as f32 / 32768.0);
                }
                return (channels, samples, planes);
            }
            _ => {}
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk");
}

/// Encode the 5.1 WAV into raw AAC packets, returning them together with the
/// per-channel source signal, the window log and the AudioSpecificConfig.
fn encode(
    wav_path: &Path,
    layout: ChannelLayout,
    bit_rate: i64,
) -> (
    Vec<Packet>,
    Vec<Vec<f32>>,
    Vec<oxmpeg_encoder_aac::FrameLog>,
    Vec<u8>,
) {
    let (channels, interleaved, source) = read_wav_16(wav_path);
    assert_eq!(channels, CHANNELS);

    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = layout.clone();
    b.bit_rate = bit_rate;
    let mut enc = AacEncoder::new(&b).expect("open encoder");

    let mut packets = Vec::new();
    for chunk in interleaved.chunks(1024 * CHANNELS) {
        let nb = (chunk.len() / CHANNELS) as u32;
        let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_ne_bytes()).collect();
        let mut frame = Frame::new_audio(nb, SampleFormat::S16, SAMPLE_RATE, layout.clone());
        let audio = frame.audio_mut().unwrap();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
        enc.send_frame(Some(&frame)).expect("send frame");
        while let Ok(p) = enc.receive_packet() {
            packets.push(p);
        }
    }
    enc.send_frame(None).expect("flush");
    while let Ok(p) = enc.receive_packet() {
        packets.push(p);
    }
    let log = enc.frame_log().to_vec();
    let extradata = enc.extradata().expect("extradata");
    let mut seq_counts = [0usize; 4];
    for l in &log {
        seq_counts[l.window_sequence as usize] += 1;
    }
    let bits: usize = packets.iter().map(|p| p.data.data().len() * 8).sum();
    eprintln!(
        "M10 window sequences {seq_counts:?}, {} packets, {:.0} bits/packet",
        packets.len(),
        bits as f64 / packets.len().max(1) as f64
    );
    (packets, source, log, extradata)
}

/// Mux packets into ADTS and return the stream bytes.
fn mux(packets: &[Packet], layout: &ChannelLayout, extradata: Option<&[u8]>) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = SAMPLE_RATE;
    params.sample_format = SampleFormat::Fltp;
    params.channel_layout = layout.clone();
    params.extradata = extradata.unwrap_or_default().to_vec();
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

/// Demux an ADTS stream and decode it, returning per-channel samples and
/// the output layout of the first frame.
fn demux_decode(adts: &[u8]) -> (Vec<Vec<f32>>, ChannelLayout) {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    let params = header.streams[0].codec_params.clone();
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); CHANNELS];
    let mut frames = 0usize;
    let mut layout: Option<ChannelLayout> = None;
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
                    assert_eq!(audio.planes.len(), CHANNELS, "5.1 frame planes");
                    assert_eq!(audio.channel_layout.nb_channels, CHANNELS as i32);
                    match &layout {
                        None => layout = Some(audio.channel_layout.clone()),
                        Some(l) => assert_eq!(l.channels, audio.channel_layout.channels),
                    }
                    frames += 1;
                    for (c, plane) in audio.planes.iter().enumerate() {
                        let bytes = &plane.buffer.data()[plane.offset..];
                        for b in bytes.chunks_exact(4) {
                            out[c].push(f32::from_ne_bytes(b.try_into().unwrap()));
                        }
                    }
                }
                Err(Error::Again) => break,
                Err(e) => panic!("decode frame: {e:?}"),
            }
        }
    }
    assert!(frames > 0, "no frames decoded");
    (out, layout.expect("at least one frame"))
}

/// Per-channel SNR over the first `len` samples.
fn snr(reference: &[f32], decoded: &[f32]) -> f64 {
    let n = reference.len().min(decoded.len());
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let d = decoded[i] as f64;
        sig += r * r;
        noise += (r - d) * (r - d);
    }
    10.0 * (sig / noise.max(1e-30)).log10()
}

/// Command available on PATH?
fn have(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn probe_layout(path: &Path) -> Option<String> {
    if !have("ffprobe") {
        return None;
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,channel_layout",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Decode with FFmpeg into per-channel f32 planes.
fn ffmpeg_decode(path: &Path, channels: usize) -> Option<Vec<Vec<f32>>> {
    if !have("ffmpeg") {
        return None;
    }
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-acodec", "pcm_f32le", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let samples: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for (i, s) in samples.iter().enumerate() {
        planes[i % channels].push(*s);
    }
    Some(planes)
}

fn shifted_snr(reference: &[f32], decoded: &[f32], shift: isize) -> f64 {
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..reference.len() {
        let j = i as isize + shift;
        if j < 0 || j as usize >= decoded.len() {
            continue;
        }
        let r = reference[i] as f64;
        let d = decoded[j as usize] as f64;
        sig += r * r;
        noise += (r - d) * (r - d);
    }
    10.0 * (sig / noise.max(1e-30)).log10()
}

/// Print one SNR table and return the per-channel SNRs at shift 0.
fn report_snr(label: &str, source: &[Vec<f32>], decoded: &[Vec<f32>]) -> Vec<f64> {
    let mut out = Vec::new();
    for c in 0..CHANNELS {
        let s = snr(&source[c], &decoded[c]);
        let (shift, best) = (-128..=128)
            .map(|sh| (sh, shifted_snr(&source[c], &decoded[c], sh)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        eprintln!("M10 {label} channel {c}: SNR {s:.2} dB (best shift {shift}: {best:.2} dB)");
        out.push(s);
    }
    out
}

#[test]
fn m10_5_1_wav_roundtrip() {
    let wav_path = artifact("m10_5_1.wav");
    let signals: [Vec<f32>; CHANNELS] = std::array::from_fn(|c| channel_signal(c, FRAMES * 1024));
    write_wav_5_1(&wav_path, &signals);

    let layout = ChannelLayout::surround_5_1();
    let (packets, source, _log, extradata) = encode(&wav_path, layout.clone(), BIT_RATE);
    assert!(!packets.is_empty());
    // Standard configuration: the two-byte AudioSpecificConfig.
    assert_eq!(extradata, vec![0x12, 0x30]);
    let adts = mux(&packets, &layout, Some(&extradata));
    let aac_path = artifact("m10_5_1.aac");
    std::fs::File::create(&aac_path)
        .unwrap()
        .write_all(&adts)
        .unwrap();

    let (decoded, decoded_layout) = demux_decode(&adts);
    assert_eq!(
        decoded_layout.channels, layout.channels,
        "5.1 output layout"
    );
    eprintln!(
        "M10 bitrate: {:.0} bit/s",
        adts.len() as f64 * 8.0 / (source[0].len() as f64 / SAMPLE_RATE as f64)
    );
    // The mono floor is M1's gate (SNR > 9 dB, measured 11.3 dB mono); every
    // 5.1 channel must clear it.
    let snrs = report_snr("native", &source, &decoded);
    for (c, s) in snrs.iter().enumerate() {
        assert!(
            *s >= 9.0,
            "M10 native channel {c} SNR {s:.2} dB < mono floor"
        );
    }

    if let Some(layout_str) = probe_layout(&aac_path) {
        eprintln!("ffprobe: {layout_str}");
        assert!(layout_str.contains("channels=6"), "ffprobe: {layout_str}");
        assert!(
            layout_str.contains("channel_layout=5.1"),
            "ffprobe: {layout_str}"
        );
    }
    if let Some(ff) = ffmpeg_decode(&aac_path, CHANNELS) {
        let snrs = report_snr("ffmpeg", &source, &ff);
        for (c, s) in snrs.iter().enumerate() {
            assert!(
                *s >= 9.0,
                "M10 ffmpeg channel {c} SNR {s:.2} dB < mono floor"
            );
        }
    }

    // Control: at double the rate the SNR must improve noticeably; if it
    // stayed flat the allocation, not the budget, would be the limit.
    let (hi_packets, _, _, _) = encode(&wav_path, layout.clone(), 2 * BIT_RATE);
    let (decoded_hi, _) = demux_decode(&mux(&hi_packets, &layout, None));
    let snrs_hi = report_snr("native-768k", &source, &decoded_hi);
    let mean_hi: f64 = snrs_hi.iter().sum::<f64>() / snrs_hi.len() as f64;
    let mean: f64 = snrs.iter().sum::<f64>() / snrs.len() as f64;
    assert!(
        mean_hi >= mean + 1.0,
        "doubling the bitrate must improve the mean SNR ({mean:.2} -> {mean_hi:.2})"
    );
}

#[test]
fn m10_pce_5_1_side() {
    // A 5.1(side) layout has no standard ADTS channel configuration, so the
    // encoder must write a PCE into every raw_data_block.
    let layout = ChannelLayout {
        order: ChannelOrder::Native,
        nb_channels: 6,
        channels: vec![
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::SideLeft,
            Channel::SideRight,
        ],
    };
    let wav_path = artifact("m10_5_1_side.wav");
    let signals: [Vec<f32>; CHANNELS] = std::array::from_fn(|c| channel_signal(c, FRAMES * 1024));
    write_wav_5_1(&wav_path, &signals);

    let (packets, source, _log, extradata) = encode(&wav_path, layout.clone(), BIT_RATE);
    // Configuration 0: the PCE must also live in the AudioSpecificConfig,
    // aligned in its own bitstream (3 bits of padding before the comment).
    assert_eq!(
        extradata,
        vec![0x12, 0x00, 0x05, 0x08, 0x41, 0x00, 0x01, 0x08, 0x80, 0x00]
    );
    // PCE for front SCE0 + front CPE0 + side CPE1 + LFE0, sampling index 4.
    // Hand-computed: header 37 bits, groups 19 bits (byte-aligned), then a
    // zero-length comment.
    let pce: [u8; 8] = [0xa0, 0xa1, 0x08, 0x20, 0x00, 0x21, 0x10, 0x00];
    let raw = packets[0].data.data();
    assert_eq!(
        &raw[..8],
        &pce[..],
        "PCE bytes at the start of the first frame"
    );

    // Packets already carry the in-band PCE; passing extradata too would make
    // the mux (FFmpeg-parity) prepend it again, producing a duplicate PCE on
    // the first frame that ffmpeg rejects.
    let adts = mux(&packets, &layout, None);
    let aac_path = artifact("m10_5_1_side.aac");
    std::fs::File::create(&aac_path)
        .unwrap()
        .write_all(&adts)
        .unwrap();
    let (decoded, decoded_layout) = demux_decode(&adts);
    assert_eq!(
        decoded_layout.channels, layout.channels,
        "PCE must restore the 5.1(side) layout"
    );
    let snrs = report_snr("pce", &source, &decoded);
    for (c, s) in snrs.iter().enumerate() {
        assert!(*s >= 9.0, "M10 pce channel {c} SNR {s:.2} dB < mono floor");
    }

    // The ADTS header carries configuration 0 for this PCE layout; FFmpeg
    // must still probe 5.1(side) and decode the same channels.
    if let Some(layout_str) = probe_layout(&aac_path) {
        eprintln!("ffprobe: {layout_str}");
        assert!(layout_str.contains("channels=6"), "ffprobe: {layout_str}");
        assert!(
            layout_str.contains("channel_layout=5.1(side)"),
            "ffprobe: {layout_str}"
        );
    }
    if let Some(ff) = ffmpeg_decode(&aac_path, CHANNELS) {
        let snrs = report_snr("pce-ffmpeg", &source, &ff);
        for (c, s) in snrs.iter().enumerate() {
            assert!(
                *s >= 9.0,
                "M10 pce ffmpeg channel {c} SNR {s:.2} dB < mono floor"
            );
        }
    }
}

#[test]
fn m10_pce_in_asc_roundtrip() {
    // Configuration 0 with the PCE only in the AudioSpecificConfig: the
    // decoder must configure its layout at init, and the ADTS muxer must
    // transfer the PCE into the first raw block.
    let layout = ChannelLayout {
        order: ChannelOrder::Native,
        nb_channels: 6,
        channels: vec![
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::SideLeft,
            Channel::SideRight,
        ],
    };
    let wav_path = artifact("m10_5_1_side_asc.wav");
    let signals: [Vec<f32>; CHANNELS] = std::array::from_fn(|c| channel_signal(c, FRAMES * 1024));
    write_wav_5_1(&wav_path, &signals);
    let (packets, source, _log, extradata) = encode(&wav_path, layout.clone(), BIT_RATE);

    // Drop the in-band PCE (byte aligned at the start of every raw block) so
    // only the ASC can configure the stream.
    let stripped: Vec<Packet> = packets
        .iter()
        .map(|p| Packet::from_slice(&p.data.data()[8..]))
        .collect();

    // Direct decoder, initialized from the ASC alone.
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.extradata = extradata.clone();
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); CHANNELS];
    let mut frames = 0usize;
    for pkt in &stripped {
        dec.send_packet(Some(pkt)).expect("decode packet");
        while let Ok(frame) = dec.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                panic!("expected audio frame");
            };
            assert_eq!(audio.channel_layout.channels, layout.channels);
            frames += 1;
            for (c, plane) in audio.planes.iter().enumerate() {
                let bytes = &plane.buffer.data()[plane.offset..];
                for b in bytes.chunks_exact(4) {
                    out[c].push(f32::from_ne_bytes(b.try_into().unwrap()));
                }
            }
        }
    }
    assert!(frames > 0, "no frames decoded");
    let snrs = report_snr("asc", &source, &out);
    for (c, s) in snrs.iter().enumerate() {
        assert!(*s >= 9.0, "M10 asc channel {c} SNR {s:.2} dB < mono floor");
    }

    // ADTS muxer: the ASC PCE is prepended to the first stripped packet.
    let (decoded, decoded_layout) = demux_decode(&mux(&stripped, &layout, Some(&extradata)));
    assert_eq!(decoded_layout.channels, layout.channels);
    let snrs = report_snr("asc-adts", &source, &decoded);
    for (c, s) in snrs.iter().enumerate() {
        assert!(
            *s >= 9.0,
            "M10 asc-adts channel {c} SNR {s:.2} dB < mono floor"
        );
    }
}
