//! M6 gate: intensity stereo (I/S) on the encode side.
//!
//! Encodes in-phase panned noise (R = 0.5 L, the canonical I/S material) with
//! I/S disabled and enabled: the per-channel SNR must not regress, I/S must
//! actually be selected, the decoded R/L band-energy ratio must track the
//! source, and every frame must decode with both the native `AacDecoder` and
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
use oxmpeg_encoder_aac::{AacEncoder, FrameLog, SingleChannelElement, mdct};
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

/// In-phase panned noise: R = 0.5 L.  The right channel can be rebuilt from
/// the left one plus a single scalefactor per band.
fn is_fixture() -> (Vec<f32>, Vec<f32>) {
    let mut l = Vec::new();
    let mut r = Vec::new();
    let mut seed = Lcg(0x0bad_cafe_dead_beef);
    for _ in 0..2 * SAMPLE_RATE as usize {
        let v = 0.3 * seed.next();
        l.push(v);
        r.push(0.5 * v);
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

/// Encode the whole signal with intensity stereo on or off, returning the
/// raw AAC access units and the per-packet log.
fn encode(l: &[f32], r: &[f32], is: bool) -> (Vec<Packet>, Vec<FrameLog>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = ChannelLayout::stereo();
    b.bit_rate = BIT_RATE;
    let mut enc = AacEncoder::new(&b).expect("open encoder");
    enc.set_is_enabled(is);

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

/// Demux an ADTS stream and decode every frame with the native decoder.
/// Returns the per-channel samples.
fn demux_decode(adts: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    let params = header.streams[0].codec_params.clone();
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
                    assert_eq!(audio.planes.len(), 2);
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

/// Decode the ADTS file with the reference FFmpeg build, failing on any
/// diagnostic output.  Returns the number of decoded samples per channel.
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

/// Per-channel SNR against the source with the M1 alignment.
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

/// Average per-scalefactor-band energy, measured with the encoder's own
/// MDCT on 50%-overlapped sine-windowed frames (alignment-free for
/// stationary content).
fn band_energies(samples: &[f32]) -> Vec<f64> {
    let sce = SingleChannelElement::default();
    let num_swb = sce
        .swb_offset
        .iter()
        .position(|&o| o as usize >= 1024)
        .unwrap();
    let off: Vec<usize> = sce.swb_offset[..=num_swb]
        .iter()
        .map(|&o| o as usize)
        .collect();
    let mut acc = vec![0.0f64; num_swb];
    let mut frames = 0usize;
    let mut win = [0.0f32; 1024];
    for (i, v) in win.iter_mut().enumerate() {
        let angle = (i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * 1024.0));
        *v = angle.sin() as f32;
    }
    let mut pos = 0usize;
    while pos + 2048 <= samples.len() {
        let mut wbuf = [0.0f32; 2048];
        for i in 0..1024 {
            wbuf[i] = samples[pos + i] * win[i];
            wbuf[1024 + i] = samples[pos + 1024 + i] * win[1023 - i];
        }
        let mut spec = [0.0f32; 1024];
        mdct(&wbuf, &mut spec);
        for g in 0..num_swb {
            let (a, b) = (off[g], off[g + 1]);
            acc[g] += spec[a..b]
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>();
        }
        frames += 1;
        pos += 1024;
    }
    for a in &mut acc {
        *a /= frames as f64;
    }
    acc
}

fn is_band_count(log: &[FrameLog]) -> u32 {
    log.iter().map(|l| l.is_bands as u32).sum()
}

#[test]
fn m6_is_ab_does_not_regress_snr_and_decodes() {
    let (left, right) = is_fixture();
    assert_eq!(left.len(), right.len());
    let (pkts_off, log_off) = encode(&left, &right, false);
    let (pkts_on, log_on) = encode(&left, &right, true);
    assert_eq!(pkts_off.len(), pkts_on.len(), "frame count changed");

    let bands_on = is_band_count(&log_on);
    let bits_off: usize = pkts_off.iter().map(|p| p.data.data().len() * 8).sum();
    let bits_on: usize = pkts_on.iter().map(|p| p.data.data().len() * 8).sum();
    eprintln!(
        "M6 is: total bits off {bits_off} on {bits_on} (delta {:+.2}%), {bands_on} intensity bands over {} frames",
        (bits_on as f64 / bits_off as f64 - 1.0) * 100.0,
        log_on.len()
    );
    assert_eq!(
        is_band_count(&log_off),
        0,
        "intensity bands logged while disabled"
    );
    assert!(bands_on > 0, "I/S was never selected on panned noise");

    let adts_off = mux(&pkts_off);
    let adts_on = mux(&pkts_on);
    let (dl_off, dr_off) = demux_decode(&adts_off);
    let (dl_on, dr_on) = demux_decode(&adts_on);
    assert_eq!(dl_on.len(), pkts_on.len() * 1024);
    assert_eq!(dr_on.len(), pkts_on.len() * 1024);

    let sl_off = snr_per_channel(&left, &dl_off);
    let sr_off = snr_per_channel(&right, &dr_off);
    let sl_on = snr_per_channel(&left, &dl_on);
    let sr_on = snr_per_channel(&right, &dr_on);
    eprintln!("M6 is: SNR off L {sl_off:.2} R {sr_off:.2} dB; on L {sl_on:.2} R {sr_on:.2} dB");
    assert!(
        sl_on >= sl_off - 0.5 && sr_on >= sr_off - 0.5,
        "I/S regressed SNR: L {sl_off:.2}->{sl_on:.2}, R {sr_off:.2}->{sr_on:.2} dB"
    );

    // The R/L energy ratio in every high band must survive the fold: I/S
    // keeps the left spectrum and only codes one scalefactor per band.
    let src_l = band_energies(&left);
    let src_r = band_energies(&right);
    let dec_l = band_energies(&dl_on);
    let dec_r = band_energies(&dr_on);
    let sce = SingleChannelElement::default();
    let total_r: f64 = src_r.iter().sum();
    let mut checked = 0;
    let mut worst = 0.0f64;
    for g in 0..src_r.len() {
        let freq = sce.swb_offset[g] as f64 * (SAMPLE_RATE as f64 * 0.5) / 1024.0;
        if freq < 6100.0 || src_r[g] < total_r * 1e-4 {
            continue;
        }
        let want = 10.0 * (src_r[g] / src_l[g]).log10();
        let got = 10.0 * (dec_r[g] / dec_l[g]).log10();
        worst = worst.max((got - want).abs());
        assert!(
            (got - want).abs() < 3.0,
            "band {g} ({freq:.0} Hz): R/L {want:+.2} dB in source, {got:+.2} dB decoded"
        );
        checked += 1;
    }
    eprintln!("M6 is: {checked} HF bands checked, worst R/L error {worst:.2} dB");

    // Both decoders must accept every frame of both configurations.
    for (suffix, adts, pkts) in [("off", &adts_off, &pkts_off), ("on", &adts_on, &pkts_on)] {
        let workdir = std::env::temp_dir().join("oxmpeg-aac-m6");
        std::fs::create_dir_all(&workdir).unwrap();
        let path = workdir.join(format!("is_{suffix}.aac"));
        std::fs::write(&path, adts).unwrap();
        if let Some(samples) = ffmpeg_decode_count(&path) {
            assert_eq!(samples, pkts.len() * 1024 * 2, "{suffix}: ffmpeg count");
        }
    }
}
