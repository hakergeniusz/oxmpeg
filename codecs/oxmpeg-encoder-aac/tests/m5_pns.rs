//! M5 gate: perceptual noise substitution (PNS) on the encode side.
//!
//! Encodes noise-heavy fixtures with PNS disabled and enabled: the SNR
//! against the source must not regress, PNS must actually be selected on
//! noise content, the decoded per-band energy must track the source, and
//! every frame must decode with both the native `AacDecoder` and FFmpeg's
//! reference decoder.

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

/// White noise (the PNS target), a quiet tone section (tonal bands must not
/// all become noise) and a noise burst.
fn noise_fixture() -> Vec<f32> {
    let mut out = Vec::new();
    let mut seed = Lcg(0x1234_5678_9abc_def0);
    // 1 s of 1 kHz tone at low level.
    for i in 0..SAMPLE_RATE as usize {
        let t = i as f64 / SAMPLE_RATE as f64;
        out.push((0.08 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32);
    }
    // 2 s of full-band noise.
    for _ in 0..2 * SAMPLE_RATE as usize {
        out.push(0.35 * seed.next());
    }
    // 0.5 s quiet noise.
    for _ in 0..SAMPLE_RATE as usize / 2 {
        out.push(0.02 * seed.next());
    }
    out
}

fn layout(channels: usize) -> ChannelLayout {
    if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    }
}

fn audio_frame(planes: &[&[f32]], channels: usize) -> Frame {
    let mut frame = Frame::new_audio(
        planes[0].len() as u32,
        SampleFormat::Fltp,
        SAMPLE_RATE,
        layout(channels),
    );
    let audio = frame.audio_mut().unwrap();
    for samples in planes {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
    }
    frame
}

/// Encode the whole signal with PNS on or off, returning the raw AAC access
/// units and the per-packet log.
fn encode(
    planes: &[&[f32]],
    channels: usize,
    bit_rate: i64,
    pns: bool,
) -> (Vec<Packet>, Vec<FrameLog>) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = layout(channels);
    b.bit_rate = bit_rate;
    let mut enc = AacEncoder::new(&b).expect("open encoder");
    enc.set_pns_enabled(pns);

    let mut packets = Vec::new();
    for i in (0..planes[0].len()).step_by(1024) {
        let chunks: Vec<&[f32]> = planes
            .iter()
            .map(|p| &p[i..(i + 1024).min(p.len())])
            .collect();
        enc.send_frame(Some(&audio_frame(&chunks, channels)))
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

/// Demux an ADTS stream and decode every frame with the native decoder.
/// Returns the per-channel samples.
fn demux_decode(adts: &[u8], channels: usize) -> Vec<Vec<f32>> {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    let params = header.streams[0].codec_params.clone();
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
                    let FrameData::Audio(audio) = &frame.data else {
                        panic!("expected audio frame");
                    };
                    assert_eq!(audio.nb_samples, 1024, "frame must be 1024 samples");
                    assert_eq!(audio.planes.len(), channels);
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

/// Native-decode SNR against the source, with the M1 gate's alignment.
fn native_snr(input: &[f32], packets: &[Packet]) -> f64 {
    let adts = mux(packets, 1);
    let native = &demux_decode(&adts, 1)[0];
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

/// Average per-scalefactor-band energy of a signal, measured with the
/// encoder's own MDCT on 50%-overlapped sine-windowed frames.  Stationary
/// content makes the result alignment-free.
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

fn pns_band_count(log: &[FrameLog]) -> u32 {
    log.iter()
        .map(|l| l.pns_bands.iter().map(|&b| b as u32).sum::<u32>())
        .sum()
}

#[test]
fn m5_pns_ab_energy_and_decoders() {
    let input = noise_fixture();
    let (pkts_off, log_off) = encode(&[&input], 1, 128_000, false);
    let (pkts_on, log_on) = encode(&[&input], 1, 128_000, true);
    assert_eq!(pkts_off.len(), pkts_on.len(), "frame count changed");

    let snr_off = native_snr(&input, &pkts_off);
    let snr_on = native_snr(&input, &pkts_on);
    let bands_on = pns_band_count(&log_on);
    let bits_off: usize = pkts_off.iter().map(|p| p.data.data().len() * 8).sum();
    let bits_on: usize = pkts_on.iter().map(|p| p.data.data().len() * 8).sum();
    eprintln!(
        "M5 pns: total bits off {bits_off} on {bits_on} (delta {:+.2}%)",
        (bits_on as f64 / bits_off as f64 - 1.0) * 100.0
    );
    eprintln!(
        "M5 pns: SNR off {snr_off:.2} dB, on {snr_on:.2} dB, {bands_on} noise bands over {} frames",
        log_on.len()
    );
    assert_eq!(
        pns_band_count(&log_off),
        0,
        "noise bands logged while disabled"
    );
    assert!(bands_on > 0, "PNS was never selected on noise content");
    assert!(
        snr_on >= snr_off - 0.5,
        "PNS regressed SNR from {snr_off:.2} to {snr_on:.2} dB"
    );

    // Every frame decodes with the native decoder in both configurations.
    for (suffix, pkts) in [("off", &pkts_off), ("on", &pkts_on)] {
        let adts = mux(pkts, 1);
        let decoded = demux_decode(&adts, 1);
        assert_eq!(decoded[0].len(), pkts.len() * 1024, "{suffix}");

        // ... and with FFmpeg's reference decoder, with empty stderr.
        let workdir = std::env::temp_dir().join("oxmpeg-aac-m5");
        std::fs::create_dir_all(&workdir).unwrap();
        let path = workdir.join(format!("pns_{suffix}.aac"));
        std::fs::write(&path, &adts).unwrap();
        if let Some(samples) = ffmpeg_decode_count(&path) {
            assert_eq!(samples, pkts.len() * 1024, "{suffix}: ffmpeg count");
        }
    }

    // Decoded per-band energy tracks the source for every band loud enough
    // to matter: PNS preserves band energy even when it discards the fine
    // structure.
    let adts_on = mux(&pkts_on, 1);
    let decoded_on = &demux_decode(&adts_on, 1)[0];
    let src = band_energies(&input);
    let dec = band_energies(decoded_on);
    let total: f64 = src.iter().sum();
    let sce = SingleChannelElement::default();
    let mut checked = 0;
    let mut worst = 0.0f64;
    for g in 0..src.len() {
        // Bands above the coding bandwidth are zeroed by design; only check
        // the spectrum the encoder actually codes.
        let freq = sce.swb_offset[g] as f64 * (SAMPLE_RATE as f64 * 0.5) / 1024.0;
        if freq >= 18_000.0 || src[g] < total * 1e-6 {
            continue;
        }
        let db = 10.0 * (dec[g] / src[g]).log10();
        eprintln!("  band {g:2} ({freq:6.0} Hz): {db:+.2} dB");
        worst = worst.max(db.abs());
        assert!(
            db.abs() < 3.0,
            "band {g}: source {:.3e} decoded {:.3e} ({db:+.2} dB)",
            src[g],
            dec[g]
        );
        checked += 1;
    }
    eprintln!("M5 pns: {checked} bands checked, worst energy error {worst:.2} dB");
}
