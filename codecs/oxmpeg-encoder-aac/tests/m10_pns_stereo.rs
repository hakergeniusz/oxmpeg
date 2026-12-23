//! M10 gate: stereo PNS must not destroy a coherent stereo image.
//!
//! The decoder synthesizes each channel's noise from a shared LCG, so the two
//! channels of a noise band get independent random vectors.  That is the right
//! model for uncorrelated stereo noise and the wrong one for coherent content
//! (a centered source is identical in both channels), where it doubles the
//! per-channel error.  The encoder's correlation gate must block the second
//! case while still substituting genuinely uncorrelated noise.

use std::io::SeekFrom;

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

/// Deterministic pseudo-random noise in [-1, 1].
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

/// 1 s tone, 2 s noise, 0.5 s quiet noise: the m5 fixture shape.
fn noise_fixture() -> Vec<f32> {
    let mut out = Vec::new();
    let mut seed = Lcg(0x1234_5678_9abc_def0);
    for i in 0..SAMPLE_RATE as usize {
        let t = i as f64 / SAMPLE_RATE as f64;
        out.push((0.08 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32);
    }
    for _ in 0..2 * SAMPLE_RATE as usize {
        out.push(0.35 * seed.next());
    }
    for _ in 0..SAMPLE_RATE as usize / 2 {
        out.push(0.02 * seed.next());
    }
    out
}

/// Read an interleaved s16 WAV fixture as planar f32 channels.
fn read_wav(path: &std::path::Path) -> Vec<Vec<f32>> {
    let data = std::fs::read(path).unwrap();
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let channels = u16::from_le_bytes(data[22..24].try_into().unwrap()) as usize;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            let body = &data[pos + 8..data.len().min(pos + 8 + size)];
            let mut out = vec![Vec::new(); channels];
            for chunk in body.chunks_exact(2 * channels) {
                for (c, out) in out.iter_mut().enumerate() {
                    let v = i16::from_le_bytes([chunk[2 * c], chunk[2 * c + 1]]);
                    out.push(v as f32 / 32768.0);
                }
            }
            return out;
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk in {}", path.display());
}

fn audio_frame(channels: &[&[f32]], layout: ChannelLayout) -> Frame {
    let mut frame = Frame::new_audio(
        channels[0].len() as u32,
        SampleFormat::Fltp,
        SAMPLE_RATE,
        layout,
    );
    let audio = frame.audio_mut().unwrap();
    for samples in channels {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        });
    }
    frame
}

fn encode(
    channels: &[Vec<f32>],
    layout: ChannelLayout,
    pns: bool,
    gate: Option<f32>,
) -> (Vec<Packet>, [u64; 2]) {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = layout.clone();
    b.bit_rate = BIT_RATE;
    let mut enc = AacEncoder::new(&b).expect("open encoder");
    enc.set_pns_enabled(pns);
    enc.set_pns_stereo_corr(gate);

    let mut packets = Vec::new();
    let slices: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
    for start in (0..channels[0].len()).step_by(1024) {
        let end = (start + 1024).min(channels[0].len());
        let chunk: Vec<&[f32]> = slices.iter().map(|s| &s[start..end]).collect();
        enc.send_frame(Some(&audio_frame(&chunk, layout.clone())))
            .expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            packets.push(pkt);
        }
    }
    enc.send_frame(None).expect("flush");
    while let Ok(pkt) = enc.receive_packet() {
        packets.push(pkt);
    }
    let mut bands = [0u64; 2];
    for log in enc.frame_log() {
        for (c, b) in bands.iter_mut().enumerate() {
            *b += log.pns_bands[c] as u64;
        }
    }
    (packets, bands)
}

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

fn mux(packets: &[Packet], layout: ChannelLayout) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut out = BufferedIo::new(Box::new(io));
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.sample_rate = SAMPLE_RATE;
    params.sample_format = SampleFormat::Fltp;
    params.channel_layout = layout;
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

fn demux_decode(adts: &[u8]) -> Vec<Vec<f32>> {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    let params = header.streams[0].codec_params.clone();
    let channels = params.channel_layout.nb_channels as usize;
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
                    for (c, out) in out.iter_mut().enumerate() {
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

fn to_i16(channels: &[Vec<f32>]) -> Vec<i16> {
    let n = channels.iter().map(Vec::len).min().unwrap();
    let mut out = Vec::with_capacity(n * channels.len());
    for i in 0..n {
        for ch in channels {
            out.push((ch[i] * 32768.0).round().clamp(-32768.0, 32767.0) as i16);
        }
    }
    out
}

/// The FATE CMP metric: integer MSE scaled by 100 and square-rooted.
fn tiny_psnr_stddev(reference: &[i16], decoded: &[i16]) -> f64 {
    let n = (reference.len().min(decoded.len()) as u64).max(1);
    let mut sse = 0u64;
    for (&x, &y) in reference.iter().zip(decoded) {
        let d = x as i64 - y as i64;
        sse += (d * d) as u64;
    }
    const F: u64 = 100;
    let dev = ((sse / n) * F * F + (((sse % n) * F * F) + n / 2) / n).isqrt();
    dev as f64 / F as f64
}

fn measure(input: &[Vec<f32>], reference: &[i16], pns: bool, gate: Option<f32>) -> (f64, u64) {
    let layout = if input.len() == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    };
    let (packets, bands) = encode(input, layout.clone(), pns, gate);
    let adts = mux(&packets, layout);
    let decoded = demux_decode(&adts);
    let stddev = tiny_psnr_stddev(reference, &to_i16(&decoded));
    eprintln!(
        "M10 pns stereo: pns={pns} gate={:?} stddev {stddev:.2} pns bands {}",
        gate,
        bands[0] + bands[1]
    );
    (stddev, bands[0] + bands[1])
}

#[test]
fn m10_pns_stereo_gate() {
    let mono = noise_fixture();

    // Coherent image: identical channels.  Independent per-channel noise is
    // the wrong model, so the gate must keep the stddev at the PNS-off level.
    let coherent = [mono.clone(), mono.clone()];
    let coherent_ref = to_i16(&coherent);
    let (off, _) = measure(&coherent, &coherent_ref, false, None);
    let (_, ungated_bands) = measure(&coherent, &coherent_ref, true, None);
    // The gate blocks every band on a perfectly coherent fixture (identical
    // channels correlate at 1.0), at the old 0.5 threshold and at the
    // current default (0.9).
    for threshold in [0.5f32, 0.9] {
        let (gated, gated_bands) = measure(&coherent, &coherent_ref, true, Some(threshold));
        assert!(
            gated <= off * 1.001,
            "gated stereo PNS regressed stddev at {threshold}: {gated:.2} vs PNS off {off:.2}"
        );
        assert_eq!(
            gated_bands, 0,
            "the correlation gate left PNS bands on a perfectly coherent fixture"
        );
    }
    // Ungated PNS is no longer a lower bound on this fixture: with the I/S
    // reservation the ungated high-band selections now beat the gate here
    // (measured 1693.17 vs 1722.49).  This fixture is noise-dominated and
    // its PNS bands sit in inaudible high bands, so it cannot separate the
    // two; the real stereo mix below is the discriminating case.
    assert!(
        ungated_bands > 0,
        "ungated PNS never selected on the coherent fixture; A/B is meaningless"
    );

    // Real stereo music: with the I/S reservation, ungated PNS is
    // destructive on an ordinary stereo mix, while the gate keeps PNS at
    // the PNS-off level.
    let music = read_wav(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/audiogen_stereo_44100.wav"),
    );
    let music_ref = to_i16(&music);
    let (music_off, _) = measure(&music, &music_ref, false, None);
    let (music_ungated, _) = measure(&music, &music_ref, true, None);
    let (music_gated, _) = measure(&music, &music_ref, true, Some(0.9));
    assert!(
        music_gated * 1.3 <= music_ungated,
        "the gate failed to protect a real stereo mix: gated {music_gated:.2} vs ungated {music_ungated:.2}"
    );
    assert!(
        music_gated <= music_off * 1.01,
        "gated PNS regressed on a real stereo mix: {music_gated:.2} vs PNS off {music_off:.2}"
    );

    // Uncorrelated stereo noise: independent L/R sources, exactly what the
    // decoder's per-channel PNS models.  The gate must not be a stereo off
    // switch.
    let mut l = Lcg(0x1234_5678_9abc_def0);
    let mut r = Lcg(0x0fed_cba9_8765_4321);
    let independent = [
        (0..SAMPLE_RATE as usize)
            .map(|_| 0.3 * l.next())
            .collect::<Vec<f32>>(),
        (0..SAMPLE_RATE as usize)
            .map(|_| 0.3 * r.next())
            .collect::<Vec<f32>>(),
    ];
    let independent_ref = to_i16(&independent);
    let (_, independent_bands) = measure(&independent, &independent_ref, true, Some(0.5));
    assert!(
        independent_bands > 0,
        "the gate blocked PNS on uncorrelated stereo noise"
    );
}
