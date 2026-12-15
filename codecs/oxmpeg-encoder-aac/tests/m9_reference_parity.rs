//! M9 gate: FATE-style parity measurement against FFmpeg's reference AAC
//! encoder.
//!
//! Mirrors fate-aac-aref-encode (tests/fate/aac.mak): the reference encoder is
//! run at 512 kbit/s with the fast coder and the AAC tools off
//! (-aac_coder fast -aac_is 0 -aac_pns 0 -aac_ms 0 -aac_tns 0
//! -fflags +bitexact -flags +bitexact), the ADTS stream is decoded to 16-bit
//! PCM and compared against the source with CMP = stddev, the
//! tests/tiny_psnr.c integer metric (exact port below).
//!
//! This encoder has switches for intensity stereo, PNS and TNS; the M/S
//! search always runs and the only quantizer is the twoloop coder, so
//! -aac_ms 0 and -aac_coder fast have no counterpart here.
//!
//! The reference encoder delays the decoded output by one frame (mono) or two
//! (stereo), which is what FATE's CMP_SHIFT = -4096 compensates in the stereo
//! case.  This encoder primes no delay - the decoded output is sample-aligned
//! with the source - so the pinned stddev is measured at shift 0.  The FATE
//! shifts are also reported for a like-for-like comparison.  The pinned caps
//! are this encoder's own measurements, not the reference's.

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
const BIT_RATE: i64 = 512_000;

/// CMP_SHIFT of fate-aac-aref-encode, in bytes of 16-bit PCM, applied to the
/// decoded file: the stereo reference encoder delays by two frames (2048
/// samples) and the mono one by a single frame.  Reported only.
const FATE_STEREO_SHIFT_BYTES: i64 = -4096;
const FATE_MONO_SHIFT_BYTES: i64 = -2048;

/// This encoder's measured alignment: no priming delay.
const OUR_SHIFT_BYTES: i64 = 0;

/// Pinned stddev caps (CMP metric, shift 0), measured 2026-12-14 and rounded
/// up by about 10%: mono 524.82, stereo 523.99.
const MONO_STDDEV_MAX: f64 = 580.0;
const STEREO_STDDEV_MAX: f64 = 580.0;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Locate the data chunk of a canonical PCM WAV file, returning the channel
/// count and the raw sample bytes.
fn wav_data(wav: &[u8]) -> (u16, &[u8]) {
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let mut pos = 12;
    let mut channels = 1u16;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wav[pos + 8..wav.len().min(pos + 8 + size)];
        match id {
            b"fmt " => channels = u16::from_le_bytes(body[2..4].try_into().unwrap()),
            // A WAV streamed to a pipe carries a placeholder data size, so
            // the rest of the buffer is the sample data.
            b"data" => return (channels, &wav[pos + 8..]),
            _ => {}
        }
        pos += 8 + size + size % 2;
    }
    panic!("no data chunk in wav");
}

/// Read a 16-bit PCM WAV file into per-channel float samples plus the raw
/// interleaved 16-bit stream.
fn read_wav_s16(path: &Path) -> (Vec<Vec<f32>>, Vec<i16>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (channels, body) = wav_data(&data);
    let samples: Vec<i16> = body
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut per_channel = vec![Vec::new(); channels as usize];
    for (i, &s) in samples.iter().enumerate() {
        per_channel[i % channels as usize].push(s as f32 / 32768.0);
    }
    (per_channel, samples)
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

/// Encode with the switches that match the FATE command line.  M/S and the
/// fast coder have no encoder knob here.
fn encode(channels: &[Vec<f32>], layout: ChannelLayout) -> Vec<Packet> {
    let mut b = EncoderBuilder::new(CodecId::Aac, MediaType::Audio);
    b.sample_rate = SAMPLE_RATE;
    b.sample_format = SampleFormat::Fltp;
    b.channel_layout = layout.clone();
    b.bit_rate = BIT_RATE;
    let mut enc = AacEncoder::new(&b).expect("open encoder");
    enc.set_is_enabled(false);
    enc.set_pns_enabled(false);
    enc.set_tns_enabled(false);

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

/// Demux an ADTS stream and decode it natively, returning per-channel
/// samples.
fn demux_decode(adts: &[u8]) -> (Vec<Vec<f32>>, u16) {
    let (mut io, shared) = MemoryIo::new();
    *shared.lock().unwrap() = adts.to_vec();
    io.pos = 0;
    let mut inp = BufferedIo::new(Box::new(io));
    let mut demuxer = AdtsDemuxer::new();
    let header = demuxer.read_header(&mut inp).expect("demux header");
    assert_eq!(header.streams.len(), 1);
    let params = header.streams[0].codec_params.clone();
    assert_eq!(params.sample_rate, SAMPLE_RATE);
    let channels = params.channel_layout.nb_channels as u16;
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");

    let mut out = vec![Vec::new(); channels as usize];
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
                    assert_eq!(audio.planes.len(), channels as usize);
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
    (out, channels)
}

/// The reference FFmpeg binary, when this machine has one.
fn ffmpeg_binary() -> Option<String> {
    let ff = std::env::var("FFMPEG_G")
        .unwrap_or_else(|_| "/var/cache/zstd5/aac1/ffsrc/ffmpeg_g".to_string());
    Path::new(&ff).exists().then_some(ff)
}

/// Decode an ADTS stream exactly like enc_dec_pcm in tests/fate-run.sh:
/// ffmpeg -auto_conversion_filters -bitexact -i stream -c:a pcm_s16le
/// -fflags +bitexact -f wav -, then read the 16-bit samples.
fn ffmpeg_decode(ff: &str, adts: &[u8], tag: &str) -> Option<Vec<i16>> {
    let stream =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("m9_{tag}_{}.aac", std::process::id()));
    std::fs::write(&stream, adts).expect("write adts");
    let out = Command::new(ff)
        .args(["-auto_conversion_filters", "-bitexact", "-i"])
        .arg(&stream)
        .args([
            "-c:a",
            "pcm_s16le",
            "-fflags",
            "+bitexact",
            "-f",
            "wav",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    if !out.status.success() {
        // The default binary is a convenience path and may lack the PCM
        // encoder the FATE pipeline needs; an explicit FFMPEG_G must work.
        if std::env::var_os("FFMPEG_G").is_some() {
            panic!(
                "ffmpeg decode failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        eprintln!(
            "ffmpeg decode unavailable ({}); falling back to the native decoder",
            String::from_utf8_lossy(&out.stderr)
                .lines()
                .next()
                .unwrap_or("")
        );
        return None;
    }
    let (_, body) = wav_data(&out.stdout);
    Some(
        body.chunks_exact(2)
            .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

/// The alignment tiny_psnr applies: a negative shift seeks the decoded file
/// forward by -shift bytes.
fn aligned<'a>(
    reference: &'a [i16],
    decoded: &'a [i16],
    shift_bytes: i64,
) -> (&'a [i16], &'a [i16]) {
    let skip = (shift_bytes.unsigned_abs() as usize) / 2;
    if shift_bytes < 0 {
        (reference, &decoded[skip.min(decoded.len())..])
    } else {
        (&reference[skip.min(reference.len())..], decoded)
    }
}

/// Exact port of the s16 branch of tests/tiny_psnr.c, the FATE CMP = stddev
/// metric: integer mean squared error, scaled by 100 and square-rooted.
fn tiny_psnr_stddev(reference: &[i16], decoded: &[i16], shift_bytes: i64) -> f64 {
    let (a, b) = aligned(reference, decoded, shift_bytes);
    let n = (a.len().min(b.len()) as u64).max(1);
    let mut sse = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x as i64 - y as i64;
        sse += (d * d) as u64;
    }
    const F: u64 = 100;
    let dev = ((sse / n) * F * F + (((sse % n) * F * F) + n / 2) / n).isqrt();
    dev as f64 / F as f64
}

/// SNR against the source over the same aligned region, in the 16-bit domain.
fn snr_db(reference: &[i16], decoded: &[i16], shift_bytes: i64) -> f64 {
    let (a, b) = aligned(reference, decoded, shift_bytes);
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        signal += (x as f64) * (x as f64);
        noise += (x as f64 - y as f64) * (x as f64 - y as f64);
    }
    10.0 * (signal / noise).log10()
}

/// Convert interleaved per-channel floats to the 16-bit domain the FATE
/// comparison uses.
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

/// Measure one fixture and return (stddev at our alignment, stddev at the
/// FATE shift, SNR, bitrate).
fn measure(
    name: &str,
    fixture_name: &str,
    channels: u16,
    fate_shift_bytes: i64,
) -> (f64, f64, f64, f64) {
    let layout = if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    };
    let (input, reference) = read_wav_s16(&fixture(fixture_name));
    assert_eq!(input.len(), channels as usize);

    let packets = encode(&input, layout.clone());
    let adts = mux(&packets, layout);
    let duration = input[0].len() as f64 / SAMPLE_RATE as f64;
    let bitrate = adts.len() as f64 * 8.0 / duration;

    let (native, native_channels) = demux_decode(&adts);
    assert_eq!(native_channels, channels);
    let native_i16 = to_i16(&native);
    let decoded_by_ffmpeg = ffmpeg_binary().and_then(|ff| ffmpeg_decode(&ff, &adts, name));
    let (decoded, decoder) = match &decoded_by_ffmpeg {
        Some(decoded) => (decoded.clone(), "ffmpeg"),
        None => (native_i16, "native"),
    };

    let stddev = tiny_psnr_stddev(&reference, &decoded, OUR_SHIFT_BYTES);
    let fate_stddev = tiny_psnr_stddev(&reference, &decoded, fate_shift_bytes);
    let snr = snr_db(&reference, &decoded, OUR_SHIFT_BYTES);

    eprintln!(
        "M9 {name}: stddev {stddev:.2} (at FATE shift {fate_shift_bytes}: {fate_stddev:.2}), SNR {snr:.2} dB, {bitrate:.0} bit/s of a {BIT_RATE} bit/s request, decoded by {decoder}"
    );
    (stddev, fate_stddev, snr, bitrate)
}

#[test]
fn m9_reference_parity() {
    let (mono_stddev, mono_fate, mono_snr, mono_bitrate) =
        measure("mono", "audiogen_mono_44100.wav", 1, FATE_MONO_SHIFT_BYTES);
    let (stereo_stddev, stereo_fate, stereo_snr, stereo_bitrate) = measure(
        "stereo",
        "audiogen_stereo_44100.wav",
        2,
        FATE_STEREO_SHIFT_BYTES,
    );

    assert!(
        mono_stddev <= MONO_STDDEV_MAX,
        "mono stddev {mono_stddev:.2} exceeds the pinned {MONO_STDDEV_MAX}"
    );
    assert!(
        stereo_stddev <= STEREO_STDDEV_MAX,
        "stereo stddev {stereo_stddev:.2} exceeds the pinned {STEREO_STDDEV_MAX}"
    );
    assert!(mono_snr >= 20.0, "mono SNR {mono_snr:.2} dB");
    assert!(stereo_snr >= 20.0, "stereo SNR {stereo_snr:.2} dB");
    assert!(mono_bitrate > 0.0 && mono_bitrate <= BIT_RATE as f64);
    assert!(stereo_bitrate > 0.0 && stereo_bitrate <= BIT_RATE as f64);

    // Context from the reference encoder on the same fixtures (measured
    // 2026-12-13): stereo stddev 642.66 at the FATE shift, mono 643.97 at its
    // one-frame shift.  The 6 s stereo audiogen is FATE's own
    // asynth-44100-2.wav content, whose fate-aac-aref-encode target is 596
    // with a fuzz of 89; ours lands at a different alignment, so the shift-0
    // numbers are the comparable ones.
    let _ = (mono_fate, stereo_fate);
}
