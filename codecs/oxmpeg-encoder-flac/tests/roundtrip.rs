//! Encoder-to-decoder roundtrip tests: every signal is encoded with
//! the native FLAC encoder and decoded with the native FLAC decoder
//! (`oxmpeg-codec-flac-native`), and the decoded PCM must be
//! bit-identical to the source. The same files are additionally
//! validated with the system `ffmpeg`/`flac` tools by the M1
//! validation script (not part of `cargo test`).

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_flac_native::FlacDecoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_encoder_flac::{FlacEncoder, crc16_ansi, md5};

const SR44: u32 = 44100;
const SR48: u32 = 48000;

fn layout(channels: usize) -> ChannelLayout {
    ChannelLayout::unspec(channels as i32)
}

fn audio_frame(
    nb_samples: usize,
    format: SampleFormat,
    sample_rate: u32,
    channels: usize,
    planes: Vec<Vec<u8>>,
) -> Frame {
    let mut frame = Frame::new_audio(nb_samples as u32, format, sample_rate, layout(channels));
    if let FrameData::Audio(ref mut audio) = frame.data {
        audio.planes = planes
            .into_iter()
            .map(|data| FramePlane {
                linesize: data.len(),
                buffer: Buffer::from_slice(&data),
                offset: 0,
            })
            .collect();
    }
    frame
}

fn s16_frame(samples: &[i16], channels: usize, sample_rate: u32) -> Frame {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&s.to_ne_bytes());
    }
    audio_frame(
        samples.len() / channels,
        SampleFormat::S16,
        sample_rate,
        channels,
        vec![bytes],
    )
}

fn s16p_frame(channels_data: &[Vec<i16>], sample_rate: u32) -> Frame {
    let planes: Vec<Vec<u8>> = channels_data
        .iter()
        .map(|ch| {
            let mut bytes = Vec::with_capacity(ch.len() * 2);
            for &s in ch {
                bytes.extend_from_slice(&s.to_ne_bytes());
            }
            bytes
        })
        .collect();
    audio_frame(
        channels_data[0].len(),
        SampleFormat::S16p,
        sample_rate,
        channels_data.len(),
        planes,
    )
}

fn s32_frame(samples: &[i32], channels: usize, sample_rate: u32) -> Frame {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_ne_bytes());
    }
    audio_frame(
        samples.len() / channels,
        SampleFormat::S32,
        sample_rate,
        channels,
        vec![bytes],
    )
}

/// Deterministic full-range noise (Numerical Recipes LCG).
fn noise_i16(n: usize, seed: u32) -> Vec<i16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as i16
        })
        .collect()
}

fn sine_i16(n: usize, freq: f64, sample_rate: u32, amplitude: f64) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64;
            (amplitude * phase.sin()) as i16
        })
        .collect()
}

struct Encoded {
    /// FLAC frame packets in order.
    packets: Vec<Vec<u8>>,
    packet_pts: Vec<i64>,
    /// Final STREAMINFO from the flush side-data packet (34 bytes).
    streaminfo: Vec<u8>,
}

fn encode_with<E: Encoder + ?Sized>(enc: &mut E, frames: &[Frame]) -> Encoded {
    let mut packets = Vec::new();
    let mut packet_pts = Vec::new();
    let mut streaminfo = Vec::new();
    let drain_queue =
        |enc: &mut E, packets: &mut Vec<Vec<u8>>, pts: &mut Vec<i64>, si: &mut Vec<u8>| {
            loop {
                match enc.receive_packet() {
                    Ok(packet) => {
                        for side in &packet.side_data {
                            if side.data_type == PacketSideDataType::NewExtradata {
                                *si = side.data.clone();
                            }
                        }
                        let data = packet.data.data().to_vec();
                        if !data.is_empty() {
                            packets.push(data);
                            pts.push(packet.pts);
                        }
                    }
                    Err(Error::Again) => break,
                    Err(Error::Eof) => break,
                    Err(e) => panic!("receive_packet: {e}"),
                }
            }
        };
    for frame in frames {
        enc.send_frame(Some(frame)).expect("send_frame");
        drain_queue(enc, &mut packets, &mut packet_pts, &mut streaminfo);
    }
    enc.send_frame(None).expect("flush send");
    drain_queue(enc, &mut packets, &mut packet_pts, &mut streaminfo);
    assert_eq!(streaminfo.len(), 34, "flush must emit STREAMINFO side data");
    Encoded {
        packets,
        packet_pts,
        streaminfo,
    }
}

fn encode(
    frames: &[Frame],
    sample_rate: u32,
    channels: usize,
    format: SampleFormat,
    options: &[(&str, &str)],
) -> Encoded {
    let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
    builder.sample_rate = sample_rate;
    builder.sample_format = format;
    // The builder default time_base is 1/1 (whole seconds), which
    // rounds sub-second packet pts to zero; use sample-rate ticks.
    builder.time_base = Rational::new(1, sample_rate as i32);
    builder.channel_layout = layout(channels);
    for &(key, value) in options {
        builder = builder.option(key, value);
    }
    let mut enc = FlacEncoder::new(&builder).expect("encoder creation");
    let encoded = encode_with(&mut enc, frames);
    assert_eq!(
        enc.extradata().expect("extradata after flush"),
        encoded.streaminfo,
        "extradata() after flush must match the side-data packet"
    );
    encoded
}

/// Decode packets with the native decoder, returning samples as i32
/// at the decoder output scale (S16 for 16 bps, S32 above).
fn decode(packets: &[Vec<u8>], streaminfo: Option<&[u8]>) -> Vec<i32> {
    let mut params = CodecParameters::new(CodecId::Flac, MediaType::Audio);
    if let Some(si) = streaminfo {
        params.extradata = si.to_vec();
    }
    let mut decoder = FlacDecoder::new(params).expect("decoder creation");
    let mut out = Vec::new();
    let collect = |decoder: &mut FlacDecoder, out: &mut Vec<i32>| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let audio = frame.audio().expect("audio frame");
                let data = &audio.planes[0].buffer.data()[audio.planes[0].offset..];
                match audio.format {
                    SampleFormat::S16 => {
                        for chunk in data.chunks_exact(2) {
                            out.push(i16::from_ne_bytes([chunk[0], chunk[1]]) as i32);
                        }
                    }
                    SampleFormat::S32 => {
                        for chunk in data.chunks_exact(4) {
                            out.push(i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }
                    }
                    other => panic!("unexpected decoder format {other}"),
                }
            }
            Err(Error::Again) => break,
            Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };
    for packet in packets {
        let mut pkt = Packet::from_slice(packet);
        pkt.pts = 0;
        decoder.send_packet(Some(&pkt)).expect("decode packet");
        collect(&mut decoder, &mut out);
    }
    decoder.send_packet(None).expect("decoder flush");
    collect(&mut decoder, &mut out);
    out
}

fn assert_roundtrip_s16(
    frames: &[Frame],
    expected: &[i16],
    sample_rate: u32,
    channels: usize,
    options: &[(&str, &str)],
) {
    let encoded = encode(frames, sample_rate, channels, SampleFormat::S16, options);
    for packet in &encoded.packets {
        assert_eq!(crc16_ansi(packet), 0, "frame CRC-16 must validate to zero");
        assert_eq!(&packet[..2], b"\xff\xf8", "fixed-strategy frame sync");
    }
    let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
    let expected_i32: Vec<i32> = expected.iter().map(|&s| s as i32).collect();
    assert_eq!(decoded, expected_i32, "s16 roundtrip must be bit-exact");
    // Also without STREAMINFO extradata (frame headers carry bps/sr).
    let decoded_bare = decode(&encoded.packets, None);
    assert_eq!(decoded_bare, expected_i32);
}

fn streaminfo_fields(si: &[u8]) -> (u32, u32, u32, u64, [u8; 16]) {
    let packed = u64::from_be_bytes(si[10..18].try_into().unwrap());
    (
        ((packed >> 44) & 0xF_FFFF) as u32,
        (((packed >> 41) & 0x7) + 1) as u32,
        (((packed >> 36) & 0x1F) + 1) as u32,
        packed & 0xF_FFFF_FFFF,
        si[18..34].try_into().unwrap(),
    )
}

#[test]
fn silence_mono() {
    let frames = vec![s16_frame(&vec![0i16; 4096], 1, SR44)];
    assert_roundtrip_s16(&frames, &vec![0i16; 4096], SR44, 1, &[]);
}

#[test]
fn constant_dc_stereo() {
    let samples: Vec<i16> = vec![12345, -2222].into_iter().cycle().take(2000).collect();
    let frames = vec![s16_frame(&samples, 2, SR44)];
    assert_roundtrip_s16(&frames, &samples, SR44, 2, &[]);
}

#[test]
fn sine_mono_partial_frame() {
    let samples = sine_i16(4410, 440.0, SR44, 20000.0);
    let frames = vec![s16_frame(&samples, 1, SR44)];
    assert_roundtrip_s16(&frames, &samples, SR44, 1, &[]);
}

#[test]
fn noise_stereo_chunked_frames() {
    // Arbitrary incoming frame sizes exercise the sample buffering:
    // 480 chunks of 100 stereo samples at 48 kHz.
    let total = 480 * 100;
    let samples = noise_i16(total * 2, 0xC0FFEE);
    let frames: Vec<Frame> = samples
        .chunks(200)
        .map(|chunk| s16_frame(chunk, 2, SR48))
        .collect();
    assert_roundtrip_s16(&frames, &samples, SR48, 2, &[("frame_size", "4096")]);
}

#[test]
fn impulse_and_extremes() {
    let mut samples = vec![0i16; 2048];
    samples[0] = 32767;
    samples[100] = -32768;
    samples[1000] = 32767;
    for i in 0..64 {
        samples[512 + i] = (i as i16) * 256 - 8192;
    }
    let frames = vec![s16_frame(&samples, 1, SR44)];
    assert_roundtrip_s16(&frames, &samples, SR44, 1, &[]);

    let extremes: Vec<i16> = (0..300)
        .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
        .collect();
    let frames = vec![s16_frame(&extremes, 1, SR44)];
    assert_roundtrip_s16(&frames, &extremes, SR44, 1, &[]);
}

#[test]
fn tiny_signals() {
    for n in [1usize, 3, 5, 17] {
        let samples = sine_i16(n, 440.0, SR44, 12000.0);
        let frames = vec![s16_frame(&samples, 1, SR44)];
        assert_roundtrip_s16(&frames, &samples, SR44, 1, &[]);
    }
}

#[test]
fn planar_s16p_stereo() {
    let left = sine_i16(8192, 440.0, SR48, 18000.0);
    let right = sine_i16(8192, 660.0, SR48, 15000.0);
    let frames = vec![s16p_frame(&[left.clone(), right.clone()], SR48)];
    let mut expected = Vec::with_capacity(8192 * 2);
    for i in 0..8192 {
        expected.push(left[i]);
        expected.push(right[i]);
    }
    let encoded = encode(&frames, SR48, 2, SampleFormat::S16p, &[]);
    let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
    let expected_i32: Vec<i32> = expected.iter().map(|&s| s as i32).collect();
    assert_eq!(decoded, expected_i32);
}

#[test]
fn s32_32bps_mono() {
    let samples: Vec<i32> = (0..4096)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * 330.0 * i as f64 / SR44 as f64;
            (2_000_000_000.0 * phase.sin()) as i32
        })
        .collect();
    let frames = vec![s32_frame(&samples, 1, SR44)];
    let encoded = encode(&frames, SR44, 1, SampleFormat::S32, &[]);
    let (_, _, bps, _, _) = streaminfo_fields(&encoded.streaminfo);
    assert_eq!(bps, 32);
    let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
    assert_eq!(decoded, samples);
}

#[test]
fn s32_24bps_stereo() {
    // 24-bit values in the S32 <<8 representation (like the PCM
    // decoder produces for pcm_s24le), encoded with an explicit
    // 24 bps stream.
    let mut samples = Vec::with_capacity(8192 * 2);
    for i in 0..8192 {
        let l_phase = 2.0 * std::f64::consts::PI * 440.0 * i as f64 / SR44 as f64;
        let r_phase = 2.0 * std::f64::consts::PI * 554.0 * i as f64 / SR44 as f64;
        let l24 = (7_500_000.0 * l_phase.sin()) as i32;
        let r24 = (6_000_000.0 * r_phase.sin()) as i32;
        samples.push(l24 << 8);
        samples.push(r24 << 8);
    }
    let frames = vec![s32_frame(&samples, 2, SR44)];
    let encoded = encode(
        &frames,
        SR44,
        2,
        SampleFormat::S32,
        &[("bits_per_raw_sample", "24")],
    );
    let (_, _, bps, count, _) = streaminfo_fields(&encoded.streaminfo);
    assert_eq!((bps, count), (24, 8192));
    let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
    assert_eq!(decoded, samples);
}

#[test]
fn compression_levels_roundtrip() {
    let sine = sine_i16(4096, 440.0, SR44, 19000.0);
    let noise = noise_i16(4096, 42);
    let mut samples = Vec::with_capacity(8192 * 2);
    for i in 0..4096 {
        samples.push(sine[i]);
        samples.push(noise[i]);
    }
    for level in ["0", "2", "3", "5", "8", "12"] {
        let frames = vec![s16_frame(&samples, 2, SR44)];
        assert_roundtrip_s16(
            &frames,
            &samples,
            SR44,
            2,
            &[("compression_level", level), ("frame_size", "512")],
        );
    }
}

#[test]
fn forced_stereo_modes_roundtrip() {
    // Correlated stereo (identical channels) favours mid/side, but
    // every forced mode must still be lossless.
    let sine = sine_i16(4096, 440.0, SR44, 19000.0);
    let mut samples = Vec::with_capacity(8192);
    for &s in &sine {
        samples.push(s);
        samples.push(s);
    }
    for mode in ["indep", "left_side", "right_side", "mid_side"] {
        let frames = vec![s16_frame(&samples, 2, SR44)];
        assert_roundtrip_s16(
            &frames,
            &samples,
            SR44,
            2,
            &[("ch_mode", mode), ("frame_size", "512")],
        );
    }
}

#[test]
fn forced_stereo_modes_32bps() {
    // Exercises the 33 bps side-channel path in both decoders.
    let mut samples = Vec::with_capacity(2048 * 2);
    for i in 0..2048 {
        let phase = 2.0 * std::f64::consts::PI * 220.0 * i as f64 / SR48 as f64;
        let l = (1_500_000_000.0 * phase.sin()) as i32;
        let r = (900_000_000.0 * (phase * 1.5).sin()) as i32;
        samples.push(l);
        samples.push(r);
    }
    for mode in ["indep", "left_side", "right_side", "mid_side"] {
        let frames = vec![s32_frame(&samples, 2, SR48)];
        let encoded = encode(
            &frames,
            SR48,
            2,
            SampleFormat::S32,
            &[("ch_mode", mode), ("frame_size", "512")],
        );
        let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
        assert_eq!(decoded, samples, "mode={mode}");
    }
}

#[test]
fn streaminfo_md5_and_counts() {
    let samples = sine_i16(4410, 440.0, SR44, 20000.0);
    let frames = vec![s16_frame(&samples, 1, SR44)];
    let encoded = encode(&frames, SR44, 1, SampleFormat::S16, &[]);
    let (sr, ch, bps, count, digest) = streaminfo_fields(&encoded.streaminfo);
    assert_eq!((sr, ch, bps, count), (SR44, 1, 16, 4410));
    // MD5 over the decoded PCM: little-endian, stream bps bytes.
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in &samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    assert_eq!(digest, md5(&pcm), "STREAMINFO MD5 must match decoded PCM");
}

#[test]
fn empty_stream_flush() {
    let encoded = encode(&[], SR44, 1, SampleFormat::S16, &[]);
    assert!(encoded.packets.is_empty());
    let (_, _, bps, count, digest) = streaminfo_fields(&encoded.streaminfo);
    assert_eq!((bps, count), (16, 0));
    assert_eq!(digest, md5(b""));
}

#[test]
fn multichannel_roundtrip() {
    for channels in [3usize, 4, 6, 8] {
        let per_channel = 1024;
        let mut samples = Vec::with_capacity(per_channel * channels);
        for i in 0..per_channel {
            for ch in 0..channels {
                let phase = 2.0 * std::f64::consts::PI * (220.0 + 110.0 * ch as f64) * i as f64
                    / SR44 as f64;
                samples.push((12000.0 * phase.sin()) as i16);
            }
        }
        let frames = vec![s16_frame(&samples, channels, SR44)];
        assert_roundtrip_s16(&frames, &samples, SR44, channels, &[]);
    }
}

#[test]
fn factory_open_path() {
    let mut builder = EncoderBuilder::new(CodecId::Flac, MediaType::Audio);
    builder.sample_rate = SR44;
    builder.sample_format = SampleFormat::S16;
    builder.channel_layout = layout(1);
    let mut enc = builder.open().expect("factory must find the FLAC encoder");
    let samples = sine_i16(1024, 440.0, SR44, 16000.0);
    let frames = vec![s16_frame(&samples, 1, SR44)];
    let encoded = encode_with(&mut *enc, &frames);
    let decoded = decode(&encoded.packets, Some(&encoded.streaminfo));
    let expected: Vec<i32> = samples.iter().map(|&s| s as i32).collect();
    assert_eq!(decoded, expected);
}

#[test]
fn packet_timestamps_increase() {
    let samples = noise_i16(4096, 7);
    let frames = vec![s16_frame(&samples, 1, SR44)];
    let encoded = encode(
        &frames,
        SR44,
        1,
        SampleFormat::S16,
        &[("frame_size", "512")],
    );
    assert_eq!(encoded.packets.len(), 8);
    let mut sorted = encoded.packet_pts.clone();
    sorted.sort_unstable();
    assert_eq!(encoded.packet_pts, sorted);
    assert!(encoded.packet_pts.windows(2).all(|w| w[1] > w[0]));
}
