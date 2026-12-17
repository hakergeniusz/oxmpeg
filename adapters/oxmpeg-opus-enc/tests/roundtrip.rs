//! Roundtrip gates: encode a signal with the adapter, then decode it with
//! oxmpeg's own Opus decoder (rusty-opus through the symphonia adapter).

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;

// Keep the adapter's `inventory` registration linked into the test binary.
use oxmpeg_opus_enc as _;
use oxmpeg_symphonia as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;

/// The oxmpeg layout whose channel order matches `channels` interleaved
/// channels: native order for the standard surround layouts.
fn channel_layout(channels: usize) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

fn audio_frame(samples: &[f32], channels: usize) -> Frame {
    let layout = channel_layout(channels);
    let mut frame = Frame::new_audio(
        (samples.len() / channels) as u32,
        SampleFormat::Flt,
        RATE,
        layout,
    );
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    if let FrameData::Audio(audio) = &mut frame.data {
        audio.planes = vec![FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        }];
    }
    frame
}

/// 1 s of a 440 Hz sine at half scale.
fn sine(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / RATE as f32).sin())
        .collect()
}

/// Encode `source` (interleaved) and drain the encoder.
fn encode(
    source: &[f32],
    channels: usize,
    bitrate: i64,
    options: &[(&str, &str)],
) -> (Vec<u8>, Vec<oxmpeg_core::packet::Packet>) {
    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = channel_layout(channels);
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = bitrate;
    for (key, value) in options {
        builder = builder.option(key, value);
    }
    let mut encoder = builder.open().expect("Opus encoder is registered");

    let extradata = encoder.extradata().expect("OpusHead extradata");
    assert_eq!(&extradata[..8], b"OpusHead");

    for chunk in source.chunks(FRAME_SIZE * channels) {
        encoder
            .send_frame(Some(&audio_frame(chunk, channels)))
            .unwrap();
    }
    encoder.send_frame(None).unwrap();

    let mut packets = Vec::new();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(oxmpeg_core::Error::Eof) => break,
            Err(e) => panic!("encoding failed: {e}"),
        }
    }
    (extradata, packets)
}

/// Decode all packets and return interleaved f32 samples.
fn decode(extradata: &[u8], channels: usize, packets: &[oxmpeg_core::packet::Packet]) -> Vec<f32> {
    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata.to_vec();
    params.sample_rate = RATE;
    params.channel_layout = channel_layout(channels);
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("Opus decoder is registered");

    let mut decoded = Vec::new();
    for pkt in packets {
        decoder.send_packet(Some(pkt)).unwrap();
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                panic!("expected audio");
            };
            let nb_samples = audio.nb_samples as usize;
            let bytes_per_sample = audio.format.bytes_per_sample();
            if audio.format.is_planar() {
                for i in 0..nb_samples {
                    for plane in audio.planes.iter().take(channels) {
                        let data = &plane.buffer.data()[plane.offset..];
                        let offset = i * bytes_per_sample;
                        let s = data
                            .get(offset..offset + 4)
                            .expect("planar sample in range");
                        decoded.push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
                    }
                }
            } else {
                let plane = &audio.planes[0];
                let bytes = &plane.buffer.data()[plane.offset..];
                for c in bytes.chunks_exact(4).take(nb_samples * channels) {
                    decoded.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
        }
    }
    decoded
}

fn rms(samples: &[f32]) -> f64 {
    (samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt()
}

#[test]
fn roundtrip_through_our_opus_decoder() {
    let source = sine(RATE as usize);
    let (extradata, packets) = encode(&source, 1, 64_000, &[]);
    // 50 input frames plus the frame that flushes the CELT lookahead.
    assert_eq!(packets.len(), 51, "1 s / 20 ms + flush");

    let decoded = decode(&extradata, 1, &packets);
    // The decoder removes the 120-sample CELT lookahead declared by pre-skip.
    assert_eq!(decoded.len(), 51 * FRAME_SIZE - 120);
    // The signal really came through (half-scale sine RMS ~ 0.35).
    let rms = rms(&decoded);
    assert!(rms > 0.2, "decoded RMS {rms} is too low");
}

/// Stereo is coded as a coupled (CPE) stream: OpusHead declares 2 channels and
/// both channels survive the roundtrip with their own content.
#[test]
fn stereo_roundtrip_keeps_both_channels() {
    let left = sine(RATE as usize);
    let right: Vec<f32> = (0..RATE as usize)
        .map(|i| 0.5 * (std::f32::consts::TAU * 880.0 * i as f32 / RATE as f32).sin())
        .collect();
    let source: Vec<f32> = left
        .iter()
        .zip(&right)
        .flat_map(|(&l, &r)| [l, r])
        .collect();

    let (extradata, packets) = encode(&source, 2, 64_000, &[]);
    assert_eq!(extradata[9], 2, "OpusHead must declare 2 channels");

    let decoded = decode(&extradata, 2, &packets);
    assert_eq!(decoded.len(), 2 * (51 * FRAME_SIZE - 120));

    let l: Vec<f32> = decoded.chunks_exact(2).map(|s| s[0]).collect();
    let r: Vec<f32> = decoded.chunks_exact(2).map(|s| s[1]).collect();
    assert!(rms(&l) > 0.2, "left channel RMS {} too low", rms(&l));
    assert!(rms(&r) > 0.2, "right channel RMS {} too low", rms(&r));

    // Correlate each decoded channel with its source tone: the coupled
    // encoding must not swap or downmix the channels.
    let correlate = |a: &[f32], b: &[f32]| -> f64 {
        let n = a.len().min(b.len());
        let mut ab = 0f64;
        let mut aa = 0f64;
        let mut bb = 0f64;
        for i in 0..n {
            ab += f64::from(a[i]) * f64::from(b[i]);
            aa += f64::from(a[i]) * f64::from(a[i]);
            bb += f64::from(b[i]) * f64::from(b[i]);
        }
        ab / (aa * bb).sqrt()
    };
    // The decoder removed the codec lookahead, so the decoded stream is
    // aligned with the source.
    let l_corr = correlate(&l, &left);
    let r_corr = correlate(&r, &right);
    let r_wrong = correlate(&r, &left);
    assert!(l_corr > 0.95, "left channel correlation {l_corr}");
    assert!(r_corr > 0.95, "right channel correlation {r_corr}");
    assert!(
        r_wrong < 0.5,
        "right channel correlates with the left source ({r_wrong}); channels are mixed up"
    );
}

/// Below libopus's stereo threshold the stream is coded mono while the
/// OpusHead still declares two channels: the decoder duplicates the mono
/// channel to both outputs, so the sample count is unchanged and both channels
/// carry the (L+R)/2 mix.
#[test]
fn low_bitrate_stereo_roundtrip_decodes_mono_packets() {
    let left = sine(RATE as usize);
    let right: Vec<f32> = (0..RATE as usize)
        .map(|i| 0.5 * (std::f32::consts::TAU * 880.0 * i as f32 / RATE as f32).sin())
        .collect();
    let source: Vec<f32> = left
        .iter()
        .zip(&right)
        .flat_map(|(&l, &r)| [l, r])
        .collect();

    let (extradata, packets) = encode(&source, 2, 12_000, &[]);
    assert_eq!(extradata[9], 2, "OpusHead keeps the API channels");
    for pkt in &packets {
        assert_eq!((pkt.data.data()[0] >> 2) & 1, 0, "TOC mono bit at 12 kbps");
    }

    let decoded = decode(&extradata, 2, &packets);
    assert_eq!(decoded.len(), 2 * (packets.len() * FRAME_SIZE - 120));
    let l: Vec<f32> = decoded.chunks_exact(2).map(|s| s[0]).collect();
    let r: Vec<f32> = decoded.chunks_exact(2).map(|s| s[1]).collect();
    let diff: Vec<f32> = l.iter().zip(&r).map(|(a, b)| a - b).collect();
    assert!(
        rms(&diff) < 1e-6,
        "mono packets must decode to duplicated channels, diff RMS {}",
        rms(&diff)
    );

    let mid: Vec<f32> = source
        .chunks_exact(2)
        .map(|s| 0.5 * (s[0] + s[1]))
        .collect();
    let corr = correlate(&l, &mid);
    assert!(
        corr > 0.9,
        "decoded mono is not the (L+R)/2 mix: correlation {corr}"
    );
}

fn correlate(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut ab = 0f64;
    let mut aa = 0f64;
    let mut bb = 0f64;
    for i in 0..n {
        ab += f64::from(a[i]) * f64::from(b[i]);
        aa += f64::from(a[i]) * f64::from(a[i]);
        bb += f64::from(b[i]) * f64::from(b[i]);
    }
    ab / (aa * bb).sqrt()
}

fn total_bytes(packets: &[oxmpeg_core::packet::Packet]) -> usize {
    packets.iter().map(|p| p.size()).sum()
}

/// 5.1 is coded as a mapping-family-1 multistream: the OpusHead declares six
/// channels and every channel keeps its own tone through the roundtrip. The
/// decoder outputs FFmpeg order, so each decoded channel must correlate best
/// with the source channel at the same index.
#[test]
fn five_one_multistream_roundtrip_keeps_channel_order() {
    let n = RATE as usize;
    // One distinct tone per native channel: FL FR FC LFE BL BR.
    let freqs = [220.0f32, 330.0, 440.0, 55.0, 550.0, 660.0];
    let amps = [0.30f32, 0.25, 0.20, 0.15, 0.10, 0.05];
    let mut source = vec![0f32; n * 6];
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        for c in 0..6 {
            source[i * 6 + c] = amps[c] * (std::f32::consts::TAU * freqs[c] * t).sin();
        }
    }

    let (extradata, packets) = encode(&source, 6, 256_000, &[]);
    assert_eq!(extradata[9], 6, "OpusHead declares 6 channels");
    assert_eq!(extradata[18], 1, "mapping family 1");
    assert_eq!(extradata[19], 4, "4 streams");
    assert_eq!(extradata[20], 2, "2 coupled streams");
    assert_eq!(&extradata[21..], &[0, 4, 1, 2, 3, 5]);

    let decoded = decode(&extradata, 6, &packets);
    assert_eq!(decoded.len(), 6 * (51 * FRAME_SIZE - 120));

    for c in 0..6 {
        let got: Vec<f32> = decoded.chunks_exact(6).map(|s| s[c]).collect();
        for other in 0..6 {
            let want: Vec<f32> = source.chunks_exact(6).map(|s| s[other]).collect();
            let corr = correlate(&got, &want);
            if c == other {
                assert!(corr > 0.9, "channel {c} self correlation {corr}");
            } else {
                assert!(
                    corr < 0.6,
                    "decoded channel {c} correlates {corr} with source channel {other}"
                );
            }
        }
    }
}

/// Signal-to-noise ratio of a decode against its source, in dB.
fn snr_db(source: &[f32], decoded: &[f32]) -> f64 {
    let n = source.len().min(decoded.len());
    let mut signal = 0f64;
    let mut noise = 0f64;
    for i in 0..n {
        signal += f64::from(source[i]) * f64::from(source[i]);
        let d = f64::from(source[i] - decoded[i]);
        noise += d * d;
    }
    10.0 * (signal / noise).log10()
}

/// VBR and constrained VBR switch the rate control to variable packet sizes;
/// both still decode through our decoder and are no worse than CBR in SNR.
///
/// rusty-opus 1.2.1 does not actually shrink the stream on these signals:
/// measured VBR is slightly *larger* than CBR, but slightly better in quality
/// (opus_compare). The assertion records the measured behaviour, not an
/// expected size win.
#[test]
fn vbr_modes_change_rate_control() {
    let source = sine(RATE as usize);
    let (head_cbr, cbr) = encode(&source, 1, 64_000, &[("cbr", "1")]);
    let (head_vbr, vbr) = encode(&source, 1, 64_000, &[("bitrate_mode", "vbr")]);
    let (_, cvbr) = encode(&source, 1, 64_000, &[("bitrate_mode", "cvbr")]);
    let sizes =
        |p: &[oxmpeg_core::packet::Packet]| p.iter().map(|p| p.size()).collect::<Vec<usize>>();
    let (cbr_sizes, vbr_sizes) = (sizes(&cbr), sizes(&vbr));
    assert!(
        cbr_sizes.windows(2).all(|w| w[0] == w[1]),
        "CBR packet sizes are constant"
    );
    assert!(
        vbr_sizes.iter().min() != vbr_sizes.iter().max(),
        "VBR packet sizes vary"
    );
    assert_eq!(vbr_sizes, sizes(&cvbr), "cvbr is the same VBR path");

    let snr_cbr = snr_db(&source, &decode(&head_cbr, 1, &cbr));
    let snr_vbr = snr_db(&source, &decode(&head_vbr, 1, &vbr));
    assert!(
        snr_vbr > snr_cbr - 0.5,
        "VBR SNR {snr_vbr} vs CBR {snr_cbr}"
    );
}

/// DTX turns long silence into TOC-only packets, so the stream is much
/// smaller than without it and still decodes.
#[test]
fn dtx_silence_emits_toc_only_packets() {
    let silence = vec![0f32; RATE as usize];
    let (_, plain) = encode(&silence, 1, 64_000, &[]);
    let (head, dtx) = encode(&silence, 1, 64_000, &[("dtx", "1")]);
    assert!(
        dtx.iter().any(|p| p.size() == 1),
        "DTX never emitted a 1-byte packet"
    );
    assert!(total_bytes(&dtx) < total_bytes(&plain) / 2);

    let decoded = decode(&head, 1, &dtx);
    assert!(
        decoded.iter().all(|s| s.abs() < 0.05),
        "DTX silence is not silent"
    );
}

/// Application::Audio runs the SILK/CELT/hybrid mode decision. At 16 kbps the
/// decision picks hybrid for this tone, the OpusHead pre-skip is 312
/// (Fs/400 + Fs/250) and the stream still decodes through our decoder.
#[test]
fn audio_application_roundtrip_uses_312_pre_skip() {
    let source = sine(RATE as usize);
    let (extradata, packets) = encode(&source, 1, 16_000, &[("application", "audio")]);
    assert_eq!(
        u16::from_le_bytes([extradata[10], extradata[11]]),
        312,
        "audio application pre-skip"
    );

    // TOC configs 12-15 are hybrid, 0-11 SILK, 16-31 CELT.
    let hybrid = packets
        .iter()
        .filter(|p| (12..=15).contains(&(p.data.data()[0] >> 3)))
        .count();
    assert!(hybrid > 0, "the mode decision never left CELT");

    let decoded = decode(&extradata, 1, &packets);
    assert_eq!(decoded.len(), 51 * FRAME_SIZE - 312);
    assert!(rms(&decoded) > 0.2, "decoded RMS {} too low", rms(&decoded));
}
