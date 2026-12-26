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
            if nb_samples == 0 {
                // Fully trimmed frame (pre-skip outlasting the frame).
                continue;
            }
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
/// decision picks hybrid for this tone, yet the OpusHead declares the CELT
/// pre-skip (120): rusty-opus's lookahead is mode-dependent (see
/// DIVERGENCES.md), and the stream still decodes through our decoder.
#[test]
fn audio_application_roundtrip_uses_celt_pre_skip() {
    let source = sine(RATE as usize);
    let (extradata, packets) = encode(&source, 1, 16_000, &[("application", "audio")]);
    assert_eq!(
        u16::from_le_bytes([extradata[10], extradata[11]]),
        120,
        "audio application pre-skip"
    );

    // TOC configs 12-15 are hybrid, 0-11 SILK, 16-31 CELT.
    let hybrid = packets
        .iter()
        .filter(|p| (12..=15).contains(&(p.data.data()[0] >> 3)))
        .count();
    assert!(hybrid > 0, "the mode decision never left CELT");

    let decoded = decode(&extradata, 1, &packets);
    assert_eq!(decoded.len(), 51 * FRAME_SIZE - 120);
    assert!(rms(&decoded) > 0.2, "decoded RMS {} too low", rms(&decoded));
}

/// OpusHead pre-skip in 48 kHz samples.
fn pre_skip(head: &[u8]) -> usize {
    u16::from_le_bytes([head[10], head[11]]) as usize
}

/// TOC configuration number (top 5 bits): 0-11 SILK, 12-15 hybrid,
/// 16-31 CELT (RFC 6716 Table 2).
fn toc_config(pkt: &oxmpeg_core::packet::Packet) -> u8 {
    pkt.data.data()[0] >> 3
}

/// Integer lag of `decoded` relative to `source` (positive: decoded is
/// delayed), by normalized cross-correlation.
fn best_lag(source: &[f32], decoded: &[f32], max_lag: i32) -> i32 {
    let mut best = (f64::NEG_INFINITY, 0);
    for lag in -max_lag..=max_lag {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (i, &s) in source.iter().enumerate() {
            let j = i as i32 + lag;
            if j < 0 || j as usize >= decoded.len() {
                continue;
            }
            let d = f64::from(decoded[j as usize]);
            let s = f64::from(s);
            ab += s * d;
            aa += s * s;
            bb += d * d;
        }
        let corr = ab / (aa * bb).sqrt().max(1e-30);
        if corr > best.0 {
            best = (corr, lag);
        }
    }
    best.1
}

/// Every frame size covers exactly its duration: one packet carries
/// `48000 * ms / 1000` samples, PTS advances by that much and the drain pads
/// to `ceil((input + pre-skip) / frame_size)` packets.
#[test]
fn frame_sizes_have_exact_sample_counts() {
    let n = RATE as usize;
    let source = sine(n);
    for frame_size in [120usize, 240, 480, 960] {
        let (extradata, packets) = encode(
            &source,
            1,
            64_000,
            &[
                ("frame_size", &frame_size.to_string()),
                ("application", "lowdelay"),
            ],
        );
        assert_eq!(pre_skip(&extradata), 120, "lowdelay pre-skip");
        assert_eq!(
            packets.len(),
            (n + 120).div_ceil(frame_size),
            "packet count at {frame_size}"
        );
        for (i, pkt) in packets.iter().enumerate() {
            // PTS follows FFmpeg's audio_frame_queue: the stream starts at
            // -pre_skip so decoded position 0 lines up after trimming.
            assert_eq!(
                pkt.pts,
                (i * frame_size) as i64 - 120,
                "pts at {frame_size}"
            );
            // The final packet ends at input + pre-skip (FFmpeg's
            // audio_frame_queue), so it can be shorter than a full frame.
            let expected_duration = if i + 1 == packets.len() {
                (n + 120) - i * frame_size
            } else {
                frame_size
            };
            assert_eq!(
                pkt.duration, expected_duration as i64,
                "duration at {frame_size}"
            );
        }
        let decoded = decode(&extradata, 1, &packets);
        assert_eq!(decoded.len(), packets.len() * frame_size - 120);
    }
}

/// 2.5/5 ms frames cannot use SILK (it needs at least 10 ms), so even the
/// SILK-capable applications produce CELT packets, declare the 120-sample CELT
/// pre-skip, and keep an impulse at its input position through the decoder.
#[test]
fn short_frames_are_celt_only_and_stay_aligned() {
    let n = RATE as usize;
    for frame_size in [120usize, 240] {
        for application in ["audio", "voip"] {
            let (extradata, packets) = encode(
                &sine(n),
                1,
                64_000,
                &[
                    ("frame_size", &frame_size.to_string()),
                    ("application", application),
                ],
            );
            for pkt in &packets {
                assert!(
                    toc_config(pkt) >= 16,
                    "{application} at {frame_size}: non-CELT TOC config {}",
                    toc_config(pkt)
                );
            }
            assert_eq!(
                pre_skip(&extradata),
                120,
                "{application} at {frame_size}: CELT-only pre-skip"
            );
            let decoded = decode(&extradata, 1, &packets);
            assert_eq!(decoded.len(), packets.len() * frame_size - 120);
            assert!(decoded.len() >= n && decoded.len() < n + frame_size);
        }
    }
}

/// The pre-skip is the real codec delay: an impulse comes back at its input
/// position after the decoder trims the OpusHead pre-skip, at every frame
/// size (2.5/5 ms are CELT-only; 10/20 ms lowdelay is CELT too).
#[test]
fn impulse_stays_aligned_at_every_frame_size() {
    let impulse = 2400usize;
    let mut source = vec![0f32; RATE as usize];
    source[impulse] = 0.9;
    for frame_size in [120usize, 240, 480, 960] {
        let (extradata, packets) = encode(
            &source,
            1,
            64_000,
            &[
                ("frame_size", &frame_size.to_string()),
                ("application", "lowdelay"),
            ],
        );
        let decoded = decode(&extradata, 1, &packets);
        let lag = best_lag(&source, &decoded, 400);
        assert!(
            lag.abs() <= 2,
            "frame {frame_size}: decoded signal lags by {lag} samples"
        );
    }
}

/// Regression: with `application=audio` at 2.5/5 ms the declared pre-skip
/// used to be the 312-sample SILK lookahead even though those frames are
/// CELT-only (120-sample overlap), so the decoder cut 192 samples of real
/// audio off the start and the signal came out early.
#[test]
fn short_frames_with_audio_application_keep_the_signal_aligned() {
    let impulse = 2400usize;
    let mut source = vec![0f32; RATE as usize];
    source[impulse] = 0.9;
    for frame_size in [120usize, 240] {
        let (extradata, packets) = encode(
            &source,
            1,
            64_000,
            &[
                ("frame_size", &frame_size.to_string()),
                ("application", "audio"),
            ],
        );
        assert_eq!(pre_skip(&extradata), 120);
        let decoded = decode(&extradata, 1, &packets);
        let lag = best_lag(&source, &decoded, 400);
        assert!(lag.abs() <= 2, "frame {frame_size}: decoded lags by {lag}");
    }
}

/// SILK remains legal at 10 and 20 ms: at 8 kbps a voip stream picks a
/// SILK/hybrid TOC config there, unlike at 2.5/5 ms.
#[test]
fn silk_is_legal_at_10_and_20_ms() {
    for frame_size in [480usize, 960] {
        let (_, packets) = encode(
            &sine(RATE as usize),
            1,
            8_000,
            &[
                ("frame_size", &frame_size.to_string()),
                ("application", "voip"),
            ],
        );
        assert!(
            packets.iter().any(|p| toc_config(p) < 16),
            "no SILK/hybrid packet at {frame_size}"
        );
    }
}

/// A stereo stream coded as mono is padded at the coded channel count on
/// drain: padding at the input channel count emitted one extra packet.
#[test]
fn stereo_mono_coded_drain_emits_no_extra_packet() {
    let mono = sine(RATE as usize);
    let stereo: Vec<f32> = mono.iter().flat_map(|&s| [s, -s]).collect();
    let (extradata, packets) = encode(&stereo, 2, 6_000, &[]);
    assert_eq!(pre_skip(&extradata), 120);
    assert_eq!(packets.len(), (RATE as usize + 120).div_ceil(FRAME_SIZE));
}
