//! Gate: the pre-skip declared in OpusHead must match the encoder's measured
//! lookahead on CELT-coded content, where rusty-opus's delay is exactly the
//! MDCT overlap (120 samples). SILK/hybrid content delays ~340 samples instead
//! (a rusty-opus encoder limitation, see `pre_skip_for`), so it is measured
//! and reported, not asserted against the declared 312.

use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use rusty_opus::OpusDecoder;

// Keep the adapter's inventory registration linked into the test binary.
use oxmpeg_opus_enc as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;

fn noise(len: usize) -> Vec<f32> {
    let mut state = 0x1234_5678u64;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as i32 as f32) / (1u32 << 30) as f32 * 0.5
        })
        .collect()
}

/// 50 Hz -> 800 Hz linear chirp: non-periodic, so its correlation peak is
/// unambiguous even after heavy SILK low-pass filtering.
fn chirp(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            0.5 * (std::f32::consts::TAU * (50.0 * t + 375.0 * t * t)).sin()
        })
        .collect()
}

fn audio_frame(samples: &[f32]) -> Frame {
    let mut frame = Frame::new_audio(
        samples.len() as u32,
        SampleFormat::Flt,
        RATE,
        ChannelLayout::mono(),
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

/// Encode through the adapter, then decode the packets with rusty-opus
/// directly (no pre-skip trim) and measure the delay by correlation.
/// Returns (declared pre-skip, measured lookahead).
fn measure(application: &str, bitrate: i64, source: Vec<f32>) -> (u32, usize) {
    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = ChannelLayout::mono();
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = bitrate;
    builder = builder.option("application", application);
    let mut encoder = builder.open().expect("Opus encoder is registered");
    let extradata = encoder.extradata().expect("OpusHead extradata");
    let declared = u32::from(u16::from_le_bytes([extradata[10], extradata[11]]));

    for chunk in source.chunks(FRAME_SIZE) {
        encoder.send_frame(Some(&audio_frame(chunk))).unwrap();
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

    let mut decoder = OpusDecoder::new(RATE as i32, 1).expect("decoder");
    let mut buf = vec![0f32; 5760];
    let mut decoded = Vec::new();
    for pkt in &packets {
        let got = decoder.decode(pkt.data.data(), 5760, &mut buf).unwrap();
        decoded.extend_from_slice(&buf[..got]);
    }

    let mut best = (f64::NEG_INFINITY, 0usize);
    for lag in 0..=400 {
        // Half a second is plenty for a stable correlation peak and keeps the
        // debug-build search fast.
        let n = source
            .len()
            .min(decoded.len())
            .saturating_sub(lag)
            .min(24_000);
        let mut ab = 0f64;
        let mut aa = 0f64;
        let mut bb = 0f64;
        for i in 0..n {
            let a = f64::from(source[i]);
            let b = f64::from(decoded[i + lag]);
            ab += a * b;
            aa += a * a;
            bb += b * b;
        }
        let corr = ab / (aa * bb).sqrt().max(1e-12);
        if corr > best.0 {
            best = (corr, lag);
        }
    }
    (declared, best.1)
}

/// CELT-coded content: the declared pre-skip is exactly the measured delay.
#[test]
fn declared_pre_skip_matches_celt_lookahead() {
    // Restricted low delay is CELT by definition; general audio at 64 kbps
    // is CELT for broadband content too.
    for application in ["lowdelay", "audio"] {
        let (declared, measured) = measure(application, 64_000, noise(RATE as usize));
        assert_eq!(
            declared as usize, measured,
            "{application}: declared pre-skip {declared} != measured lookahead {measured}"
        );
    }
}

/// Voice at a low rate is SILK/hybrid: rusty-opus delays ~340 samples while
/// the OpusHead declares libopus's 312. This documents the residual shift
/// (the decoder cannot compensate a mode-dependent encoder delay).
#[test]
fn silk_lookahead_is_measured() {
    let (declared, measured) = measure("voip", 12_000, chirp(RATE as usize));
    eprintln!("voip 12k: declared {declared}, measured lookahead {measured}");
    assert_eq!(declared, 312);
    assert!(
        (300..=380).contains(&measured),
        "SILK lookahead {measured} outside the measured band"
    );
}
