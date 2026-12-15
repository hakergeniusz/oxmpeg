//! M1 gate: the MP2 encoder's output decodes with both decoders.
//!
//! For each (channels, sample rate, bitrate) case the encoder produces a raw
//! MPEG audio stream; the stream is decoded with oxmpeg's symphonia MP2/MP3
//! decoder and, when an `ffmpeg` binary is available, with the reference
//! decoder too.  The decoded audio is delay-aligned against the source and the
//! SNR is measured; the frame headers, frame count and duration are checked
//! independently of any external tool.
//!
//! The alignment is measured on a broadband noise probe with the same
//! parameters: periodic tones can alias the search at multiples of their
//! period, noise cannot.

mod common;

use common::{
    FRAME, Scratch, best_snr, bitrate_index, concat, decode_ffmpeg, decode_oxmpeg, encode, fixture,
    interleaved_to_channels, parse_header, snr_at, split_frames,
};

// Link the decoder registrations used through `InputContext`.
use oxmpeg_symphonia as _;

/// SNR floor per fixture kind.  The reference encoder (`mp2fixed`) measures
/// 3.5 dB on broadband noise at 128 kbit/s, so noise has no high floor: the
/// fixed psychoacoustic model of the MPEG audio reference spends its bits on
/// the low subbands.  Tones are well coded.
const FLOOR_SINE: f64 = 30.0;
const FLOOR_TONE_NOISE: f64 = 15.0;
const FLOOR_NOISE: f64 = 2.0;

fn floor(kind: u8) -> f64 {
    match kind {
        0 => FLOOR_SINE,
        1 => FLOOR_TONE_NOISE,
        _ => FLOOR_NOISE,
    }
}

#[test]
fn m1_snr_table_both_decoders() {
    let mut rows = Vec::new();
    for channels in [1, 2] {
        for rate in [44_100u32, 48_000] {
            for bitrate in [128_000i64, 192_000] {
                for kind in [0u8, 1, 2] {
                    rows.push(measure(channels, rate, bitrate, kind));
                }
            }
        }
    }
    println!(
        "{:>3} {:>6} {:>7} {:>5} {:>9} {:>9} {:>6}",
        "ch", "rate", "bitrate", "kind", "oxmpeg", "ffmpeg", "delay"
    );
    for r in &rows {
        println!(
            "{:>3} {:>6} {:>7} {:>5} {:>9.2} {:>9} {:>6}",
            r.channels,
            r.rate,
            r.bitrate,
            r.kind,
            r.oxmpeg_snr,
            r.ffmpeg_snr
                .map(|s| format!("{s:.2}"))
                .unwrap_or("-".into()),
            r.delay
        );
        assert!(
            r.oxmpeg_snr >= floor(r.kind),
            "oxmpeg SNR too low for kind {}: {} dB",
            r.kind,
            r.oxmpeg_snr
        );
        if let Some(reference) = r.ffmpeg_snr {
            assert!(
                (reference - r.oxmpeg_snr).abs() <= 1.0,
                "decoders disagree: oxmpeg {} dB vs ffmpeg {} dB",
                r.oxmpeg_snr,
                reference
            );
        }
    }
}

struct Row {
    channels: usize,
    rate: u32,
    bitrate: i64,
    kind: u8,
    oxmpeg_snr: f64,
    ffmpeg_snr: Option<f64>,
    delay: usize,
}

/// Encode a fixture, write it out, and return the path together with the
/// source samples.
fn encoded_file(
    channels: usize,
    rate: u32,
    bitrate: i64,
    kind: u8,
    seed: u32,
    name: &str,
) -> (Scratch, String, Vec<i16>) {
    let input = fixture(channels, 10 * FRAME, rate, kind, seed);
    let packets = encode(&input, channels, rate, bitrate);
    let data = concat(&packets);

    // Header sanity: frame count, per-frame size, mode and rate.
    let frames = split_frames(&data);
    assert_eq!(frames.len(), input.len().div_ceil(FRAME * channels));
    for f in &frames {
        let h = parse_header(f);
        assert_eq!(h.channels, channels);
        assert_eq!(h.bitrate_index, bitrate_index(rate, bitrate));
        assert_eq!(
            h.sample_rate_index,
            [44100, 48000, 32000]
                .iter()
                .position(|&r| r == rate)
                .unwrap() as u32
        );
        assert_eq!(h.version_lsf, matches!(rate, 16000 | 22050 | 24000));
        assert_eq!(f.len(), h.frame_bytes);
    }

    let dir = Scratch::new(name);
    let path = dir.path("out.mp2");
    std::fs::write(&path, &data).unwrap();
    (dir, path, input)
}

/// Decoder alignment measured on a noise probe: (oxmpeg delay, ffmpeg delay).
fn probe_delays(channels: usize, rate: u32, bitrate: i64) -> (usize, Option<usize>) {
    let (_dir, path, input) = encoded_file(channels, rate, bitrate, 2, 0x5eed, "probe");
    let src = interleaved_to_channels(&input, channels);
    let d_ox = best_snr(&src, &decode_oxmpeg(&path), 3000).0;
    let d_ff = decode_ffmpeg(&path, channels).map(|d| best_snr(&src, &d, 3000).0);
    (d_ox, d_ff)
}

fn measure(channels: usize, rate: u32, bitrate: i64, kind: u8) -> Row {
    let (delay, ffmpeg_delay) = probe_delays(channels, rate, bitrate);
    let (_dir, path, input) = encoded_file(channels, rate, bitrate, kind, 0x1234_5678, "case");
    let src = interleaved_to_channels(&input, channels);

    let dec = decode_oxmpeg(&path);
    assert_eq!(dec.len(), channels, "decoder channel count");
    // Every frame decodes to 1152 samples.
    assert_eq!(dec[0].len(), 10 * FRAME);
    let oxmpeg_snr = snr_at(&src, &dec, delay);

    let ffmpeg_snr = decode_ffmpeg(&path, channels).map(|d| {
        assert_eq!(d[0].len(), 10 * FRAME);
        snr_at(&src, &d, ffmpeg_delay.unwrap_or(delay))
    });

    Row {
        channels,
        rate,
        bitrate,
        kind,
        oxmpeg_snr,
        ffmpeg_snr,
        delay,
    }
}

#[test]
fn partial_frame_is_padded_with_silence() {
    use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_encoder_mp2::Mp2Encoder;

    let channels = 2usize;
    let mut b = EncoderBuilder::new(CodecId::Mp2, MediaType::Audio);
    b.sample_rate = 44_100;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = ChannelLayout::unspec(channels as i32);
    b.bit_rate = 128_000;
    let mut enc = Mp2Encoder::new(&b).unwrap();

    // One and a half frames of input.
    let input = fixture(channels, FRAME + FRAME / 2, 44_100, 0, 7);
    enc.send_frame(Some(&common::audio_frame(&input, channels, 44_100)))
        .unwrap();
    enc.send_frame(None).unwrap();
    let mut packets = Vec::new();
    while let Ok(p) = enc.receive_packet() {
        packets.push(p);
    }
    assert_eq!(packets.len(), 2);
    // The last packet carries the discard-padding side data for the 576
    // zero samples spliced in.
    assert!(packets[0].side_data.is_empty());
    let sd = &packets[1].side_data[0];
    assert_eq!(
        sd.data_type,
        oxmpeg_core::packet::PacketSideDataType::SkipSamples
    );
    assert_eq!(u32::from_le_bytes(sd.data[4..8].try_into().unwrap()), 576);

    // And the padded stream still decodes cleanly.
    let data = concat(&packets);
    let frames = split_frames(&data);
    assert_eq!(frames.len(), 2);
    let dir = Scratch::new("partial");
    let path = dir.path("partial.mp2");
    std::fs::write(&path, &data).unwrap();
    let dec = decode_oxmpeg(&path);
    assert_eq!(dec[0].len(), 2 * FRAME);
}

#[test]
fn flush_resets_the_stream() {
    use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_encoder_mp2::Mp2Encoder;

    let channels = 2usize;
    let mut b = EncoderBuilder::new(CodecId::Mp2, MediaType::Audio);
    b.sample_rate = 44_100;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = ChannelLayout::unspec(channels as i32);
    b.bit_rate = 192_000;
    let mut enc = Mp2Encoder::new(&b).unwrap();

    let input = fixture(channels, FRAME, 44_100, 1, 99);
    let frame = common::audio_frame(&input, channels, 44_100);

    // Encode two frames, discard the output, reset.
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    while enc.receive_packet().is_ok() {}
    enc.flush();

    // After the flush the stream restarts: one frame gives exactly the
    // bytes of a fresh encoder on the same frame.
    let mut fresh = Mp2Encoder::new(&b).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    fresh.send_frame(Some(&frame)).unwrap();
    let (a, c) = (
        enc.receive_packet().unwrap(),
        fresh.receive_packet().unwrap(),
    );
    assert_eq!(a.data.data(), c.data.data());
    assert_eq!(a.pts, c.pts);
}

#[test]
fn rejects_unsupported_parameters() {
    use oxmpeg_codec::encoder::EncoderBuilder;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_encoder_mp2::Mp2Encoder;

    let mut b = EncoderBuilder::new(CodecId::Mp2, MediaType::Audio);
    b.channel_layout = ChannelLayout::unspec(2);
    // Unsupported sample rate.
    b.sample_rate = 11_025;
    b.bit_rate = 64_000;
    assert!(Mp2Encoder::new(&b).is_err());
    // Unsupported bitrate for the rate.
    b.sample_rate = 44_100;
    b.bit_rate = 100_000;
    assert!(Mp2Encoder::new(&b).is_err());
    // Unsupported channel count.
    b.channel_layout = ChannelLayout::unspec(6);
    b.bit_rate = 128_000;
    assert!(Mp2Encoder::new(&b).is_err());
}
