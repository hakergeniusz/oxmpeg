//! End-to-end gates for the MP3 encoder: frame syntax, demuxing, decoding.

mod common;

use common::{
    FRAME, Scratch, best_snr, concat, decode_ffmpeg, decode_oxmpeg, encode, fixture,
    interleaved_to_channels, parse_header, split_frames,
};

// Link the decoder registrations used through `InputContext`.
use oxmpeg_format_mp3_demux as _;
use oxmpeg_symphonia as _;

/// Encode a fixture and check every frame header against the requested
/// parameters, then write the stream to a scratch file.
fn encoded_file(
    channels: usize,
    rate: u32,
    bitrate: i64,
    kind: u8,
    frames: usize,
    name: &str,
) -> (Scratch, String, Vec<i16>) {
    let input = fixture(channels, frames * FRAME, rate, kind, 0x1234_5678);
    let packets = encode(&input, channels, rate, bitrate);
    let data = concat(&packets);

    let stream = split_frames(&data);
    assert_eq!(stream.len(), frames);
    for f in &stream {
        let h = parse_header(f);
        assert_eq!(h.channels, channels);
        assert_eq!(h.bitrate_index, common::bitrate_index(rate, bitrate));
        assert_eq!(
            h.sample_rate_index,
            [44100, 48000, 32000]
                .iter()
                .position(|&r| r == rate)
                .unwrap() as u32
        );
        assert_eq!(f.len(), h.frame_bytes);
    }

    let dir = Scratch::new(name);
    let path = dir.path("out.mp3");
    std::fs::write(&path, &data).unwrap();
    (dir, path, input)
}

#[test]
fn packet_pts_is_monotonic_and_frames_are_1152_samples() {
    let channels = 2usize;
    let rate = 44_100u32;
    let input = fixture(channels, 10 * FRAME, rate, 0, 7);
    let packets = encode(&input, channels, rate, 128_000);
    assert_eq!(packets.len(), 10);
    let mut last = i64::MIN;
    for p in &packets {
        assert_eq!(p.duration, FRAME as i64);
        assert!(p.pts > last, "pts {} after {}", p.pts, last);
        last = p.pts;
    }
}

#[test]
fn decodes_with_oxmpeg_and_ffmpeg() {
    let channels = 2usize;
    let rate = 44_100u32;
    let frames = 10usize;
    let (_dir, path, _input) = encoded_file(channels, rate, 128_000, 0, frames, "decode");

    let dec = decode_oxmpeg(&path);
    assert_eq!(dec.len(), channels, "decoder channel count");
    assert_eq!(dec[0].len(), frames * FRAME, "symphonia sample count");

    if let Some(ff) = decode_ffmpeg(&path, channels) {
        assert_eq!(ff[0].len(), frames * FRAME, "ffmpeg sample count");
        // Both decoders must agree on the duration (sample count).
        assert_eq!(ff[0].len(), dec[0].len());
    }
}

#[test]
fn mono_and_48k_decode() {
    for (channels, rate) in [(1usize, 44_100u32), (2, 48_000), (2, 32_000)] {
        let (_dir, path, _input) = encoded_file(channels, rate, 128_000, 1, 4, "params");
        let dec = decode_oxmpeg(&path);
        assert_eq!(dec.len(), channels);
        assert_eq!(dec[0].len(), 4 * FRAME);
    }
}

/// The hybrid filterbank, quantization and the reference decoder must invert
/// each other: a 440 Hz sine round-trips well above the SNR floor.  Before the
/// spectral normalization was fixed this measured about -3 dB.
#[test]
fn sine_roundtrip_snr() {
    for (channels, rate) in [(1usize, 44_100u32), (2, 44_100), (1, 48_000)] {
        let frames = 8usize;
        let input = fixture(channels, frames * FRAME, rate, 0, 7);
        let packets = encode(&input, channels, rate, 128_000);
        let dir = Scratch::new("snr");
        let path = dir.path("sine.mp3");
        std::fs::write(&path, concat(&packets)).unwrap();

        let src = interleaved_to_channels(&input, channels);
        let dec = decode_oxmpeg(&path);
        let (delay, snr) = best_snr(&src, &dec, 4000);
        assert!(
            snr > 30.0,
            "{channels}ch {rate} Hz: oxmpeg SNR {snr:.1} dB at delay {delay}"
        );

        if let Some(ff) = decode_ffmpeg(&path, channels) {
            let (delay, snr) = best_snr(&src, &ff, 4000);
            assert!(
                snr > 30.0,
                "{channels}ch {rate} Hz: ffmpeg SNR {snr:.1} dB at delay {delay}"
            );
        }
    }
}

/// Identical channels are the M/S best case: the difference channel is
/// silent, so the frame must use joint stereo with the M/S mode extension and
/// still decode faithfully.
#[test]
fn joint_stereo_uses_ms_for_correlated_channels() {
    let channels = 2usize;
    let rate = 44_100u32;
    let frames = 4usize;
    let mono = fixture(1, frames * FRAME, rate, 0, 7);
    let mut input = Vec::with_capacity(mono.len() * 2);
    for s in &mono {
        input.push(*s);
        input.push(*s);
    }
    let packets = encode(&input, channels, rate, 128_000);
    for p in &packets {
        let h = u32::from_be_bytes(p.data.data()[..4].try_into().unwrap());
        assert_eq!((h >> 6) & 3, 1, "joint stereo mode");
        assert_eq!(((h >> 4) & 3) & 2, 2, "M/S mode extension");
    }

    let dir = Scratch::new("ms");
    let path = dir.path("ms.mp3");
    std::fs::write(&path, concat(&packets)).unwrap();
    let src = interleaved_to_channels(&input, channels);
    let dec = decode_oxmpeg(&path);
    let (_, snr) = best_snr(&src, &dec, 4000);
    assert!(snr > 30.0, "M/S stereo SNR {snr:.1} dB");
}

#[test]
fn silence_decodes_to_silence() {
    let channels = 2usize;
    let rate = 44_100u32;
    let silence = vec![0i16; 4 * FRAME * channels];
    let packets = encode(&silence, channels, rate, 128_000);
    assert_eq!(packets.len(), 4);
    let dir = Scratch::new("silence");
    let path = dir.path("silence.mp3");
    std::fs::write(&path, concat(&packets)).unwrap();
    let dec = decode_oxmpeg(&path);
    assert_eq!(dec[0].len(), 4 * FRAME);
    let max = dec[0].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(max < 1.0, "silence decoded to {max}");
}

#[test]
fn partial_frame_is_padded_with_silence() {
    use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::sample_format::SampleFormat;
    use oxmpeg_encoder_mp3::Mp3Encoder;

    let channels = 2usize;
    let mut b = EncoderBuilder::new(CodecId::Mp3, MediaType::Audio);
    b.sample_rate = 44_100;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = ChannelLayout::unspec(channels as i32);
    b.bit_rate = 128_000;
    let mut enc = Mp3Encoder::new(&b).unwrap();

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
    let dir = Scratch::new("partial");
    let path = dir.path("partial.mp3");
    std::fs::write(&path, concat(&packets)).unwrap();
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
    use oxmpeg_encoder_mp3::Mp3Encoder;

    let channels = 2usize;
    let mut b = EncoderBuilder::new(CodecId::Mp3, MediaType::Audio);
    b.sample_rate = 44_100;
    b.sample_format = SampleFormat::S16;
    b.channel_layout = ChannelLayout::unspec(channels as i32);
    b.bit_rate = 128_000;
    let mut enc = Mp3Encoder::new(&b).unwrap();

    let input = fixture(channels, FRAME, 44_100, 1, 99);
    let frame = common::audio_frame(&input, channels, 44_100);

    // Encode two frames, discard the output, reset.
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    while enc.receive_packet().is_ok() {}
    enc.flush();

    // After the flush the stream restarts: one frame gives exactly the bytes
    // of a fresh encoder on the same frame.
    let mut fresh = Mp3Encoder::new(&b).unwrap();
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
    use oxmpeg_encoder_mp3::Mp3Encoder;

    let mut b = EncoderBuilder::new(CodecId::Mp3, MediaType::Audio);
    b.channel_layout = ChannelLayout::unspec(2);
    // Unsupported (MPEG-2 LSF) sample rate.
    b.sample_rate = 22_050;
    b.bit_rate = 64_000;
    assert!(Mp3Encoder::new(&b).is_err());
    // Unsupported bitrate.
    b.sample_rate = 44_100;
    b.bit_rate = 100_000;
    assert!(Mp3Encoder::new(&b).is_err());
    // Unsupported channel count.
    b.channel_layout = ChannelLayout::unspec(6);
    b.bit_rate = 128_000;
    assert!(Mp3Encoder::new(&b).is_err());
}
