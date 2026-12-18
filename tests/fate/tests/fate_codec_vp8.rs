//! FATE-style integration tests for the native VP8 decoder and encoder.
//!
//! Verifies:
//! 1. Decoder registration at priority 100 for `CodecId::Vp8`.
//! 2. Decoder creation and empty receive/flush behaviour without data.
//! 3. End-to-end decode of a VP8 keyframe from `$FATE_SUITE` (skipped when
//!    the suite is unavailable), checking frame count, dimensions and the
//!    presence of three YUV420p planes with a keyframe flag on the first
//!    decoded frame.
//! 4. Encoder -> decoder cross-check: a deterministic gradient encodes to a
//!    single keyframe packet whose decoded luma stays above a PSNR floor.

use std::path::PathBuf;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::registry;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameFlags;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;

// Ensure the decoder and encoder registrations are linked into this test
// binary.
use oxmpeg_codec_vp8 as _;
use oxmpeg_format_ivf as _;
// Package `oxmpeg-encoder-vp8`; its library is named `vp8_native`.
use vp8_native as _;

fn suite_dir() -> Option<PathBuf> {
    std::env::var("FATE_SUITE").ok().map(PathBuf::from)
}

#[test]
fn vp8_decoder_registered_at_priority_100() {
    let factory = registry::find_decoder(CodecId::Vp8).expect("VP8 decoder not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.codec_id, CodecId::Vp8);
    assert_eq!(desc.name, "vp8");
    assert_eq!(desc.media_type, MediaType::Video);
    assert_eq!(desc.priority, 100);

    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let decoder = factory.create(params).expect("cannot create VP8 decoder");
    assert_eq!(decoder.descriptor().id, CodecId::Vp8);
}

#[test]
fn vp8_decoder_empty_state() {
    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut decoder = registry::find_decoder(CodecId::Vp8)
        .unwrap()
        .create(params)
        .unwrap();
    // No packet yet -> Again.
    assert!(matches!(decoder.receive_frame(), Err(Error::Again)));
    // Flush must not panic on an empty decoder.
    decoder.flush();
}

#[test]
fn vp8_fate_keyframe_decode() {
    let Some(suite) = suite_dir() else {
        eprintln!("FATE_SUITE not set; skipping VP8 FATE decode test");
        return;
    };
    let path = suite
        .join("vp8-test-vectors-r1")
        .join("vp80-00-comprehensive-001.ivf");
    if !path.exists() {
        eprintln!("{} not present; skipping", path.display());
        return;
    }

    use oxmpeg_format::context::InputContext;
    let mut input = match InputContext::open(path.to_str().unwrap()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cannot open VP8 vector: {e:?}; skipping");
            return;
        }
    };
    let params = input.streams[0].codec_params.clone();
    assert_eq!(params.codec_id, CodecId::Vp8);
    let mut decoder = registry::find_decoder(CodecId::Vp8)
        .expect("VP8 decoder not found")
        .create(params)
        .unwrap();

    let mut frames = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                if decoder.send_packet(Some(&pkt)).is_ok() {
                    loop {
                        match decoder.receive_frame() {
                            Ok(f) => frames.push(f),
                            Err(Error::Again) => break,
                            Err(e) => panic!("receive_frame: {e:?}"),
                        }
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    decoder.send_packet(None).unwrap();
    while let Ok(f) = decoder.receive_frame() {
        frames.push(f);
    }

    assert!(!frames.is_empty(), "no VP8 frames decoded");
    for frame in &frames {
        let video = frame.video().expect("expected a video frame");
        assert_eq!(video.format, PixelFormat::Yuv420p);
        assert_eq!(video.planes.len(), 3);
        assert!(video.width >= 16 && video.height >= 16);
    }
    // Keyframe flag must be present on the first decoded frame.
    assert!(frames[0].flags.contains(FrameFlags::KEY));
}

/// Bit-exact framecrc parity against FFmpeg for a profile-0 VP8 stream that
/// exercises inter prediction, sub-pixel motion compensation (luma EPEL and
/// chroma EPEL) and the right-edge padding columns of the coded frame.
///
/// The expected Adler-32 values come from
/// `ffmpeg -bitexact -i sintel-signbias.ivf -f framecrc -`. They guard two
/// regressions fixed together:
///   * chroma MC must use the EPEL 4/6-tap filters for profile 0, not bilinear;
///   * reference-frame reads clamp to the coded size (16 * mb_width/height),
///     so the padding columns inside the last macroblock stay addressable.
#[test]
fn vp8_fate_sintel_framecrc_parity() {
    let Some(sample) = oxmpeg_fate::fate_sample("vp8/sintel-signbias.ivf") else {
        eprintln!("vp8/sintel-signbias.ivf not present; skipping");
        return;
    };

    let expected: [(&str, usize); 9] = [
        ("0x28da37ad", 614880),
        ("0x0b42feab", 614880),
        ("0xb8d6f27b", 614880),
        ("0x24dd487a", 614880),
        ("0x8229e155", 614880),
        ("0x3559610a", 614880),
        ("0xcf1b54b1", 614880),
        ("0xd3f1d787", 614880),
        ("0x6535b2e8", 614880),
    ];

    let lines = oxmpeg_fate::run_oxmpeg_framecrc(&sample).expect("oxmpeg-framecrc failed");
    let frames: Vec<(String, usize)> = lines
        .iter()
        .filter(|l| l.starts_with("0,"))
        .map(|l| {
            let fields: Vec<&str> = l.split(',').map(str::trim).collect();
            (fields[5].to_string(), fields[4].parse().unwrap())
        })
        .collect();

    assert_eq!(frames.len(), expected.len(), "frame count differs");
    for (i, ((crc, size), (exp_crc, exp_size))) in frames.iter().zip(expected).enumerate() {
        assert_eq!(*size, exp_size, "frame {i}: size differs");
        assert_eq!(crc, exp_crc, "frame {i}: checksum differs");
    }
}

/// Encode -> decode cross-check for the VP8 encoder.
///
/// The native VP8 encoder is part of the tree (`oxmpeg-encoder-vp8`), so a
/// missing encoder registration is a hard failure instead of a skip. A
/// deterministic 64x64 gradient is encoded, the bitstream is decoded with
/// the native VP8 decoder, and the luma PSNR against the source must stay
/// above a conservative floor.
#[test]
fn vp8_encode_decode_crosscheck() {
    use oxmpeg_codec::encoder::EncoderBuilder;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
    use oxmpeg_core::rational::Rational;

    let factory = registry::find_encoder(CodecId::Vp8).expect("VP8 encoder not registered");
    assert_eq!(factory.descriptor().codec_id, CodecId::Vp8);
    assert_eq!(factory.descriptor().media_type, MediaType::Video);

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;
    let w = WIDTH as usize;
    let h = HEIGHT as usize;
    let cw = w / 2;
    let ch = h / 2;

    // Deterministic luma gradient with a neutral chroma plane.
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            y[row * w + col] = ((col * 4 + row * 2) % 220 + 16) as u8;
        }
    }
    let u = vec![128u8; cw * ch];
    let v = vec![128u8; cw * ch];

    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    frame.pts = 0;
    frame.duration = 1;
    if let FrameData::Video(video) = &mut frame.data {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw,
            },
        ];
    }

    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.time_base = Rational::new(1, 30);
    let mut encoder = builder.open().expect("open VP8 encoder");
    encoder.send_frame(Some(&frame)).expect("send VP8 frame");
    encoder.send_frame(None).expect("flush VP8 encoder");

    let mut packets = Vec::new();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof) | Err(Error::Again) => break,
            Err(e) => panic!("receive_packet: {e:?}"),
        }
    }
    assert_eq!(
        packets.len(),
        1,
        "keyframe-only VP8 encoder should emit one packet for one frame"
    );
    let tagged = packets[0].data.data();
    assert!(!tagged.is_empty(), "VP8 encoder produced an empty packet");
    assert_eq!(
        tagged[0] & 1,
        0,
        "first VP8 packet is not a keyframe (frame tag bit 0 set)"
    );

    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut decoder = registry::find_decoder(CodecId::Vp8)
        .expect("VP8 decoder not registered")
        .create(params)
        .expect("create VP8 decoder");
    let mut frames = Vec::new();
    for pkt in &packets {
        decoder.send_packet(Some(pkt)).expect("send VP8 packet");
        while let Ok(f) = decoder.receive_frame() {
            frames.push(f);
        }
    }
    decoder.send_packet(None).expect("flush VP8 decoder");
    while let Ok(f) = decoder.receive_frame() {
        frames.push(f);
    }
    assert_eq!(
        frames.len(),
        1,
        "encode/decode produced a different frame count"
    );

    let video = frames[0].video().expect("decoded VP8 frame");
    assert_eq!((video.width, video.height), (WIDTH, HEIGHT));
    let plane = &video.planes[0];
    let decoded = &plane.buffer.data()[plane.offset..plane.offset + w * h];

    let mse: f64 = y
        .iter()
        .zip(decoded)
        .map(|(a, b)| {
            let d = f64::from(*a) - f64::from(*b);
            d * d
        })
        .sum::<f64>()
        / (w * h) as f64;
    assert!(
        mse > 0.0,
        "decoded luma is byte-identical to a lossy source"
    );
    let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
    eprintln!("VP8 encode/decode: luma PSNR={psnr:.2} dB (floor 25 dB)");
    assert!(
        psnr >= 25.0,
        "VP8 encode/decode luma PSNR {psnr:.1} dB below the 25 dB floor"
    );
}

/// Regression guard for two inter-frame bugs fixed together in the
/// conformance vectors:
///   * segmentation feature data (base quantiser, filter level, absolute
///     flag) must persist across interframes that do not signal an update -
///     vp80-00-comprehensive-010 and -013 decoded with the wrong quantiser
///     from the first inter frame on;
///   * profile-3 streams mask the chroma motion vector to integer pel -
///     vp80-00-comprehensive-005 had chroma-only differences.
///
/// Expected Adler-32 values come from
/// `ffmpeg -bitexact -i <sample> -f framecrc -`.
#[test]
fn vp8_fate_conformance_framecrc_parity() {
    // (sample, [(frame index, adler32, frame size)])
    let cases: &[(&str, &[(usize, &str, usize)])] = &[
        (
            "vp8-test-vectors-r1/vp80-00-comprehensive-005.ivf",
            &[(1, "0x561729d7", 38016)],
        ),
        (
            "vp8-test-vectors-r1/vp80-00-comprehensive-010.ivf",
            &[(24, "0x2f29dd86", 115200)],
        ),
        (
            "vp8-test-vectors-r1/vp80-00-comprehensive-013.ivf",
            &[(1, "0xaf197bd3", 38016)],
        ),
    ];

    let mut checked = 0;
    for (name, expected) in cases {
        let Some(sample) = oxmpeg_fate::fate_sample(name) else {
            eprintln!("{name} not present; skipping");
            continue;
        };
        checked += 1;
        let lines = oxmpeg_fate::run_oxmpeg_framecrc(&sample).expect("oxmpeg-framecrc failed");
        let frames: Vec<(String, usize)> = lines
            .iter()
            .filter(|l| l.starts_with("0,"))
            .map(|l| {
                let fields: Vec<&str> = l.split(',').map(str::trim).collect();
                (fields[5].to_string(), fields[4].parse().unwrap())
            })
            .collect();
        for &(idx, exp_crc, exp_size) in expected.iter() {
            let (crc, size) = frames
                .get(idx)
                .unwrap_or_else(|| panic!("{name}: frame {idx} missing"));
            assert_eq!(*size, exp_size, "{name} frame {idx}: size differs");
            assert_eq!(crc, exp_crc, "{name} frame {idx}: checksum differs");
        }
    }
    oxmpeg_fate::skip_if_no_samples!(checked, "VP8");
}
