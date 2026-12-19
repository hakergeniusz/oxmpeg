//! End-to-end tests for the mjpeg still-image muxer: the packet a JPEG
//! encoder produces is written verbatim, and the written file decodes
//! back with the oxmpeg MJPEG decoder at high PSNR.
//!
//! The system-ffmpeg cross-check is deliberately not part of the test
//! suite (Cargo tests must not depend on a system ffmpeg); it is covered
//! by the PR's external validation report.

use mjpeg_native::encode_still;
use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_mjpeg::MjpegDecoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension};
use oxmpeg_format_mjpeg_mux as _;

fn temp_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-format-mjpeg-mux-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn plane_dims(format: PixelFormat, w: u32, h: u32) -> Vec<(u32, u32)> {
    match format {
        PixelFormat::Gray8 => vec![(w, h)],
        PixelFormat::Yuv444p | PixelFormat::Yuvj444p => vec![(w, h), (w, h), (w, h)],
        PixelFormat::Yuv422p | PixelFormat::Yuvj422p => {
            vec![(w, h), (w.div_ceil(2), h), (w.div_ceil(2), h)]
        }
        _ => vec![
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ],
    }
}

/// Smooth two-dimensional gradient plus a checkerboard: enough low and
/// high frequency content for a meaningful PSNR.
fn gradient_frame(w: u32, h: u32, format: PixelFormat) -> Frame {
    let mut frame = Frame::new_video(w, h, format);
    let video = frame.video_mut().unwrap();
    for (plane, (pw, ph)) in plane_dims(format, w, h).into_iter().enumerate() {
        let mut data = Vec::with_capacity((pw * ph) as usize);
        for y in 0..ph {
            for x in 0..pw {
                let gradient = (x * 3 + y * 5 + plane as u32 * 41) % 256;
                let checker = if ((x / 8) + (y / 8)) % 2 == 0 { 16 } else { 0 };
                data.push((gradient + checker).min(255) as u8);
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: pw as usize,
        });
    }
    frame
}

/// Write one packet through the mjpeg muxer and return the file bytes.
fn mux_one(name: &str, packet: &[u8]) -> Vec<u8> {
    let path = temp_path(name);
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = find_muxer_by_name("mjpeg")
        .expect("mjpeg muxer registered")
        .create()
        .unwrap();
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    muxer
        .write_packet(&mut io, &Packet::from_slice(packet))
        .unwrap();
    muxer.write_trailer(&mut io).unwrap();
    drop(io);
    std::fs::read(&path).unwrap()
}

fn decode(data: &[u8]) -> Frame {
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    let mut decoder = MjpegDecoder::new(&params).unwrap();
    decoder
        .send_packet(Some(&Packet::from_slice(data)))
        .unwrap();
    decoder.receive_frame().unwrap()
}

#[test]
fn registered_by_name_and_image_extensions() {
    let by_name = find_muxer_by_name("mjpeg").expect("mjpeg muxer");
    assert_eq!(by_name.descriptor().video_codec, CodecId::Mjpeg);
    assert_eq!(by_name.descriptor().audio_codec, CodecId::None);
    for ext in ["jpg", "jpeg", "mjpg", "mjpeg", "mpo"] {
        let by_ext =
            guess_muxer_by_extension(ext).unwrap_or_else(|| panic!("muxer for extension {ext}"));
        assert_eq!(by_ext.descriptor().name, "mjpeg", "{ext}");
    }
}

#[test]
fn muxer_writes_the_still_verbatim_once() {
    let frame = gradient_frame(64, 48, PixelFormat::Yuv420p);
    let jpeg = encode_still(&frame, 90).unwrap();
    assert_eq!(&jpeg[..2], &[0xff, 0xd8], "encoder emits SOI");
    assert_eq!(&jpeg[jpeg.len() - 2..], &[0xff, 0xd9], "encoder emits EOI");

    let muxed = mux_one("verbatim.jpg", &jpeg);
    assert_eq!(muxed, jpeg);

    // A second packet would corrupt a still-image file: clean error.
    let path = temp_path("second-packet.jpg");
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = find_muxer_by_name("mjpeg").unwrap().create().unwrap();
    let params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    muxer
        .write_packet(&mut io, &Packet::from_slice(&jpeg))
        .unwrap();
    assert!(
        muxer
            .write_packet(&mut io, &Packet::from_slice(&jpeg))
            .is_err()
    );
}

#[test]
fn muxer_rejects_non_mjpeg_stream() {
    let path = temp_path("reject.h264");
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = find_muxer_by_name("mjpeg").unwrap().create().unwrap();
    let params = CodecParameters::new(CodecId::H264, MediaType::Video);
    assert!(
        muxer
            .write_header(&mut io, &[Stream::new(0, params)])
            .is_err()
    );
}

#[test]
fn roundtrip_decodes_at_high_psnr() {
    let (w, h) = (64u32, 48u32);
    let source = gradient_frame(w, h, PixelFormat::Yuv420p);
    let jpeg = encode_still(&source, 90).unwrap();
    let muxed = mux_one("roundtrip.jpg", &jpeg);

    let decoded = decode(&muxed);
    let FrameData::Video(video) = &decoded.data else {
        panic!("expected video frame");
    };
    assert_eq!((video.width, video.height), (w, h));
    // Full-range output for a JPEG source, same plane layout as yuv420p.
    assert_eq!(video.format, PixelFormat::Yuvj420p);

    let src = source.video().unwrap();
    assert_eq!(video.planes.len(), src.planes.len());
    let mut sse = 0f64;
    let mut count = 0u64;
    for (p, (sp, dp)) in src.planes.iter().zip(&video.planes).enumerate() {
        let (pw, ph) = plane_dims(PixelFormat::Yuv420p, w, h)[p];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let a = sp.buffer.data()[sp.offset + y * sp.linesize + x] as f64;
                let b = dp.buffer.data()[dp.offset + y * dp.linesize + x] as f64;
                sse += (a - b) * (a - b);
                count += 1;
            }
        }
    }
    let mse = sse / count as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    };
    assert!(psnr.is_finite(), "PSNR must be finite, got {psnr}");
    assert!(
        psnr > 35.0,
        "PSNR {psnr:.2} dB at quality 90 must exceed 35 dB"
    );
}
