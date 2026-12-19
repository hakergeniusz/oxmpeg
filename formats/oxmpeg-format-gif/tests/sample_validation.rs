//! Sample-based cross-validation of the GIF demuxer + decoder against
//! system ffmpeg.
//!
//! Requires `OXMPEG_GIF_SAMPLES` to point at a directory of `.gif`
//! samples (and `bad/` subdirectory for malformed ones) and `ffmpeg`
//! on PATH. Without the variable every test is a no-op so the normal
//! hermetic `cargo test` run is unaffected.
//!
//! The decoders are compared as raw BGRA byte streams: FFmpeg's GIF
//! decoder outputs `AV_PIX_FMT_RGB32` which is BGRA on little-endian
//! targets, exactly what `oxmpeg-codec-gif` emits.

use std::path::{Path, PathBuf};
use std::process::Command;

// Link the codec's inventory registration into this test binary.
use oxmpeg_codec_gif as _;

use oxmpeg_codec::registry::find_decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_format::demuxer::Demuxer;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format_gif::GifDemuxer;

fn samples_dir() -> Option<PathBuf> {
    std::env::var_os("OXMPEG_GIF_SAMPLES").map(PathBuf::from)
}

fn gif_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "gif"))
        .collect();
    files.sort();
    files
}

fn plane_bytes(frame: &Frame) -> &[u8] {
    match &frame.data {
        FrameData::Video(v) => {
            let plane = &v.planes[0];
            &plane.buffer.data()[plane.offset..plane.offset + plane.linesize * v.height as usize]
        }
        _ => &[],
    }
}

/// Decode a whole GIF file through the demuxer + registered decoder,
/// concatenating every frame's packed BGRA bytes.
fn decode_file(path: &Path) -> Result<Vec<u8>, String> {
    let path = path.to_str().ok_or("non-UTF-8 sample path")?;
    let mut io = BufferedIo::new(Box::new(FileIo::open(path).map_err(|e| e.to_string())?));
    let mut demuxer = GifDemuxer::new();
    let header = demuxer.read_header(&mut io).map_err(|e| e.to_string())?;
    let stream = header.streams.first().ok_or("no stream")?;
    let factory = find_decoder(CodecId::Gif).ok_or("no GIF decoder registered")?;
    let mut decoder = factory
        .create(stream.codec_params.clone())
        .map_err(|e| e.to_string())?;

    let mut out = Vec::new();
    loop {
        let packet = match demuxer.read_packet(&mut io) {
            Ok(p) => p,
            Err(Error::Eof) => break,
            Err(e) => return Err(e.to_string()),
        };
        decoder
            .send_packet(Some(&packet))
            .map_err(|e| e.to_string())?;
        drain(&mut decoder, &mut out)?;
    }
    decoder.send_packet(None).map_err(|e| e.to_string())?;
    drain(&mut decoder, &mut out)?;
    Ok(out)
}

fn drain(
    decoder: &mut Box<dyn oxmpeg_codec::decoder::Decoder>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => out.extend_from_slice(plane_bytes(&frame)),
            Err(Error::Again) | Err(Error::Eof) => return Ok(()),
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// System ffmpeg decoding of the same file as packed BGRA.
fn ffmpeg_bgra(path: &Path) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgra",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .expect("failed to run ffmpeg");
    assert!(out.status.success(), "ffmpeg failed on {path:?}");
    out.stdout
}

#[test]
fn decoder_matches_system_ffmpeg() {
    let Some(dir) = samples_dir() else { return };
    let files = gif_files(&dir);
    assert!(!files.is_empty(), "no GIF samples in {dir:?}");
    for path in files {
        let ours = decode_file(&path).expect("oxmpeg decode failed");
        let theirs = ffmpeg_bgra(&path);
        assert!(
            !ours.is_empty(),
            "{}: oxmpeg decoded no frame data",
            path.display()
        );
        println!("{}: {} BGRA bytes match ffmpeg", path.display(), ours.len());
        assert_eq!(
            ours.len(),
            theirs.len(),
            "{}: decoded size differs (oxmpeg {} vs ffmpeg {})",
            path.display(),
            ours.len(),
            theirs.len()
        );
        if let Some(pos) = ours.iter().zip(&theirs).position(|(a, b)| a != b) {
            panic!(
                "{}: first pixel byte difference at offset {} (oxmpeg {:#x} vs ffmpeg {:#x})",
                path.display(),
                pos,
                ours[pos],
                theirs[pos]
            );
        }
    }
}

#[test]
fn malformed_samples_do_not_panic() {
    let Some(dir) = samples_dir() else { return };
    let files = gif_files(&dir.join("bad"));
    if files.is_empty() {
        return;
    }
    for path in files {
        // Any outcome is fine except a panic or a hang.
        let _ = decode_file(&path);
    }
}

/// End-to-end writer check: encode two Pal8 frames with the GIF
/// encoder, mux them with the GIF muxer, and verify system ffmpeg
/// decodes the result back to exactly the expected BGRA pixels.
#[test]
fn muxed_output_decodes_in_system_ffmpeg() {
    use oxmpeg_codec::encoder::EncoderBuilder;
    use oxmpeg_codec::registry::find_encoder;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::pixel_format::PixelFormat;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::demuxer::Stream;
    use oxmpeg_format::muxer::Muxer;
    use oxmpeg_format_gif::mux::GifMuxer;

    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }

    fn pal8_frame(indices: &[u8], palette: &[u32; 256], w: u32, h: u32) -> Frame {
        let mut f = Frame::new_video(w, h, PixelFormat::Pal8);
        let mut pal_bytes = Vec::with_capacity(1024);
        for v in palette {
            pal_bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let FrameData::Video(v) = &mut f.data {
            v.planes.push(FramePlane {
                buffer: Buffer::from_slice(indices),
                offset: 0,
                linesize: w as usize,
            });
            v.planes.push(FramePlane {
                buffer: Buffer::from_slice(&pal_bytes),
                offset: 0,
                linesize: 1024,
            });
        }
        f
    }

    let mut palette = [0u32; 256];
    palette[0] = 0xffff_0000; // red, opaque
    palette[1] = 0xff00_ff00; // green, opaque

    let factory = find_encoder(CodecId::Gif).expect("GIF encoder registered");
    let mut builder = EncoderBuilder::new(CodecId::Gif, MediaType::Video);
    builder.width = 2;
    builder.height = 2;
    builder.pixel_format = PixelFormat::Pal8;
    let mut encoder = factory.create(builder).expect("create GIF encoder");

    let inputs = [
        pal8_frame(&[0, 1, 1, 0], &palette, 2, 2),
        pal8_frame(&[1, 0, 0, 1], &palette, 2, 2),
    ];
    let mut packets = Vec::new();
    for frame in &inputs {
        encoder.send_frame(Some(frame)).unwrap();
        packets.push(encoder.receive_packet().unwrap());
    }
    encoder.send_frame(None).unwrap();

    let path = std::env::temp_dir().join(format!("oxmpeg_gif_mux_{}.gif", std::process::id()));
    let mut io = BufferedIo::new(Box::new(
        FileIo::create(path.to_str().unwrap()).expect("create temp gif"),
    ));
    let mut muxer = GifMuxer::new();
    let mut params = oxmpeg_codec::decoder::CodecParameters::new(CodecId::Gif, MediaType::Video);
    params.width = 2;
    params.height = 2;
    params.time_base = Rational::new(1, 100);
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .expect("mux header");
    for pkt in &packets {
        muxer.write_packet(&mut io, pkt).expect("mux packet");
    }
    muxer.write_trailer(&mut io).expect("mux trailer");
    drop(io);

    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args([
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgra",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "ffmpeg rejected the muxed GIF");

    let red = [0u8, 0, 255, 255];
    let green = [0u8, 255, 0, 255];
    let mut expected = Vec::new();
    for px in [red, green, green, red, green, red, red, green] {
        expected.extend_from_slice(&px);
    }
    assert_eq!(
        out.stdout, expected,
        "muxed GIF decodes to different pixels"
    );
}
