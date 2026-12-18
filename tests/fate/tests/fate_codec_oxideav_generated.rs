//! FATE-style gates for the oxideav-backed codecs, using small samples
//! generated locally by the system `ffmpeg`.
//!
//! The network-only FATE suite has no vectors for these codecs, so these
//! tests generate a deterministic sample, decode it through the Oxmpeg
//! pipeline and compare the result with ffmpeg's own decode of the same file.
//!
//! * Samples are generated into `OXMPEG_FATE_GEN_DIR` when set (agent scratch
//!   runs), otherwise a shared subdirectory of `TMPDIR`.
//! * Every test skips (prints `SKIP:`) when ffmpeg or the required encoder is
//!   unavailable, so CI without ffmpeg stays green.
//! * Lossless codecs (FFV1) must match ffmpeg bit for bit. Lossy codecs are
//!   compared with a documented PSNR floor; the measured value is printed.

use std::path::{Path, PathBuf};
use std::process::Command;

// Force registration of every codec/format used below.
use oxmpeg_ac3_oxideav as _;
use oxmpeg_codec_aac as _;
use oxmpeg_ffv1_oxideav as _;
use oxmpeg_format_adts as _;
use oxmpeg_format_avi_demux as _;
use oxmpeg_mpeg4_oxideav as _;
use oxmpeg_prores_oxideav as _;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderBuilder};
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{AudioFrameData, Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::context::InputContext;

// ---------------------------------------------------------------------------
// Sample generation
// ---------------------------------------------------------------------------

/// Directory for the generated samples: `OXMPEG_FATE_GEN_DIR` if set,
/// otherwise a shared subdirectory of `TMPDIR`.
fn sample_dir() -> PathBuf {
    let base = std::env::var_os("OXMPEG_FATE_GEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("oxmpeg-oxideav-generated");
    std::fs::create_dir_all(&dir).expect("create sample directory");
    dir
}

/// Run ffmpeg with `args` and write the output to `name`.
///
/// Returns the output path, or None when ffmpeg is missing or the encoder
/// fails, which makes the calling test skip instead of fail.
fn ffmpeg_generate(name: &str, args: &[&str]) -> Option<PathBuf> {
    let dir = sample_dir();
    let output = dir.join(name);
    // Write under a per-process name first so concurrent test binaries never
    // observe a half-written sample.
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(args)
        .arg(&tmp)
        .status();
    match status {
        Ok(status) if status.success() => {
            std::fs::rename(&tmp, &output).ok()?;
            Some(output)
        }
        _ => {
            let _ = std::fs::remove_file(&tmp);
            None
        }
    }
}

/// Skip the current test when `generated` is None.
macro_rules! skip_unless_generated {
    ($generated:expr, $what:expr) => {
        match $generated {
            Some(path) => path,
            None => {
                eprintln!("SKIP: ffmpeg could not generate {}", $what);
                return;
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Decoding with Oxmpeg
// ---------------------------------------------------------------------------

/// Decode the first stream of `media` type in `path` with an Oxmpeg decoder.
///
/// `decoder_name` forces a named implementation (e.g. the native `aac`
/// decoder); otherwise the highest-priority decoder for the stream is used.
/// `patch` may complete codec parameters the container does not carry.
fn decode_with_oxmpeg(
    path: &Path,
    media: MediaType,
    decoder_name: Option<&str>,
    mut patch: impl FnMut(&mut CodecParameters),
) -> Result<Vec<Frame>, String> {
    let path_str = path.to_str().unwrap_or("");
    let mut ctx = InputContext::open(path_str).map_err(|e| format!("open {path_str}: {e}"))?;
    let stream = ctx
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == media)
        .ok_or_else(|| format!("no {media} stream in {path_str}"))?;
    let mut params = stream.codec_params.clone();
    let stream_index = stream.index;
    patch(&mut params);

    let mut decoder: Box<dyn Decoder> = match decoder_name {
        Some(name) => oxmpeg_codec::registry::find_decoder_by_name(name)
            .ok_or_else(|| format!("decoder {name} is not registered"))?
            .create(params)
            .map_err(|e| format!("create decoder {name}: {e}"))?,
        None => DecoderBuilder::new(params)
            .open()
            .map_err(|e| format!("open decoder: {e}"))?,
    };

    let mut frames = Vec::new();
    let drain = |decoder: &mut Box<dyn Decoder>, frames: &mut Vec<Frame>| loop {
        match decoder.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };

    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                if packet.stream_index != stream_index {
                    continue;
                }
                decoder
                    .send_packet(Some(&packet))
                    .map_err(|e| format!("send_packet: {e}"))?;
                drain(&mut decoder, &mut frames);
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(format!("read_packet: {e}")),
        }
    }
    let _ = decoder.send_packet(None);
    drain(&mut decoder, &mut frames);
    Ok(frames)
}

// ---------------------------------------------------------------------------
// Decoding with ffmpeg
// ---------------------------------------------------------------------------

/// Decode with ffmpeg and return raw video bytes for `pix_fmt`.
fn ffmpeg_raw_video(path: &Path, pix_fmt: &str) -> Option<Vec<u8>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

/// Decode with ffmpeg and return interleaved f32 PCM.
fn ffmpeg_pcm_f32(path: &Path) -> Option<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Frame extraction
// ---------------------------------------------------------------------------

/// Plane geometry (chroma subsampling and bytes per sample) for the formats
/// the generated samples decode to, derived from the FFmpeg-style name.
fn plane_geometry(format: PixelFormat) -> (u32, u32, usize) {
    let name = format.name();
    let (log2_chroma_w, log2_chroma_h) = if name.contains("420p") {
        (1, 1)
    } else if name.contains("422p") {
        (1, 0)
    } else if name.contains("444p") || name.contains("gbr") {
        (0, 0)
    } else {
        panic!("plane geometry for {name} is not implemented by this test helper");
    };
    let bytes_per_sample = if name.contains("10le")
        || name.contains("12le")
        || name.contains("16le")
        || name.contains("9le")
    {
        2
    } else {
        1
    };
    (log2_chroma_w, log2_chroma_h, bytes_per_sample)
}

/// Copy one plane row by row into a tightly packed buffer.
fn pack_plane(plane: &FramePlane, width: usize, height: usize, bps: usize) -> Vec<u8> {
    let row_bytes = width * bps;
    let mut packed = Vec::with_capacity(row_bytes * height);
    let data = plane.buffer.data();
    for row in 0..height {
        let start = plane.offset + row * plane.linesize;
        packed.extend_from_slice(&data[start..start + row_bytes]);
    }
    packed
}

/// Tightly packed Y, U and V planes of a decoded video frame.
struct PackedVideo {
    format: PixelFormat,
    bytes_per_sample: usize,
    planes: Vec<Vec<u8>>,
}

fn pack_video(frame: &Frame) -> PackedVideo {
    let video = frame.video().expect("expected a video frame");
    let (log2_chroma_w, log2_chroma_h, bps) = plane_geometry(video.format);
    let width = video.width as usize;
    let height = video.height as usize;
    let chroma_width = width.div_ceil(1 << log2_chroma_w);
    let chroma_height = height.div_ceil(1 << log2_chroma_h);
    let planes = vec![
        pack_plane(&video.planes[0], width, height, bps),
        pack_plane(&video.planes[1], chroma_width, chroma_height, bps),
        pack_plane(&video.planes[2], chroma_width, chroma_height, bps),
    ];
    PackedVideo {
        format: video.format,
        bytes_per_sample: bps,
        planes,
    }
}

/// Peak sample value for the PSNR reference, from the format name.
fn sample_peak(format: PixelFormat) -> f64 {
    let name = format.name();
    if name.contains("10le") || name.contains("10be") {
        1023.0
    } else if name.contains("12le") || name.contains("12be") {
        4095.0
    } else if name.contains("9le") || name.contains("9be") {
        511.0
    } else {
        255.0
    }
}

/// Per-plane (max absolute difference, PSNR in dB) against raw reference bytes.
fn plane_stats(actual: &[u8], reference: &[u8], bps: usize, peak: f64) -> (u32, f64) {
    assert_eq!(actual.len(), reference.len(), "plane size mismatch");
    let samples = |bytes: &[u8]| -> Vec<u32> {
        if bps == 2 {
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .collect()
        } else {
            bytes.iter().map(|&b| b as u32).collect()
        }
    };
    let a = samples(actual);
    let r = samples(reference);
    let mut max_diff = 0u32;
    let mut squared_error = 0f64;
    for (&x, &y) in a.iter().zip(&r) {
        let diff = x.abs_diff(y);
        max_diff = max_diff.max(diff);
        squared_error += f64::from(diff) * f64::from(diff);
    }
    let mse = squared_error / a.len().max(1) as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        20.0 * peak.log10() - 10.0 * mse.log10()
    };
    (max_diff, psnr)
}

/// Split ffmpeg rawvideo bytes into planes matching `video`.
fn split_reference<'a>(reference: &'a [u8], video: &PackedVideo) -> Vec<&'a [u8]> {
    let mut rest = reference;
    let mut planes = Vec::new();
    for plane in &video.planes {
        let (head, tail) = rest.split_at(plane.len());
        planes.push(head);
        rest = tail;
    }
    assert!(rest.is_empty(), "ffmpeg produced trailing bytes");
    planes
}

/// Read one sample as f32, normalizing integer formats like ffmpeg's
/// `pcm_f32le` conversion.
fn audio_sample(plane: &FramePlane, index: usize, format: SampleFormat) -> f32 {
    let offset = plane.offset + index * format.bytes_per_sample();
    let data = plane.buffer.data();
    match format.packed() {
        SampleFormat::Flt => f32::from_ne_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]),
        SampleFormat::S16 => i16::from_ne_bytes([data[offset], data[offset + 1]]) as f32 / 32768.0,
        SampleFormat::S32 => {
            i32::from_ne_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]) as f32
                / 2147483648.0
        }
        other => panic!("audio sample format {other} is not handled by this helper"),
    }
}

/// Extract interleaved f32 samples from a decoded audio frame.
fn audio_f32(frame: &Frame) -> Vec<f32> {
    let audio: &AudioFrameData = frame.audio().expect("expected an audio frame");
    let channels = audio.channel_layout.nb_channels.max(1) as usize;
    let samples = audio.nb_samples as usize;
    let mut out = vec![0.0f32; samples * channels];
    if audio.format.is_planar() {
        for channel in 0..channels {
            for i in 0..samples {
                out[i * channels + channel] = audio_sample(&audio.planes[channel], i, audio.format);
            }
        }
    } else {
        for i in 0..samples * channels {
            out[i] = audio_sample(&audio.planes[0], i, audio.format);
        }
    }
    out
}

/// Compare two interleaved PCM buffers, returning (max absolute difference,
/// SNR in dB).
fn pcm_stats(actual: &[f32], reference: &[f32]) -> (f32, f64) {
    assert_eq!(actual.len(), reference.len(), "PCM length mismatch");
    let mut max_diff = 0f32;
    let mut signal = 0f64;
    let mut noise = 0f64;
    for (&a, &r) in actual.iter().zip(reference) {
        let diff = (a - r).abs();
        max_diff = max_diff.max(diff);
        signal += f64::from(r) * f64::from(r);
        noise += f64::from(diff) * f64::from(diff);
    }
    let snr = if noise == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (signal / noise).log10()
    };
    (max_diff, snr)
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

/// AC-3 (oxideav adapter) against ffmpeg's AC-3 decode.
///
/// AC-3 uses a float MDCT, so the two implementations cannot be bit-exact;
/// the gate requires a high SNR instead (measured value is printed).
#[test]
fn gate_ac3_generated() {
    let path = skip_unless_generated!(
        ffmpeg_generate(
            "ac3.avi",
            &[
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:a",
                "ac3",
                "-b:a",
                "96k",
                "-flags",
                "+bitexact",
                "-f",
                "avi",
            ],
        ),
        "an AC-3 sample"
    );
    let frames =
        decode_with_oxmpeg(&path, MediaType::Audio, None, |_| {}).expect("decode AC-3 with oxmpeg");
    assert!(!frames.is_empty(), "AC-3 decoded no frames");
    let actual: Vec<f32> = frames.iter().flat_map(audio_f32).collect();
    let reference = ffmpeg_pcm_f32(&path).expect("ffmpeg could not decode the AC-3 sample");
    let (max_diff, snr) = pcm_stats(&actual, &reference);
    eprintln!(
        "AC-3: samples={} max_diff={max_diff} snr={snr:.2} dB",
        actual.len()
    );
    assert!(
        snr >= 60.0,
        "AC-3 decode SNR {snr:.2} dB is below the 60 dB gate (max_diff {max_diff})"
    );
}

/// Native AAC decoder against ffmpeg's AAC decode.
///
/// ADTS is used instead of MP4 because MP4 carries the encoder delay and the
/// native decoder does not trim priming samples yet; ADTS has no such
/// metadata, so both decoders emit the same number of samples.
#[test]
fn gate_aac_native_generated() {
    let path = skip_unless_generated!(
        ffmpeg_generate(
            "aac.aac",
            &[
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-flags",
                "+bitexact",
                "-f",
                "adts",
            ],
        ),
        "an AAC sample"
    );
    let frames = decode_with_oxmpeg(&path, MediaType::Audio, Some("aac"), |_| {})
        .expect("decode AAC with the native decoder");
    assert!(!frames.is_empty(), "AAC decoded no frames");
    let actual: Vec<f32> = frames.iter().flat_map(audio_f32).collect();
    let reference = ffmpeg_pcm_f32(&path).expect("ffmpeg could not decode the AAC sample");
    let (max_diff, snr) = pcm_stats(&actual, &reference);
    eprintln!(
        "AAC (native): samples={} max_diff={max_diff} snr={snr:.2} dB",
        actual.len()
    );
    assert!(
        snr >= 80.0,
        "AAC decode SNR {snr:.2} dB is below the 80 dB gate (max_diff {max_diff})"
    );
}

/// MPEG-4 Part 2 (oxideav adapter) against ffmpeg's MPEG-4 decode.
#[test]
fn gate_mpeg4_generated() {
    let path = skip_unless_generated!(
        ffmpeg_generate(
            "mpeg4.avi",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x240:r=25:d=0.4",
                "-c:v",
                "mpeg4",
                "-q:v",
                "3",
                "-flags",
                "+bitexact",
                "-f",
                "avi",
            ],
        ),
        "an MPEG-4 Part 2 sample"
    );
    let frames = decode_with_oxmpeg(&path, MediaType::Video, None, |_| {})
        .expect("decode MPEG-4 with oxmpeg");
    assert!(!frames.is_empty(), "MPEG-4 decoded no frames");
    let packed: Vec<PackedVideo> = frames.iter().map(pack_video).collect();
    let pix_fmt = packed[0].format.name().to_string();
    let reference = ffmpeg_raw_video(&path, &pix_fmt).expect("ffmpeg could not decode MPEG-4");
    let frame_size: usize = packed[0].planes.iter().map(Vec::len).sum();
    assert_eq!(
        reference.len(),
        frame_size * packed.len(),
        "frame count mismatch"
    );
    let peak = sample_peak(packed[0].format);
    let mut worst_psnr = f64::INFINITY;
    let mut worst_max_diff = 0u32;
    for (i, video) in packed.iter().enumerate() {
        let reference_frame = &reference[i * frame_size..(i + 1) * frame_size];
        for (plane, reference_plane) in video
            .planes
            .iter()
            .zip(split_reference(reference_frame, video))
        {
            let (max_diff, psnr) =
                plane_stats(plane, reference_plane, video.bytes_per_sample, peak);
            worst_psnr = worst_psnr.min(psnr);
            worst_max_diff = worst_max_diff.max(max_diff);
        }
    }
    eprintln!(
        "MPEG-4: frames={} pix_fmt={pix_fmt} worst_plane_psnr={worst_psnr:.2} dB worst_max_diff={worst_max_diff}",
        packed.len()
    );
    assert_eq!(
        worst_max_diff, 0,
        "MPEG-4 worst plane max sample delta {worst_max_diff} (expected bit-exact against ffmpeg)"
    );
}

/// FFV1 (oxideav adapter) against ffmpeg's FFV1 decode.
///
/// FFV1 is lossless, so the decoded planes must be bit-exact.
#[test]
fn gate_ffv1_generated() {
    let path = skip_unless_generated!(
        ffmpeg_generate(
            "ffv1.avi",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x240:r=25:d=0.4",
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-flags",
                "+bitexact",
                "-f",
                "avi",
            ],
        ),
        "an FFV1 sample"
    );
    let frames =
        decode_with_oxmpeg(&path, MediaType::Video, None, |_| {}).expect("decode FFV1 with oxmpeg");
    assert!(!frames.is_empty(), "FFV1 decoded no frames");
    let packed: Vec<PackedVideo> = frames.iter().map(pack_video).collect();
    let pix_fmt = packed[0].format.name().to_string();
    let reference = ffmpeg_raw_video(&path, &pix_fmt).expect("ffmpeg could not decode FFV1");
    let frame_size: usize = packed[0].planes.iter().map(Vec::len).sum();
    assert_eq!(
        reference.len(),
        frame_size * packed.len(),
        "frame count mismatch"
    );
    for (i, video) in packed.iter().enumerate() {
        let reference_frame = &reference[i * frame_size..(i + 1) * frame_size];
        for (plane, reference_plane) in video
            .planes
            .iter()
            .zip(split_reference(reference_frame, video))
        {
            assert_eq!(plane, reference_plane, "FFV1 frame {i} is not lossless");
        }
    }
    eprintln!("FFV1: frames={} pix_fmt={pix_fmt} bit-exact", packed.len());
}

/// ProRes (oxideav adapter) against ffmpeg's ProRes decode.
#[test]
fn gate_prores_generated() {
    let path = skip_unless_generated!(
        ffmpeg_generate(
            "prores.avi",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x240:r=25:d=0.4",
                "-c:v",
                "prores",
                "-profile:v",
                "0",
                "-vtag",
                "apcn",
                "-flags",
                "+bitexact",
                "-f",
                "avi",
            ],
        ),
        "a ProRes sample"
    );
    let frames = decode_with_oxmpeg(&path, MediaType::Video, None, |params| {
        // The AVI demuxer does not carry a pixel format and the ProRes
        // adapter falls back to the codec parameters, so supply the format
        // the generated profile (ProRes 422 Proxy) always decodes to.
        if params.pixel_format == PixelFormat::None {
            params.pixel_format = PixelFormat::Yuv422p10le;
        }
    })
    .expect("decode ProRes with oxmpeg");
    assert!(!frames.is_empty(), "ProRes decoded no frames");
    let packed: Vec<PackedVideo> = frames.iter().map(pack_video).collect();
    let pix_fmt = packed[0].format.name().to_string();
    let reference = ffmpeg_raw_video(&path, &pix_fmt).expect("ffmpeg could not decode ProRes");
    let frame_size: usize = packed[0].planes.iter().map(Vec::len).sum();
    assert_eq!(
        reference.len(),
        frame_size * packed.len(),
        "frame count mismatch"
    );
    let peak = sample_peak(packed[0].format);
    let mut worst_psnr = f64::INFINITY;
    for (i, video) in packed.iter().enumerate() {
        let reference_frame = &reference[i * frame_size..(i + 1) * frame_size];
        for (plane, reference_plane) in video
            .planes
            .iter()
            .zip(split_reference(reference_frame, video))
        {
            let (_, psnr) = plane_stats(plane, reference_plane, video.bytes_per_sample, peak);
            worst_psnr = worst_psnr.min(psnr);
        }
    }
    eprintln!(
        "ProRes: frames={} pix_fmt={pix_fmt} worst_plane_psnr={worst_psnr:.2} dB",
        packed.len()
    );
    assert!(
        worst_psnr >= 60.0,
        "ProRes worst plane PSNR {worst_psnr:.2} dB is below the 60 dB gate"
    );
}
