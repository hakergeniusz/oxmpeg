//! FATE-style integration tests for the AV1 decode pipeline via rav1d.
//!
//! Since oxmpeg doesn't have an IVF/OBU demuxer, these tests parse IVF
//! inline (trivial format) and feed packets directly to the decoder.
//! Decoded YUV frames are checksummed and compared against FFmpeg's
//! framecrc output for bitexact conformance.

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure the rav1d decoder is registered.
use oxmpeg_rav1d as _;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderBuilder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{ColorRange, ColorSpace, FrameFlags, PictureType};
use oxmpeg_core::frame_side_data::{FilmGrainParams, FrameSideDataType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

// ---------------------------------------------------------------------------
// Minimal IVF parser
// ---------------------------------------------------------------------------

#[allow(dead_code)] // parsed but not always used; kept for debugging
struct IvfHeader {
    width: u16,
    height: u16,
}

struct IvfFrame {
    timestamp: i64,
    data: Vec<u8>,
}

fn parse_ivf(data: &[u8]) -> Option<(IvfHeader, Vec<IvfFrame>)> {
    if data.len() < 32 {
        return None;
    }
    // Signature: "DKIF"
    if &data[0..4] != b"DKIF" {
        return None;
    }
    let header_len = u16::from_le_bytes([data[6], data[7]]) as usize;
    let width = u16::from_le_bytes([data[12], data[13]]);
    let height = u16::from_le_bytes([data[14], data[15]]);

    let header = IvfHeader { width, height };

    let mut frames = Vec::new();
    let mut pos = header_len.max(32);
    while pos + 12 <= data.len() {
        let frame_size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let timestamp = i64::from_le_bytes(data[pos + 4..pos + 12].try_into().ok()?);
        pos += 12;
        if pos + frame_size > data.len() {
            break;
        }
        frames.push(IvfFrame {
            timestamp,
            data: data[pos..pos + frame_size].to_vec(),
        });
        pos += frame_size;
    }

    Some((header, frames))
}

// ---------------------------------------------------------------------------
// Adler-32 matching FFmpeg's non-standard init (s1=0, s2=0)
// ---------------------------------------------------------------------------

fn adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

// ---------------------------------------------------------------------------
// Decode an IVF file through oxmpeg's rav1d adapter
// ---------------------------------------------------------------------------

/// Decoded frame info for comparison.
struct DecodedFrame {
    pts: i64,
    size: usize,
    crc: u32,
    color_range: ColorRange,
    color_space: ColorSpace,
    picture_type: PictureType,
    key: bool,
    film_grain: Option<FilmGrainParams>,
}

fn decode_ivf(path: &Path) -> Vec<DecodedFrame> {
    decode_ivf_with_options(path, &[])
}

fn decode_ivf_with_options(path: &Path, options: &[(&str, &str)]) -> Vec<DecodedFrame> {
    let file_data = std::fs::read(path).expect("failed to read IVF file");
    let (_header, frames) = parse_ivf(&file_data).expect("failed to parse IVF");

    let mut params = CodecParameters::new(CodecId::Av1, MediaType::Video);
    for (key, value) in options {
        params.options.set(*key, *value);
    }
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("failed to open AV1 decoder");

    let mut decoded = Vec::new();

    // Feed all packets
    for ivf_frame in &frames {
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&ivf_frame.data);
        pkt.pts = ivf_frame.timestamp;
        pkt.duration = 1;
        pkt.stream_index = 0;

        decoder.send_packet(Some(&pkt)).expect("send_packet failed");
        drain_decoder(&mut *decoder, &mut decoded);
    }

    // Drain remaining frames
    decoder.send_packet(None).expect("send_packet(None) failed");
    drain_decoder(&mut *decoder, &mut decoded);

    decoded
}

fn drain_decoder(decoder: &mut dyn Decoder, out: &mut Vec<DecodedFrame>) {
    while let Some(frame) = drain_one(decoder) {
        out.push(frame);
    }
}

fn drain_one(decoder: &mut dyn Decoder) -> Option<DecodedFrame> {
    match decoder.receive_frame() {
        Ok(frame) => {
            let video = frame.video()?;
            let width = video.width as usize;
            let height = video.height as usize;
            let chroma_width = width / 2;
            let chroma_height = height / 2;

            let mut raw = Vec::with_capacity(width * height * 3 / 2);

            // Y plane
            let y_plane = &video.planes[0];
            let y_data = y_plane.buffer.data();
            for row in 0..height {
                let start = y_plane.offset + row * y_plane.linesize;
                raw.extend_from_slice(&y_data[start..start + width]);
            }

            // U plane
            if video.planes.len() > 1 {
                let u_plane = &video.planes[1];
                let u_data = u_plane.buffer.data();
                for row in 0..chroma_height {
                    let start = u_plane.offset + row * u_plane.linesize;
                    raw.extend_from_slice(&u_data[start..start + chroma_width]);
                }
            }

            // V plane
            if video.planes.len() > 2 {
                let v_plane = &video.planes[2];
                let v_data = v_plane.buffer.data();
                for row in 0..chroma_height {
                    let start = v_plane.offset + row * v_plane.linesize;
                    raw.extend_from_slice(&v_data[start..start + chroma_width]);
                }
            }

            let crc = adler32(&raw);
            let film_grain = frame
                .get_side_data(FrameSideDataType::FilmGrainParams)
                .and_then(|sd| FilmGrainParams::from_bytes(&sd.data));
            Some(DecodedFrame {
                pts: frame.pts,
                size: raw.len(),
                crc,
                color_range: video.color_range,
                color_space: video.color_space,
                picture_type: video.picture_type,
                key: frame.flags.contains(FrameFlags::KEY),
                film_grain,
            })
        }
        Err(Error::Again) | Err(Error::Eof) => None,
        Err(e) => panic!("decode error: {e:?}"),
    }
}

// ---------------------------------------------------------------------------
// Run FFmpeg framecrc on an IVF file
// ---------------------------------------------------------------------------

fn run_ffmpeg_framecrc(path: &Path) -> Option<Vec<String>> {
    let output = Command::new("ffmpeg")
        .args([
            "-bitexact",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(
        stdout
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter(|l| !l.is_empty())
            .map(|l| l.to_string())
            .collect(),
    )
}

/// Parse a framecrc data line into (size, checksum).
fn parse_framecrc_line(line: &str) -> Option<(usize, String)> {
    let fields: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if fields.len() < 6 {
        return None;
    }
    let size: usize = fields[4].parse().ok()?;
    let crc = fields[5].to_string();
    Some((size, crc))
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

fn generate_test_ivf(path: &Path, width: u32, height: u32, frames: u32) -> bool {
    let result = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!(
                "testsrc=size={width}x{height}:rate=25:duration={}",
                frames as f64 / 25.0
            ),
            "-c:v",
            "libsvtav1",
            "-preset",
            "8",
            "-crf",
            "35",
            path.to_str().unwrap(),
        ])
        .output();

    match result {
        Ok(output) => output.status.success(),
        Err(_) => false,
    }
}

fn test_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-fate-av1");
    std::fs::create_dir_all(&dir).ok();
    dir
}

/// Encode `frames` frames of `testsrc` at `width`x`height` with FFmpeg's
/// libaom-av1 wrapper, passing `aom_params` through to `aom_codec_set_option`.
fn generate_aom_ivf(path: &Path, width: u32, height: u32, frames: u32, aom_params: &str) -> bool {
    let result = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!(
                "testsrc=size={width}x{height}:rate=25:duration={}",
                frames as f64 / 25.0
            ),
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
            "-crf",
            "30",
            "-aom-params",
            aom_params,
            "-f",
            "ivf",
            path.to_str().unwrap(),
        ])
        .output();

    matches!(result, Ok(output) if output.status.success())
}

/// Encode with the `aomenc` CLI. Needed for features the FFmpeg libaom
/// wrapper cannot set on every libaom build (superres options are not exposed
/// through `aom_codec_set_option` in libaom 3.15).
fn generate_aomenc_ivf(
    path: &Path,
    width: u32,
    height: u32,
    frames: u32,
    extra_args: &[&str],
) -> bool {
    let raw = path.with_extension("yuv");
    let raw_ok = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!(
                "testsrc=size={width}x{height}:rate=25:duration={}",
                frames as f64 / 25.0
            ),
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            raw.to_str().unwrap(),
        ])
        .output();
    if !matches!(raw_ok, Ok(output) if output.status.success()) {
        return false;
    }

    let result = Command::new("aomenc")
        .args([
            "--codec=av1",
            "--passes=1",
            "--cpu-used=8",
            "--end-usage=q",
            "--cq-level=30",
            "-w",
            &width.to_string(),
            "-h",
            &height.to_string(),
            "--fps=25/1",
            "--limit",
            &frames.to_string(),
        ])
        .args(extra_args)
        .args(["-o", path.to_str().unwrap(), raw.to_str().unwrap()])
        .output();

    matches!(result, Ok(output) if output.status.success())
}

/// Run FFmpeg framecrc with extra input/decoder options before `-i`.
fn run_ffmpeg_framecrc_with(path: &Path, extra: &[&str]) -> Option<Vec<String>> {
    let output = Command::new("ffmpeg")
        .args(["-bitexact"])
        .args(extra)
        .args(["-i", path.to_str().unwrap(), "-f", "framecrc", "-"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(
        stdout
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter(|l| !l.is_empty())
            .map(|l| l.to_string())
            .collect(),
    )
}

/// Compare decoded frames against FFmpeg framecrc lines; panics on mismatch.
fn assert_bitexact(decoded: &[DecodedFrame], ffmpeg_lines: &[String], label: &str) {
    assert_eq!(
        decoded.len(),
        ffmpeg_lines.len(),
        "{label}: frame count mismatch: oxmpeg={}, ffmpeg={}",
        decoded.len(),
        ffmpeg_lines.len()
    );
    for (i, (oxmpeg_frame, ffmpeg_line)) in decoded.iter().zip(ffmpeg_lines.iter()).enumerate() {
        let Some((ff_size, ff_crc)) = parse_framecrc_line(ffmpeg_line) else {
            panic!("{label}: failed to parse ffmpeg framecrc line {i}: {ffmpeg_line}");
        };
        let oxmpeg_crc = format!("0x{:08x}", oxmpeg_frame.crc);
        assert_eq!(
            (oxmpeg_frame.size, oxmpeg_crc.as_str()),
            (ff_size, ff_crc.as_str()),
            "{label}: frame {i} differs from FFmpeg"
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Smoke test: create decoder, verify it can be opened for AV1.
#[test]
fn av1_decoder_opens() {
    let params = CodecParameters::new(CodecId::Av1, MediaType::Video);
    let decoder = DecoderBuilder::new(params).open();
    assert!(
        decoder.is_ok(),
        "failed to open AV1 decoder: {:?}",
        decoder.err()
    );
    assert_eq!(decoder.unwrap().descriptor().name, "av1_rav1d");
}

/// Decode a small AV1 IVF file and verify we get the expected number of frames.
#[test]
fn av1_decode_frame_count() {
    let ivf_path = test_dir().join("test_framecount.ivf");

    if !generate_test_ivf(&ivf_path, 176, 144, 5) {
        eprintln!("SKIP: ffmpeg with libsvtav1 not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(
        !decoded.is_empty(),
        "decoder produced no frames from 5-frame IVF"
    );
    assert_eq!(
        decoded.len(),
        5,
        "expected 5 decoded frames, got {}",
        decoded.len()
    );

    // Verify frame dimensions via size: YUV420p 176x144 = 176*144*3/2 = 38016
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(
            frame.size, 38016,
            "frame {i} has unexpected size {} (expected 38016 for 176x144 YUV420p)",
            frame.size
        );
    }
}

/// Bitexact test: decode AV1 IVF and compare YUV checksums against FFmpeg.
#[test]
fn av1_bitexact_vs_ffmpeg() {
    let ivf_path = test_dir().join("test_bitexact.ivf");

    if !generate_test_ivf(&ivf_path, 176, 144, 10) {
        eprintln!("SKIP: ffmpeg with libsvtav1 not available");
        return;
    }

    // Decode with oxmpeg/rav1d
    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "decoder produced no frames");

    // Get FFmpeg reference
    let Some(ffmpeg_lines) = run_ffmpeg_framecrc(&ivf_path) else {
        eprintln!("SKIP: ffmpeg not available for cross-validation");
        return;
    };

    assert_eq!(
        decoded.len(),
        ffmpeg_lines.len(),
        "frame count mismatch: oxmpeg={}, ffmpeg={}",
        decoded.len(),
        ffmpeg_lines.len()
    );

    let mut mismatches = 0;
    for (i, (oxmpeg_frame, ffmpeg_line)) in decoded.iter().zip(ffmpeg_lines.iter()).enumerate() {
        let Some((ff_size, ff_crc)) = parse_framecrc_line(ffmpeg_line) else {
            panic!("failed to parse ffmpeg framecrc line {i}: {ffmpeg_line}");
        };

        let oxmpeg_crc = format!("0x{:08x}", oxmpeg_frame.crc);

        if oxmpeg_frame.size != ff_size || oxmpeg_crc != ff_crc {
            eprintln!(
                "DIFF frame {i}: oxmpeg(size={}, crc={oxmpeg_crc}) vs ffmpeg(size={ff_size}, crc={ff_crc})",
                oxmpeg_frame.size,
            );
            mismatches += 1;
        }
    }

    if mismatches == 0 {
        eprintln!(
            "PASS: AV1 BITEXACT — {}/{} frames match FFmpeg",
            decoded.len(),
            decoded.len()
        );
    } else {
        // AV1 is an integer-only spec, so bitexact SHOULD be achievable.
        // If mismatches occur, it could be film grain or a rav1d/dav1d difference.
        panic!(
            "AV1 NOT BITEXACT: {mismatches}/{} frames differ from FFmpeg",
            decoded.len()
        );
    }
}

/// Decode a 10-frame sequence and verify PTS values are monotonically increasing.
#[test]
fn av1_pts_ordering() {
    let ivf_path = test_dir().join("test_pts.ivf");

    if !generate_test_ivf(&ivf_path, 176, 144, 10) {
        eprintln!("SKIP: ffmpeg with libsvtav1 not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "no frames decoded");

    // PTS should be non-decreasing (may have reordering for B-frames,
    // but testsrc at low frame count typically produces I+P only)
    for window in decoded.windows(2) {
        assert!(
            window[1].pts >= window[0].pts,
            "PTS went backwards: {} -> {}",
            window[0].pts,
            window[1].pts
        );
    }
}

/// Color metadata from the AV1 sequence header must reach the `Frame`,
/// matching FFmpeg's av1dec `set_context_with_sequence`.
#[test]
fn av1_color_metadata() {
    let ivf_path = test_dir().join("test_color_metadata.ivf");

    let result = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=176x144:rate=25:duration=0.2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libsvtav1",
            "-preset",
            "8",
            "-crf",
            "35",
            "-color_range",
            "pc",
            "-colorspace",
            "bt470bg",
            "-color_primaries",
            "bt470bg",
            "-color_trc",
            "smpte170m",
            ivf_path.to_str().unwrap(),
        ])
        .output();

    if !matches!(result, Ok(output) if output.status.success()) {
        eprintln!("SKIP: ffmpeg with libsvtav1 not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "decoder produced no frames");
    assert_eq!(decoded[0].color_range, ColorRange::Jpeg);
    assert_eq!(decoded[0].color_space, ColorSpace::Bt470bg);
    assert!(
        decoded[0].key,
        "first frame of a KEY frame stream must be flagged KEY"
    );
    assert_eq!(decoded[0].picture_type, PictureType::I);
}

/// Super-resolution: rav1d upscales the narrower coded frame before handing
/// it to the adapter, so the adapter must see the upscaled width.
#[test]
fn av1_superres_upscaled_output() {
    let ivf_path = test_dir().join("test_superres.ivf");

    if !generate_aomenc_ivf(
        &ivf_path,
        176,
        144,
        5,
        &["--superres-mode=1", "--superres-denominator=12"],
    ) {
        eprintln!("SKIP: aomenc not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "decoder produced no frames");

    // 176x144 YUV420p = 38016 bytes. With denominator 12 the coded width is
    // 117, so a decoder that skipped superres would emit 117*144*3/2 = 25272.
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(
            frame.size, 38016,
            "frame {i}: superres was not upscaled (size {})",
            frame.size
        );
    }

    if let Some(lines) = run_ffmpeg_framecrc_with(&ivf_path, &["-c:v", "libdav1d"]) {
        assert_bitexact(&decoded, &lines, "superres");
    } else {
        eprintln!("SKIP: ffmpeg with libdav1d not available for cross-validation");
    }
}

/// Film grain: the adapter enables `apply_grain`, so decoded output must match
/// dav1d's grain-applied output, and differ from the grain-exported reference.
#[test]
fn av1_film_grain_applied() {
    let ivf_path = test_dir().join("test_grain.ivf");

    if !generate_aom_ivf(&ivf_path, 176, 144, 5, "film-grain-test=1") {
        eprintln!("SKIP: ffmpeg with libaom-av1 not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "decoder produced no frames");

    let Some(with_grain) = run_ffmpeg_framecrc_with(&ivf_path, &["-c:v", "libdav1d"]) else {
        eprintln!("SKIP: ffmpeg with libdav1d not available for cross-validation");
        return;
    };
    assert_bitexact(&decoded, &with_grain, "grain applied");

    // Exporting grain as side data disables its application in libdav1d.
    // The reference must then differ, proving the sample carries grain and
    // the match above is against the grain-applied output.
    if let Some(no_grain) = run_ffmpeg_framecrc_with(
        &ivf_path,
        &["-c:v", "libdav1d", "-export_side_data", "film_grain"],
    ) {
        assert_ne!(
            with_grain, no_grain,
            "film grain did not change the reference output"
        );
    }
}

/// Film grain side data: with `apply_grain=0` the adapter must attach the
/// parsed AV1 grain parameters and emit un-grained pixels, while the default
/// (`apply_grain=1`) output stays bit-identical to the explicit setting.
#[test]
fn av1_film_grain_side_data_when_not_applied() {
    let ivf_path = test_dir().join("test_grain_side_data.ivf");

    if !generate_aom_ivf(&ivf_path, 176, 144, 5, "film-grain-test=1") {
        eprintln!("SKIP: ffmpeg with libaom-av1 not available");
        return;
    }

    let applied = decode_ivf(&ivf_path);
    let applied_explicit = decode_ivf_with_options(&ivf_path, &[("apply_grain", "1")]);
    let exported = decode_ivf_with_options(&ivf_path, &[("apply_grain", "0")]);

    assert!(!applied.is_empty(), "decoder produced no frames");

    // The default must be exactly the old behaviour: grain applied, no side
    // data, and the same checksums as an explicit apply_grain=1.
    assert_eq!(applied.len(), applied_explicit.len());
    for (i, (default, explicit)) in applied.iter().zip(&applied_explicit).enumerate() {
        assert_eq!(default.size, explicit.size, "frame {i}: size changed");
        assert_eq!(
            default.crc, explicit.crc,
            "frame {i}: default output changed"
        );
        assert!(
            default.film_grain.is_none(),
            "frame {i}: grain side data attached while grain was applied"
        );
    }

    assert_eq!(applied.len(), exported.len(), "frame count changed");
    let mut with_side_data = 0;
    let mut differing = 0;
    for (i, (grain, plain)) in applied.iter().zip(&exported).enumerate() {
        match &plain.film_grain {
            Some(fg) => {
                with_side_data += 1;
                assert_eq!(fg.width, 176, "frame {i}: wrong side-data width");
                assert_eq!(fg.height, 144, "frame {i}: wrong side-data height");
                assert_eq!(fg.subsampling_x, 1, "frame {i}: wrong subsampling_x");
                assert_eq!(fg.subsampling_y, 1, "frame {i}: wrong subsampling_y");
                assert!(
                    fg.aom.scaling_shift >= 8,
                    "frame {i}: scaling_shift {} out of AV1 range",
                    fg.aom.scaling_shift
                );
                if grain.crc != plain.crc {
                    differing += 1;
                }
            }
            None => assert_eq!(
                grain.crc, plain.crc,
                "frame {i}: pixels differ but no grain side data was attached"
            ),
        }
    }
    assert!(with_side_data > 0, "no frame carried film grain side data");
    assert!(
        differing > 0,
        "un-grained output is identical to the grain-applied output"
    );

    // Cross-check the un-grained pixels against FFmpeg's libdav1d with grain
    // exported instead of applied.
    if let Some(no_grain) = run_ffmpeg_framecrc_with(
        &ivf_path,
        &["-c:v", "libdav1d", "-export_side_data", "film_grain"],
    ) {
        assert_bitexact(&exported, &no_grain, "grain exported");
    } else {
        eprintln!("SKIP: ffmpeg with libdav1d not available for cross-validation");
    }
}

/// Exporting grain must not change the frame geometry: super-resolution is
/// still applied by rav1d before the picture is handed over.
#[test]
fn av1_superres_with_grain_export_keeps_upscaled_size() {
    let ivf_path = test_dir().join("test_superres_grain_export.ivf");

    if !generate_aomenc_ivf(
        &ivf_path,
        176,
        144,
        5,
        &[
            "--superres-mode=1",
            "--superres-denominator=12",
            "--film-grain-test=1",
        ],
    ) {
        eprintln!("SKIP: aomenc not available");
        return;
    }

    let exported = decode_ivf_with_options(&ivf_path, &[("apply_grain", "0")]);
    assert!(!exported.is_empty(), "decoder produced no frames");
    for (i, frame) in exported.iter().enumerate() {
        assert_eq!(
            frame.size, 38016,
            "frame {i}: superres was not upscaled when grain was exported"
        );
    }
}

/// Ordering: decode -> superres upscale -> film grain, matching FFmpeg's
/// pipeline. The combined sample must still be bitexact against dav1d.
#[test]
fn av1_superres_then_film_grain_bitexact() {
    let ivf_path = test_dir().join("test_superres_grain.ivf");

    if !generate_aomenc_ivf(
        &ivf_path,
        176,
        144,
        5,
        &[
            "--superres-mode=1",
            "--superres-denominator=12",
            "--film-grain-test=1",
        ],
    ) {
        eprintln!("SKIP: aomenc not available");
        return;
    }

    let decoded = decode_ivf(&ivf_path);
    assert!(!decoded.is_empty(), "decoder produced no frames");
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(
            frame.size, 38016,
            "frame {i}: superres was not upscaled (size {})",
            frame.size
        );
    }

    if let Some(lines) = run_ffmpeg_framecrc_with(&ivf_path, &["-c:v", "libdav1d"]) {
        assert_bitexact(&decoded, &lines, "superres+grain");
    } else {
        eprintln!("SKIP: ffmpeg with libdav1d not available for cross-validation");
    }
}
