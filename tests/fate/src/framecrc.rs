//! framecrc output generator for oxmpeg.
//!
//! Produces output in FFmpeg's framecrc format. Operates in two modes:
//!
//! 1. **Packet passthrough** (audio/PCM): checksums raw packet data directly,
//!    matching FFmpeg's `-c copy` framecrc output.
//! 2. **Decode mode** (video): decodes packets through the codec, then checksums
//!    the decoded YUV frame data, matching FFmpeg's framecrc decode output.

use std::env;
use std::io::{self, Write};

// Ensure codec/format registrations are linked.
use oxmpeg_aac_oxideav as _;
use oxmpeg_ac3_oxideav as _;
use oxmpeg_ass_oxideav as _;
use oxmpeg_bsf_aac_adtstoasc as _;
use oxmpeg_bsf_h264_mp4toannexb as _;
use oxmpeg_bsf_hevc_mp4toannexb as _;
use oxmpeg_codec_flac_native as _;
use oxmpeg_codec_h264 as _;
use oxmpeg_codec_hevc as _;
use oxmpeg_codec_hevc_cabac as _;
use oxmpeg_codec_hevc_dsp as _;
use oxmpeg_codec_hevc_ps as _;
use oxmpeg_codec_hevc_refs as _;
use oxmpeg_codec_mjpeg as _;
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_codec_mpegvideo as _;
use oxmpeg_codec_pcm as _;
use oxmpeg_codec_png as _;
use oxmpeg_codec_vp8 as _;
use oxmpeg_codec_vp9 as _;
use oxmpeg_codec_webp as _;
use oxmpeg_ffv1_oxideav as _;
use oxmpeg_filter_copy as _;
use oxmpeg_filter_crop as _;
use oxmpeg_filter_format as _;
use oxmpeg_filter_fps as _;
use oxmpeg_filter_graph as _;
use oxmpeg_filter_hflip as _;
use oxmpeg_filter_pad as _;
use oxmpeg_filter_scale as _;
use oxmpeg_filter_transpose as _;
use oxmpeg_filter_vflip as _;
use oxmpeg_format_aiff as _;
use oxmpeg_format_avi_demux as _;
use oxmpeg_format_flv_demux as _;
use oxmpeg_format_flv_mux as _;
use oxmpeg_format_h264 as _;
use oxmpeg_format_hevc as _;
use oxmpeg_format_ivf as _;
use oxmpeg_format_ivf_mux as _;
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mjpeg_demux as _;
use oxmpeg_format_mp3_demux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_mpegts_mux as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_png as _;
use oxmpeg_format_wav as _;
use oxmpeg_format_webm as _;
use oxmpeg_format_webp as _;
use oxmpeg_h265_oxideav as _;
use oxmpeg_mpeg4_oxideav as _;
use oxmpeg_prores_oxideav as _;
use oxmpeg_rav1d as _;
use oxmpeg_rav1e as _;
use oxmpeg_sub_image_oxideav as _;
use oxmpeg_subtitle_oxideav as _;
use oxmpeg_symphonia as _;

use oxmpeg_codec::decoder::{Decoder, DecoderBuilder};
use oxmpeg_core::Frame;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FramePlane;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{PacketFlags, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::context::InputContext;

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(true)
        .with_writer(std::io::stderr)
        .init();
}

/// Adler-32 checksum matching FFmpeg's av_adler32_update(0, ...).
/// FFmpeg passes initial adler=0, giving s1=0, s2=0 (NOT the standard init of s1=1).
fn adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

/// Check if a stream requires decoding (as opposed to packet passthrough).
/// Video streams always require decoding for framecrc conformance output.
fn needs_decode(media_type: MediaType) -> bool {
    media_type == MediaType::Video
}

/// Plane geometry for the planar YUV formats we can dump as rawvideo.
///
/// log2_chroma_w/log2_chroma_h are FFmpeg's av_pix_fmt_desc_get() fields:
/// "Amount to shift the luma width right to find the chroma width." /
/// "Amount to shift the luma height right to find the chroma height."
#[derive(Clone, Copy)]
struct YuvGeometry {
    log2_chroma_w: u32,
    log2_chroma_h: u32,
    bytes_per_sample: usize,
    /// Number of planes rawvideo writes for this format: 1 for gray, 3 for YUV.
    planes: usize,
}

impl YuvGeometry {
    fn for_format(format: PixelFormat) -> Option<Self> {
        let (log2_chroma_w, log2_chroma_h, bytes_per_sample) = match format {
            PixelFormat::Yuv420p | PixelFormat::Yuvj420p => (1, 1, 1),
            PixelFormat::Yuv422p | PixelFormat::Yuvj422p => (1, 0, 1),
            // FFmpeg's AV_PIX_FMT_YUV440P: full-width, half-height chroma.
            PixelFormat::Yuv440p => (0, 1, 1),
            PixelFormat::Yuv444p | PixelFormat::Yuvj444p => (0, 0, 1),
            PixelFormat::Yuv410p => (2, 2, 1),
            PixelFormat::Yuv411p => (2, 0, 1),
            // FFmpeg rawvideo writes >8-bit planar samples in 16-bit containers.
            PixelFormat::Yuv420p10le | PixelFormat::Yuv420p10be => (1, 1, 2),
            // H.264 FRext High 4:2:2 / 4:4:4, 10-bit.
            PixelFormat::Yuv422p10le | PixelFormat::Yuv422p10be => (1, 0, 2),
            PixelFormat::Yuv444p10le | PixelFormat::Yuv444p10be => (0, 0, 2),
            PixelFormat::Yuv444p12le | PixelFormat::Yuv444p12be => (0, 0, 2),
            PixelFormat::Yuv420p16le | PixelFormat::Yuv420p16be => (1, 1, 2),
            // YUVA420P: like yuv420p plus a full-resolution alpha plane.
            PixelFormat::Yuva420p => (1, 1, 1),
            // Gray has no chroma planes; the plane count below marks it
            // single-plane so only Y is written.
            PixelFormat::Gray8 => (0, 0, 1),
            PixelFormat::Gray9le | PixelFormat::Gray10le | PixelFormat::Gray12le => (0, 0, 2),
            PixelFormat::Gray16le | PixelFormat::Gray16be => (0, 0, 2),
            // 9-bit planar 4:2:0/4:2:2/4:4:4 (HEVC), 16-bit containers.
            PixelFormat::Yuv420p9le => (1, 1, 2),
            PixelFormat::Yuv422p9le => (1, 0, 2),
            PixelFormat::Yuv444p9le => (0, 0, 2),
            // Packed RGBA-family formats (WebP lossless is ARGB): one
            // plane of 4 bytes per pixel, written verbatim by rawvideo.
            PixelFormat::Argb | PixelFormat::Rgba | PixelFormat::Abgr | PixelFormat::Bgra => {
                return Some(Self {
                    log2_chroma_w: 0,
                    log2_chroma_h: 0,
                    bytes_per_sample: 4,
                    planes: 1,
                });
            }
            // Newly added planar variants (e.g. yuv422p12le) are derived from
            // the FFmpeg-style format name below.
            _ => {
                let name = format.name();
                // FFmpeg-style names put the subsampling before `p`, e.g.
                // `yuv420p10le` and `yuv440p12le`.
                let (log2_chroma_w, log2_chroma_h) = if name.contains("420p") {
                    (1, 1)
                } else if name.contains("422p") {
                    (1, 0)
                } else if name.contains("440p") {
                    (0, 1)
                } else if name.contains("444p") {
                    (0, 0)
                } else if name.contains("410p") {
                    (2, 2)
                } else if name.contains("411p") {
                    (2, 0)
                } else {
                    return None;
                };
                // FFmpeg rawvideo packs 9-16 bit samples in 16-bit containers.
                let bytes_per_sample = if name
                    .split_once('p')
                    .is_some_and(|(_, rest)| rest.chars().any(|c| c.is_ascii_digit()))
                {
                    2
                } else {
                    1
                };
                return Some(Self {
                    log2_chroma_w,
                    log2_chroma_h,
                    bytes_per_sample,
                    planes: 3,
                });
            }
        };
        // Rawvideo writes a single plane for gray formats, three for YUV and
        // four for YUVA (the alpha plane is full resolution).
        let planes = if format.name().starts_with("gray") {
            1
        } else if format.name().starts_with("yuva") {
            4
        } else {
            3
        };
        Some(Self {
            log2_chroma_w,
            log2_chroma_h,
            bytes_per_sample,
            planes,
        })
    }
}

/// Copy one plane row-by-row into a tightly packed buffer, matching FFmpeg rawvideo.
/// Returns None if the frame buffer is too small (would otherwise read garbage).
fn pack_plane(
    plane: &FramePlane,
    width: usize,
    height: usize,
    bytes_per_sample: usize,
) -> Option<Vec<u8>> {
    let row_bytes = width.checked_mul(bytes_per_sample)?;
    let mut packed = Vec::with_capacity(row_bytes.checked_mul(height)?);
    let data = plane.buffer.data();
    for row in 0..height {
        let start = plane.offset.checked_add(row.checked_mul(plane.linesize)?)?;
        let end = start.checked_add(row_bytes)?;
        packed.extend_from_slice(data.get(start..end)?);
    }
    Some(packed)
}

fn pack_plane_or_exit(
    plane: &FramePlane,
    width: usize,
    height: usize,
    bytes_per_sample: usize,
    label: &str,
) -> Vec<u8> {
    pack_plane(plane, width, height, bytes_per_sample).unwrap_or_else(|| {
        eprintln!(
            "Error: {label} plane is too small for {width}x{height} at {bytes_per_sample} byte(s)/sample; refusing to write wrong YUV bytes"
        );
        std::process::exit(1);
    })
}

fn main() {
    init_tracing();

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: oxmpeg-framecrc <input-file>");
        std::process::exit(1);
    }

    // Optional: --seek <timestamp> to seek before demuxing (in stream time
    // base units, 90 kHz for MPEG-TS) and --raw-yuv <output.yuv> to dump raw
    // decoded frames.
    let mut seek_ts: Option<i64> = None;
    let mut raw_yuv_path: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--seek" => {
                seek_ts = args.get(i + 1).and_then(|v| v.parse().ok());
                i += 2;
            }
            "--raw-yuv" => {
                raw_yuv_path = args.get(i + 1).cloned();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut raw_yuv_file: Option<std::fs::File> = raw_yuv_path.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating {p}: {e}");
            std::process::exit(1);
        })
    });

    let path = &args[1];
    let mut ctx = match InputContext::open(path) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("Error opening {path}: {e}");
            std::process::exit(1);
        }
    };

    if let Some(ts) = seek_ts
        && let Err(e) = ctx.seek(0, ts, oxmpeg_format::demuxer::SeekFlags::empty())
    {
        eprintln!("Error seeking to {ts}: {e}");
        std::process::exit(1);
    }

    let stdout = io::stdout();
    let mut out = stdout.lock();

    // Determine which streams need decoding and create decoders for them.
    let mut decoders: Vec<Option<Box<dyn Decoder>>> = Vec::new();
    let mut decode_stream_indices: Vec<bool> = Vec::new();
    // FFmpeg configures its filter graph from the first decoded frame; later
    // frames with different dimensions are auto-scaled back to that size.
    let mut display_sizes: Vec<Option<(u32, u32)>> = Vec::new();
    // A sample description change (AV_PKT_DATA_NEW_EXTRADATA) is a
    // container-level reconfiguration. The HEVC sweep runs the FFmpeg
    // reference with -reinit_filter 0, which passes such frames through at
    // their native size, so stop rescaling that stream once it happens.
    let mut autoscale: Vec<bool> = Vec::new();

    for stream in &ctx.streams {
        let cp = &stream.codec_params;
        let i = stream.index;
        let tb = &stream.time_base;

        if needs_decode(cp.media_type) {
            // Video stream: print decode-mode headers
            writeln!(out, "#tb {i}: {}/{}", tb.num, tb.den).unwrap();
            writeln!(out, "#media_type {i}: video").unwrap();
            writeln!(out, "#codec_id {i}: rawvideo").unwrap();
            writeln!(out, "#dimensions {i}: {}x{}", cp.width, cp.height).unwrap();
            // SAR: use 0/1 if not set (matching FFmpeg)
            writeln!(out, "#sar {i}: 0/1").unwrap();

            // Create a decoder for this stream. OXMPEG_DECODER forces a named
            // implementation (useful when several decoders share a codec id).
            let forced = std::env::var("OXMPEG_DECODER").ok();
            match forced
                .as_deref()
                .and_then(oxmpeg_codec::registry::find_decoder_by_name)
                .map(|f| f.create(cp.clone()))
                .unwrap_or_else(|| DecoderBuilder::new(cp.clone()).open())
            {
                Ok(dec) => {
                    decoders.push(Some(dec));
                    decode_stream_indices.push(true);
                    display_sizes.push(None);
                    autoscale.push(true);
                }
                Err(e) => {
                    eprintln!("Error creating decoder for stream {i}: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            // Audio / other stream: print passthrough headers
            writeln!(out, "#tb {i}: {}/{}", tb.num, tb.den).unwrap();
            writeln!(out, "#media_type {i}: {}", cp.media_type).unwrap();
            writeln!(out, "#codec_id {i}: {}", cp.codec_id.name()).unwrap();
            if cp.media_type == MediaType::Audio {
                writeln!(out, "#sample_rate {i}: {}", cp.sample_rate).unwrap();
                writeln!(out, "#channel_layout_name {i}: {}", cp.channel_layout).unwrap();
            }
            decoders.push(None);
            decode_stream_indices.push(false);
            display_sizes.push(None);
            autoscale.push(true);
        }
    }

    // Demux + decode/passthrough loop
    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                let si = packet.stream_index;

                if si < decode_stream_indices.len() && decode_stream_indices[si] {
                    // Decode mode: feed packet to decoder, output decoded frames
                    if packet
                        .side_data
                        .iter()
                        .any(|s| s.data_type == PacketSideDataType::NewExtradata)
                    {
                        autoscale[si] = false;
                    }
                    let decoder = decoders[si].as_mut().unwrap();
                    if let Err(e) = decoder.send_packet(Some(&packet)) {
                        // FFmpeg's CLI treats a decode error as non-fatal
                        // (ffmpeg_dec.c): log it, drop the packet and keep
                        // feeding the decoder. The frames still buffered in
                        // the decoder are flushed at EOF.
                        eprintln!("Error decoding packet for stream {si}: {e}");
                        continue;
                    }
                    drain_frames(
                        decoder.as_mut(),
                        si,
                        &mut out,
                        &mut raw_yuv_file,
                        &mut display_sizes[si],
                        autoscale[si],
                    );
                } else {
                    // Passthrough mode: checksum raw packet data
                    let data = packet.data.data();
                    let crc = adler32(data);
                    let size = data.len();

                    let mut line = format!(
                        "{si}, {:>10}, {:>10}, {:>8}, {:>8}, 0x{crc:08x}",
                        packet.dts, packet.pts, packet.duration, size,
                    );

                    if !packet.flags.contains(PacketFlags::KEY) {
                        line.push_str(&format!(", F=0x{:04X}", packet.flags.bits()));
                    }

                    writeln!(out, "{line}").unwrap();
                }
            }
            Err(Error::Eof) => {
                // Drain all decoders
                for (si, dec_opt) in decoders.iter_mut().enumerate() {
                    if let Some(decoder) = dec_opt {
                        let _ = decoder.send_packet(None);
                        drain_frames(
                            decoder.as_mut(),
                            si,
                            &mut out,
                            &mut raw_yuv_file,
                            &mut display_sizes[si],
                            autoscale[si],
                        );
                    }
                }
                break;
            }
            Err(e) => {
                eprintln!("Error reading packet: {e}");
                std::process::exit(1);
            }
        }
    }
}

/// Apply FFmpeg's automatic output scaling: the first decoded frame's size
/// becomes the filter graph's configured size, and later frames whose coded
/// size differs are bicubic-rescaled to it.
fn maybe_scale(frame: Frame, display_size: &mut Option<(u32, u32)>, autoscale: bool) -> Frame {
    // Debug-only escape hatch for comparing raw decoder output against
    // FFmpeg's `-noautoscale` reference.
    if !autoscale || std::env::var_os("OXMPEG_NO_AUTOSCALE").is_some() {
        return frame;
    }
    let size = match frame.video() {
        Some(v) => (v.width, v.height),
        None => return frame,
    };
    if display_size.is_none() {
        *display_size = Some(size);
    }
    let target = display_size.expect("display size was just set");
    if size == target {
        return frame;
    }
    match oxmpeg_filter_scale::scale_frame(&frame, target.0, target.1) {
        Ok(scaled) => scaled,
        Err(e) => {
            eprintln!("Error scaling frame from {size:?} to {target:?}: {e}");
            std::process::exit(1);
        }
    }
}

/// Drain all available frames from a decoder and write framecrc lines.
fn drain_frames(
    decoder: &mut dyn Decoder,
    si: usize,
    out: &mut impl Write,
    raw_yuv_file: &mut Option<std::fs::File>,
    display_size: &mut Option<(u32, u32)>,
    autoscale: bool,
) {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let frame = maybe_scale(frame, display_size, autoscale);
                if let Some(video) = frame.video() {
                    let geom = match YuvGeometry::for_format(video.format) {
                        Some(geom) => geom,
                        None => {
                            eprintln!(
                                "Error: unsupported pixel format {} for framecrc/raw-yuv output (no plane geometry)",
                                video.format.name()
                            );
                            std::process::exit(1);
                        }
                    };

                    // Concatenate Y+U+V plane data for checksum.
                    // Each plane is stored row-by-row with linesize that may
                    // differ from the actual width, so we copy row-by-row.
                    let width = video.width as usize;
                    let height = video.height as usize;
                    // FFmpeg uses AV_CEIL_RSHIFT for chroma plane dimensions.
                    let chroma_width = width.div_ceil(1usize << geom.log2_chroma_w);
                    let chroma_height = height.div_ceil(1usize << geom.log2_chroma_h);

                    if video.planes.len() < geom.planes {
                        eprintln!(
                            "Error: expected {} planes for {}, got {}",
                            geom.planes,
                            video.format.name(),
                            video.planes.len()
                        );
                        std::process::exit(1);
                    }

                    let y = pack_plane_or_exit(
                        &video.planes[0],
                        width,
                        height,
                        geom.bytes_per_sample,
                        "Y",
                    );
                    let mut raw = y;
                    if geom.planes >= 3 {
                        let u = pack_plane_or_exit(
                            &video.planes[1],
                            chroma_width,
                            chroma_height,
                            geom.bytes_per_sample,
                            "U",
                        );
                        let v = pack_plane_or_exit(
                            &video.planes[2],
                            chroma_width,
                            chroma_height,
                            geom.bytes_per_sample,
                            "V",
                        );
                        raw.extend_from_slice(&u);
                        raw.extend_from_slice(&v);
                    }
                    if geom.planes == 4 {
                        let a = pack_plane_or_exit(
                            &video.planes[3],
                            width,
                            height,
                            geom.bytes_per_sample,
                            "A",
                        );
                        raw.extend_from_slice(&a);
                    }

                    // Optionally dump raw YUV
                    if let Some(f) = raw_yuv_file.as_mut() {
                        use std::io::Write;
                        f.write_all(&raw).unwrap();
                    }

                    let crc = adler32(&raw);
                    let size = raw.len();

                    writeln!(
                        out,
                        "{si}, {:>10}, {:>10}, {:>8}, {:>8}, 0x{crc:08x}",
                        frame.pts, frame.pts, 1, size,
                    )
                    .unwrap();
                }
            }
            Err(Error::Again) => break,
            Err(Error::Eof) => break,
            Err(e) => {
                // Same non-fatal policy as send: FFmpeg's CLI reports the
                // decode error and keeps going with the next packet.
                eprintln!("Error receiving frame from stream {si}: {e}");
                break;
            }
        }
    }
}
