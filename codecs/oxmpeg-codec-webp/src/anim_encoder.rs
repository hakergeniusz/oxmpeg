// Animated WebP encoder: a sequence of frames with durations, each
// encoded by the still-image encoder (lossless VP8L by default, lossy
// VP8 when requested) and wrapped in ANMF chunks inside a
// VP8X/ANIM animated RIFF/WEBP file.
//
// Mirrors FFmpeg's libwebp_anim encoder (libwebpenc_animencoder.c):
// frames are accumulated and the whole animation is assembled into a
// single packet at flush, with the file layout the animated decoder
// (anim.rs) and demuxer parse. Every frame covers the full canvas and
// is written with the no-blend flag, so a decoder overwrites the
// canvas and each output frame is bit-exact for lossless input.
// LGPL-2.1-or-later, same as FFmpeg.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::options::CodecOptions;
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;

use crate::container::{self, ANMF_FLAG_NO_BLEND};
use crate::encoder::{SUPPORTED_PIXEL_FORMATS, WebpEncoder};

/// Milliseconds time base of the ANMF duration field.
const MS_TIME_BASE: Rational = Rational::new(1, 1000);
/// Duration written when a frame carries none and no pts difference is
/// available, matching the default FFmpeg's demuxer substitutes.
const DEFAULT_FRAME_DURATION_MS: i64 = 100;
/// Largest value the 24-bit ANMF duration field holds.
const MAX_DURATION_MS: i64 = 0xFF_FFFF;

/// One encoded frame waiting for assembly: its image sub-chunk
/// (a framed `VP8 ` chunk or a `VP8L` chunk) plus timing.
struct PendingFrame {
    /// Complete image sub-chunk as stored inside ANMF.
    chunk: Vec<u8>,
    width: u32,
    height: u32,
    /// Presentation timestamp in milliseconds, when the frame had one.
    pts_ms: Option<i64>,
    /// Duration in milliseconds, when the frame had a positive one.
    duration_ms: Option<i64>,
    /// Whether the lossless payload carries non-opaque pixels.
    has_alpha: bool,
}

/// Animated WebP encoder (lossless VP8L and lossy VP8 frames).
pub struct WebpAnimEncoder {
    width: u32,
    height: u32,
    loop_count: u16,
    background_bgra: [u8; 4],
    /// Input pixel format and codec options, kept so each frame gets a
    /// fresh still-image encoder: a reused VP8 encoder would code later
    /// ANMF frames as interframes, but every ANMF image must be a
    /// keyframe that decodes on its own.
    pixel_format: PixelFormat,
    options: CodecOptions,
    pending: VecDeque<Frame>,
    frames: Vec<PendingFrame>,
    draining: bool,
    emitted: bool,
}

/// Parse the `loop` option (alias `loop_count`), the ANIM loop count:
/// 0 loops forever, n plays the animation n + 1 times.
fn parse_loop(options: &CodecOptions) -> Result<u16> {
    let Some(raw) = options.get("loop").or_else(|| options.get("loop_count")) else {
        return Ok(0);
    };
    let value: i64 = raw
        .trim()
        .parse()
        .map_err(|_| Error::InvalidArgument.with_context(format!("webp: invalid loop '{raw}'")))?;
    u16::try_from(value).map_err(|_| {
        Error::InvalidArgument.with_context(format!("webp: loop {value} is outside 0..=65535"))
    })
}

/// Parse the `background` option as a hex colour `RRGGBB` or `RRGGBBAA`
/// (alpha last, `#` and `0x` prefixes accepted) and return it in the
/// BGRA file order of the ANIM chunk. Default: transparent black.
fn parse_background(options: &CodecOptions) -> Result<[u8; 4]> {
    let Some(raw) = options.get("background") else {
        return Ok([0; 4]);
    };
    let hex = raw
        .trim()
        .trim_start_matches('#')
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    let bytes: Vec<u8> = match hex.len() {
        6 | 8 => hex
            .as_bytes()
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap_or(""), 16))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| {
                Error::InvalidArgument
                    .with_context(format!("webp: invalid background colour '{raw}'"))
            })?,
        _ => {
            return Err(Error::InvalidArgument
                .with_context(format!("webp: invalid background colour '{raw}'")));
        }
    };
    let alpha = if bytes.len() == 4 { bytes[3] } else { 255 };
    Ok([bytes[2], bytes[1], bytes[0], alpha])
}

/// Alpha flag of a VP8L payload: after the 0x2F signature come 14-bit
/// width, 14-bit height, then one `alpha_is_used` bit.
fn vp8l_alpha_is_used(payload: &[u8]) -> Option<bool> {
    if payload.len() < 5 || payload[0] != 0x2F {
        return None;
    }
    let header = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    Some((header >> 28) & 1 != 0)
}

fn frame_time_base(frame: &Frame) -> Rational {
    if frame.time_base.num != 0 && frame.time_base.den != 0 {
        frame.time_base
    } else {
        MS_TIME_BASE
    }
}

impl WebpAnimEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        // Validate the options and pixel format once, up front.
        WebpEncoder::new(builder)?;
        Ok(Self {
            width: builder.width,
            height: builder.height,
            loop_count: parse_loop(&builder.options)?,
            background_bgra: parse_background(&builder.options)?,
            pixel_format: builder.pixel_format,
            options: builder.options.clone(),
            pending: VecDeque::new(),
            frames: Vec::new(),
            draining: false,
            emitted: false,
        })
    }

    /// A fresh still-image encoder for one ANMF frame, so it always
    /// starts on a keyframe.
    fn still_encoder(&self, width: u32, height: u32) -> Result<WebpEncoder> {
        let mut builder = EncoderBuilder::new(CodecId::Webp, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = self.pixel_format;
        builder.options = self.options.clone();
        WebpEncoder::new(&builder)
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<PendingFrame> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let (width, height) = (video.width, video.height);
        let time_base = frame_time_base(frame);
        let pts_ms =
            (frame.pts != NOPTS_VALUE).then(|| rescale_q(frame.pts, time_base, MS_TIME_BASE));
        let duration_ms =
            (frame.duration > 0).then(|| rescale_q(frame.duration, time_base, MS_TIME_BASE));

        let mut inner = self.still_encoder(width, height)?;
        inner.send_frame(Some(frame))?;
        let packet = inner.receive_packet()?;
        let data = packet.data.data();
        let mut chunk = Vec::with_capacity(data.len() + 9);
        let has_alpha = if data.starts_with(b"VP8 ") {
            // The still encoder already framed the keyframe as a RIFF
            // chunk, which is exactly the ANMF sub-chunk layout.
            chunk.extend_from_slice(data);
            false
        } else {
            let alpha = vp8l_alpha_is_used(data).unwrap_or(false);
            container::push_chunk(&mut chunk, b"VP8L", data);
            alpha
        };
        Ok(PendingFrame {
            chunk,
            width,
            height,
            pts_ms,
            duration_ms,
            has_alpha,
        })
    }

    /// Per-frame duration: the explicit duration, else the pts
    /// difference to the next frame, else the previous frame's
    /// duration (or the 100 ms default). Zero or negative results fall
    /// back to the default, and 24-bit overflow saturates.
    fn resolve_durations(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.frames.len());
        let mut last = DEFAULT_FRAME_DURATION_MS;
        for (index, frame) in self.frames.iter().enumerate() {
            let next_pts = self.frames.get(index + 1).and_then(|next| next.pts_ms);
            let raw = frame
                .duration_ms
                .or_else(|| match (frame.pts_ms, next_pts) {
                    (Some(pts), Some(next)) => Some(next - pts),
                    _ => None,
                })
                .unwrap_or(last);
            let duration = if raw <= 0 {
                DEFAULT_FRAME_DURATION_MS
            } else {
                raw.min(MAX_DURATION_MS)
            };
            out.push(duration as u32);
            last = duration;
        }
        out
    }

    fn assemble(&mut self) -> Result<Vec<u8>> {
        if self.frames.is_empty() {
            return Err(Error::InvalidArgument.with_context("webp_anim: no frames were encoded"));
        }
        let durations = self.resolve_durations();
        let mut chunks = Vec::with_capacity(self.frames.len());
        let mut has_alpha = false;
        for (frame, duration) in self.frames.iter().zip(durations) {
            let header = container::anmf_header(
                0,
                0,
                frame.width,
                frame.height,
                duration,
                ANMF_FLAG_NO_BLEND,
            )?;
            let mut payload = Vec::with_capacity(header.len() + frame.chunk.len());
            payload.extend_from_slice(&header);
            payload.extend_from_slice(&frame.chunk);
            let mut chunk = Vec::with_capacity(payload.len() + 9);
            container::push_chunk(&mut chunk, b"ANMF", &payload);
            chunks.push(chunk);
            has_alpha |= frame.has_alpha;
        }
        container::write_animated(
            self.width,
            self.height,
            has_alpha,
            self.background_bgra,
            self.loop_count,
            &chunks,
        )
    }
}

impl Encoder for WebpAnimEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                let video = frame.video().ok_or(Error::InvalidArgument)?;
                if video.width == 0 || video.height == 0 {
                    return Err(Error::InvalidArgument);
                }
                if self.width == 0 {
                    self.width = video.width;
                    self.height = video.height;
                }
                if video.width != self.width || video.height != self.height {
                    return Err(Error::InvalidArgument
                        .with_context("webp_anim: frame size differs from the animation canvas"));
                }
                self.pending.push_back(frame.clone());
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(frame) = self.pending.pop_front() {
            let encoded = self.encode_frame(&frame)?;
            self.frames.push(encoded);
            return Err(Error::Again);
        }
        if self.draining && !self.emitted {
            let data = self.assemble()?;
            self.emitted = true;
            let mut packet = Packet::from_slice(&data);
            packet.pts = self.frames.first().and_then(|f| f.pts_ms).unwrap_or(0);
            packet.dts = packet.pts;
            packet.duration = self.resolve_durations().iter().map(|&d| i64::from(d)).sum();
            packet.flags = PacketFlags::KEY;
            return Ok(packet);
        }
        Err(Error::Eof)
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.frames.clear();
        self.draining = false;
        self.emitted = false;
    }
}

struct WebpAnimEncoderFactory;

impl EncoderFactory for WebpAnimEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::WebpAnim,
            name: "webp_anim",
            long_name: "Animated WebP image encoder (lossless VP8L and lossy VP8, native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY
                .union(CodecProperties::LOSSY)
                .union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[],
            supported_pixel_formats: SUPPORTED_PIXEL_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(WebpAnimEncoder::new(&builder)?))
    }
}

inventory::submit!(&WebpAnimEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::{FrameData, FramePlane};
    use oxmpeg_core::pixel_format::PixelFormat;

    use crate::anim::WebpAnimDecoder;

    fn frame_rgba(width: u32, height: u32, pixels: &[[u8; 4]]) -> Frame {
        assert_eq!(pixels.len(), width as usize * height as usize);
        let mut data = Vec::with_capacity(pixels.len() * 4);
        for px in pixels {
            data.extend_from_slice(px);
        }
        let mut frame = Frame::new_video(width, height, PixelFormat::Rgba);
        if let FrameData::Video(video) = &mut frame.data {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: width as usize * 4,
            });
        }
        frame
    }

    /// Three 4x4 frames: a solid colour, a semi-transparent red patch
    /// and a checker with a transparent pixel.
    fn three_frames() -> Vec<Frame> {
        let solid: Vec<[u8; 4]> = (0..16).map(|i| [10 + i as u8, 20, 30, 255]).collect();
        let mut patch: Vec<[u8; 4]> = vec![[0, 0, 255, 255]; 16];
        patch[5] = [200, 50, 25, 128];
        patch[10] = [1, 2, 3, 0];
        let checker: Vec<[u8; 4]> = (0..16)
            .map(|i| {
                if i % 3 == 0 {
                    [9, 9, 9, 0]
                } else {
                    [i as u8, 255 - i as u8, 7, 255]
                }
            })
            .collect();
        vec![
            frame_rgba(4, 4, &solid),
            frame_rgba(4, 4, &patch),
            frame_rgba(4, 4, &checker),
        ]
    }

    fn encode_animation(
        frames: &[Frame],
        durations: &[i64],
        opts: &[(&str, &str)],
    ) -> Result<Vec<u8>> {
        let mut builder = EncoderBuilder::new(CodecId::WebpAnim, MediaType::Video);
        builder.width = frames[0].video().unwrap().width;
        builder.height = frames[0].video().unwrap().height;
        builder.pixel_format = frames[0].video().unwrap().format;
        for (key, value) in opts {
            builder.options.set(*key, *value);
        }
        let mut enc = WebpAnimEncoder::new(&builder)?;
        for (index, frame) in frames.iter().enumerate() {
            let mut frame = frame.clone();
            frame.time_base = Rational::new(1, 1000);
            frame.pts = durations[..index].iter().sum();
            frame.duration = durations[index];
            enc.send_frame(Some(&frame))?;
            // Frames are consumed eagerly; the packet comes at flush.
            // A frame the still encoder refuses surfaces here as its
            // error instead of `Again`.
            match enc.receive_packet() {
                Err(Error::Again) => {}
                Err(err) => return Err(err),
                Ok(_) => panic!("unexpected packet before flush"),
            }
        }
        enc.send_frame(None)?;
        let packet = enc.receive_packet()?;
        assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
        Ok(packet.data.data().to_vec())
    }

    fn decode_animation(file: &[u8]) -> Vec<Frame> {
        let params = CodecParameters::new(CodecId::WebpAnim, MediaType::Video);
        let mut decoder = WebpAnimDecoder::new(params).unwrap();
        let mut packet = Packet::from_slice(file);
        packet.pts = 0;
        packet.flags = PacketFlags::KEY;
        decoder.send_packet(Some(&packet)).unwrap();
        let mut frames = Vec::new();
        while let Ok(frame) = decoder.receive_frame() {
            frames.push(frame);
        }
        frames
    }

    fn argb_pixels(frame: &Frame) -> Vec<[u8; 4]> {
        let video = frame.video().unwrap();
        let plane = &video.planes[0];
        let data = plane.buffer.data();
        (0..video.width as usize * video.height as usize)
            .map(|i| {
                let at = plane.offset
                    + (i / video.width as usize) * plane.linesize
                    + (i % video.width as usize) * 4;
                data[at..at + 4].try_into().unwrap()
            })
            .collect()
    }

    #[test]
    fn three_frame_lossless_animation_roundtrips_exactly() {
        let frames = three_frames();
        let durations = [100i64, 150, 80];
        let file = encode_animation(&frames, &durations, &[("loop", "3")]).unwrap();

        let parsed = crate::container::parse(&file).unwrap();
        assert!(parsed.animated);
        let vp8x = parsed.vp8x.unwrap();
        assert_eq!((vp8x.width, vp8x.height), (4, 4));
        assert!(vp8x.has_animation());
        assert!(vp8x.has_alpha(), "a frame has transparent pixels");
        assert_eq!(parsed.anim.unwrap().loop_count, 3);
        assert_eq!(parsed.frames.len(), 3);
        for (frame, duration) in parsed.frames.iter().zip(durations) {
            assert_eq!(frame.duration, duration as u32);
            assert_eq!(frame.flags, ANMF_FLAG_NO_BLEND);
            assert_eq!((frame.x, frame.y, frame.width, frame.height), (0, 0, 4, 4));
            assert!(matches!(
                frame.subchunks[0],
                container::AnmfSubChunk::Vp8l(_)
            ));
        }

        let decoded = decode_animation(&file);
        assert_eq!(decoded.len(), 3);
        let mut expected_pts = 0;
        for ((dec, src), duration) in decoded.iter().zip(&frames).zip(durations) {
            assert_eq!(dec.pts, expected_pts);
            assert_eq!(dec.duration, duration);
            expected_pts += duration;
            let src_pixels: Vec<[u8; 4]> = {
                let video = src.video().unwrap();
                let plane = &video.planes[0];
                let data = plane.buffer.data();
                (0..16)
                    .map(|i| {
                        // RGBA input to the decoder's ARGB output order.
                        let at = i * 4;
                        let px: [u8; 4] = data[at..at + 4].try_into().unwrap();
                        [px[3], px[0], px[1], px[2]]
                    })
                    .collect()
            };
            assert_eq!(argb_pixels(dec), src_pixels);
        }
    }

    #[test]
    fn durations_fall_back_to_pts_differences() {
        let frames = three_frames();
        let mut builder = EncoderBuilder::new(CodecId::WebpAnim, MediaType::Video);
        builder.width = 4;
        builder.height = 4;
        builder.pixel_format = PixelFormat::Rgba;
        let mut enc = WebpAnimEncoder::new(&builder).unwrap();
        for (index, frame) in frames.iter().enumerate() {
            let mut frame = frame.clone();
            frame.time_base = Rational::new(1, 1000);
            frame.pts = [0, 40, 100][index];
            enc.send_frame(Some(&frame)).unwrap();
            let _ = enc.receive_packet();
        }
        enc.send_frame(None).unwrap();
        let file = enc.receive_packet().unwrap().data.data().to_vec();
        let parsed = crate::container::parse(&file).unwrap();
        // 40 - 0, 100 - 40, then the previous duration for the last frame.
        let got: Vec<u32> = parsed.frames.iter().map(|f| f.duration).collect();
        assert_eq!(got, [40, 60, 60]);
    }

    #[test]
    fn lossy_animation_encodes_vp8_frames() {
        let opaque: Vec<Frame> = (0..3)
            .map(|i| {
                let pixels: Vec<[u8; 4]> = (0..64)
                    .map(|p| [p as u8 * 3, i as u8 * 20, 128, 255])
                    .collect();
                frame_rgba(8, 8, &pixels)
            })
            .collect();
        let file = encode_animation(&opaque, &[100, 100, 100], &[("lossless", "0")]).unwrap();
        let parsed = crate::container::parse(&file).unwrap();
        assert!(!parsed.vp8x.unwrap().has_alpha());
        assert_eq!(parsed.frames.len(), 3);
        for frame in &parsed.frames {
            assert!(matches!(
                frame.subchunks[0],
                container::AnmfSubChunk::Vp8(_)
            ));
        }
        assert_eq!(decode_animation(&file).len(), 3);
        // Alpha needs an ALPH chunk, which the lossy path does not write.
        assert!(encode_animation(&three_frames(), &[100, 100, 100], &[("lossless", "0")]).is_err());
    }

    #[test]
    fn animation_metadata_options_are_written() {
        let frames = three_frames();
        let file = encode_animation(
            &frames,
            &[100, 100, 100],
            &[("loop", "0"), ("background", "#11223344")],
        )
        .unwrap();
        let anim = crate::container::parse(&file).unwrap().anim.unwrap();
        assert_eq!(anim.loop_count, 0);
        // RRGGBBAA 11 22 33 44 in BGRA file order.
        assert_eq!(anim.background_bgra, [0x33, 0x22, 0x11, 0x44]);
        assert!(encode_animation(&frames, &[100, 100, 100], &[("loop", "70000")]).is_err());
        assert!(encode_animation(&frames, &[100, 100, 100], &[("background", "zzz")]).is_err());
    }

    #[test]
    fn rejects_mismatched_frame_size_and_empty_animation() {
        let frames = three_frames();
        let mut builder = EncoderBuilder::new(CodecId::WebpAnim, MediaType::Video);
        builder.width = 4;
        builder.height = 4;
        builder.pixel_format = PixelFormat::Rgba;
        let mut enc = WebpAnimEncoder::new(&builder).unwrap();
        enc.send_frame(Some(&frames[0])).unwrap();
        let _ = enc.receive_packet();
        enc.send_frame(Some(&frame_rgba(2, 2, &[[0, 0, 0, 255]; 4])))
            .unwrap_err();
        enc.flush();

        let mut enc = WebpAnimEncoder::new(&builder).unwrap();
        enc.send_frame(None).unwrap();
        assert!(enc.receive_packet().is_err());

        // Registration is visible to the encoder registry.
        assert!(oxmpeg_codec::registry::find_encoder(CodecId::WebpAnim).is_some());
    }
}
