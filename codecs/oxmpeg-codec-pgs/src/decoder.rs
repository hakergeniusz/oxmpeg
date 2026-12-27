//! HDMV PGS subtitle decoder.
//!
//! State machine translated from FFmpeg `libavcodec/pgssubdec.c`:
//! palette/object caches live across packets within an epoch, a PCS
//! with a non-zero epoch state flushes both caches, ODS fragments
//! reassemble, and a display segment renders the current presentation.
//!
//! Output differs from FFmpeg's `AVSubtitle` in container only: FFmpeg
//! hands out per-object pal8 rectangles (`data[0]` indices plus a
//! 256-entry palette in `data[1]`, `AV_PIX_FMT_PAL8`). Oxmpeg's
//! `Decoder` trait returns `Frame`s, so the rectangles are composited
//! source-over onto a transparent RGBA canvas of the PCS size - the
//! same presentation the `oxideav-sub-image` adapter produces, but
//! with FFmpeg's palette mathematics (BT.709 for HD, BT.601 for SD)
//! and FFmpeg's semantics: window definitions and crop rectangles are
//! parsed but never applied, exactly as in pgssubdec.c today.
//!
//! Packet contract: raw segments (`type, len, body`), the form MKV
//! `S_HDMV/PGS` tracks carry and FFmpeg's `.sup` demuxer produces after
//! stripping each segment's 10-byte `PG` header. As a documented
//! superset, `PG`-framed packets (a whole `.sup` file fed without the
//! `sup` demuxer) are also accepted.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;

use crate::segments::{
    MAX_DIMENSION, MAX_EPOCH_OBJECTS, MAX_EPOCH_PALETTES, Presentation, SEG_DISPLAY, SEG_OBJECT,
    SEG_PALETTE, SEG_PRESENTATION, SEG_WINDOW, WindowDefinition, decode_rle, parse_palette_segment,
    parse_presentation, parse_window_segment,
};

/// `AV_EF_EXPLODE` from libavcodec/defs.h: abort on segment errors
/// instead of logging and continuing (FFmpeg's default has it clear).
const AV_EF_EXPLODE: i64 = 1 << 3;

/// `BITMAP_SUB | LOSSLESS`, mirroring the oxideav adapter descriptor.
const SUB_BITMAP_LOSSLESS: CodecProperties = CodecProperties::from_bits_truncate(
    CodecProperties::BITMAP_SUB.bits() | CodecProperties::LOSSLESS.bits(),
);

#[derive(Debug, Clone)]
struct PgsPalette {
    id: u8,
    entries: [[u8; 4]; 256],
}

#[derive(Debug, Clone, Default)]
struct PgsObject {
    id: u16,
    w: u16,
    h: u16,
    rle: Option<Vec<u8>>,
    rle_remaining: usize,
}

/// Composite `src` over `dst` (Porter-Duff source-over, straight alpha)
/// with the same round-to-nearest integer math the subtitle adapters use.
fn over(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let sa = u32::from(src[3]);
    if sa == 0 {
        return dst;
    }
    if sa == 255 {
        return src;
    }
    let da = u32::from(dst[3]);
    let inv = 255 - sa;
    let out_a = sa + (da * inv + 127) / 255;
    if out_a == 0 {
        return [0, 0, 0, 0];
    }
    let mut out = [0u8; 4];
    for c in 0..3 {
        let s_term = u32::from(src[c]) * sa;
        let d_term = u32::from(dst[c]) * ((da * inv + 127) / 255);
        out[c] = (((s_term + d_term) + out_a / 2) / out_a) as u8;
    }
    out[3] = out_a as u8;
    out
}

/// Stateful PGS decoder (one instance per stream).
#[derive(Debug)]
pub struct PgsDecoder {
    width: u32,
    height: u32,
    initial_width: u32,
    initial_height: u32,
    time_base: Rational,
    forced_subs_only: bool,
    explode: bool,
    palettes: Vec<PgsPalette>,
    objects: Vec<PgsObject>,
    presentation: Option<Presentation>,
    presentation_pts: i64,
    windows: Vec<WindowDefinition>,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl PgsDecoder {
    pub fn new(params: &CodecParameters) -> Result<Self> {
        let capped = |v: u32| if v <= MAX_DIMENSION { v } else { 0 };
        Ok(Self {
            width: capped(params.width),
            height: capped(params.height),
            initial_width: capped(params.width),
            initial_height: capped(params.height),
            time_base: params.time_base,
            forced_subs_only: params.options.get_bool("forced_subs_only").unwrap_or(false),
            explode: params.options.get_i64("err_recognition").unwrap_or(0) & AV_EF_EXPLODE != 0,
            palettes: Vec::new(),
            objects: Vec::new(),
            presentation: None,
            presentation_pts: NOPTS_VALUE,
            windows: Vec::new(),
            pending: VecDeque::new(),
            draining: false,
        })
    }

    fn flush_cache(&mut self) {
        // flush_cache() in pgssubdec.c: drop every object's RLE buffer
        // and all palettes. The presentation itself survives.
        self.objects.clear();
        self.palettes.clear();
        self.windows.clear();
    }

    fn bt709(&self) -> bool {
        // Default to BT.709 colorspace. In case of <= 576 height use BT.601
        self.height == 0 || self.height > 576
    }

    /// pgssubdec.c's decode() only propagates segment errors when
    /// `err_recognition & AV_EF_EXPLODE` is set (or on ENOMEM); by
    /// default they are logged and the segment is skipped.
    fn segment_error(&self, err: Error, what: &str) -> Result<()> {
        if self.explode {
            Err(err)
        } else {
            tracing::error!("PGS {what}: {err}");
            Ok(())
        }
    }

    fn parse_palette(&mut self, body: &[u8]) -> Result<()> {
        let (id, entries) = parse_palette_segment(body, self.bt709())?;
        let slot = match self.palettes.iter().position(|p| p.id == id) {
            Some(i) => i,
            None => {
                if self.palettes.len() >= MAX_EPOCH_PALETTES {
                    tracing::error!("PGS too many palettes in epoch");
                    return Err(Error::InvalidData);
                }
                self.palettes.push(PgsPalette {
                    id,
                    entries: [[0u8; 4]; 256],
                });
                self.palettes.len() - 1
            }
        };
        for (color_id, rgba) in entries {
            self.palettes[slot].entries[color_id as usize] = rgba;
        }
        Ok(())
    }

    fn parse_object(&mut self, body: &[u8]) -> Result<()> {
        if body.len() <= 4 {
            return Err(Error::InvalidData);
        }
        let id = u16::from_be_bytes([body[0], body[1]]);
        // body[2] is the object version number, skipped like FFmpeg.
        let sequence_desc = body[3];
        let slot = match self.objects.iter().position(|o| o.id == id) {
            Some(i) => i,
            None => {
                if self.objects.len() >= MAX_EPOCH_OBJECTS {
                    tracing::error!("PGS too many objects in epoch");
                    return Err(Error::InvalidData);
                }
                self.objects.push(PgsObject {
                    id,
                    ..Default::default()
                });
                self.objects.len() - 1
            }
        };

        if sequence_desc & 0x80 == 0 {
            // Additional RLE data for an object started earlier.
            let data = &body[4..];
            if data.len() > self.objects[slot].rle_remaining {
                return Err(Error::InvalidData);
            }
            let obj = &mut self.objects[slot];
            let Some(rle) = &mut obj.rle else {
                return Err(Error::InvalidData);
            };
            rle.extend_from_slice(data);
            obj.rle_remaining -= data.len();
            return Ok(());
        }

        if body.len() <= 4 + 7 {
            return Err(Error::InvalidData);
        }
        // Decode rle bitmap length, stored size includes width/height data
        let declared = u32::from_be_bytes([0, body[4], body[5], body[6]]) as usize;
        let rle_bitmap_len = declared.checked_sub(2 * 2).ok_or(Error::InvalidData)?;
        let rle_part = &body[11..];
        if rle_part.len() > rle_bitmap_len {
            tracing::error!(
                "PGS buffer dimension {} larger than the expected RLE data {}",
                rle_part.len(),
                rle_bitmap_len
            );
            return Err(Error::InvalidData);
        }
        // Get bitmap dimensions from data
        let width = u16::from_be_bytes([body[7], body[8]]);
        let height = u16::from_be_bytes([body[9], body[10]]);
        // Make sure the bitmap is not too large
        if width == 0
            || height == 0
            || u32::from(width) > self.width
            || u32::from(height) > self.height
        {
            tracing::error!("PGS bitmap dimensions ({width}x{height}) invalid.");
            return Err(Error::InvalidData);
        }
        let obj = &mut self.objects[slot];
        obj.w = width;
        obj.h = height;
        obj.rle = Some(rle_part.to_vec());
        obj.rle_remaining = rle_bitmap_len - rle_part.len();
        Ok(())
    }

    fn parse_presentation_packet(&mut self, body: &[u8], pts: i64) -> Result<()> {
        let pres = parse_presentation(body)?;
        if pres.width > MAX_DIMENSION || pres.height > MAX_DIMENSION {
            return Err(Error::InvalidData);
        }
        self.width = pres.width;
        self.height = pres.height;
        self.presentation_pts = pts;
        /*
         * state is a 2 bit field that defines pgs epoch boundaries
         * 00 - Normal, previously defined objects and palettes are still valid
         * 01 - Acquisition point, previous objects and palettes can be released
         * 10 - Epoch start, previous objects and palettes can be released
         * 11 - Epoch continue, previous objects and palettes can be released
         *
         * reserved 6 bits discarded
         */
        if pres.state() != 0 {
            self.flush_cache();
        }
        self.presentation = Some(pres);
        Ok(())
    }

    /// `display_end_segment()` + compositing onto a transparent canvas.
    fn display(&mut self, packet_pts: i64) -> Result<Frame> {
        let pts = if self.presentation_pts != NOPTS_VALUE {
            self.presentation_pts
        } else {
            packet_pts
        };
        // There is no explicit end time for PGS subtitles. The end time
        // is defined by the start of the next sub which may contain no
        // objects (i.e. clears the previous sub). Match FFmpeg's pgssubdec.c
        // convention: end_display_time is UINT32_MAX ms, rescaled to the
        // packet time base (same as dvdsub).
        self.presentation_pts = NOPTS_VALUE;

        let (width, height) = (self.width as usize, self.height as usize);
        let mut canvas = Canvas::new(width, height)?;

        if let Some(pres) = self.presentation.clone() {
            // Blank if last object_count was 0.
            if !pres.objects.is_empty() {
                let palette = match self.palettes.iter().find(|p| p.id == pres.palette_id) {
                    Some(p) => &p.entries,
                    None => {
                        // Missing palette. Should only happen with damaged streams.
                        tracing::error!("PGS invalid palette id {}", pres.palette_id);
                        return Err(Error::InvalidData);
                    }
                };
                for reference in &pres.objects {
                    let Some(object) = self.objects.iter().find(|o| o.id == reference.id) else {
                        // Missing object. Should only happen with damaged streams.
                        tracing::error!("PGS invalid object id {}", reference.id);
                        if self.explode {
                            return Err(Error::InvalidData);
                        }
                        // Leaves rect empty with 0 width and height.
                        continue;
                    };
                    if object.rle_remaining > 0 {
                        tracing::error!(
                            "PGS RLE data length {} is {} bytes shorter than expected",
                            object.rle.as_ref().map_or(0, Vec::len),
                            object.rle_remaining
                        );
                        if self.explode {
                            return Err(Error::InvalidData);
                        }
                    }
                    let Some(rle) = &object.rle else {
                        continue;
                    };
                    let indices = match decode_rle(rle, u32::from(object.w), u32::from(object.h)) {
                        Ok(indices) => indices,
                        Err(e) => {
                            if self.explode {
                                return Err(e);
                            }
                            // FFmpeg zeroes the rect and keeps the subtitle.
                            continue;
                        }
                    };
                    if self.forced_subs_only && !reference.forced() {
                        // FFmpeg leaves this rect's palette zeroed, which
                        // paints fully transparent - i.e. not at all.
                        continue;
                    }
                    // Cropping fields above are parsed but, like FFmpeg,
                    // never applied; the whole object paints.
                    canvas.paint(
                        &indices,
                        object.w as usize,
                        object.h as usize,
                        reference.x as usize,
                        reference.y as usize,
                        palette,
                    );
                }
            }
        }

        let mut frame = Frame::new_video(self.width, self.height, PixelFormat::Rgba);
        frame.pts = pts;
        frame.duration = if self.time_base.num > 0 && self.time_base.den > 0 {
            rescale_q(i64::from(u32::MAX), Rational::new(1, 1000), self.time_base)
        } else {
            i64::from(u32::MAX)
        };
        frame.time_base = self.time_base;
        if let FrameData::Video(video) = &mut frame.data {
            video.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&canvas.data),
                offset: 0,
                linesize: width * 4,
            }];
        }
        Ok(frame)
    }
}

struct Canvas {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Canvas {
    fn new(width: usize, height: usize) -> Result<Self> {
        let len = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(4))
            .ok_or(Error::InvalidData)?;
        Ok(Self {
            width,
            height,
            data: vec![0u8; len],
        })
    }

    fn paint(
        &mut self,
        indices: &[u8],
        obj_w: usize,
        obj_h: usize,
        base_x: usize,
        base_y: usize,
        palette: &[[u8; 4]; 256],
    ) {
        for row in 0..obj_h {
            let dy = base_y + row;
            if dy >= self.height {
                break;
            }
            for col in 0..obj_w {
                let dx = base_x + col;
                if dx >= self.width {
                    break;
                }
                let src = palette[indices[row * obj_w + col] as usize];
                if src[3] == 0 {
                    continue;
                }
                let off = (dy * self.width + dx) * 4;
                let dst = [
                    self.data[off],
                    self.data[off + 1],
                    self.data[off + 2],
                    self.data[off + 3],
                ];
                self.data[off..off + 4].copy_from_slice(&over(src, dst));
            }
        }
    }
}

impl Decoder for PgsDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(pkt) = packet else {
            self.draining = true;
            return Ok(());
        };
        self.draining = false;
        let data = pkt.data.data();
        if data.len() < 3 {
            return Err(Error::InvalidData);
        }
        // Whole `.sup` packets carry a 10-byte PG header per segment;
        // raw packets do not. See the module docs for this superset.
        let sup_framed = data.starts_with(b"PG");
        let mut pos = 0usize;
        let mut produced = false;
        while pos < data.len() {
            if sup_framed {
                if data.len() - pos < 13 || &data[pos..pos + 2] != b"PG" {
                    break;
                }
                pos += 10;
            }
            if data.len() - pos < 3 {
                break;
            }
            let segment_type = data[pos];
            let segment_length = usize::from(u16::from_be_bytes([data[pos + 1], data[pos + 2]]));
            let body_start = pos + 3;
            let remaining = data.len() - body_start;
            if segment_type != SEG_DISPLAY && segment_length > remaining {
                break;
            }
            let body_end = body_start + segment_length.min(remaining);
            let body = &data[body_start..body_end];
            match segment_type {
                SEG_PALETTE => {
                    if let Err(e) = self.parse_palette(body) {
                        self.segment_error(e, "palette segment")?;
                    }
                }
                SEG_OBJECT => {
                    if let Err(e) = self.parse_object(body) {
                        self.segment_error(e, "object segment")?;
                    }
                }
                SEG_PRESENTATION => {
                    if let Err(e) = self.parse_presentation_packet(body, pkt.pts) {
                        self.segment_error(e, "presentation segment")?;
                    }
                }
                SEG_WINDOW => {
                    // No new information provided (FFmpeg): the windows
                    // are parsed and retained, but painting is not
                    // clipped to them.
                    match parse_window_segment(body) {
                        Ok(windows) => {
                            tracing::debug!("PGS window segment: {windows:?}");
                            self.windows = windows;
                        }
                        // FFmpeg ignores WDS contents completely, even with
                        // AV_EF_EXPLODE; the geometry is only informational.
                        Err(e) => tracing::warn!("PGS malformed window segment ignored: {e}"),
                    }
                }
                SEG_DISPLAY => {
                    if produced {
                        tracing::error!("PGS duplicate display segment");
                        if self.explode {
                            return Err(Error::InvalidData);
                        }
                    } else {
                        match self.display(pkt.pts) {
                            Ok(frame) => {
                                self.pending.push_back(frame);
                                produced = true;
                            }
                            Err(e) => self.segment_error(e, "display segment")?,
                        }
                    }
                }
                other => {
                    tracing::error!(
                        "PGS unknown subtitle segment type 0x{other:x}, length {segment_length}"
                    );
                    self.segment_error(Error::InvalidData, "unknown segment")?;
                }
            }
            pos = body_start + segment_length;
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.pending.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.palettes.clear();
        self.objects.clear();
        self.windows.clear();
        self.presentation = None;
        self.presentation_pts = NOPTS_VALUE;
        self.width = self.initial_width;
        self.height = self.initial_height;
        self.pending.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        static DESC: CodecDescriptor = CodecDescriptor {
            id: CodecId::SubPgs,
            media_type: MediaType::Subtitle,
            name: "pgssub",
            long_name: "HDMV Presentation Graphic Stream subtitles [pure-Rust, from FFmpeg pgssubdec.c]",
            properties: SUB_BITMAP_LOSSLESS,
            profiles: &[],
        };
        &DESC
    }
}

struct PgsDecoderFactory;

impl DecoderFactory for PgsDecoderFactory {
    fn descriptor(&self) -> &oxmpeg_codec::decoder::DecoderDescriptor {
        static DESC: oxmpeg_codec::decoder::DecoderDescriptor =
            oxmpeg_codec::decoder::DecoderDescriptor {
                codec_id: CodecId::SubPgs,
                name: "pgssub",
                long_name: "HDMV Presentation Graphic Stream subtitles [pure-Rust, from FFmpeg pgssubdec.c]",
                media_type: MediaType::Subtitle,
                capabilities: CodecCapabilities::empty(),
                properties: SUB_BITMAP_LOSSLESS,
                // Native FFmpeg-faithful decoder wins over the
                // oxideav-sub-image adapter (priority 50) when both
                // are linked: it accepts MKV raw-segment packets and
                // matches FFmpeg's BT.709/BT.601 palette choice.
                priority: 100,
            };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(PgsDecoder::new(&params)?))
    }
}

inventory::submit!(&PgsDecoderFactory as &dyn DecoderFactory);
