#![forbid(unsafe_code)]
//! Native pure-Rust GIF decoder.
//!
//! Port of FFmpeg `libavcodec/gifdec.c`, including its whole-file
//! packet handling: a packet starting with the `GIF87a`/`GIF89a`
//! signature is a keyframe packet (header + global color table are
//! (re)parsed and the canvas is refilled); following packets carry
//! extensions and image descriptors only and composite onto the
//! existing canvas, honouring Graphic Control Extension disposal
//! methods (none / leave in place / restore to background / restore
//! to previous) exactly as FFmpeg does.
//!
//! Output format: FFmpeg's GIF decoder declares
//! `AV_PIX_FMT_RGB32`, which is `PixelFormat::Bgra` on little-endian
//! targets. This decoder therefore emits [`PixelFormat::Bgra`]
//! frames at logical-screen size (alpha `0xff` for opaque palette
//! entries, `0x00` for the transparent placeholder color). It does
//! not emit `Pal8`: disposal compositing has to happen in RGB space
//! whenever frames carry different local color tables, which a
//! paletted canvas cannot represent, and FFmpeg's own decoder
//! expands to RGB32 for the same reason. Its `framemd5` output for
//! GIF input is consequently byte-identical to this decoder's raw
//! `Bgra` plane bytes.
//!
//! Reference: FFmpeg `libavcodec/gifdec.c`, `libavcodec/lzw.c`,
//! `libavcodec/gif.h`.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use tracing::trace;

pub mod encode;
pub mod lzw;

use lzw::decode_gif_lzw;

/// Transparent placeholder color used to fill the canvas where no
/// opaque pixel has been drawn (`GIF_TRANSPARENT_COLOR` in FFmpeg).
const GIF_TRANSPARENT_COLOR: u32 = 0x00ff_ffff;

const DISPOSAL_NONE: u8 = 0;
const DISPOSAL_BACKGROUND: u8 = 2;
const DISPOSAL_RESTORE: u8 = 3;

const GIF_TRAILER: u8 = 0x3b;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_IMAGE_SEPARATOR: u8 = 0x2c;
const GIF_GCE_EXT_LABEL: u8 = 0xf9;
const GIF_APP_EXT_LABEL: u8 = 0xff;
const NETSCAPE_EXT_STR: &[u8] = b"NETSCAPE2.0";
const ANIMEXTS_EXT_STR: &[u8] = b"ANIMEXTS1.0";

/// Byte cursor over one packet, mirroring FFmpeg's `GetByteContext`
/// helpers: reads past the end yield errors instead of panicking.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).ok_or(Error::InvalidData)?;
        self.pos += 1;
        Ok(b)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.left() < n {
            return Err(Error::InvalidData);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn le16(&mut self) -> Result<u16> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        if self.left() < n {
            return Err(Error::InvalidData);
        }
        self.pos += n;
        Ok(())
    }
}

/// Read `nb` RGB triples into a 256-entry palette as packed
/// `0xAARRGGBB` values (FFmpeg `gif_read_palette`); entries past
/// `nb` keep their previous contents, as in FFmpeg.
fn read_palette(r: &mut Reader<'_>, pal: &mut [u32; 256], nb: usize) -> Result<()> {
    for slot in pal.iter_mut().take(nb) {
        let rgb = r.bytes(3)?;
        *slot = 0xff00_0000 | ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | rgb[2] as u32;
    }
    Ok(())
}

/// GIF decoder state (FFmpeg `GifState`).
pub struct GifDecoder {
    descriptor: CodecDescriptor,
    time_base: Rational,
    pending: VecDeque<Frame>,
    drained: bool,
    /// True once a keyframe packet supplied a header.
    keyframe_ok: bool,
    /// Fill the canvas before the next image (set by the header).
    fill_canvas: bool,
    screen_width: u32,
    screen_height: u32,
    has_global_palette: bool,
    bits_per_pixel: u32,
    bg_color: u32,
    sar: Rational,
    transparent_color_index: i32,
    /// Delay (centiseconds) from the most recent GCE, for packets
    /// fed without demuxer timestamps.
    gce_delay: u32,
    /// Cumulative pts for packets fed without timestamps.
    next_pts: i64,
    /// Composited canvas, packed `0xAARRGGBB` per pixel. Frames are
    /// snapshots of this buffer.
    canvas: Vec<u32>,
    gce_prev_disposal: u8,
    gce_disposal: u8,
    gce_l: u32,
    gce_t: u32,
    gce_w: u32,
    gce_h: u32,
    stored_img: Vec<u32>,
    stored_bg_color: u32,
    global_palette: [u32; 256],
    local_palette: [u32; 256],
    /// Loop count from NETSCAPE2.0 / ANIMEXTS1.0 application extension.
    /// `Some(0)` means loop forever; `Some(n)` means play n times.
    loop_count: Option<u16>,
}

impl GifDecoder {
    fn new(params: &CodecParameters) -> Self {
        let time_base = if params.time_base.num > 0 && params.time_base.den > 0 {
            params.time_base
        } else {
            Rational::new(1, 100)
        };
        Self {
            descriptor: CodecDescriptor {
                id: CodecId::Gif,
                media_type: MediaType::Video,
                name: "gif",
                long_name: "GIF (Graphics Interchange Format)",
                properties: CodecProperties::INTRA_ONLY | CodecProperties::LOSSLESS,
                profiles: &[],
            },
            time_base,
            pending: VecDeque::new(),
            drained: false,
            keyframe_ok: false,
            fill_canvas: false,
            screen_width: 0,
            screen_height: 0,
            has_global_palette: false,
            bits_per_pixel: 0,
            bg_color: 0,
            sar: Rational::new(0, 1),
            transparent_color_index: -1,
            gce_delay: 0,
            next_pts: 0,
            canvas: Vec::new(),
            gce_prev_disposal: DISPOSAL_NONE,
            gce_disposal: DISPOSAL_NONE,
            gce_l: 0,
            gce_t: 0,
            gce_w: 0,
            gce_h: 0,
            stored_img: Vec::new(),
            stored_bg_color: 0,
            global_palette: [0; 256],
            local_palette: [0; 256],
            loop_count: None,
        }
    }

    /// Loop count from a NETSCAPE2.0 / ANIMEXTS1.0 application extension.
    /// Returns `Some(0)` for infinite looping, `Some(n)` for n repetitions,
    /// or `None` if no loop extension was seen.
    pub fn loop_count(&self) -> Option<u16> {
        self.loop_count
    }

    fn canvas_index(&self, x: u32, y: u32) -> usize {
        y as usize * self.screen_width as usize + x as usize
    }

    fn fill_canvas_color(&mut self, color: u32) {
        self.canvas.fill(color);
    }

    fn fill_rect(&mut self, color: u32, l: u32, t: u32, w: u32, h: u32) {
        for y in t..t.saturating_add(h).min(self.screen_height) {
            for x in l..l.saturating_add(w).min(self.screen_width) {
                let i = self.canvas_index(x, y);
                if let Some(px) = self.canvas.get_mut(i) {
                    *px = color;
                }
            }
        }
    }

    /// Snapshot the previous-disposal restore area. FFmpeg copies
    /// the rectangle into a scratch buffer; we keep the rect
    /// coordinates in `stored_img` as a full-canvas copy taken
    /// before the current image is drawn, which is equivalent.
    fn snapshot_rect(&mut self, l: u32, t: u32, w: u32, h: u32) {
        let _ = (l, t, w, h);
        self.stored_img.clone_from(&self.canvas);
    }

    fn restore_rect(&mut self, l: u32, t: u32, w: u32, h: u32) {
        if self.stored_img.len() != self.canvas.len() {
            return;
        }
        for y in t..t.saturating_add(h).min(self.screen_height) {
            for x in l..l.saturating_add(w).min(self.screen_width) {
                let i = self.canvas_index(x, y);
                if let (Some(dst), Some(src)) =
                    (self.canvas.get_mut(i), self.stored_img.get(i).copied())
                {
                    *dst = src;
                }
            }
        }
    }

    /// `gif_read_header1`: signature, logical screen descriptor and
    /// global color table.
    fn read_header(&mut self, r: &mut Reader<'_>) -> Result<()> {
        if r.left() < 13 {
            return Err(Error::InvalidData);
        }
        let sig = r.bytes(6)?;
        if sig != b"GIF87a" && sig != b"GIF89a" {
            return Err(Error::InvalidData);
        }
        self.transparent_color_index = -1;
        self.screen_width = r.le16()? as u32;
        self.screen_height = r.le16()? as u32;
        let v = r.u8()?;
        let has_global = v & 0x80 != 0;
        self.has_global_palette = has_global;
        self.bits_per_pixel = (v & 0x07) as u32 + 1;
        let background_color_index = r.u8()? as usize;
        let aspect_byte = r.u8()?;
        self.sar = if aspect_byte != 0 {
            Rational::new(aspect_byte as i32 + 15, 64)
        } else {
            Rational::new(0, 1)
        };
        trace!(
            screen_width = self.screen_width,
            screen_height = self.screen_height,
            bits_per_pixel = self.bits_per_pixel,
            has_global_palette = has_global,
            aspect_byte,
            "GIF header"
        );
        // Reject zero / absurd dimensions before allocating a canvas
        // sized by attacker-controlled header bytes.
        oxmpeg_limits::checked_dims(
            self.screen_width as usize,
            self.screen_height as usize,
            1,
            4,
        )?;
        if has_global {
            let n = 1usize << self.bits_per_pixel;
            read_palette(r, &mut self.global_palette, n)?;
            self.bg_color = self.global_palette[background_color_index];
        } else {
            self.bg_color = 0;
        }
        let pixels = self.screen_width as usize * self.screen_height as usize;
        self.canvas = vec![0; pixels];
        self.gce_prev_disposal = DISPOSAL_NONE;
        self.gce_disposal = DISPOSAL_NONE;
        self.stored_img.clear();
        self.fill_canvas = true;
        Ok(())
    }

    /// `gif_read_extension`: Graphic Control Extension handling,
    /// Application Extension parsing (NETSCAPE2.0/ANIMEXTS1.0 loop count),
    /// plus generic sub-block skipping for other extensions.
    fn read_extension(&mut self, r: &mut Reader<'_>) -> Result<()> {
        if r.left() < 2 {
            return Err(Error::InvalidData);
        }
        let ext_code = r.u8()?;
        let mut ext_len = r.u8()? as usize;
        if ext_code == GIF_GCE_EXT_LABEL && ext_len == 4 {
            if r.left() < 5 {
                return Err(Error::InvalidData);
            }
            let flags = r.u8()?;
            let delay = r.le16()?;
            self.gce_delay = delay as u32;
            let transparent_index = r.u8()? as i32;
            if flags & 0x01 != 0 {
                self.transparent_color_index = transparent_index;
            } else {
                self.transparent_color_index = -1;
            }
            let mut disposal = (flags >> 2) & 0x7;
            if disposal > 3 {
                disposal = DISPOSAL_NONE;
            }
            self.gce_disposal = disposal;
            ext_len = r.u8()? as usize;
        } else if ext_code == GIF_APP_EXT_LABEL && ext_len > 0 {
            // Application extension: first sub-block is the identifier.
            let app_id = r.bytes(ext_len)?;
            let is_loop_ext = app_id == NETSCAPE_EXT_STR || app_id == ANIMEXTS_EXT_STR;
            ext_len = r.u8()? as usize;
            while ext_len > 0 {
                let sub = r.bytes(ext_len)?;
                if is_loop_ext && ext_len == 3 && sub[0] == 1 {
                    self.loop_count = Some(u16::from_le_bytes([sub[1], sub[2]]));
                }
                ext_len = r.u8()? as usize;
            }
            return Ok(());
        }
        while ext_len > 0 {
            r.skip(ext_len)?;
            ext_len = r.u8()? as usize;
        }
        Ok(())
    }

    /// Row order for interlaced images: passes starting at rows
    /// 0 (+8), 4 (+8), 2 (+4), 1 (+2).
    fn interlaced_rows(height: u32) -> Vec<u32> {
        let mut rows = Vec::with_capacity(height as usize);
        for (start, step) in [(0u32, 8u32), (4, 8), (2, 4), (1, 2)] {
            let mut y = start;
            while y < height {
                rows.push(y);
                y += step;
            }
        }
        rows
    }

    /// `gif_read_image`: decode one image onto the canvas and
    /// return a snapshot frame of the whole logical screen.
    fn read_image(
        &mut self,
        r: &mut Reader<'_>,
        is_keyframe: bool,
        pts: i64,
        duration: i64,
    ) -> Result<Frame> {
        if r.left() < 9 {
            return Err(Error::InvalidData);
        }
        let left = r.le16()? as u32;
        let top = r.le16()? as u32;
        let mut width = r.le16()? as u32;
        let mut height = r.le16()? as u32;
        let flags = r.u8()?;
        let is_interleaved = flags & 0x40 != 0;
        let has_local_palette = flags & 0x80 != 0;
        let bits_per_pixel = (flags & 0x07) as u32 + 1;

        if has_local_palette {
            let pal_size = 1usize << bits_per_pixel;
            read_palette(r, &mut self.local_palette, pal_size)?;
        } else if !self.has_global_palette {
            return Err(
                Error::InvalidData.with_context("GIF image has neither global nor local palette")
            );
        }
        let pal: [u32; 256] = if has_local_palette {
            self.local_palette
        } else {
            self.global_palette
        };
        let transparent = self.transparent_color_index;

        if self.fill_canvas {
            if transparent == -1 && self.has_global_palette {
                let bg = self.bg_color;
                self.fill_canvas_color(bg);
            } else {
                self.fill_canvas_color(GIF_TRANSPARENT_COLOR);
            }
            self.fill_canvas = false;
        }

        let screen_w = self.screen_width;
        let screen_h = self.screen_height;
        if width == 0 || width > screen_w {
            trace!(
                width,
                screen_width = screen_w,
                "invalid GIF image width, truncating"
            );
            width = screen_w;
        }
        if left >= screen_w {
            return Err(Error::InvalidData.with_context("GIF image left out of range"));
        }
        if height == 0 || height > screen_h {
            trace!(
                height,
                screen_height = screen_h,
                "invalid GIF image height, truncating"
            );
            height = screen_h;
        }
        if top >= screen_h {
            return Err(Error::InvalidData.with_context("GIF image top out of range"));
        }
        let pw = if left + width > screen_w {
            screen_w - left
        } else {
            width
        };
        if top + height > screen_h {
            height = screen_h - top;
        }

        // Apply the previous frame's disposal before drawing.
        if self.gce_prev_disposal == DISPOSAL_BACKGROUND {
            let (l, t, w, h, c) = (
                self.gce_l,
                self.gce_t,
                self.gce_w,
                self.gce_h,
                self.stored_bg_color,
            );
            self.fill_rect(c, l, t, w, h);
        } else if self.gce_prev_disposal == DISPOSAL_RESTORE {
            let (l, t, w, h) = (self.gce_l, self.gce_t, self.gce_w, self.gce_h);
            self.restore_rect(l, t, w, h);
        }
        self.gce_prev_disposal = self.gce_disposal;
        if self.gce_disposal != DISPOSAL_NONE {
            self.gce_l = left;
            self.gce_t = top;
            self.gce_w = pw;
            self.gce_h = height;
            if self.gce_disposal == DISPOSAL_BACKGROUND {
                self.stored_bg_color = if transparent >= 0 {
                    GIF_TRANSPARENT_COLOR
                } else {
                    self.bg_color
                };
            } else if self.gce_disposal == DISPOSAL_RESTORE {
                self.snapshot_rect(left, top, pw, height);
            }
        }

        if r.left() < 2 {
            return Err(Error::InvalidData);
        }
        let expected = width as usize * height as usize;
        let Some((indices, consumed)) = decode_gif_lzw(&r.data[r.pos..], expected) else {
            return Err(Error::InvalidData.with_context("GIF LZW init failed"));
        };
        r.pos += consumed;

        // Only complete rows are drawn (FFmpeg decodes row by row
        // and abandons a partial row).
        let full_rows = if width == 0 {
            0
        } else {
            indices.len() / width as usize
        };
        let row_order: Vec<u32> = if is_interleaved {
            Self::interlaced_rows(height)
        } else {
            (0..height).collect()
        };
        for (src_row, &dst_row) in row_order.iter().enumerate().take(full_rows) {
            let base = src_row * width as usize;
            let y = top + dst_row;
            for x in 0..pw {
                let idx = indices[base + x as usize];
                if idx as i32 != transparent {
                    let i = self.canvas_index(left + x, y);
                    if let Some(px) = self.canvas.get_mut(i) {
                        *px = pal[idx as usize];
                    }
                }
            }
        }

        // The GCE's scope is a single frame.
        self.transparent_color_index = -1;
        self.gce_disposal = DISPOSAL_NONE;
        self.gce_delay = 0;

        let mut bytes = Vec::with_capacity(self.canvas.len() * 4);
        for px in &self.canvas {
            bytes.extend_from_slice(&px.to_le_bytes());
        }
        let linesize = screen_w as usize * 4;
        let mut frame = Frame::new_video(screen_w, screen_h, PixelFormat::Bgra);
        if let FrameData::Video(v) = &mut frame.data {
            v.planes.push(FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize,
            });
            v.picture_type = if is_keyframe {
                PictureType::I
            } else {
                PictureType::P
            };
            v.sample_aspect_ratio = self.sar;
        }
        frame.pts = pts;
        frame.pkt_dts = pts;
        frame.best_effort_timestamp = pts;
        frame.duration = duration;
        frame.time_base = self.time_base;
        if is_keyframe {
            frame.flags |= FrameFlags::KEY;
        }
        Ok(frame)
    }

    /// Parse one packet's worth of GIF blocks, queueing one frame
    /// per image descriptor (FFmpeg `gif_decode_frame` parses one
    /// image per packet; looping here additionally accepts
    /// whole-file packets, which the GIF parser in FFmpeg would
    /// split before they reach the decoder).
    fn decode_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.is_empty() {
            return Err(Error::InvalidData);
        }
        let is_keyframe = data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a");
        let mut r = Reader::new(data);
        if is_keyframe {
            // FFmpeg `gif_decode_frame` clears `keyframe_ok` (and the
            // previous disposal) BEFORE parsing a replacement header,
            // so a failed parse leaves nothing decodable behind: the
            // next headerless packet is rejected instead of being
            // composited onto the old canvas with the rejected
            // header's dimensions.
            self.keyframe_ok = false;
            self.gce_prev_disposal = DISPOSAL_NONE;
            self.read_header(&mut r)?;
            self.next_pts = 0;
        } else if !self.keyframe_ok {
            return Err(Error::InvalidData.with_context("GIF frame without keyframe header"));
        }
        let mut produced = 0usize;
        while r.left() > 0 {
            let code = r.u8()?;
            match code {
                GIF_IMAGE_SEPARATOR => {
                    // Timestamps: demuxer packets (one image each)
                    // carry pts/duration in time base 1/100. For
                    // packets fed without timestamps - including
                    // subsequent images inside a whole-file packet -
                    // use cumulative Graphic Control Extension
                    // delays (0 -> 10 centiseconds, the FFmpeg
                    // parser/demuxer default delay).
                    let delay = if self.gce_delay > 0 {
                        self.gce_delay as i64
                    } else {
                        10
                    };
                    let (pts, duration) = if produced == 0 && packet.pts != NOPTS_VALUE {
                        let d = if packet.duration > 0 {
                            packet.duration
                        } else {
                            delay
                        };
                        (packet.pts, d)
                    } else {
                        (self.next_pts, delay)
                    };
                    let frame =
                        self.read_image(&mut r, is_keyframe && produced == 0, pts, duration)?;
                    if is_keyframe && produced == 0 {
                        // FFmpeg sets `keyframe_ok` only after the
                        // keyframe packet's image decoded
                        // (`s->keyframe_ok |= !!s->keyframe`), so a
                        // corrupt image keeps continuations rejected.
                        self.keyframe_ok = true;
                    }
                    self.next_pts = pts + duration;
                    self.pending.push_back(frame);
                    produced += 1;
                }
                GIF_EXTENSION_INTRODUCER => {
                    self.read_extension(&mut r)?;
                }
                GIF_TRAILER => break,
                _ => {
                    return Err(Error::InvalidData
                        .with_context(format!("GIF unknown block code 0x{code:02x}")));
                }
            }
        }
        Ok(())
    }
}

impl Decoder for GifDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                self.drained = false;
                self.decode_packet(pkt)
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.pop_front() {
            return Ok(frame);
        }
        if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.keyframe_ok = false;
        self.fill_canvas = false;
        self.canvas.clear();
        self.screen_width = 0;
        self.screen_height = 0;
        self.gce_prev_disposal = DISPOSAL_NONE;
        self.gce_disposal = DISPOSAL_NONE;
        self.transparent_color_index = -1;
        self.gce_delay = 0;
        self.next_pts = 0;
        self.stored_img.clear();
        self.sar = Rational::new(0, 1);
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

// `sample_aspect_ratio` storage. Declared here as an extension
// field via a second impl block is not possible in Rust, so the
// aspect byte is folded into the `sar` field added by the struct
// patch in this module: see `GifDecoder::read_header`.
impl GifDecoder {
    fn _aspect_marker(&self) {}
}

struct GifDecoderFactory;

impl DecoderFactory for GifDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Gif,
            name: "gif",
            long_name: "GIF (Graphics Interchange Format)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(GifDecoder::new(&params)))
    }
}

inventory::submit!(&GifDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests;
