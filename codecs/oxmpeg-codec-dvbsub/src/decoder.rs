//! DVB subtitle decoder (ETSI EN 300 743).
//!
//! State machine translated from FFmpeg `libavcodec/dvbsubdec.c`: region,
//! CLUT, object and page-composition caches live across packets within an
//! epoch, a page-composition with page_state 1 or 2 flushes them, object
//! pixel strings are RLE-decoded into the region bitmap, and the end of a
//! display set renders the page.
//!
//! Output differs from FFmpeg's `AVSubtitle` in container only: FFmpeg hands
//! out per-region pal8 rectangles (`data[0]` indices plus an `AVPALETTE` in
//! `data[1]`, positioned at display coordinates). Oxmpeg's `Decoder` trait
//! returns `Frame`s, so the dirty region rectangles are composited
//! source-over onto a transparent RGBA canvas of the display raster
//! (display-definition size, else the container dimensions, else the
//! 720x576 ETSI default). Region positions, palettes, fill and epoch
//! semantics follow dvbsubdec.c.
//!
//! Packet contract: a PES payload beginning with the subtitling segment
//! sync byte `0x0f` (the form FFmpeg's mpegts demuxer and dvbsub parser hand
//! to the decoder). As a documented superset, PES-level payloads carrying
//! the `0x20 0x00` data_identifier/subtitle_stream_id prefix are accepted
//! too. All page ids are decoded: FFmpeg's default `dvb_substream = -1`
//! selects no sub-stream, and oxmpeg streams are already demuxed per pid.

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

use crate::segments::{
    Clut, DisplayDefinition, MAX_DIMENSION, PixelDataBlock, SEG_CLUT, SEG_DISPLAY_DEFINITION,
    SEG_END_DISPLAY, SEG_OBJECT, SEG_PAGE, SEG_REGION, default_clut, parse_clut_segment,
    parse_display_definition_segment, parse_object_segment, parse_page_segment,
    parse_region_segment, rgba,
};

/// `BITMAP_SUB | LOSSLESS`, mirroring FFmpeg's codec properties.
const SUB_BITMAP_LOSSLESS: CodecProperties = CodecProperties::from_bits_truncate(
    CodecProperties::BITMAP_SUB.bits() | CodecProperties::LOSSLESS.bits(),
);

/// Safety bound on the composed display raster (16M pixels: every real DVB
/// raster, up to 4K, fits).
const MAX_CANVAS_PIXELS: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct RegionDisplay {
    region_id: u8,
    x_pos: u16,
    y_pos: u16,
}

#[derive(Debug, Clone, Copy)]
struct ObjectDisplay {
    object_id: u16,
    region_id: u8,
    x_pos: u16,
    y_pos: u16,
}

#[derive(Debug)]
struct Object {
    id: u16,
    display_list: Vec<usize>,
}

#[derive(Debug)]
struct Region {
    id: u8,
    width: usize,
    height: usize,
    depth: u8,
    clut_id: u8,
    bgcolor: u8,
    pbuf: Vec<u8>,
    dirty: bool,
    display_list: Vec<usize>,
    computed_clut: [u32; 256],
    has_computed_clut: bool,
}

/// One dirty region as FFmpeg's `AVSubtitleRect` would carry it: pal8
/// indices at display coordinates plus an `AVPALETTE` (`0xAARRGGBB`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub palette: Vec<u32>,
    pub data: Vec<u8>,
}

/// Stateful DVB subtitle decoder (one instance per stream).
#[derive(Debug)]
pub struct DvbSubDecoder {
    width: u32,
    height: u32,
    initial_width: u32,
    initial_height: u32,
    time_base: Rational,
    page_version: Option<u8>,
    time_out: u8,
    regions: Vec<Region>,
    cluts: Vec<Clut>,
    default_clut: Clut,
    objects: Vec<Object>,
    displays: Vec<Option<ObjectDisplay>>,
    free_slots: Vec<usize>,
    display_list: Vec<RegionDisplay>,
    display_definition: Option<DisplayDefinition>,
    compute_clut: i32,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl DvbSubDecoder {
    pub fn new(params: &CodecParameters) -> Result<Self> {
        let capped = |v: u32| if v <= MAX_DIMENSION { v } else { 0 };
        Ok(Self {
            width: capped(params.width),
            height: capped(params.height),
            initial_width: capped(params.width),
            initial_height: capped(params.height),
            time_base: params.time_base,
            page_version: None,
            time_out: 0,
            regions: Vec::new(),
            cluts: Vec::new(),
            default_clut: default_clut(0),
            objects: Vec::new(),
            displays: Vec::new(),
            free_slots: Vec::new(),
            display_list: Vec::new(),
            display_definition: None,
            compute_clut: params.options.get_i64("compute_clut").unwrap_or(-1) as i32,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    fn region_index(&self, id: u8) -> Option<usize> {
        self.regions.iter().position(|r| r.id == id)
    }

    fn clut_index(&self, id: u8) -> Option<usize> {
        self.cluts.iter().position(|c| c.id == id)
    }

    fn object_index(&self, id: u16) -> Option<usize> {
        self.objects.iter().position(|o| o.id == id)
    }

    fn alloc_display(&mut self, display: ObjectDisplay) -> usize {
        if let Some(slot) = self.free_slots.pop() {
            self.displays[slot] = Some(display);
            slot
        } else {
            self.displays.push(Some(display));
            self.displays.len() - 1
        }
    }

    fn take_display(&mut self, slot: usize) -> Option<ObjectDisplay> {
        let display = self.displays.get_mut(slot)?.take();
        if display.is_some() {
            self.free_slots.push(slot);
        }
        display
    }

    /// Unlink one display from its object, dropping the object when its
    /// display list becomes empty (delete_region_display_list in C).
    fn unlink_display(&mut self, slot: usize) {
        let Some(display) = self.take_display(slot) else {
            return;
        };
        let Some(object_pos) = self.object_index(display.object_id) else {
            return;
        };
        let object = &mut self.objects[object_pos];
        object.display_list.retain(|&i| i != slot);
        if object.display_list.is_empty() {
            self.objects.remove(object_pos);
        }
    }

    fn delete_regions(&mut self) {
        let regions = std::mem::take(&mut self.regions);
        for region in regions {
            for slot in region.display_list {
                self.unlink_display(slot);
            }
        }
    }

    fn parse_page(&mut self, body: &[u8]) -> Result<()> {
        let page = parse_page_segment(body)?;
        if self.page_version == Some(page.version) {
            return Ok(());
        }
        self.time_out = page.timeout;
        self.page_version = Some(page.version);

        if page.state == 1 || page.state == 2 {
            self.delete_regions();
            self.objects.clear();
            self.cluts.clear();
        }

        // FFmpeg prepends each placement, so the retained order is the
        // reverse of the segment.
        self.display_list = page
            .regions
            .iter()
            .rev()
            .map(|p| RegionDisplay {
                region_id: p.region_id,
                x_pos: p.x,
                y_pos: p.y,
            })
            .collect();
        Ok(())
    }

    fn parse_region(&mut self, body: &[u8]) -> Result<()> {
        let composition = parse_region_segment(body)?;
        let width = usize::from(composition.width);
        let height = usize::from(composition.height);

        let region_pos = match self.region_index(composition.id) {
            Some(i) => i,
            None => {
                self.regions.push(Region {
                    id: composition.id,
                    width: 0,
                    height: 0,
                    depth: 4,
                    clut_id: 0,
                    bgcolor: 0,
                    pbuf: Vec::new(),
                    dirty: false,
                    display_list: Vec::new(),
                    computed_clut: [0; 256],
                    has_computed_clut: false,
                });
                self.regions.len() - 1
            }
        };

        let mut fill = composition.fill;
        {
            let region = &mut self.regions[region_pos];
            region.width = width;
            region.height = height;
            if region.pbuf.len() != width * height {
                region.pbuf = vec![0; width * height];
                fill = true;
                region.dirty = false;
            }
            region.depth = composition.depth;
            region.clut_id = composition.clut_id;
            region.bgcolor = composition.bgcolor;
            if fill {
                region.pbuf.fill(composition.bgcolor);
            }
        }

        let old = std::mem::take(&mut self.regions[region_pos].display_list);
        for slot in old {
            self.unlink_display(slot);
        }

        for object_ref in composition.objects {
            let object_pos = match self.object_index(object_ref.object_id) {
                Some(i) => i,
                None => {
                    self.objects.push(Object {
                        id: object_ref.object_id,
                        display_list: Vec::new(),
                    });
                    self.objects.len() - 1
                }
            };
            let slot = self.alloc_display(ObjectDisplay {
                object_id: object_ref.object_id,
                region_id: composition.id,
                x_pos: object_ref.x,
                y_pos: object_ref.y,
            });
            // Both lists are prepended in C.
            self.objects[object_pos].display_list.insert(0, slot);
            self.regions[region_pos].display_list.insert(0, slot);
        }
        Ok(())
    }

    fn parse_clut(&mut self, body: &[u8]) -> Result<()> {
        let (id, version, entries) = parse_clut_segment(body)?;
        let slot = match self.clut_index(id) {
            Some(i) => i,
            None => {
                self.cluts.push(default_clut(id));
                self.cluts.len() - 1
            }
        };
        if self.cluts[slot].version == Some(version) {
            return Ok(());
        }
        self.cluts[slot].version = Some(version);
        let clut = &mut self.cluts[slot];
        for entry in entries {
            if entry.depth & 0x80 != 0 && entry.entry_id < 4 {
                clut.clut4[usize::from(entry.entry_id)] = entry.rgba;
            } else if entry.depth & 0x40 != 0 && entry.entry_id < 16 {
                clut.clut16[usize::from(entry.entry_id)] = entry.rgba;
            } else if entry.depth & 0x20 != 0 {
                clut.clut256[usize::from(entry.entry_id)] = entry.rgba;
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, body: &[u8]) -> Result<()> {
        let object = parse_object_segment(body)?;
        let Some(object_pos) = self.object_index(object.object_id) else {
            return Err(Error::InvalidData);
        };
        let slots = self.objects[object_pos].display_list.clone();
        for slot in slots {
            let Some(display) = self.displays.get(slot).and_then(Option::as_ref).copied() else {
                continue;
            };
            let Some(region_pos) = self.region_index(display.region_id) else {
                continue;
            };
            let region = &mut self.regions[region_pos];
            let width = region.width;
            let height = region.height;
            let depth = region.depth;
            let x = usize::from(display.x_pos);
            let y = usize::from(display.y_pos);
            region.dirty = true;
            {
                let mut block = PixelDataBlock {
                    pbuf: &mut region.pbuf,
                    width,
                    height,
                    depth,
                    non_mod: object.non_modifying_color,
                };
                block.parse(object.top_field, x, y);
                block.parse(object.bottom_field, x, y + 1);
            }
            region.has_computed_clut = false;
        }
        Ok(())
    }

    fn parse_display_definition(&mut self, body: &[u8]) -> Result<()> {
        let definition = parse_display_definition_segment(body)?;
        if let Some(existing) = &self.display_definition
            && existing.version == definition.version
        {
            return Ok(());
        }
        if self.width == 0 || self.height == 0 {
            if definition.display_width > MAX_DIMENSION
                || definition.display_height > MAX_DIMENSION
                || u64::from(definition.display_width) * u64::from(definition.display_height)
                    > MAX_CANVAS_PIXELS
            {
                tracing::error!(
                    "display definition {}x{} exceeds the supported raster",
                    definition.display_width,
                    definition.display_height
                );
                return Err(Error::InvalidData);
            }
            self.width = definition.display_width;
            self.height = definition.display_height;
        }
        self.display_definition = Some(definition);
        Ok(())
    }

    /// `save_subtitle_set()`: one pal8 rect per dirty region on the display
    /// list, with the region's CLUT (or the computed/default one).
    pub(crate) fn subtitle_set(&mut self) -> Vec<BitmapRect> {
        let offset_x = self.display_definition.map_or(0, |d| u32::from(d.x));
        let offset_y = self.display_definition.map_or(0, |d| u32::from(d.y));
        let mut rects = Vec::new();

        for i in 0..self.display_list.len() {
            let placement = self.display_list[i];
            let Some(region_pos) = self.region_index(placement.region_id) else {
                continue;
            };
            if !self.regions[region_pos].dirty {
                continue;
            }
            let depth = self.regions[region_pos].depth;
            let clut_id = self.regions[region_pos].clut_id;
            let (palette, uses_default) = match self.clut_index(clut_id) {
                Some(pos) => (self.cluts[pos].palette(depth).to_vec(), false),
                None => (self.default_clut.palette(depth).to_vec(), true),
            };

            let region = &mut self.regions[region_pos];
            let mut rect = BitmapRect {
                x: u32::from(placement.x_pos) + offset_x,
                y: u32::from(placement.y_pos) + offset_y,
                width: region.width as u32,
                height: region.height as u32,
                palette,
                data: region.pbuf.clone(),
            };
            if (uses_default && self.compute_clut < 0) || self.compute_clut == 1 {
                if !region.has_computed_clut {
                    region.computed_clut =
                        compute_default_clut(&rect.data, region.width, region.height);
                    region.has_computed_clut = true;
                }
                rect.palette = region.computed_clut.to_vec();
            }
            rects.push(rect);
        }
        rects
    }

    fn canvas_dimensions(&self) -> (usize, usize) {
        if self.width == 0 || self.height == 0 {
            (720, 576)
        } else {
            (self.width as usize, self.height as usize)
        }
    }

    fn duration_ticks(&self) -> i64 {
        let tb = self.time_base;
        if tb.num > 0 && tb.den > 0 {
            rescale_q(i64::from(self.time_out), Rational::new(1, 1), tb)
        } else {
            i64::from(self.time_out) * 1000
        }
    }

    /// `dvbsub_display_end_segment()` plus the RGBA composite.
    fn display(&mut self, pts: i64) -> Result<()> {
        let rects = self.subtitle_set();
        let (width, height) = self.canvas_dimensions();
        let mut canvas = Canvas::new(width, height)?;
        for rect in &rects {
            canvas.paint(rect);
        }

        let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Rgba);
        frame.pts = pts;
        frame.duration = self.duration_ticks();
        frame.time_base = self.time_base;
        if let FrameData::Video(video) = &mut frame.data {
            video.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&canvas.data),
                offset: 0,
                linesize: width * 4,
            }];
        }
        self.pending.push_back(frame);
        Ok(())
    }
}

impl Decoder for DvbSubDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(pkt) = packet else {
            self.draining = true;
            return Ok(());
        };
        self.draining = false;

        let mut data = pkt.data.data();
        // PES-level payloads start with data_identifier 0x20 and
        // subtitle_stream_id 0x00; FFmpeg's parser strips them.
        if data.len() >= 2 && data[0] == 0x20 && data[1] == 0x00 {
            data = &data[2..];
        }
        if data.len() <= 6 || data[0] != 0x0f {
            tracing::debug!("incomplete or broken packet");
            return Err(Error::InvalidData);
        }

        let pts = pkt.pts;
        let mut pos = 0usize;
        let mut got_page = false;
        let mut got_region = false;
        let mut got_object = false;
        let mut got_end_display = false;
        let mut got_displaydef = false;

        while data.len() - pos >= 6 && data[pos] == 0x0f {
            let segment_type = data[pos + 1];
            let page_id = u16::from_be_bytes([data[pos + 2], data[pos + 3]]);
            let segment_length = u16::from_be_bytes([data[pos + 4], data[pos + 5]]) as usize;
            pos += 6;

            if data.len() - pos < segment_length {
                tracing::debug!("incomplete or broken packet");
                return Err(Error::InvalidData);
            }
            let body = &data[pos..pos + segment_length];

            match segment_type {
                SEG_PAGE => {
                    self.parse_page(body)?;
                    got_page = true;
                }
                SEG_REGION => {
                    self.parse_region(body)?;
                    got_region = true;
                }
                SEG_CLUT => self.parse_clut(body)?,
                SEG_OBJECT => {
                    self.parse_object(body)?;
                    got_object = true;
                }
                SEG_DISPLAY_DEFINITION => {
                    self.parse_display_definition(body)?;
                    got_displaydef = true;
                }
                SEG_END_DISPLAY => {
                    self.display(pts)?;
                    got_end_display = true;
                }
                other => tracing::debug!(
                    "Subtitling segment type 0x{other:x}, page id {page_id}, length {segment_length}"
                ),
            }

            pos += segment_length;
        }

        // Even though not mandated by the spec, FFmpeg imposes a minimum
        // requirement for a useful packet: one page, region and object.
        if got_page && got_region && got_object {
            if !got_displaydef && self.width == 0 && self.height == 0 {
                // Default from ETSI EN 300 743 V1.3.1 (7.2.1)
                self.width = 720;
                self.height = 576;
            }
            // Some streams do not send an end-of-display segment; emulate it.
            if !got_end_display {
                tracing::debug!("Missing display_end_segment, emulating");
                self.display(pts)?;
            }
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
        self.regions.clear();
        self.cluts.clear();
        self.objects.clear();
        self.displays.clear();
        self.free_slots.clear();
        self.display_list.clear();
        self.display_definition = None;
        self.page_version = None;
        self.time_out = 0;
        self.width = self.initial_width;
        self.height = self.initial_height;
        self.pending.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        static DESC: CodecDescriptor = CodecDescriptor {
            id: CodecId::SubDvbSubtitle,
            media_type: MediaType::Subtitle,
            name: "dvbsub",
            long_name: "DVB subtitles [pure-Rust, from FFmpeg dvbsubdec.c]",
            properties: SUB_BITMAP_LOSSLESS,
            profiles: &[],
        };
        &DESC
    }
}

struct DvbSubDecoderFactory;

impl DecoderFactory for DvbSubDecoderFactory {
    fn descriptor(&self) -> &oxmpeg_codec::decoder::DecoderDescriptor {
        static DESC: oxmpeg_codec::decoder::DecoderDescriptor =
            oxmpeg_codec::decoder::DecoderDescriptor {
                codec_id: CodecId::SubDvbSubtitle,
                name: "dvbsub",
                long_name: "DVB subtitles [pure-Rust, from FFmpeg dvbsubdec.c]",
                media_type: MediaType::Subtitle,
                capabilities: CodecCapabilities::empty(),
                properties: SUB_BITMAP_LOSSLESS,
                // Beats the oxideav-sub-image adapter (priority 50): this
                // decoder is FFmpeg-faithful and keeps region positions.
                priority: 100,
            };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(DvbSubDecoder::new(&params)?))
    }
}

inventory::submit!(&DvbSubDecoderFactory as &dyn DecoderFactory);

// ---------------------------------------------------------------------------
// Compositing
// ---------------------------------------------------------------------------

/// Composite `src` over `dst` (Porter-Duff source-over, straight alpha).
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
        out[c] = ((s_term + d_term + out_a / 2) / out_a) as u8;
    }
    out[3] = out_a as u8;
    out
}

struct Canvas {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Canvas {
    fn new(width: usize, height: usize) -> Result<Self> {
        if width == 0
            || height == 0
            || width > MAX_DIMENSION as usize
            || height > MAX_DIMENSION as usize
            || (width as u64) * (height as u64) > MAX_CANVAS_PIXELS
        {
            return Err(Error::InvalidData);
        }
        Ok(Self {
            width,
            height,
            data: vec![0u8; width * height * 4],
        })
    }

    fn paint(&mut self, rect: &BitmapRect) {
        let stride = rect.width as usize;
        for row in 0..rect.height as usize {
            let dy = rect.y as usize + row;
            if dy >= self.height {
                break;
            }
            for col in 0..stride {
                let dx = rect.x as usize + col;
                if dx >= self.width {
                    break;
                }
                let index = usize::from(rect.data[row * stride + col]);
                let packed = rect.palette.get(index).copied().unwrap_or(0);
                let src = [
                    (packed >> 16) as u8,
                    (packed >> 8) as u8,
                    packed as u8,
                    (packed >> 24) as u8,
                ];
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

// ---------------------------------------------------------------------------
// Default palette computation (compute_default_clut in dvbsubdec.c)
// ---------------------------------------------------------------------------

/// Choose a palette for a region that has no CLUT definition: order the
/// pixel values by how well they separate from their neighbours and paint a
/// green ramp. Ported from FFmpeg's `compute_default_clut`.
fn compute_default_clut(data: &[u8], width: usize, height: usize) -> [u32; 256] {
    let mut counttab = [0i32; 256];
    let mut counttab2 = vec![0i32; 257 * 256];
    let mut list = [false; 256];
    let mut list_inv = [0usize; 256];

    for y in 0..height {
        for x in 0..width {
            let v = usize::from(data[x + y * width]) + 1;
            let vl = if x > 0 {
                usize::from(data[x - 1 + y * width]) + 1
            } else {
                0
            };
            let vr = if x + 1 < width {
                usize::from(data[x + 1 + y * width]) + 1
            } else {
                0
            };
            let vt = if y > 0 {
                usize::from(data[x + (y - 1) * width]) + 1
            } else {
                0
            };
            let vb = if y + 1 < height {
                usize::from(data[x + (y + 1) * width]) + 1
            } else {
                0
            };
            counttab[v - 1] +=
                i32::from(v != vl) + i32::from(v != vr) + i32::from(v != vt) + i32::from(v != vb);
            counttab2[vl * 256 + (v - 1)] += 1;
            counttab2[vr * 256 + (v - 1)] += 1;
            counttab2[vt * 256 + (v - 1)] += 1;
            counttab2[vb * 256 + (v - 1)] += 1;
        }
    }

    for i in 0..256 {
        counttab2[(i + 1) * 256 + i] = 0;
    }
    let mut scoretab: [i32; 256] = counttab2[..256].try_into().unwrap();

    let mut i = 0usize;
    while i < 256 {
        let mut bestscore = 0i64;
        let mut bestv = 0usize;
        for x in 0..256 {
            if list[x] {
                continue;
            }
            let scorev = scoretab[x];
            if scorev != 0 && counttab[x] != 0 {
                let score = 1024i64 * i64::from(scorev) / i64::from(counttab[x]);
                if score > bestscore {
                    bestscore = score;
                    bestv = x;
                }
            }
        }
        if bestscore == 0 {
            break;
        }
        list[bestv] = true;
        list_inv[i] = bestv;
        for x in 0..256 {
            scoretab[x] += counttab2[(bestv + 1) * 256 + x];
        }
        i += 1;
    }

    let count = (i as i32 - 1).max(1);
    let mut clut = [0u32; 256];
    let mut j = i as i32 - 1;
    while j >= 0 {
        let v = (j * 255 / count) as u8;
        clut[list_inv[j as usize]] = rgba(v / 2, v, v / 2, v);
        j -= 1;
    }
    clut
}
