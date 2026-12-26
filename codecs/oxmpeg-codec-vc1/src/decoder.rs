//! VC-1 / WMV3 decoder: headers, intra pictures and P pictures.
//!
//! `send_packet()` parses sequence headers, entry points and frame
//! headers from Annex-B style start codes (Advanced profile / `vc1`
//! codec) or from extradata + raw frame bits (Simple/Main profile /
//! `wmv3` codec). Progressive I/BI pictures are decoded to
//! `Yuv420p` frames (bitplanes, MB/block VLC, DC/AC prediction, 8x8
//! integer transform, overlap smoothing, and the in-loop deblocking
//! filter when entry/sequence `loop_filter` is set) and queued for
//! `receive_frame()`. Advanced sliced pictures (a FRAME segment plus
//! SLICE segments in one access unit, each decoding an MB-row range and
//! optionally re-parsing the picture header) are decoded range by range.
//! Everything else - B pictures, interlaced or field pictures, intrax8
//! (`x8_type`), the Simple/Main non-fasttx simple-IDCT path and range
//! mapping - is clean-unsupported: no frame is queued and no pixels are
//! fabricated, so `receive_frame()` returns `Error::Again` for those
//! pictures. P pictures decode through `inter::decode_p_frame` with the
//! previous picture as reference. This mirrors FFmpeg's
//! `vc1_decode_frame()` split in `vc1dec.c` / `vc1.c`, where header
//! parsing precedes MB decoding (`vc1_decode_i_blocks{,_adv}`).

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::timestamp::NOPTS_VALUE;

use std::collections::VecDeque;

use oxmpeg_core::frame::PictureType;

use crate::BitReader;
use crate::headers::{
    EntryPoint, FrameCodingMode, FrameContext, FrameHeader, Profile, SequenceHeader,
    parse_entry_point, parse_extradata, parse_frame_header_adv, parse_frame_header_simple_main,
    parse_sequence_header, parse_wmv3_extradata,
};
use crate::inter::{IntensityState, PPicture, RefFrame, decode_p_frame, ref_from_frame};
use crate::intra::IntraPicture;
use crate::startcode::{
    CODE_ENTRYPOINT, CODE_FIELD, CODE_FRAME, CODE_SEQHDR, CODE_SLICE, Segment, split_markers,
    unescape_buffer,
};

/// Stateful VC-1 context (sequence + entry point + decoded-frame queue).
#[derive(Debug, Default)]
pub struct Vc1Decoder {
    seq: Option<SequenceHeader>,
    entry: Option<EntryPoint>,
    last_frame_header: Option<FrameHeader>,
    /// Decoded I/BI frames waiting for `receive_frame()`.
    frames: VecDeque<Frame>,
    /// Coded size from codec parameters (demuxer), fallback for
    /// Simple/Main streams whose sequence header carries no dimensions.
    params_width: u32,
    params_height: u32,
    /// Packets seen, for diagnostics.
    packets_parsed: u64,
    /// Pictures skipped as clean-unsupported (P/B/field/x8/fasttx).
    unsupported_pictures: u64,
    /// Time base from codec parameters, copied into queued frames.
    time_base: oxmpeg_core::rational::Rational,
    /// Timing of the packet currently being decoded; copied onto each
    /// frame that packet produces (FFmpeg's `pkt_dts` contract).
    cur_pts: i64,
    cur_dts: i64,
    cur_duration: i64,
    /// Last decoded reference picture (I/P), for P motion compensation.
    last_ref: Option<RefFrame>,
    /// Intensity-compensation LUT chain (`vc1.c` last/next/curr).
    ic: IntensityState,
    /// Persistent RND flag for Simple/Main (Advanced reads it per picture).
    simple_rnd: bool,
}

impl Vc1Decoder {
    pub fn new(params: &CodecParameters) -> Result<Self> {
        let mut d = Self {
            params_width: params.width,
            params_height: params.height,
            time_base: params.time_base,
            cur_pts: NOPTS_VALUE,
            cur_dts: NOPTS_VALUE,
            cur_duration: 0,
            ..Self::default()
        };
        if !params.extradata.is_empty() {
            // WMV3 extradata is raw sequence-header bits; VC1 (WVC1)
            // extradata is start-code delimited. Sniff the marker.
            if params.extradata.len() >= 3
                && params.extradata[0] == 0
                && params.extradata[1] == 0
                && params.extradata[2] == 1
            {
                let (seq, ep) = parse_extradata(&params.extradata)?;
                d.seq = seq;
                d.entry = ep;
            } else {
                d.seq = Some(parse_wmv3_extradata(&params.extradata)?);
            }
        }
        Ok(d)
    }

    pub fn sequence_header(&self) -> Option<&SequenceHeader> {
        self.seq.as_ref()
    }

    pub fn entry_point(&self) -> Option<&EntryPoint> {
        self.entry.as_ref()
    }

    pub fn last_frame_header(&self) -> Option<&FrameHeader> {
        self.last_frame_header.as_ref()
    }

    pub fn packets_parsed(&self) -> u64 {
        self.packets_parsed
    }

    /// Pictures skipped as clean-unsupported by the M2 slice.
    pub fn unsupported_pictures(&self) -> u64 {
        self.unsupported_pictures
    }

    /// Resolved coded size: entry point, else sequence max-coded /
    /// display size, else codec-parameter size (Simple/Main demuxers
    /// supply the coded size; the WMV3 sequence header has none).
    fn coded_size(&self) -> Option<(u32, u32)> {
        if let Some(ep) = &self.entry
            && ep.width > 0
            && ep.height > 0
        {
            return Some((ep.width, ep.height));
        }
        if let Some(seq) = &self.seq {
            if let (Some(w), Some(h)) = (seq.max_coded_width, seq.max_coded_height)
                && w > 0
                && h > 0
            {
                // Display size, when present, is the frame size FFmpeg
                // reports for the Advanced samples (coded == display
                // there); prefer it over the max-coded bound.
                if let (Some(dw), Some(dh)) = (seq.display_width, seq.display_height)
                    && dw > 0
                    && dh > 0
                {
                    return Some((dw, dh));
                }
                return Some((w, h));
            }
            if let (Some(w), Some(h)) = (seq.display_width, seq.display_height)
                && w > 0
                && h > 0
            {
                return Some((w, h));
            }
        }
        if self.params_width > 0 && self.params_height > 0 {
            return Some((self.params_width, self.params_height));
        }
        None
    }

    fn frame_context(&self) -> Result<(FrameContext, u32, u32)> {
        let seq = self.seq.as_ref().ok_or(Error::InvalidData)?;
        let (w, h) = self.coded_size().ok_or(Error::InvalidData)?;
        let mut ctx = FrameContext::from_headers(seq, self.entry.as_ref());
        ctx.mb_width = w.div_ceil(16);
        ctx.mb_height = h.div_ceil(16);
        Ok((ctx, w, h))
    }

    /// Whether this picture takes the intra pixel path. Unsupported
    /// combinations return `false` (clean-unsupported, no frame).
    /// Progressive loop-filtered pictures are supported (the deblocking
    /// filter runs in `intra::decode_intra_frame`); interlaced/field
    /// pictures stay gated by the `fcm`/`field_mode` checks below.
    fn intra_supported(&mut self, fh: &FrameHeader, ctx: &FrameContext) -> bool {
        let seq = match &self.seq {
            Some(s) => s,
            None => return false,
        };
        // Range-mapped pictures (entry-point range_mapy_flag /
        // range_mapuv_flag) are clean-unsupported like the other range
        // reduction paths; see VC1_M0.md. FFmpeg's software decoder
        // ignores the flags, but this decoder does not implement the
        // mapping, so decoding would produce wrong pixels.
        let range_mapped = self
            .entry
            .as_ref()
            .is_some_and(|e| e.range_mapy_flag || e.range_mapuv_flag);
        let supported = matches!(fh.picture_type, PictureType::I | PictureType::Bi)
            && !fh.field_mode
            && fh.fcm == FrameCodingMode::Progressive
            && !fh.p_frame_skipped
            && !fh.x8_type
            && !range_mapped
            && !(ctx.profile != Profile::Advanced && !seq.res_fasttx)
            && fh.c_ac_table_index.is_some()
            && fh.y_ac_table_index.is_some()
            && fh.dc_table_index.is_some()
            && (ctx.profile != Profile::Advanced || fh.acpred_plane.is_some());
        if !supported {
            self.unsupported_pictures += 1;
        }
        supported
    }

    fn decode_intra(
        &mut self,
        br: &mut BitReader<'_>,
        fh: &FrameHeader,
        ctx: &FrameContext,
        w: u32,
        h: u32,
    ) -> Result<()> {
        if !self.intra_supported(fh, ctx) {
            return Ok(());
        }
        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
        let mut frame =
            crate::intra::decode_intra_frame(br, fh, ctx, &seq, self.entry.as_ref(), w, h)?;
        // Carry the triggering packet's timing onto the frame; skipped
        // P/B pictures queue nothing, so no association is lost.
        frame.pts = self.cur_pts;
        frame.pkt_dts = self.cur_dts;
        frame.best_effort_timestamp = self.cur_pts;
        frame.duration = self.cur_duration;
        frame.time_base = self.time_base;
        self.store_intra_reference(&frame, w, h)?;
        self.frames.push_back(frame);
        Ok(())
    }

    /// Rotate the intensity-compensation LUTs for an I/P picture
    /// (`rotate_luts` in `vc1.c`; B pictures leave the chain alone) and
    /// update the persistent Simple/Main RND flag.
    fn update_ic_and_rnd(&mut self, fh: &mut FrameHeader, advanced: bool) {
        if matches!(fh.picture_type, PictureType::I | PictureType::P) {
            self.ic.rotate_for_reference_picture();
        }
        if !advanced {
            match fh.picture_type {
                PictureType::I | PictureType::Bi => self.simple_rnd = true,
                PictureType::P => self.simple_rnd = !self.simple_rnd,
                _ => {}
            }
            fh.rnd = Some(self.simple_rnd);
        }
    }

    fn edge_pos(&self, w: u32, h: u32) -> (usize, usize) {
        let mb_w = (w as usize).div_ceil(16);
        let mb_h = (h as usize).div_ceil(16);
        let advanced = self
            .seq
            .as_ref()
            .map(|s| s.profile == Profile::Advanced)
            .unwrap_or(false);
        if advanced {
            (w as usize, h as usize)
        } else {
            (mb_w * 16, mb_h * 16)
        }
    }

    fn store_intra_reference(&mut self, frame: &Frame, w: u32, h: u32) -> Result<()> {
        let mb_w = (w as usize).div_ceil(16);
        let mb_h = (h as usize).div_ceil(16);
        let (he, ve) = self.edge_pos(w, h);
        self.last_ref = Some(ref_from_frame(frame, mb_w, mb_h, he, ve)?);
        Ok(())
    }

    /// Whether this P picture takes the progressive inter path.
    fn p_supported(&mut self, fh: &FrameHeader, ctx: &FrameContext) -> bool {
        let seq = match &self.seq {
            Some(s) => s,
            None => return false,
        };
        let supported = fh.picture_type == PictureType::P
            && !fh.field_mode
            && fh.fcm == FrameCodingMode::Progressive
            && !fh.x8_type
            && !ctx.loop_filter
            && !(ctx.profile != Profile::Advanced && !seq.res_fasttx)
            && fh.mv_mode.is_some()
            && fh.mv_table_index.is_some()
            && fh.cbptab.is_some()
            && fh.mbskip_plane.is_some()
            && fh.c_ac_table_index.is_some()
            && fh.dc_table_index.is_some()
            && fh.tt_index.is_some()
            && fh.k_x.is_some()
            && fh.range_x.is_some();
        if !supported {
            self.unsupported_pictures += 1;
        }
        supported
    }

    fn decode_p(
        &mut self,
        br: &mut BitReader<'_>,
        fh: &FrameHeader,
        ctx: &FrameContext,
        w: u32,
        h: u32,
    ) -> Result<()> {
        if fh.p_frame_skipped {
            if let Some(r) = &self.last_ref {
                self.frames.push_back(crate::inter::tight_from_ref(r, w, h));
            }
            return Ok(());
        }
        if !self.p_supported(fh, ctx) {
            return Ok(());
        }
        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
        let mb_w = (w as usize).div_ceil(16);
        let mb_h = (h as usize).div_ceil(16);
        let reference = match &self.last_ref {
            Some(r) if r.mb_w == mb_w && r.mb_h == mb_h => r,
            _ => {
                self.unsupported_pictures += 1;
                return Ok(());
            }
        };
        let rnd = fh.rnd.unwrap_or(false);
        let out = decode_p_frame(br, fh, ctx, &seq, reference, w, h, rnd, &mut self.ic)?;
        self.last_ref = Some(out.padded);
        self.frames.push_back(out.frame);
        Ok(())
    }

    /// MB row range of slice `i` in an AU: rows from the previous slice's
    /// `mby_start` (0 for the frame segment) to this slice's, wrapping
    /// modulo the picture height as `vc1_decode_frame` does.
    pub(crate) fn slice_range(starts: &[usize], i: usize, mb_h: usize) -> (usize, usize) {
        let mb_h = mb_h.max(1);
        let start = if i == 0 { 0 } else { starts[i - 1] % mb_h };
        let end = if i == starts.len() {
            mb_h
        } else {
            (starts[i] % mb_h).min(mb_h)
        };
        (start, end)
    }

    /// Decode one Advanced access unit: a FRAME segment plus its SLICE
    /// segments (`vc1_decode_frame` in `vc1dec.c`, software path). Each
    /// slice decodes the MB rows from the previous slice's `mby_start` up
    /// to its own, re-parsing the picture header when the slice sets
    /// `pic_header_flag`.
    fn decode_au(&mut self, segs: &[Segment], data: &[u8]) -> Result<()> {
        let (ctx, w, h) = self.frame_context()?;
        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
        let raw = unescape_buffer(&data[segs[0].start..segs[0].end]);
        let mut br = BitReader::new(&raw);
        let mut fh =
            parse_frame_header_adv(&mut br, &ctx, false, false, 0, FrameCodingMode::Progressive)?;
        self.update_ic_and_rnd(&mut fh, ctx.profile == Profile::Advanced);
        self.last_frame_header = Some(fh.clone());
        let mb_h = (h as usize).div_ceil(16);
        // Unescaped slice payloads: `mby_start` (9 bits), then MB data
        // with an optional re-parsed picture header.
        let mut slices: Vec<(usize, Vec<u8>)> = Vec::with_capacity(segs.len() - 1);
        for seg in &segs[1..] {
            let raw = unescape_buffer(&data[seg.start..seg.end]);
            let mut sbr = BitReader::new(&raw);
            let mby = sbr.read_bits(9)? as usize;
            slices.push((mby, raw));
        }
        let starts: Vec<usize> = slices.iter().map(|s| s.0).collect();
        match fh.picture_type {
            PictureType::I | PictureType::Bi => {
                if !self.intra_supported(&fh, &ctx) {
                    return Ok(());
                }
                if !slices.is_empty() && ctx.loop_filter {
                    // The intra loop filter runs as a whole-picture
                    // post-pass here; FFmpeg's per-MB trailing filter
                    // touches slice-boundary rows that are not decoded
                    // yet, so a loop-filtered sliced picture is not
                    // bit-exact (measured on SA10091 AU0: 6 rows off).
                    // Stay clean-unsupported until the per-MB port
                    // lands (M4); no pixels are fabricated.
                    self.unsupported_pictures += 1;
                    return Ok(());
                }
                let mut pic = IntraPicture::new(&fh, &ctx, w, h)?;
                for i in 0..=slices.len() {
                    if i > 0 && slices[i - 1].0 >= mb_h {
                        // "Slice starts beyond picture boundary": skip.
                        continue;
                    }
                    let (start, end) = Self::slice_range(&starts, i, mb_h);
                    if i == 0 {
                        if end <= start {
                            continue;
                        }
                        pic.decode_rows(&mut br, start, end)?;
                    } else {
                        let mut sbr = BitReader::new(&slices[i - 1].1);
                        let _ = sbr.read_bits(9)?;
                        if sbr.read_flag()? {
                            let hdr = parse_frame_header_adv(
                                &mut sbr,
                                &ctx,
                                false,
                                true,
                                0,
                                FrameCodingMode::Progressive,
                            )?;
                            if hdr.picture_type != fh.picture_type {
                                return Err(Error::InvalidData);
                            }
                            pic.update_header(&hdr)?;
                        }
                        // FFmpeg reparses pic_header_flag slices before the
                        // end_mb_y <= start_mb_y rejection (vc1dec.c:1261-1293
                        // parse, 1311-1314 range skip), so header side effects
                        // persist even when the row range is empty.
                        if end <= start {
                            continue;
                        }
                        pic.decode_rows(&mut sbr, start, end)?;
                    }
                }
                let mut frame = pic.finish(&fh, &ctx, &seq, w, h)?;
                frame.pts = self.cur_pts;
                frame.pkt_dts = self.cur_dts;
                frame.best_effort_timestamp = self.cur_pts;
                frame.duration = self.cur_duration;
                frame.time_base = self.time_base;
                self.store_intra_reference(&frame, w, h)?;
                self.frames.push_back(frame);
            }
            PictureType::P => {
                if fh.p_frame_skipped {
                    if let Some(r) = &self.last_ref {
                        self.frames.push_back(crate::inter::tight_from_ref(r, w, h));
                    }
                    return Ok(());
                }
                if !self.p_supported(&fh, &ctx) {
                    return Ok(());
                }
                let mb_w = (w as usize).div_ceil(16);
                let mb_h2 = (h as usize).div_ceil(16);
                let reference = match &self.last_ref {
                    Some(r) if r.mb_w == mb_w && r.mb_h == mb_h2 => r,
                    _ => {
                        self.unsupported_pictures += 1;
                        return Ok(());
                    }
                };
                let rnd = fh.rnd.unwrap_or(false);
                let mut pic = PPicture::new(&fh, &ctx, &seq, reference, w, h, rnd, &mut self.ic)?;
                for i in 0..=slices.len() {
                    if i > 0 && slices[i - 1].0 >= mb_h {
                        continue;
                    }
                    let (start, end) = Self::slice_range(&starts, i, mb_h);
                    if i == 0 {
                        if end <= start {
                            continue;
                        }
                        pic.decode_rows(&mut br, start, end)?;
                    } else {
                        let mut sbr = BitReader::new(&slices[i - 1].1);
                        let _ = sbr.read_bits(9)?;
                        if sbr.read_flag()? {
                            let hdr = parse_frame_header_adv(
                                &mut sbr,
                                &ctx,
                                false,
                                true,
                                0,
                                FrameCodingMode::Progressive,
                            )?;
                            if hdr.picture_type != fh.picture_type {
                                return Err(Error::InvalidData);
                            }
                            pic.update_header(&hdr, &mut self.ic)?;
                        }
                        // FFmpeg reparses pic_header_flag slices before the
                        // end_mb_y <= start_mb_y rejection (vc1dec.c:1261-1293
                        // parse, 1311-1314 range skip), so header side effects
                        // persist even when the row range is empty.
                        if end <= start {
                            continue;
                        }
                        pic.decode_rows(&mut sbr, start, end)?;
                    }
                }
                let out = pic.finish(&fh, &seq, w, h);
                self.last_ref = Some(out.padded);
                self.frames.push_back(out.frame);
            }
            _ => self.unsupported_pictures += 1,
        }
        Ok(())
    }

    fn parse_packet(&mut self, data: &[u8]) -> Result<()> {
        self.packets_parsed += 1;
        if data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1 {
            // Advanced profile, start-code delimited (vc1dec.c scan loop).
            let segs = split_markers(data);
            let mut i = 0;
            while i < segs.len() {
                let seg = segs[i];
                match seg.code {
                    CODE_SEQHDR => {
                        let raw = unescape_buffer(&data[seg.start..seg.end]);
                        let mut br = BitReader::new(&raw);
                        self.seq = Some(parse_sequence_header(&mut br)?);
                        i += 1;
                    }
                    CODE_ENTRYPOINT => {
                        let raw = unescape_buffer(&data[seg.start..seg.end]);
                        let mut br = BitReader::new(&raw);
                        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
                        self.entry = Some(parse_entry_point(&mut br, &seq)?);
                        i += 1;
                    }
                    CODE_FRAME => {
                        // A FRAME segment starts an AU; following SLICE
                        // segments carry the rest of its MB rows.
                        let mut j = i + 1;
                        while j < segs.len() && segs[j].code == CODE_SLICE {
                            j += 1;
                        }
                        self.decode_au(&segs[i..j], data)?;
                        i = j;
                    }
                    CODE_FIELD => {
                        // Interlaced/field pictures stay clean-unsupported
                        // (vc1dec.c parses the second field with
                        // second_field=1); the header is still parsed so
                        // header errors are unchanged.
                        let raw = unescape_buffer(&data[seg.start..seg.end]);
                        let mut br = BitReader::new(&raw);
                        let (ctx, _, _) = self.frame_context()?;
                        let fh = parse_frame_header_adv(
                            &mut br,
                            &ctx,
                            false,
                            false,
                            0,
                            FrameCodingMode::Progressive,
                        )?;
                        self.last_frame_header = Some(fh);
                        self.unsupported_pictures += 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            Ok(())
        } else {
            // Simple/Main (WMV3): raw frame bits, sequence already parsed
            // from extradata in new(). VC1 without start codes in WVC1
            // interlaced form is not handled (see VC1_M0.md).
            let (ctx, w, h) = self.frame_context()?;
            let mut br = BitReader::new(data);
            let mut fh = parse_frame_header_simple_main(&mut br, &ctx)?;
            self.update_ic_and_rnd(&mut fh, ctx.profile == Profile::Advanced);
            self.last_frame_header = Some(fh.clone());
            match fh.picture_type {
                PictureType::I | PictureType::Bi => self.decode_intra(&mut br, &fh, &ctx, w, h)?,
                PictureType::P => self.decode_p(&mut br, &fh, &ctx, w, h)?,
                _ => self.unsupported_pictures += 1,
            }
            Ok(())
        }
    }
}

impl Decoder for Vc1Decoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            None => Ok(()),
            Some(p) => {
                self.cur_pts = p.pts;
                self.cur_dts = p.dts;
                self.cur_duration = p.duration;
                self.parse_packet(p.data.data())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.frames.pop_front() {
            Some(frame) => Ok(frame),
            // No decoded I/BI frame buffered (more input needed, or the
            // last picture was clean-unsupported in the M2 slice).
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) {
        self.last_frame_header = None;
        self.frames.clear();
    }

    fn descriptor(&self) -> &CodecDescriptor {
        static DESC: CodecDescriptor = CodecDescriptor {
            id: CodecId::Vc1,
            media_type: MediaType::Video,
            name: "vc1",
            long_name: "SMPTE VC-1 video (intra + P; B/interlaced unsupported)",
            properties: CodecProperties::LOSSY,
            profiles: &[],
        };
        &DESC
    }
}

struct Vc1DecoderFactory;
struct Wmv3DecoderFactory;

macro_rules! factory {
    ($name:ident, $id:expr, $label:expr) => {
        impl DecoderFactory for $name {
            fn descriptor(&self) -> &DecoderDescriptor {
                static DESC: DecoderDescriptor = DecoderDescriptor {
                    codec_id: $id,
                    name: $label,
                    long_name: $label,
                    media_type: MediaType::Video,
                    capabilities: CodecCapabilities::empty(),
                    properties: CodecProperties::LOSSY,
                    priority: 100,
                };
                &DESC
            }
            fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
                Ok(Box::new(Vc1Decoder::new(&params)?))
            }
        }
        inventory::submit!(&$name as &dyn DecoderFactory);
    };
}

factory!(Vc1DecoderFactory, CodecId::Vc1, "vc1");
factory!(Wmv3DecoderFactory, CodecId::Wmv3, "wmv3");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BitReader;
    use crate::headers::{parse_entry_point, parse_sequence_header};

    const SA00040_SEQHDR: &[u8] = &[
        0xC2, 0xC0, 0x05, 0x70, 0x47, 0x8A, 0x05, 0x78, 0x11, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02,
        0x20, 0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40,
        0x01, 0xA0,
    ];
    const SA00040_ENTRY0: &[u8] = &[
        0x18, 0x63, 0x43, 0x4B, 0x53, 0x6B, 0x83, 0x8B, 0x9B, 0xAB, 0xBB, 0xD3, 0xDB, 0xEB, 0xF3,
        0xFC, 0x14, 0x2C, 0x44, 0x15, 0xC1, 0x1C, 0x80,
    ];
    // 32-byte header prefix of SA00040 frame 0 (truncated; enough for the
    // frame header, not for MB data).
    const SA00040_FRAME0: &[u8] = &[
        0xC0, 0x8B, 0xFC, 0xFD, 0x9A, 0x6E, 0xBF, 0x9D, 0xE5, 0xD9, 0x1E, 0x6B, 0xFF, 0xE8, 0x7F,
        0x4F, 0xEE, 0x1D, 0x76, 0x1C, 0x71, 0xC7, 0x1C, 0x5C, 0x11, 0xE3, 0x04, 0xE6, 0x2E, 0xE0,
        0x3D, 0xA6,
    ];

    #[test]
    fn empty_row_slice_reparses_header_before_skip() {
        // FFmpeg reparses pic_header_flag slice headers before the
        // end_mb_y <= start_mb_y rejection (vc1dec.c:1261-1293 parse,
        // 1311-1314 range skip). A slice whose row range is empty but
        // whose pic_header_flag is set must therefore still consume and
        // parse the slice header.
        //
        // SA00040 is 176x144 progressive I (mb_h=9). Two slice segments
        // with mby_start=0 and mby_start=9 yield ranges (0,0), (0,0),
        // and a beyond-boundary tail: every slice is skipped. The first
        // SLICE (i==1) has an empty range but carries pic_header_flag=1
        // with a truncated header; the old ordering (skip before parse)
        // would return Ok, the FFmpeg-matching ordering must fail on the
        // header parse.
        let mut br = BitReader::new(SA00040_SEQHDR);
        let seq = parse_sequence_header(&mut br).unwrap();
        let mut ebr = BitReader::new(SA00040_ENTRY0);
        let mut entry = parse_entry_point(&mut ebr, &seq).unwrap();
        // Avoid the sliced+loop_filter clean-unsupported gate; the
        // frame header bitstream is unaffected because Advanced loop
        // filter is carried by the entry point, not the frame header.
        entry.loop_filter = false;

        let mut dec = Vc1Decoder {
            seq: Some(seq),
            entry: Some(entry),
            cur_pts: NOPTS_VALUE,
            cur_dts: NOPTS_VALUE,
            cur_duration: 0,
            ..Vc1Decoder::default()
        };

        // Build one buffer containing FRAME + SLICE0 + SLICE1 payloads.
        let frame_off = 0usize;
        let mut data = SA00040_FRAME0.to_vec();
        let slice0_off = data.len();
        // mby_start=0 (9 bits) + pic_header_flag=1 + 6 zero pad bits = 0x00 0x80
        data.extend_from_slice(&[0x00, 0x80]);
        let slice1_off = data.len();
        // mby_start=9 (9 bits) + pic_header_flag=0 + 6 zero pad bits = 0x04 0x80
        data.extend_from_slice(&[0x04, 0x80]);

        let segs = [
            Segment {
                code: CODE_FRAME,
                start: frame_off,
                end: slice0_off,
            },
            Segment {
                code: CODE_SLICE,
                start: slice0_off,
                end: slice1_off,
            },
            Segment {
                code: CODE_SLICE,
                start: slice1_off,
                end: data.len(),
            },
        ];

        let err = dec.decode_au(&segs, &data).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData),
            "empty-range slice must still parse its pic_header_flag header: {err:?}"
        );
    }
}
