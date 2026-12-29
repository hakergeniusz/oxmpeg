//! VC-1 / WMV3 decoder: headers, intra pictures and P pictures.
//!
//! `send_packet()` parses sequence headers, entry points and frame
//! headers from Annex-B style start codes (Advanced profile / `vc1`
//! codec) or from extradata + raw frame bits (Simple/Main profile /
//! `wmv3` codec). Progressive I/BI pictures are decoded to
//! `Yuv420p` frames (bitplanes, MB/block VLC, DC/AC prediction, 8x8
//! integer transform, overlap smoothing, and the in-loop deblocking
//! filter when entry/sequence `loop_filter` is set) and queued for
//! `receive_frame()`. Everything else - P/B pictures, interlaced or
//! field pictures, sliced pictures, intrax8 (`x8_type`), the Simple/Main
//! non-fasttx simple-IDCT path and range mapping - is
//! clean-unsupported: no frame is queued and
//! no pixels are fabricated, so `receive_frame()` returns
//! `Error::Again` for those pictures. P pictures decode through
//! `inter::decode_p_frame` with the previous picture as reference.
//! This mirrors FFmpeg's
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
use crate::inter::{IntensityState, RefFrame, decode_b, decode_p_frame, ref_from_frame};
use crate::startcode::{
    CODE_ENTRYPOINT, CODE_FIELD, CODE_FRAME, CODE_SEQHDR, CODE_SLICE, split_markers,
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
    /// Next decoded reference picture (for B motion compensation).
    #[allow(dead_code)]
    next_ref: Option<RefFrame>,
    /// Intensity-compensation LUT chain (`vc1.c` last/next/curr).
    ic: IntensityState,
    /// Persistent RND flag for Simple/Main (Advanced reads it per picture).
    simple_rnd: bool,
    /// Whether B-frames are allowed (max_b_frames > 0).
    #[allow(dead_code)]
    low_delay: bool,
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

    fn parse_packet(&mut self, data: &[u8]) -> Result<()> {
        self.packets_parsed += 1;
        if data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1 {
            // Advanced profile, start-code delimited (vc1dec.c scan loop).
            let segs = split_markers(data);
            for (seg_idx, seg) in segs.iter().enumerate() {
                let raw = unescape_buffer(&data[seg.start..seg.end]);
                let mut br = BitReader::new(&raw);
                match seg.code {
                    CODE_SEQHDR => {
                        self.seq = Some(parse_sequence_header(&mut br)?);
                    }
                    CODE_ENTRYPOINT => {
                        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
                        self.entry = Some(parse_entry_point(&mut br, &seq)?);
                    }
                    CODE_FRAME | CODE_FIELD => {
                        let (ctx, w, h) = self.frame_context()?;
                        let fh = parse_frame_header_adv(
                            &mut br,
                            &ctx,
                            false,
                            false,
                            0,
                            FrameCodingMode::Progressive,
                        )?;
                        let mut fh = fh;
                        self.update_ic_and_rnd(&mut fh, ctx.profile == Profile::Advanced);
                        self.last_frame_header = Some(fh.clone());
                        // Sliced Advanced pictures (FRAME followed by
                        // SLICE segments in the same AU) are not decoded
                        // yet: FFmpeg collects the slices and decodes
                        // per MB-row range, re-parsing the picture
                        // header at pic_header_flag slices (vc1dec.c).
                        // Skip cleanly instead of decoding the FRAME
                        // segment as if it held the whole picture.
                        // CODE_FIELD segments carry the second field of
                        // an interlaced picture; parsing it as a
                        // progressive frame header misreads the field
                        // bits (vc1dec.c parses it with second_field=1).
                        // Field pictures stay clean-unsupported like the
                        // first field; the header above is still parsed
                        // so header errors are unchanged.
                        let skip_decode = seg.code == CODE_FIELD
                            || segs.get(seg_idx + 1).is_some_and(|s| s.code == CODE_SLICE);
                        if skip_decode {
                            self.unsupported_pictures += 1;
                        } else {
                            let seq = self.seq.clone().ok_or(Error::InvalidData)?;
                            match fh.picture_type {
                                PictureType::I | PictureType::Bi => {
                                    self.decode_intra(&mut br, &fh, &ctx, w, h)?
                                }
                                PictureType::P => self.decode_p(&mut br, &fh, &ctx, w, h)?,
                                PictureType::B => {
                                    let Some(ref reference) = self.last_ref else {
                                        self.unsupported_pictures += 1;
                                        return Ok(());
                                    };
                                    let rnd = fh.rnd.unwrap_or(false);
                                    let out = decode_b(
                                        &mut br,
                                        &fh,
                                        &ctx,
                                        &seq,
                                        reference,
                                        w,
                                        h,
                                        rnd,
                                        &mut self.ic,
                                    )?;
                                    self.last_ref = Some(out.padded);
                                    self.frames.push_back(out.frame);
                                }
                                _ => self.unsupported_pictures += 1,
                            }
                        }
                    }
                    _ => {}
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
                PictureType::B => {
                    let Some(ref reference) = self.last_ref else {
                        self.unsupported_pictures += 1;
                        return Ok(());
                    };
                    let rnd = fh.rnd.unwrap_or(false);
                    let out = decode_b(
                        &mut br,
                        &fh,
                        &ctx,
                        &self.seq.as_ref().ok_or(Error::InvalidData)?.clone(),
                        reference,
                        w,
                        h,
                        rnd,
                        &mut self.ic,
                    )?;
                    self.last_ref = Some(out.padded);
                    self.frames.push_back(out.frame);
                }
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
