//! Native HEVC decoder: NAL processing, slice/CTU control flow, DPB output.
//!
//! FFmpeg reference: `libavcodec/hevc/hevcdec.c`
//! (`decode_nal_units`, `decode_slice`, `decode_slice_data`,
//! `hls_decode_entry`, `hls_coding_quadtree`, `hls_coding_unit`,
//! `hls_prediction_unit`, `hls_transform_tree`, `hls_transform_unit`).

use std::collections::VecDeque;

use tracing::trace;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_codec_hevc_cabac::{Cabac, InterPredIdc, PartMode, ScanType};
use oxmpeg_codec_hevc_dsp as dsp;
use oxmpeg_codec_hevc_dsp::sao::{SaoParams, SaoType};
use oxmpeg_codec_hevc_ps::{
    BitReader, L0, L1, NalUnitType, ParamSets, Pps, SliceHeader, SliceType, Sps, annex_b_split,
    ebsp_to_rbsp, parse_nal_header,
};
use oxmpeg_codec_hevc_refs::{
    Dpb, FrameRef, FrameRpsParams, Mv, MvField, MvFieldTable, MvpParams, NeighbourAvailability,
    NeighbourCtbFlags, NewRefParams, PredFlag, RefGeometry, RefPicList, SliceRplParams,
    TemporalCtx, luma_mv_merge_mode, luma_mv_mvp_mode, slice_rpl,
};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane, PictureType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::{CodecId, Error, MediaType, Result};

use crate::filter::{boundary_strengths, filter_picture, filter_picture_partial};
use crate::intra::{IntraState, intra_defaults, intra_predict_tu, intra_prediction_unit};
use crate::picture::{Picture, PictureStore};

/// Snapshot of CABAC context models shared between WPP rows (FFmpeg's
/// `common_cabac_state`).
type CabacStates = (
    [u8; oxmpeg_codec_hevc_cabac::HEVC_CONTEXTS],
    [u8; oxmpeg_codec_hevc_cabac::HEVC_STAT_COEFFS],
);

/// The native HEVC decoder.
pub struct HevcDecoder {
    params: CodecParameters,
    descriptor: CodecDescriptor,
    ps: ParamSets,
    dpb: Dpb,
    pictures: PictureStore,
    output_queue: VecDeque<FrameRef>,
    draining: bool,
    nal_length_size: usize,
    poc_tid0: i32,
    last_eos: bool,
    /// 8.3.1: RASL pictures associated with this IRAP are not output
    /// (FFmpeg `no_rasl_output_flag`).
    no_rasl_output_flag: bool,
    /// FFmpeg `skipping_frame`: the first slice of this picture was skipped,
    /// so the remaining slices are dropped before parsing.
    skipping_frame: bool,
    eos: bool,
    slice_initialized: bool,
    cur_ref: Option<FrameRef>,
    pts: i64,
    /// SPS that started the most recent picture. Compared by value so an
    /// SPS re-sent under the same id still forces a new sequence (FFmpeg
    /// compares object identity with `l->sps != sps`).
    last_sps: Option<Sps>,
    /// Filter parameters from the last decoded slice of the current picture.
    filter_pps: Option<Pps>,
    filter_sps: Option<Sps>,
    /// FFmpeg's `lc->sub.cabac_state`: context models carried across the
    /// slice segments of one picture.
    sub_cabac: Option<CabacStates>,
    /// FFmpeg's `s->cabac` (`common_cabac_state`): models saved after the
    /// second CTB of a WPP row and loaded at the next row start.
    common_cabac: Option<CabacStates>,
    /// Last parsed slice segment header (FFmpeg's persistent `s->sh`), used
    /// to inherit the fields a dependent segment does not code.
    last_sh: Option<SliceHeader>,
    /// Intra prediction neighbour state (FFmpeg's `l->tab_ipm`): it belongs
    /// to the picture, not to one slice segment.
    intra: Option<IntraState>,
    /// FFmpeg's `lc->sub.qp_y`: QP carried across the slice segments of a
    /// picture when cu_qp_delta is enabled.
    sub_qp_y: i32,
    /// FFmpeg's `lc->sub.qPy_pred`: QP prediction state, also persistent.
    sub_qpy_pred: i32,
    /// FFmpeg's `s->slice_idx`: RPL index of the current slice segment.
    slice_idx: usize,
    /// FFmpeg's `s->collocated_ref`, carried across dependent segments.
    slice_collocated: Option<FrameRef>,
    /// `nuh_layer_id` decoded by this instance: 0 for the base layer, 1 for
    /// the auxiliary (alpha) layer sub-decoder.
    layer_id: u8,
    /// Sub-decoder for the auxiliary alpha layer of a two-layer stream,
    /// created on the first NAL that belongs to it.
    sub: Option<Box<HevcDecoder>>,
    /// Alpha-layer frames drained from `sub`, in output order, waiting to be
    /// paired with the base-layer frame at the same position.
    alpha_out: VecDeque<Frame>,
}

/// `ff_hevc_is_hvcc()` from hevc.h: distinguish an ISO/IEC 14496-15 hvcC
/// configuration record from an Annex B stream. The PS crate keeps its own
/// copy private, so the check is repeated here.
fn is_hvcc(data: &[u8]) -> bool {
    data.len() >= 23 && (data[0] == 1 || (data[0] == 0 && (data[1] != 0 || data[2] > 1)))
}

impl HevcDecoder {
    /// Construct a decoder from stream parameters.
    pub fn new(params: CodecParameters) -> Result<Self> {
        let mut ps = ParamSets::new();
        let mut nal_length_size = 0usize;
        if !params.extradata.is_empty() {
            ps.decode_extradata(&params.extradata)?;
            if is_hvcc(&params.extradata) {
                nal_length_size = ((params.extradata[21] & 3) as usize) + 1;
            }
        }
        Ok(Self {
            params,
            descriptor: CodecDescriptor {
                id: CodecId::Hevc,
                media_type: MediaType::Video,
                name: "hevc",
                long_name: "HEVC / H.265 (native)",
                properties: CodecProperties::LOSSY.union(CodecProperties::REORDER),
                profiles: &[],
            },
            ps,
            dpb: Dpb::default(),
            pictures: PictureStore::default(),
            output_queue: VecDeque::new(),
            draining: false,
            nal_length_size,
            poc_tid0: 0,
            // FFmpeg's hevc_decode_init() starts with s->eos = 1, so the
            // first packet sees last_eos = 1 and the first IRAP behaves as if
            // it followed an EOS.
            last_eos: false,
            eos: true,
            no_rasl_output_flag: false,
            skipping_frame: false,
            slice_initialized: false,
            cur_ref: None,
            pts: 0,
            last_sps: None,
            filter_pps: None,
            filter_sps: None,
            sub_cabac: None,
            common_cabac: None,
            last_sh: None,
            intra: None,
            sub_qp_y: 0,
            sub_qpy_pred: 0,
            slice_idx: 0,
            slice_collocated: None,
            layer_id: 0,
            sub: None,
            alpha_out: VecDeque::new(),
        })
    }

    /// Feed one packet (an access unit in HEVC) through the decoder.
    fn decode_packet(&mut self, data: &[u8], pts: i64) -> Result<()> {
        self.pts = pts;
        self.last_eos = self.eos;
        self.eos = false;
        self.slice_initialized = false;

        let nals = self.split_nals(data).map_err(|e| {
            trace!(error = ?e, packet_len = data.len(), "HEVC split_nals failed");
            e
        })?;
        trace!(
            packet_len = data.len(),
            pts,
            nal_count = nals.len(),
            "HEVC decode_packet start"
        );
        // EOS/EOB flags within this packet.
        let mut eos_at_start = true;
        for nal in &nals {
            if let Ok((h, _)) = parse_nal_header(nal) {
                if matches!(h.nal_unit_type, NalUnitType::EosNut | NalUnitType::EobNut) {
                    if eos_at_start {
                        self.last_eos = true;
                    } else {
                        self.eos = true;
                    }
                } else {
                    eos_at_start = false;
                }
            }
        }

        // A NAL of a higher layer: this instance is the base layer and a
        // sub-decoder handles the auxiliary layer (alpha video).
        let mut other_layer = false;
        for nal in nals {
            let (header, ebsp) = match parse_nal_header(nal) {
                Ok(v) => v,
                Err(e) => {
                    // FFmpeg's h2645_parse drops a NALU whose header cannot
                    // be parsed ("Failed to parse header of NALU ... Skipping
                    // NALU") and keeps processing the rest of the packet.
                    trace!(error = ?e, nal_len = nal.len(), "HEVC parse_nal_header failed");
                    continue;
                }
            };
            trace!(nal_type = ?header.nal_unit_type, nuh_layer_id = header.nuh_layer_id, nal_len = nal.len(), "HEVC nal");
            let rbsp = ebsp_to_rbsp(ebsp);
            if header.nuh_layer_id > self.layer_id {
                other_layer = true;
            }
            match header.nal_unit_type {
                NalUnitType::Vps | NalUnitType::Sps | NalUnitType::Pps
                    if header.nuh_layer_id <= self.layer_id =>
                {
                    if let Err(e) = self.ps.decode_nal(nal) {
                        // FFmpeg logs and keeps going when a parameter set
                        // cannot be parsed yet (e.g. a PPS that precedes its
                        // SPS in the stream, as in RPS_C_ericsson_5).
                        trace!(
                            nal_type = ?header.nal_unit_type,
                            nuh_layer_id = header.nuh_layer_id,
                            error = ?e,
                            "HEVC parameter set decode failed"
                        );
                    }
                }
                t if t.is_vcl() && header.nuh_layer_id == self.layer_id => {
                    if let Err(e) =
                        self.decode_slice(&rbsp, header.nal_unit_type, header.nuh_temporal_id_plus1)
                    {
                        trace!(error = ?e, nal_type = ?t, "HEVC decode_slice failed");
                        // FFmpeg's decode_nal_unit() fail path: an
                        // undecodable NALU (AVERROR_INVALIDDATA without
                        // AV_EF_EXPLODE) is skipped and the remaining NAL
                        // units of the packet are still processed. Other
                        // errors abort the packet.
                        if !matches!(e, Error::InvalidData) {
                            return Err(e);
                        }
                    }
                }
                _ => {}
            }
        }
        // Layer 1 (alpha) NALs get their own decode context, exactly like
        // FFmpeg's per-layer HEVCLayerContext. The sub-decoder re-parses the
        // packet and only consumes its own layer's NALs (plus parameter sets).
        if other_layer && self.layer_id == 0 && self.has_alpha_layer() {
            if self.sub.is_none() {
                let mut sub = HevcDecoder::new(self.params.clone())?;
                sub.layer_id = 1;
                self.sub = Some(Box::new(sub));
            }
            if let Some(sub) = self.sub.as_mut() {
                sub.decode_packet(data, pts)?;
            }
            self.pump_sub()?;
        }
        self.finish_frame().map_err(|e| {
            trace!(error = ?e, "HEVC finish_frame failed");
            e
        })?;
        trace!("HEVC decode_packet ok");
        Ok(())
    }

    /// FFmpeg's `hevc_decode_extradata()` for AV_PKT_DATA_NEW_EXTRADATA:
    /// re-parse the parameter sets and adopt the NAL length size of hvcC.
    fn update_extradata(&mut self, data: &[u8]) -> Result<()> {
        self.ps.decode_extradata(data)?;
        if is_hvcc(data) {
            self.nal_length_size = ((data[21] & 3) as usize) + 1;
        }
        Ok(())
    }

    fn split_nals<'a>(&self, data: &'a [u8]) -> Result<Vec<&'a [u8]>> {
        if self.nal_length_size == 0 {
            Ok(annex_b_split(data))
        } else {
            let n = self.nal_length_size;
            if n > 4 {
                return Err(Error::InvalidData);
            }
            let mut out = Vec::new();
            let mut pos = 0usize;
            while pos + n <= data.len() {
                let mut len = 0usize;
                for &b in &data[pos..pos + n] {
                    len = (len << 8) | b as usize;
                }
                pos += n;
                if len == 0 || pos + len > data.len() {
                    return Err(Error::InvalidData);
                }
                out.push(&data[pos..pos + len]);
                pos += len;
            }
            Ok(out)
        }
    }

    /// Parse and decode one VCL NAL.
    fn decode_slice(&mut self, rbsp: &[u8], nal_type: NalUnitType, tid_plus1: u8) -> Result<()> {
        // Peek the PPS id (first_slice flag, optional IRAP flag, then ue(v)).
        let mut br = BitReader::new(rbsp);
        let first_slice = br.read_flag()?;
        // FFmpeg drops the remaining slices of a picture whose first slice
        // was skipped, before parsing anything else (hevcdec.c:4455).
        if self.skipping_frame && !first_slice {
            return Ok(());
        }
        if nal_type.is_irap() {
            let _ = br.read_flag()?; // no_output_of_prior_pics_flag
        }
        let pps_id = br.read_ue()?;
        let pps = self
            .ps
            .pps_list
            .get(pps_id as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidData)?
            .clone();
        let sps_id = pps.sps_id;
        let sps = self
            .ps
            .sps_list
            .get(sps_id as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidData)?
            .clone();
        let header = oxmpeg_codec_hevc_ps::NalUnitHeader {
            forbidden_zero_bit: false,
            nal_unit_type: nal_type,
            nuh_layer_id: 0,
            nuh_temporal_id_plus1: tid_plus1,
        };
        let sh = self.ps.parse_slice_header(
            rbsp,
            pps_id,
            header,
            oxmpeg_codec_hevc_ps::SliceHeaderParams {
                poc_tid0: self.poc_tid0,
                last_eos: self.last_eos,
                slice_initialized: self.slice_initialized,
                prev_sh: self.last_sh.as_ref(),
            },
        )
        .map_err(|e| {
            trace!(error = ?e, pps_id, sps_id, nal_type = ?nal_type, "HEVC parse_slice_header failed");
            e
        })?;
        trace!(
            pps_id,
            sps_id,
            poc = sh.poc,
            first_slice,
            pic_output = sh.pic_output_flag,
            no_output = sh.no_output_of_prior_pics_flag,
            nal_type = ?nal_type,
            "HEVC slice header"
        );
        self.last_sh = Some(sh.clone());

        // FFmpeg's hevc_frame_start(): IDR/BLA, and a CRA that follows an
        // EOS, make the associated RASL pictures non-output (8.3.1).
        if first_slice && nal_type.is_irap() {
            self.no_rasl_output_flag = nal_type.is_idr()
                || matches!(
                    nal_type,
                    NalUnitType::BlaWLp | NalUnitType::BlaWRadl | NalUnitType::BlaNLp
                )
                || (nal_type == NalUnitType::CraNut && self.last_eos);
        }
        if matches!(nal_type, NalUnitType::RaslN | NalUnitType::RaslR) && self.no_rasl_output_flag {
            // FFmpeg skips these pictures completely (hevcdec.c:4468): no
            // frame is started, decoded or output.
            self.skipping_frame = true;
            return Ok(());
        }
        self.skipping_frame = false;

        if first_slice {
            if let Some(open) = self.cur_ref {
                // A packet may carry several access units: a raw Annex B
                // stream fed as one packet, like the CLI tests do. A first
                // slice with a different POC starts the next AU, so finish
                // the open picture and decode this one. A first slice that
                // repeats the open picture's POC is the damaged-stream case
                // FFmpeg rejects ("Two slices reporting being the first in
                // the same frame", hevcdec.c:4499): skip this NALU and keep
                // the open picture, which finishes at the end of the packet.
                if open.poc == sh.poc {
                    return Err(Error::InvalidData);
                }
                self.finish_frame()?;
            }
            self.start_frame(&sh, &sps, sps_id, nal_type).map_err(|e| {
                trace!(error = ?e, pps_id, sps_id, poc = sh.poc, "HEVC start_frame failed");
                e
            })?;
        } else if self.cur_ref.is_none() {
            return Err(Error::InvalidData);
        }
        // FFmpeg hevcdec.c:3887: each independent segment gets its own RPL
        // entry; dependent segments share the previous one.
        if !first_slice && !sh.dependent_slice_segment_flag {
            self.slice_idx += 1;
        }

        // Remember filter parameters before decoding: a slice that fails
        // still leaves its already-decoded CTBs in the picture, and they are
        // filtered with this picture's PPS/SPS (FFmpeg filters per CTB).
        self.filter_pps = Some(pps.clone());
        self.filter_sps = Some(sps.clone());
        if let Err(e) = self.decode_slice_data(rbsp, &sh, &sps, &pps) {
            trace!(error = ?e, pps_id, sps_id, poc = sh.poc, "HEVC decode_slice_data failed");
            // FFmpeg filters each CTB right after decoding it, so a slice
            // abandoned mid-picture leaves only the already-filtered CTBs
            // filtered. Remember the picture is incomplete so finish_frame
            // replays that schedule instead of filtering everything.
            if let Some(pic) = self.cur_ref.and_then(|h| self.pictures.get_mut(h)) {
                pic.had_error = true;
            }
            return Err(e);
        }
        self.slice_initialized = true;

        // 8.3.1: prevTid0Pic update.
        let temporal_id = tid_plus1.saturating_sub(1);
        if temporal_id == 0
            && !matches!(
                nal_type,
                NalUnitType::TrailN
                    | NalUnitType::TsaN
                    | NalUnitType::StsaN
                    | NalUnitType::RadlN
                    | NalUnitType::RadlR
                    | NalUnitType::RaslN
                    | NalUnitType::RaslR
            )
        {
            self.poc_tid0 = sh.poc;
        }
        Ok(())
    }

    /// Begin a new picture (FFmpeg's `hevc_frame_start`).
    fn start_frame(
        &mut self,
        sh: &SliceHeader,
        sps: &Sps,
        sps_id: u32,
        nal_type: NalUnitType,
    ) -> Result<()> {
        // A new picture: the CABAC continuation state of the previous one is
        // never read (every picture starts with an independent segment).
        self.sub_cabac = None;
        self.common_cabac = None;
        self.intra = None;
        self.slice_idx = 0;
        self.slice_collocated = None;
        // FFmpeg's hevc_frame_start: a new sequence begins at an IDR/BLA
        // picture (or after an end-of-sequence). Only then are all pending
        // output frames drained (output_frames(0, 0, no_output_flag)).
        // A changed SPS object also starts a new sequence (see the
        // `l->sps != sps` branch below).
        let sps_changed = self.last_sps.as_ref() != Some(sps);
        let new_sequence = nal_type.is_idr()
            || matches!(
                nal_type,
                NalUnitType::BlaWLp | NalUnitType::BlaWRadl | NalUnitType::BlaNLp
            )
            || self.last_eos
            || sps_changed;
        // FFmpeg clears the reference flags only for an IDR picture or a
        // changed SPS (hevc_frame_start: IS_IDR / l->sps != sps), not for
        // every new sequence: a packet opening the stream (last_eos = 1)
        // must keep the references of its own earlier pictures.
        if sps_changed {
            self.dpb.clear_refs();
            self.last_sps = Some(sps.clone());
        }
        if nal_type.is_idr() {
            self.dpb.clear_refs();
        }
        if new_sequence {
            self.flush_outputs(sh.no_output_of_prior_pics_flag)?;
        }

        trace!(
            sps_id,
            sps_w = sps.width,
            sps_h = sps.height,
            sps_bit_depth = sps.bit_depth,
            sps_chroma = sps.chroma_format_idc,
            pps_id = sh.pps_id,
            poc = sh.poc,
            "HEVC start_frame"
        );
        let min_cb_width = sps.min_cb_width as usize;
        let min_cb_height = sps.min_cb_height as usize;
        let mut empty_mvf = MvFieldTable::new(min_cb_width, min_cb_height);
        let slot = self.dpb.set_new_ref(NewRefParams {
            poc: sh.poc,
            pic_output_flag: sh.pic_output_flag,
            is_irap: nal_type.is_irap(),
            is_recovering: false,
            recovery_poc: i32::MAX,
            output_corrupt: false,
            show_all: false,
            tab_mvf: std::mem::take(&mut empty_mvf),
        })?;
        let handle = {
            let f = self.dpb.frame(slot).ok_or(Error::Bug)?;
            FrameRef::new(slot, f.id, f.poc)
        };
        let mut picture = Picture::new(
            sh.poc,
            sps.width as usize,
            sps.height as usize,
            sps.bit_depth as u8,
            sps.chroma_format_idc,
            min_cb_width,
            min_cb_height,
            sps.min_tb_width as usize,
            sps.min_tb_height as usize,
            sps.min_pu_width as usize,
            sps.min_pu_height as usize,
            sps.ctb_size as usize,
        );
        // Output must use this picture's own SPS (FFmpeg `cur_frame->pps->sps`).
        picture.crop = (
            sps.output_window.left_offset,
            sps.output_window.top_offset,
            sps.output_window.right_offset,
            sps.output_window.bottom_offset,
        );
        picture.pix_fmt = sps.pix_fmt;
        picture.pts = self.pts;
        self.pictures.insert(handle, picture);
        // Initialise deblock parameters for every CTB from the slice header.
        if let Some(frame) = self.dpb.frame_mut(slot) {
            frame.rpl_tab = vec![0; sps.ctb_size as usize];
            frame.rpl.resize(1, [RefPicList::default(); 2]);
        }
        if let Some(pic) = self.pictures.get_mut(handle) {
            for v in pic.deblock_tc.iter_mut() {
                *v = sh.tc_offset;
            }
            for v in pic.deblock_beta.iter_mut() {
                *v = sh.beta_offset;
            }
            for v in pic.filter_slice_edges.iter_mut() {
                *v = sh.slice_loop_filter_across_slices_enabled_flag;
            }
        }
        self.cur_ref = Some(handle);

        // Apply the reference picture set (FFmpeg's ff_hevc_frame_rps).
        let params = FrameRpsParams {
            sh,
            nal_unit_type: nal_type,
            poc: sh.poc,
            log2_max_poc_lsb: sps.log2_max_poc_lsb,
            recovery_poc: i32::MAX,
            output_corrupt: false,
            show_all: false,
            inter_layer_poc: None,
        };
        if let Err(e) = self.dpb.frame_rps(&params) {
            trace!(error = ?e, "frame_rps failed");
        }

        // Output frames in POC order.
        let max_output = sps
            .temporal_layer
            .get(sps.max_sub_layers.saturating_sub(1))
            .map_or(0, |t| t.num_reorder_pics as usize);
        let max_dpb = sps
            .temporal_layer
            .get(sps.max_sub_layers.saturating_sub(1))
            .map_or(16, |t| t.max_dec_pic_buffering as usize);
        self.emit_outputs(max_output, max_dpb)?;
        Ok(())
    }

    fn flush_outputs(&mut self, discard: bool) -> Result<()> {
        let handles = self.dpb.output_frames(0, 0, discard)?;
        trace!(n = handles.len(), discard, "HEVC flush_outputs");
        self.output_queue.extend(handles);
        Ok(())
    }

    fn emit_outputs(&mut self, max_output: usize, max_dpb: usize) -> Result<()> {
        let handles = self.dpb.output_frames(max_output, max_dpb, false)?;
        trace!(n = handles.len(), max_output, max_dpb, "HEVC emit_outputs");
        self.output_queue.extend(handles);
        Ok(())
    }

    /// FFmpeg's `ff_hevc_is_alpha_video()`: a two-layer VPS whose second layer
    /// is an auxiliary layer (alpha), not a second view. Multiview streams
    /// also code two layers but keep only the base view's output.
    fn has_alpha_layer(&self) -> bool {
        self.ps.vps_list.iter().flatten().any(|vps| {
            vps.extension.as_ref().is_some_and(|ext| {
                ext.nb_layers == 2
                    && ext.layer_id_in_nuh[1] != 0
                    && ext.scalability_mask_flag & 0x1000 != 0
            })
        })
    }

    /// Move every available frame out of the alpha sub-decoder into the
    /// pairing queue. The two layers have the same picture sequence, so the
    /// k-th alpha output belongs to the k-th base output.
    fn pump_sub(&mut self) -> Result<()> {
        let mut frames = Vec::new();
        if let Some(sub) = self.sub.as_mut() {
            loop {
                match sub.receive_frame() {
                    Ok(f) => frames.push(f),
                    Err(Error::Again) | Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
        }
        self.alpha_out.extend(frames);
        Ok(())
    }

    /// Finish the current picture: filters plus final DPB bookkeeping.
    fn finish_frame(&mut self) -> Result<()> {
        let Some(handle) = self.cur_ref else {
            return Ok(());
        };
        self.cur_ref = None;
        if let (Some(pps), Some(sps)) = (self.filter_pps.take(), self.filter_sps.take()) {
            // FFmpeg derives deblock boundary strengths from the slice RPL
            // stored on the decoded frame, not the raw reference indices.
            let rpl = self
                .dpb
                .frame(handle.slot)
                .and_then(|f| f.rpl.first().copied())
                .unwrap_or_default();
            if let Some(pic) = self.pictures.get_mut(handle) {
                if pic.had_error {
                    // FFmpeg filters per CTB during decode; an abandoned
                    // slice leaves only a prefix filtered. Replay that
                    // schedule instead of filtering the whole picture.
                    filter_picture_partial(pic, &sps, &pps, &rpl)?;
                } else {
                    filter_picture(pic, &sps, &pps, &rpl)?;
                }
            }
        }
        Ok(())
    }

    /// Decode the slice data (CABAC + CTU loop), FFmpeg's `decode_slice_data`.
    fn decode_slice_data(
        &mut self,
        rbsp: &[u8],
        sh: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
    ) -> Result<()> {
        let handle = self.cur_ref.ok_or(Error::Bug)?;
        let start_ctb = sh.slice_ctb_addr_rs as usize;
        let slice_idx = self.slice_idx;

        // Build reference lists for inter slices (FFmpeg's ff_hevc_slice_rpl).
        // FFmpeg only runs it for independent segments; dependent segments
        // inherit the previous segment's list and collocated picture.
        let mut rpl = [RefPicList::default(), RefPicList::default()];
        let mut collocated = self.slice_collocated;
        if sh.slice_type != SliceType::I && !sh.dependent_slice_segment_flag {
            let params = SliceRplParams {
                sh,
                pps_curr_pic_ref_enabled_flag: pps.pps_curr_pic_ref_enabled_flag,
                log2_ctb_size: sps.log2_ctb_size,
                ctb_width: sps.ctb_width as usize,
                ctb_count: sps.ctb_size as usize,
                ctb_addr_rs_to_ts: &pps.tile.ctb_addr_rs_to_ts,
                slice_segment_addr: sh.slice_segment_addr,
                slice_idx,
            };
            let slot = handle.slot;
            let rps = self.dpb.rps;
            if let Some(frame) = self.dpb.frame_mut(slot) {
                if frame.nb_rpl_elems() <= slice_idx {
                    frame.rpl.resize(slice_idx + 1, [RefPicList::default(); 2]);
                }
                collocated = match slice_rpl(frame, &rps, &params) {
                    Ok(c) => c,
                    Err(e) => {
                        trace!(error = ?e, "slice_rpl failed");
                        return Err(e);
                    }
                };
            }
            self.slice_collocated = collocated;
        }
        if let Some(frame) = self.dpb.frame(handle.slot)
            && let Some(r) = frame.rpl.get(slice_idx)
        {
            rpl = *r;
        }

        let geo = RefGeometry::from_ps(sps, pps);
        let data_offset = sh.data_offset.min(rbsp.len());
        let slice_data = &rbsp[data_offset..];
        trace!(
            data_offset,
            slice_len = slice_data.len(),
            entry_offsets = sh.num_entry_point_offsets,
            slice_addr = sh.slice_ctb_addr_rs,
            tiles = pps.tiles_enabled_flag,
            wpp = pps.entropy_coding_sync_enabled_flag,
            tile_cols = pps.num_tile_columns,
            tile_rows = pps.num_tile_rows,
            "HEVC slice data"
        );
        let start_ts = pps
            .tile
            .ctb_addr_rs_to_ts
            .get(start_ctb)
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let tile_changed = pps.tiles_enabled_flag
            && start_ts > 0
            && pps.tile.tile_id.get(start_ts) != pps.tile.tile_id.get(start_ts - 1);
        let mut cabac = match Cabac::new(slice_data) {
            Ok(c) => c,
            Err(e) => {
                trace!(error = ?e, slice_len = slice_data.len(), "cabac init failed");
                return Err(e);
            }
        };
        // FFmpeg's ff_hevc_cabac_init() at the first CTB of a slice segment:
        // an independent segment (or a tile change) re-initialises the
        // context models, a dependent segment keeps the ones left by the
        // previous segment.
        if !sh.dependent_slice_segment_flag || tile_changed {
            cabac.init_state_from_slice(sh);
        } else if let Some((states, stat_coeff)) = self.sub_cabac {
            cabac.load_states(states, stat_coeff);
        }
        if !sh.first_slice_in_pic_flag
            && pps.entropy_coding_sync_enabled_flag
            && start_ts.is_multiple_of(sps.ctb_width as usize)
        {
            if sps.ctb_width == 1 {
                cabac.init_state_from_slice(sh);
            } else if sh.dependent_slice_segment_flag
                && let Some((states, stat_coeff)) = self.common_cabac
            {
                cabac.load_states(states, stat_coeff);
            } else if sps.ctb_width != 1 {
                // Unconditional load for CTB row boundaries when ctb_width > 1
                if let Some((states, stat_coeff)) = self.common_cabac {
                    cabac.load_states(states, stat_coeff);
                } else {
                    // fallback: reinitialize state
                    cabac.init_state_from_slice(sh);
                }
            }
        }

        let intra_state = self.intra.take().unwrap_or_else(|| {
            IntraState::new(sps.min_pu_width as usize, sps.min_pu_height as usize)
        });
        // Temporarily remove the current picture from the store so it can be
        // borrowed mutably while the store is borrowed for reference frames.
        let mut picture = self.pictures.remove(handle).ok_or(Error::Bug)?;
        // FFmpeg's init_slice_rpl() maps every CTB of this slice segment to the
        // segment's RPL (`frame->rpl_tab`); deblocking across slice edges reads
        // each side's list through it.
        for ts in start_ts..sps.ctb_size as usize {
            if let Some(&rs) = pps.tile.ctb_addr_ts_to_rs.get(ts)
                && let Some(slot) = picture.tab_rpl.get_mut(rs.max(0) as usize)
            {
                *slot = rpl;
            }
        }
        let mut decoder = CtuDecoder {
            sps,
            pps,
            sh,
            geo: &geo,
            pic: &mut picture,
            intra: intra_state,
            cabac: &mut cabac,
            slice_data,
            wpp_states: self.common_cabac,
            dpb: &self.dpb,
            pictures: &self.pictures,
            rpl,
            collocated,
            qp_y: if pps.cu_qp_delta_enabled_flag {
                self.sub_qp_y
            } else {
                sh.slice_qp
            },
            q_py_pred: self.sub_qpy_pred,
            // FFmpeg re-opens the substream (and thus first_qp_group) at
            // every tile change, even for a dependent slice segment; within
            // one tile a dependent segment keeps the running QP state.
            first_qp_group: !sh.dependent_slice_segment_flag || tile_changed,
            cu_qp_delta: 0,
            is_cu_qp_delta_coded: false,
            is_cu_chroma_qp_offset_coded: false,
            cu_qp_offset_cb: 0,
            cu_qp_offset_cr: 0,
            slice_start_ts: start_ts,
            ctb_flags: NeighbourCtbFlags::default(),
            ct_depth: 0,
            pu_merge_flag: false,
            intra_split: false,
            part_mode: PartMode::Part2Nx2N,
            pred_mode_intra: sh.slice_type == SliceType::I,
            cu_transquant_bypass: false,
            max_trafo_depth: 0,
        };
        let decode_result = decoder.decode_ctbs(start_ctb);
        self.sub_qp_y = decoder.qp_y;
        self.sub_qpy_pred = decoder.q_py_pred;
        self.common_cabac = decoder.wpp_states;
        self.intra = Some(decoder.intra);
        let sub_cabac = cabac.save_states();
        self.pictures.insert(handle, picture);
        self.sub_cabac = Some(sub_cabac);
        decode_result?;

        Ok(())
    }
}

/// Per-slice CTU decoder (mirrors FFmpeg's `HEVCLocalContext`).
struct CtuDecoder<'a, 'b> {
    sps: &'a Sps,
    pps: &'a Pps,
    sh: &'a SliceHeader,
    geo: &'a RefGeometry,
    pic: &'a mut Picture,
    intra: IntraState,
    cabac: &'a mut Cabac<'b>,
    slice_data: &'b [u8],
    /// Context models published by the second CTB of the previous WPP row.
    wpp_states: Option<CabacStates>,
    dpb: &'a Dpb,
    pictures: &'a PictureStore,
    rpl: [RefPicList; 2],
    collocated: Option<FrameRef>,
    qp_y: i32,
    q_py_pred: i32,
    first_qp_group: bool,
    cu_qp_delta: i32,
    is_cu_qp_delta_coded: bool,
    is_cu_chroma_qp_offset_coded: bool,
    cu_qp_offset_cb: i32,
    cu_qp_offset_cr: i32,
    slice_start_ts: usize,
    /// Current CTB neighbour flags, set before the quadtree walk.
    ctb_flags: NeighbourCtbFlags,
    /// Current CTB's TU-level state.
    ct_depth: u32,
    pu_merge_flag: bool,
    intra_split: bool,
    part_mode: PartMode,
    pred_mode_intra: bool,
    cu_transquant_bypass: bool,
    max_trafo_depth: u32,
}

impl CtuDecoder<'_, '_> {
    /// Decode CTBs in raster order (FFmpeg's `hls_decode_entry`).
    fn decode_ctbs(&mut self, start_ctb_rs: usize) -> Result<()> {
        let ctb_count = self.sps.ctb_size as usize;
        let ctb_width = self.sps.ctb_width as usize;
        let mut ts = self
            .pps
            .tile
            .ctb_addr_rs_to_ts
            .get(start_ctb_rs)
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let range_start = ts;
        while ts < ctb_count {
            let rs = self
                .pps
                .tile
                .ctb_addr_ts_to_rs
                .get(ts)
                .copied()
                .unwrap_or(ts as i32)
                .max(0) as usize;
            let x = (rs % ctb_width) as i32 * (1 << self.sps.log2_ctb_size);
            let y = (rs / ctb_width) as i32 * (1 << self.sps.log2_ctb_size);

            // FFmpeg ff_hevc_cabac_init(): a CTB that starts a new tile inside
            // the slice restarts the arithmetic decoder at the byte-aligned
            // position and re-initialises the context models.
            if self.pps.tiles_enabled_flag
                && ts > 0
                && ts != self.slice_start_ts
                && self.pps.tile.tile_id.get(ts) != self.pps.tile.tile_id.get(ts - 1)
            {
                self.cabac.reinit()?;
                self.cabac.init_state_from_slice(self.sh);
                self.first_qp_group = true;
            }

            if self.pps.entropy_coding_sync_enabled_flag && ts.is_multiple_of(ctb_width) {
                // hls_decode_neighbour(): the QP prediction group restarts on
                // every CTB row when entropy sync is enabled.
                self.first_qp_group = true;
                if ts != self.slice_start_ts {
                    // FFmpeg reads the end_of_subset_one_bit terminate bin at
                    // every CTB-row boundary, rewinds the arithmetic decoder to
                    // the byte-aligned position, and loads the context models
                    // saved after the second CTB of the previous row
                    // (`ff_hevc_cabac_init` -> substream_continue + load_states).
                    // The serial path never uses the entry-point offsets.
                    let _ = self.cabac.get_cabac_terminate();
                    self.cabac.reinit()?;
                    if ctb_width == 1 {
                        self.cabac.init_state_from_slice(self.sh);
                    } else if let Some((states, stat_coeff)) = self.wpp_states {
                        self.cabac.load_states(states, stat_coeff);
                    }
                }
            }

            let more = match self.decode_ctb(rs, x, y, ts) {
                Ok(more) => more,
                Err(e) => {
                    trace!(error = ?e, ts, rs, x, y, "HEVC decode_ctb failed");
                    self.pic.slice_ranges.push((range_start as u32, ts as u32));
                    return Err(e);
                }
            };
            ts += 1;
            // FFmpeg's ff_hevc_save_states(): publish the contexts after the
            // second CTB of a row (or every CTB when the row is two wide) so
            // the next WPP row can inherit them.
            if self.pps.entropy_coding_sync_enabled_flag
                && (ts % ctb_width == 2 || (ctb_width == 2 && ts.is_multiple_of(ctb_width)))
            {
                self.wpp_states = Some(self.cabac.save_states());
            }
            // FFmpeg's decode_slice_data stops at the end-of-slice flag. With
            // WPP substreams the flag also fires at row ends; in that case the
            // next row is decoded from the next substream by the loop above.
            if !more {
                break;
            }
        }
        self.pic.slice_ranges.push((range_start as u32, ts as u32));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_ctb(&mut self, rs: usize, x_ctb: i32, y_ctb: i32, ctb_ts: usize) -> Result<bool> {
        let sps = self.sps;
        let pps = self.pps;
        let ctb_size = 1i32 << sps.log2_ctb_size;
        let ctb_width = sps.ctb_width as usize;
        let ctb_addr_in_slice = rs as i32 - self.sh.slice_addr as i32;
        self.pic.tab_slice_address[rs] = self.sh.slice_addr as i32;
        // FFmpeg hls_decode_neighbour(): tile boundaries make the left/upper
        // neighbours unavailable and cap the tile's right edge.
        let tid = pps.tile.tile_id.get(ctb_ts).copied().unwrap_or(0);
        let tile_of = |r: usize| -> i32 {
            pps.tile
                .ctb_addr_rs_to_ts
                .get(r)
                .and_then(|&t| pps.tile.tile_id.get(t.max(0) as usize))
                .copied()
                .unwrap_or(-1)
        };
        let mut left_tile = false;
        let mut up_tile = false;
        let mut end_of_tiles_x = sps.width as i32;
        if pps.tiles_enabled_flag {
            if x_ctb > 0 {
                left_tile = tile_of(rs - 1) != tid;
            }
            if y_ctb > 0 {
                up_tile = tile_of(rs - ctb_width) != tid;
            }
            let tb_x = rs % ctb_width;
            let tx = pps.tile.col_idx_x.get(tb_x).copied().unwrap_or(0).max(0) as usize;
            end_of_tiles_x = pps
                .tile
                .col_bd
                .get(tx + 1)
                .copied()
                .unwrap_or(sps.width as i32)
                << sps.log2_ctb_size;
        }
        let ctb_up_flag = y_ctb > 0 && ctb_addr_in_slice >= ctb_width as i32 && !up_tile;
        let ctb_left_flag = x_ctb > 0 && ctb_addr_in_slice > 0 && !left_tile;
        let mut ctb_up_right_flag = y_ctb > 0 && ctb_addr_in_slice + 1 >= ctb_width as i32;
        let mut ctb_up_left_flag = x_ctb > 0 && y_ctb > 0 && ctb_addr_in_slice > ctb_width as i32;
        if pps.tiles_enabled_flag {
            ctb_up_right_flag = ctb_up_right_flag && tile_of(rs + 1 - ctb_width) == tid;
            ctb_up_left_flag = ctb_up_left_flag && tile_of(rs - 1 - ctb_width) == tid;
        }
        let flags = NeighbourCtbFlags {
            ctb_left_flag,
            ctb_up_flag,
            ctb_up_left_flag,
            ctb_up_right_flag,
            end_of_tiles_x,
            end_of_tiles_y: (y_ctb + ctb_size).min(sps.height as i32),
        };
        self.ctb_flags = flags;
        self.ct_depth = 0;

        // SAO parameters (CABAC-coded, must be parsed here).
        self.hls_sao_param(rs, ctb_left_flag, ctb_up_flag)?;
        if let Some(v) = self.pic.deblock_tc.get_mut(rs) {
            *v = self.sh.tc_offset;
        }
        if let Some(v) = self.pic.deblock_beta.get_mut(rs) {
            *v = self.sh.beta_offset;
        }
        if let Some(v) = self.pic.filter_slice_edges.get_mut(rs) {
            *v = self.sh.slice_loop_filter_across_slices_enabled_flag;
        }
        if let Some(v) = self.pic.deblock_disabled.get_mut(rs) {
            *v = u8::from(self.sh.disable_deblocking_filter_flag);
        }

        let more = self.hls_coding_quadtree(x_ctb, y_ctb, sps.log2_ctb_size, 0, flags)?;
        Ok(more)
    }

    /// `hls_sao_param()` from hevcdec.c.
    fn hls_sao_param(&mut self, rs: usize, left: bool, up: bool) -> Result<()> {
        let rx = rs % self.sps.ctb_width as usize;
        let ry = rs / self.sps.ctb_width as usize;
        let mut merge_left = false;
        let mut merge_up = false;
        if self.sh.slice_sample_adaptive_offset_flag[0]
            || self.sh.slice_sample_adaptive_offset_flag[1]
        {
            if rx > 0 && left {
                merge_left = self.cabac.decode_sao_merge_flag() != 0;
            }
            if ry > 0 && !merge_left && up {
                merge_up = self.cabac.decode_sao_merge_flag() != 0;
            }
        }
        // FFmpeg keeps one `SAOParams` object per CTB (`SAOParams *sao =
        // &CTB(l->sao, rx, ry)`) and fills it component by component. Each
        // component must therefore see the values decoded for earlier
        // components: in particular `sao_type_idx[2]` is inferred from
        // `sao_type_idx[1]`, and `sao_eo_class[2]` from `sao_eo_class[1]`.
        // Re-creating the struct for every component (or publishing only the
        // last component) drops the chroma CB/CR state, skips the c_idx=2
        // residual bins and desynchronises the CABAC stream at the next CU.
        let mut sao = SaoParams::default();
        if merge_left && rx > 0 {
            sao = self.pic.sao[rs - 1].clone();
        } else if merge_up && ry > 0 {
            sao = self.pic.sao[rs - self.sps.ctb_width as usize].clone();
        }
        for c_idx in 0..if self.sps.chroma_format_idc != 0 {
            3
        } else {
            1
        } {
            if !self.sh.slice_sample_adaptive_offset_flag[c_idx] {
                sao.type_idx[c_idx] = SaoType::NotApplied;
                continue;
            }
            if c_idx == 2 {
                sao.type_idx[2] = sao.type_idx[1];
                sao.eo_class[2] = sao.eo_class[1];
            } else if !merge_left && !merge_up {
                sao.type_idx[c_idx] = match self.cabac.decode_sao_type_idx() {
                    oxmpeg_codec_hevc_cabac::SaoType::NotApplied => SaoType::NotApplied,
                    oxmpeg_codec_hevc_cabac::SaoType::Band => SaoType::Band,
                    oxmpeg_codec_hevc_cabac::SaoType::Edge => SaoType::Edge,
                };
            }
            if sao.type_idx[c_idx] == SaoType::NotApplied {
                continue;
            }
            if !merge_left && !merge_up {
                for i in 0..4 {
                    sao.offset_abs[c_idx][i] = self.cabac.decode_sao_offset_abs(self.sps.bit_depth);
                }
                if sao.type_idx[c_idx] == SaoType::Band {
                    for i in 0..4 {
                        sao.offset_sign[c_idx][i] = if sao.offset_abs[c_idx][i] != 0 {
                            self.cabac.decode_sao_offset_sign() as i32
                        } else {
                            0
                        };
                    }
                    sao.band_position[c_idx] = self.cabac.decode_sao_band_position() as u8;
                } else if c_idx != 2 {
                    sao.eo_class[c_idx] = self.cabac.decode_sao_eo_class();
                }
            }
            // Inferred offset values.
            let log2_scale = if c_idx == 0 {
                self.pps.log2_sao_offset_scale_luma
            } else {
                self.pps.log2_sao_offset_scale_chroma
            } as u8;
            sao.offset_val[c_idx][0] = 0;
            for i in 0..4 {
                let mut v = sao.offset_abs[c_idx][i];
                if sao.type_idx[c_idx] == SaoType::Edge {
                    if i > 1 {
                        v = -v;
                    }
                } else if sao.offset_sign[c_idx][i] != 0 {
                    v = -v;
                }
                sao.offset_val[c_idx][i + 1] = (v << log2_scale) as i16;
            }
        }
        self.pic.sao[rs] = sao;
        Ok(())
    }

    /// `hls_coding_quadtree()` from hevcdec.c.
    fn hls_coding_quadtree(
        &mut self,
        x0: i32,
        y0: i32,
        log2_cb_size: u32,
        cb_depth: u32,
        flags: NeighbourCtbFlags,
    ) -> Result<bool> {
        let cb_size = 1i32 << log2_cb_size;
        self.ct_depth = cb_depth;
        let split = if x0 + cb_size <= self.sps.width as i32
            && y0 + cb_size <= self.sps.height as i32
            && log2_cb_size > self.sps.log2_min_cb_size
        {
            // FFmpeg gates the tab_ct_depth lookups on CTB/boundary flags;
            // a slice boundary must not expose the previous slice's depths.
            let x0b = (x0 as u32) & ((1u32 << self.sps.log2_ctb_size) - 1);
            let y0b = (y0 as u32) & ((1u32 << self.sps.log2_ctb_size) - 1);
            let left_depth = if flags.ctb_left_flag || x0b != 0 {
                self.ct_depth_at(x0 - 1, y0)
            } else {
                0
            };
            let above_depth = if flags.ctb_up_flag || y0b != 0 {
                self.ct_depth_at(x0, y0 - 1)
            } else {
                0
            };
            self.cabac.decode_split_coding_unit_flag(
                left_depth > cb_depth as usize,
                above_depth > cb_depth as usize,
            ) != 0
        } else {
            log2_cb_size > self.sps.log2_min_cb_size
        };

        if self.pps.cu_qp_delta_enabled_flag
            && log2_cb_size >= self.sps.log2_ctb_size - self.pps.diff_cu_qp_delta_depth
        {
            self.is_cu_qp_delta_coded = false;
            self.cu_qp_delta = 0;
        }
        if self.sh.cu_chroma_qp_offset_enabled_flag
            && log2_cb_size >= self.sps.log2_ctb_size - self.pps.diff_cu_chroma_qp_offset_depth
        {
            self.is_cu_chroma_qp_offset_coded = false;
        }

        if split {
            let half = cb_size >> 1;
            let mut more = true;
            for (x, y) in [
                (x0, y0),
                (x0 + half, y0),
                (x0, y0 + half),
                (x0 + half, y0 + half),
            ] {
                if x >= self.sps.width as i32 || y >= self.sps.height as i32 {
                    continue;
                }
                more = self.hls_coding_quadtree(x, y, log2_cb_size - 1, cb_depth + 1, flags)?;
                if !more {
                    break;
                }
            }
            // hevcdec.c latches qPy_pred when a split node ends on a CU-QP-delta
            // block boundary (this matters when the trailing children were
            // clipped away by the picture edge, e.g. the last CTB row).
            let qp_block_mask = (1i32
                << (self.sps.log2_ctb_size as i32 - self.pps.diff_cu_qp_delta_depth as i32))
                - 1;
            if ((x0 + cb_size) & qp_block_mask) == 0 && (y0 + cb_size) & qp_block_mask == 0 {
                self.q_py_pred = self.qp_y;
            }
            Ok(more)
        } else {
            self.hls_coding_unit(x0, y0, log2_cb_size, flags)?;
            self.update_qp_pred(x0, y0, log2_cb_size);
            let end = ((x0 + cb_size) % (1 << self.sps.log2_ctb_size) == 0
                || x0 + cb_size >= self.sps.width as i32)
                && ((y0 + cb_size) % (1 << self.sps.log2_ctb_size) == 0
                    || y0 + cb_size >= self.sps.height as i32);
            if end {
                Ok(!self.cabac.decode_end_of_slice_flag())
            } else {
                Ok(true)
            }
        }
    }

    fn ct_depth_at(&self, x: i32, y: i32) -> usize {
        if x < 0 || y < 0 {
            return 0;
        }
        let x_cb = (x as u32 >> self.sps.log2_min_cb_size) as usize;
        let y_cb = (y as u32 >> self.sps.log2_min_cb_size) as usize;
        self.pic
            .tab_ct_depth
            .get(y_cb * self.pic.min_cb_width + x_cb)
            .copied()
            .unwrap_or(0) as usize
    }

    fn set_ct_depth(&mut self, x0: i32, y0: i32, log2_cb_size: u32, depth: u32) {
        let length = (1i32 << log2_cb_size) >> self.sps.log2_min_cb_size;
        let x_cb = (x0 as u32 >> self.sps.log2_min_cb_size) as usize;
        let y_cb = (y0 as u32 >> self.sps.log2_min_cb_size) as usize;
        for y in 0..length as usize {
            for x in 0..length as usize {
                if let Some(v) = self
                    .pic
                    .tab_ct_depth
                    .get_mut((y_cb + y) * self.pic.min_cb_width + x_cb + x)
                {
                    *v = depth as u8;
                }
            }
        }
    }

    fn set_qp_tab(&mut self, x0: i32, y0: i32, log2_cb_size: u32) {
        let length = (1i32 << log2_cb_size) >> self.sps.log2_min_cb_size;
        let x_cb = (x0 as u32 >> self.sps.log2_min_cb_size) as usize;
        let y_cb = (y0 as u32 >> self.sps.log2_min_cb_size) as usize;
        for y in 0..length as usize {
            for x in 0..length as usize {
                if let Some(v) = self
                    .pic
                    .qp_y_tab
                    .get_mut((y_cb + y) * self.pic.min_cb_width + x_cb + x)
                {
                    *v = self.qp_y;
                }
            }
        }
    }

    /// `hls_coding_unit()` from hevcdec.c.
    fn hls_coding_unit(
        &mut self,
        x0: i32,
        y0: i32,
        log2_cb_size: u32,
        flags: NeighbourCtbFlags,
    ) -> Result<()> {
        let (low, range, pos) = self.cabac.trace_state();
        trace!(target: "oxmpeg_codec_hevc::cu",
            x0 = x0, y0 = y0, log2 = log2_cb_size, low = low, range = range, pos = pos, "CU");
        let cb_size = 1i32 << log2_cb_size;
        let log2_min_cb = self.sps.log2_min_cb_size;
        let length = cb_size >> log2_min_cb;
        let x_cb = (x0 as u32 >> log2_min_cb) as usize;
        let y_cb = (y0 as u32 >> log2_min_cb) as usize;
        let min_cb_width = self.pic.min_cb_width;
        let x0b = x0 & ((1 << self.sps.log2_ctb_size) - 1);
        let y0b = y0 & ((1 << self.sps.log2_ctb_size) - 1);
        // FFmpeg's hls_coding_unit uses `lc->ct_depth`, set by the quadtree
        // caller, not the neighbour table (which is still zero at this point).
        let ct_depth = self.ct_depth;

        self.clear_skip(x_cb, y_cb, length as usize);
        self.intra.modes = [1; 4];
        self.intra.modes_c = [1; 4];

        let mut cu_transquant_bypass = false;
        if self.pps.transquant_bypass_enable_flag {
            cu_transquant_bypass = self.cabac.decode_cu_transquant_bypass_flag() != 0;
            if cu_transquant_bypass {
                self.set_pcm(x0, y0, log2_cb_size);
            }
        }

        let mut pred_mode_intra = self.sh.slice_type == SliceType::I;
        let mut skip = false;
        if self.sh.slice_type != SliceType::I {
            let left = (flags.ctb_left_flag || x0b != 0)
                && self.skip_flag_at(x_cb.saturating_sub(1), y_cb);
            let above =
                (flags.ctb_up_flag || y0b != 0) && self.skip_flag_at(x_cb, y_cb.saturating_sub(1));
            skip = self.cabac.decode_skip_flag(left, above) != 0;
            self.fill_skip(x_cb, y_cb, length as usize, u8::from(skip));
            if !skip {
                pred_mode_intra = self.cabac.decode_pred_mode_flag() != 0;
            }
        } else {
            self.fill_skip(x_cb, y_cb, length as usize, 0);
        }

        if skip {
            self.prediction_unit(
                x0,
                y0,
                cb_size,
                cb_size,
                log2_cb_size,
                0,
                flags,
                true,
                x0,
                y0,
            )?;
            intra_defaults(&mut self.intra, self.sps, x0, y0, log2_cb_size, self.pic);
            if !self.sh.disable_deblocking_filter_flag {
                boundary_strengths(
                    self.pic,
                    self.sps,
                    &self.rpl,
                    x0,
                    y0,
                    log2_cb_size,
                    true,
                    Some(self.pps),
                );
            }
            // FFmpeg's hls_coding_unit() ends with `ff_hevc_set_qPy()` for a
            // skip CU too (hevcdec.c:2612-2613); the early return skipped it.
            if self.pps.cu_qp_delta_enabled_flag && !self.is_cu_qp_delta_coded {
                self.set_qp(x0, y0, log2_cb_size);
            }
            self.set_qp_tab(x0, y0, log2_cb_size);
            self.set_ct_depth(x0, y0, log2_cb_size, ct_depth);
            self.update_qp_pred(x0, y0, log2_cb_size);
            return Ok(());
        }

        let mut part_mode = PartMode::Part2Nx2N;
        if !pred_mode_intra || log2_cb_size == log2_min_cb {
            part_mode = self.cabac.decode_part_mode(
                log2_cb_size,
                log2_min_cb,
                pred_mode_intra,
                self.sps.amp_enabled,
            );
        }
        let intra_split = part_mode == PartMode::PartNxN && pred_mode_intra;
        // FFmpeg stores lc->cu.part_mode before decoding the PUs, so merge
        // candidate derivation sees this CU's partition (not the previous
        // CU's) when checking partIdx-dependent neighbour availability.
        self.part_mode = part_mode;

        let mut pcm_flag = false;
        if pred_mode_intra {
            if part_mode == PartMode::Part2Nx2N
                && self.sps.pcm_enabled
                && log2_cb_size >= self.sps.pcm.log2_min_pcm_cb_size
                && log2_cb_size <= self.sps.pcm.log2_max_pcm_cb_size
            {
                pcm_flag = self.cabac.decode_pcm_flag() != 0;
            }
            if pcm_flag {
                self.decode_pcm(x0, y0, log2_cb_size)?;
                // FFmpeg's hls_pcm_sample() (hevcdec.c:2523-2525) marks the
                // PCM CU in is_pcm when pcm_loop_filter_disabled is set so
                // deblock and SAO leave its samples untouched.
                if self.sps.pcm.pcm_loop_filter_disabled {
                    self.set_pcm(x0, y0, log2_cb_size);
                }
                intra_defaults(&mut self.intra, self.sps, x0, y0, log2_cb_size, self.pic);
                // FFmpeg's hls_pcm_sample() (hevcdec.c:1700) derives boundary
                // strengths for every PCM CU, even when pcm_loop_filter_disabled
                // is clear and the CU is not in is_pcm. Oxmpeg's deferred
                // restore_pcm_boundary_strengths() only sees marked CUs, so
                // unmarked PCM CUs never get their deblock edges.
                if !self.sh.disable_deblocking_filter_flag {
                    boundary_strengths(
                        self.pic,
                        self.sps,
                        &self.rpl,
                        x0,
                        y0,
                        log2_cb_size,
                        true,
                        Some(self.pps),
                    );
                }
            } else {
                intra_prediction_unit(
                    self.cabac,
                    self.sps,
                    self.pps,
                    &mut self.intra,
                    x0,
                    y0,
                    log2_cb_size,
                    intra_split,
                    flags.ctb_up_flag,
                    flags.ctb_left_flag,
                )?;
            }
        } else {
            intra_defaults(&mut self.intra, self.sps, x0, y0, log2_cb_size, self.pic);
            let half = cb_size >> 1;
            let quarter = cb_size >> 2;
            match part_mode {
                PartMode::Part2Nx2N => {
                    self.prediction_unit(
                        x0,
                        y0,
                        cb_size,
                        cb_size,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::Part2NxN => {
                    self.prediction_unit(
                        x0,
                        y0,
                        cb_size,
                        half,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0,
                        y0 + half,
                        cb_size,
                        half,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::PartNx2N => {
                    self.prediction_unit(
                        x0,
                        y0,
                        half,
                        cb_size,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0 + half,
                        y0,
                        half,
                        cb_size,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::Part2NxnU => {
                    self.prediction_unit(
                        x0,
                        y0,
                        cb_size,
                        quarter,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0,
                        y0 + quarter,
                        cb_size,
                        cb_size - quarter,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::Part2NxnD => {
                    self.prediction_unit(
                        x0,
                        y0,
                        cb_size,
                        cb_size - quarter,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0,
                        y0 + cb_size - quarter,
                        cb_size,
                        quarter,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::PartNlx2N => {
                    self.prediction_unit(
                        x0,
                        y0,
                        quarter,
                        cb_size,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0 + quarter,
                        y0,
                        cb_size - quarter,
                        cb_size,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::PartNrx2N => {
                    self.prediction_unit(
                        x0,
                        y0,
                        cb_size - quarter,
                        cb_size,
                        log2_cb_size,
                        0,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                    self.prediction_unit(
                        x0 + cb_size - quarter,
                        y0,
                        quarter,
                        cb_size,
                        log2_cb_size,
                        1,
                        flags,
                        false,
                        x0,
                        y0,
                    )?;
                }
                PartMode::PartNxN => {
                    for (px, py, idx) in [
                        (x0, y0, 0),
                        (x0 + half, y0, 1),
                        (x0, y0 + half, 2),
                        (x0 + half, y0 + half, 3),
                    ] {
                        self.prediction_unit(
                            px,
                            py,
                            half,
                            half,
                            log2_cb_size,
                            idx,
                            flags,
                            false,
                            x0,
                            y0,
                        )?;
                    }
                }
            }
        }

        if !pcm_flag {
            let mut rqt_root_cbf = true;
            if !pred_mode_intra {
                let merged_2n2n = part_mode == PartMode::Part2Nx2N && self.pu_merge_flag;
                if !merged_2n2n {
                    rqt_root_cbf = self.cabac.decode_no_residual_syntax_flag() != 0;
                }
            }
            self.intra_split = intra_split;
            self.pred_mode_intra = pred_mode_intra;
            self.cu_transquant_bypass = cu_transquant_bypass;
            self.max_trafo_depth = if pred_mode_intra {
                self.sps.max_transform_hierarchy_depth_intra + u32::from(intra_split)
            } else {
                self.sps.max_transform_hierarchy_depth_inter
            };
            if rqt_root_cbf {
                let cbf = [0i32; 2];
                self.hls_transform_tree(
                    x0,
                    y0,
                    x0,
                    y0,
                    x0,
                    y0,
                    log2_cb_size,
                    log2_cb_size,
                    0,
                    0,
                    &cbf,
                    &cbf,
                )?;
            } else if !self.sh.disable_deblocking_filter_flag {
                boundary_strengths(
                    self.pic,
                    self.sps,
                    &self.rpl,
                    x0,
                    y0,
                    log2_cb_size,
                    true,
                    Some(self.pps),
                );
            }
        }
        let _ = min_cb_width;
        if self.pps.cu_qp_delta_enabled_flag && !self.is_cu_qp_delta_coded {
            self.set_qp(x0, y0, log2_cb_size);
        }
        self.set_qp_tab(x0, y0, log2_cb_size);
        self.set_ct_depth(x0, y0, log2_cb_size, ct_depth);
        self.update_qp_pred(x0, y0, log2_cb_size);
        Ok(())
    }

    fn skip_flag_at(&self, x_cb: usize, y_cb: usize) -> bool {
        self.pic
            .skip_flag
            .get(y_cb * self.pic.min_cb_width + x_cb)
            .copied()
            .unwrap_or(0)
            != 0
    }
    fn clear_skip(&mut self, x_cb: usize, y_cb: usize, len: usize) {
        for y in 0..len {
            for x in 0..len {
                if let Some(v) = self
                    .pic
                    .skip_flag
                    .get_mut((y_cb + y) * self.pic.min_cb_width + x_cb + x)
                {
                    *v = 0;
                }
            }
        }
    }
    fn fill_skip(&mut self, x_cb: usize, y_cb: usize, len: usize, value: u8) {
        for y in 0..len {
            for x in 0..len {
                if let Some(v) = self
                    .pic
                    .skip_flag
                    .get_mut((y_cb + y) * self.pic.min_cb_width + x_cb + x)
                {
                    *v = value;
                }
            }
        }
    }

    /// Set `qp_y` from QP prediction plus a coded delta (FFmpeg's set_qPy).
    fn set_qp(&mut self, x_base: i32, y_base: i32, log2_cb_size: u32) {
        let ctb_mask = (1 << self.sps.log2_ctb_size) - 1;
        let min_delta_mask = (1 << (self.sps.log2_ctb_size - self.pps.diff_cu_qp_delta_depth)) - 1;
        let x_qg = x_base - (x_base & min_delta_mask);
        let y_qg = y_base - (y_base & min_delta_mask);
        let x_cb = (x_qg as u32 >> self.sps.log2_min_cb_size) as usize;
        let y_cb = (y_qg as u32 >> self.sps.log2_min_cb_size) as usize;
        let available_a = (x_base & ctb_mask) != 0 && (x_qg & ctb_mask) != 0;
        let available_b = (y_base & ctb_mask) != 0 && (y_qg & ctb_mask) != 0;
        let qp_pred = if self.first_qp_group || (x_qg == 0 && y_qg == 0) {
            self.first_qp_group = !self.is_cu_qp_delta_coded;
            self.sh.slice_qp
        } else {
            self.q_py_pred
        };
        let qp_a = if !available_a {
            qp_pred
        } else {
            self.pic
                .qp_y_tab
                .get(y_cb * self.pic.min_cb_width + x_cb.saturating_sub(1))
                .copied()
                .unwrap_or(qp_pred)
        };
        let qp_b = if !available_b {
            qp_pred
        } else {
            self.pic
                .qp_y_tab
                .get(y_cb.saturating_sub(1) * self.pic.min_cb_width + x_cb)
                .copied()
                .unwrap_or(qp_pred)
        };
        let pred = (qp_a + qp_b + 1) >> 1;
        let off = self.sps.qp_bd_offset as i32;
        self.qp_y = if self.cu_qp_delta != 0 {
            (pred + self.cu_qp_delta + 52 + 2 * off).rem_euclid(52 + off) - off
        } else {
            pred
        };
        let _ = log2_cb_size;
    }

    /// `qPy_pred` is not updated by `set_qPy()` itself. FFmpeg only latches
    /// `lc->sub.qPy_pred = lc->sub.qp_y` when a CU ends on a CU-QP-delta
    /// block boundary (`hevcdec.c:2618-2620` and `2695-2696`). Doing it in
    /// `set_qp()` instead leaks a QP from a non-boundary CU into the next QG.
    fn update_qp_pred(&mut self, x0: i32, y0: i32, log2_cb_size: u32) {
        let qp_block_mask =
            (1i32 << (self.sps.log2_ctb_size as i32 - self.pps.diff_cu_qp_delta_depth as i32)) - 1;
        let end = 1i32 << log2_cb_size;
        if ((x0 + end) & qp_block_mask) == 0 && ((y0 + end) & qp_block_mask) == 0 {
            self.q_py_pred = self.qp_y;
        }
    }

    /// `hls_transform_tree()` from hevcdec.c.
    #[allow(clippy::too_many_arguments)]
    fn hls_transform_tree(
        &mut self,
        x0: i32,
        y0: i32,
        x_base: i32,
        y_base: i32,
        cb_x_base: i32,
        cb_y_base: i32,
        log2_cb_size: u32,
        log2_trafo_size: u32,
        trafo_depth: u32,
        blk_idx: u32,
        base_cbf_cb: &[i32; 2],
        base_cbf_cr: &[i32; 2],
    ) -> Result<()> {
        let mut cbf_cb = *base_cbf_cb;
        let mut cbf_cr = *base_cbf_cr;
        if self.intra_split && trafo_depth == 1 {
            let i = (blk_idx & 3) as usize;
            self.intra.mode = self.intra.modes[i];
            self.intra.mode_c = if self.sps.chroma_format_idc == 3 {
                self.intra.modes_c[i]
            } else {
                self.intra.modes_c[0]
            };
        } else if !self.intra_split {
            self.intra.mode = self.intra.modes[0];
            self.intra.mode_c = self.intra.modes_c[0];
        }

        let split = if log2_trafo_size <= self.sps.log2_max_trafo_size
            && log2_trafo_size > self.sps.log2_min_tb_size
            && trafo_depth < self.max_trafo_depth
            && !(self.intra_split && trafo_depth == 0)
        {
            self.cabac.decode_split_transform_flag(log2_trafo_size) != 0
        } else {
            let inter_split = self.sps.max_transform_hierarchy_depth_inter == 0
                && !self.pred_mode_intra
                && self.part_mode != PartMode::Part2Nx2N
                && trafo_depth == 0;
            log2_trafo_size > self.sps.log2_max_trafo_size
                || (self.intra_split && trafo_depth == 0)
                || inter_split
        };

        if self.sps.chroma_format_idc != 0
            && (log2_trafo_size > 2 || self.sps.chroma_format_idc == 3)
        {
            if trafo_depth == 0 || cbf_cb[0] != 0 {
                cbf_cb[0] = self.cabac.decode_cbf_cb_cr(trafo_depth as usize) as i32;
                if self.sps.chroma_format_idc == 2 && (!split || log2_trafo_size == 3) {
                    cbf_cb[1] = self.cabac.decode_cbf_cb_cr(trafo_depth as usize) as i32;
                }
            }
            if trafo_depth == 0 || cbf_cr[0] != 0 {
                cbf_cr[0] = self.cabac.decode_cbf_cb_cr(trafo_depth as usize) as i32;
                if self.sps.chroma_format_idc == 2 && (!split || log2_trafo_size == 3) {
                    cbf_cr[1] = self.cabac.decode_cbf_cb_cr(trafo_depth as usize) as i32;
                }
            }
        }

        if split {
            let half = 1i32 << (log2_trafo_size - 1);
            for (x, y, idx) in [
                (x0, y0, 0),
                (x0 + half, y0, 1),
                (x0, y0 + half, 2),
                (x0 + half, y0 + half, 3),
            ] {
                self.hls_transform_tree(
                    x,
                    y,
                    x0,
                    y0,
                    cb_x_base,
                    cb_y_base,
                    log2_cb_size,
                    log2_trafo_size - 1,
                    trafo_depth + 1,
                    idx,
                    &cbf_cb,
                    &cbf_cr,
                )?;
            }
            return Ok(());
        }

        let min_tu = 1i32 << self.sps.log2_min_tb_size;
        let mut cbf_luma = 1i32;
        if self.pred_mode_intra
            || trafo_depth != 0
            || cbf_cb[0] != 0
            || cbf_cr[0] != 0
            || (self.sps.chroma_format_idc == 2 && (cbf_cb[1] != 0 || cbf_cr[1] != 0))
        {
            cbf_luma = self.cabac.decode_cbf_luma(trafo_depth as usize) as i32;
        }
        self.hls_transform_unit(
            x0,
            y0,
            x_base,
            y_base,
            cb_x_base,
            cb_y_base,
            log2_cb_size,
            log2_trafo_size,
            trafo_depth,
            blk_idx,
            cbf_luma,
            &cbf_cb,
            &cbf_cr,
        )?;

        if cbf_luma != 0 {
            for y in (0..(1i32 << log2_trafo_size)).step_by(min_tu as usize) {
                for x in (0..(1i32 << log2_trafo_size)).step_by(min_tu as usize) {
                    let tx = ((x0 + x) as u32 >> self.sps.log2_min_tb_size) as usize;
                    let ty = ((y0 + y) as u32 >> self.sps.log2_min_tb_size) as usize;
                    if let Some(v) = self.pic.cbf_luma.get_mut(ty * self.pic.min_tb_width + tx) {
                        *v = 1;
                    }
                }
            }
        }
        if !self.sh.disable_deblocking_filter_flag {
            boundary_strengths(
                self.pic,
                self.sps,
                &self.rpl,
                x0,
                y0,
                log2_trafo_size,
                true,
                Some(self.pps),
            );
        }
        Ok(())
    }

    /// `hls_transform_unit()` from hevcdec.c.
    #[allow(clippy::too_many_arguments)]
    fn hls_transform_unit(
        &mut self,
        x0: i32,
        y0: i32,
        x_base: i32,
        y_base: i32,
        cb_x_base: i32,
        cb_y_base: i32,
        log2_cb_size: u32,
        log2_trafo_size: u32,
        trafo_depth: u32,
        blk_idx: u32,
        cbf_luma: i32,
        cbf_cb: &[i32; 2],
        cbf_cr: &[i32; 2],
    ) -> Result<()> {
        let size = 1i32 << log2_trafo_size;
        let log2_c = log2_trafo_size.saturating_sub(self.sps.hshift[1]);
        let size_c = 1i32 << log2_c;
        let mut scan_idx = ScanType::Diag;
        let mut scan_idx_c = ScanType::Diag;

        if self.pred_mode_intra {
            let na = oxmpeg_codec_hevc_refs::set_neighbour_available(
                x0,
                y0,
                size,
                size,
                self.sps.log2_ctb_size,
                self.ctb_flags,
            );
            intra_predict_tu(
                self.pic,
                self.sps,
                self.pps,
                self.geo,
                na,
                x0,
                y0,
                log2_trafo_size,
                0,
                self.intra.mode,
            )?;
        }

        let any_cbf = cbf_luma != 0
            || cbf_cb[0] != 0
            || cbf_cr[0] != 0
            || (self.sps.chroma_format_idc == 2 && (cbf_cb[1] != 0 || cbf_cr[1] != 0));
        if any_cbf {
            if self.pps.cu_qp_delta_enabled_flag && !self.is_cu_qp_delta_coded {
                let abs = self.cabac.decode_cu_qp_delta_abs()?;
                let sign = if abs != 0 {
                    self.cabac.decode_cu_qp_delta_sign_flag()
                } else {
                    0
                };
                self.cu_qp_delta = if sign != 0 { -abs } else { abs };
                self.is_cu_qp_delta_coded = true;
                // FFmpeg's hls_transform_unit treats an out-of-range
                // cu_qp_delta as a fatal slice syntax error (hevcdec.c:1361):
                // the slice is abandoned before set_qPy.
                let qp_bd = self.sps.qp_bd_offset as i32;
                if self.cu_qp_delta < -(26 + qp_bd / 2) || self.cu_qp_delta > (25 + qp_bd / 2) {
                    return Err(Error::InvalidData);
                }
                self.set_qp(cb_x_base, cb_y_base, log2_cb_size);
            }
            // FFmpeg's cbf_chroma includes the 4:2:2 second chroma components
            // (hevcdec.c:1350); omitting them skips a CABAC bin and desyncs.
            if self.sh.cu_chroma_qp_offset_enabled_flag
                && (cbf_cb[0] != 0
                    || cbf_cr[0] != 0
                    || (self.sps.chroma_format_idc == 2 && (cbf_cb[1] != 0 || cbf_cr[1] != 0)))
                && !self.cu_transquant_bypass
                && !self.is_cu_chroma_qp_offset_coded
            {
                let flag = self.cabac.decode_cu_chroma_qp_offset_flag();
                let mut idx = 0i32;
                if flag != 0 && self.pps.chroma_qp_offset_list_len_minus1 > 0 {
                    idx = self.cabac.decode_cu_chroma_qp_offset_idx(
                        self.pps.chroma_qp_offset_list_len_minus1 as i32,
                    );
                }
                if flag != 0 {
                    self.cu_qp_offset_cb = self
                        .pps
                        .cb_qp_offset_list
                        .get(idx as usize)
                        .copied()
                        .unwrap_or(0);
                    self.cu_qp_offset_cr = self
                        .pps
                        .cr_qp_offset_list
                        .get(idx as usize)
                        .copied()
                        .unwrap_or(0);
                } else {
                    self.cu_qp_offset_cb = 0;
                    self.cu_qp_offset_cr = 0;
                }
                self.is_cu_chroma_qp_offset_coded = true;
            }
            if self.pred_mode_intra && log2_trafo_size < 4 {
                if (6..=14).contains(&self.intra.mode) {
                    scan_idx = ScanType::Vert;
                } else if (22..=30).contains(&self.intra.mode) {
                    scan_idx = ScanType::Horiz;
                }
                if (6..=14).contains(&self.intra.mode_c) {
                    scan_idx_c = ScanType::Vert;
                } else if (22..=30).contains(&self.intra.mode_c) {
                    scan_idx_c = ScanType::Horiz;
                }
            }

            let mut coeffs = vec![0i32; (1usize << (2 * log2_trafo_size.max(2))).max(1024)];
            let ctx = crate::residual::ResidualCtx {
                sps: self.sps,
                pps: self.pps,
                slice_cb_qp_offset: self.sh.slice_cb_qp_offset,
                slice_cr_qp_offset: self.sh.slice_cr_qp_offset,
                cu_qp_offset_cb: self.cu_qp_offset_cb,
                cu_qp_offset_cr: self.cu_qp_offset_cr,
                cu_transquant_bypass: self.cu_transquant_bypass,
                qp_y: self.qp_y,
                is_intra: self.pred_mode_intra,
                intra_pred_mode: self.intra.mode,
                intra_pred_mode_c: self.intra.mode_c,
            };
            // FFmpeg keeps the post-inverse-transform luma residual in
            // `lc->edge_emu_buffer`; the chroma planes reuse it for the
            // cross-component (CCLM) prediction.
            let mut luma_residual: Vec<i16> = Vec::new();
            if cbf_luma != 0 {
                crate::residual::decode_residual(
                    self.cabac,
                    &ctx,
                    self.pic,
                    x0 as usize,
                    y0 as usize,
                    log2_trafo_size,
                    scan_idx,
                    0,
                    &mut coeffs,
                    Some(&mut luma_residual),
                    None,
                )?;
            }
            // HEVC cross-component prediction (8.5.11.1). The syntax bins
            // must be consumed even when the derived residual is not used,
            // otherwise CABAC loses sync. FFmpeg gates on the *raw*
            // chroma_mode_c of the selected PU; `intra.mode_c` is the derived
            // prediction mode and is not equivalent.
            let chroma_tu = self.sps.chroma_format_idc != 0
                && (log2_trafo_size > 2 || self.sps.chroma_format_idc == 3);
            let sel = if self.intra_split && trafo_depth == 1 {
                (blk_idx & 3) as usize
            } else {
                0
            };
            let cross_pf = chroma_tu
                && self.pps.cross_component_prediction_enabled_flag
                && cbf_luma != 0
                && (!self.pred_mode_intra || self.intra.chroma_modes[sel] == 4);
            // Cross-component (CCLM) residual scale for Cb. Decoded before the
            // Cb loop, exactly where FFmpeg calls hls_cross_component_pred(lc, 0).
            // The bins are only read when `cross_pf` holds, which can only
            // happen when `chroma_tu` does, matching FFmpeg's gating.
            let mut res_scale_cb = 0i32;
            if cross_pf {
                let plus1 = self.cabac.decode_log2_res_scale_abs(0);
                res_scale_cb = if plus1 != 0 {
                    let sign = self.cabac.decode_res_scale_sign_flag(0);
                    (1i32 << (plus1 - 1)) * (1 - 2 * i32::from(sign))
                } else {
                    0
                };
            }

            if chroma_tu {
                for i in 0..usize::from(self.sps.chroma_format_idc == 2) + 1 {
                    let cy = y0 + (i as i32) * size_c;
                    if self.pred_mode_intra {
                        self.predict_chroma_tu(
                            x0,
                            cy,
                            size_c << self.sps.hshift[1],
                            size_c << self.sps.vshift[1],
                            log2_c,
                            1,
                        )?;
                    }
                    if cbf_cb[i] != 0 {
                        crate::residual::decode_residual(
                            self.cabac,
                            &ctx,
                            self.pic,
                            x0 as usize,
                            cy as usize,
                            log2_c,
                            scan_idx_c,
                            1,
                            &mut coeffs,
                            None,
                            cross_pf.then_some((res_scale_cb, &luma_residual[..])),
                        )?;
                    } else if cross_pf && res_scale_cb != 0 {
                        // FFmpeg: chroma plane with no coded residual still
                        // receives the cross-component CCLM contribution.
                        crate::residual::add_scaled_luma_residual(
                            self.pic,
                            self.sps,
                            x0 as usize,
                            cy as usize,
                            log2_c,
                            1,
                            res_scale_cb,
                            &luma_residual,
                        );
                    }
                }
                // FFmpeg: hls_cross_component_pred(lc, 1) — decoded after the
                // Cb loop and applied to Cr only.
                let mut res_scale_cr = 0i32;
                if cross_pf {
                    let plus1 = self.cabac.decode_log2_res_scale_abs(1);
                    res_scale_cr = if plus1 != 0 {
                        let sign = self.cabac.decode_res_scale_sign_flag(1);
                        (1i32 << (plus1 - 1)) * (1 - 2 * i32::from(sign))
                    } else {
                        0
                    };
                }
                for i in 0..usize::from(self.sps.chroma_format_idc == 2) + 1 {
                    let cy = y0 + (i as i32) * size_c;
                    if self.pred_mode_intra {
                        self.predict_chroma_tu(
                            x0,
                            cy,
                            size_c << self.sps.hshift[1],
                            size_c << self.sps.vshift[1],
                            log2_c,
                            2,
                        )?;
                    }
                    if cbf_cr[i] != 0 {
                        crate::residual::decode_residual(
                            self.cabac,
                            &ctx,
                            self.pic,
                            x0 as usize,
                            cy as usize,
                            log2_c,
                            scan_idx_c,
                            2,
                            &mut coeffs,
                            None,
                            cross_pf.then_some((res_scale_cr, &luma_residual[..])),
                        )?;
                    } else if cross_pf && res_scale_cr != 0 {
                        // FFmpeg: chroma plane with no coded residual still
                        // receives the cross-component CCLM contribution.
                        crate::residual::add_scaled_luma_residual(
                            self.pic,
                            self.sps,
                            x0 as usize,
                            cy as usize,
                            log2_c,
                            2,
                            res_scale_cr,
                            &luma_residual,
                        );
                    }
                }
            } else if self.sps.chroma_format_idc != 0 && blk_idx == 3 {
                for comp in 1..=2 {
                    for i in 0..usize::from(self.sps.chroma_format_idc == 2) + 1 {
                        let cy = y_base + (i as i32) * size;
                        if self.pred_mode_intra {
                            self.predict_chroma_tu(
                                x_base,
                                cy,
                                size << 1,
                                size << self.sps.vshift[1],
                                log2_trafo_size,
                                comp,
                            )?;
                        }
                        let cbf = if comp == 1 { cbf_cb[i] } else { cbf_cr[i] };
                        if cbf != 0 {
                            crate::residual::decode_residual(
                                self.cabac,
                                &ctx,
                                self.pic,
                                x_base as usize,
                                cy as usize,
                                log2_trafo_size,
                                scan_idx_c,
                                comp,
                                &mut coeffs,
                                None,
                                None,
                            )?;
                        }
                    }
                }
            }
        } else if self.sps.chroma_format_idc != 0 && self.pred_mode_intra {
            // FFmpeg's hls_transform_unit() still predicts both chroma planes
            // when every CBF of the TU is zero (hevcdec.c:1506-1533); no
            // residual coding, QP delta or scan selection happens in this path.
            if log2_trafo_size > 2 || self.sps.chroma_format_idc == 3 {
                for i in 0..usize::from(self.sps.chroma_format_idc == 2) + 1 {
                    let cy = y0 + (i as i32) * size_c;
                    self.predict_chroma_tu(
                        x0,
                        cy,
                        size_c << self.sps.hshift[1],
                        size_c << self.sps.vshift[1],
                        log2_c,
                        1,
                    )?;
                    self.predict_chroma_tu(
                        x0,
                        cy,
                        size_c << self.sps.hshift[1],
                        size_c << self.sps.vshift[1],
                        log2_c,
                        2,
                    )?;
                }
            } else if blk_idx == 3 {
                for i in 0..usize::from(self.sps.chroma_format_idc == 2) + 1 {
                    let cy = y_base + (i as i32) * size;
                    self.predict_chroma_tu(
                        x_base,
                        cy,
                        size << 1,
                        size << self.sps.vshift[1],
                        log2_trafo_size,
                        1,
                    )?;
                    self.predict_chroma_tu(
                        x_base,
                        cy,
                        size << 1,
                        size << self.sps.vshift[1],
                        log2_trafo_size,
                        2,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Predict one chroma transform block (`s->hpc.intra_pred[...]`).
    #[allow(clippy::too_many_arguments)] // mirrors the hls_transform_unit call sites
    fn predict_chroma_tu(
        &mut self,
        x: i32,
        y: i32,
        horiz_size: i32,
        vert_size: i32,
        log2_size: u32,
        c_idx: usize,
    ) -> Result<()> {
        let na = oxmpeg_codec_hevc_refs::set_neighbour_available(
            x,
            y,
            horiz_size,
            vert_size,
            self.sps.log2_ctb_size,
            self.ctb_flags,
        );
        intra_predict_tu(
            self.pic,
            self.sps,
            self.pps,
            self.geo,
            na,
            x,
            y,
            log2_size,
            c_idx,
            self.intra.mode_c,
        )
    }

    /// Decode one prediction unit (FFmpeg's `hls_prediction_unit`).
    #[allow(clippy::too_many_arguments)] // mirrors FFmpeg's hls_prediction_unit signature
    fn prediction_unit(
        &mut self,
        x0: i32,
        y0: i32,
        n_pb_w: i32,
        n_pb_h: i32,
        log2_cb_size: u32,
        part_idx: usize,
        flags: NeighbourCtbFlags,
        skip: bool,
        cu_x: i32,
        cu_y: i32,
    ) -> Result<()> {
        let mut merge_idx = 0usize;
        if !skip {
            self.pu_merge_flag = self.cabac.decode_merge_flag() != 0;
        }
        let merge = skip || self.pu_merge_flag;
        if merge && self.sh.max_num_merge_cand > 1 {
            merge_idx = self.cabac.decode_merge_idx(self.sh.max_num_merge_cand) as usize;
        }

        let current_mv = if merge {
            let temporal =
                make_temporal(self.dpb, self.pictures, &self.rpl, self.sh, self.collocated);
            let cur_mvf = &self.pic.tab_mvf;
            // FFmpeg's ff_hevc_luma_mv_merge_mode (mvs.c:498-509): for an 8x8
            // CU with log2_parallel_merge_level > 2, the whole CU is treated
            // as one 8x8 merge block rooted at the CU origin, and neighbour
            // availability is recomputed for that overridden block.
            let single_mcl = self.geo.log2_parallel_merge_level > 2 && (1i32 << log2_cb_size) == 8;
            let (na_x, na_y, na_w, na_h) = if single_mcl {
                (cu_x, cu_y, 8, 8)
            } else {
                (x0, y0, n_pb_w, n_pb_h)
            };
            let na = oxmpeg_codec_hevc_refs::set_neighbour_available(
                na_x,
                na_y,
                na_w,
                na_h,
                self.sps.log2_ctb_size,
                flags,
            );
            luma_mv_merge_mode(
                self.geo,
                na,
                cur_mvf,
                &self.rpl,
                self.sh,
                self.part_mode_for_mv(),
                part_idx,
                x0,
                y0,
                n_pb_w,
                n_pb_h,
                log2_cb_size,
                cu_x,
                cu_y,
                merge_idx,
                temporal.as_ref(),
            )
        } else {
            let na = oxmpeg_codec_hevc_refs::set_neighbour_available(
                x0,
                y0,
                n_pb_w,
                n_pb_h,
                self.sps.log2_ctb_size,
                flags,
            );
            self.amvp(x0, y0, n_pb_w, n_pb_h, na)?
        };

        // Store the MV field for all PUs in this block.
        let pu = |v: i32| (v as u32 >> self.sps.log2_min_pu_size) as usize;
        for j in 0..((n_pb_h >> self.sps.log2_min_pu_size) as usize) {
            for i in 0..((n_pb_w >> self.sps.log2_min_pu_size) as usize) {
                if let Some(f) = self.pic.tab_mvf.get_mut(pu(x0) + i, pu(y0) + j) {
                    *f = current_mv;
                }
            }
        }

        mc_block(
            self.pictures,
            self.pic,
            &self.rpl,
            self.sps,
            self.pps,
            self.sh,
            current_mv,
            x0,
            y0,
            n_pb_w,
            n_pb_h,
        )?;
        Ok(())
    }

    fn amvp(
        &mut self,
        x0: i32,
        y0: i32,
        n_pb_w: i32,
        n_pb_h: i32,
        na: NeighbourAvailability,
    ) -> Result<MvField> {
        let temporal = make_temporal(self.dpb, self.pictures, &self.rpl, self.sh, self.collocated);
        let mut mv = MvField {
            pred_flag: PredFlag::INTRA,
            ..Default::default()
        };
        let mut inter_pred = InterPredIdc::PredL0;
        if self.sh.slice_type == SliceType::B {
            inter_pred = self
                .cabac
                .decode_inter_pred_idc(n_pb_w, n_pb_h, self.ct_depth as usize);
        }
        if inter_pred != InterPredIdc::PredL1 {
            if self.sh.nb_refs[L0] != 0 {
                mv.ref_idx[0] = self.cabac.decode_ref_idx_lx(self.sh.nb_refs[L0] as i32) as i8;
            }
            mv.pred_flag = PredFlag::L0;
            let (mvd_x, mvd_y) = self.cabac.decode_mvd_coding();
            let mvp_flag = self.cabac.decode_mvp_lx_flag() as usize;
            let params = MvpParams {
                geo: self.geo,
                na,
                cur_mvf: &self.pic.tab_mvf,
                cur_rpl: &self.rpl,
                poc: self.sh.poc,
                temporal: temporal.as_ref(),
            };
            luma_mv_mvp_mode(&params, x0, y0, n_pb_w, n_pb_h, &mut mv, mvp_flag, L0);
            mv.mv[0].x = mv.mv[0].x.wrapping_add(mvd_x as i16);
            mv.mv[0].y = mv.mv[0].y.wrapping_add(mvd_y as i16);
        }
        if inter_pred != InterPredIdc::PredL0 {
            if self.sh.nb_refs[L1] != 0 {
                mv.ref_idx[1] = self.cabac.decode_ref_idx_lx(self.sh.nb_refs[L1] as i32) as i8;
            }
            let mvd = if self.sh.mvd_l1_zero_flag && inter_pred == InterPredIdc::PredBi {
                (0, 0)
            } else {
                self.cabac.decode_mvd_coding()
            };
            mv.pred_flag = PredFlag(mv.pred_flag.bits() | PredFlag::L1.bits());
            let mvp_flag = self.cabac.decode_mvp_lx_flag() as usize;
            let params = MvpParams {
                geo: self.geo,
                na,
                cur_mvf: &self.pic.tab_mvf,
                cur_rpl: &self.rpl,
                poc: self.sh.poc,
                temporal: temporal.as_ref(),
            };
            luma_mv_mvp_mode(&params, x0, y0, n_pb_w, n_pb_h, &mut mv, mvp_flag, L1);
            mv.mv[1].x = mv.mv[1].x.wrapping_add(mvd.0 as i16);
            mv.mv[1].y = mv.mv[1].y.wrapping_add(mvd.1 as i16);
        }
        Ok(mv)
    }

    fn part_mode_for_mv(&self) -> oxmpeg_codec_hevc_refs::PartMode {
        use oxmpeg_codec_hevc_refs::PartMode as Rp;
        match self.part_mode {
            PartMode::Part2Nx2N => Rp::N2Nx2N,
            PartMode::Part2NxN => Rp::N2xN,
            PartMode::PartNx2N => Rp::Nx2N,
            PartMode::PartNxN => Rp::NxN,
            PartMode::Part2NxnU => Rp::N2xnU,
            PartMode::Part2NxnD => Rp::N2xnD,
            PartMode::PartNlx2N => Rp::NLx2N,
            PartMode::PartNrx2N => Rp::NRx2N,
        }
    }

    /// I_PCM sample byte alignment (FFmpeg's `skip_bytes`).
    fn decode_pcm(&mut self, x0: i32, y0: i32, log2_cb_size: u32) -> Result<()> {
        let size = 1usize << log2_cb_size;
        // FFmpeg's `skip_bytes(&lc->sub.cc, n)` recovers the byte pointer from
        // the CABAC state before reading the PCM samples.
        let mut ptr = self.cabac.pos();
        let low = self.cabac.low();
        if low & 0x1 != 0 {
            ptr = ptr.saturating_sub(1);
        }
        if low & 0x1FF != 0 {
            ptr = ptr.saturating_sub(1);
        }
        let mut br = BitReader::new(&self.slice_data[ptr.min(self.slice_data.len())..]);
        let depth = self.sps.pcm.bit_depth as usize;
        let shift = self.sps.bit_depth as usize - depth;
        for y in 0..size {
            for x in 0..size {
                let v = br.read_bits(depth)? << shift;
                self.pic
                    .set_sample(0, x0 as usize + x, y0 as usize + y, v as u16);
            }
        }
        // FFmpeg's hls_pcm_sample (hevcdec.c:1682) reads the luma samples
        // first, then Cb and Cr, all from the same byte-aligned bitreader.
        if self.sps.chroma_format_idc != 0 {
            let chroma_depth = self.sps.pcm.bit_depth_chroma as usize;
            let chroma_shift = self.sps.bit_depth_chroma as usize - chroma_depth;
            for c in 1..=2 {
                let hshift = self.sps.hshift[c];
                let vshift = self.sps.vshift[c];
                let w = size >> hshift;
                let h = size >> vshift;
                for y in 0..h {
                    for x in 0..w {
                        let v = br.read_bits(chroma_depth)? << chroma_shift;
                        self.pic.set_sample(
                            c,
                            (x0 as usize >> hshift) + x,
                            (y0 as usize >> vshift) + y,
                            v as u16,
                        );
                    }
                }
            }
        }
        // Restart CABAC after the PCM samples, as FFmpeg's
        // `skip_bytes(&lc->sub.cc, (length + 7) >> 3)` does.
        let pcm_bytes = br.bit_position().div_ceil(8);
        self.cabac.reinit_skipping(pcm_bytes)?;
        Ok(())
    }

    fn set_pcm(&mut self, x0: i32, y0: i32, log2_cb_size: u32) {
        let size = 1 << log2_cb_size;
        let log2_min_pu = self.sps.log2_min_pu_size;
        for y in 0..size {
            for x in 0..size {
                let px = ((x0 + x) as u32 >> log2_min_pu) as usize;
                let py = ((y0 + y) as u32 >> log2_min_pu) as usize;
                if let Some(v) = self.pic.is_pcm.get_mut(py * self.pic.min_pu_width + px) {
                    *v = 1;
                }
            }
        }
    }
}

/// Build the collocated context for temporal MV derivation.
///
/// FFmpeg keeps one `tab_mvf` per frame and writes MVs into it while decoding
/// that frame. Oxmpeg writes MVs into `Picture::tab_mvf`, so read the
/// collocated picture's table here: the DPB frame's own table is allocated at
/// `min_cb` granularity and is never populated.
fn make_temporal<'a>(
    dpb: &'a Dpb,
    pictures: &'a PictureStore,
    rpl: &'a [RefPicList; 2],
    sh: &SliceHeader,
    collocated: Option<FrameRef>,
) -> Option<TemporalCtx<'a>> {
    let handle = collocated?;
    let frame = dpb.resolve(handle)?;
    let col_mvf = &pictures.get(handle)?.tab_mvf;
    Some(TemporalCtx {
        poc: sh.poc,
        col_frame: frame,
        col_mvf,
        cur_rpl: rpl,
        collocated_list: sh.collocated_list,
        temporal_mvp_enabled: sh.slice_temporal_mvp_enabled_flag,
    })
}

/// Motion compensation for one PU (FFmpeg's `hls_prediction_unit` MC part).
#[allow(clippy::too_many_arguments)]
fn mc_block(
    pictures: &PictureStore,
    pic: &mut Picture,
    rpl: &[RefPicList; 2],
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    mv: MvField,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
) -> Result<()> {
    let w = w as usize;
    let h = h as usize;
    let bit_depth = sps.bit_depth as u8;
    let weighted = (sh.slice_type == SliceType::P && pps.weighted_pred_flag)
        || (sh.slice_type == SliceType::B && pps.weighted_bipred_flag);

    let get_ref = |list: usize, idx: usize| -> Option<&Picture> {
        let handle = *rpl.get(list)?.r#ref.get(idx)?;
        handle.and_then(|h| pictures.get(h))
    };
    let ref0 = if mv.pred_flag.has_l0() {
        get_ref(L0, mv.ref_idx[0].max(0) as usize)
    } else {
        None
    };
    let ref1 = if mv.pred_flag.has_l1() {
        get_ref(L1, mv.ref_idx[1].max(0) as usize)
    } else {
        None
    };
    // FFmpeg's hls_prediction_unit() resolves L0 and L1 independently: an
    // L1-only PU must still run MC even when there is no L0 reference. The
    // l0 binding is only read by the L0 and BI branches below, so fall back to
    // the L1 reference for L1-only PUs (never dereferenced there).
    if mv.pred_flag.has_l0() && ref0.is_none() {
        return Ok(());
    }
    let Some(r0) = ref0.or(ref1) else {
        return Ok(());
    };

    let luma_params = |mv: Mv| -> dsp::inter::McParams {
        let mx = (i32::from(mv.x) & 3) as usize;
        let my = (i32::from(mv.y) & 3) as usize;
        dsp::inter::McParams::new(bit_depth, mx, my).unwrap_or(dsp::inter::McParams {
            bit_depth,
            mx: 0,
            my: 0,
        })
    };
    let chroma_params = |mv: Mv| -> dsp::inter::McParams {
        let hshift = sps.hshift[1];
        let vshift = sps.vshift[1];
        let mx = ((i32::from(mv.x) & ((1 << (2 + hshift)) - 1)) << (1 - hshift)) as usize;
        let my = ((i32::from(mv.y) & ((1 << (2 + vshift)) - 1)) << (1 - vshift)) as usize;
        dsp::inter::McParams::new(sps.bit_depth_chroma as u8, mx, my).unwrap_or(
            dsp::inter::McParams {
                bit_depth: sps.bit_depth_chroma as u8,
                mx: 0,
                my: 0,
            },
        )
    };

    // Signed origins: FFmpeg's emulated_edge_mc() clamps every filter tap to
    // the picture, so a block origin above/left of the picture must keep its
    // true (negative) position. Clamping the origin itself would shift the
    // interpolation phase and read wrong rows near the top/left edge.
    let luma_origin = |mv: Mv| -> (i64, i64) {
        (
            i64::from(crate::picture::PAD as i32 + x0 + (i32::from(mv.x) >> 2)),
            i64::from(crate::picture::PAD as i32 + y0 + (i32::from(mv.y) >> 2)),
        )
    };
    let chroma_origin = |mv: Mv| -> (i64, i64) {
        (
            i64::from(
                crate::picture::PAD as i32
                    + (x0 >> sps.hshift[1])
                    + (i32::from(mv.x) >> (2 + sps.hshift[1])),
            ),
            i64::from(
                crate::picture::PAD as i32
                    + (y0 >> sps.vshift[1])
                    + (i32::from(mv.y) >> (2 + sps.vshift[1])),
            ),
        )
    };

    let dst_base = pic.index(0, x0 as usize, y0 as usize);
    let dst = &mut pic.planes[0][dst_base..];
    let pwt = sh.pred_weight_table.as_ref();
    // FFmpeg's weight_flag: weighted slices always take the *_w_* MC functions.
    // Identity weights reproduce the unweighted result exactly, so this is
    // equivalent to skipping the call when nothing is weighted.
    let uni_w =
        |list: usize, idx: usize, luma: bool, comp: usize| -> Option<dsp::inter::UniWeight> {
            let t = pwt?;
            let (denom, wx, ox) = if luma {
                let (w, o) = if list == L0 {
                    (t.luma_weight_l0[idx], t.luma_offset_l0[idx])
                } else {
                    (t.luma_weight_l1[idx], t.luma_offset_l1[idx])
                };
                (t.luma_log2_weight_denom, w, o)
            } else {
                let (w, o) = if list == L0 {
                    (t.chroma_weight_l0[idx][comp], t.chroma_offset_l0[idx][comp])
                } else {
                    (t.chroma_weight_l1[idx][comp], t.chroma_offset_l1[idx][comp])
                };
                (t.chroma_log2_weight_denom, w, o)
            };
            Some(dsp::inter::UniWeight {
                denom: denom as u8,
                wx,
                ox,
            })
        };
    if mv.pred_flag == PredFlag::L0 {
        let (rx, ry) = luma_origin(mv.mv[0]);
        let params = luma_params(mv.mv[0]);
        let idx = mv.ref_idx[0].max(0) as usize;
        let weight = if weighted {
            uni_w(L0, idx, true, 0)
        } else {
            None
        };
        if let Some(weight) = weight {
            dsp::inter::uni_w_luma(
                dst,
                pic.stride[0],
                &r0.planes[0],
                r0.stride[0],
                w,
                h,
                rx,
                ry,
                params,
                weight,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        } else {
            dsp::inter::uni_luma(
                dst,
                pic.stride[0],
                &r0.planes[0],
                r0.stride[0],
                w,
                h,
                rx,
                ry,
                params,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        }
    } else if mv.pred_flag == PredFlag::L1 && ref1.is_some() {
        let r1 = ref1.unwrap();
        let (rx, ry) = luma_origin(mv.mv[1]);
        let params = luma_params(mv.mv[1]);
        let idx = mv.ref_idx[1].max(0) as usize;
        let weight = if weighted {
            uni_w(L1, idx, true, 0)
        } else {
            None
        };
        if let Some(weight) = weight {
            dsp::inter::uni_w_luma(
                dst,
                pic.stride[0],
                &r1.planes[0],
                r1.stride[0],
                w,
                h,
                rx,
                ry,
                params,
                weight,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        } else {
            dsp::inter::uni_luma(
                dst,
                pic.stride[0],
                &r1.planes[0],
                r1.stride[0],
                w,
                h,
                rx,
                ry,
                params,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        }
    } else if mv.pred_flag == PredFlag::BI {
        let Some(r1) = ref1 else { return Ok(()) };
        let (rx0, ry0) = luma_origin(mv.mv[0]);
        let (rx1, ry1) = luma_origin(mv.mv[1]);
        let p0 = luma_params(mv.mv[0]);
        let p1 = luma_params(mv.mv[1]);
        let idx0 = mv.ref_idx[0].max(0) as usize;
        let idx1 = mv.ref_idx[1].max(0) as usize;
        // FFmpeg's luma_mc_bi(): filter ref0 into the 14-bit temp buffer first,
        // then run the (optionally weighted) second MC on ref1.
        let mut first = vec![0i16; h * dsp::MAX_PB_SIZE];
        dsp::inter::put_luma(
            &mut first,
            dsp::MAX_PB_SIZE,
            &r0.planes[0],
            r0.stride[0],
            w,
            h,
            rx0,
            ry0,
            p0,
        )
        .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        let weight = if weighted {
            pwt.map(|t| dsp::inter::BiWeight {
                denom: t.luma_log2_weight_denom as u8,
                wx0: t.luma_weight_l0[idx0],
                wx1: t.luma_weight_l1[idx1],
                ox: t.luma_offset_l0[idx0] + t.luma_offset_l1[idx1],
            })
        } else {
            None
        };
        if let Some(weight) = weight {
            dsp::inter::bi_w_luma(
                dst,
                pic.stride[0],
                &r1.planes[0],
                r1.stride[0],
                &first,
                dsp::MAX_PB_SIZE,
                w,
                h,
                rx1,
                ry1,
                p1,
                weight,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        } else {
            dsp::inter::bi_luma(
                dst,
                pic.stride[0],
                &r1.planes[0],
                r1.stride[0],
                &first,
                dsp::MAX_PB_SIZE,
                w,
                h,
                rx1,
                ry1,
                p1,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        }
    }

    if sps.chroma_format_idc == 0 {
        return Ok(());
    }
    let cw = w >> sps.hshift[1];
    let ch = h >> sps.vshift[1];
    for c in 1..=2 {
        let dst_base = pic.index(
            c,
            x0 as usize >> sps.hshift[1],
            y0 as usize >> sps.vshift[1],
        );
        let dst = &mut pic.planes[c][dst_base..];
        if mv.pred_flag == PredFlag::L0 {
            let (rx, ry) = chroma_origin(mv.mv[0]);
            let params = chroma_params(mv.mv[0]);
            let idx = mv.ref_idx[0].max(0) as usize;
            let weight = if weighted {
                uni_w(L0, idx, false, c - 1)
            } else {
                None
            };
            if let Some(weight) = weight {
                dsp::inter::uni_w_chroma(
                    dst,
                    pic.stride[c],
                    &r0.planes[c],
                    r0.stride[c],
                    cw,
                    ch,
                    rx,
                    ry,
                    params,
                    weight,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            } else {
                dsp::inter::uni_chroma(
                    dst,
                    pic.stride[c],
                    &r0.planes[c],
                    r0.stride[c],
                    cw,
                    ch,
                    rx,
                    ry,
                    params,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            }
        } else if mv.pred_flag == PredFlag::L1 && ref1.is_some() {
            let r1 = ref1.unwrap();
            let (rx, ry) = chroma_origin(mv.mv[1]);
            let params = chroma_params(mv.mv[1]);
            let idx = mv.ref_idx[1].max(0) as usize;
            let weight = if weighted {
                uni_w(L1, idx, false, c - 1)
            } else {
                None
            };
            if let Some(weight) = weight {
                dsp::inter::uni_w_chroma(
                    dst,
                    pic.stride[c],
                    &r1.planes[c],
                    r1.stride[c],
                    cw,
                    ch,
                    rx,
                    ry,
                    params,
                    weight,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            } else {
                dsp::inter::uni_chroma(
                    dst,
                    pic.stride[c],
                    &r1.planes[c],
                    r1.stride[c],
                    cw,
                    ch,
                    rx,
                    ry,
                    params,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            }
        } else if mv.pred_flag == PredFlag::BI {
            let Some(r1) = ref1 else { return Ok(()) };
            let (rx0, ry0) = chroma_origin(mv.mv[0]);
            let (rx1, ry1) = chroma_origin(mv.mv[1]);
            let p0 = chroma_params(mv.mv[0]);
            let p1 = chroma_params(mv.mv[1]);
            let idx0 = mv.ref_idx[0].max(0) as usize;
            let idx1 = mv.ref_idx[1].max(0) as usize;
            // Same order as FFmpeg's chroma_mc_bi(): ref0 first, then the
            // (optionally weighted) second MC on ref1.
            let mut first = vec![0i16; ch * dsp::MAX_PB_SIZE];
            dsp::inter::put_chroma(
                &mut first,
                dsp::MAX_PB_SIZE,
                &r0.planes[c],
                r0.stride[c],
                cw,
                ch,
                rx0,
                ry0,
                p0,
            )
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            let weight = if weighted {
                pwt.map(|t| dsp::inter::BiWeight {
                    denom: t.chroma_log2_weight_denom as u8,
                    wx0: t.chroma_weight_l0[idx0][c - 1],
                    wx1: t.chroma_weight_l1[idx1][c - 1],
                    ox: t.chroma_offset_l0[idx0][c - 1] + t.chroma_offset_l1[idx1][c - 1],
                })
            } else {
                None
            };
            if let Some(weight) = weight {
                dsp::inter::bi_w_chroma(
                    dst,
                    pic.stride[c],
                    &r1.planes[c],
                    r1.stride[c],
                    &first,
                    dsp::MAX_PB_SIZE,
                    cw,
                    ch,
                    rx1,
                    ry1,
                    p1,
                    weight,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            } else {
                dsp::inter::bi_chroma(
                    dst,
                    pic.stride[c],
                    &r1.planes[c],
                    r1.stride[c],
                    &first,
                    dsp::MAX_PB_SIZE,
                    cw,
                    ch,
                    rx1,
                    ry1,
                    p1,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            }
        }
    }
    Ok(())
}

impl Decoder for HevcDecoder {
    fn send_packet(&mut self, packet: Option<&oxmpeg_core::packet::Packet>) -> Result<()> {
        match packet {
            Some(p) => {
                // FFmpeg's hevc_receive_frame(): extradata carried by the
                // packet (a mid-stream sample description change) is
                // re-parsed before the NAL units.
                for side in &p.side_data {
                    if side.data_type == oxmpeg_core::packet::PacketSideDataType::NewExtradata
                        && !side.data.is_empty()
                    {
                        self.update_extradata(&side.data)?;
                    }
                }
                let pts = p.pts;
                self.decode_packet(p.data.data(), pts)
            }
            None => {
                self.draining = true;
                if let Some(sub) = self.sub.as_mut() {
                    sub.send_packet(None)?;
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            if let Some(handle) = self.output_queue.pop_front() {
                let pic = match self.pictures.get(handle) {
                    Some(p) => p,
                    None => continue,
                };
                // FFmpeg's ff_hevc_output_frames: nb_output <= max_output and
                // nb_dpb <= max_dpb. We only emit frames already removed from
                // the DPB here, so their samples are complete.
                // The format must come from the picture itself: after a
                // parameter change the SPS list already holds the new SPS
                // while older pictures are still being drained.
                // A `match` here instead of `unwrap_or`: the fallback must not
                // run (and return) when the picture format is already known.
                let fmt = match oxmpeg_codec_hevc_ps::map_pixel_format(
                    pic.chroma_format_idc,
                    pic.bit_depth as u32,
                )
                .or_else(|| self.sps_pixfmt(handle))
                {
                    Some(f) => f,
                    None => match pic.bit_depth {
                        8 => PixelFormat::Yuv420p,
                        10 => PixelFormat::Yuv420p10le,
                        _ => return Err(Error::PatchwelcomeNotImplemented),
                    },
                };
                trace!(
                    fmt = fmt.name(),
                    pic_bit_depth = pic.bit_depth,
                    pic_chroma = pic.chroma_format_idc,
                    pic_w = pic.width,
                    pic_h = pic.height,
                    poc = pic.poc,
                    "HEVC receive_frame"
                );
                let (crop_l, crop_t, crop_r, crop_b) = self.pic_crop(handle);
                let (width, height, planes) = pic.cropped_planes(crop_l, crop_t, crop_r, crop_b);
                let planes = planes
                    .into_iter()
                    .map(|(data, linesize)| FramePlane {
                        buffer: Buffer::from_slice(&data),
                        offset: 0,
                        linesize,
                    })
                    .collect::<Vec<_>>();
                let mut frame = Frame::new_video(width as u32, height as u32, fmt);
                frame.pts = self.pts_for(handle);
                frame.pkt_dts = frame.pts;
                if let oxmpeg_core::frame::FrameData::Video(ref mut video) = frame.data {
                    video.planes = planes;
                    video.picture_type = self.pic_type(handle);
                }
                if self.pic_key(handle) {
                    frame.flags |= oxmpeg_core::frame::FrameFlags::KEY;
                }
                if let Some(alpha) = self.alpha_out.pop_front() {
                    frame = merge_alpha_frame(frame, alpha);
                }
                return Ok(frame);
            }
            if self.draining {
                self.pump_sub()?;
                self.flush_outputs(false)?;
                if self.output_queue.is_empty() {
                    return Err(Error::Eof);
                }
            } else {
                return Err(Error::Again);
            }
        }
    }

    fn flush(&mut self) {
        if let Some(sub) = self.sub.as_mut() {
            sub.flush();
        }
        self.alpha_out.clear();
        self.ps = ParamSets::new();
        self.dpb.flush();
        self.pictures.clear();
        self.output_queue.clear();
        self.cur_ref = None;
        self.draining = false;
        self.poc_tid0 = 0;
        // FFmpeg's hevc_decode_flush() sets s->eos = 1; the next packet then
        // starts with last_eos = 1.
        self.last_eos = false;
        self.eos = true;
        self.no_rasl_output_flag = false;
        self.skipping_frame = false;
        self.slice_initialized = false;
        self.last_sps = None;
        self.filter_pps = None;
        self.filter_sps = None;
        let _ = &self.params;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

// Small accessors used by `receive_frame`. They keep the borrow of `self`
// simple by deferring lookups until after the picture has been cloned.
impl HevcDecoder {
    fn sps_pixfmt(&self, handle: FrameRef) -> Option<PixelFormat> {
        // FFmpeg reads the pixel format from the picture's own SPS
        // (`cur_frame->pps->sps`), not from the latest parameter set: after a
        // new SPS arrives, pending pictures must keep their format.
        let pic = self.pictures.get(handle)?;
        pic.pix_fmt.or_else(|| {
            oxmpeg_codec_hevc_ps::map_pixel_format(pic.chroma_format_idc, pic.bit_depth as u32)
        })
    }
    fn pic_crop(&self, handle: FrameRef) -> (u32, u32, u32, u32) {
        // FFmpeg crops with the window of the picture's own SPS; the most
        // recently parsed SPS may belong to a later picture.
        self.pictures.get(handle).map_or((0, 0, 0, 0), |p| p.crop)
    }
    fn pts_for(&self, handle: FrameRef) -> i64 {
        self.pictures.get(handle).map_or(self.pts, |p| p.pts)
    }
    fn pic_type(&self, _handle: FrameRef) -> PictureType {
        PictureType::None
    }
    fn pic_key(&self, _handle: FrameRef) -> bool {
        false
    }
}

struct HevcDecoderFactory;

impl DecoderFactory for HevcDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC / H.265 (native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSY.union(CodecProperties::REORDER),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(HevcDecoder::new(params)?))
    }
}

inventory::submit!(&HevcDecoderFactory as &dyn DecoderFactory);

/// Combine a decoded base-layer frame with the alpha layer's luma plane,
/// producing FFmpeg's YUVA420P output. FFmpeg points the alpha frame's luma at
/// the base frame's alpha plane (`refs.c:100`); copying the samples is the same
/// result without sharing the buffer.
fn merge_alpha_frame(mut base: Frame, alpha: Frame) -> Frame {
    if let (FrameData::Video(base_video), FrameData::Video(alpha_video)) =
        (&mut base.data, alpha.data)
        && base_video.format == PixelFormat::Yuv420p
        && alpha_video.format == PixelFormat::Yuv420p
        && let Some(plane) = alpha_video.planes.into_iter().next()
    {
        base_video.planes.push(plane);
        base_video.format = PixelFormat::Yuva420p;
    }
    base
}
