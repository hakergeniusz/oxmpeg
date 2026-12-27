//! Video, sequence and picture parameter set syntax writers
//! (H.265 7.3.2.1, 7.3.2.2, 7.3.2.3 and 7.3.3).
//!
//! The encoder emits one VPS, SPS and PPS for the whole session: Main
//! profile, 8-bit 4:2:0, a `ctu_size`-sized CTB (default 32) that is also the
//! maximum CU and PCM block, a minimum coding block of 8, 4x4..16x16 transform
//! blocks with a residual quadtree up to `tu_depth` splits, PCM enabled, one
//! sub-layer and no VUI. Source pictures are padded (edge replication, in the
//! encoder) up to whole CTBs; when that padding is nonzero the SPS signals the
//! coded size in `pic_width/height_in_luma_samples` and crops it back with the
//! conformance window, exactly like reference HEVC encoders. PPS 0 is always
//! written; with weighted prediction a PPS 1 with `weighted_pred_flag` and
//! `weighted_bipred_flag` is sent in-band before the first slice that uses it.

use crate::bitwriter::BitWriter;

/// The default CTB size in luma samples: 32. Measured against 16 on three
/// FATE-derived clips at four QPs (luma BD-rate): 32 gains 3.97 % at ~1.4x
/// encode time, 64 gains 3.24 % at ~1.5x, so 32 is the best default. 16 and
/// 64 remain selectable through the `ctu_size` option.
pub const CTB_SIZE: u32 = 32;
/// `log2` of the minimum coding block size (8): a CTB can split down to 8x8.
pub const MIN_CB_LOG2: u32 = 3;

/// `(general_level_idc, MaxLumaPs)` from H.265 Table A.8, in increasing order.
/// Level 1b is not a HEVC level; the table starts at level 1.
const LEVEL_MAX_LUMA_PS: [(u8, u64); 13] = [
    (30, 36_864),      // 1
    (60, 122_880),     // 2
    (63, 245_760),     // 2.1
    (90, 552_960),     // 3
    (93, 983_040),     // 3.1
    (120, 2_228_224),  // 4
    (123, 2_228_224),  // 4.1
    (150, 8_912_896),  // 5
    (153, 8_912_896),  // 5.1
    (156, 8_912_896),  // 5.2
    (180, 35_651_584), // 6
    (183, 35_651_584), // 6.1
    (186, 35_651_584), // 6.2
];

/// Sub-pel motion-search policy (`me_subpel` option).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubpelSearch {
    /// The historical refinement: nine quarter-pel positions in the positive
    /// quadrant of the best integer vector, scored by SSD.
    #[default]
    Legacy,
    /// Full refinement: the eight half-pel neighbours of the integer best,
    /// then the eight quarter-pel neighbours of that half-pel best, both
    /// scored by SATD. HEVC interpolates half-pel luma with an 8-tap filter
    /// and quarter-pel with a 7-tap one, so the quarter-pel grid is only
    /// reachable through the half-pel stage.
    Full,
}

/// Geometry and parameter-set state shared by all pictures of a session.
#[derive(Debug, Clone)]
pub struct EncoderParams {
    /// Source picture width in luma samples, as requested by the caller.
    pub source_width: u32,
    /// Source picture height in luma samples, as requested by the caller.
    pub source_height: u32,
    /// Visible picture width in luma samples after conformance-window
    /// cropping. Equal to `source_width` rounded down to an even number:
    /// 4:2:0 conformance offsets are in units of 2 luma samples
    /// (SubWidthC/SubHeightC), so an odd source dimension cannot be
    /// represented exactly (reference encoders likewise floor to even).
    pub visible_width: u32,
    /// Visible picture height in luma samples (see `visible_width`).
    pub visible_height: u32,
    /// `conf_win_right_offset` in signalled units (chroma samples, i.e.
    /// 2 luma samples each for 4:2:0); 0 when no window is signalled.
    pub conf_win_right: u32,
    /// `conf_win_bottom_offset` in signalled units (see `conf_win_right`).
    pub conf_win_bottom: u32,
    /// Coded picture width in luma samples (a multiple of `ctu_size`): the source
    /// width padded up to whole CTBs, signalled in the SPS.
    pub width: u32,
    /// Coded picture height in luma samples (a multiple of `ctu_size`).
    pub height: u32,
    /// Width in CTBs.
    pub ctb_width: u32,
    /// Height in CTBs.
    pub ctb_height: u32,
    /// `general_level_idc` signalled in the PTL.
    pub level_idc: u8,
    /// In-loop deblocking filter enabled in the PPS.
    pub deblock: bool,
    /// `pps_beta_offset_div2` (doubled into the slice header's beta offset).
    pub deblock_beta_div2: i32,
    /// `pps_tc_offset_div2` (doubled into the slice header's tc offset).
    pub deblock_tc_div2: i32,
    /// Pick the deblocking offsets of every picture by measuring the
    /// filtered reconstruction, and signal them in the slice header
    /// (`deblocking_filter_override_enabled_flag` in the PPS).
    pub deblock_search: bool,
    /// Sample adaptive offset enabled in the SPS.
    pub sao: bool,
    /// Scale of the RD lambda used only by the SAO decision. SAO is an
    /// in-loop filter: the filtered picture is also the reference for later
    /// pictures, so its distortion is worth more than the picture lambda
    /// (calibrated for residual coding) says. 1.0 reproduces the old decision.
    pub sao_lambda_scale: f64,
    /// `max_transform_hierarchy_depth_intra`/`_inter`: how many times a
    /// transform tree may split below the CU size (0 = one TU per CU).
    pub tu_depth: u32,
    /// Number of B pictures between two anchors (0 = P-only low delay).
    /// Nonzero enables reordering, temporal MVP and a larger DPB in the SPS.
    pub bframes: u32,
    /// Maximum number of past reference pictures kept in the DPB and offered
    /// to each list (1 disables multi-reference prediction). The DPB size in
    /// the VPS is derived from it.
    pub max_refs: u32,
    /// Weighted prediction: a second PPS with `weighted_pred_flag` and
    /// `weighted_bipred_flag` is written, and a P/B slice references it
    /// (carrying its `pred_weight_table`) only when the per-picture weights
    /// estimated by least squares beat the unweighted encode in RD cost.
    pub weighted_pred: bool,
    /// `transform_skip_enabled_flag`: let 4x4 residual blocks code their
    /// residual without the transform. When on, every coded 4x4 block codes
    /// the flag bin, and the encoder picks the lower-RD of the two.
    pub transform_skip: bool,
    /// `transform_skip_rotation_enabled_flag` (SPS range extension): rotate
    /// intra 4x4 transform-skip residuals by 90 degrees before the
    /// transform-skip dequantisation (H.265 8.6.3). Only meaningful with
    /// [`Self::transform_skip`]; the encoder applies the same rotation to its
    /// reconstruction so the prediction loop stays decoder-exact.
    pub transform_skip_rotation: bool,
    /// Sub-pel motion-search policy (see [`SubpelSearch`]).
    pub me_subpel: SubpelSearch,
    /// CTB size in luma samples: 32 (default), 16 or 64. The coding quadtree
    /// splits a CTB down to the 8x8 minimum coding block; a larger CTB gives
    /// the rate-distortion search more shapes to choose from.
    pub ctu_size: u32,
    /// Maximum coding-tree depth below the CTB that the RD search may split
    /// to (0 = code each CTB as one CU; a 64x64 CTB still splits once because
    /// the intra/DSP kernels top out at 32x32). Defaults to the full depth
    /// `log2(ctu_size) - log2(8)`. This is a search limit, not signalled
    /// syntax: a capped node simply codes `split_cu_flag = 0`.
    pub max_cu_depth: u32,
}

impl EncoderParams {
    /// The lowest level whose `MaxLumaPs` and picture-size limits fit this
    /// picture (H.265 A.4.1), or level 6.2 for pictures larger than any level.
    fn level_idc(width: u32, height: u32) -> u8 {
        let luma = u64::from(width) * u64::from(height);
        LEVEL_MAX_LUMA_PS
            .iter()
            .find(|&&(_, max_luma_ps)| {
                luma <= max_luma_ps
                    && u64::from(width) * u64::from(width) <= 8 * max_luma_ps
                    && u64::from(height) * u64::from(height) <= 8 * max_luma_ps
            })
            .map_or(186, |&(level_idc, _)| level_idc)
    }

    /// `log2` of the CTB size.
    pub fn ctb_log2(&self) -> u32 {
        self.ctu_size.trailing_zeros()
    }

    /// The full coding-tree depth: `log2(ctu) - log2(min CB)`.
    pub fn full_cu_depth(&self) -> u32 {
        self.ctb_log2() - MIN_CB_LOG2
    }

    /// Validate the picture size and derive the CTB geometry.
    ///
    /// The coded picture is the source padded up to whole CTBs
    /// (the encoder edge-replicates the padding). When padding is needed
    /// the SPS writes the coded size and crops it back with
    /// `conf_win_right/bottom_offset`, in units of SubWidthC/SubHeightC
    /// (2 luma samples for 4:2:0, H.265 7.4.3.2 and the `read_window`
    /// derivation in FFmpeg's `ps.c`). An odd source dimension therefore
    /// displays rounded down to the nearest even size, like libx265 under
    /// FFmpeg; dimensions below 2 luma samples have no visible sample at
    /// all and are rejected.
    pub fn new(width: u32, height: u32) -> oxmpeg_core::Result<Self> {
        Self::with_ctu_size(width, height, CTB_SIZE)
    }

    /// Like [`Self::new`] with an explicit CTB size (16, 32 or 64), the
    /// `ctu_size` option. The minimum coding block stays 8, the maximum
    /// transform block 16.
    pub fn with_ctu_size(width: u32, height: u32, ctu_size: u32) -> oxmpeg_core::Result<Self> {
        use oxmpeg_core::Error;
        if !matches!(ctu_size, 16 | 32 | 64) {
            return Err(Error::InvalidArgument);
        }
        let visible_width = width & !1;
        let visible_height = height & !1;
        if visible_width == 0 || visible_height == 0 {
            return Err(Error::InvalidArgument);
        }
        let coded_width = width
            .div_ceil(ctu_size)
            .checked_mul(ctu_size)
            .ok_or(Error::InvalidArgument)?;
        let coded_height = height
            .div_ceil(ctu_size)
            .checked_mul(ctu_size)
            .ok_or(Error::InvalidArgument)?;
        Ok(Self {
            source_width: width,
            source_height: height,
            visible_width,
            visible_height,
            conf_win_right: (coded_width - visible_width) / 2,
            conf_win_bottom: (coded_height - visible_height) / 2,
            width: coded_width,
            height: coded_height,
            ctb_width: coded_width / ctu_size,
            ctb_height: coded_height / ctu_size,
            level_idc: Self::level_idc(coded_width, coded_height),
            deblock: true,
            deblock_beta_div2: 0,
            deblock_tc_div2: 0,
            deblock_search: true,
            sao: true,
            sao_lambda_scale: 0.5,
            tu_depth: 0,
            bframes: 0,
            max_refs: 2,
            weighted_pred: false,
            transform_skip: false,
            transform_skip_rotation: false,
            me_subpel: SubpelSearch::Legacy,
            ctu_size,
            max_cu_depth: ctu_size.trailing_zeros() - MIN_CB_LOG2,
        })
    }

    /// DPB size in pictures: references plus reorder depth plus the current
    /// picture. B pictures need two anchors and two pending outputs.
    fn max_dec_pic_buffering(&self) -> u32 {
        (self.max_refs + self.bframes + 1).max(if self.bframes > 0 { 5 } else { 3 })
    }

    /// Pictures held for display reordering.
    fn max_num_reorder_pics(&self) -> u32 {
        self.bframes
    }

    /// `profile_tier_level( profilePresentFlag = 1, maxNumSubLayersMinus1 = 0 )`
    /// (H.265 7.3.3) for Main profile, Main tier, 8-bit 4:2:0.
    fn profile_tier_level(&self, bw: &mut BitWriter) {
        bw.put_bits(0, 2); // general_profile_space
        bw.put_bit(false); // general_tier_flag: Main tier
        bw.put_bits(1, 5); // general_profile_idc: Main
        for j in 0..32 {
            // general_profile_compatibility_flag[j]: only [1] (Main).
            bw.put_bit(j == 1);
        }
        bw.put_bit(true); // general_progressive_source_flag
        bw.put_bit(false); // general_interlaced_source_flag
        bw.put_bit(true); // general_non_packed_constraint_flag
        bw.put_bit(true); // general_frame_only_constraint_flag
        // Main profile takes the 43 all-zero constraint bits
        // (general_reserved_zero_43bits).
        bw.put_bits(0, 32);
        bw.put_bits(0, 11);
        bw.put_bit(false); // general_inbld_flag
        bw.put_bits(u32::from(self.level_idc), 8); // general_level_idc
        // maxNumSubLayersMinus1 == 0: no sub-layer PTL syntax.
    }

    /// The VPS RBSP (without the NAL header), `video_parameter_set_rbsp()`.
    pub fn vps_rbsp(&self) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(16);
        bw.put_bits(0, 4); // vps_video_parameter_set_id
        bw.put_bit(true); // vps_base_layer_internal_flag
        bw.put_bit(true); // vps_base_layer_available_flag
        bw.put_bits(0, 6); // vps_max_layers_minus1
        bw.put_bits(0, 3); // vps_max_sub_layers_minus1
        bw.put_bit(true); // vps_temporal_id_nesting_flag
        bw.put_bits(0xFFFF, 16); // vps_reserved_0xffff_16bits
        self.profile_tier_level(&mut bw);
        bw.put_bit(false); // vps_sub_layer_ordering_info_present_flag
        // References, reordered outputs and the current picture must fit.
        bw.put_ue(self.max_dec_pic_buffering() - 1); // vps_max_dec_pic_buffering_minus1[0]
        bw.put_ue(self.max_num_reorder_pics()); // vps_max_num_reorder_pics[0]
        bw.put_ue(0); // vps_max_latency_increase_plus1[0]
        bw.put_bits(0, 6); // vps_max_layer_id
        bw.put_ue(0); // vps_num_layer_sets_minus1
        bw.put_bit(false); // vps_timing_info_present_flag
        bw.put_bit(false); // vps_extension_flag
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    /// The SPS RBSP (without the NAL header), `seq_parameter_set_rbsp()`.
    pub fn sps_rbsp(&self) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(32);
        bw.put_bits(0, 4); // sps_video_parameter_set_id
        bw.put_bits(0, 3); // sps_max_sub_layers_minus1
        bw.put_bit(true); // sps_temporal_id_nesting_flag
        self.profile_tier_level(&mut bw);
        bw.put_ue(0); // sps_seq_parameter_set_id
        bw.put_ue(1); // chroma_format_idc: 4:2:0
        bw.put_ue(self.width); // pic_width_in_luma_samples (coded, CTB-padded)
        bw.put_ue(self.height); // pic_height_in_luma_samples (coded, CTB-padded)
        if self.conf_win_right != 0 || self.conf_win_bottom != 0 {
            bw.put_bit(true); // conformance_window_flag
            bw.put_ue(0); // conf_win_left_offset
            bw.put_ue(self.conf_win_right); // conf_win_right_offset
            bw.put_ue(0); // conf_win_top_offset
            bw.put_ue(self.conf_win_bottom); // conf_win_bottom_offset
        } else {
            bw.put_bit(false); // conformance_window_flag
        }
        bw.put_ue(0); // bit_depth_luma_minus8
        bw.put_ue(0); // bit_depth_chroma_minus8
        bw.put_ue(0); // log2_max_pic_order_cnt_lsb_minus4
        bw.put_bit(false); // sps_sub_layer_ordering_info_present_flag
        bw.put_ue(self.max_dec_pic_buffering() - 1); // sps_max_dec_pic_buffering_minus1[0]
        bw.put_ue(self.max_num_reorder_pics()); // sps_max_num_reorder_pics[0]
        bw.put_ue(0); // sps_max_latency_increase_plus1[0]
        bw.put_ue(MIN_CB_LOG2 - 3); // log2_min_luma_coding_block_size_minus3
        bw.put_ue(self.ctb_log2() - MIN_CB_LOG2); // log2_diff_max_min_luma_coding_block_size
        bw.put_ue(0); // log2_min_luma_transform_block_size_minus2: 4x4
        bw.put_ue(2); // log2_diff_max_min_luma_transform_block_size: 16x16
        bw.put_ue(self.tu_depth); // max_transform_hierarchy_depth_inter
        bw.put_ue(self.tu_depth); // max_transform_hierarchy_depth_intra
        bw.put_bit(false); // scaling_list_enabled_flag
        bw.put_bit(false); // amp_enabled_flag
        bw.put_bit(self.sao); // sample_adaptive_offset_enabled_flag
        bw.put_bit(true); // pcm_enabled_flag
        bw.put_bits(7, 4); // pcm_sample_bit_depth_luma_minus1
        bw.put_bits(7, 4); // pcm_sample_bit_depth_chroma_minus1
        bw.put_ue(self.ctb_log2() - 3); // log2_min_pcm_luma_coding_block_size_minus3
        bw.put_ue(0); // log2_diff_max_min_pcm_luma_coding_block_size
        bw.put_bit(true); // pcm_loop_filter_disabled_flag
        // One short-term RPS: the previous picture (delta POC 1, used).
        bw.put_ue(1); // num_short_term_ref_pic_sets
        bw.put_ue(1); // num_negative_pics
        bw.put_ue(0); // num_positive_pics
        bw.put_ue(0); // delta_poc_s0_minus1[0]
        bw.put_bit(true); // used_by_curr_pic_s0_flag[0]
        bw.put_bit(false); // long_term_ref_pics_present_flag
        // Temporal MVP gives B slices their collocated merge/AMVP candidate.
        bw.put_bit(self.bframes > 0); // sps_temporal_mvp_enabled_flag
        bw.put_bit(false); // strong_intra_smoothing_enabled_flag
        bw.put_bit(false); // vui_parameters_present_flag
        if self.transform_skip && self.transform_skip_rotation {
            // SPS range extension (H.265 7.3.2.2.2), only the transform-skip
            // rotation flag: intra 4x4 transform-skip blocks are rotated
            // before the transform-skip dequantisation.
            bw.put_bit(true); // sps_extension_present_flag
            bw.put_bit(true); // sps_range_extension_flag
            bw.put_bit(false); // sps_multilayer_extension_flag
            bw.put_bit(false); // sps_3d_extension_flag
            bw.put_bit(false); // sps_scc_extension_flag
            bw.put_bits(0, 4); // sps_extension_4bits
            bw.put_bit(true); // transform_skip_rotation_enabled_flag
            bw.put_bit(false); // transform_skip_context_enabled_flag
            bw.put_bit(false); // implicit_rdpcm_enabled_flag
            bw.put_bit(false); // explicit_rdpcm_enabled_flag
            bw.put_bit(false); // extended_precision_processing_flag
            bw.put_bit(false); // intra_smoothing_disabled_flag
            bw.put_bit(false); // high_precision_offsets_enabled_flag
            bw.put_bit(false); // persistent_rice_adaptation_enabled_flag
            bw.put_bit(false); // cabac_bypass_alignment_enabled_flag
        } else {
            bw.put_bit(false); // sps_extension_present_flag
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    /// The PPS RBSP (without the NAL header), `pic_parameter_set_rbsp()`:
    /// `id` is the PPS id, `weighted` sets `weighted_pred_flag` and
    /// `weighted_bipred_flag` (which make a `pred_weight_table` mandatory in
    /// P and B slices).
    pub fn pps_rbsp(&self, id: u32, weighted: bool) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(16);
        bw.put_ue(id); // pps_pic_parameter_set_id
        bw.put_ue(0); // pps_seq_parameter_set_id
        bw.put_bit(false); // dependent_slice_segments_enabled_flag
        bw.put_bit(false); // output_flag_present_flag
        bw.put_bits(0, 3); // num_extra_slice_header_bits
        bw.put_bit(false); // sign_data_hiding_enabled_flag
        bw.put_bit(false); // cabac_init_present_flag
        bw.put_ue(0); // num_ref_idx_l0_default_active_minus1
        bw.put_ue(0); // num_ref_idx_l1_default_active_minus1
        bw.put_se(0); // init_qp_minus26
        bw.put_bit(false); // constrained_intra_pred_flag
        // transform_skip_enabled_flag. log2_max_transform_skip_block_size is
        // a PPS range-extension field (H.265 7.3.2.3.2) that a Main-profile
        // stream does not carry: both decoders infer the default 2 (4x4).
        bw.put_bit(self.transform_skip);
        bw.put_bit(false); // cu_qp_delta_enabled_flag
        bw.put_se(0); // pps_cb_qp_offset
        bw.put_se(0); // pps_cr_qp_offset
        bw.put_bit(false); // pps_slice_chroma_qp_offsets_present_flag
        bw.put_bit(weighted); // weighted_pred_flag
        bw.put_bit(weighted); // weighted_bipred_flag
        bw.put_bit(false); // transquant_bypass_enabled_flag
        bw.put_bit(false); // tiles_enabled_flag
        bw.put_bit(false); // entropy_coding_sync_enabled_flag
        bw.put_bit(false); // pps_loop_filter_across_slices_enabled_flag
        bw.put_bit(true); // deblocking_filter_control_present_flag
        // With the per-picture offset search the slice header carries the
        // chosen offsets (H.265 7.3.6.1 slice_deblocking_filter_override_flag).
        bw.put_bit(self.deblock_search && self.deblock); // deblocking_filter_override_enabled_flag
        bw.put_bit(!self.deblock); // pps_deblocking_filter_disabled_flag
        if self.deblock {
            bw.put_se(self.deblock_beta_div2); // pps_beta_offset_div2
            bw.put_se(self.deblock_tc_div2); // pps_tc_offset_div2
        }
        bw.put_bit(false); // pps_scaling_list_data_present_flag
        bw.put_bit(false); // lists_modification_present_flag
        bw.put_ue(0); // log2_parallel_merge_level_minus2
        bw.put_bit(false); // slice_segment_header_extension_present_flag
        bw.put_bit(false); // pps_extension_present_flag
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_hevc_ps::{parse_pps, parse_sps, parse_vps};

    /// The calibrated SAO lambda scale is the default; 1.0 restores the old
    /// decision and is what the bit-exactness checks pin.
    #[test]
    fn sao_lambda_scale_defaults_to_half() {
        assert_eq!(EncoderParams::new(320, 240).unwrap().sao_lambda_scale, 0.5);
    }

    #[test]
    fn vps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new(320, 240).unwrap();
        let vps = parse_vps(&params.vps_rbsp()).unwrap();
        assert_eq!(vps.vps_id, 0);
        assert_eq!(vps.vps_max_sub_layers, 1);
        assert!(vps.vps_temporal_id_nesting_flag);
        assert_eq!(vps.ptl.profile_idc, 1);
    }

    #[test]
    fn sps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new(320, 256).unwrap();
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        assert_eq!(sps.sps_id, 0);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.width, 320);
        assert_eq!(sps.height, 256);
        assert_eq!(sps.log2_ctb_size, CTB_SIZE.trailing_zeros());
        assert_eq!(sps.log2_min_cb_size, MIN_CB_LOG2);
        assert_eq!(sps.log2_min_tb_size, 2);
        assert_eq!(sps.log2_max_trafo_size, 4);
        assert_eq!(sps.max_transform_hierarchy_depth_intra, params.tu_depth);
        assert!(sps.sao_enabled);
        assert!(sps.pcm_enabled);
        assert_eq!(sps.pcm.log2_min_pcm_cb_size, CTB_SIZE.trailing_zeros());
        assert_eq!(sps.pcm.log2_max_pcm_cb_size, CTB_SIZE.trailing_zeros());
        assert_eq!(sps.bit_depth, 8);
        assert_eq!(sps.ptl.profile_idc, 1);
        assert_eq!(sps.ptl.level_idc, u32::from(params.level_idc));
        assert_eq!(sps.st_rps.len(), 1);
        assert_eq!(sps.st_rps[0].num_negative_pics, 1);
        assert_eq!(sps.st_rps[0].delta_poc[0], -1);
        assert_eq!(sps.st_rps[0].used & 1, 1);
    }

    /// The CTB geometry is derived from `ctu_size` and signalled in the SPS,
    /// with the full coding-tree depth as the default search cap.
    #[test]
    fn ctu_size_drives_geometry_and_sps() {
        for ctu in [16u32, 32, 64] {
            let p = EncoderParams::with_ctu_size(64, 48, ctu).unwrap();
            assert_eq!(p.ctu_size, ctu);
            assert_eq!(p.ctb_width, p.width / ctu);
            assert_eq!(p.ctb_height, p.height / ctu);
            assert_eq!(p.max_cu_depth, ctu.trailing_zeros() - MIN_CB_LOG2);
            let sps = parse_sps(&p.sps_rbsp(), 0).unwrap();
            assert_eq!(sps.log2_ctb_size, ctu.trailing_zeros());
            assert_eq!(sps.log2_min_cb_size, MIN_CB_LOG2);
            assert_eq!(sps.pcm.log2_min_pcm_cb_size, ctu.trailing_zeros());
            assert_eq!(sps.pcm.log2_max_pcm_cb_size, ctu.trailing_zeros());
        }
        // Only the three HEVC CTB sizes are accepted.
        assert!(EncoderParams::with_ctu_size(64, 48, 8).is_err());
        assert!(EncoderParams::with_ctu_size(64, 48, 20).is_err());
        assert!(EncoderParams::with_ctu_size(64, 48, 128).is_err());
    }

    #[test]
    fn pps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new(64, 48).unwrap();
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        assert_eq!(pps.pps_id, 0);
        assert_eq!(pps.sps_id, 0);
        assert!(!pps.disable_dbf);
        assert_eq!(pps.beta_offset, 0);
        assert_eq!(pps.tc_offset, 0);
        // The per-picture offset search overrides the offsets in the slice
        // header, so the PPS must allow it.
        assert!(pps.deblocking_filter_override_enabled_flag);
        assert_eq!(pps.log2_sao_offset_scale_luma, 0);
        assert_eq!(pps.log2_sao_offset_scale_chroma, 0);
    }

    #[test]
    fn pps_transform_skip_roundtrips() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.transform_skip = true;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        assert!(pps.transform_skip_enabled_flag);
        assert_eq!(pps.log2_max_transform_skip_block_size, 2);

        let plain = EncoderParams::new(64, 48).unwrap();
        let pps = parse_pps(&plain.pps_rbsp(0, false), &sps).unwrap();
        assert!(!pps.transform_skip_enabled_flag);
    }

    #[test]
    fn sps_transform_skip_rotation_roundtrips() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.transform_skip = true;
        params.transform_skip_rotation = true;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        assert!(sps.extension_present);
        assert!(sps.range_extension);
        assert!(sps.range_ext.transform_skip_rotation_enabled);
        // The other range-extension flags stay off: this stream is still
        // Main-profile syntax apart from the rotation.
        assert!(!sps.range_ext.transform_skip_context_enabled);
        assert!(!sps.range_ext.implicit_rdpcm_enabled);
        assert!(!sps.range_ext.explicit_rdpcm_enabled);

        let plain = EncoderParams::new(64, 48).unwrap();
        let sps = parse_sps(&plain.sps_rbsp(), 0).unwrap();
        assert!(!sps.extension_present);
        assert!(!sps.range_ext.transform_skip_rotation_enabled);
    }

    #[test]
    fn b_frames_enable_reordering_and_temporal_mvp_in_the_sps() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.bframes = 2;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        assert!(sps.temporal_mvp_enabled);
        assert_eq!(sps.temporal_layer[0].max_dec_pic_buffering, 5);
        assert_eq!(sps.temporal_layer[0].num_reorder_pics, 2);
        let vps = parse_vps(&params.vps_rbsp()).unwrap();
        assert_eq!(vps.vps_max_dec_pic_buffering[0], 5);
        assert_eq!(vps.vps_num_reorder_pics[0], 2);
        // Default: no reordering, no temporal MVP.
        let plain = EncoderParams::new(64, 48).unwrap();
        let sps = parse_sps(&plain.sps_rbsp(), 0).unwrap();
        assert!(!sps.temporal_mvp_enabled);
        assert_eq!(sps.temporal_layer[0].num_reorder_pics, 0);
    }

    #[test]
    fn pps_weighted_prediction_flags_roundtrip() {
        let params = EncoderParams::new(64, 48).unwrap();
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = parse_pps(&params.pps_rbsp(1, true), &sps).unwrap();
        assert_eq!(pps.pps_id, 1);
        assert!(pps.weighted_pred_flag);
        assert!(pps.weighted_bipred_flag);
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        assert_eq!(pps.pps_id, 0);
        assert!(!pps.weighted_pred_flag);
        assert!(!pps.weighted_bipred_flag);
    }

    #[test]
    fn sao_can_be_disabled_in_the_sps() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.sao = false;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        assert!(!sps.sao_enabled);
    }

    #[test]
    fn pps_deblock_can_be_disabled_and_offset() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.deblock = false;
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        assert!(pps.disable_dbf);

        params.deblock = true;
        params.deblock_beta_div2 = 3;
        params.deblock_tc_div2 = -2;
        let pps = parse_pps(&params.pps_rbsp(0, false), &sps).unwrap();
        assert!(!pps.disable_dbf);
        assert_eq!(pps.beta_offset, 6);
        assert_eq!(pps.tc_offset, -4);
    }

    #[test]
    fn level_rises_with_picture_size() {
        assert_eq!(EncoderParams::new(64, 64).unwrap().level_idc, 30); // level 1
        assert_eq!(EncoderParams::new(1920, 1088).unwrap().level_idc, 120); // level 4
        assert_eq!(EncoderParams::new(7680, 4320).unwrap().level_idc, 180); // level 6
    }

    #[test]
    fn non_ctb_multiple_dimensions_pad_and_crop() {
        assert!(EncoderParams::new(0, 16).is_err());
        assert!(EncoderParams::new(16, 0).is_err());
        // Below 2 luma samples the visible (even) size would be empty.
        assert!(EncoderParams::new(1, 16).is_err());
        assert!(EncoderParams::new(16, 1).is_err());
        assert!(EncoderParams::new(16, 16).is_ok());
        let p = EncoderParams::new(24, 16).unwrap();
        assert_eq!((p.width, p.height), (32, 32)); // padded to whole 32 CTBs
        assert_eq!((p.visible_width, p.visible_height), (24, 16));
        assert_eq!(p.source_width, 24);
        assert_eq!(p.conf_win_right, 4); // (32 - 24) / 2
        assert_eq!(p.conf_win_bottom, 8); // (32 - 16) / 2
        let p = EncoderParams::new(16, 8).unwrap();
        assert_eq!((p.width, p.height), (32, 32));
        assert_eq!((p.visible_width, p.visible_height), (16, 8));
        assert_eq!(p.conf_win_bottom, 12); // (32 - 8) / 2
        // At the 16 CTB the same source pads less.
        let p = EncoderParams::with_ctu_size(16, 8, 16).unwrap();
        assert_eq!((p.width, p.height), (16, 16));
        assert_eq!(p.conf_win_bottom, 4);
    }

    #[test]
    fn sps_conformance_window_crops_to_source_size() {
        // 322x242 at the 32 CTB: coded 352x256 (11x8 CTBs), crop 30/14 luma
        // samples, i.e. 15/7 signalled units at SubWidthC/SubHeightC = 2.
        let p = EncoderParams::new(322, 242).unwrap();
        assert_eq!((p.width, p.height), (352, 256));
        assert_eq!((p.ctb_width, p.ctb_height), (11, 8));
        let sps = parse_sps(&p.sps_rbsp(), 0).unwrap();
        assert!(sps.conformance_window);
        assert_eq!(sps.width, 352);
        assert_eq!(sps.height, 256);
        assert_eq!(sps.cropped_width(), 322);
        assert_eq!(sps.cropped_height(), 242);
        // read_window multiplies units by 2, so stored offsets are luma.
        assert_eq!(sps.output_window.right_offset, 30);
        assert_eq!(sps.output_window.bottom_offset, 14);
        // An odd source size floors to even, like libx265 (crop unit 2).
        let p = EncoderParams::new(321, 241).unwrap();
        let sps = parse_sps(&p.sps_rbsp(), 0).unwrap();
        assert_eq!(sps.cropped_width(), 320);
        assert_eq!(sps.cropped_height(), 240);
        // CTB-aligned sizes signal no window: bit-identical to before.
        let p = EncoderParams::new(320, 256).unwrap();
        let sps = parse_sps(&p.sps_rbsp(), 0).unwrap();
        assert!(!sps.conformance_window);
        assert_eq!(sps.cropped_width(), 320);
    }
}
