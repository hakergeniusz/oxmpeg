//! Video, sequence and picture parameter set syntax writers
//! (H.265 7.3.2.1, 7.3.2.2, 7.3.2.3 and 7.3.3).
//!
//! The encoder emits one VPS and SPS for the whole session: Main profile,
//! 8-bit 4:2:0, a 16x16 CTB that is also the minimum coding block, 4x4..16x16
//! transform blocks with a residual quadtree up to `tu_depth` splits, PCM
//! enabled with a 16x16 PCM block, one sub-layer and no VUI. PPS 0 is always
//! written; with weighted prediction a PPS 1 with `weighted_pred_flag` and
//! `weighted_bipred_flag` is sent in-band before the first slice that uses it.

use crate::bitwriter::BitWriter;

/// The CTB size in luma samples: 16, the smallest HEVC coding tree block.
pub const CTB_SIZE: u32 = 16;
/// `log2(CTB_SIZE)`.
pub const CTB_LOG2: u32 = 4;
/// `log2` of the minimum coding block size (8), so a CTB can split once.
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

/// Geometry and parameter-set state shared by all pictures of a session.
#[derive(Debug, Clone)]
pub struct EncoderParams {
    /// Coded picture width in luma samples (a multiple of 16).
    pub width: u32,
    /// Coded picture height in luma samples (a multiple of 16).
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
    /// Sample adaptive offset enabled in the SPS.
    pub sao: bool,
    /// `max_transform_hierarchy_depth_intra`/`_inter`: how many times a
    /// transform tree may split below the CU size (0 = one TU per CU).
    pub tu_depth: u32,
    /// Number of B pictures between two anchors (0 = P-only low delay).
    /// Nonzero enables reordering, temporal MVP and a larger DPB in the SPS.
    pub bframes: u32,
    /// Weighted prediction: a second PPS with `weighted_pred_flag` and
    /// `weighted_bipred_flag` is written, and a P/B slice references it
    /// (carrying its `pred_weight_table`) only when the per-picture weights
    /// estimated by least squares beat the unweighted encode in RD cost.
    pub weighted_pred: bool,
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

    /// Validate the picture size and derive the CTB geometry.
    ///
    /// The coded picture is exactly the visible picture: dimensions must be
    /// multiples of the 16x16 CTB, so no conformance window is written.
    pub fn new(width: u32, height: u32) -> oxmpeg_core::Result<Self> {
        use oxmpeg_core::Error;
        if width == 0
            || height == 0
            || !width.is_multiple_of(CTB_SIZE)
            || !height.is_multiple_of(CTB_SIZE)
        {
            return Err(Error::InvalidArgument);
        }
        Ok(Self {
            width,
            height,
            ctb_width: width / CTB_SIZE,
            ctb_height: height / CTB_SIZE,
            level_idc: Self::level_idc(width, height),
            deblock: true,
            deblock_beta_div2: 0,
            deblock_tc_div2: 0,
            sao: true,
            tu_depth: 0,
            bframes: 0,
            weighted_pred: false,
        })
    }

    /// DPB size in pictures: references plus reorder depth plus the current
    /// picture. B pictures need two anchors and two pending outputs.
    fn max_dec_pic_buffering(&self) -> u32 {
        if self.bframes > 0 { 5 } else { 3 }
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
        bw.put_ue(self.width); // pic_width_in_luma_samples
        bw.put_ue(self.height); // pic_height_in_luma_samples
        bw.put_bit(false); // conformance_window_flag
        bw.put_ue(0); // bit_depth_luma_minus8
        bw.put_ue(0); // bit_depth_chroma_minus8
        bw.put_ue(0); // log2_max_pic_order_cnt_lsb_minus4
        bw.put_bit(false); // sps_sub_layer_ordering_info_present_flag
        bw.put_ue(self.max_dec_pic_buffering() - 1); // sps_max_dec_pic_buffering_minus1[0]
        bw.put_ue(self.max_num_reorder_pics()); // sps_max_num_reorder_pics[0]
        bw.put_ue(0); // sps_max_latency_increase_plus1[0]
        bw.put_ue(MIN_CB_LOG2 - 3); // log2_min_luma_coding_block_size_minus3
        bw.put_ue(CTB_LOG2 - MIN_CB_LOG2); // log2_diff_max_min_luma_coding_block_size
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
        bw.put_ue(CTB_LOG2 - 3); // log2_min_pcm_luma_coding_block_size_minus3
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
        bw.put_bit(false); // sps_extension_present_flag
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
        bw.put_bit(false); // transform_skip_enabled_flag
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
        bw.put_bit(false); // deblocking_filter_override_enabled_flag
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
        let params = EncoderParams::new(320, 240).unwrap();
        let sps = parse_sps(&params.sps_rbsp(), 0).unwrap();
        assert_eq!(sps.sps_id, 0);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.width, 320);
        assert_eq!(sps.height, 240);
        assert_eq!(sps.log2_ctb_size, CTB_LOG2);
        assert_eq!(sps.log2_min_cb_size, MIN_CB_LOG2);
        assert_eq!(sps.log2_min_tb_size, 2);
        assert_eq!(sps.log2_max_trafo_size, 4);
        assert_eq!(sps.max_transform_hierarchy_depth_intra, params.tu_depth);
        assert!(sps.sao_enabled);
        assert!(sps.pcm_enabled);
        assert_eq!(sps.pcm.log2_min_pcm_cb_size, CTB_LOG2);
        assert_eq!(sps.pcm.log2_max_pcm_cb_size, CTB_LOG2);
        assert_eq!(sps.bit_depth, 8);
        assert_eq!(sps.ptl.profile_idc, 1);
        assert_eq!(sps.ptl.level_idc, u32::from(params.level_idc));
        assert_eq!(sps.st_rps.len(), 1);
        assert_eq!(sps.st_rps[0].num_negative_pics, 1);
        assert_eq!(sps.st_rps[0].delta_poc[0], -1);
        assert_eq!(sps.st_rps[0].used & 1, 1);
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
        assert_eq!(pps.log2_sao_offset_scale_luma, 0);
        assert_eq!(pps.log2_sao_offset_scale_chroma, 0);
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
    fn non_ctb_multiple_dimensions_rejected() {
        assert!(EncoderParams::new(0, 16).is_err());
        assert!(EncoderParams::new(24, 16).is_err());
        assert!(EncoderParams::new(16, 8).is_err());
        assert!(EncoderParams::new(16, 16).is_ok());
    }
}
