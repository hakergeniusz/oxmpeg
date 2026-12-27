//! Sequence and picture parameter set syntax writers (H.264 7.3.2.1, 7.3.2.2).
//!
//! The encoder emits one SPS and one PPS for the whole session: Baseline,
//! Main (CABAC, B slices or interlaced coding) or High (`transform_8x8_mode`),
//! 4:2:0 8-bit, one slice group, no weighted prediction and deblocking filter
//! control present in the slice header.

use crate::bitwriter::BitWriter;

/// Level limit table from H.264 Table A-1:
/// `(level_idc, MaxFS, MaxDpbMbs, field_coding)`, in increasing order of
/// `MaxFS`. Level 1b shares the limits of level 1.1.
///
/// `MaxDpbMbs` bounds the decoded picture buffer: A.3.1 requires
/// `PicSizeInMbs * MaxNumRefFrames <= MaxDpbMbs`, so the level depends on the
/// `refs` option, not only on the picture size. `field_coding` is the
/// `frame_mbs_only_flag` column of Table A-4 (Main, High, High 10, High 4:2:2
/// and High 4:4:4 profiles): levels 1, 1b, 1.1, 1.2, 1.3 and 2, and levels 4.2
/// and above, require `frame_mbs_only_flag = 1`, so field pictures (PAFF) and
/// MBAFF pairs are only allowed at levels 2.1 to 4.1.
const LEVEL_MAX_FS: [(u8, u64, u64, bool); 19] = [
    (10, 99, 396, false),
    (11, 396, 900, false),
    (12, 396, 2_376, false),
    (13, 396, 2_376, false),
    (20, 396, 2_376, false),
    (21, 792, 4_752, true),
    (22, 1_620, 8_100, true),
    (30, 1_620, 8_100, true),
    (31, 3_600, 18_000, true),
    (32, 5_120, 20_480, true),
    (40, 8_192, 32_768, true),
    (41, 8_192, 32_768, true),
    (42, 8_704, 34_816, false),
    (50, 22_080, 110_400, false),
    (51, 36_864, 184_320, false),
    (52, 36_864, 184_320, false),
    (60, 139_264, 696_320, false),
    (61, 139_264, 696_320, false),
    (62, 139_264, 696_320, false),
];

/// Geometry and parameter-set state shared by all pictures of a session.
#[derive(Debug, Clone)]
pub struct EncoderParams {
    /// Visible picture width in luma samples (must be even for 4:2:0).
    pub width: u32,
    /// Visible picture height in luma samples (must be even for 4:2:0).
    pub height: u32,
    /// Width in macroblocks.
    pub mb_width: u32,
    /// Height in macroblocks.
    pub mb_height: u32,
    /// `frame_crop_{left,right,top,bottom}_offset`, in crop units, or `None`.
    pub crop: Option<[u32; 4]>,
    /// H.264 level signalled in the SPS.
    pub level_idc: u8,
    /// Signal the High profile instead of Baseline, so `transform_8x8_mode`
    /// (I_8x8 luma transform) can be enabled in the PPS.
    pub high_profile: bool,
    /// Code slices with CABAC (Main profile) instead of CAVLC (Baseline).
    pub cabac: bool,
    /// `max_num_ref_frames` signalled in the SPS: 1 for a P chain, 2 when B
    /// pictures keep both anchors in the DPB.
    pub num_ref_frames: u32,
    /// `weighted_bipred_idc` signalled in the PPS: 2 when B pictures use
    /// implicit weighted bi-prediction, 0 otherwise.
    pub weighted_bipred_idc: u8,
    /// `weighted_pred_flag` signalled in the PPS: when set, every P slice
    /// carries an explicit `pred_weight_table` (H.264 7.3.3.2).
    pub weighted_pred_flag: bool,
    /// Code the stream as interlaced (SPS `frame_mbs_only_flag = 0`).
    /// The picture height is a multiple of two macroblocks and the cropping
    /// unit doubles (H.264 7.4.2.1.1).
    pub interlaced: bool,
    /// Code field pictures (PAFF, `mb_adaptive_frame_field_flag = 0`)
    /// instead of MBAFF frame pictures (`mb_adaptive_frame_field_flag = 1`).
    /// Only meaningful together with `interlaced`.
    pub paff: bool,
    /// B pictures between anchors. B slices are not allowed in the Baseline
    /// profile (H.264 A.2.1), so they raise the signalled profile to Main and
    /// contribute to the VUI reorder depth.
    pub bframes: u32,
    /// `log2_max_pic_order_cnt_lsb_minus4` signalled in the SPS. A pyramid
    /// codes reference B pictures between two anchors, so consecutive
    /// reference POCs can jump further than the default 4-bit LSB range
    /// allows without a false wrap; it widens the range for those streams.
    pub log2_max_poc_lsb_minus4: u32,
}

impl EncoderParams {
    /// The lowest level whose frame-size and DPB limits fit this picture
    /// (H.264 A.3.1), or level 6.2 for pictures larger than any level allows.
    ///
    /// `dpb_frames` is the number of frame buffers the stream may keep
    /// (`max_num_ref_frames`, widened by the reorder window): the level must
    /// satisfy `PicSizeInMbs * dpb_frames <= MaxDpbMbs`.
    ///
    /// Interlaced streams additionally obey Table A-4: field coding is only
    /// allowed at levels 2.1 to 4.1. A picture too large for level 4.1 keeps
    /// level 4.1, the highest level that still permits `frame_mbs_only_flag`
    /// equal to 0.
    fn level_idc(mb_width: u32, mb_height: u32, interlaced: bool, dpb_frames: u32) -> u8 {
        let width = u64::from(mb_width);
        let height = u64::from(mb_height);
        let dpb_frames = u64::from(dpb_frames.max(1));
        LEVEL_MAX_FS
            .iter()
            .find(|&&(_, max_fs, max_dpb_mbs, field_coding)| {
                width * height <= max_fs
                    && width * width <= 8 * max_fs
                    && height * height <= 8 * max_fs
                    && width * height * dpb_frames <= max_dpb_mbs
                    && (field_coding || !interlaced)
            })
            .map_or(if interlaced { 41 } else { 62 }, |&(level_idc, ..)| {
                level_idc
            })
    }

    /// Re-derive [`Self::level_idc`] after `num_ref_frames` or `bframes`
    /// changed. The level must fit the picture size (H.264 A.3.1) and the DPB
    /// the stream may keep, so setting `refs` on a large picture can raise it.
    pub fn refresh_level(&mut self) {
        let dpb_frames = self.max_dec_frame_buffering();
        self.level_idc =
            Self::level_idc(self.mb_width, self.mb_height, self.interlaced, dpb_frames);
    }

    /// Validate the picture size and derive macroblock counts and cropping.
    pub fn new(width: u32, height: u32) -> oxmpeg_core::Result<Self> {
        Self::new_with_scan(width, height, false)
    }

    /// Like [`Self::new`], with `interlaced` selecting MBAFF frame coding.
    ///
    /// An MBAFF picture has an even macroblock height (`pic_height_in_map_units`
    /// counts two macroblock rows), and its cropping unit is
    /// `CropUnitY = SubHeightC * (2 - frame_mbs_only_flag) = 4` luma samples for
    /// 4:2:0 (H.264 7.4.2.1.1), so the padded height must exceed the visible
    /// height by a multiple of 4.
    pub fn new_with_scan(width: u32, height: u32, interlaced: bool) -> oxmpeg_core::Result<Self> {
        use oxmpeg_core::Error;
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument);
        }
        // ChromaArrayType 1 (4:2:0) crops in units of 2x2 luma samples, so odd
        // dimensions cannot be represented by frame cropping.
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(Error::InvalidArgument);
        }
        let mb_width = width.div_ceil(16);
        let mut mb_height = height.div_ceil(16);
        if interlaced {
            // PicHeightInMapUnits * 2: the SPS counts map units, not MB rows.
            mb_height = mb_height.div_ceil(2) * 2;
        }
        let padded_width = mb_width * 16;
        let padded_height = mb_height * 16;
        let crop_unit_y = if interlaced { 4 } else { 2 };
        let crop_bottom = padded_height - height;
        if !crop_bottom.is_multiple_of(crop_unit_y) {
            return Err(Error::InvalidArgument);
        }
        let crop = if padded_width != width || padded_height != height {
            // CropUnitX = SubWidthC = 2; CropUnitY = SubHeightC for progressive
            // frames and SubHeightC * 2 for interlaced ones (H.264 7.4.2.1.1).
            Some([0, (padded_width - width) / 2, 0, crop_bottom / crop_unit_y])
        } else {
            None
        };
        Ok(Self {
            width,
            height,
            mb_width,
            mb_height,
            crop,
            level_idc: Self::level_idc(mb_width, mb_height, interlaced, 1),
            high_profile: false,
            cabac: false,
            num_ref_frames: 1,
            weighted_bipred_idc: 0,
            weighted_pred_flag: false,
            interlaced,
            paff: false,
            bframes: 0,
            log2_max_poc_lsb_minus4: 0,
        })
    }

    /// Parameter sets for PAFF field-picture coding: frame_mbs_only_flag = 0
    /// with mb_adaptive_frame_field_flag = 0, so each field of a frame is
    /// its own primary coded picture. Padding and cropping follow the
    /// interlaced rules of [Self::new_with_scan].
    pub fn new_paff(width: u32, height: u32) -> oxmpeg_core::Result<Self> {
        let mut params = Self::new_with_scan(width, height, true)?;
        params.paff = true;
        Ok(params)
    }

    /// `profile_idc` of the SPS: High when the 8x8 transform is enabled,
    /// otherwise Main when the stream uses a feature the Baseline profile
    /// forbids (CABAC, B slices or interlaced coding, H.264 A.2.1), and
    /// Baseline when it does not.
    pub fn profile_idc(&self) -> u8 {
        if self.high_profile {
            100
        } else if self.cabac || self.interlaced || self.bframes > 0 {
            77
        } else {
            66
        }
    }

    /// The `constraint_set0..5_flag` byte shared by the SPS and the avcC
    /// `profile_compatibility` field. Baseline claims Baseline and Main
    /// conformance, Main claims Main (this encoder uses no Baseline-only tool
    /// such as slice groups), High claims neither. Reserved bits stay 0.
    pub fn constraint_set_flags(&self) -> u8 {
        match self.profile_idc() {
            66 => 0b1100_0000,
            77 => 0b0100_0000,
            _ => 0,
        }
    }

    /// Whether the SPS carries VUI parameters. Interlaced and reordered
    /// streams signal an explicit bitstream restriction: without it decoders
    /// infer a reorder depth from the level's MaxDpbMbs, which for field
    /// pictures (twice as many pictures per frame) needlessly delays output
    /// and over-allocates the DPB.
    fn vui_parameters_present(&self) -> bool {
        self.interlaced || self.bframes > 0
    }

    /// `max_dec_frame_buffering`: DPB capacity in frame buffers. A
    /// complementary field pair shares one frame buffer (H.264 E.2.1), so the
    /// value is one buffer per reference frame, widened for the reorder window.
    fn max_dec_frame_buffering(&self) -> u32 {
        self.num_ref_frames.max(self.bframes + 1)
    }

    /// `vui_parameters()` (H.264 E.1.1) restricted to the bitstream
    /// restriction.
    fn write_vui(&self, bw: &mut BitWriter) {
        bw.put_bit(false); // aspect_ratio_info_present_flag
        bw.put_bit(false); // overscan_info_present_flag
        bw.put_bit(false); // video_signal_type_present_flag
        if self.interlaced {
            // Chroma sample location is per field in 4:2:0 interlaced
            // pictures (H.264 Figure E-1): left-sited for both fields.
            bw.put_bit(true); // chroma_loc_info_present_flag
            bw.put_ue(0); // chroma_sample_loc_type_top_field
            bw.put_ue(0); // chroma_sample_loc_type_bottom_field
        } else {
            bw.put_bit(false); // chroma_loc_info_present_flag
        }
        bw.put_bit(false); // timing_info_present_flag
        bw.put_bit(false); // nal_hrd_parameters_present_flag
        bw.put_bit(false); // vcl_hrd_parameters_present_flag
        bw.put_bit(false); // pic_struct_present_flag: no picture timing SEI
        bw.put_bit(true); // bitstream_restriction_flag
        bw.put_bit(true); // motion_vectors_over_pic_boundaries_flag
        bw.put_ue(0); // max_bytes_per_pic_denom
        bw.put_ue(0); // max_bits_per_mb_denom
        bw.put_ue(16); // log2_max_mv_length_horizontal
        bw.put_ue(16); // log2_max_mv_length_vertical
        bw.put_ue(self.bframes); // num_reorder_frames
        bw.put_ue(self.max_dec_frame_buffering()); // max_dec_frame_buffering
    }

    /// The SPS RBSP (without the NAL header), `seq_parameter_set_rbsp()`.
    pub fn sps_rbsp(&self) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(16);
        bw.put_bits(u32::from(self.profile_idc()), 8);
        bw.put_bits(u32::from(self.constraint_set_flags()), 8);
        bw.put_bits(u32::from(self.level_idc), 8);
        bw.put_ue(0); // seq_parameter_set_id
        if self.high_profile {
            // high-profile extension for 8-bit 4:2:0 with no scaling lists.
            bw.put_ue(1); // chroma_format_idc: 4:2:0
            bw.put_ue(0); // bit_depth_luma_minus8
            bw.put_ue(0); // bit_depth_chroma_minus8
            bw.put_bit(false); // qpprime_y_zero_transform_bypass_flag
            bw.put_bit(false); // seq_scaling_matrix_present_flag
        }
        bw.put_ue(0); // log2_max_frame_num_minus4
        bw.put_ue(0); // pic_order_cnt_type
        bw.put_ue(self.log2_max_poc_lsb_minus4); // log2_max_pic_order_cnt_lsb_minus4
        bw.put_ue(self.num_ref_frames); // max_num_ref_frames
        bw.put_bit(false); // gaps_in_frame_num_value_allowed_flag
        bw.put_ue(self.mb_width - 1); // pic_width_in_mbs_minus1
        // Interlaced pictures count map units (two MB rows each) in the SPS.
        let map_units = if self.interlaced {
            self.mb_height / 2
        } else {
            self.mb_height
        };
        bw.put_ue(map_units - 1); // pic_height_in_map_units_minus1
        bw.put_bit(!self.interlaced); // frame_mbs_only_flag
        if self.interlaced {
            // PAFF codes each field as its own picture; MBAFF adapts within
            // a frame picture.
            bw.put_bit(!self.paff); // mb_adaptive_frame_field_flag
        }
        bw.put_bit(true); // direct_8x8_inference_flag
        match self.crop {
            Some([left, right, top, bottom]) => {
                bw.put_bit(true); // frame_cropping_flag
                for offset in [left, right, top, bottom] {
                    bw.put_ue(offset);
                }
            }
            None => bw.put_bit(false), // frame_cropping_flag
        }
        bw.put_bit(self.vui_parameters_present()); // vui_parameters_present_flag
        if self.vui_parameters_present() {
            self.write_vui(&mut bw);
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    /// The PPS RBSP (without the NAL header), `pic_parameter_set_rbsp()`.
    pub fn pps_rbsp(&self) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(8);
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_ue(0); // seq_parameter_set_id
        bw.put_bit(self.cabac); // entropy_coding_mode_flag
        bw.put_bit(false); // bottom_field_pic_order_in_frame_present_flag
        bw.put_ue(0); // num_slice_groups_minus1
        bw.put_ue(0); // num_ref_idx_l0_default_active_minus1
        bw.put_ue(0); // num_ref_idx_l1_default_active_minus1
        bw.put_bit(self.weighted_pred_flag); // weighted_pred_flag
        bw.put_bits(u32::from(self.weighted_bipred_idc), 2); // weighted_bipred_idc
        bw.put_se(0); // pic_init_qp_minus26
        bw.put_se(0); // pic_init_qs_minus26
        bw.put_se(0); // chroma_qp_index_offset
        bw.put_bit(true); // deblocking_filter_control_present_flag
        bw.put_bit(false); // constrained_intra_pred_flag
        bw.put_bit(false); // redundant_pic_cnt_present_flag
        if self.high_profile {
            bw.put_bit(true); // transform_8x8_mode_flag
            bw.put_bit(false); // pic_scaling_matrix_present_flag
            bw.put_se(0); // second_chroma_qp_index_offset
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_h264::pps::parse_pps;
    use oxmpeg_codec_h264::sps::parse_sps;

    #[test]
    fn sps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new(320, 240).unwrap();
        let rbsp = params.sps_rbsp();
        let sps = parse_sps(&rbsp).unwrap();
        assert_eq!(sps.profile_idc, 66);
        assert_eq!(sps.level_idc, params.level_idc);
        assert_eq!(sps.mb_width, 20);
        assert_eq!(sps.mb_height, 15);
        assert_eq!(sps.width(), 320);
        assert_eq!(sps.height(), 240);
        assert!(sps.frame_mbs_only_flag);
        assert_eq!(sps.chroma_format_idc, 1);
        assert!(!sps.vui_parameters_present);
    }

    #[test]
    fn sps_crops_odd_macroblock_size() {
        let params = EncoderParams::new(320, 180).unwrap();
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.mb_height, 12); // 180 -> 192
        assert_eq!(sps.height(), 180);
        assert_eq!(sps.width(), 320);
    }

    #[test]
    fn interlaced_sps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new_with_scan(720, 480, true).unwrap();
        assert_eq!(params.mb_height, 30);
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert!(!sps.frame_mbs_only_flag);
        assert!(sps.mb_aff);
        assert_eq!(sps.mb_width, 45);
        assert_eq!(sps.mb_height, 30);
        assert_eq!(sps.width(), 720);
        assert_eq!(sps.height(), 480);
    }

    #[test]
    fn paff_sps_roundtrips_through_decoder_parser() {
        // PAFF keeps frame_mbs_only_flag = 0 but signals no MBAFF: each field
        // is a picture, so the decoder must not expect pair syntax.
        let params = EncoderParams::new_paff(720, 480).unwrap();
        assert_eq!(params.mb_height, 30);
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert!(!sps.frame_mbs_only_flag);
        assert!(!sps.mb_aff);
        assert_eq!(sps.mb_width, 45);
        assert_eq!(sps.mb_height, 30);
        assert_eq!(sps.width(), 720);
        assert_eq!(sps.height(), 480);
    }

    #[test]
    fn paff_sps_signals_main_profile_and_field_level() {
        // 64x48 fits level 1 by frame size, but Table A-4 requires
        // frame_mbs_only_flag = 1 there, so field coding needs level 2.1.
        let params = EncoderParams::new_paff(64, 48).unwrap();
        assert_eq!(params.level_idc, 21);
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 77); // Main: Baseline forbids fields (A.2.1)
        assert!(!sps.constraint_set0_flag);
        assert!(sps.constraint_set1_flag); // Main compatibility
        assert_eq!(sps.level_idc, 21);
        assert!(sps.vui_parameters_present);
        assert_eq!(sps.num_reorder_frames, 0); // no B pictures in PAFF
        assert_eq!(
            sps.max_dec_frame_buffering, params.num_ref_frames as i32,
            "a complementary field pair shares one frame buffer"
        );
    }

    #[test]
    fn paff_sps_keeps_high_profile_when_requested() {
        let mut params = EncoderParams::new_paff(720, 480).unwrap();
        params.high_profile = true;
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 100); // High supersedes Main
        assert!(!sps.constraint_set0_flag);
        assert!(!sps.constraint_set1_flag);
        assert_eq!(sps.num_reorder_frames, 0);
    }

    #[test]
    fn interlaced_levels_obey_table_a4() {
        // 720x480 is 1350 MBs: level 2.2 is the first field-capable level
        // that fits (2.1 allows only 792).
        let paff = EncoderParams::new_paff(720, 480).unwrap();
        assert_eq!(paff.level_idc, 22);
        // 320x240 pads to 320 MBs: level 1.1 fits but forbids fields.
        let paff = EncoderParams::new_paff(320, 240).unwrap();
        assert_eq!(paff.level_idc, 21);
        // 4K needs level 5.1 by size, but every level above 4.1 requires
        // frame_mbs_only_flag = 1: field coding tops out at 4.1.
        let paff = EncoderParams::new_paff(3840, 2160).unwrap();
        assert_eq!(paff.level_idc, 41);
        let progressive = EncoderParams::new(3840, 2160).unwrap();
        assert_eq!(progressive.level_idc, 51);
    }

    #[test]
    fn level_accounts_for_dpb_references() {
        // 1920x1080 is 8160 MBs: level 4.0 fits the picture, and its DPB
        // (32768 MBs) holds exactly four 1080p references.
        let mut params = EncoderParams::new(1920, 1080).unwrap();
        assert_eq!(params.level_idc, 40);
        params.num_ref_frames = 4;
        params.refresh_level();
        assert_eq!(params.level_idc, 40);
        // Eight references need 65280 MBs: level 5.0 (110400) is the first.
        params.num_ref_frames = 8;
        params.refresh_level();
        assert_eq!(params.level_idc, 50);

        // UHD is level 5.1 by picture size; eight 4K references exceed its
        // 184320-MB DPB and need level 6.0.
        let mut uhd = EncoderParams::new(3840, 2160).unwrap();
        assert_eq!(uhd.level_idc, 51);
        uhd.num_ref_frames = 8;
        uhd.refresh_level();
        assert_eq!(uhd.level_idc, 60);
    }

    #[test]
    fn vui_max_dec_frame_buffering_covers_refs_and_reorder() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.num_ref_frames = 4;
        params.bframes = 2;
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert!(sps.vui_parameters_present);
        assert_eq!(sps.max_num_ref_frames, 4);
        assert_eq!(sps.num_reorder_frames, 2);
        assert_eq!(sps.max_dec_frame_buffering, 4);
    }

    #[test]
    fn p_only_sps_omits_vui_and_level_inference_covers_refs() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.num_ref_frames = 4;
        params.refresh_level();
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.max_num_ref_frames, 4);
        // No B pictures and progressive: no VUI, so max_dec_frame_buffering
        // is inferred from the level and must still cover every reference.
        assert!(!sps.vui_parameters_present);
        let inferred =
            oxmpeg_codec_h264::dpb::max_dpb_frames(sps.level_idc, sps.mb_width, sps.mb_height);
        assert!(inferred >= params.num_ref_frames as usize);
    }

    #[test]
    fn b_frames_signal_main_profile_and_vui() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.bframes = 3;
        params.num_ref_frames = 2;
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 77); // B slices are not in Baseline
        assert!(sps.constraint_set1_flag);
        assert!(sps.vui_parameters_present);
        assert_eq!(sps.num_reorder_frames, 3);
        assert_eq!(sps.max_dec_frame_buffering, 4);
    }

    #[test]
    fn baseline_sps_signals_baseline_compatibility() {
        let params = EncoderParams::new(64, 48).unwrap();
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 66);
        assert!(sps.constraint_set0_flag);
        assert!(sps.constraint_set1_flag); // Baseline uses no Main-forbidden tool
        assert!(!sps.vui_parameters_present);
        assert_eq!(params.constraint_set_flags(), 0b1100_0000);
    }

    #[test]
    fn interlaced_sps_pads_to_even_macroblock_rows() {
        // 320x240 is 15 MB rows: MBAFF rounds up to 16 and crops 16 luma
        // samples (CropUnitY = 4) back to the visible height.
        let params = EncoderParams::new_with_scan(320, 240, true).unwrap();
        assert_eq!(params.mb_height, 16);
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.mb_height, 16);
        assert_eq!(sps.crop_bottom, 16);
        assert_eq!(sps.height(), 240);
    }

    #[test]
    fn interlaced_rejects_height_missing_the_crop_unit() {
        // 242 luma rows pad to 256: the 14-sample remainder is not a multiple
        // of CropUnitY = 4.
        assert!(EncoderParams::new_with_scan(320, 242, true).is_err());
    }

    #[test]
    fn pps_roundtrips_through_decoder_parser() {
        let params = EncoderParams::new(64, 48).unwrap();
        let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = Default::default();
        sps_list[0] = Some(parse_sps(&params.sps_rbsp()).unwrap());
        let pps = parse_pps(&params.pps_rbsp(), &sps_list).unwrap();
        assert_eq!(pps.pps_id, 0);
        assert_eq!(pps.sps_id, 0);
        assert!(!pps.entropy_coding_mode_flag);
        assert!(pps.deblocking_filter_parameters_present);
        assert_eq!(pps.num_ref_idx_l0_default_active, 1);
    }

    #[test]
    fn high_profile_parameter_sets_roundtrip() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.high_profile = true;
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 100);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.bit_depth_luma, 8);
        assert!(!sps.scaling_matrix_present);
        let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = Default::default();
        sps_list[0] = Some(sps);
        let pps = parse_pps(&params.pps_rbsp(), &sps_list).unwrap();
        assert!(pps.transform_8x8_mode);
        assert!(!pps.scaling_matrix_present);
        // second_chroma_qp_index_offset 0: both chroma tables agree.
        assert_eq!(pps.chroma_qp_table[0][26], pps.chroma_qp_table[1][26]);
    }

    #[test]
    fn cabac_parameter_sets_roundtrip() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        params.cabac = true;
        let sps = parse_sps(&params.sps_rbsp()).unwrap();
        assert_eq!(sps.profile_idc, 77); // Main
        let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = Default::default();
        sps_list[0] = Some(sps);
        let pps = parse_pps(&params.pps_rbsp(), &sps_list).unwrap();
        assert!(pps.entropy_coding_mode_flag);
    }

    #[test]
    fn weighted_pred_flag_roundtrips() {
        let mut params = EncoderParams::new(64, 48).unwrap();
        assert!(!params.weighted_pred_flag, "weighted prediction is opt-in");
        params.weighted_pred_flag = true;
        let mut sps_list: [Option<oxmpeg_codec_h264::sps::Sps>; 32] = Default::default();
        sps_list[0] = Some(parse_sps(&params.sps_rbsp()).unwrap());
        let pps = parse_pps(&params.pps_rbsp(), &sps_list).unwrap();
        assert!(pps.weighted_pred_flag);
    }

    #[test]
    fn odd_dimensions_rejected() {
        assert!(EncoderParams::new(0, 16).is_err());
        assert!(EncoderParams::new(17, 16).is_err());
    }
}
