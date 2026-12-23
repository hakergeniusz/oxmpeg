// H.264 SEI (Supplemental Enhancement Information) parsing.
//
// SEI messages are parsed from an SEI NAL unit's RBSP:
//
//   while (more_data) {
//       payloadType = sum of 0xFF bytes + final byte
//       payloadSize = sum of 0xFF bytes + final byte
//       payload[payloadSize]
//   }
//
// Unknown payload types are skipped using the declared payload size. Payloads
// of known types are decoded into the fields of [`Sei`].
//
// Reference: ITU-T H.264 Annex D, FFmpeg libavcodec/h264_sei.c,
// libavcodec/h2645_sei.c and libavcodec/sei.h.

/// SEI payload types.
///
/// Values cover the payload types defined for H.264 in Annex D (0-47) plus
/// the codec-independent types shared with H.265/H.266 that FFmpeg's
/// `h2645_sei.c` also decodes for H.264 (mastering display, content light
/// level, alternative transfer characteristics, ambient viewing environment).
/// Types not listed here are represented by [`SeiType::Other`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeiType {
    BufferingPeriod,
    PicTiming,
    PanScanRect,
    FillerPayload,
    UserDataRegistered,
    UserDataUnregistered,
    RecoveryPoint,
    DecRefPicMarkingRepetition,
    SparePic,
    SceneInfo,
    SubSeqInfo,
    SubSeqLayerCharacteristics,
    SubSeqCharacteristics,
    FullFrameFreeze,
    FullFrameFreezeRelease,
    FullFrameSnapshot,
    ProgressiveRefinementSegmentStart,
    ProgressiveRefinementSegmentEnd,
    MotionConstrainedSliceGroupSet,
    FilmGrainCharacteristics,
    DeblockingFilterDisplayPreference,
    StereoVideoInfo,
    PostFilterHint,
    ToneMappingInfo,
    ScalabilityInfo,
    SubPicScalableLayer,
    NonRequiredLayerRep,
    PriorityLayerInfo,
    LayersNotPresent,
    LayerDependencyChange,
    ScalableNesting,
    BaseLayerTemporalHrd,
    QualityLayerIntegrityCheck,
    RedundantPicProperty,
    Tl0DepRepIndex,
    TlSwitchingPoint,
    ParallelDecodingInfo,
    MvcScalableNesting,
    ViewScalabilityInfo,
    MultiviewSceneInfo,
    MultiviewAcquisitionInfo,
    NonRequiredViewComponent,
    ViewDependencyChange,
    OperationPointsNotPresent,
    BaseViewTemporalHrd,
    FramePacking,
    MultiviewViewPosition,
    DisplayOrientation,
    MvcdScalableNesting,
    MvcdViewScalabilityInfo,
    DepthRepresentationInfo,
    ThreeDimensionalReferenceDisplaysInfo,
    DepthTiming,
    DepthSamplingInfo,
    ConstrainedDepthParameterSetIdentifier,
    GreenMetadata,
    MasteringDisplayColourVolume,
    ContentLightLevel,
    AlternativeTransferCharacteristics,
    AmbientViewingEnvironment,
    Other(u32),
}

impl From<u32> for SeiType {
    fn from(val: u32) -> Self {
        match val {
            0 => SeiType::BufferingPeriod,
            1 => SeiType::PicTiming,
            2 => SeiType::PanScanRect,
            3 => SeiType::FillerPayload,
            4 => SeiType::UserDataRegistered,
            5 => SeiType::UserDataUnregistered,
            6 => SeiType::RecoveryPoint,
            7 => SeiType::DecRefPicMarkingRepetition,
            8 => SeiType::SparePic,
            9 => SeiType::SceneInfo,
            10 => SeiType::SubSeqInfo,
            11 => SeiType::SubSeqLayerCharacteristics,
            12 => SeiType::SubSeqCharacteristics,
            13 => SeiType::FullFrameFreeze,
            14 => SeiType::FullFrameFreezeRelease,
            15 => SeiType::FullFrameSnapshot,
            16 => SeiType::ProgressiveRefinementSegmentStart,
            17 => SeiType::ProgressiveRefinementSegmentEnd,
            18 => SeiType::MotionConstrainedSliceGroupSet,
            19 => SeiType::FilmGrainCharacteristics,
            20 => SeiType::DeblockingFilterDisplayPreference,
            21 => SeiType::StereoVideoInfo,
            22 => SeiType::PostFilterHint,
            23 => SeiType::ToneMappingInfo,
            24 => SeiType::ScalabilityInfo,
            25 => SeiType::SubPicScalableLayer,
            26 => SeiType::NonRequiredLayerRep,
            27 => SeiType::PriorityLayerInfo,
            28 => SeiType::LayersNotPresent,
            29 => SeiType::LayerDependencyChange,
            30 => SeiType::ScalableNesting,
            31 => SeiType::BaseLayerTemporalHrd,
            32 => SeiType::QualityLayerIntegrityCheck,
            33 => SeiType::RedundantPicProperty,
            34 => SeiType::Tl0DepRepIndex,
            35 => SeiType::TlSwitchingPoint,
            36 => SeiType::ParallelDecodingInfo,
            37 => SeiType::MvcScalableNesting,
            38 => SeiType::ViewScalabilityInfo,
            39 => SeiType::MultiviewSceneInfo,
            40 => SeiType::MultiviewAcquisitionInfo,
            41 => SeiType::NonRequiredViewComponent,
            42 => SeiType::ViewDependencyChange,
            43 => SeiType::OperationPointsNotPresent,
            44 => SeiType::BaseViewTemporalHrd,
            45 => SeiType::FramePacking,
            46 => SeiType::MultiviewViewPosition,
            47 => SeiType::DisplayOrientation,
            48 => SeiType::MvcdScalableNesting,
            49 => SeiType::MvcdViewScalabilityInfo,
            50 => SeiType::DepthRepresentationInfo,
            51 => SeiType::ThreeDimensionalReferenceDisplaysInfo,
            52 => SeiType::DepthTiming,
            53 => SeiType::DepthSamplingInfo,
            54 => SeiType::ConstrainedDepthParameterSetIdentifier,
            56 => SeiType::GreenMetadata,
            137 => SeiType::MasteringDisplayColourVolume,
            144 => SeiType::ContentLightLevel,
            147 => SeiType::AlternativeTransferCharacteristics,
            148 => SeiType::AmbientViewingEnvironment,
            other => SeiType::Other(other),
        }
    }
}

impl SeiType {
    /// The payload type value as coded in the bitstream.
    pub fn id(self) -> u32 {
        match self {
            SeiType::BufferingPeriod => 0,
            SeiType::PicTiming => 1,
            SeiType::PanScanRect => 2,
            SeiType::FillerPayload => 3,
            SeiType::UserDataRegistered => 4,
            SeiType::UserDataUnregistered => 5,
            SeiType::RecoveryPoint => 6,
            SeiType::DecRefPicMarkingRepetition => 7,
            SeiType::SparePic => 8,
            SeiType::SceneInfo => 9,
            SeiType::SubSeqInfo => 10,
            SeiType::SubSeqLayerCharacteristics => 11,
            SeiType::SubSeqCharacteristics => 12,
            SeiType::FullFrameFreeze => 13,
            SeiType::FullFrameFreezeRelease => 14,
            SeiType::FullFrameSnapshot => 15,
            SeiType::ProgressiveRefinementSegmentStart => 16,
            SeiType::ProgressiveRefinementSegmentEnd => 17,
            SeiType::MotionConstrainedSliceGroupSet => 18,
            SeiType::FilmGrainCharacteristics => 19,
            SeiType::DeblockingFilterDisplayPreference => 20,
            SeiType::StereoVideoInfo => 21,
            SeiType::PostFilterHint => 22,
            SeiType::ToneMappingInfo => 23,
            SeiType::ScalabilityInfo => 24,
            SeiType::SubPicScalableLayer => 25,
            SeiType::NonRequiredLayerRep => 26,
            SeiType::PriorityLayerInfo => 27,
            SeiType::LayersNotPresent => 28,
            SeiType::LayerDependencyChange => 29,
            SeiType::ScalableNesting => 30,
            SeiType::BaseLayerTemporalHrd => 31,
            SeiType::QualityLayerIntegrityCheck => 32,
            SeiType::RedundantPicProperty => 33,
            SeiType::Tl0DepRepIndex => 34,
            SeiType::TlSwitchingPoint => 35,
            SeiType::ParallelDecodingInfo => 36,
            SeiType::MvcScalableNesting => 37,
            SeiType::ViewScalabilityInfo => 38,
            SeiType::MultiviewSceneInfo => 39,
            SeiType::MultiviewAcquisitionInfo => 40,
            SeiType::NonRequiredViewComponent => 41,
            SeiType::ViewDependencyChange => 42,
            SeiType::OperationPointsNotPresent => 43,
            SeiType::BaseViewTemporalHrd => 44,
            SeiType::FramePacking => 45,
            SeiType::MultiviewViewPosition => 46,
            SeiType::DisplayOrientation => 47,
            SeiType::MvcdScalableNesting => 48,
            SeiType::MvcdViewScalabilityInfo => 49,
            SeiType::DepthRepresentationInfo => 50,
            SeiType::ThreeDimensionalReferenceDisplaysInfo => 51,
            SeiType::DepthTiming => 52,
            SeiType::DepthSamplingInfo => 53,
            SeiType::ConstrainedDepthParameterSetIdentifier => 54,
            SeiType::GreenMetadata => 56,
            SeiType::MasteringDisplayColourVolume => 137,
            SeiType::ContentLightLevel => 144,
            SeiType::AlternativeTransferCharacteristics => 147,
            SeiType::AmbientViewingEnvironment => 148,
            SeiType::Other(id) => id,
        }
    }
}

/// A malformed SEI message.
///
/// Parsing is best-effort: a bad message is recorded here and the remaining
/// messages in the same SEI NAL unit are still parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeiError {
    /// The payload type was read but the payload size field is missing.
    TruncatedHeader { payload_type: u32 },
    /// The declared payload size runs past the end of the SEI data.
    TruncatedPayload {
        payload_type: u32,
        payload_size: u32,
        available: usize,
    },
    /// A payload of a known type was too short or malformed.
    MalformedPayload { payload_type: u32 },
}

/// An SEI message whose payload type is not decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnhandledSei {
    pub payload_type: u32,
    pub payload: Vec<u8>,
}

/// Parsed SEI recovery point data (H.264 D.1.7).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryPoint {
    pub recovery_frame_cnt: u32,
    pub exact_match_flag: bool,
    pub broken_link_flag: bool,
    pub changing_slice_group_idc: u8,
}

/// Parsed SEI buffering period data (H.264 D.1.1).
///
/// The initial CPB removal delay fields depend on the referenced SPS's HRD
/// parameters, so only the SPS id is decoded here; the raw payload is kept for
/// callers that have the SPS.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BufferingPeriod {
    pub seq_parameter_set_id: u32,
    /// Raw payload bytes, including the coded `seq_parameter_set_id`.
    pub payload: Vec<u8>,
}

/// One clock timestamp of a picture timing SEI message (H.264 D.1.2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TimeCode {
    pub ct_type: u8,
    pub nuit_field_based_flag: bool,
    pub counting_type: u8,
    pub full_timestamp_flag: bool,
    pub discontinuity_flag: bool,
    pub cnt_dropped_flag: bool,
    /// Set when `cnt_dropped_flag` is set and `counting_type` is 2..=6.
    pub dropframe: bool,
    pub n_frames: u8,
    pub seconds: u8,
    pub minutes: u8,
    pub hours: u8,
    pub time_offset: u32,
}

/// SPS-derived parameters needed to decode a picture timing SEI message.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PicTimingConfig {
    /// `cpb_removal_delay_length`; 0 skips the HRD fields.
    pub cpb_removal_delay_length: u32,
    /// `dpb_output_delay_length`; 0 skips the HRD fields.
    pub dpb_output_delay_length: u32,
    pub pic_struct_present_flag: bool,
    pub time_offset_length: u32,
}

/// Parsed SEI picture timing data (H.264 D.1.2).
///
/// The payload cannot be decoded without the active SPS, so [`parse_sei_messages`]
/// only stores it. Call [`PicTiming::decode`] with SPS-derived parameters to
/// fill the remaining fields.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PicTiming {
    pub payload: Vec<u8>,
    pub cpb_removal_delay: Option<u32>,
    pub dpb_output_delay: Option<u32>,
    pub pic_struct: Option<u8>,
    /// Bit mask of `ct_type` values seen in clock timestamps.
    pub ct_type: u8,
    pub timecodes: Vec<TimeCode>,
}

/// Number of clock timestamps for each `pic_struct` value
/// (FFmpeg `sei_num_clock_ts_table`).
const SEI_NUM_CLOCK_TS: [u8; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];

/// Highest `pic_struct` value defined by H.264 (frame tripling).
const MAX_PIC_STRUCT: u8 = 8;

impl PicTiming {
    /// Decode the stored payload with SPS-derived parameters.
    ///
    /// Returns `None` when the payload is too short or `pic_struct` is out of
    /// range, matching FFmpeg's `ff_h264_sei_process_picture_timing`.
    pub fn decode(&self, cfg: &PicTimingConfig) -> Option<PicTiming> {
        let mut out = self.clone();
        out.cpb_removal_delay = None;
        out.dpb_output_delay = None;
        out.pic_struct = None;
        out.ct_type = 0;
        out.timecodes.clear();

        let mut br = BitCursor::new(&self.payload);

        if cfg.cpb_removal_delay_length > 0 {
            out.cpb_removal_delay = br.read_bits(cfg.cpb_removal_delay_length as usize);
            out.dpb_output_delay = br.read_bits(cfg.dpb_output_delay_length as usize);
            if out.cpb_removal_delay.is_none() || out.dpb_output_delay.is_none() {
                return None;
            }
        }

        if cfg.pic_struct_present_flag {
            let pic_struct = br.read_bits(4)?;
            if pic_struct > u32::from(MAX_PIC_STRUCT) {
                return None;
            }
            let pic_struct = pic_struct as u8;
            out.pic_struct = Some(pic_struct);

            let num_clock_ts = SEI_NUM_CLOCK_TS[usize::from(pic_struct)];
            for _ in 0..num_clock_ts {
                // clock_timestamp_flag
                if !br.read_bit()? {
                    continue;
                }
                let ct_type = br.read_bits(2)? as u8;
                out.ct_type |= 1u8 << ct_type;
                let nuit_field_based_flag = br.read_bit()?;
                let counting_type = br.read_bits(5)? as u8;
                let full_timestamp_flag = br.read_bit()?;
                let discontinuity_flag = br.read_bit()?;
                let cnt_dropped_flag = br.read_bit()?;
                let dropframe = cnt_dropped_flag && (2..7).contains(&counting_type);
                let n_frames = br.read_bits(8)? as u8;
                let mut seconds = 0;
                let mut minutes = 0;
                let mut hours = 0;
                if full_timestamp_flag {
                    seconds = br.read_bits(6)? as u8;
                    minutes = br.read_bits(6)? as u8;
                    hours = br.read_bits(5)? as u8;
                } else {
                    // seconds_flag, minutes_flag, hours_flag
                    if br.read_bit()? {
                        seconds = br.read_bits(6)? as u8;
                        if br.read_bit()? {
                            minutes = br.read_bits(6)? as u8;
                            if br.read_bit()? {
                                hours = br.read_bits(5)? as u8;
                            }
                        }
                    }
                }
                let time_offset = if cfg.time_offset_length > 0 {
                    br.read_bits(cfg.time_offset_length as usize)?
                } else {
                    0
                };
                out.timecodes.push(TimeCode {
                    ct_type,
                    nuit_field_based_flag,
                    counting_type,
                    full_timestamp_flag,
                    discontinuity_flag,
                    cnt_dropped_flag,
                    dropframe,
                    n_frames,
                    seconds,
                    minutes,
                    hours,
                    time_offset,
                });
            }
        }

        Some(out)
    }
}

/// Parsed SEI pan scan rect data (H.264 D.2.4).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PanScanRect {
    pub pan_scan_rect_id: u32,
    pub cancel_flag: bool,
    pub rects: Vec<PanScanRectOffset>,
}

/// One `pan_scan_rect_left_offset` .. `pan_scan_rect_bottom_offset` group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PanScanRectOffset {
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
}

/// Parsed SEI filler payload (H.264 D.2.5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FillerPayload {
    pub len: usize,
}

/// Parsed SEI user data registered by ITU-T T.35 (H.264 D.2.6).
///
/// The ITU-T T.35 payload interpretation is left to the caller (A/53 closed
/// captions, HDR10+ dynamic metadata, ...); the bytes are passed through as-is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserDataRegistered {
    pub payload: Vec<u8>,
}

/// Parsed SEI user data unregistered (H.264 D.2.7).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserDataUnregistered {
    /// `uuid_iso_iec_11578`.
    pub uuid: [u8; 16],
    pub data: Vec<u8>,
}

/// Parsed SEI frame packing arrangement (H.264 D.2.14).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FramePacking {
    pub arrangement_id: u32,
    pub arrangement_cancel_flag: bool,
    pub arrangement_type: u8,
    pub quincunx_sampling_flag: bool,
    pub content_interpretation_type: u8,
    pub spatial_flipping_flag: bool,
    pub frame0_flipped_flag: bool,
    pub field_views_flag: bool,
    pub current_frame_is_frame0_flag: bool,
    pub frame0_self_contained_flag: bool,
    pub frame1_self_contained_flag: bool,
    pub frame0_grid_position_x: u8,
    pub frame0_grid_position_y: u8,
    pub frame1_grid_position_x: u8,
    pub frame1_grid_position_y: u8,
    pub arrangement_reserved_byte: u8,
    pub arrangement_repetition_period: u32,
    pub arrangement_extension_flag: bool,
}

/// Parsed SEI display orientation (H.264 D.2.22).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisplayOrientation {
    pub cancel_flag: bool,
    pub hor_flip: bool,
    pub ver_flip: bool,
    /// Counter-clockwise rotation in units of 1/65536 of 360 degrees.
    pub anticlockwise_rotation: u16,
    /// Absent in payloads that stop after the rotation field.
    pub repetition_period: Option<u32>,
    pub extension_flag: Option<bool>,
}

/// Parsed SEI mastering display colour volume (H.264 D.2.29).
///
/// `display_primaries` is stored in bitstream order, which is G, B, R for both
/// H.264 and H.265 (FFmpeg's `h2645_sei.c` applies the same mapping). Use
/// [`MasteringDisplayColourVolume::display_primaries_rgb`] for RGB order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MasteringDisplayColourVolume {
    /// `display_primaries_{x,y}[c]` for c = 0..2 in bitstream (G, B, R) order.
    pub display_primaries: [[u16; 2]; 3],
    pub white_point: [u16; 2],
    /// In units of 0.0001 cd/m^2.
    pub max_display_mastering_luminance: u32,
    /// In units of 0.0001 cd/m^2.
    pub min_display_mastering_luminance: u32,
}

impl MasteringDisplayColourVolume {
    /// Display primaries in R, G, B order.
    pub fn display_primaries_rgb(&self) -> [[u16; 2]; 3] {
        [
            self.display_primaries[2],
            self.display_primaries[0],
            self.display_primaries[1],
        ]
    }
}

/// Parsed SEI content light level information (H.264 D.2.30).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContentLightLevel {
    /// `max_content_light_level` in units of 1 cd/m^2.
    pub max_content_light_level: u16,
    /// `max_pic_average_light_level` in units of 1 cd/m^2.
    pub max_pic_average_light_level: u16,
}

/// Parsed SEI alternative transfer characteristics (H.264 D.2.31).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlternativeTransferCharacteristics {
    /// `preferred_transfer_characteristics`, an H.273 transfer value.
    pub preferred_transfer_characteristics: u8,
}

/// Parsed SEI ambient viewing environment (shared H.264/H.265 syntax).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AmbientViewingEnvironment {
    /// In units of 0.0001 cd/m^2.
    pub ambient_illuminance: u32,
    /// In units of 0.00002 (1/50000).
    pub ambient_light_x: u16,
    /// In units of 0.00002 (1/50000).
    pub ambient_light_y: u16,
}

/// All SEI messages parsed from one SEI NAL unit's RBSP.
///
/// Singleton payloads keep the last value seen, mirroring FFmpeg's
/// `H264SEIContext`; repeated payloads (user data) are collected in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sei {
    pub buffering_period: Option<BufferingPeriod>,
    pub pic_timing: Option<PicTiming>,
    pub pan_scan_rect: Option<PanScanRect>,
    pub filler_payload: Option<FillerPayload>,
    pub user_data_registered: Vec<UserDataRegistered>,
    pub user_data_unregistered: Vec<UserDataUnregistered>,
    pub recovery_point: Option<RecoveryPoint>,
    pub frame_packing: Option<FramePacking>,
    pub display_orientation: Option<DisplayOrientation>,
    pub mastering_display_colour_volume: Option<MasteringDisplayColourVolume>,
    pub content_light_level: Option<ContentLightLevel>,
    pub alternative_transfer_characteristics: Option<AlternativeTransferCharacteristics>,
    pub ambient_viewing_environment: Option<AmbientViewingEnvironment>,
    /// Messages of types this parser does not decode, with their raw payload.
    pub unhandled: Vec<UnhandledSei>,
    /// Malformed messages encountered while parsing.
    pub errors: Vec<SeiError>,
}

/// Parse SEI NAL unit data (RBSP, i.e. emulation prevention bytes removed),
/// returning recovery point info.
///
/// Compatibility wrapper around [`parse_sei_messages`].
pub fn parse_sei(data: &[u8]) -> Option<RecoveryPoint> {
    parse_sei_messages(data).recovery_point
}

/// Parse SEI NAL unit data (RBSP) into all supported messages.
///
/// Unknown payload types are skipped using their declared payload size.
/// Malformed messages are recorded in [`Sei::errors`] and parsing continues
/// with the next message when the payload size is known.
pub fn parse_sei_messages(data: &[u8]) -> Sei {
    let mut sei = Sei::default();
    let mut pos = 0usize;

    // FFmpeg stops when two or fewer bytes are left (rbsp_trailing_bits) or the
    // next two bytes are zero.
    while data.len().saturating_sub(pos) > 2 && (data[pos] != 0 || data[pos + 1] != 0) {
        let Some(payload_type) = read_sei_value(data, &mut pos) else {
            break;
        };
        let Some(payload_size) = read_sei_value(data, &mut pos) else {
            sei.errors.push(SeiError::TruncatedHeader { payload_type });
            break;
        };

        let available = data.len() - pos;
        let size = payload_size as usize;
        let Some(payload) = data.get(pos..pos + size) else {
            sei.errors.push(SeiError::TruncatedPayload {
                payload_type,
                payload_size,
                available,
            });
            break;
        };
        pos += size;

        let sei_type = SeiType::from(payload_type);
        parse_sei_message(&mut sei, sei_type, payload_type, payload);
    }

    sei
}

/// Parse SEI NAL unit data from EBSP form, removing emulation prevention
/// bytes first.
///
/// Use this for raw NAL unit payload bytes (after the NAL header). When the
/// data already comes from [`crate::nal::NalUnit::data`] it is RBSP and
/// [`parse_sei_messages`] should be used instead.
pub fn parse_sei_ebsp(data: &[u8]) -> Sei {
    parse_sei_messages(&crate::nal::remove_emulation_prevention_bytes(data))
}

/// Accumulate one payload type/size byte pair, following the 0xFF extension
/// rule. Returns `None` when the data ends before a non-0xFF byte.
fn read_sei_value(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut value = 0u32;
    loop {
        let byte = *data.get(*pos)?;
        *pos += 1;
        // C code accumulates in an unsigned int, so overflow wraps.
        value = value.wrapping_add(u32::from(byte));
        if byte != 0xFF {
            return Some(value);
        }
    }
}

fn parse_sei_message(sei: &mut Sei, sei_type: SeiType, payload_type: u32, payload: &[u8]) {
    fn record_malformed(sei: &mut Sei, payload_type: u32) {
        sei.errors.push(SeiError::MalformedPayload { payload_type });
    }

    match sei_type {
        SeiType::BufferingPeriod => match parse_buffering_period(payload) {
            Some(v) => sei.buffering_period = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::PicTiming => {
            sei.pic_timing = Some(PicTiming {
                payload: payload.to_vec(),
                ..PicTiming::default()
            })
        }
        SeiType::PanScanRect => match parse_pan_scan_rect(payload) {
            Some(v) => sei.pan_scan_rect = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::FillerPayload => sei.filler_payload = Some(FillerPayload { len: payload.len() }),
        SeiType::UserDataRegistered => {
            sei.user_data_registered.push(UserDataRegistered {
                payload: payload.to_vec(),
            });
        }
        SeiType::UserDataUnregistered => match parse_user_data_unregistered(payload) {
            Some(v) => sei.user_data_unregistered.push(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::RecoveryPoint => match parse_recovery_point(payload) {
            Some(v) => sei.recovery_point = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::FramePacking => match parse_frame_packing(payload) {
            Some(v) => sei.frame_packing = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::DisplayOrientation => match parse_display_orientation(payload) {
            Some(v) => sei.display_orientation = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::MasteringDisplayColourVolume => {
            match parse_mastering_display_colour_volume(payload) {
                Some(v) => sei.mastering_display_colour_volume = Some(v),
                None => record_malformed(sei, payload_type),
            }
        }
        SeiType::ContentLightLevel => match parse_content_light_level(payload) {
            Some(v) => sei.content_light_level = Some(v),
            None => record_malformed(sei, payload_type),
        },
        SeiType::AlternativeTransferCharacteristics => {
            match parse_alternative_transfer_characteristics(payload) {
                Some(v) => sei.alternative_transfer_characteristics = Some(v),
                None => record_malformed(sei, payload_type),
            }
        }
        SeiType::AmbientViewingEnvironment => match parse_ambient_viewing_environment(payload) {
            Some(v) => sei.ambient_viewing_environment = Some(v),
            None => record_malformed(sei, payload_type),
        },
        _ => sei.unhandled.push(UnhandledSei {
            payload_type,
            payload: payload.to_vec(),
        }),
    }
}

// --- Bit-level payload helpers ---------------------------------------------

/// MSB-first bit reader over a SEI payload.
///
/// Unlike `BitReadBE`, it never reads past the end of the payload: every read
/// returns `None` once the payload is exhausted, so malformed messages are
/// detected instead of being padded with zero bits.
struct BitCursor<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() * 8 - self.bit_pos
    }

    fn read_bit(&mut self) -> Option<bool> {
        self.read_bits(1).map(|v| v != 0)
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n > 32 || self.remaining() < n {
            return None;
        }
        let mut value = 0u32;
        for _ in 0..n {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - self.bit_pos % 8)) & 1;
            value = (value << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Some(value)
    }

    /// Unsigned exp-Golomb (ue(v)), capped like FFmpeg's `get_ue_golomb_long`.
    fn read_ue(&mut self) -> Option<u32> {
        let mut leading_zeros = 0u32;
        while !self.read_bit()? {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return None;
            }
        }
        let suffix = self.read_bits(leading_zeros as usize)?;
        Some(((1u32 << leading_zeros) - 1) + suffix)
    }

    /// Signed exp-Golomb (se(v)), matching FFmpeg's `get_se_golomb_long`.
    fn read_se(&mut self) -> Option<i32> {
        let ue = self.read_ue()?;
        let sign = (ue & 1) as i32 - 1;
        Some(((ue >> 1) as i32 ^ sign) + 1)
    }
}

// --- Payload parsers -------------------------------------------------------

/// H.264 D.1.1 buffering_period().
fn parse_buffering_period(payload: &[u8]) -> Option<BufferingPeriod> {
    let mut br = BitCursor::new(payload);
    let seq_parameter_set_id = br.read_ue()?;
    Some(BufferingPeriod {
        seq_parameter_set_id,
        payload: payload.to_vec(),
    })
}

/// H.264 D.2.4 pan_scan_rect().
fn parse_pan_scan_rect(payload: &[u8]) -> Option<PanScanRect> {
    let mut br = BitCursor::new(payload);
    let pan_scan_rect_id = br.read_ue()?;
    let cancel_flag = br.read_bit()?;
    let mut rects = Vec::new();
    if !cancel_flag {
        let pan_scan_cnt_minus1 = br.read_ue()?;
        for _ in 0..=pan_scan_cnt_minus1 {
            rects.push(PanScanRectOffset {
                left: br.read_se()?,
                right: br.read_se()?,
                top: br.read_se()?,
                bottom: br.read_se()?,
            });
        }
    }
    Some(PanScanRect {
        pan_scan_rect_id,
        cancel_flag,
        rects,
    })
}

/// H.264 D.2.7 user_data_unregistered().
fn parse_user_data_unregistered(payload: &[u8]) -> Option<UserDataUnregistered> {
    if payload.len() < 16 {
        return None;
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&payload[..16]);
    Some(UserDataUnregistered {
        uuid,
        data: payload[16..].to_vec(),
    })
}

/// H.264 D.1.7 recovery_point().
fn parse_recovery_point(payload: &[u8]) -> Option<RecoveryPoint> {
    let mut br = BitCursor::new(payload);
    let recovery_frame_cnt = br.read_ue()?;
    // MAX_LOG2_MAX_FRAME_NUM is 16 in H.264 (FFmpeg h264.h).
    if recovery_frame_cnt >= (1 << 16) {
        return None;
    }
    Some(RecoveryPoint {
        recovery_frame_cnt,
        exact_match_flag: br.read_bit()?,
        broken_link_flag: br.read_bit()?,
        changing_slice_group_idc: br.read_bits(2)? as u8,
    })
}

/// H.264 D.2.14 frame_packing_arrangement().
fn parse_frame_packing(payload: &[u8]) -> Option<FramePacking> {
    let mut br = BitCursor::new(payload);
    let mut fp = FramePacking {
        arrangement_id: br.read_ue()?,
        arrangement_cancel_flag: br.read_bit()?,
        ..FramePacking::default()
    };
    if !fp.arrangement_cancel_flag {
        fp.arrangement_type = br.read_bits(7)? as u8;
        fp.quincunx_sampling_flag = br.read_bit()?;
        fp.content_interpretation_type = br.read_bits(6)? as u8;
        fp.spatial_flipping_flag = br.read_bit()?;
        fp.frame0_flipped_flag = br.read_bit()?;
        fp.field_views_flag = br.read_bit()?;
        fp.current_frame_is_frame0_flag = br.read_bit()?;
        fp.frame0_self_contained_flag = br.read_bit()?;
        fp.frame1_self_contained_flag = br.read_bit()?;
        if !fp.quincunx_sampling_flag && fp.arrangement_type != 5 {
            fp.frame0_grid_position_x = br.read_bits(4)? as u8;
            fp.frame0_grid_position_y = br.read_bits(4)? as u8;
            fp.frame1_grid_position_x = br.read_bits(4)? as u8;
            fp.frame1_grid_position_y = br.read_bits(4)? as u8;
        }
        fp.arrangement_reserved_byte = br.read_bits(8)? as u8;
        fp.arrangement_repetition_period = br.read_ue()?;
    }
    fp.arrangement_extension_flag = br.read_bit()?;
    Some(fp)
}

/// H.264 D.2.22 display_orientation().
fn parse_display_orientation(payload: &[u8]) -> Option<DisplayOrientation> {
    let mut br = BitCursor::new(payload);
    let mut orient = DisplayOrientation {
        cancel_flag: br.read_bit()?,
        ..DisplayOrientation::default()
    };
    if !orient.cancel_flag {
        orient.hor_flip = br.read_bit()?;
        orient.ver_flip = br.read_bit()?;
        orient.anticlockwise_rotation = br.read_bits(16)? as u16;
        // FFmpeg stops here; the remaining fields are optional for robustness.
        orient.repetition_period = br.read_ue();
        orient.extension_flag = br.read_bit();
        if orient.extension_flag == Some(true) {
            // display_orientation_extension_data_flag
            let _ = br.read_bit();
        }
    }
    Some(orient)
}

/// H.264 D.2.29 mastering_display_colour_volume().
fn parse_mastering_display_colour_volume(payload: &[u8]) -> Option<MasteringDisplayColourVolume> {
    if payload.len() < 24 {
        return None;
    }
    let mut r = ByteReader::new(payload);
    let mut display_primaries = [[0u16; 2]; 3];
    for primary in &mut display_primaries {
        primary[0] = r.u16()?;
        primary[1] = r.u16()?;
    }
    Some(MasteringDisplayColourVolume {
        display_primaries,
        white_point: [r.u16()?, r.u16()?],
        max_display_mastering_luminance: r.u32()?,
        min_display_mastering_luminance: r.u32()?,
    })
}

/// H.264 D.2.30 content_light_level_info().
fn parse_content_light_level(payload: &[u8]) -> Option<ContentLightLevel> {
    let mut r = ByteReader::new(payload);
    Some(ContentLightLevel {
        max_content_light_level: r.u16()?,
        max_pic_average_light_level: r.u16()?,
    })
}

/// H.264 D.2.31 alternative_transfer_characteristics().
fn parse_alternative_transfer_characteristics(
    payload: &[u8],
) -> Option<AlternativeTransferCharacteristics> {
    Some(AlternativeTransferCharacteristics {
        preferred_transfer_characteristics: *payload.first()?,
    })
}

/// Ambient viewing environment (shared H.264/H.265 syntax in FFmpeg).
fn parse_ambient_viewing_environment(payload: &[u8]) -> Option<AmbientViewingEnvironment> {
    let mut r = ByteReader::new(payload);
    let ambient_illuminance = r.u32()?;
    let ambient_light_x = r.u16()?;
    let ambient_light_y = r.u16()?;
    // FFmpeg rejects zero illuminance and out-of-range chromaticity.
    if ambient_illuminance == 0 || ambient_light_x > 50_000 || ambient_light_y > 50_000 {
        return None;
    }
    Some(AmbientViewingEnvironment {
        ambient_illuminance,
        ambient_light_x,
        ambient_light_y,
    })
}

/// Big-endian byte reader over a payload.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn u16(&mut self) -> Option<u16> {
        let bytes = self.data.get(self.pos..self.pos + 2)?;
        self.pos += 2;
        Some(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        let bytes = self.data.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode a SEI value (payload type or size) with 0xFF continuation bytes.
    fn sei_value(mut value: u32) -> Vec<u8> {
        let mut out = Vec::new();
        while value >= 255 {
            out.push(0xFF);
            value -= 255;
        }
        out.push(value as u8);
        out
    }

    /// Build one SEI message: type, size, payload.
    fn sei_message(payload_type: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = sei_value(payload_type);
        out.extend(sei_value(payload.len() as u32));
        out.extend_from_slice(payload);
        out
    }

    /// MSB-first bit writer for hand-built SEI payloads.
    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl BitWriter {
        fn put_bit(&mut self, bit: bool) {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if bit {
                let index = self.bits / 8;
                self.bytes[index] |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }

        fn put_bits(&mut self, value: u32, n: usize) {
            for i in (0..n).rev() {
                self.put_bit((value >> i) & 1 != 0);
            }
        }

        fn put_ue(&mut self, value: u32) {
            let v = value + 1;
            let n = 32 - v.leading_zeros() as usize;
            for _ in 0..n - 1 {
                self.put_bit(false);
            }
            self.put_bits(v, n);
        }

        fn put_se(&mut self, value: i32) {
            let ue = if value <= 0 {
                (-value as u32) * 2
            } else {
                value as u32 * 2 - 1
            };
            self.put_ue(ue);
        }

        fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    fn master_payload(primaries: [[u16; 2]; 3], wp: [u16; 2], max: u32, min: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for p in primaries {
            out.extend_from_slice(&p[0].to_be_bytes());
            out.extend_from_slice(&p[1].to_be_bytes());
        }
        out.extend_from_slice(&wp[0].to_be_bytes());
        out.extend_from_slice(&wp[1].to_be_bytes());
        out.extend_from_slice(&max.to_be_bytes());
        out.extend_from_slice(&min.to_be_bytes());
        out
    }

    #[test]
    fn sei_type_roundtrip() {
        for id in 0u32..=60 {
            assert_eq!(SeiType::from(id).id(), id);
        }
        for id in [137u32, 144, 147, 148, 200] {
            assert_eq!(SeiType::from(id).id(), id);
        }
        assert_eq!(SeiType::from(200), SeiType::Other(200));
    }

    #[test]
    fn buffering_period_parses_sps_id() {
        let mut bw = BitWriter::default();
        bw.put_ue(3);
        let payload = bw.finish();
        let sei = parse_sei_messages(&sei_message(0, &payload));
        let bp = sei.buffering_period.unwrap();
        assert_eq!(bp.seq_parameter_set_id, 3);
        assert_eq!(bp.payload, payload);
        assert!(sei.errors.is_empty());
    }

    #[test]
    fn pic_timing_stores_payload_and_decodes() {
        let mut bw = BitWriter::default();
        bw.put_bits(1234, 24); // cpb_removal_delay
        bw.put_bits(567, 24); // dpb_output_delay
        bw.put_bits(0, 4); // pic_struct = frame
        bw.put_bit(true); // clock_timestamp_flag
        bw.put_bits(2, 2); // ct_type
        bw.put_bit(false); // nuit_field_based_flag
        bw.put_bits(4, 5); // counting_type
        bw.put_bit(true); // full_timestamp_flag
        bw.put_bit(false); // discontinuity_flag
        bw.put_bit(false); // cnt_dropped_flag
        bw.put_bits(12, 8); // n_frames
        bw.put_bits(34, 6); // seconds
        bw.put_bits(56, 6); // minutes
        bw.put_bits(7, 5); // hours
        bw.put_bits(0xAB, 8); // time_offset
        let payload = bw.finish();

        let sei = parse_sei_messages(&sei_message(1, &payload));
        let stored = sei.pic_timing.clone().unwrap();
        assert_eq!(stored.payload, payload);

        let cfg = PicTimingConfig {
            cpb_removal_delay_length: 24,
            dpb_output_delay_length: 24,
            pic_struct_present_flag: true,
            time_offset_length: 8,
        };
        let decoded = stored.decode(&cfg).unwrap();
        assert_eq!(decoded.cpb_removal_delay, Some(1234));
        assert_eq!(decoded.dpb_output_delay, Some(567));
        assert_eq!(decoded.pic_struct, Some(0));
        assert_eq!(decoded.timecodes.len(), 1);
        let tc = &decoded.timecodes[0];
        assert_eq!(tc.n_frames, 12);
        assert_eq!(tc.seconds, 34);
        assert_eq!(tc.minutes, 56);
        assert_eq!(tc.hours, 7);
        assert_eq!(tc.time_offset, 0xAB);
        assert!(tc.full_timestamp_flag);
        assert!(!tc.dropframe);
    }

    #[test]
    fn pic_timing_partial_timestamp_and_dropframe() {
        let mut bw = BitWriter::default();
        bw.put_bits(5, 4); // pic_struct = 5 -> 3 clock timestamps
        // First timestamp: no full timestamp, seconds/minutes present, hours absent.
        bw.put_bit(true); // clock_timestamp_flag
        bw.put_bits(0, 2); // ct_type
        bw.put_bit(false); // nuit_field_based_flag
        bw.put_bits(4, 5); // counting_type
        bw.put_bit(false); // full_timestamp_flag
        bw.put_bit(false); // discontinuity_flag
        bw.put_bit(true); // cnt_dropped_flag
        bw.put_bits(9, 8); // n_frames
        bw.put_bit(true); // seconds_flag
        bw.put_bits(11, 6);
        bw.put_bit(true); // minutes_flag
        bw.put_bits(22, 6);
        bw.put_bit(false); // hours_flag
        // Second and third timestamps absent.
        bw.put_bit(false);
        bw.put_bit(false);
        let payload = bw.finish();

        let sei = parse_sei_messages(&sei_message(1, &payload));
        let cfg = PicTimingConfig {
            pic_struct_present_flag: true,
            ..PicTimingConfig::default()
        };
        let decoded = sei.pic_timing.unwrap().decode(&cfg).unwrap();
        assert_eq!(decoded.pic_struct, Some(5));
        assert_eq!(decoded.timecodes.len(), 1);
        let tc = &decoded.timecodes[0];
        assert!(tc.dropframe);
        assert_eq!(tc.seconds, 11);
        assert_eq!(tc.minutes, 22);
        assert_eq!(tc.hours, 0);
        assert!(!tc.full_timestamp_flag);
    }

    #[test]
    fn pic_timing_rejects_invalid_pic_struct() {
        let mut bw = BitWriter::default();
        bw.put_bits(9, 4);
        let sei = parse_sei_messages(&sei_message(1, &bw.finish()));
        let cfg = PicTimingConfig {
            pic_struct_present_flag: true,
            ..PicTimingConfig::default()
        };
        assert!(sei.pic_timing.unwrap().decode(&cfg).is_none());
    }

    #[test]
    fn pan_scan_rect_parses_offsets() {
        let mut bw = BitWriter::default();
        bw.put_ue(2); // pan_scan_rect_id
        bw.put_bit(false); // cancel_flag
        bw.put_ue(0); // pan_scan_cnt_minus1 -> one rect
        bw.put_se(-4);
        bw.put_se(8);
        bw.put_se(3);
        bw.put_se(-2);
        let sei = parse_sei_messages(&sei_message(2, &bw.finish()));
        let ps = sei.pan_scan_rect.unwrap();
        assert_eq!(ps.pan_scan_rect_id, 2);
        assert!(!ps.cancel_flag);
        assert_eq!(
            ps.rects,
            vec![PanScanRectOffset {
                left: -4,
                right: 8,
                top: 3,
                bottom: -2
            }]
        );
    }

    #[test]
    fn filler_payload_records_length() {
        let sei = parse_sei_messages(&sei_message(3, &[0xFF; 5]));
        assert_eq!(sei.filler_payload, Some(FillerPayload { len: 5 }));
    }

    #[test]
    fn user_data_registered_passthrough() {
        let payload = [0xB5, 0x00, 0x3C, 0x00, 0x01];
        let sei = parse_sei_messages(&sei_message(4, &payload));
        assert_eq!(sei.user_data_registered.len(), 1);
        assert_eq!(sei.user_data_registered[0].payload, payload);
    }

    #[test]
    fn user_data_unregistered_passthrough() {
        let uuid = [
            0x2C, 0xA2, 0xDE, 0x09, 0xB5, 0x17, 0x47, 0xDB, 0xBB, 0x55, 0xA4, 0xFE, 0x7F, 0xC2,
            0xFC, 0x4E,
        ];
        let mut payload = uuid.to_vec();
        payload.extend_from_slice(b"x264 - core 164 r3101");
        let sei = parse_sei_messages(&sei_message(5, &payload));
        assert_eq!(sei.user_data_unregistered.len(), 1);
        assert_eq!(sei.user_data_unregistered[0].uuid, uuid);
        assert_eq!(sei.user_data_unregistered[0].data, b"x264 - core 164 r3101");
    }

    #[test]
    fn user_data_unregistered_short_payload_is_malformed() {
        let sei = parse_sei_messages(&sei_message(5, &[0u8; 15]));
        assert!(sei.user_data_unregistered.is_empty());
        assert_eq!(
            sei.errors,
            vec![SeiError::MalformedPayload { payload_type: 5 }]
        );
    }

    #[test]
    fn recovery_point_parses_fields() {
        let mut bw = BitWriter::default();
        bw.put_ue(7);
        bw.put_bit(true);
        bw.put_bit(false);
        bw.put_bits(2, 2);
        let sei = parse_sei_messages(&sei_message(6, &bw.finish()));
        assert_eq!(
            sei.recovery_point,
            Some(RecoveryPoint {
                recovery_frame_cnt: 7,
                exact_match_flag: true,
                broken_link_flag: false,
                changing_slice_group_idc: 2,
            })
        );
    }

    #[test]
    fn recovery_point_out_of_range_is_malformed() {
        let mut bw = BitWriter::default();
        bw.put_ue(1 << 16);
        bw.put_bits(0, 4);
        let sei = parse_sei_messages(&sei_message(6, &bw.finish()));
        assert_eq!(sei.recovery_point, None);
        assert_eq!(
            sei.errors,
            vec![SeiError::MalformedPayload { payload_type: 6 }]
        );
    }

    #[test]
    fn frame_packing_parses_fields() {
        let mut bw = BitWriter::default();
        bw.put_ue(3); // arrangement_id
        bw.put_bit(false); // cancel
        bw.put_bits(5, 7); // arrangement_type = temporal interleave
        bw.put_bit(false); // quincunx
        bw.put_bits(2, 6); // content interpretation
        bw.put_bit(true); // spatial flipping
        bw.put_bit(false); // frame0 flipped
        bw.put_bit(false); // field views
        bw.put_bit(true); // current frame is frame0
        bw.put_bit(false); // frame0 self contained
        bw.put_bit(true); // frame1 self contained
        // arrangement_type == 5 -> no grid positions
        bw.put_bits(0x5A, 8); // reserved byte
        bw.put_ue(11); // repetition period
        bw.put_bit(false); // extension flag
        let sei = parse_sei_messages(&sei_message(45, &bw.finish()));
        let fp = sei.frame_packing.unwrap();
        assert_eq!(fp.arrangement_id, 3);
        assert!(!fp.arrangement_cancel_flag);
        assert_eq!(fp.arrangement_type, 5);
        assert_eq!(fp.content_interpretation_type, 2);
        assert!(fp.spatial_flipping_flag);
        assert!(fp.current_frame_is_frame0_flag);
        assert!(fp.frame1_self_contained_flag);
        assert_eq!(fp.arrangement_reserved_byte, 0x5A);
        assert_eq!(fp.arrangement_repetition_period, 11);
        assert!(!fp.arrangement_extension_flag);
    }

    #[test]
    fn frame_packing_cancel_stops_early() {
        let mut bw = BitWriter::default();
        bw.put_ue(0);
        bw.put_bit(true); // cancel
        bw.put_bit(true); // extension flag
        let sei = parse_sei_messages(&sei_message(45, &bw.finish()));
        let fp = sei.frame_packing.unwrap();
        assert!(fp.arrangement_cancel_flag);
        assert!(fp.arrangement_extension_flag);
        assert_eq!(fp.arrangement_type, 0);
    }

    #[test]
    fn display_orientation_parses_fields() {
        let mut bw = BitWriter::default();
        bw.put_bit(false); // cancel
        bw.put_bit(true); // hor flip
        bw.put_bit(false); // ver flip
        bw.put_bits(16384, 16); // 90 degrees
        bw.put_ue(4);
        bw.put_bit(false); // extension
        let sei = parse_sei_messages(&sei_message(47, &bw.finish()));
        let o = sei.display_orientation.unwrap();
        assert!(!o.cancel_flag);
        assert!(o.hor_flip);
        assert!(!o.ver_flip);
        assert_eq!(o.anticlockwise_rotation, 16384);
        assert_eq!(o.repetition_period, Some(4));
        assert_eq!(o.extension_flag, Some(false));
    }

    #[test]
    fn mastering_display_parses_hdr_values() {
        let primaries = [[7500, 3000], [34000, 16000], [13250, 34500]];
        let payload = master_payload(primaries, [15635, 16450], 10_000_000, 50);
        let sei = parse_sei_messages(&sei_message(137, &payload));
        let md = sei.mastering_display_colour_volume.unwrap();
        assert_eq!(md.display_primaries, primaries);
        assert_eq!(md.white_point, [15635, 16450]);
        assert_eq!(md.max_display_mastering_luminance, 10_000_000);
        assert_eq!(md.min_display_mastering_luminance, 50);
        assert_eq!(
            md.display_primaries_rgb(),
            [[13250, 34500], [7500, 3000], [34000, 16000]]
        );
    }

    #[test]
    fn mastering_display_short_payload_is_malformed() {
        let sei = parse_sei_messages(&sei_message(137, &[0u8; 23]));
        assert_eq!(sei.mastering_display_colour_volume, None);
        assert_eq!(
            sei.errors,
            vec![SeiError::MalformedPayload { payload_type: 137 }]
        );
    }

    #[test]
    fn content_light_level_parses() {
        let sei = parse_sei_messages(&sei_message(144, &[0x03, 0xE8, 0x00, 0xC8]));
        assert_eq!(
            sei.content_light_level,
            Some(ContentLightLevel {
                max_content_light_level: 1000,
                max_pic_average_light_level: 200,
            })
        );
    }

    #[test]
    fn alternative_transfer_characteristics_parses() {
        let sei = parse_sei_messages(&sei_message(147, &[16]));
        assert_eq!(
            sei.alternative_transfer_characteristics,
            Some(AlternativeTransferCharacteristics {
                preferred_transfer_characteristics: 16,
            })
        );
    }

    #[test]
    fn ambient_viewing_environment_parses() {
        let payload = [0x00, 0x00, 0x03, 0xE8, 0x00, 0x64, 0x00, 0xC8];
        let sei = parse_sei_messages(&sei_message(148, &payload));
        assert_eq!(
            sei.ambient_viewing_environment,
            Some(AmbientViewingEnvironment {
                ambient_illuminance: 1000,
                ambient_light_x: 100,
                ambient_light_y: 200,
            })
        );
    }

    #[test]
    fn unknown_type_skipped_by_payload_size() {
        let mut bw = BitWriter::default();
        bw.put_ue(1);
        bw.put_bits(0b101, 3);
        let mut data = sei_message(200, &[1, 2, 3, 4]);
        data.extend(sei_message(6, &bw.finish()));
        let sei = parse_sei_messages(&data);
        assert_eq!(sei.unhandled.len(), 1);
        assert_eq!(sei.unhandled[0].payload_type, 200);
        assert_eq!(sei.unhandled[0].payload, vec![1, 2, 3, 4]);
        assert_eq!(sei.recovery_point.unwrap().recovery_frame_cnt, 1);
    }

    #[test]
    fn multi_byte_payload_type_and_size() {
        // Type 300 = 255 + 45, size 300 = 255 + 45.
        let payload = vec![0xAA; 300];
        let sei = parse_sei_messages(&sei_message(300, &payload));
        assert_eq!(sei.unhandled.len(), 1);
        assert_eq!(sei.unhandled[0].payload_type, 300);
        assert_eq!(sei.unhandled[0].payload.len(), 300);
    }

    #[test]
    fn truncated_payload_is_recorded_and_earlier_messages_kept() {
        let mut data = sei_message(6, &[0x80, 0b1000_0000]);
        data.extend_from_slice(&[0x05, 0x04, 0xFF]); // type 5, size 4, only 1 byte
        let sei = parse_sei_messages(&data);
        assert!(sei.recovery_point.is_some());
        assert_eq!(
            sei.errors,
            vec![SeiError::TruncatedPayload {
                payload_type: 5,
                payload_size: 4,
                available: 1,
            }]
        );
    }

    #[test]
    fn truncated_size_header_is_recorded() {
        let sei = parse_sei_messages(&[0x06, 0xFF, 0xFF]);
        assert_eq!(
            sei.errors,
            vec![SeiError::TruncatedHeader { payload_type: 6 }]
        );
    }

    #[test]
    fn parse_sei_compat_returns_recovery_point() {
        let mut bw = BitWriter::default();
        bw.put_ue(2);
        bw.put_bits(0b010, 3);
        assert_eq!(
            parse_sei(&sei_message(6, &bw.finish()))
                .unwrap()
                .recovery_frame_cnt,
            2
        );
        assert_eq!(parse_sei(&sei_message(5, &[0u8; 16])), None);
    }

    #[test]
    fn emulation_prevention_sequences_are_removed() {
        // RBSP payload containing every 00 00 0x pattern that EBSP escapes.
        let uuid = [0x11u8; 16];
        let mut rbsp_payload = uuid.to_vec();
        rbsp_payload.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x03, 0xFF,
        ]);
        let rbsp = sei_message(5, &rbsp_payload);

        // Escape: after two zero bytes, insert 0x03 before 00/01/02/03.
        let mut ebsp = Vec::new();
        for &byte in &rbsp {
            if ebsp.ends_with(&[0x00, 0x00]) && byte <= 3 {
                ebsp.push(0x03);
            }
            ebsp.push(byte);
        }
        assert!(ebsp.windows(3).any(|w| w == [0x00, 0x00, 0x03]));

        let from_ebsp = parse_sei_ebsp(&ebsp);
        let from_rbsp = parse_sei_messages(&rbsp);
        assert_eq!(from_ebsp, from_rbsp);
        assert_eq!(from_ebsp.user_data_unregistered[0].data, rbsp_payload[16..]);
    }

    #[test]
    fn trailing_bits_are_not_parsed_as_a_message() {
        let mut data = sei_message(6, &[0x80]);
        data.extend_from_slice(&[0x80]); // rbsp trailing bits
        let sei = parse_sei_messages(&data);
        assert!(sei.recovery_point.is_some());
        assert!(sei.unhandled.is_empty());
        assert!(sei.errors.is_empty());
    }
}
