//! VC-1 / WMV3 sequence-header, entry-point and frame-header parsing.
//!
//! Direct translation of FFmpeg `libavcodec/vc1.c`:
//! `ff_vc1_decode_sequence_header()` + `decode_sequence_header_adv()`,
//! `ff_vc1_decode_entry_point()`, `ff_vc1_parse_frame_header()` and the
//! common part of `ff_vc1_parse_frame_header_adv()` (up to and including
//! `pqindex`/`halfpq`/`pquantizer` and, for Advanced, `postproc`).
//!
//! M1 boundary: parsing stops where FFmpeg starts decoding bitplanes
//! (`bitplane_decoding()`, ACPRED/SKIPMB/...) and VLC-coded MV modes.
//! Those need the tables in `vc1_vlc_data.h` / `vc1data.c` and the
//! macroblock layer, which is milestone M2+ (see VC1_M0.md).

use oxmpeg_core::frame::PictureType;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::{Error, Result};

use crate::bitreader::BitReader;
use crate::intertables::{MV_PMODE_TABLE, MV_PMODE_TABLE2, TTFRM_TO_TT};
use crate::tables::{BFRACTION_LUT, FPS_DR, FPS_NR, PIXEL_ASPECT, PQUANT_TABLE};

fn invalid() -> Error {
    Error::InvalidData
}

/// `enum Profile` (`vc1_common.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Profile {
    Simple = 0,
    Main = 1,
    Complex = 2,
    Advanced = 3,
}

impl Profile {
    pub fn from_raw(v: u32) -> Self {
        match v {
            0 => Profile::Simple,
            1 => Profile::Main,
            2 => Profile::Complex,
            _ => Profile::Advanced,
        }
    }
}

/// `enum QuantMode` (`vc1.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantMode {
    FrameImplicit = 0,
    FrameExplicit = 1,
    NonUniform = 2,
    Uniform = 3,
}

impl QuantMode {
    pub fn from_raw(v: u32) -> Self {
        match v {
            0 => QuantMode::FrameImplicit,
            1 => QuantMode::FrameExplicit,
            2 => QuantMode::NonUniform,
            _ => QuantMode::Uniform,
        }
    }
}

/// `enum FrameCodingMode` (`vc1.h`): values are the `decode012()` result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameCodingMode {
    Progressive = 0,
    IlaceFrame = 1,
    IlaceField = 2,
}

impl FrameCodingMode {
    pub fn from_raw(v: u32) -> Self {
        match v {
            0 => FrameCodingMode::Progressive,
            2 => FrameCodingMode::IlaceField,
            _ => FrameCodingMode::IlaceFrame,
        }
    }
}

/// Parsed sequence header. Fields that only exist for one profile are
/// `None`/`false` defaults for the other, mirroring `VC1Context` zeroing.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceHeader {
    pub profile: Profile,
    /// Advanced only (`level`, 3 bits). `None` for Simple/Main/Complex.
    pub level: Option<u8>,
    /// 2 bits; FFmpeg only supports 1 (4:2:0).
    pub chroma_format: u8,
    pub frmrtq_postproc: u32,
    pub bitrtq_postproc: u32,
    /// Simple/Main only. Advanced takes `loop_filter` from the entry point.
    pub loop_filter: Option<bool>,
    /// Advanced only: `(u(12)+1) << 1`.
    pub max_coded_width: Option<u32>,
    /// Advanced only: `(u(12)+1) << 1`.
    pub max_coded_height: Option<u32>,
    /// Advanced only.
    pub broadcast: bool,
    /// Advanced only.
    pub interlace: bool,
    /// Advanced only.
    pub tfcntrflag: bool,
    pub finterpflag: bool,
    // Simple/Main only below.
    pub res_y411: bool,
    pub res_sprite: bool,
    pub sprite_width: Option<u32>,
    pub sprite_height: Option<u32>,
    pub res_x8: bool,
    pub multires: bool,
    pub res_fasttx: bool,
    /// Simple/Main reserved bit (FFmpeg `res_rtm_flag`); always 1 for Advanced.
    pub res_rtm_flag: bool,
    pub fastuvmc: Option<bool>,
    pub extended_mv: Option<bool>,
    pub dquant: Option<u32>,
    pub vstransform: Option<bool>,
    pub overlap: Option<bool>,
    pub resync_marker: bool,
    pub rangered: bool,
    pub max_b_frames: u32,
    pub quantizer_mode: Option<QuantMode>,
    /// Advanced only.
    pub postprocflag: bool,
    /// Advanced only: display dimensions from DISPLAY_INFO, if present.
    pub display_width: Option<u32>,
    pub display_height: Option<u32>,
    /// Advanced DISPLAY_INFO aspect ratio, if present.
    pub sample_aspect_ratio: Option<Rational>,
    /// Advanced DISPLAY_INFO frame rate, if present.
    pub framerate: Option<Rational>,
    pub color_prim: Option<u32>,
    pub transfer_char: Option<u32>,
    pub matrix_coef: Option<u32>,
    pub hrd_param_flag: bool,
    pub hrd_num_leaky_buckets: u32,
    /// Advanced only; always `false` here (PsF parses as an error in FFmpeg).
    pub psf: bool,
}

impl Default for SequenceHeader {
    fn default() -> Self {
        Self {
            profile: Profile::Simple,
            level: None,
            chroma_format: 1,
            frmrtq_postproc: 0,
            bitrtq_postproc: 0,
            loop_filter: None,
            max_coded_width: None,
            max_coded_height: None,
            broadcast: false,
            interlace: false,
            tfcntrflag: false,
            finterpflag: false,
            res_y411: false,
            res_sprite: false,
            sprite_width: None,
            sprite_height: None,
            res_x8: false,
            multires: false,
            res_fasttx: false,
            res_rtm_flag: true,
            fastuvmc: None,
            extended_mv: None,
            dquant: None,
            vstransform: None,
            overlap: None,
            resync_marker: false,
            rangered: false,
            max_b_frames: 0,
            quantizer_mode: None,
            postprocflag: false,
            display_width: None,
            display_height: None,
            sample_aspect_ratio: None,
            framerate: None,
            color_prim: None,
            transfer_char: None,
            matrix_coef: None,
            hrd_param_flag: false,
            hrd_num_leaky_buckets: 0,
            psf: false,
        }
    }
}

/// FFmpeg `ff_vc1_decode_sequence_header()` (`vc1.c`). The bit reader must
/// be positioned at the first payload bit after the SEQHDR start code
/// (or at the start of WMV3 extradata, which has no start code).
pub fn parse_sequence_header(br: &mut BitReader<'_>) -> Result<SequenceHeader> {
    let profile = Profile::from_raw(br.read_bits(2)?);
    let mut s = SequenceHeader {
        profile,
        ..Default::default()
    };
    if s.profile == Profile::Advanced {
        return parse_sequence_header_adv(br, &mut s);
    }
    // Simple / Main / Complex share one syntax (vc1.c else-branch).
    s.chroma_format = 1;
    s.res_y411 = br.read_flag()?;
    s.res_sprite = br.read_flag()?;
    if s.res_y411 {
        // "Old interlaced mode is not supported" -> C returns -1.
        return Err(invalid());
    }
    s.frmrtq_postproc = br.read_bits(3)?;
    s.bitrtq_postproc = br.read_bits(5)?;
    s.loop_filter = Some(br.read_flag()?);
    s.res_x8 = br.read_flag()?;
    s.multires = br.read_flag()?;
    s.res_fasttx = br.read_flag()?;
    s.fastuvmc = Some(br.read_flag()?);
    if s.profile == Profile::Simple && !s.fastuvmc.unwrap() {
        return Err(invalid());
    }
    s.extended_mv = Some(br.read_flag()?);
    if s.profile == Profile::Simple && s.extended_mv.unwrap() {
        return Err(invalid());
    }
    s.dquant = Some(br.read_bits(2)?);
    s.vstransform = Some(br.read_flag()?);
    if br.read_flag()? {
        // RES_TRANSTAB must be 0.
        return Err(invalid());
    }
    s.overlap = Some(br.read_flag()?);
    s.resync_marker = br.read_flag()?;
    s.rangered = br.read_flag()?;
    s.max_b_frames = br.read_bits(3)?;
    s.quantizer_mode = Some(QuantMode::from_raw(br.read_bits(2)?));
    s.finterpflag = br.read_flag()?;
    if s.res_sprite {
        let w = br.read_bits(11)?;
        let h = br.read_bits(11)?;
        s.sprite_width = Some(w);
        s.sprite_height = Some(h);
        br.skip_bits(5); // frame rate
        s.res_x8 = br.read_flag()?;
        if br.read_flag()? {
            // bit setting DC VLC selection: unsupported sprite feature.
            return Err(invalid());
        }
        br.skip_bits(3); // slice code
        s.res_rtm_flag = false;
    } else {
        s.res_rtm_flag = br.read_flag()?; // reserved
    }
    if !s.res_fasttx {
        br.skip_bits(16);
    }
    Ok(s)
}

fn parse_sequence_header_adv(
    br: &mut BitReader<'_>,
    s: &mut SequenceHeader,
) -> Result<SequenceHeader> {
    s.level = Some(br.read_bits(3)? as u8);
    // FFmpeg only logs "Reserved LEVEL" for level >= 5 and continues.
    s.chroma_format = br.read_bits(2)? as u8;
    if s.chroma_format != 1 {
        return Err(invalid());
    }
    s.frmrtq_postproc = br.read_bits(3)?;
    s.bitrtq_postproc = br.read_bits(5)?;
    s.postprocflag = br.read_flag()?;
    s.max_coded_width = Some((br.read_bits(12)? + 1) << 1);
    s.max_coded_height = Some((br.read_bits(12)? + 1) << 1);
    s.broadcast = br.read_flag()?;
    s.interlace = br.read_flag()?;
    s.tfcntrflag = br.read_flag()?;
    s.finterpflag = br.read_flag()?;
    br.skip_bits(1); // reserved
    s.psf = br.read_flag()?;
    if s.psf {
        // "Progressive Segmented Frame mode: not supported (yet)" -> -1.
        return Err(invalid());
    }
    s.max_b_frames = 7;
    if br.read_flag()? {
        // DISPLAY_INFO
        let w = br.read_bits(14)? + 1;
        let h = br.read_bits(14)? + 1;
        s.display_width = Some(w);
        s.display_height = Some(h);
        let mut ar = 0u32;
        if br.read_flag()? {
            ar = br.read_bits(4)?;
        }
        if ar != 0 && ar < 14 {
            s.sample_aspect_ratio = Some(PIXEL_ASPECT[ar as usize]);
        } else if ar == 15 {
            let aw = br.read_bits(8)? + 1;
            let ah = br.read_bits(8)? + 1;
            s.sample_aspect_ratio = Some(Rational::new(aw as i32, ah as i32));
        }
        // ar == 0: FFmpeg derives SAR from display vs coded size
        // (av_reduce with demuxer/entry-point coded dims, not known at
        // sequence-header time). We expose display dims above and leave
        // sample_aspect_ratio None; the caller reduces once coded size
        // is known. Documented divergence from vc1.c DISPLAY_INFO.
        if br.read_flag()? {
            // frame rate
            if br.read_flag()? {
                let num = br.read_bits(16)? + 1;
                s.framerate = Some(Rational::new(num as i32, 32));
            } else {
                let nr = br.read_bits(8)?;
                let dr = br.read_bits(4)?;
                if nr > 0 && nr < 8 && dr > 0 && dr < 3 {
                    s.framerate = Some(Rational::new(
                        (FPS_NR[(nr - 1) as usize] * 1000) as i32,
                        FPS_DR[(dr - 1) as usize] as i32,
                    ));
                }
            }
        }
        if br.read_flag()? {
            s.color_prim = Some(br.read_bits(8)?);
            s.transfer_char = Some(br.read_bits(8)?);
            s.matrix_coef = Some(br.read_bits(8)?);
        }
    }
    s.hrd_param_flag = br.read_flag()?;
    if s.hrd_param_flag {
        s.hrd_num_leaky_buckets = br.read_bits(5)?;
        br.skip_bits(4); // bitrate exponent
        br.skip_bits(4); // buffer size exponent
        for _ in 0..s.hrd_num_leaky_buckets {
            br.skip_bits(16); // hrd_rate[n]
            br.skip_bits(16); // hrd_buffer[n]
        }
    }
    Ok(std::mem::take(s))
}

/// Parsed VC-1 entry point (`ff_vc1_decode_entry_point`, `vc1.c`).
/// Advanced profile only in practice; the parser does not enforce that,
/// mirroring FFmpeg.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryPoint {
    pub broken_link: bool,
    pub closed_entry: bool,
    pub panscanflag: bool,
    pub refdist_flag: bool,
    pub loop_filter: bool,
    pub fastuvmc: bool,
    pub extended_mv: bool,
    pub extended_dmv: Option<bool>,
    pub dquant: u32,
    pub vstransform: bool,
    pub overlap: bool,
    pub quantizer_mode: QuantMode,
    /// `hrd_full[n]` bytes when the sequence header set HRD params.
    pub hrd_full: Vec<u8>,
    /// True when the entry point carried explicit `u(12)` dimensions.
    pub explicit_dimensions: bool,
    /// Resolved coded width: explicit, else sequence `max_coded_width`.
    pub width: u32,
    pub height: u32,
    pub range_mapy_flag: bool,
    pub range_mapy: Option<u32>,
    pub range_mapuv_flag: bool,
    pub range_mapuv: Option<u32>,
}

pub fn parse_entry_point(br: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<EntryPoint> {
    let broken_link = br.read_flag()?;
    let closed_entry = br.read_flag()?;
    let panscanflag = br.read_flag()?;
    let refdist_flag = br.read_flag()?;
    let loop_filter = br.read_flag()?;
    let fastuvmc = br.read_flag()?;
    let extended_mv = br.read_flag()?;
    let dquant = br.read_bits(2)?;
    let vstransform = br.read_flag()?;
    let overlap = br.read_flag()?;
    let quantizer_mode = QuantMode::from_raw(br.read_bits(2)?);
    let mut hrd_full = Vec::new();
    if seq.hrd_param_flag {
        for _ in 0..seq.hrd_num_leaky_buckets {
            hrd_full.push(br.read_bits(8)? as u8);
        }
    }
    let (explicit_dimensions, width, height) = if br.read_flag()? {
        let w = (br.read_bits(12)? + 1) << 1;
        let h = (br.read_bits(12)? + 1) << 1;
        (true, w, h)
    } else {
        (
            false,
            seq.max_coded_width.unwrap_or(0),
            seq.max_coded_height.unwrap_or(0),
        )
    };
    let extended_dmv = if extended_mv {
        Some(br.read_flag()?)
    } else {
        None
    };
    let range_mapy_flag = br.read_flag()?;
    let range_mapy = if range_mapy_flag {
        Some(br.read_bits(3)?)
    } else {
        None
    };
    let range_mapuv_flag = br.read_flag()?;
    let range_mapuv = if range_mapuv_flag {
        Some(br.read_bits(3)?)
    } else {
        None
    };
    Ok(EntryPoint {
        broken_link,
        closed_entry,
        panscanflag,
        refdist_flag,
        loop_filter,
        fastuvmc,
        extended_mv,
        extended_dmv,
        dquant,
        vstransform,
        overlap,
        quantizer_mode,
        hrd_full,
        explicit_dimensions,
        width,
        height,
        range_mapy_flag,
        range_mapy,
        range_mapuv_flag,
        range_mapuv,
    })
}

/// `read_bfraction()` (`vc1.c`): returns (lut_index, value).
pub fn read_bfraction(br: &mut BitReader<'_>) -> Result<(u32, i16)> {
    let mut idx = br.read_bits(3)?;
    if idx == 7 {
        idx = 7 + br.read_bits(4)?;
    }
    if idx == 21 {
        return Err(invalid());
    }
    Ok((idx, BFRACTION_LUT[idx as usize]))
}

fn pquant_from(pqindex: u32, mode: QuantMode) -> u8 {
    if mode == QuantMode::FrameImplicit {
        PQUANT_TABLE[0][pqindex as usize]
    } else {
        PQUANT_TABLE[1][pqindex as usize]
    }
}

fn pquantizer_from(pqindex: u32, mode: QuantMode, br: &mut BitReader<'_>) -> Result<bool> {
    Ok(match mode {
        QuantMode::FrameImplicit => pqindex < 9,
        QuantMode::NonUniform => false,
        QuantMode::FrameExplicit => br.read_flag()?,
        QuantMode::Uniform => true,
    })
}

/// Frame header fields parsed up to the M1 boundary (see module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameHeader {
    pub picture_type: PictureType,
    /// Advanced field pictures only; `None` for frame pictures.
    pub fptype: Option<u32>,
    pub field_mode: bool,
    pub fcm: FrameCodingMode,
    pub interpfrm: Option<bool>,
    /// Simple/Main only, when sequence `rangered` is set.
    pub rangeredfrm: bool,
    pub bfraction_lut_index: Option<u32>,
    pub bfraction: Option<i16>,
    /// Simple/Main I/BI buffer-fullness field (7 bits, skipped in C).
    pub buffer_fullness: Option<u32>,
    pub pqindex: u32,
    pub pq: u8,
    pub halfpq: bool,
    pub pquantizer: bool,
    /// Advanced only, when sequence `postprocflag` is set.
    pub postproc: Option<u32>,
    /// Simple/Main only: MV range from `extended_mv` (0 when unset),
    /// plus derived `k_x`/`k_y`/`range_x`/`range_y`. Advanced sets these
    /// later per picture type, after bitplanes - out of M1 scope.
    pub mvrange: Option<u32>,
    pub k_x: Option<u32>,
    pub k_y: Option<u32>,
    pub range_x: Option<u32>,
    pub range_y: Option<u32>,
    /// Simple/Main only, when sequence `multires` and not a B picture.
    pub respic: Option<u32>,
    /// Simple/Main only, when sequence `res_x8` and I/BI.
    pub x8_type: bool,
    // Advanced only:
    pub tfcntr: Option<u32>,
    pub rptfrm: Option<u32>,
    pub tff: bool,
    pub rff: bool,
    pub rnd: Option<bool>,
    pub uvsamp: Option<bool>,
    pub refdist: Option<u32>,
    // M2 intra syntax (I/BI pictures; `None` for other picture types
    // whose header parsing stops at the M1 boundary and whose MB layer
    // is rejected as unsupported by the decoder):
    pub c_ac_table_index: Option<u32>,
    pub y_ac_table_index: Option<u32>,
    pub dc_table_index: Option<u32>,
    /// Advanced I/BI: ACPRED bitplane (raw flag inside).
    pub acpred_plane: Option<crate::bitplane::Bitplane>,
    /// Advanced I/BI with CONDOVER_SELECT: overlap-flags bitplane.
    pub over_flags_plane: Option<crate::bitplane::Bitplane>,
    /// Advanced CONDOVER: 0=NONE, 1=ALL, 2=SELECT.
    pub condover: u32,
    /// True for BI pictures (C converts BI to B with bi_type=1; M2 keeps
    /// the Bi picture type and decodes them with the intra MB layer).
    pub bi_type: bool,
    pub p_frame_skipped: bool,
    // VOP DQuant (Advanced I/BI when sequence/entry dquant != 0):
    pub dquantfrm: bool,
    pub dqprofile: u32,
    pub dqsbedge: u32,
    pub dqbilevel: bool,
    pub altpq: u8,
    // Inter (P/B) syntax (`vc1.c` picture-type switch):
    pub mv_mode: Option<u8>,
    pub mv_mode2: Option<u8>,
    pub mv_table_index: Option<u32>,
    pub cbptab: Option<u32>,
    /// `tt_index` = (pq > 4) + (pq > 12): VLC table selector.
    pub tt_index: Option<usize>,
    pub ttmbf: bool,
    pub ttfrm: u8,
    pub mv_type_mb_plane: Option<crate::bitplane::Bitplane>,
    pub mv_type_is_raw: bool,
    pub mbskip_plane: Option<crate::bitplane::Bitplane>,
    pub skip_is_raw: bool,
    pub lumscale: u8,
    pub lumshift: u8,
    pub lumscale2: u8,
    pub lumshift2: u8,
    pub intcompfield: u32,
    pub quarter_sample: bool,
    pub mspel: bool,
    /// Bit position where parsing stopped (MB layer start for I/BI).
    pub bits_consumed: usize,
}

impl Default for FrameHeader {
    fn default() -> Self {
        Self::base()
    }
}

impl FrameHeader {
    fn base() -> Self {
        Self {
            picture_type: PictureType::None,
            fptype: None,
            field_mode: false,
            fcm: FrameCodingMode::Progressive,
            interpfrm: None,
            rangeredfrm: false,
            bfraction_lut_index: None,
            bfraction: None,
            buffer_fullness: None,
            pqindex: 0,
            pq: 0,
            halfpq: false,
            pquantizer: false,
            postproc: None,
            mvrange: None,
            k_x: None,
            k_y: None,
            range_x: None,
            range_y: None,
            respic: None,
            x8_type: false,
            tfcntr: None,
            rptfrm: None,
            tff: false,
            rff: false,
            rnd: None,
            uvsamp: None,
            refdist: None,
            c_ac_table_index: None,
            y_ac_table_index: None,
            dc_table_index: None,
            acpred_plane: None,
            over_flags_plane: None,
            condover: 0,
            bi_type: false,
            p_frame_skipped: false,
            dquantfrm: false,
            dqprofile: 0,
            dqsbedge: 0,
            dqbilevel: false,
            altpq: 0,
            mv_mode: None,
            mv_mode2: None,
            mv_table_index: None,
            cbptab: None,
            tt_index: None,
            ttmbf: false,
            ttfrm: 0,
            mv_type_mb_plane: None,
            mv_type_is_raw: false,
            mbskip_plane: None,
            skip_is_raw: false,
            lumscale: 0,
            lumshift: 0,
            lumscale2: 0,
            lumshift2: 0,
            intcompfield: 0,
            quarter_sample: false,
            mspel: false,
            bits_consumed: 0,
        }
    }
}

/// Context the frame-header parsers need from earlier headers. For
/// Advanced, the effective quantizer mode etc. come from the entry point
/// when present (FFmpeg overwrites the same `VC1Context` fields).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameContext {
    pub finterpflag: bool,
    pub rangered: bool,
    pub multires: bool,
    pub res_x8: bool,
    pub extended_mv: bool,
    pub extended_dmv: bool,
    pub fastuvmc: bool,
    pub quantizer_mode: QuantMode,
    pub max_b_frames: u32,
    // Advanced:
    pub interlace: bool,
    pub tfcntrflag: bool,
    pub broadcast: bool,
    pub psf: bool,
    pub postprocflag: bool,
    pub panscanflag: bool,
    pub refdist_flag: bool,
    // Effective (entry-point overridden for Advanced) MB-layer flags:
    pub profile: Profile,
    pub overlap: bool,
    pub loop_filter: bool,
    pub dquant: u32,
    pub vstransform: bool,
    /// Coded MB dimensions for bitplane decoding; set by the decoder
    /// once the coded size is resolved (0 = unknown -> I-header error).
    pub mb_width: u32,
    pub mb_height: u32,
}

impl FrameContext {
    pub fn from_headers(seq: &SequenceHeader, entry: Option<&EntryPoint>) -> Self {
        let adv = seq.profile == Profile::Advanced;
        let qmode = if adv {
            entry
                .map(|e| e.quantizer_mode)
                .unwrap_or(QuantMode::Uniform)
        } else {
            seq.quantizer_mode.unwrap_or(QuantMode::Uniform)
        };
        Self {
            finterpflag: seq.finterpflag,
            rangered: seq.rangered,
            multires: seq.multires,
            res_x8: seq.res_x8,
            extended_mv: if adv {
                entry.map(|e| e.extended_mv).unwrap_or(false)
            } else {
                seq.extended_mv.unwrap_or(false)
            },
            extended_dmv: entry.and_then(|e| e.extended_dmv).unwrap_or(false),
            fastuvmc: if adv {
                entry.map(|e| e.fastuvmc).unwrap_or(false)
            } else {
                seq.fastuvmc.unwrap_or(false)
            },
            quantizer_mode: qmode,
            max_b_frames: seq.max_b_frames,
            interlace: seq.interlace,
            tfcntrflag: seq.tfcntrflag,
            broadcast: seq.broadcast,
            psf: seq.psf,
            postprocflag: seq.postprocflag,
            panscanflag: entry.map(|e| e.panscanflag).unwrap_or(false),
            refdist_flag: entry.map(|e| e.refdist_flag).unwrap_or(false),
            profile: seq.profile,
            overlap: if adv {
                entry.map(|e| e.overlap).unwrap_or(false)
            } else {
                seq.overlap.unwrap_or(false)
            },
            loop_filter: if adv {
                entry.map(|e| e.loop_filter).unwrap_or(false)
            } else {
                seq.loop_filter.unwrap_or(false)
            },
            dquant: if adv {
                entry.map(|e| e.dquant).unwrap_or(0)
            } else {
                seq.dquant.unwrap_or(0)
            },
            vstransform: if adv {
                entry.map(|e| e.vstransform).unwrap_or(false)
            } else {
                seq.vstransform.unwrap_or(false)
            },
            mb_width: 0,
            mb_height: 0,
        }
    }
}

/// MV prediction modes (`enum MvMode` in `vc1.h`, declaration order).
pub const MV_PMODE_1MV_HPEL_BILIN: u8 = 0;
pub const MV_PMODE_1MV: u8 = 1;
pub const MV_PMODE_1MV_HPEL: u8 = 2;
pub const MV_PMODE_MIXED_MV: u8 = 3;
pub const MV_PMODE_INTENSITY_COMP: u8 = 4;

/// Transform types (`enum TransformTypes` in `vc1.h`).
pub const TT_8X8: u8 = 0;
pub const TT_8X4_BOTTOM: u8 = 1;
pub const TT_8X4_TOP: u8 = 2;
pub const TT_8X4: u8 = 3;
pub const TT_4X8_RIGHT: u8 = 4;
pub const TT_4X8_LEFT: u8 = 5;
pub const TT_4X8: u8 = 6;
pub const TT_4X4: u8 = 7;

/// `vc1.c` P-picture tail shared by all profiles: MV mode selection
/// (with intensity-compensation fields), `tt_index`, and the MC
/// precision flags `quarter_sample`/`mspel`.
fn parse_p_mv_mode(br: &mut BitReader<'_>, f: &mut FrameHeader) -> Result<()> {
    let pq = f.pq as u32;
    f.tt_index = Some(((pq > 4) as usize) + ((pq > 12) as usize));
    let lowquant = usize::from(pq <= 12);
    let mvmode = br.read_unary(true, 4)? as usize; // get_unary(gb, 1, 4)
    let mv_mode = MV_PMODE_TABLE[lowquant][mvmode];
    f.mv_mode = Some(mv_mode);
    if mv_mode == MV_PMODE_INTENSITY_COMP {
        let mvmode2 = br.read_unary(true, 3)? as usize; // get_unary(gb, 1, 3)
        let mv_mode2 = MV_PMODE_TABLE2[lowquant][mvmode2];
        f.mv_mode2 = Some(mv_mode2);
        // Progressive pictures use intcompfield = 3 (both luma/chroma
        // LUT sets are filled from one scale/shift pair).
        f.intcompfield = 3;
        f.lumscale = br.read_bits(6)? as u8;
        f.lumshift = br.read_bits(6)? as u8;
        f.lumscale2 = f.lumscale;
        f.lumshift2 = f.lumshift;
    }
    let mode = if mv_mode == MV_PMODE_INTENSITY_COMP {
        f.mv_mode2.unwrap_or(MV_PMODE_1MV)
    } else {
        mv_mode
    };
    f.quarter_sample = mode != MV_PMODE_1MV_HPEL && mode != MV_PMODE_1MV_HPEL_BILIN;
    f.mspel = mode != MV_PMODE_1MV_HPEL_BILIN;
    Ok(())
}

/// P-picture bitplanes (`mv_type_mb_plane` when MIXED_MV, then the
/// mandatory MB-skip plane) and the MB-layer VLC indices.
fn parse_p_planes(br: &mut BitReader<'_>, ctx: &FrameContext, f: &mut FrameHeader) -> Result<()> {
    let w = ctx.mb_width as usize;
    let h = ctx.mb_height as usize;
    if w == 0 || h == 0 {
        return Err(invalid());
    }
    let mixed = f.mv_mode == Some(MV_PMODE_MIXED_MV)
        || (f.mv_mode == Some(MV_PMODE_INTENSITY_COMP) && f.mv_mode2 == Some(MV_PMODE_MIXED_MV));
    if mixed {
        let plane = crate::bitplane::decode_bitplane(br, w, h)?;
        f.mv_type_is_raw = plane.raw;
        f.mv_type_mb_plane = Some(plane);
    } else {
        f.mv_type_is_raw = false;
        f.mv_type_mb_plane = None; // C memsets the plane to zero
    }
    let plane = crate::bitplane::decode_bitplane(br, w, h)?;
    f.skip_is_raw = plane.raw;
    f.mbskip_plane = Some(plane);
    f.mv_table_index = Some(br.read_bits(2)?);
    f.cbptab = Some(br.read_bits(2)?);
    Ok(())
}

/// P-picture VOP DQuant and transform-type flags (`vc1.c`).
fn parse_p_transform(
    br: &mut BitReader<'_>,
    ctx: &FrameContext,
    f: &mut FrameHeader,
) -> Result<()> {
    if ctx.dquant != 0 {
        parse_vop_dquant(br, f, ctx.dquant)?;
    }
    if ctx.vstransform {
        f.ttmbf = br.read_flag()?;
        if f.ttmbf {
            f.ttfrm = TTFRM_TO_TT[br.read_bits(2)? as usize];
        } else {
            f.ttfrm = 0; // C: TT_8X8 fallback for the first block
        }
    } else {
        f.ttmbf = true;
        f.ttfrm = TT_8X8;
    }
    Ok(())
}

/// AC/DC table indices after a P-picture header (`vc1.c` tail).
fn parse_p_acdc(br: &mut BitReader<'_>, f: &mut FrameHeader) -> Result<()> {
    if !f.x8_type {
        f.c_ac_table_index = Some(br.decode012()?);
        f.dc_table_index = Some(u32::from(br.read_flag()?));
    }
    Ok(())
}

/// FFmpeg `ff_vc1_parse_frame_header()` common part (Simple/Main/Complex).
/// Stops after `x8_type`, where C starts per-type bitplane/MV-mode parsing.
pub fn parse_frame_header_simple_main(
    br: &mut BitReader<'_>,
    ctx: &FrameContext,
) -> Result<FrameHeader> {
    let mut f = FrameHeader::base();
    if ctx.finterpflag {
        f.interpfrm = Some(br.read_flag()?);
    }
    br.skip_bits(2); // framecnt, unused
    if ctx.rangered {
        f.rangeredfrm = br.read_flag()?;
    }
    if br.read_flag()? {
        f.picture_type = PictureType::P;
    } else if ctx.max_b_frames > 0 && !br.read_flag()? {
        f.picture_type = PictureType::B;
    } else {
        f.picture_type = PictureType::I;
    }
    if f.picture_type == PictureType::B {
        let (idx, val) = read_bfraction(br)?;
        f.bfraction_lut_index = Some(idx);
        f.bfraction = Some(val);
        if val == 0 {
            f.picture_type = PictureType::Bi;
        }
    }
    if matches!(f.picture_type, PictureType::I | PictureType::Bi) {
        f.buffer_fullness = Some(br.read_bits(7)?);
    }
    if br.bits_left() < 5 {
        return Err(invalid());
    }
    let pqindex = br.read_bits(5)?;
    if pqindex == 0 {
        return Err(invalid());
    }
    f.pqindex = pqindex;
    f.pq = pquant_from(pqindex, ctx.quantizer_mode);
    f.halfpq = if pqindex < 9 { br.read_flag()? } else { false };
    f.pquantizer = pquantizer_from(pqindex, ctx.quantizer_mode, br)?;
    let mvrange = if ctx.extended_mv {
        br.read_unary(false, 3)? // FFmpeg get_unary(gb, 0, 3): stop bit 0
    } else {
        0
    };
    f.mvrange = Some(mvrange);
    f.k_x = Some(mvrange + 9 + (mvrange >> 1));
    f.k_y = Some(mvrange + 8);
    f.range_x = Some(1u32 << (f.k_x.unwrap() - 1));
    f.range_y = Some(1u32 << (f.k_y.unwrap() - 1));
    if ctx.multires && f.picture_type != PictureType::B {
        f.respic = Some(br.read_bits(2)?);
    }
    f.x8_type = if ctx.res_x8 && matches!(f.picture_type, PictureType::I | PictureType::Bi) {
        br.read_flag()?
    } else {
        false
    };
    f.altpq = f.pq;
    if f.picture_type == PictureType::P {
        parse_p_mv_mode(br, &mut f)?;
        parse_p_planes(br, ctx, &mut f)?;
        parse_p_transform(br, ctx, &mut f)?;
    } else if f.picture_type == PictureType::Bi {
        f.bi_type = true;
    }
    // AC/DC syntax (vc1.c end of ff_vc1_parse_frame_header). B pictures
    // are not decoded yet and stop after the common part.
    match f.picture_type {
        PictureType::P => parse_p_acdc(br, &mut f)?,
        PictureType::I | PictureType::Bi if !f.x8_type => {
            f.c_ac_table_index = Some(br.decode012()?);
            f.y_ac_table_index = Some(br.decode012()?);
            f.dc_table_index = Some(u32::from(br.read_flag()?));
        }
        _ => {}
    }
    f.bits_consumed = br.bit_position();
    Ok(f)
}

/// FFmpeg `ff_vc1_parse_frame_header_adv()` common part (Advanced).
/// `second_field`/`pic_header_flag`/`prev_fptype`/`prev_fcm` carry the
/// second-field state that `vc1dec.c` maintains between fields.
pub fn parse_frame_header_adv(
    br: &mut BitReader<'_>,
    ctx: &FrameContext,
    second_field: bool,
    pic_header_flag: bool,
    prev_fptype: u32,
    prev_fcm: FrameCodingMode,
) -> Result<FrameHeader> {
    let mut f = FrameHeader::base();
    if second_field {
        if prev_fcm != FrameCodingMode::IlaceField {
            return Err(invalid());
        }
        f.field_mode = true;
        f.fcm = prev_fcm;
        f.fptype = Some(prev_fptype);
        f.picture_type = if prev_fptype & 4 != 0 {
            if prev_fptype & 1 != 0 {
                PictureType::Bi
            } else {
                PictureType::B
            }
        } else if prev_fptype & 1 != 0 {
            PictureType::P
        } else {
            PictureType::I
        };
        if !pic_header_flag {
            return parse_common_info_adv(br, ctx, &mut f);
        }
        // pic_header_flag set: C fall-through re-reads fcm/pict_type below.
    }
    // First field / frame picture (or second field with its own header).
    let fcm_raw = if ctx.interlace { br.decode012()? } else { 0 };
    let fcm = FrameCodingMode::from_raw(fcm_raw);
    let field_mode = fcm == FrameCodingMode::IlaceField;
    f.fcm = fcm;
    f.field_mode = field_mode;
    if field_mode {
        let fptype = br.read_bits(3)?;
        f.fptype = Some(fptype);
        f.picture_type = if fptype & 4 != 0 {
            if fptype & 2 != 0 {
                PictureType::Bi
            } else {
                PictureType::B
            }
        } else if fptype & 2 != 0 {
            PictureType::P
        } else {
            PictureType::I
        };
    } else {
        let unary = br.read_unary(false, 4)?; // get_unary(gb, 0, 4)
        f.picture_type = match unary {
            0 => PictureType::P,
            1 => PictureType::B,
            2 => PictureType::I,
            3 => PictureType::Bi,
            _ => PictureType::P, // skipped picture
        };
        f.p_frame_skipped = unary == 4;
    }
    if ctx.tfcntrflag {
        f.tfcntr = Some(br.read_bits(8)?);
    }
    if ctx.broadcast {
        if !ctx.interlace || ctx.psf {
            f.rptfrm = Some(br.read_bits(2)?);
        } else {
            f.tff = br.read_flag()?;
            f.rff = br.read_flag()?;
        }
    } else {
        f.tff = true;
    }
    if f.p_frame_skipped {
        f.bits_consumed = br.bit_position();
        return Ok(std::mem::take(&mut f));
    }
    // Pan-scan windows: FFmpeg reports missing feature and does not parse
    // them here (entry point only stores the flag). Mirrored: flag is in
    // FrameContext, windows are M2+.
    let rnd = br.read_flag()?;
    f.rnd = Some(rnd);
    if ctx.interlace {
        f.uvsamp = Some(br.read_flag()?);
    }
    if field_mode {
        if !ctx.refdist_flag {
            f.refdist = Some(0);
        } else if !matches!(f.picture_type, PictureType::B | PictureType::Bi) {
            let mut refdist = br.read_bits(2)?;
            if refdist == 3 {
                refdist += br.read_unary(false, 14)?; // get_unary(gb, 0, 14)
            }
            if refdist > 16 {
                return Err(invalid());
            }
            f.refdist = Some(refdist);
        }
        if matches!(f.picture_type, PictureType::B | PictureType::Bi) {
            let (idx, val) = read_bfraction(br)?;
            f.bfraction_lut_index = Some(idx);
            f.bfraction = Some(val);
        }
        return parse_common_info_adv(br, ctx, &mut f);
    }
    if fcm == FrameCodingMode::Progressive {
        if ctx.finterpflag {
            f.interpfrm = Some(br.read_flag()?);
        }
        if f.picture_type == PictureType::B {
            let (idx, val) = read_bfraction(br)?;
            f.bfraction_lut_index = Some(idx);
            f.bfraction = Some(val);
            if val == 0 {
                f.picture_type = PictureType::Bi;
            }
        }
    }
    let mut f = parse_common_info_adv(br, ctx, &mut f)?;
    match f.picture_type {
        // Progressive I/BI: ACPRED/CONDOVER bitplanes and AC/DC syntax
        // (vc1.c ff_vc1_parse_frame_header_adv).
        PictureType::I | PictureType::Bi
            if f.fcm == FrameCodingMode::Progressive && !f.field_mode =>
        {
            parse_intra_adv(br, ctx, &mut f)?;
            f.bits_consumed = br.bit_position();
        }
        PictureType::P => {
            // Field P: consume the field-reference syntax; the decoder
            // rejects field pictures, so the rest of the header is not
            // parsed (same clean-unsupported policy as B).
            if f.field_mode {
                let numref = br.read_flag()?;
                if !numref {
                    br.read_flag()?; // reffield
                }
            }
            let mvrange = if ctx.extended_mv {
                br.read_unary(false, 3)? // get_unary(gb, 0, 3)
            } else {
                0
            };
            f.mvrange = Some(mvrange);
            f.k_x = Some(mvrange + 9 + (mvrange >> 1));
            f.k_y = Some(mvrange + 8);
            f.range_x = Some(1u32 << (f.k_x.unwrap() - 1));
            f.range_y = Some(1u32 << (f.k_y.unwrap() - 1));
            if ctx.interlace && ctx.extended_dmv {
                br.read_unary(false, 3)?; // dmvrange
            }
            if f.fcm == FrameCodingMode::Progressive {
                parse_p_mv_mode(br, &mut f)?;
                parse_p_planes(br, ctx, &mut f)?;
                parse_p_transform(br, ctx, &mut f)?;
                parse_p_acdc(br, &mut f)?;
                f.bits_consumed = br.bit_position();
            }
        }
        _ => {}
    }
    Ok(f)
}

/// `vop_dquant_decoding()` (`vc1.c`) for Advanced I/BI frames.
fn parse_vop_dquant(br: &mut BitReader<'_>, f: &mut FrameHeader, dquant: u32) -> Result<()> {
    f.altpq = f.pq;
    if dquant != 2 {
        f.dquantfrm = br.read_flag()?;
        if !f.dquantfrm {
            return Ok(());
        }
        f.dqprofile = br.read_bits(2)?;
        match f.dqprofile {
            1 | 2 => {
                // DQPROFILE_DOUBLE_EDGES / DQPROFILE_SINGLE_EDGE
                f.dqsbedge = br.read_bits(2)?;
            }
            3 => {
                // DQPROFILE_ALL_MBS
                f.dqbilevel = br.read_flag()?;
                if !f.dqbilevel {
                    f.halfpq = false;
                    return Ok(());
                }
            }
            _ => {}
        }
    }
    let pqdiff = br.read_bits(3)?;
    f.altpq = if pqdiff == 7 {
        br.read_bits(5)? as u8
    } else {
        f.pq + pqdiff as u8 + 1
    };
    Ok(())
}

/// Advanced progressive I/BI tail of the frame header (`vc1.c`):
/// ACPRED bitplane, CONDOVER, AC/DC syntax, optional VOP DQuant.
fn parse_intra_adv(br: &mut BitReader<'_>, ctx: &FrameContext, f: &mut FrameHeader) -> Result<()> {
    f.altpq = f.pq;
    if ctx.mb_width == 0 || ctx.mb_height == 0 {
        return Err(invalid());
    }
    f.acpred_plane = Some(crate::bitplane::decode_bitplane(
        br,
        ctx.mb_width as usize,
        ctx.mb_height as usize,
    )?);
    f.condover = 0;
    if ctx.overlap && f.pq <= 8 {
        f.condover = br.decode012()?;
        if f.condover == 2 {
            // CONDOVER_SELECT
            f.over_flags_plane = Some(crate::bitplane::decode_bitplane(
                br,
                ctx.mb_width as usize,
                ctx.mb_height as usize,
            )?);
        }
    }
    f.c_ac_table_index = Some(br.decode012()?);
    f.y_ac_table_index = Some(br.decode012()?);
    f.dc_table_index = Some(u32::from(br.read_flag()?));
    if ctx.dquant != 0 {
        parse_vop_dquant(br, f, ctx.dquant)?;
    }
    if f.picture_type == PictureType::Bi {
        f.bi_type = true;
    }
    Ok(())
}

fn parse_common_info_adv(
    br: &mut BitReader<'_>,
    ctx: &FrameContext,
    f: &mut FrameHeader,
) -> Result<FrameHeader> {
    let pqindex = br.read_bits(5)?;
    if pqindex == 0 {
        return Err(invalid());
    }
    f.pqindex = pqindex;
    f.pq = pquant_from(pqindex, ctx.quantizer_mode);
    f.halfpq = if pqindex < 9 { br.read_flag()? } else { false };
    f.pquantizer = pquantizer_from(pqindex, ctx.quantizer_mode, br)?;
    if ctx.postprocflag {
        f.postproc = Some(br.read_bits(2)?);
    }
    f.bits_consumed = br.bit_position();
    Ok(std::mem::take(f))
}

/// Parse a sequence header from WMV3-style extradata (raw bits, no start
/// code), as in `ff_vc1_decode_init()`'s WMV3 branch (`vc1dec.c`).
pub fn parse_wmv3_extradata(data: &[u8]) -> Result<SequenceHeader> {
    let mut br = BitReader::new(data);
    parse_sequence_header(&mut br)
}

/// Parse WVC1-style extradata (start-code delimited SEQHDR + ENTRYPOINT),
/// mirroring `ff_vc1_decode_extradata()` (`vc1.c`). Two-pass: sequence
/// header first, then entry point (entry-point dimension fallback needs
/// the sequence `max_coded_*` values, which C gets from shared context).
pub fn parse_extradata(data: &[u8]) -> Result<(Option<SequenceHeader>, Option<EntryPoint>)> {
    let segs = crate::startcode::split_markers(data);
    let mut seq: Option<SequenceHeader> = None;
    let mut ep: Option<EntryPoint> = None;
    for seg in &segs {
        if seg.code == crate::startcode::CODE_SEQHDR {
            let raw = crate::startcode::unescape_buffer(&data[seg.start..seg.end]);
            let mut br = BitReader::new(&raw);
            seq = Some(parse_sequence_header(&mut br)?);
        }
    }
    for seg in &segs {
        if seg.code == crate::startcode::CODE_ENTRYPOINT {
            let raw = crate::startcode::unescape_buffer(&data[seg.start..seg.end]);
            let mut br = BitReader::new(&raw);
            let s = seq.clone().unwrap_or_default();
            ep = Some(parse_entry_point(&mut br, &s)?);
        }
    }
    Ok((seq, ep))
}
