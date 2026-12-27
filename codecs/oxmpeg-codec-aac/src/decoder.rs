//! AAC-LC decoder core, ported from FFmpeg `libavcodec/aac/aacdec.c`
//! (`decode_frame_ga`, `decode_cpe`, `ff_aac_decode_ics`, `decode_pce`,
//! `parse_adts_frame_header`), `aacdec_dsp_template.c` (stereo tools) and
//! `libavcodec/mpeg4audio.c` (AudioSpecificConfig).

use std::collections::VecDeque;

use crate::adts::parse_adts_header;
use crate::bitreader::BitReader;
use crate::ics::{
    AacProfile, INTENSITY_BT, INTENSITY_BT2, Ics, NOISE_BT, Pulse, ZERO_BT, decode_band_types,
    decode_ics_info, decode_pulses, decode_scalefactor_symbol, decode_scalefactors,
    dequant_scalefactors,
};
use crate::imdct::imdct_and_windowing;
use crate::sbr::Sbr;
use crate::spectral::decode_spectrum_and_dequant;
use crate::tns::{Tns, apply_tns, decode_tns};
use crate::windows::MPEG4_SAMPLE_RATES;
use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;

const TYPE_SCE: u8 = 0;
const TYPE_CPE: u8 = 1;
const TYPE_CCE: u8 = 2;
const TYPE_LFE: u8 = 3;
const TYPE_DSE: u8 = 4;
const TYPE_PCE: u8 = 5;
const TYPE_FIL: u8 = 6;
const TYPE_END: u8 = 7;

const AAC_CHANNEL_OFF: u8 = 0;
const AAC_CHANNEL_FRONT: u8 = 1;
const AAC_CHANNEL_SIDE: u8 = 2;
const AAC_CHANNEL_BACK: u8 = 3;
const AAC_CHANNEL_LFE: u8 = 4;
const AAC_CHANNEL_CC: u8 = 5;

/// `MAX_ELEM_ID` slots per element type. Element ids are 4-bit in the
/// bitstream; the extra room matches FFmpeg's remapping table.
const MAX_ELEM_ID: usize = 16;

/// Number of samples in one AAC-LC frame.
pub const FRAME_SAMPLES: usize = 1024;

/// Per-channel decoder state (`SingleChannelElement` without SBR/USAC/LTP).
#[derive(Clone)]
pub struct SingleChannel {
    pub ics: Ics,
    pub tns: Tns,
    pub band_type: [u8; 128],
    pub sfo: [i32; 128],
    pub sf: [f32; 128],
    pub coeffs: [f32; 1024],
    pub saved: [f32; 1536],
}

impl Default for SingleChannel {
    fn default() -> Self {
        Self {
            ics: Ics::default(),
            tns: Tns::default(),
            band_type: [0; 128],
            sfo: [0; 128],
            sf: [0.0; 128],
            coeffs: [0.0; 1024],
            saved: [0.0; 1536],
        }
    }
}

/// Channel pair state (`ChannelElement` for a CPE).
#[derive(Clone)]
pub struct ChannelPair {
    pub ch: [SingleChannel; 2],
    pub ms_mask: [bool; 128],
    pub max_sfb_ste: usize,
}

impl Default for ChannelPair {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelPair {
    fn new() -> Self {
        Self {
            ch: [SingleChannel::default(), SingleChannel::default()],
            ms_mask: [false; 128],
            max_sfb_ste: 0,
        }
    }
}

/// Coupling point of a CCE (`CouplingPoint`).
pub const COUPLING_BEFORE_TNS: u8 = 0;
pub const COUPLING_BETWEEN_TNS_AND_IMDCT: u8 = 1;
pub const COUPLING_AFTER_IMDCT: u8 = 3;

/// Maximum gain lists in one CCE: one per target, plus one more for every
/// CPE target with `ch_select == 3` (separate lists per channel).
const MAX_CCE_GAINS: usize = 16;
/// Gain entries per list: 8 window groups times at most 15 short-window SFBs
/// (a long window is one group with at most 51 SFBs).
const MAX_CCE_GAIN_BANDS: usize = 120;

/// Coupling channel element state (`ChannelElement` for a CCE).
#[derive(Clone)]
pub struct CouplingChannel {
    /// The CCE's own spectral data (decoded through the SCE machinery).
    pub ch: SingleChannel,
    /// Coupling point (`CouplingPoint`).
    pub coupling_point: u8,
    /// Number of target elements.
    pub num_coupled: usize,
    /// Target element type per entry: SCE or CPE.
    pub type_: [u8; 8],
    /// Target element id per entry.
    pub id_select: [usize; 8],
    /// Which channels of the target share which gain list: 0 = both share a
    /// list, 1 = right only, 2 = left only, 3 = one list per channel.
    pub ch_select: [u8; 8],
    /// Per-band coupling gains, indexed by gain list then band index.
    pub gain: [[f32; MAX_CCE_GAIN_BANDS]; MAX_CCE_GAINS],
    /// IMDCT output, used as the source for AFTER_IMDCT coupling.
    pub output: [f32; FRAME_SAMPLES],
}

impl Default for CouplingChannel {
    fn default() -> Self {
        Self {
            ch: SingleChannel::default(),
            coupling_point: 0,
            num_coupled: 0,
            type_: [0; 8],
            id_select: [0; 8],
            ch_select: [0; 8],
            gain: [[0.0; MAX_CCE_GAIN_BANDS]; MAX_CCE_GAINS],
            output: [0.0; FRAME_SAMPLES],
        }
    }
}

/// Output-configuration slot status (`OutputConfiguration.status` in
/// FFmpeg's `aacdec_template.c`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OcStatus {
    #[default]
    None,
    TrialPce,
    Locked,
}

/// Native AAC-LC decoder.
pub struct AacDecoder {
    sample_rate: u32,
    sampling_index: usize,
    object_type: u8,
    chan_config: u8,
    layout: ChannelLayout,
    sce: Vec<Option<Box<SingleChannel>>>,
    cpe: Vec<Option<Box<ChannelPair>>>,
    cce: Vec<Option<Box<CouplingChannel>>>,
    lfe: Vec<Option<Box<SingleChannel>>>,
    /// Per-element SBR contexts, indexed by `elem_type * MAX_ELEM_ID + id`.
    sbr: Vec<Option<Box<Sbr>>>,
    /// Output rate of the SBR extension (0 until known).
    ext_sample_rate: u32,
    /// SBR is present (explicitly signalled or found in-band).
    sbr_active: bool,
    /// Parametric Stereo state (`m4ac.ps`): -1 undecided, 0 off, 1 on.
    ps: i32,
    pce_layout: Vec<(u8, u8, u8)>,
    /// Output channels in native layout order as `(type, id, channel)`.
    channel_map: Vec<(u8, usize, usize)>,
    /// Standard configurations match elements by type and stream order
    /// (`ff_aac_get_che`'s index mapping) instead of by instance tag. PCE
    /// layouts match exact tags.
    remap_tags: bool,
    /// Configured element count per element type, for `remap_tags`.
    elem_counts: [u8; 4],
    /// Saved output config slot (FFmpeg `ac->oc[0].status`).
    oc0_status: OcStatus,
    /// Current output config slot (FFmpeg `ac->oc[1].status`).
    oc1_status: OcStatus,
    random_state: u32,
    /// Remaining priming to drop from the decoded output, in output samples.
    /// FFmpeg's `decode_fill` sets `avci->skip_samples = 1024` when a fill
    /// element carries a "libfaac" version string, and `discard_samples`
    /// consumes it from the decoded frames.
    libfaac_skip: u32,
    output_queue: VecDeque<Frame>,
    draining: bool,
    time_base: Rational,
    codec_descriptor: CodecDescriptor,
}

impl Default for AacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AacDecoder {
    /// Create a decoder with default configuration; packets must then carry
    /// ADTS headers or an AudioSpecificConfig must be supplied through
    /// `CodecParameters::extradata` before decoding.
    pub fn new() -> Self {
        Self {
            sample_rate: 0,
            sampling_index: 0,
            object_type: 0,
            chan_config: 0,
            layout: ChannelLayout::unspec(0),
            sce: (0..MAX_ELEM_ID).map(|_| None).collect(),
            cpe: (0..MAX_ELEM_ID).map(|_| None).collect(),
            cce: (0..MAX_ELEM_ID).map(|_| None).collect(),
            lfe: (0..MAX_ELEM_ID).map(|_| None).collect(),
            sbr: (0..4 * MAX_ELEM_ID).map(|_| None).collect(),
            ext_sample_rate: 0,
            sbr_active: false,
            ps: -1,
            pce_layout: Vec::new(),
            channel_map: Vec::new(),
            remap_tags: false,
            elem_counts: [0; 4],
            oc0_status: OcStatus::None,
            oc1_status: OcStatus::None,
            random_state: 0x1f2e3d4c,
            libfaac_skip: 0,
            output_queue: VecDeque::new(),
            draining: false,
            time_base: Rational::new(0, 1),
            codec_descriptor: CodecDescriptor {
                id: CodecId::Aac,
                media_type: MediaType::Audio,
                name: "aac",
                long_name: "AAC (Advanced Audio Coding)",
                properties: CodecProperties::LOSSY,
                profiles: &[],
            },
        }
    }

    /// Create from codec parameters (mirrors `ff_aac_decode_init`).
    pub fn from_params(params: &CodecParameters) -> Result<Self> {
        let mut this = Self::new();
        this.time_base = params.time_base;
        if !params.extradata.is_empty() {
            this.parse_audio_specific_config(&params.extradata)?;
        } else if params.sample_rate > 0 {
            this.sample_rate = params.sample_rate;
            this.sampling_index = sample_rate_index(params.sample_rate);
            this.chan_config = 0;
        }
        Ok(this)
    }

    /// The output channel layout configured from the AudioSpecificConfig or
    /// ADTS channel configuration.
    pub fn layout(&self) -> &ChannelLayout {
        &self.layout
    }

    /// Parse an MPEG-4 AudioSpecificConfig (`decode_audio_specific_config`).
    fn parse_audio_specific_config(&mut self, data: &[u8]) -> Result<()> {
        let mut br = BitReader::new(data);
        let mut object_type = get_object_type(&mut br);
        let sample_rate = get_sample_rate(&mut br);
        let sampling_index = sample_rate_index(sample_rate);
        let chan_config = br.get_bits(4) as u8;

        // HE-AAC explicit signaling: extension sample rate then a new AOT.
        // AOT 29 is HE-AAC v2 (PS).
        if object_type == 5 || object_type == 29 {
            let ext_sample_rate = get_sample_rate(&mut br);
            let core_object_type = get_object_type(&mut br);
            self.ext_sample_rate = ext_sample_rate;
            self.sbr_active = true;
            if object_type == 29 {
                self.ps = 1;
            }
            object_type = core_object_type;
        }
        if object_type != 2 && object_type != 1 && object_type != 4 {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        self.object_type = object_type as u8;
        self.sample_rate = sample_rate;
        self.sampling_index = sampling_index;
        self.chan_config = chan_config;
        if chan_config != 0 {
            let tags = default_layout_map(chan_config).ok_or(Error::PatchwelcomeNotImplemented)?;
            // Mono and stereo keep the permissive element handling: a CPE in
            // a mono stream and dual-mono SCEs in a stereo stream are accepted
            // (`ff_aac_get_che` reconfigures those cases dynamically).
            self.configure_layout(tags, chan_config > 2)?;
        }

        // GASpecificConfig for the AAC-LC family: frameLengthFlag,
        // dependsOnCoreCoder (+ coreCoderDelay), extensionFlag.
        br.skip_bits(1);
        if br.get_bit() {
            br.skip_bits(14);
        }
        br.skip_bits(1);

        // A zero channel configuration carries a PCE right after the flags
        // (`decode_ga_specific_config`); its channel map is byte-aligned
        // relative to the start of the AudioSpecificConfig.
        if chan_config == 0 {
            br.skip_bits(4); // element_instance_tag
            let tags = decode_pce(&mut br, &mut self.pce_layout, 0)?;
            if tags > 0 {
                self.apply_pce_layout(tags)?;
            }
        }

        // syncExtensionType scan for SBR/PS after the core config.
        if !self.sbr_active {
            while br.bits_left() > 15 {
                if br.show_bits(11) == 0x2b7 {
                    br.skip_bits(11);
                    let ext_object_type = get_object_type(&mut br);
                    if ext_object_type == 5 && br.get_bit() {
                        // sbrPresentFlag
                        let rate = get_sample_rate(&mut br);
                        if rate == self.sample_rate {
                            // FFmpeg treats an equal rate as implicit SBR.
                            self.sbr_active = false;
                        } else {
                            self.sbr_active = true;
                            self.ext_sample_rate = rate;
                        }
                    }
                    if br.bits_left() > 11 && br.get_bits(11) == 0x548 {
                        // psPresentFlag
                        self.ps = i32::from(br.get_bit());
                    }
                    break;
                }
                br.skip_bits(1);
            }
        }

        // PS requires SBR, and implicit PS is only valid for a mono core
        // (HE-AAC v2); a multi-channel configuration disables it.
        if !self.sbr_active || self.chan_config > 1 {
            self.ps = 0;
        } else if self.ps == -1 {
            self.ps = 1;
        }
        Ok(())
    }

    /// Reconfigure for an ADTS channel configuration
    /// (`ff_aac_set_default_channel_config`).
    fn setup_channel_config(&mut self, chan_config: u8) -> Result<()> {
        self.chan_config = chan_config;
        self.remap_tags = false;
        self.elem_counts = [0; 4];
        match chan_config {
            0 => Ok(()),
            1 => {
                self.layout = ChannelLayout::mono();
                Ok(())
            }
            2 => {
                self.layout = ChannelLayout::stereo();
                Ok(())
            }
            n => {
                let tags = default_layout_map(n).ok_or(Error::PatchwelcomeNotImplemented)?;
                self.configure_layout(tags, true)?;
                Ok(())
            }
        }
    }

    fn decode_ics(
        sce: &mut SingleChannel,
        br: &mut BitReader<'_>,
        common_window: bool,
        sampling_index: usize,
        profile: AacProfile,
        random_state: &mut u32,
    ) -> Result<()> {
        let mut pulse = Pulse::default();
        let mut pulse_present = false;

        let global_gain = br.get_bits(8);
        if !common_window {
            decode_ics_info(br, &mut sce.ics, sampling_index, profile)?;
        }
        tracing::trace!(bit = br.bits_count(), "before section data");
        decode_band_types(br, &sce.ics, &mut sce.band_type)?;
        tracing::trace!(bit = br.bits_count(), "before scalefactors");
        decode_scalefactors(br, &sce.ics, &sce.band_type, &mut sce.sfo, global_gain)?;
        dequant_scalefactors(&sce.ics, &sce.band_type, &sce.sfo, &mut sce.sf);
        tracing::trace!(
            global_gain,
            bit = br.bits_count(),
            tns = sce.tns.present,
            band_types = ?&sce.band_type[..sce.ics.num_window_groups * sce.ics.max_sfb],
            sfo = ?&sce.sfo[..sce.ics.num_window_groups * sce.ics.max_sfb],
            "ics payload"
        );

        if br.get_bit() {
            if sce.ics.window_sequence[0] == crate::ics::EIGHT_SHORT_SEQUENCE {
                return Err(Error::InvalidData);
            }
            decode_pulses(br, &mut pulse, sce.ics.swb_offset, sce.ics.num_swb)?;
            pulse_present = true;
        }
        sce.tns.present = br.get_bit();
        if sce.tns.present {
            decode_tns(br, &mut sce.tns, &sce.ics, profile)?;
        }
        if br.get_bit() {
            decode_gain_control(br, &sce.ics);
        }

        decode_spectrum_and_dequant(
            br,
            pulse_present.then_some(&pulse),
            &sce.ics,
            &sce.band_type,
            &sce.sf,
            &mut sce.coeffs,
            random_state,
        )?;
        Ok(())
    }

    fn decode_cpe(&mut self, id: usize, br: &mut BitReader<'_>) -> Result<()> {
        let cpe = self.cpe[id].get_or_insert_with(|| Box::new(ChannelPair::new()));
        let profile = AacProfile::from_object_type(self.object_type);
        let sampling_index = self.sampling_index;

        let common_window = br.get_bit();
        let mut ms_present = 0usize;
        if common_window {
            decode_ics_info(br, &mut cpe.ch[0].ics, sampling_index, profile)?;
            let kb = cpe.ch[1].ics.use_kb_window[0];
            cpe.ch[1].ics = cpe.ch[0].ics.clone();
            cpe.ch[1].ics.use_kb_window[1] = kb;
            ms_present = br.get_bits(2) as usize;
            if ms_present == 3 {
                return Err(Error::InvalidData);
            } else if ms_present != 0 {
                let max_idx = cpe.ch[0].ics.num_window_groups * cpe.ch[0].ics.max_sfb;
                cpe.max_sfb_ste = cpe.ch[0].ics.max_sfb;
                if ms_present == 1 {
                    for idx in 0..max_idx {
                        cpe.ms_mask[idx] = br.get_bit();
                    }
                } else if ms_present == 2 {
                    cpe.ms_mask[..max_idx].fill(true);
                }
            }
        }

        // Split the borrow: decode each channel with the pair's state.
        let random_state = &mut self.random_state;
        let ChannelPair { ch, .. } = cpe.as_mut();
        Self::decode_ics(
            &mut ch[0],
            br,
            common_window,
            sampling_index,
            profile,
            random_state,
        )?;
        Self::decode_ics(
            &mut ch[1],
            br,
            common_window,
            sampling_index,
            profile,
            random_state,
        )?;

        if common_window && ms_present != 0 {
            apply_mid_side_stereo(cpe);
        }
        apply_intensity_stereo(cpe, ms_present);
        Ok(())
    }

    /// Decode a coupling channel element (`decode_cce`, table 4.8): coupling
    /// targets, then the CCE's own spectral data through the SCE machinery,
    /// then the per-band coupling gains.
    fn decode_cce(&mut self, id: usize, br: &mut BitReader<'_>) -> Result<()> {
        // `cce_scale` from aacdec_float.c.
        const CCE_SCALE: [f32; 4] = [
            1.090_507_7, // 2^(1/8)
            1.189_207_1, // 2^(1/4)
            std::f32::consts::SQRT_2,
            2.0,
        ];
        let profile = AacProfile::from_object_type(self.object_type);
        let sampling_index = self.sampling_index;
        let cce = self
            .cce
            .get_mut(id)
            .ok_or(Error::InvalidData)?
            .get_or_insert_with(|| Box::new(CouplingChannel::default()));

        let mut num_gain = 0usize;
        cce.coupling_point = 2 * br.get_bits(1) as u8;
        cce.num_coupled = br.get_bits(3) as usize;
        for c in 0..=cce.num_coupled {
            num_gain += 1;
            cce.type_[c] = if br.get_bit() { TYPE_CPE } else { TYPE_SCE };
            cce.id_select[c] = br.get_bits(4) as usize;
            if cce.type_[c] == TYPE_CPE {
                cce.ch_select[c] = br.get_bits(2) as u8;
                if cce.ch_select[c] == 3 {
                    num_gain += 1;
                }
            } else {
                cce.ch_select[c] = 2;
            }
        }
        // `coupling_point += get_bits1(gb) || (coupling_point >> 1)`: the
        // second bit only matters when the first selected the low point.
        let low = br.get_bit();
        cce.coupling_point += u8::from(low || cce.coupling_point >> 1 != 0);

        let sign = br.get_bit();
        let scale = CCE_SCALE[br.get_bits(2) as usize];
        tracing::trace!(
            coupling_point = cce.coupling_point,
            num_coupled = cce.num_coupled,
            num_gain,
            sign,
            scale,
            "cce coupling header"
        );

        let random_state = &mut self.random_state;
        Self::decode_ics(
            &mut cce.ch,
            br,
            false,
            sampling_index,
            profile,
            random_state,
        )?;

        for c in 0..num_gain {
            let mut idx = 0usize;
            let mut cge = true;
            let mut gain = 0i32;
            let mut gain_cache = 1.0f32;
            if c > 0 {
                // A single gain for the whole element unless the stream sends
                // one per band (`cge`); AFTER_IMDCT coupling is always cge.
                cge = cce.coupling_point == COUPLING_AFTER_IMDCT || br.get_bit();
                gain = if cge {
                    decode_scalefactor_symbol(br)? - 60
                } else {
                    0
                };
                gain_cache = scale.powf(-(gain as f32));
            }
            tracing::trace!(c, cge, gain, "cce gain list");
            if cce.coupling_point == COUPLING_AFTER_IMDCT {
                cce.gain[c][0] = gain_cache;
            } else {
                for _g in 0..cce.ch.ics.num_window_groups {
                    for _sfb in 0..cce.ch.ics.max_sfb {
                        if cce.ch.band_type[idx] != ZERO_BT {
                            if !cge {
                                let t = decode_scalefactor_symbol(br)? - 60;
                                if t != 0 {
                                    gain += t;
                                    let (t, s) = if sign {
                                        (gain >> 1, 1.0 - 2.0 * (gain & 1) as f32)
                                    } else {
                                        (gain, 1.0)
                                    };
                                    gain_cache = scale.powf(-(t as f32)) * s;
                                }
                            }
                            cce.gain[c][idx] = gain_cache;
                        }
                        idx += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Parse one raw_data_block (`decode_frame_ga`) and queue the PCM frame.
    fn decode_ga(&mut self, br: &mut BitReader<'_>, packet: &Packet) -> Result<()> {
        let mut present: Vec<(u8, usize)> = Vec::new();
        let mut audio_found = false;
        let mut pce_found = false;
        let payload_alignment = br.bits_count();
        // Elements seen so far per type, for the standard-config remap.
        let mut elem_seen = [0u8; 4];
        // Last channel element seen, for SBR extension payloads.
        let mut che_prev: Option<(u8, usize)> = None;

        loop {
            let elem_type = br.get_bits(3) as u8;
            if elem_type == TYPE_END {
                break;
            }
            let raw_id = br.get_bits(4) as usize;
            // Standard configurations resolve elements by type and stream
            // order, whatever instance tags the stream uses
            // (`ff_aac_get_che`). PCE layouts use the exact tags.
            let elem_id = self.element_id(elem_type, raw_id, &mut elem_seen)?;
            tracing::trace!(elem_type, elem_id, bit = br.bits_count(), "element");

            if elem_type != TYPE_PCE && self.layout.nb_channels == 0 && self.chan_config == 0 {
                // FFmpeg requires a configured layout unless a PCE configures it.
                return Err(Error::InvalidData);
            }

            match elem_type {
                TYPE_SCE => {
                    let random_state = &mut self.random_state;
                    let sce =
                        self.sce[elem_id].get_or_insert_with(|| Box::new(SingleChannel::default()));
                    Self::decode_ics(
                        sce,
                        br,
                        false,
                        self.sampling_index,
                        AacProfile::from_object_type(self.object_type),
                        random_state,
                    )?;
                    present.push((TYPE_SCE, elem_id));
                    audio_found = true;
                }
                TYPE_CPE => {
                    self.decode_cpe(elem_id, br)?;
                    present.push((TYPE_CPE, elem_id));
                    audio_found = true;
                }
                TYPE_LFE => {
                    let random_state = &mut self.random_state;
                    let sce =
                        self.lfe[elem_id].get_or_insert_with(|| Box::new(SingleChannel::default()));
                    Self::decode_ics(
                        sce,
                        br,
                        false,
                        self.sampling_index,
                        AacProfile::from_object_type(self.object_type),
                        random_state,
                    )?;
                    present.push((TYPE_LFE, elem_id));
                    audio_found = true;
                }
                TYPE_DSE => skip_data_stream_element(br)?,
                TYPE_PCE => {
                    let pushed = self.push_output_configuration();
                    if pce_found && !pushed {
                        return Err(Error::InvalidData);
                    }
                    let tags = decode_pce(br, &mut self.pce_layout, payload_alignment)?;
                    if pce_found {
                        tracing::warn!(
                            "Not evaluating a further program_config_element as this construct is dubious at best."
                        );
                        self.pop_output_configuration();
                    } else {
                        self.apply_pce_layout(tags)?;
                        // output_configure(..., OC_TRIAL_PCE, 1)
                        self.oc1_status = OcStatus::TrialPce;
                        pce_found = true;
                    }
                }
                TYPE_FIL => {
                    let mut cnt = elem_id;
                    if elem_id == 15 {
                        // Same as C's `cnt += get_bits(8) - 1`: add first so a
                        // zero escape byte cannot underflow.
                        cnt = cnt + br.get_bits(8) as usize - 1;
                    }
                    if br.bits_left() < 8 * cnt as isize {
                        return Err(Error::InvalidData);
                    }
                    while cnt > 0 {
                        cnt -= self.decode_extension_payload(br, cnt, che_prev)?;
                    }
                }
                TYPE_CCE => {
                    self.decode_cce(elem_id, br)?;
                    present.push((TYPE_CCE, elem_id));
                }
                _ => return Err(Error::InvalidData),
            }

            if elem_type < TYPE_DSE {
                che_prev = Some((elem_type, elem_id));
            }

            if br.bits_left() < 3 {
                return Err(Error::InvalidData);
            }
        }

        if !audio_found {
            return Ok(());
        }
        if self.oc1_status != OcStatus::None {
            self.oc1_status = OcStatus::Locked;
        }
        if self.layout.nb_channels > 2 {
            return self.output_multichannel(&present, packet);
        }

        let multiplier = usize::from(self.sbr_active && self.ext_sample_rate > self.sample_rate);
        let samples = FRAME_SAMPLES << multiplier;
        let downsampled = self.sbr_active
            && self.ext_sample_rate != 0
            && self.ext_sample_rate < 2 * self.sample_rate;

        // Coupling channels run before their targets, as in the C decoder's
        // element loop (type order): a CCE's gains, and for AFTER_IMDCT
        // coupling its IMDCT output, must be ready before any target runs.
        for &(ty, id) in &present {
            if ty != TYPE_CCE {
                continue;
            }
            let cce = self.cce[id].as_mut().unwrap();
            if cce.ch.tns.present {
                apply_tns(&mut cce.ch.coeffs, &cce.ch.tns, &cce.ch.ics, true);
            }
            if cce.coupling_point == COUPLING_AFTER_IMDCT {
                let out = imdct_and_windowing(&cce.ch.ics, &cce.ch.coeffs, &mut cce.ch.saved);
                cce.output.copy_from_slice(&out);
            }
        }

        let mut planes: Vec<FramePlane> = Vec::new();
        let mut plane_sources: Vec<(u8, usize, usize)> = Vec::new();
        for &(ty, id) in &present {
            let cces = &self.cce;
            match ty {
                TYPE_SCE => {
                    let sce = self.sce[id].as_mut().unwrap();
                    apply_channel_coupling(
                        cces,
                        std::slice::from_mut(&mut **sce),
                        ty,
                        id,
                        COUPLING_BEFORE_TNS,
                    );
                    if sce.tns.present {
                        apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                    }
                    apply_channel_coupling(
                        cces,
                        std::slice::from_mut(&mut **sce),
                        ty,
                        id,
                        COUPLING_BETWEEN_TNS_AND_IMDCT,
                    );
                    let mut core = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    if self.sbr_active {
                        let mut up0 = vec![0.0f32; samples];
                        let mut up1 = vec![0.0f32; samples];
                        let sbr = self.sbr[id].get_or_insert_with(|| Box::new(Sbr::new()));
                        let ps = self.ps == 1;
                        if ps {
                            sbr.apply(
                                TYPE_SCE,
                                &mut [&mut core],
                                &mut [&mut up0[..], &mut up1[..]],
                                downsampled,
                                true,
                            );
                        } else {
                            sbr.apply(
                                TYPE_SCE,
                                &mut [&mut core],
                                &mut [&mut up0[..]],
                                downsampled,
                                false,
                            );
                        }
                        // `spectral_to_sample` applies AFTER_IMDCT coupling
                        // after SBR, on the upsampled output; an SCE target is
                        // always coupled on its first channel only.
                        apply_independent_channel_coupling(cces, &mut [&mut up0[..]], ty, id);
                        planes.push(plane_from_samples(&up0));
                        plane_sources.push((TYPE_SCE, id, 0));
                        if ps {
                            planes.push(plane_from_samples(&up1));
                            plane_sources.push((TYPE_SCE, id, 1));
                        }
                    } else {
                        apply_independent_channel_coupling(cces, &mut [&mut core[..]], ty, id);
                        planes.push(plane_from_samples(&core));
                        plane_sources.push((TYPE_SCE, id, 0));
                    }
                }
                TYPE_CPE => {
                    let cpe = self.cpe[id].as_mut().unwrap();
                    apply_channel_coupling(cces, &mut cpe.ch[..], ty, id, COUPLING_BEFORE_TNS);
                    for ch in 0..2 {
                        let sce = &mut cpe.ch[ch];
                        if sce.tns.present {
                            apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                        }
                    }
                    apply_channel_coupling(
                        cces,
                        &mut cpe.ch[..],
                        ty,
                        id,
                        COUPLING_BETWEEN_TNS_AND_IMDCT,
                    );
                    let mut core = [[0.0f32; FRAME_SAMPLES]; 2];
                    for ch in 0..2 {
                        let sce = &mut cpe.ch[ch];
                        core[ch] = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    }
                    if self.sbr_active {
                        let mut up0 = vec![0.0f32; samples];
                        let mut up1 = vec![0.0f32; samples];
                        let sbr =
                            self.sbr[MAX_ELEM_ID + id].get_or_insert_with(|| Box::new(Sbr::new()));
                        let [c0, c1] = &mut core;
                        sbr.apply(
                            TYPE_CPE,
                            &mut [c0, c1],
                            &mut [&mut up0[..], &mut up1[..]],
                            downsampled,
                            false,
                        );
                        apply_independent_channel_coupling(
                            cces,
                            &mut [&mut up0[..], &mut up1[..]],
                            ty,
                            id,
                        );
                        planes.push(plane_from_samples(&up0));
                        plane_sources.push((TYPE_CPE, id, 0));
                        planes.push(plane_from_samples(&up1));
                        plane_sources.push((TYPE_CPE, id, 1));
                    } else {
                        let [c0, c1] = &mut core;
                        apply_independent_channel_coupling(
                            cces,
                            &mut [&mut c0[..], &mut c1[..]],
                            ty,
                            id,
                        );
                        planes.push(plane_from_samples(&core[0]));
                        plane_sources.push((TYPE_CPE, id, 0));
                        planes.push(plane_from_samples(&core[1]));
                        plane_sources.push((TYPE_CPE, id, 1));
                    }
                }
                TYPE_LFE => {
                    let sce = self.lfe[id].as_mut().unwrap();
                    if sce.tns.present {
                        apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                    }
                    let core = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    planes.push(plane_from_samples(&core));
                    plane_sources.push((TYPE_LFE, id, 0));
                }
                _ => {}
            }
        }
        if let Some(indices) = channel_map_plane_indices(&plane_sources, &self.channel_map) {
            let ordered = indices
                .into_iter()
                .map(|index| planes[index].clone())
                .collect();
            planes = ordered;
        } else if (planes.len() as i32) < self.layout.nb_channels && self.layout.nb_channels <= 2 {
            planes = pad_missing_channels(
                planes,
                &plane_sources,
                &self.channel_map,
                self.layout.nb_channels as usize,
                samples,
            );
        }
        if planes.is_empty() || planes.len() > 2 {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let layout = if planes.len() == 1 {
            ChannelLayout::mono()
        } else {
            ChannelLayout::stereo()
        };

        let mut frame = Frame::new_audio(
            samples as u32,
            SampleFormat::Fltp,
            self.sample_rate << multiplier,
            layout,
        );
        frame.pts = packet.pts;
        frame.pkt_dts = packet.dts;
        frame.best_effort_timestamp = packet.pts;
        frame.duration = samples as i64;
        frame.time_base = self.time_base;
        if let FrameData::Audio(audio) = &mut frame.data {
            audio.planes = planes;
        }
        self.output_queue.push_back(frame);
        Ok(())
    }

    /// Assemble a multichannel frame: decode every element, apply SBR to each
    /// element that carries it, then place its channels in native layout
    /// order (`spectral_to_sample`).
    ///
    /// Like the C decoder, every element runs through a QMF stage once SBR is
    /// active, the LFE included: an element with no SBR data of its own stays
    /// in pure upsampling mode (`sbr->start` off) but still doubles its rate.
    fn output_multichannel(&mut self, present: &[(u8, usize)], packet: &Packet) -> Result<()> {
        let multiplier = usize::from(self.sbr_active && self.ext_sample_rate > self.sample_rate);
        let samples = FRAME_SAMPLES << multiplier;
        let downsampled = self.sbr_active
            && self.ext_sample_rate != 0
            && self.ext_sample_rate < 2 * self.sample_rate;
        // Coupling channels run before their targets (see `decode_ga`).
        for &(ty, id) in present {
            if ty != TYPE_CCE {
                continue;
            }
            let cce = self.cce[id].as_mut().ok_or(Error::InvalidData)?;
            if cce.ch.tns.present {
                apply_tns(&mut cce.ch.coeffs, &cce.ch.tns, &cce.ch.ics, true);
            }
            if cce.coupling_point == COUPLING_AFTER_IMDCT {
                let out = imdct_and_windowing(&cce.ch.ics, &cce.ch.coeffs, &mut cce.ch.saved);
                cce.output.copy_from_slice(&out);
            }
        }
        // (element type, element id, decoded channel samples)
        let mut cores: Vec<(u8, usize, [Vec<f32>; 2])> = Vec::new();
        for &(ty, id) in present {
            let cces = &self.cce;
            let mut core = [[0.0f32; FRAME_SAMPLES]; 2];
            let nch = match ty {
                TYPE_SCE => {
                    let sce = self.sce[id].as_mut().ok_or(Error::InvalidData)?;
                    apply_channel_coupling(
                        cces,
                        std::slice::from_mut(&mut **sce),
                        ty,
                        id,
                        COUPLING_BEFORE_TNS,
                    );
                    if sce.tns.present {
                        apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                    }
                    apply_channel_coupling(
                        cces,
                        std::slice::from_mut(&mut **sce),
                        ty,
                        id,
                        COUPLING_BETWEEN_TNS_AND_IMDCT,
                    );
                    core[0] = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    1
                }
                TYPE_CPE => {
                    let cpe = self.cpe[id].as_mut().ok_or(Error::InvalidData)?;
                    apply_channel_coupling(cces, &mut cpe.ch[..], ty, id, COUPLING_BEFORE_TNS);
                    for ch in 0..2 {
                        let sce = &mut cpe.ch[ch];
                        if sce.tns.present {
                            apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                        }
                    }
                    apply_channel_coupling(
                        cces,
                        &mut cpe.ch[..],
                        ty,
                        id,
                        COUPLING_BETWEEN_TNS_AND_IMDCT,
                    );
                    for ch in 0..2 {
                        let sce = &mut cpe.ch[ch];
                        core[ch] = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    }
                    2
                }
                TYPE_LFE => {
                    let sce = self.lfe[id].as_mut().ok_or(Error::InvalidData)?;
                    if sce.tns.present {
                        apply_tns(&mut sce.coeffs, &sce.tns, &sce.ics, true);
                    }
                    core[0] = imdct_and_windowing(&sce.ics, &sce.coeffs, &mut sce.saved);
                    1
                }
                _ => continue,
            };
            let mut out = if self.sbr_active {
                let mut out0 = vec![0.0f32; samples];
                let mut out1 = vec![0.0f32; samples];
                // PS is only signalled for a mono core, but the C decoder
                // still exposes the second synthesis buffer when it is set.
                let ps = self.ps == 1;
                let sbr = self.sbr[ty as usize * MAX_ELEM_ID + id]
                    .get_or_insert_with(|| Box::new(Sbr::new()));
                match nch {
                    2 => {
                        let [c0, c1] = &mut core;
                        sbr.apply(
                            ty,
                            &mut [c0, c1],
                            &mut [&mut out0[..], &mut out1[..]],
                            downsampled,
                            false,
                        );
                    }
                    _ if ps => {
                        sbr.apply(
                            ty,
                            &mut [&mut core[0]],
                            &mut [&mut out0[..], &mut out1[..]],
                            downsampled,
                            true,
                        );
                    }
                    _ => {
                        sbr.apply(
                            ty,
                            &mut [&mut core[0]],
                            &mut [&mut out0[..]],
                            downsampled,
                            false,
                        );
                    }
                }
                [out0, out1]
            } else {
                [core[0].to_vec(), core[1].to_vec()]
            };
            {
                let [o0, o1] = &mut out;
                if nch == 2 {
                    apply_independent_channel_coupling(
                        cces,
                        &mut [&mut o0[..], &mut o1[..]],
                        ty,
                        id,
                    );
                } else {
                    apply_independent_channel_coupling(cces, &mut [&mut o0[..]], ty, id);
                }
            }
            cores.push((ty, id, out));
        }
        let mut planes = Vec::with_capacity(self.channel_map.len());
        for &(ty, id, ch) in &self.channel_map {
            let core = cores
                .iter()
                .find(|(t, i, _)| *t == ty && *i == id)
                .ok_or(Error::InvalidData)?;
            planes.push(plane_from_samples(&core.2[ch]));
        }
        if planes.is_empty() || planes.len() != self.channel_map.len() {
            return Err(Error::InvalidData);
        }
        let mut frame = Frame::new_audio(
            samples as u32,
            SampleFormat::Fltp,
            self.sample_rate << multiplier,
            self.layout.clone(),
        );
        frame.pts = packet.pts;
        frame.pkt_dts = packet.dts;
        frame.best_effort_timestamp = packet.pts;
        frame.duration = samples as i64;
        frame.time_base = self.time_base;
        if let FrameData::Audio(audio) = &mut frame.data {
            audio.planes = planes;
        }
        self.output_queue.push_back(frame);
        Ok(())
    }

    /// Decode one extension payload, returning the number of bytes consumed
    /// (`decode_extension_payload`).  SBR payloads are decoded into the
    /// element that preceded the FIL element; PS and other payloads are
    /// skipped.
    fn decode_extension_payload(
        &mut self,
        br: &mut BitReader<'_>,
        cnt: usize,
        che_prev: Option<(u8, usize)>,
    ) -> Result<usize> {
        let ext_type = br.get_bits(4);
        tracing::trace!(ext_type, cnt, ?che_prev, "extension payload");
        match ext_type {
            // EXT_FILL: `decode_fill` looks for a libfaac version string.
            0x0 => self.decode_fill(br, cnt),
            // EXT_SBR_DATA_CRC, EXT_SBR_DATA
            0xe | 0xd => {
                let crc = ext_type == 0xe;
                match che_prev {
                    Some((ty @ (TYPE_SCE | TYPE_CPE), id)) => {
                        self.sbr_active = true;
                        if self.ext_sample_rate == 0 {
                            self.ext_sample_rate = 2 * self.sample_rate;
                        }
                        // Implicitly signalled HE-AAC v2: mono core with SBR.
                        if self.ps == -1 && ty == TYPE_SCE && self.layout.nb_channels == 1 {
                            self.ps = 1;
                        }
                        let slot = ty as usize * MAX_ELEM_ID + id;
                        let sbr = self.sbr[slot].get_or_insert_with(|| Box::new(Sbr::new()));
                        sbr.decode_extension(br, crc, cnt, ty, self.sample_rate, self.ps == 1);
                    }
                    _ => br.skip_bits(8 * cnt - 4),
                }
            }
            // EXT_FILL_DATA, EXT_DATA_ELEMENT, EXT_DYNAMIC_RANGE and
            // anything unknown: skipped as in the C decoder.
            _ => br.skip_bits(8 * cnt - 4),
        }
        Ok(cnt)
    }

    /// `decode_fill`: read the fill payload and mark one frame of priming
    /// when it carries a libfaac version string.
    fn decode_fill(&mut self, br: &mut BitReader<'_>, cnt: usize) {
        let mut len = 8 * cnt - 4;
        if len < 13 + 7 * 8 {
            br.skip_bits(len);
            return;
        }
        br.skip_bits(13); // extension type
        len -= 13;
        let mut buf = [0u8; 256];
        let mut i = 0;
        while i + 1 < buf.len() && len >= 8 {
            buf[i] = br.get_bits(8) as u8;
            i += 1;
            len -= 8;
        }
        br.skip_bits(len);
        if libfaac_version(&buf[..i]).is_some() {
            self.libfaac_skip = 1024;
        }
    }

    /// Consume the `decode_fill` priming from the frames the packet produced,
    /// like `discard_samples` does for `avci->skip_samples`: the count is in
    /// output samples and is compared with each frame's `nb_samples`.
    fn apply_libfaac_priming(&mut self, first: usize) {
        let mut idx = first;
        while self.libfaac_skip > 0 && idx < self.output_queue.len() {
            let samples = self.output_queue[idx]
                .audio()
                .map_or(0, |audio| audio.nb_samples as usize);
            if samples == 0 {
                idx += 1;
                continue;
            }
            let take = (self.libfaac_skip as usize).min(samples);
            let keep = trim_audio_frame(&mut self.output_queue[idx], take, 0);
            self.libfaac_skip -= take as u32;
            if keep == 0 {
                self.output_queue.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    /// Map a bitstream element tag to the configured element slot
    /// (`ff_aac_get_che`): standard configurations resolve by type and stream
    /// order, PCE layouts by exact tag.
    fn element_id(&self, elem_type: u8, raw_id: usize, seen: &mut [u8; 4]) -> Result<usize> {
        if self.remap_tags && matches!(elem_type, TYPE_SCE | TYPE_CPE | TYPE_LFE) {
            let ty = (elem_type & 3) as usize;
            let id = seen[ty] as usize;
            if id >= self.elem_counts[ty] as usize {
                return Err(Error::InvalidData);
            }
            seen[ty] += 1;
            Ok(id)
        } else {
            Ok(raw_id)
        }
    }

    /// Save current output configuration if and only if it has been locked
    /// (`push_output_configuration`).
    fn push_output_configuration(&mut self) -> bool {
        let pushed = self.oc1_status == OcStatus::Locked || self.oc0_status == OcStatus::None;
        if pushed {
            self.oc0_status = self.oc1_status;
        }
        self.oc1_status = OcStatus::None;
        pushed
    }

    /// Restore the previous output configuration if and only if the current
    /// configuration is unlocked (`pop_output_configuration`).
    fn pop_output_configuration(&mut self) {
        if self.oc1_status != OcStatus::Locked && self.oc0_status != OcStatus::None {
            self.oc1_status = self.oc0_status;
            self.oc0_status = OcStatus::None;
        } else {
            self.oc1_status = OcStatus::None;
        }
    }

    /// Apply an in-band PCE layout (`ff_aac_output_configure`).
    fn apply_pce_layout(&mut self, tags: usize) -> Result<()> {
        // PCE elements are matched by their exact tags.
        self.remap_tags = false;
        self.elem_counts = [0; 4];
        let layout: Vec<(u8, u8, u8)> = self.pce_layout[..tags].to_vec();
        let mut channels = 0usize;
        for &(ty, _id, pos) in &layout {
            if pos != AAC_CHANNEL_OFF && pos != AAC_CHANNEL_CC {
                channels += 1 + usize::from(ty == TYPE_CPE);
            }
        }
        self.chan_config = 0;
        self.channel_map.clear();
        match channels {
            1 | 2 => {
                self.layout = if channels == 1 {
                    ChannelLayout::mono()
                } else {
                    ChannelLayout::stereo()
                };
                self.channel_map = pce_channel_map(&layout);
                if channels == 2 {
                    self.ps = 0;
                }
            }
            _ => {
                self.configure_layout(&layout, false)?;
            }
        }
        Ok(())
    }

    /// Assign the element channels described by `tags` to native-order output
    /// channels (`sniff_channel_order`/`che_configure` restricted to the
    /// positions this decoder understands).
    fn configure_layout(&mut self, tags: &[(u8, u8, u8)], standard: bool) -> Result<usize> {
        // Standard configurations resolve elements by type and stream order
        // at decode time; PCE layouts keep their exact tags.
        self.remap_tags = standard;
        self.elem_counts = [0; 4];
        for &(ty, _, _) in tags {
            self.elem_counts[(ty & 3) as usize] += 1;
        }
        let front_cpes = tags
            .iter()
            .filter(|&&(ty, _, pos)| ty == TYPE_CPE && pos == AAC_CHANNEL_FRONT)
            .count();
        // (output channel, element type, element id, channel of the element)
        let mut assigned: Vec<(Channel, u8, usize, usize)> = Vec::new();
        let mut front_pairs = 0usize;
        let mut front_sces = 0usize;
        let mut side_pairs = 0usize;
        let mut back_pairs = 0usize;
        let mut back_sces = 0usize;
        let mut lfe = 0usize;
        for &(ty, id, pos) in tags {
            match pos {
                AAC_CHANNEL_OFF | AAC_CHANNEL_CC => {}
                AAC_CHANNEL_LFE => {
                    let ch = if lfe == 0 {
                        Channel::LowFrequency
                    } else {
                        Channel::LowFrequency2
                    };
                    assigned.push((ch, ty, id as usize, 0));
                    lfe += 1;
                }
                AAC_CHANNEL_FRONT => match ty {
                    TYPE_CPE => {
                        // Standard configurations keep the single-pass
                        // `ff_aac_channel_map` order: inner pair first. A PCE
                        // is sniffed again on FFmpeg's own sorted map, which
                        // was measured to put the first front pair at FL/FR
                        // and a second pair at TFL/TFR.
                        let (l, r) = if standard {
                            match (front_pairs, front_cpes) {
                                (0, 1) => (Channel::FrontLeft, Channel::FrontRight),
                                (0, _) => (Channel::FrontLeftOfCenter, Channel::FrontRightOfCenter),
                                (1, _) => (Channel::FrontLeft, Channel::FrontRight),
                                _ => return Err(Error::PatchwelcomeNotImplemented),
                            }
                        } else {
                            match front_pairs {
                                0 => (Channel::FrontLeft, Channel::FrontRight),
                                1 => (Channel::TopFrontLeft, Channel::TopFrontRight),
                                _ => return Err(Error::PatchwelcomeNotImplemented),
                            }
                        };
                        assigned.push((l, ty, id as usize, 0));
                        assigned.push((r, ty, id as usize, 1));
                        front_pairs += 1;
                    }
                    _ => {
                        if front_sces > 0 {
                            return Err(Error::PatchwelcomeNotImplemented);
                        }
                        assigned.push((Channel::FrontCenter, ty, id as usize, 0));
                        front_sces += 1;
                    }
                },
                AAC_CHANNEL_SIDE => {
                    if ty != TYPE_CPE || side_pairs > 0 {
                        return Err(Error::PatchwelcomeNotImplemented);
                    }
                    assigned.push((Channel::SideLeft, ty, id as usize, 0));
                    assigned.push((Channel::SideRight, ty, id as usize, 1));
                    side_pairs += 1;
                }
                AAC_CHANNEL_BACK => match ty {
                    TYPE_CPE => {
                        if back_pairs > 0 {
                            return Err(Error::PatchwelcomeNotImplemented);
                        }
                        assigned.push((Channel::BackLeft, ty, id as usize, 0));
                        assigned.push((Channel::BackRight, ty, id as usize, 1));
                        back_pairs += 1;
                    }
                    _ => {
                        if back_sces > 0 {
                            return Err(Error::PatchwelcomeNotImplemented);
                        }
                        assigned.push((Channel::BackCenter, ty, id as usize, 0));
                        back_sces += 1;
                    }
                },
                _ => return Err(Error::InvalidData),
            }
        }
        if assigned.is_empty() {
            return Err(Error::InvalidData);
        }
        assigned.sort_by_key(|&(ch, ..)| ch as i32);
        let channels: Vec<Channel> = assigned.iter().map(|&(ch, ..)| ch).collect();
        self.layout = ChannelLayout {
            order: ChannelOrder::Native,
            nb_channels: channels.len() as i32,
            channels,
        };
        self.channel_map = assigned
            .iter()
            .map(|&(_, ty, id, ch)| (ty, id, ch))
            .collect();
        Ok(assigned.len())
    }
}

impl Decoder for AacDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let packet = match packet {
            None => {
                self.draining = true;
                return Ok(());
            }
            Some(p) => p,
        };
        self.draining = false;
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        let first_frame = self.output_queue.len();

        let mut pos = 0usize;
        loop {
            let mut br = BitReader::new(&data[pos..]);
            if br.show_bits(12) == 0xfff {
                let hdr = parse_adts_header(&mut br).ok_or(Error::InvalidData)?;
                if hdr.object_type != 2 && hdr.object_type != 1 && hdr.object_type != 4 {
                    return Err(Error::PatchwelcomeNotImplemented);
                }
                if hdr.chan_config != 0 {
                    if hdr.chan_config != self.chan_config {
                        // A new channel configuration re-opens the PS decision.
                        self.ps = -1;
                    }
                    self.setup_channel_config(hdr.chan_config)?;
                }
                self.sampling_index = hdr.sampling_index as usize;
                self.object_type = hdr.object_type;
                self.sample_rate = hdr.sample_rate;
                if !hdr.crc_absent {
                    br.skip_bits(16);
                }
                self.decode_ga(&mut br, packet)?;
                pos += hdr.frame_length;
            } else {
                if self.sample_rate == 0 || self.object_type == 0 {
                    return Err(Error::InvalidData);
                }
                self.decode_ga(&mut br, packet)?;
                pos = data.len();
            }
            if pos >= data.len() {
                break;
            }
        }
        self.apply_libfaac_priming(first_frame);
        apply_packet_trim(
            &mut self.output_queue,
            first_frame,
            packet.trim_start,
            packet.trim_end,
        );
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.output_queue.clear();
        self.draining = false;
        self.libfaac_skip = 0;
        for sce in self.sce.iter_mut().flatten() {
            sce.saved = [0.0; 1536];
        }
        for cpe in self.cpe.iter_mut().flatten() {
            cpe.ch[0].saved = [0.0; 1536];
            cpe.ch[1].saved = [0.0; 1536];
        }
        for cce in self.cce.iter_mut().flatten() {
            cce.ch.saved = [0.0; 1536];
        }
        for lfe in self.lfe.iter_mut().flatten() {
            lfe.saved = [0.0; 1536];
        }
        for sbr in self.sbr.iter_mut().flatten() {
            sbr.reset();
        }
        // `random_state` is deliberately not reset: FFmpeg's flush() only
        // clears the overlap buffers and SBR/USAC state, so the PNS noise
        // sequence keeps running across a seek (aacdec.c, flush()).
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

impl std::fmt::Debug for AacDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AacDecoder")
            .field("sample_rate", &self.sample_rate)
            .field("object_type", &self.object_type)
            .field("chan_config", &self.chan_config)
            .finish()
    }
}

/// `get_object_type` from `libavcodec/mpeg4audio.c`.
fn get_object_type(br: &mut BitReader<'_>) -> u32 {
    let mut object_type = br.get_bits(5);
    if object_type == 31 {
        object_type = 32 + br.get_bits(6);
    }
    object_type
}

/// `get_sample_rate` from `libavcodec/mpeg4audio.c`.
fn get_sample_rate(br: &mut BitReader<'_>) -> u32 {
    let index = br.get_bits(4) as usize;
    if index == 0x0f {
        br.get_bits(24)
    } else {
        MPEG4_SAMPLE_RATES[index.min(15)]
    }
}

/// `ff_aac_sample_rate_idx` from `libavcodec/aac.h`.
pub fn sample_rate_index(rate: u32) -> usize {
    if rate >= 92017 {
        0
    } else if rate >= 75132 {
        1
    } else if rate >= 55426 {
        2
    } else if rate >= 46009 {
        3
    } else if rate >= 37566 {
        4
    } else if rate >= 27713 {
        5
    } else if rate >= 23004 {
        6
    } else if rate >= 18783 {
        7
    } else if rate >= 13856 {
        8
    } else if rate >= 11502 {
        9
    } else if rate >= 9391 {
        10
    } else {
        11
    }
}

/// `skip_data_stream_element` (table 4.10).
fn skip_data_stream_element(br: &mut BitReader<'_>) -> Result<()> {
    let byte_align = br.get_bit();
    let mut count = br.get_bits(8) as usize;
    if count == 255 {
        count += br.get_bits(8) as usize;
    }
    if byte_align {
        br.align();
    }
    if br.bits_left() < 8 * count as isize {
        return Err(Error::InvalidData);
    }
    br.skip_bits(8 * count);
    Ok(())
}

/// `decode_gain_control`: parse and discard gain control data.
fn decode_gain_control(br: &mut BitReader<'_>, ics: &Ics) {
    // {wd_num, wd_test, aloc_size} per window sequence.
    const GAIN_MODE: [[usize; 3]; 4] = [[1, 0, 5], [2, 1, 2], [8, 0, 2], [2, 1, 5]];
    let mode = ics.window_sequence[0] as usize;
    let max_band = br.get_bits(2);
    for _bd in 0..max_band {
        for wd in 0..GAIN_MODE[mode][0] {
            let adjust_num = br.get_bits(3);
            for _ad in 0..adjust_num {
                let bits = 4 + if wd == 0 && GAIN_MODE[mode][1] != 0 {
                    4
                } else {
                    GAIN_MODE[mode][2]
                };
                br.skip_bits(bits);
            }
        }
    }
}

/// `sscanf(buf, "libfaac %d.%d", &major, &minor) == 2`: FAAC writes its
/// encoder version into the fill element, and FFmpeg treats it as a marker
/// for one frame of encoder priming.
fn libfaac_version(buf: &[u8]) -> Option<(i64, i64)> {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let text = std::str::from_utf8(&buf[..end]).ok()?;
    let rest = text.strip_prefix("libfaac")?;
    let (major, rest) = sscanf_int(rest)?;
    let rest = rest.strip_prefix('.')?;
    let (minor, _) = sscanf_int(rest)?;
    Some((major, minor))
}

/// One `%d` conversion: skip leading whitespace, then an optional sign and
/// decimal digits. Returns the value and the unconverted remainder.
fn sscanf_int(s: &str) -> Option<(i64, &str)> {
    let s = s.trim_start();
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut sign = 1i64;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        if bytes[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let start = i;
    let mut value: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(bytes[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    Some((sign * value, &s[i..]))
}

/// Trim `start` samples from the front and `end` samples from the back of a
/// decoded planar-float frame, returning the number of samples left.
///
/// Plane buffers are rebuilt (offset 0, linesize = new length) because some
/// consumers read `buffer.data()` from the start and ignore the plane offset.
fn trim_audio_frame(frame: &mut Frame, start: usize, end: usize) -> usize {
    let FrameData::Audio(audio) = &mut frame.data else {
        return 0;
    };
    let total = audio.nb_samples as usize;
    let new_start = start.min(total);
    let new_end = total.saturating_sub(end).max(new_start);
    let keep = new_end - new_start;
    for plane in &mut audio.planes {
        let data = plane.buffer.data();
        let from = (plane.offset + new_start * 4).min(data.len());
        let to = (plane.offset + new_end * 4).min(data.len());
        plane.buffer = Buffer::from_slice(&data[from..to]);
        plane.offset = 0;
        plane.linesize = to - from;
    }
    audio.nb_samples = keep as u32;
    frame.duration = keep as i64;
    keep
}

/// Apply a packet's gapless trim (`trim_start`/`trim_end`) to the frames it
/// produced, mirroring FFmpeg's generic decode.c handling of
/// AV_PKT_DATA_SKIP_SAMPLES: priming is consumed from the front, padding from
/// the back, and frames trimmed to nothing are dropped.
fn apply_packet_trim(queue: &mut VecDeque<Frame>, first: usize, trim_start: u32, trim_end: u32) {
    let samples = |frame: &Frame| frame.audio().map_or(0, |a| a.nb_samples as usize);

    let mut start = trim_start as usize;
    let mut idx = first;
    while start > 0 && idx < queue.len() {
        let n = samples(&queue[idx]);
        let consumed = n.min(start);
        let keep = trim_audio_frame(&mut queue[idx], consumed, 0);
        start -= consumed;
        if keep == 0 {
            queue.remove(idx);
        } else {
            idx += 1;
        }
    }

    let mut end = trim_end as usize;
    let mut idx = queue.len();
    while end > 0 && idx > first {
        idx -= 1;
        let n = samples(&queue[idx]);
        let consumed = n.min(end);
        let keep = trim_audio_frame(&mut queue[idx], 0, consumed);
        end -= consumed;
        if keep == 0 {
            queue.remove(idx);
        }
    }
}

/// Build a float audio plane from decoded samples.
fn plane_from_samples(samples: &[f32]) -> FramePlane {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for s in samples {
        bytes.extend_from_slice(&s.to_ne_bytes());
    }
    FramePlane {
        buffer: Buffer::from_slice(&bytes),
        offset: 0,
        linesize: samples.len() * 4,
    }
}

/// Expand PCE elements into the channels they contribute, in PCE order.
fn pce_channel_map(layout: &[(u8, u8, u8)]) -> Vec<(u8, usize, usize)> {
    let mut channel_map = Vec::new();
    for &(ty, id, position) in layout {
        if position == AAC_CHANNEL_OFF || position == AAC_CHANNEL_CC {
            continue;
        }
        match ty {
            TYPE_CPE => {
                channel_map.push((TYPE_CPE, id as usize, 0));
                channel_map.push((TYPE_CPE, id as usize, 1));
            }
            TYPE_SCE | TYPE_LFE => channel_map.push((ty, id as usize, 0)),
            _ => {}
        }
    }
    channel_map
}

/// Map decoded planes to their configured output channels.
fn channel_map_plane_indices(
    sources: &[(u8, usize, usize)],
    channel_map: &[(u8, usize, usize)],
) -> Option<Vec<usize>> {
    if sources.len() != channel_map.len() {
        return None;
    }
    channel_map
        .iter()
        .map(|entry| sources.iter().position(|source| source == entry))
        .collect()
}

/// Place decoded planes into the configured output channels, leaving channels
/// without a decoded element silent (`spectral_to_sample`: a channel element
/// that is configured but not present is zeroed).
fn pad_missing_channels(
    planes: Vec<FramePlane>,
    sources: &[(u8, usize, usize)],
    channel_map: &[(u8, usize, usize)],
    channels: usize,
    samples: usize,
) -> Vec<FramePlane> {
    let mut slots: Vec<Option<FramePlane>> = (0..channels).map(|_| None).collect();
    let mut unmatched = Vec::new();
    for (source, plane) in sources.iter().zip(planes) {
        match channel_map.iter().position(|entry| entry == source) {
            Some(index) if index < channels && slots[index].is_none() => slots[index] = Some(plane),
            _ => unmatched.push(plane),
        }
    }
    let mut unmatched = unmatched.into_iter();
    slots
        .into_iter()
        .map(|slot| {
            slot.or_else(|| unmatched.next())
                .unwrap_or_else(|| plane_from_samples(&vec![0.0; samples]))
        })
        .collect()
}

/// Standard `(type, id, position)` tags for an ADTS/AudioSpecificConfig
/// channel configuration (`ff_aac_channel_layout_map` rows 1-7).
fn default_layout_map(chan_config: u8) -> Option<&'static [(u8, u8, u8)]> {
    match chan_config {
        1 => Some(&[(TYPE_SCE, 0, AAC_CHANNEL_FRONT)]),
        2 => Some(&[(TYPE_CPE, 0, AAC_CHANNEL_FRONT)]),
        3 => Some(&[
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
        ]),
        4 => Some(&[
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_SCE, 1, AAC_CHANNEL_BACK),
        ]),
        5 => Some(&[
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 1, AAC_CHANNEL_BACK),
        ]),
        6 => Some(&[
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 1, AAC_CHANNEL_BACK),
            (TYPE_LFE, 0, AAC_CHANNEL_LFE),
        ]),
        7 => Some(&[
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 1, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 2, AAC_CHANNEL_BACK),
            (TYPE_LFE, 0, AAC_CHANNEL_LFE),
        ]),
        _ => None,
    }
}

/// `decode_pce` (table 4.2). Fills `layout` with `(type, id, position)` tags
/// and returns the number of tags.
fn decode_pce(
    br: &mut BitReader<'_>,
    layout: &mut Vec<(u8, u8, u8)>,
    byte_align_ref: usize,
) -> Result<usize> {
    layout.clear();
    br.skip_bits(2); // object_type
    let _sampling_index = br.get_bits(4);
    let num_front = br.get_bits(4) as usize;
    let num_side = br.get_bits(4) as usize;
    let num_back = br.get_bits(4) as usize;
    let num_lfe = br.get_bits(2) as usize;
    let num_assoc_data = br.get_bits(3) as usize;
    let num_cc = br.get_bits(4) as usize;

    if br.get_bit() {
        br.skip_bits(4); // mono_mixdown_tag
    }
    if br.get_bit() {
        br.skip_bits(4); // stereo_mixdown_tag
    }
    if br.get_bit() {
        br.skip_bits(3); // mixdown_coeff_index and pseudo_surround
    }

    if br.bits_left()
        < (5 * (num_front + num_side + num_back + num_cc) + 4 * (num_lfe + num_assoc_data + num_cc))
            as isize
    {
        return Err(Error::InvalidData);
    }

    let read_map = |br: &mut BitReader<'_>,
                    layout: &mut Vec<(u8, u8, u8)>,
                    n: usize,
                    pos: u8,
                    force_ty: Option<u8>| {
        for _ in 0..n {
            let ty = match pos {
                AAC_CHANNEL_LFE => TYPE_LFE,
                AAC_CHANNEL_CC => {
                    br.skip_bits(1);
                    TYPE_CCE
                }
                _ => match force_ty {
                    Some(ty) => ty,
                    None if br.get_bit() => TYPE_CPE,
                    None => TYPE_SCE,
                },
            };
            let id = br.get_bits(4) as u8;
            layout.push((ty, id, pos));
        }
    };

    read_map(br, layout, num_front, AAC_CHANNEL_FRONT, None);
    read_map(br, layout, num_side, AAC_CHANNEL_SIDE, None);
    read_map(br, layout, num_back, AAC_CHANNEL_BACK, None);
    read_map(br, layout, num_lfe, AAC_CHANNEL_LFE, Some(TYPE_LFE));
    br.skip_bits(4 * num_assoc_data);
    read_map(br, layout, num_cc, AAC_CHANNEL_CC, Some(TYPE_CCE));

    // relative_align_get_bits()
    let n = byte_align_ref.wrapping_sub(br.bits_count()) & 7;
    if n != 0 {
        br.skip_bits(n);
    }

    let comment_len = br.get_bits(8) as usize * 8;
    if br.bits_left() < comment_len as isize {
        return Err(Error::InvalidData);
    }
    br.skip_bits(comment_len);
    Ok(layout.len())
}

/// Walk a CCE's target list with the C decoder's gain index bookkeeping
/// (`apply_channel_coupling`), calling `f(target channel, gain list)` for
/// every coupling that applies to element (`ty`, `id`).
fn for_each_coupling(cce: &CouplingChannel, ty: u8, id: usize, mut f: impl FnMut(usize, usize)) {
    let mut index = 0usize;
    for c in 0..=cce.num_coupled {
        if cce.type_[c] == ty && cce.id_select[c] == id {
            if cce.ch_select[c] != 1 {
                f(0, index);
                if cce.ch_select[c] != 0 {
                    index += 1;
                }
            }
            if cce.ch_select[c] != 2 {
                f(1, index);
                index += 1;
            }
        } else {
            index += 1 + usize::from(cce.ch_select[c] == 3);
        }
    }
}

/// Apply dependent channel coupling (before the IMDCT) from every CCE
/// coupling at `point` to the target element (`apply_channel_coupling` with
/// `apply_dependent_coupling`).
fn apply_channel_coupling(
    cces: &[Option<Box<CouplingChannel>>],
    target: &mut [SingleChannel],
    ty: u8,
    id: usize,
    point: u8,
) {
    for cce in cces.iter().flatten() {
        if cce.coupling_point != point {
            continue;
        }
        for_each_coupling(cce, ty, id, |ch, index| {
            if let Some(target) = target.get_mut(ch) {
                apply_dependent_coupling(target, cce, index);
            }
        });
    }
}

/// Add one gain list's bands of the CCE spectrum to a target channel
/// (`apply_dependent_coupling`).
fn apply_dependent_coupling(target: &mut SingleChannel, cce: &CouplingChannel, index: usize) {
    let ics = &cce.ch.ics;
    let offsets = ics.swb_offset;
    let mut idx = 0usize;
    let mut base = 0usize;
    for g in 0..ics.num_window_groups {
        for i in 0..ics.max_sfb {
            if cce.ch.band_type[idx] != ZERO_BT {
                let gain = cce.gain[index][idx];
                let off = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                for group in 0..ics.group_len[g] {
                    let start = base + group * 128;
                    for k in off..end {
                        target.coeffs[start + k] += gain * cce.ch.coeffs[start + k];
                    }
                }
            }
            idx += 1;
        }
        base += ics.group_len[g] * 128;
    }
}

/// Apply independent channel coupling (after the IMDCT) from every CCE
/// coupling at AFTER_IMDCT to the target element's output channels
/// (`apply_channel_coupling` with `apply_independent_coupling`).
fn apply_independent_channel_coupling(
    cces: &[Option<Box<CouplingChannel>>],
    target: &mut [&mut [f32]],
    ty: u8,
    id: usize,
) {
    for cce in cces.iter().flatten() {
        if cce.coupling_point != COUPLING_AFTER_IMDCT {
            continue;
        }
        for_each_coupling(cce, ty, id, |ch, index| {
            if let Some(target) = target.get_mut(ch) {
                let gain = cce.gain[index][0];
                for (d, s) in target.iter_mut().zip(cce.output.iter()) {
                    *d += gain * s;
                }
            }
        });
    }
}

/// `apply_mid_side_stereo` from `aacdec_dsp_template.c`.
fn apply_mid_side_stereo(cpe: &mut ChannelPair) {
    let ics = cpe.ch[0].ics.clone();
    let offsets = ics.swb_offset;
    let mut base = 0usize;
    for g in 0..ics.num_window_groups {
        for sfb in 0..cpe.max_sfb_ste {
            let idx = g * cpe.max_sfb_ste + sfb;
            if cpe.ms_mask[idx]
                && cpe.ch[0].band_type[idx] < NOISE_BT
                && cpe.ch[1].band_type[idx] < NOISE_BT
            {
                let off = offsets[sfb] as usize;
                let len = offsets[sfb + 1] as usize - off;
                for group in 0..ics.group_len[g] {
                    let start = base + group * 128 + off;
                    for i in 0..len {
                        let a = cpe.ch[0].coeffs[start + i];
                        let b = cpe.ch[1].coeffs[start + i];
                        cpe.ch[0].coeffs[start + i] = a + b;
                        cpe.ch[1].coeffs[start + i] = a - b;
                    }
                }
            }
        }
        base += ics.group_len[g] * 128;
    }
}

/// `apply_intensity_stereo` from `aacdec_dsp_template.c`.
fn apply_intensity_stereo(cpe: &mut ChannelPair, ms_present: usize) {
    let ics = cpe.ch[1].ics.clone();
    let offsets = ics.swb_offset;
    let mut base = 0usize;
    for g in 0..ics.num_window_groups {
        for sfb in 0..ics.max_sfb {
            let idx = g * ics.max_sfb + sfb;
            let bt = cpe.ch[1].band_type[idx];
            if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                let mut c = -1 + 2 * (bt as i32 - 14);
                if ms_present != 0 {
                    c *= 1 - 2 * i32::from(cpe.ms_mask[idx]);
                }
                let scale = c as f32 * cpe.ch[1].sf[idx];
                let off = offsets[sfb] as usize;
                let len = offsets[sfb + 1] as usize - off;
                for group in 0..ics.group_len[g] {
                    let start = base + group * 128 + off;
                    for i in 0..len {
                        cpe.ch[1].coeffs[start + i] = cpe.ch[0].coeffs[start + i] * scale;
                    }
                }
            }
        }
        base += ics.group_len[g] * 128;
    }
}

/// Decoder factory (native implementation, priority 100).
struct AacNativeDecoderFactory;

impl DecoderFactory for AacNativeDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Aac,
            name: "aac",
            long_name: "AAC (Advanced Audio Coding)",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(AacDecoder::from_params(&params)?))
    }
}

inventory::submit!(&AacNativeDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::media_type::MediaType;

    #[test]
    fn asc_lc_44100_stereo() {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x12, 0x10];
        let dec = AacDecoder::from_params(&params).unwrap();
        assert_eq!(dec.object_type, 2);
        assert_eq!(dec.sample_rate, 44100);
        assert_eq!(dec.sampling_index, 4);
        assert_eq!(dec.chan_config, 2);
        assert_eq!(dec.layout.nb_channels, 2);
    }

    #[test]
    fn asc_lc_22050_mono() {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x13, 0x88];
        let dec = AacDecoder::from_params(&params).unwrap();
        assert_eq!(dec.sample_rate, 22050);
        assert_eq!(dec.sampling_index, 7);
        assert_eq!(dec.chan_config, 1);
        assert_eq!(dec.layout.nb_channels, 1);
    }

    #[test]
    fn sample_rate_index_matches_ffmpeg_thresholds() {
        assert_eq!(sample_rate_index(96000), 0);
        assert_eq!(sample_rate_index(44100), 4);
        assert_eq!(sample_rate_index(22050), 7);
        assert_eq!(sample_rate_index(8000), 11);
    }

    #[test]
    fn factory_is_registered() {
        assert!(oxmpeg_codec::registry::find_decoder(CodecId::Aac).is_some());
    }

    fn fltp_frame(nb_samples: usize) -> Frame {
        let mut frame = Frame::new_audio(
            nb_samples as u32,
            SampleFormat::Fltp,
            48000,
            ChannelLayout::mono(),
        );
        if let FrameData::Audio(audio) = &mut frame.data {
            audio
                .planes
                .push(plane_from_samples(&vec![0.5; nb_samples]));
        }
        frame
    }

    #[test]
    fn coupling_index_walk_matches_c() {
        // Two targets: CPE 0 with one gain list per channel, SCE 2 with a
        // single shared list.
        let mut cce = CouplingChannel {
            num_coupled: 1,
            ..CouplingChannel::default()
        };
        cce.type_[0] = TYPE_CPE;
        cce.id_select[0] = 0;
        cce.ch_select[0] = 3;
        cce.type_[1] = TYPE_SCE;
        cce.id_select[1] = 2;
        cce.ch_select[1] = 2;

        let mut got = Vec::new();
        for_each_coupling(&cce, TYPE_CPE, 0, |ch, idx| got.push((ch, idx)));
        assert_eq!(got, vec![(0, 0), (1, 1)]);

        got.clear();
        for_each_coupling(&cce, TYPE_SCE, 2, |ch, idx| got.push((ch, idx)));
        // The CPE before it consumed gain lists 0 and 1.
        assert_eq!(got, vec![(0, 2)]);

        // ch_select 0 makes both channels share one list.
        cce.ch_select[0] = 0;
        got.clear();
        for_each_coupling(&cce, TYPE_CPE, 0, |ch, idx| got.push((ch, idx)));
        assert_eq!(got, vec![(0, 0), (1, 0)]);
    }

    #[test]
    fn packet_trim_drops_priming_and_padding() {
        let mut queue = VecDeque::new();
        for _ in 0..3 {
            queue.push_back(fltp_frame(1024));
        }
        apply_packet_trim(&mut queue, 0, 1024, 128);

        // The whole priming frame is dropped, the last frame loses 128.
        assert_eq!(queue.len(), 2);
        assert_eq!(queue[0].audio().unwrap().nb_samples, 1024);
        assert_eq!(queue[1].audio().unwrap().nb_samples, 896);
        assert_eq!(
            queue[1].audio().unwrap().planes[0].buffer.data().len(),
            896 * 4
        );
    }

    #[test]
    fn adts_config_6_maps_5_1_in_native_order() {
        let mut dec = AacDecoder::new();
        dec.setup_channel_config(6).unwrap();
        assert_eq!(dec.layout.nb_channels, 6);
        assert_eq!(
            dec.layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::BackLeft,
                Channel::BackRight,
            ]
        );
        // Element channels in the order the decoder outputs them.
        assert_eq!(
            dec.channel_map,
            vec![
                (TYPE_CPE, 0, 0),
                (TYPE_CPE, 0, 1),
                (TYPE_SCE, 0, 0),
                (TYPE_LFE, 0, 0),
                (TYPE_CPE, 1, 0),
                (TYPE_CPE, 1, 1),
            ]
        );
    }

    #[test]
    fn packet_trim_spans_frames() {
        let mut queue = VecDeque::new();
        queue.push_back(fltp_frame(1024));
        queue.push_back(fltp_frame(1024));
        apply_packet_trim(&mut queue, 0, 1500, 0);
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].audio().unwrap().nb_samples, 548);
    }

    #[test]
    fn packet_trim_only_touches_new_frames() {
        let mut queue = VecDeque::new();
        queue.push_back(fltp_frame(1024));
        queue.push_back(fltp_frame(1024));
        apply_packet_trim(&mut queue, 1, 100, 0);
        assert_eq!(queue[0].audio().unwrap().nb_samples, 1024);
        assert_eq!(queue[1].audio().unwrap().nb_samples, 924);
    }

    #[test]
    fn libfaac_fill_string_matches_sscanf() {
        assert_eq!(libfaac_version(b"libfaac 1.28"), Some((1, 28)));
        assert_eq!(libfaac_version(b"libfaac 1.0\0garbage"), Some((1, 0)));
        assert_eq!(libfaac_version(b"libfaac1.2"), Some((1, 2)));
        assert_eq!(libfaac_version(b"libfaac  -3.+4"), Some((-3, 4)));
        assert_eq!(libfaac_version(b"libfaac"), None);
        assert_eq!(libfaac_version(b"libfaac x.y"), None);
        assert_eq!(libfaac_version(b"Lavf61.7.100"), None);
    }

    fn pack_bits(bits: &str) -> Vec<u8> {
        bits.as_bytes()
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |byte, (i, &c)| byte | ((c - b'0') << (7 - i)))
            })
            .collect()
    }

    #[test]
    fn decode_fill_marks_libfaac_priming() {
        let text = b"libfaac 1.28\0";
        let mut bits = String::from("0000000000000"); // extension type field
        for byte in text {
            bits.push_str(&format!("{byte:08b}"));
        }
        while bits.len() % 8 != 0 {
            bits.push('0');
        }
        let data = pack_bits(&bits);

        let mut dec = AacDecoder::new();
        let mut br = BitReader::new(&data);
        dec.decode_fill(&mut br, data.len());
        assert_eq!(dec.libfaac_skip, 1024);

        // A non-libfaac fill leaves the priming untouched.
        let mut dec = AacDecoder::new();
        let mut bits = String::from("0000000000000");
        for byte in b"Lavf61.7.100\0" {
            bits.push_str(&format!("{byte:08b}"));
        }
        while bits.len() % 8 != 0 {
            bits.push('0');
        }
        let data = pack_bits(&bits);
        let mut br = BitReader::new(&data);
        dec.decode_fill(&mut br, data.len());
        assert_eq!(dec.libfaac_skip, 0);
    }

    #[test]
    fn libfaac_priming_drops_one_frame() {
        let mut dec = AacDecoder::new();
        dec.output_queue.push_back(fltp_frame(1024));
        dec.output_queue.push_back(fltp_frame(1024));
        dec.libfaac_skip = 1024;
        dec.apply_libfaac_priming(0);
        assert_eq!(dec.output_queue.len(), 1);
        assert_eq!(dec.output_queue[0].audio().unwrap().nb_samples, 1024);
        assert_eq!(dec.libfaac_skip, 0);
    }

    #[test]
    fn libfaac_priming_spans_and_keeps_earlier_frames() {
        let mut dec = AacDecoder::new();
        dec.output_queue.push_back(fltp_frame(1024));
        dec.output_queue.push_back(fltp_frame(1024));
        dec.output_queue.push_back(fltp_frame(1024));
        dec.libfaac_skip = 1500;
        dec.apply_libfaac_priming(1);
        // The first frame is untouched; 1500 samples span the next two.
        assert_eq!(dec.output_queue.len(), 2);
        assert_eq!(dec.output_queue[0].audio().unwrap().nb_samples, 1024);
        assert_eq!(dec.output_queue[1].audio().unwrap().nb_samples, 548);
        assert_eq!(dec.libfaac_skip, 0);
    }

    #[test]
    fn pce_5_1_side_maps_the_side_pair() {
        let mut dec = AacDecoder::new();
        dec.pce_layout = vec![
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 1, AAC_CHANNEL_SIDE),
            (TYPE_LFE, 0, AAC_CHANNEL_LFE),
        ];
        dec.apply_pce_layout(4).unwrap();
        assert_eq!(
            dec.layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ]
        );
        assert_eq!(dec.channel_map[4], (TYPE_CPE, 1, 0));
        assert_eq!(dec.channel_map[5], (TYPE_CPE, 1, 1));
    }

    #[test]
    fn asc_pce_configures_5_1_side() {
        // AAC-LC 44100 configuration 0 with a PCE in the GASpecificConfig:
        // front SCE0, front CPE0, side CPE1, LFE0.
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x12, 0x00, 0x05, 0x08, 0x41, 0x00, 0x01, 0x08, 0x80, 0x00];
        let dec = AacDecoder::from_params(&params).unwrap();
        assert_eq!(dec.chan_config, 0);
        assert_eq!(
            dec.layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ]
        );
        assert_eq!(dec.channel_map[0], (TYPE_CPE, 0, 0));
        assert_eq!(dec.channel_map[2], (TYPE_SCE, 0, 0));
        assert_eq!(dec.channel_map[4], (TYPE_CPE, 1, 0));
    }

    #[test]
    fn asc_config_zero_without_pce_is_rejected() {
        // Configuration 0 must carry a PCE in the config: decode_pce runs
        // off the end of a bare two-byte ASC.
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x12, 0x00];
        assert_eq!(
            AacDecoder::from_params(&params).err(),
            Some(Error::InvalidData)
        );
    }

    #[test]
    fn standard_config_resolves_elements_by_type_order() {
        let mut dec = AacDecoder::new();
        dec.setup_channel_config(6).unwrap();
        assert!(dec.remap_tags);
        assert_eq!(dec.elem_counts, [1, 2, 0, 1]); // SCE[3], CPE[2], CPE[4], LFE[0] map to center, front pair, back pair
        // and LFE by stream order, like ff_aac_get_che.
        let mut seen = [0u8; 4];
        assert_eq!(dec.element_id(TYPE_SCE, 3, &mut seen).unwrap(), 0);
        assert_eq!(dec.element_id(TYPE_CPE, 2, &mut seen).unwrap(), 0);
        assert_eq!(dec.element_id(TYPE_CPE, 4, &mut seen).unwrap(), 1);
        assert_eq!(dec.element_id(TYPE_LFE, 0, &mut seen).unwrap(), 0);
        // More elements of one type than the configuration defines.
        assert_eq!(
            dec.element_id(TYPE_CPE, 5, &mut seen).err(),
            Some(Error::InvalidData)
        );

        // PCE layouts keep exact tags instead.
        dec.apply_pce_layout(0).unwrap_err();
        dec.pce_layout = vec![
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 4, AAC_CHANNEL_FRONT),
        ];
        dec.apply_pce_layout(2).unwrap();
        assert!(!dec.remap_tags);
        let mut seen = [0u8; 4];
        assert_eq!(dec.element_id(TYPE_CPE, 4, &mut seen).unwrap(), 4);
    }

    #[test]
    fn pce_dual_mono_keeps_declared_channel_order() {
        let mut dec = AacDecoder::new();
        dec.pce_layout = vec![
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_SCE, 15, AAC_CHANNEL_FRONT),
        ];
        dec.apply_pce_layout(2).unwrap();

        assert_eq!(dec.channel_map, vec![(TYPE_SCE, 0, 0), (TYPE_SCE, 15, 0)]);
        assert_eq!(
            dec.layout.channels,
            vec![Channel::FrontLeft, Channel::FrontRight]
        );
    }

    #[test]
    fn pce_dual_mono_output_order_does_not_follow_encounter_order() {
        let mut dec = AacDecoder::new();
        dec.sample_rate = 44100;
        dec.sampling_index = 4;
        dec.object_type = 2;
        dec.pce_layout = vec![
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_SCE, 15, AAC_CHANNEL_FRONT),
        ];
        dec.apply_pce_layout(2).unwrap();

        for (id, value) in [(0, 1.0), (15, -1.0)] {
            let mut sce = SingleChannel::default();
            sce.saved[..512].fill(value);
            dec.sce[id] = Some(Box::new(sce));
        }

        // Two zero-spectrum SCEs, with tag 15 before tag 0. The END element
        // follows the second SCE.
        let data = [0x1e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x38];
        let packet = Packet::from_slice(&data);
        dec.decode_ga(&mut BitReader::new(&data), &packet).unwrap();

        let frame = dec.output_queue.pop_front().unwrap();
        let audio = frame.audio().unwrap();
        assert_eq!(audio.planes.len(), 2);
        let sample = |plane: &FramePlane| {
            let start = plane.offset + 100 * 4;
            let bytes = &plane.buffer.data()[start..start + 4];
            f32::from_ne_bytes(bytes.try_into().unwrap())
        };
        assert!(sample(&audio.planes[0]) > 0.0);
        assert!(sample(&audio.planes[1]) < 0.0);
    }

    #[test]
    fn missing_configured_channel_is_silent() {
        // A stereo configuration carrying a single SCE: FFmpeg's
        // `ff_aac_get_che` reconfigures to dual mono, so the second channel
        // is configured but absent and stays silent.
        let left = plane_from_samples(&[1.0, 2.0, 3.0, 4.0]);
        let planes = pad_missing_channels(
            vec![left],
            &[(TYPE_SCE, 0, 0)],
            &[(TYPE_CPE, 0, 0), (TYPE_CPE, 0, 1)],
            2,
            4,
        );

        assert_eq!(planes.len(), 2);
        let samples = |plane: &FramePlane| -> Vec<f32> {
            plane.buffer.data()[plane.offset..plane.offset + 16]
                .chunks_exact(4)
                .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
                .collect()
        };
        assert_eq!(samples(&planes[0]), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(samples(&planes[1]), vec![0.0; 4]);
    }

    #[test]
    fn dual_mono_planes_fill_stereo_channels_in_order() {
        // The layout map names a CPE pair, but a dual-mono block carries two
        // SCEs; the unmatched planes keep their encounter order.
        let first = plane_from_samples(&[1.0; 4]);
        let second = plane_from_samples(&[2.0; 4]);
        let planes = pad_missing_channels(
            vec![first, second],
            &[(TYPE_SCE, 0, 0), (TYPE_SCE, 1, 0)],
            &[(TYPE_CPE, 0, 0), (TYPE_CPE, 0, 1)],
            2,
            4,
        );

        assert_eq!(planes.len(), 2);
        let first_sample = |plane: &FramePlane| {
            let bytes = &plane.buffer.data()[plane.offset..plane.offset + 4];
            f32::from_ne_bytes(bytes.try_into().unwrap())
        };
        assert_eq!(first_sample(&planes[0]), 1.0);
        assert_eq!(first_sample(&planes[1]), 2.0);
    }

    #[test]
    fn pce_two_front_pairs_follow_ffmpeg_sorted_map() {
        let mut dec = AacDecoder::new();
        dec.pce_layout = vec![
            (TYPE_SCE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 2, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 1, AAC_CHANNEL_BACK),
            (TYPE_LFE, 0, AAC_CHANNEL_LFE),
        ];
        dec.apply_pce_layout(5).unwrap();

        assert_eq!(
            dec.layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::BackLeft,
                Channel::BackRight,
                Channel::TopFrontLeft,
                Channel::TopFrontRight,
            ]
        );
        assert_eq!(dec.channel_map[0], (TYPE_CPE, 0, 0));
        assert_eq!(dec.channel_map[1], (TYPE_CPE, 0, 1));
        assert_eq!(dec.channel_map[2], (TYPE_SCE, 0, 0));
        assert_eq!(dec.channel_map[4], (TYPE_CPE, 1, 0));
        assert_eq!(dec.channel_map[6], (TYPE_CPE, 2, 0));
        assert_eq!(dec.channel_map[7], (TYPE_CPE, 2, 1));
    }

    #[test]
    fn mono_stereo_keep_permissive_element_types() {
        // 12 10: stereo configuration; a dual-mono block (SCE[0], SCE[1])
        // is still accepted.
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x12, 0x10];
        let dec = AacDecoder::from_params(&params).unwrap();
        assert!(!dec.remap_tags);
        let mut seen = [0u8; 4];
        assert_eq!(dec.element_id(TYPE_SCE, 0, &mut seen).unwrap(), 0);
        assert_eq!(dec.element_id(TYPE_SCE, 1, &mut seen).unwrap(), 1);

        // 12 08: mono configuration; a CPE is still accepted.
        params.extradata = vec![0x12, 0x08];
        let dec = AacDecoder::from_params(&params).unwrap();
        assert!(!dec.remap_tags);
        let mut seen = [0u8; 4];
        assert_eq!(dec.element_id(TYPE_CPE, 0, &mut seen).unwrap(), 0);
    }

    #[test]
    fn two_front_pairs_map_inner_pair_first() {
        let mut dec = AacDecoder::new();
        dec.setup_channel_config(7).unwrap();
        let channel = |c: Channel| {
            let i = dec.layout.channels.iter().position(|&x| x == c).unwrap();
            dec.channel_map[i]
        };
        // Strict FFmpeg order: first front CPE is FLC/FRC, second FL/FR.
        assert_eq!(channel(Channel::FrontLeftOfCenter), (TYPE_CPE, 0, 0));
        assert_eq!(channel(Channel::FrontRightOfCenter), (TYPE_CPE, 0, 1));
        assert_eq!(channel(Channel::FrontLeft), (TYPE_CPE, 1, 0));
        assert_eq!(channel(Channel::FrontRight), (TYPE_CPE, 1, 1));

        // A single front pair is still plain stereo.
        dec.setup_channel_config(6).unwrap();
        assert_eq!(dec.layout.channels[0], Channel::FrontLeft);
        assert_eq!(dec.channel_map[0], (TYPE_CPE, 0, 0));
    }

    #[test]
    fn flush_keeps_pns_random_state_like_ffmpeg() {
        // FFmpeg's flush() clears the overlap buffers and SBR/USAC state but
        // keeps ac->random_state (libavcodec/aac/aacdec.c), so the PNS noise
        // sequence continues after a seek instead of restarting at the seed.
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.extradata = vec![0x12, 0x10];
        let mut dec = AacDecoder::from_params(&params).unwrap();
        dec.random_state = 0x1234_5678;
        dec.flush();
        assert_eq!(dec.random_state, 0x1234_5678);
    }
}
