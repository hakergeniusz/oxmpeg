//! Channel-layout to AAC element mapping and Program Config Element
//! writing.
//!
//! Ported from FFmpeg `libavcodec/aacenc.c` (`aac_pce_configs`,
//! `put_pce`), `aacenctab.h` (`aac_normal_chan_layouts`,
//! `aac_chan_configs`, `aac_chan_maps`) and `libavcodec/aac.h`
//! (`AAC_CHANNEL_*`, element types), all LGPL-2.1-or-later.

use oxmpeg_core::channel_layout::{Channel, ChannelLayout};

use crate::bitwriter::BitWriter;

/// Element type: single channel element.
pub const TYPE_SCE: u8 = 0;
/// Element type: channel pair element.
pub const TYPE_CPE: u8 = 1;
/// Element type: low frequency effects element.
pub const TYPE_LFE: u8 = 3;
/// Element type: program config element.
pub const TYPE_PCE: u8 = 5;

/// PCE channel position: front.
pub const AAC_CHANNEL_FRONT: u8 = 1;
/// PCE channel position: side.
pub const AAC_CHANNEL_SIDE: u8 = 2;
/// PCE channel position: back.
pub const AAC_CHANNEL_BACK: u8 = 3;
/// PCE channel position: LFE.
pub const AAC_CHANNEL_LFE: u8 = 4;

/// Maximum channels the encoder accepts (8, like FFmpeg's ADTS limit).
pub const MAX_CHANNELS: usize = 8;

/// MPEG-4 sampling frequency table (`ff_mpeg4audio_sample_rates`).
pub const MPEG4_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Sampling frequency index of `rate`, if it is an MPEG-4 table rate.
pub fn sample_rate_index(rate: u32) -> Option<u8> {
    MPEG4_SAMPLE_RATES
        .iter()
        .position(|&r| r == rate)
        .map(|p| p as u8)
}

/// One channel element of a layout: its type, instance tag, PCE position and
/// the input channels it codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementDef {
    /// Element type (`TYPE_SCE`, `TYPE_CPE` or `TYPE_LFE`).
    pub tag: u8,
    /// Element instance tag, per type (`chan_el_counter[tag]++`).
    pub instance: u8,
    /// PCE channel position group.
    pub position: u8,
    /// Input channel index of each coded channel.
    pub input: [usize; 2],
    /// Number of coded channels (1 for SCE/LFE, 2 for CPE).
    pub nch: u8,
    /// PCE pairing bit: `true` for a CPE, `false` for an SCE.
    pub pairing: bool,
}

/// A channel layout resolved to its AAC element layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutDef {
    /// Elements in bitstream order (the PCE `config_map` order).
    pub elements: Vec<ElementDef>,
    /// Standard ADTS/AudioSpecificConfig channel configuration index,
    /// or 0 when a PCE is needed.
    pub chan_config: u8,
    /// Number of PCE elements per group: front, side, back, LFE.
    pub pce_counts: [u8; 4],
}

impl LayoutDef {
    /// Whether the raw_data_block must carry a PCE.
    pub fn needs_pce(&self) -> bool {
        self.chan_config == 0
    }
}

/// Default layout for a bare channel count (`av_channel_layout_default`
/// restricted to the layouts the encoder supports).
pub fn default_layout(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        n => ChannelLayout::unspec(n),
    }
}

/// Standard (non-PCE) configurations: `aac_chan_configs` rows 1-7 with the
/// channel vectors of `aac_normal_chan_layouts`.
///
/// Each row is `(chan_config, channels, elements)` where an element is
/// `(tag, input_channel_0, input_channel_1, position)`.
type StdRow = (u8, &'static [Channel], &'static [(u8, usize, usize, u8)]);

const STANDARD: &[StdRow] = &[
    (
        1,
        &[Channel::FrontCenter],
        &[(TYPE_SCE, 0, 0, AAC_CHANNEL_FRONT)],
    ),
    (
        2,
        &[Channel::FrontLeft, Channel::FrontRight],
        &[(TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT)],
    ),
    (
        3,
        &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
        ],
        &[
            (TYPE_SCE, 2, 2, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT),
        ],
    ),
    (
        4,
        &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::BackCenter,
        ],
        &[
            (TYPE_SCE, 2, 2, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT),
            (TYPE_SCE, 3, 3, AAC_CHANNEL_BACK),
        ],
    ),
    (
        5,
        &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::BackLeft,
            Channel::BackRight,
        ],
        &[
            (TYPE_SCE, 2, 2, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 3, 4, AAC_CHANNEL_BACK),
        ],
    ),
    (
        6,
        &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::BackLeft,
            Channel::BackRight,
        ],
        &[
            (TYPE_SCE, 2, 2, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 4, 5, AAC_CHANNEL_BACK),
            (TYPE_LFE, 3, 3, AAC_CHANNEL_LFE),
        ],
    ),
    (
        7,
        &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::BackLeft,
            Channel::BackRight,
            Channel::FrontLeftOfCenter,
            Channel::FrontRightOfCenter,
        ],
        &[
            (TYPE_SCE, 2, 2, AAC_CHANNEL_FRONT),
            // The inner front pair is coded first (`aac_chan_maps` row 7):
            // strict decoders assign the first front CPE to FLC/FRC.
            (TYPE_CPE, 6, 7, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 0, 1, AAC_CHANNEL_FRONT),
            (TYPE_CPE, 4, 5, AAC_CHANNEL_BACK),
            (TYPE_LFE, 3, 3, AAC_CHANNEL_LFE),
        ],
    ),
];

/// Resolve a channel layout to its AAC element layout.
///
/// Layouts matching one of the standard ADTS configurations use it directly;
/// every other layout the encoder understands gets a PCE.
pub fn layout_def(layout: &ChannelLayout) -> Option<LayoutDef> {
    let layout = if layout.channels.is_empty() {
        default_layout(layout.nb_channels)
    } else {
        layout.clone()
    };
    if layout.channels.len() > MAX_CHANNELS {
        return None;
    }
    for (chan_config, channels, elements) in STANDARD {
        if layout.channels.as_slice() == *channels {
            let mut counters = [0u8; 4];
            let mut defs = Vec::with_capacity(elements.len());
            let mut pce_counts = [0u8; 4];
            for &(tag, c0, c1, position) in *elements {
                let instance = counters[tag as usize];
                counters[tag as usize] += 1;
                pce_counts[pce_group(position)] += 1;
                defs.push(ElementDef {
                    tag,
                    instance,
                    position,
                    input: [c0, c1],
                    nch: if tag == TYPE_CPE { 2 } else { 1 },
                    pairing: tag == TYPE_CPE,
                });
            }
            return Some(LayoutDef {
                elements: defs,
                chan_config: *chan_config,
                pce_counts,
            });
        }
    }
    layout_def_pce(&layout)
}

/// PCE group index (front, side, back, LFE) of a channel position.
fn pce_group(position: u8) -> usize {
    match position {
        AAC_CHANNEL_FRONT => 0,
        AAC_CHANNEL_SIDE => 1,
        AAC_CHANNEL_BACK => 2,
        _ => 3,
    }
}

/// Build a PCE element layout for a non-standard channel layout.
fn layout_def_pce(layout: &ChannelLayout) -> Option<LayoutDef> {
    if layout.channels.is_empty() {
        // An unspecified layout cannot be grouped into elements.
        return None;
    }
    let mut elements: Vec<ElementDef> = Vec::new();
    let mut counters = [0u8; 4];
    let mut pce_counts = [0u8; 4];

    let mut push = |tag: u8, position: u8, input: [usize; 2]| {
        let instance = counters[tag as usize];
        counters[tag as usize] += 1;
        pce_counts[pce_group(position)] += 1;
        elements.push(ElementDef {
            tag,
            instance,
            position,
            input,
            nch: if tag == TYPE_CPE { 2 } else { 1 },
            pairing: tag == TYPE_CPE,
        });
    };

    let index = |ch: Channel| layout.channels.iter().position(|&c| c == ch);

    // Front group: center first, then pairs. With both front pairs present
    // the inner pair (FLC/FRC) comes first, matching the decoder's strict
    // assignment order.
    if let Some(i) = index(Channel::FrontCenter) {
        push(TYPE_SCE, AAC_CHANNEL_FRONT, [i, i]);
    }
    let mut front_pairs = [
        (Channel::FrontLeft, Channel::FrontRight),
        (Channel::FrontLeftOfCenter, Channel::FrontRightOfCenter),
    ];
    if front_pairs
        .iter()
        .all(|&(l, r)| index(l).is_some() && index(r).is_some())
    {
        front_pairs.reverse();
    }
    for (l, r) in front_pairs {
        if let (Some(a), Some(b)) = (index(l), index(r)) {
            push(TYPE_CPE, AAC_CHANNEL_FRONT, [a, b]);
        }
    }
    // Side group.
    if let (Some(a), Some(b)) = (index(Channel::SideLeft), index(Channel::SideRight)) {
        push(TYPE_CPE, AAC_CHANNEL_SIDE, [a, b]);
    }
    // Back group: pairs first, then the back center, like the reference PCEs.
    if let (Some(a), Some(b)) = (index(Channel::BackLeft), index(Channel::BackRight)) {
        push(TYPE_CPE, AAC_CHANNEL_BACK, [a, b]);
    }
    if let Some(i) = index(Channel::BackCenter) {
        push(TYPE_SCE, AAC_CHANNEL_BACK, [i, i]);
    }
    // LFE group.
    for ch in [Channel::LowFrequency, Channel::LowFrequency2] {
        if let Some(i) = index(ch) {
            push(TYPE_LFE, AAC_CHANNEL_LFE, [i, i]);
        }
    }

    // Every channel must be coded exactly once.
    let mut used = [false; MAX_CHANNELS];
    let mut total = 0usize;
    for el in &elements {
        for ch in 0..el.nch as usize {
            let i = el.input[ch];
            if i >= layout.channels.len() || used[i] {
                return None;
            }
            used[i] = true;
            total += 1;
        }
    }
    if total != layout.channels.len() {
        return None;
    }
    Some(LayoutDef {
        elements,
        chan_config: 0,
        pce_counts,
    })
}

/// Write the body of one Program Config Element (`put_pce`, without the
/// height extension the encoder never needs): element instance tag, object
/// type, sampling index, element counts and tags, alignment and a
/// zero-length comment.
///
/// The PCE is aligned within its own enclosing bitstream, so the caller must
/// have started the writer at the PCE's position (raw audio block or
/// AudioSpecificConfig).
pub fn write_pce_body(bw: &mut BitWriter, def: &LayoutDef, sampling_index: u8) {
    bw.put_bits(4, 0); // element_instance_tag
    bw.put_bits(2, 1); // object_type: AAC-LC
    bw.put_bits(4, sampling_index as u32);
    bw.put_bits(4, def.pce_counts[0] as u32); // front
    bw.put_bits(4, def.pce_counts[1] as u32); // side
    bw.put_bits(4, def.pce_counts[2] as u32); // back
    bw.put_bits(2, def.pce_counts[3] as u32); // LFE
    bw.put_bits(3, 0); // assoc_data
    bw.put_bits(4, 0); // CCs
    bw.put_bits(1, 0); // stereo mixdown
    bw.put_bits(1, 0); // mono mixdown
    bw.put_bits(1, 0); // matrix mixdown
    for group in [AAC_CHANNEL_FRONT, AAC_CHANNEL_SIDE, AAC_CHANNEL_BACK] {
        for el in def.elements.iter().filter(|el| el.position == group) {
            bw.put_bits(1, u32::from(el.pairing));
            bw.put_bits(4, el.instance as u32);
        }
    }
    for el in def
        .elements
        .iter()
        .filter(|el| el.position == AAC_CHANNEL_LFE)
    {
        bw.put_bits(4, el.instance as u32);
    }
    bw.align();
    bw.put_bits(8, 0); // comment length
}

/// Write one in-band Program Config Element: the `TYPE_PCE` element id
/// followed by the PCE body.
pub fn write_pce(bw: &mut BitWriter, def: &LayoutDef, sampling_index: u8) {
    bw.put_bits(3, TYPE_PCE as u32);
    write_pce_body(bw, def, sampling_index);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_and_stereo_use_standard_configs() {
        let mono = layout_def(&ChannelLayout::mono()).unwrap();
        assert_eq!(mono.chan_config, 1);
        assert!(!mono.needs_pce());
        assert_eq!(mono.elements.len(), 1);
        assert_eq!(mono.elements[0].tag, TYPE_SCE);
        assert_eq!(mono.elements[0].input, [0, 0]);

        let stereo = layout_def(&ChannelLayout::stereo()).unwrap();
        assert_eq!(stereo.chan_config, 2);
        assert_eq!(stereo.elements[0].tag, TYPE_CPE);
        assert_eq!(stereo.elements[0].input, [0, 1]);
    }

    #[test]
    fn surround_5_1_uses_config_6_with_reference_element_order() {
        let def = layout_def(&ChannelLayout::surround_5_1()).unwrap();
        assert_eq!(def.chan_config, 6);
        let tags: Vec<(u8, u8, [usize; 2])> = def
            .elements
            .iter()
            .map(|e| (e.tag, e.instance, e.input))
            .collect();
        assert_eq!(
            tags,
            vec![
                (TYPE_SCE, 0, [2, 2]), // FC
                (TYPE_CPE, 0, [0, 1]), // FL, FR
                (TYPE_CPE, 1, [4, 5]), // BL, BR
                (TYPE_LFE, 0, [3, 3]), // LFE
            ]
        );
    }

    #[test]
    fn surround_5_1_side_needs_a_pce() {
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 6,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
        };
        let def = layout_def(&layout).unwrap();
        assert_eq!(def.chan_config, 0);
        assert!(def.needs_pce());
        assert_eq!(def.pce_counts, [2, 1, 0, 1]);
        let tags: Vec<(u8, u8, u8, [usize; 2])> = def
            .elements
            .iter()
            .map(|e| (e.tag, e.instance, e.position, e.input))
            .collect();
        assert_eq!(
            tags,
            vec![
                (TYPE_SCE, 0, AAC_CHANNEL_FRONT, [2, 2]),
                (TYPE_CPE, 0, AAC_CHANNEL_FRONT, [0, 1]),
                (TYPE_CPE, 1, AAC_CHANNEL_SIDE, [4, 5]),
                (TYPE_LFE, 0, AAC_CHANNEL_LFE, [3, 3]),
            ]
        );
    }

    #[test]
    fn surround_5_0_back_pair_uses_channels_3_and_4() {
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 5,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::BackLeft,
                Channel::BackRight,
            ],
        };
        let def = layout_def(&layout).unwrap();
        assert_eq!(def.chan_config, 5);
        assert_eq!(def.elements[2].input, [3, 4]);
    }

    #[test]
    fn config_7_codes_the_inner_front_pair_first() {
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 8,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::BackLeft,
                Channel::BackRight,
                Channel::FrontLeftOfCenter,
                Channel::FrontRightOfCenter,
            ],
        };
        let def = layout_def(&layout).unwrap();
        assert_eq!(def.chan_config, 7);
        let front: Vec<(u8, [usize; 2])> = def
            .elements
            .iter()
            .filter(|e| e.position == AAC_CHANNEL_FRONT)
            .map(|e| (e.tag, e.input))
            .collect();
        // Strict decoders assign the first front CPE to FLC/FRC.
        assert_eq!(
            front,
            vec![(TYPE_SCE, [2, 2]), (TYPE_CPE, [6, 7]), (TYPE_CPE, [0, 1]),]
        );
    }

    #[test]
    fn pce_front_pairs_put_the_inner_pair_first() {
        // 7.0 with both front pairs matches no standard configuration.
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 7,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::FrontLeftOfCenter,
                Channel::FrontRightOfCenter,
                Channel::BackLeft,
                Channel::BackRight,
            ],
        };
        let def = layout_def(&layout).unwrap();
        assert_eq!(def.chan_config, 0);
        let front: Vec<[usize; 2]> = def
            .elements
            .iter()
            .filter(|e| e.position == AAC_CHANNEL_FRONT && e.tag == TYPE_CPE)
            .map(|e| e.input)
            .collect();
        assert_eq!(front, vec![[3, 4], [0, 1]]);
    }

    #[test]
    fn pce_body_in_audio_specific_config_for_5_1_side() {
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 6,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
        };
        let def = layout_def(&layout).unwrap();
        let mut bw = BitWriter::new();
        bw.put_bits(5, 2); // AAC-LC
        bw.put_bits(4, 4); // 44100
        bw.put_bits(4, 0); // configuration 0
        bw.put_bits(1, 0); // frame length
        bw.put_bits(1, 0); // no core coder
        bw.put_bits(1, 0); // no extension
        write_pce_body(&mut bw, &def, 4);
        // The PCE is aligned inside the AudioSpecificConfig, not the raw
        // block, so the padding differs from the in-band PCE.
        assert_eq!(
            bw.finish(),
            vec![0x12, 0x00, 0x05, 0x08, 0x41, 0x00, 0x01, 0x08, 0x80, 0x00]
        );
    }

    #[test]
    fn pce_bytes_for_5_1_side_are_exact() {
        let layout = ChannelLayout {
            order: oxmpeg_core::channel_layout::ChannelOrder::Native,
            nb_channels: 6,
            channels: vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
        };
        let def = layout_def(&layout).unwrap();
        let mut bw = BitWriter::new();
        write_pce(&mut bw, &def, 4);
        // 3+4+2+4+4+4+4+2+3+4+3 = 37 bits of header, then
        // front: 2 * 5, side: 1 * 5 = 15, lfe: 4 -> 56 bits, aligned to
        // 56, then the 8-bit comment length -> 64 bits = 8 bytes.
        //
        // 0000_0101 0 01 0100 0010 0001 0000 00 000 0000 000 0000 0100 1 0000 0000
        //  SCE-tag  |obj|idx|fr=2|sd=1|bk=0 |lf|asd| cc |mix | F: SCE0  CPE0
        // 0000  -> ...
        assert_eq!(
            bw.finish(),
            vec![
                0xa0, // TYPE_PCE(101) | tag 0000 | object_type 0
                0xa1, // object_type 1 | sampling index 0100 | front 0010 | 0
                0x08, // front tail | side 0001 | back 0000 | lfe first bit
                0x20, // lfe 01 | assoc 000 | cc first bits
                0x00, // cc tail | mixdown 000 | front SCE 00000 first bits
                0x21, // front SCE tail | front CPE 10000 | side CPE first bit
                0x10, // side CPE 10001 tail | lfe 0000
                0x00, // comment length 0
            ]
        );
    }
}
