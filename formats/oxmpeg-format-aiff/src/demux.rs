// Native AIFF / AIFF-C demuxer for oxmpeg.
//
// C references:
//   libavformat/aiffdec.c  (aiff_probe, aiff_read_header, get_aiff_header, aiff_read_packet)
//   libavformat/aiff.c     (ff_codec_aiff_tags)
//   libavformat/pcm.c      (ff_pcm_read_seek)
//
// AIFF stores everything big-endian: FORM size, COMM fields and the PCM
// samples. AIFF-C keeps the same chunk layout but adds an FVER chunk and a
// compression fourcc in COMM; 'sowt' is little-endian PCM, 'fl32'/'fl64' are
// IEEE floats, 'alaw'/'ulaw' are companded. Packet framing matches FFmpeg:
// MAX_SIZE (4096) aligned down to whole blocks.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::id3v2;
use oxmpeg_format::io::{BufferedIo, read_tag};
use oxmpeg_format::registry::DemuxerFactory;
use tracing::debug;

use crate::extended::decode_sample_rate;

/// Plain AIFF: the sample rate is authoritative and the codec follows the
/// sample size (AIFF has no compression tag).
pub const AIFF: u32 = 0;
/// AIFF-C version 1, the value stored in the FVER chunk.
pub const AIFF_C_VERSION1: u32 = 0xA2805140;

/// FFmpeg's MAX_SIZE in aiffdec.c: packet payload cap before block alignment.
const MAX_SIZE: u32 = 4096;

// ---------------------------------------------------------------------------
// Codec / format mapping (libavformat/aiff.c, libavformat/aiffdec.c)
// ---------------------------------------------------------------------------

/// `aiff_codec_get_id()` from aiffdec.c.
fn aiff_codec_get_id(bits_per_sample: u32) -> CodecId {
    if bits_per_sample <= 8 {
        CodecId::PcmS8
    } else if bits_per_sample <= 16 {
        CodecId::PcmS16be
    } else if bits_per_sample <= 24 {
        CodecId::PcmS24be
    } else if bits_per_sample <= 32 {
        CodecId::PcmS32be
    } else {
        CodecId::None
    }
}

/// `av_get_bits_per_sample()` for the codecs this demuxer produces.
fn bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

/// Map an AIFF-C compression fourcc to a codec, following `ff_codec_aiff_tags`.
///
/// Only the PCM family is represented; compressed AIFF-C codecs (MACE, GSM,
/// ADPCM, QDM2...) map to `CodecId::None` and are demuxed as opaque blocks.
fn codec_tag_to_id(tag: &[u8; 4]) -> CodecId {
    if tag == b"NONE" || tag == b"twos" {
        CodecId::PcmS16be
    } else if tag == b"sowt" {
        CodecId::PcmS16le
    } else if tag == b"raw " {
        CodecId::PcmU8
    } else if tag == b"in24" {
        CodecId::PcmS24be
    } else if tag == b"in32" {
        CodecId::PcmS32be
    } else if tag == b"fl32" {
        CodecId::PcmF32be
    } else if tag == b"fl64" {
        CodecId::PcmF64be
    } else if tag == b"alaw" {
        CodecId::PcmAlaw
    } else if tag == b"ulaw" {
        CodecId::PcmMulaw
    } else {
        CodecId::None
    }
}

fn codec_id_to_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        // A-law / mu-law are decoded to signed 16-bit PCM.
        CodecId::PcmAlaw | CodecId::PcmMulaw => SampleFormat::S16,
        _ => SampleFormat::None,
    }
}

fn default_channel_layout(channels: u32) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

// ---------------------------------------------------------------------------
// Metadata string chunks (get_meta in aiffdec.c)
// ---------------------------------------------------------------------------

/// Read a NUL-terminated metadata string of `size` bytes.
///
/// The chunk is bounded by the FORM size, but a malformed size field can claim
/// gigabytes; only the first MiB is kept as a tag and the rest is skipped.
fn read_meta(io: &mut BufferedIo, metadata: &mut Metadata, key: &str, size: u64) -> Result<()> {
    const MAX_META: u64 = 1 << 20;
    let len = size.min(MAX_META) as usize;
    let buf = io.read_up_to(len)?;
    let value = String::from_utf8_lossy(&buf);
    let value = value.trim_end_matches('\0');
    if !value.is_empty() {
        metadata.set(key, value);
    }
    let read = buf.len() as u64;
    if read < size {
        io.skip(size - read)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// CHAN channel-layout chunk (ff_mov_read_chan in libavformat/mov_chan.c)
// ---------------------------------------------------------------------------

/// Parse an AIFF `CHAN` channel-layout chunk, mirroring FFmpeg's
/// `ff_mov_read_chan()` (libavformat/mov_chan.c).
///
/// Chunk body (big-endian unless noted):
///   layout_tag (u32), bitmap (u32), num_descriptions (u32),
///   then num_descriptions x 20-byte descriptions:
///     mChannelLabel (u32 BE), mChannelFlags (u32 BE),
///     mCoordinates[3] (3 x f32 LE — skipped).
///
/// `layout_tag == 0` means per-channel descriptions; `1 << 16` means a WAVE
/// channel bitmap; any other tag with a nonzero low 16 bits is a standard
/// layout tag whose low 16 bits are the channel count.
///
/// Like FFmpeg, a parsed layout only replaces the current one when the
/// channel count is unset or matches, so CHAN refines (never contradicts)
/// the layout already established by COMM.
fn parse_chan(io: &mut BufferedIo, layout: &mut ChannelLayout, size: u64) -> Result<()> {
    const USE_DESCRIPTIONS: u32 = 0;
    const USE_BITMAP: u32 = 0x0001_0000;

    if size < 12 {
        return Err(Error::InvalidData);
    }
    let layout_tag = io.read_u32be()?;
    let bitmap = io.read_u32be()?;
    let num_descr = io.read_u32be()?;
    let mut consumed = 12u64;

    debug!(layout_tag, bitmap, num_descr, "CHAN chunk");

    // FFmpeg: if (size < 12ULL + num_descr * 20ULL) return 0;
    let needed = u64::from(num_descr)
        .checked_mul(20)
        .ok_or(Error::InvalidData)?;
    if size < consumed + needed {
        io.skip(size - consumed)?;
        return Ok(());
    }

    if layout_tag == USE_DESCRIPTIONS {
        let nb_channels = layout.nb_channels;
        if nb_channels <= 0 {
            io.skip(size - consumed)?;
            return Err(Error::InvalidData);
        }
        if num_descr == 0 || num_descr < nb_channels as u32 {
            io.skip(size - consumed)?;
            return Err(Error::InvalidData);
        }
        let mut use_descr = num_descr;
        if use_descr > nb_channels as u32 {
            // FFmpeg caps in non-strict mode; oxmpeg has no strict mode knob,
            // so follow the non-strict path (warn + cap).
            debug!(
                num_descr,
                nb_channels, "CHAN: capping channel descriptions to the number of channels"
            );
            use_descr = nb_channels as u32;
        }

        let mut channels = Vec::with_capacity(use_descr as usize);
        let mut all_mapped = true;
        for i in 0..num_descr {
            let label = io.read_u32be()?;
            io.skip(4)?; // mChannelFlags
            io.skip(12)?; // mCoordinates[3]
            consumed += 20;
            if i < use_descr {
                match chan_label_to_channel(label) {
                    Some(channel) => channels.push(channel),
                    None => all_mapped = false,
                }
            }
        }
        // FFmpeg applies layouts even when labels map to AV_CHAN_UNUSED or
        // AV_CHAN_UNKNOWN. oxmpeg's Channel enum has no Unknown/Unused
        // sentinel, so applying a partial mapping would produce a wrong layout;
        // skip applying but keep the stream in sync (bytes already consumed).
        // This is an intentional divergence documented by tests.
        if all_mapped {
            apply_chan_channels(layout, channels);
        } else {
            debug!(
                "CHAN: dropping layout with unmappable channel labels (no Unknown/Unused in core)"
            );
        }
    } else if layout_tag == USE_BITMAP {
        if (layout.nb_channels <= 0 || bitmap.count_ones() as i32 == layout.nb_channels)
            && bitmap < 0x40000
        {
            *layout = ChannelLayout::from_wav_channel_mask(bitmap);
        }
    } else if layout_tag & 0xFFFF != 0 {
        let nb_channels_tag = (layout_tag & 0xFFFF) as i32;
        if layout.nb_channels <= 0 {
            layout.nb_channels = nb_channels_tag;
        }
        if nb_channels_tag == layout.nb_channels {
            if let Some(channels) = chan_layout_tag_channels(layout_tag) {
                apply_chan_channels(layout, channels.to_vec());
            }
            // Unknown tag: FFmpeg leaves the layout unchanged but has already
            // accepted the channel count above. We do the same.
        } else {
            debug!(
                nb_channels_tag,
                layout.nb_channels, "CHAN: ignoring layout tag with mismatched channel count"
            );
        }
    }

    io.skip(size - consumed)?;
    Ok(())
}

/// Replace `layout` with the parsed channels when the channel count is unset
/// or matches, mirroring FFmpeg's conservative CHAN handling.
fn apply_chan_channels(layout: &mut ChannelLayout, channels: Vec<Channel>) {
    if channels.is_empty() {
        return;
    }
    let nb = channels.len() as i32;
    if layout.nb_channels > 0 && layout.nb_channels != nb {
        return;
    }
    layout.nb_channels = nb;
    layout.channels = channels;
    layout.order = ChannelOrder::Custom;
}

/// Map an Apple channel label (`mChannelLabel`) to an oxmpeg `Channel`,
/// mirroring FFmpeg's `mov_get_channel_id()` (libavformat/mov_chan.c).
/// Returns `None` for labels with no oxmpeg counterpart.
fn chan_label_to_channel(label: u32) -> Option<Channel> {
    match label {
        0 => None, // AV_CHAN_UNUSED
        1 => Some(Channel::FrontLeft),
        2 => Some(Channel::FrontRight),
        3 => Some(Channel::FrontCenter),
        4 => Some(Channel::LowFrequency),
        5 => Some(Channel::BackLeft),
        6 => Some(Channel::BackRight),
        7 => Some(Channel::FrontLeftOfCenter),
        8 => Some(Channel::FrontRightOfCenter),
        9 => Some(Channel::BackCenter),
        10 => Some(Channel::SideLeft),
        11 => Some(Channel::SideRight),
        12 => Some(Channel::TopCenter),
        13 => Some(Channel::TopFrontLeft),
        14 => Some(Channel::TopFrontCenter),
        15 => Some(Channel::TopFrontRight),
        16 => Some(Channel::TopBackLeft),
        17 => Some(Channel::TopBackCenter),
        18 => Some(Channel::TopBackRight),
        35 => Some(Channel::WideLeft),
        36 => Some(Channel::WideRight),
        37 => Some(Channel::LowFrequency2),
        38 => Some(Channel::StereoLeft),
        39 => Some(Channel::StereoRight),
        _ => None, // AV_CHAN_UNKNOWN or unsupported
    }
}

/// Standard CHAN layout tags and their channel lists, from FFmpeg's
/// `mov_ch_layout_map` (libavformat/mov_chan.c). The tag packs the layout id
/// in the high 16 bits and the channel count in the low 16 bits.
///
/// Covers all FFmpeg standard layouts whose channels are representable by
/// oxmpeg's `Channel` enum. Layouts requiring ambisonic or AV_CHAN_NONE
/// placeholders (TMH_10_2_*) are intentionally unmapped; for those we still
/// accept the channel count (matching FFmpeg's "unknown tag" path) but leave
/// the layout unspecified.
fn chan_layout_tag_channels(tag: u32) -> Option<&'static [Channel]> {
    use Channel::{
        BackCenter, BackLeft, BackRight, FrontCenter, FrontLeft, FrontLeftOfCenter, FrontRight,
        FrontRightOfCenter, LowFrequency, SideLeft, SideRight, StereoLeft, StereoRight,
        SurroundDirectLeft, SurroundDirectRight, TopBackLeft, TopBackRight, TopCenter,
        TopFrontCenter, TopFrontLeft, TopFrontRight, WideLeft, WideRight,
    };
    match tag {
        // (100<<16)|1
        0x0064_0001 => Some(&[FrontCenter]), // MOV_CH_LAYOUT_MONO
        // (101<<16)|2
        0x0065_0002 => Some(&[FrontLeft, FrontRight]), // MOV_CH_LAYOUT_STEREO
        // (102<<16)|2
        0x0066_0002 => Some(&[FrontLeft, FrontRight]), // MOV_CH_LAYOUT_STEREOHEADPHONES
        // (103<<16)|2
        0x0067_0002 => Some(&[StereoLeft, StereoRight]), // MOV_CH_LAYOUT_MATRIXSTEREO
        // (104<<16)|2
        0x0068_0002 => Some(&[FrontLeft, FrontRight]), // MOV_CH_LAYOUT_MIDSIDE
        // (105<<16)|2
        0x0069_0002 => Some(&[FrontLeft, FrontRight]), // MOV_CH_LAYOUT_XY
        // (106<<16)|2
        0x006A_0002 => Some(&[FrontLeft, FrontRight]), // MOV_CH_LAYOUT_BINAURAL
        // (107<<16)|4 AMBISONIC_B_FORMAT - needs W/X/Y/Z, not representable
        // (108<<16)|4
        0x006C_0004 => Some(&[FrontLeft, FrontRight, BackLeft, BackRight]), // MOV_CH_LAYOUT_QUADRAPHONIC
        // (109<<16)|5
        0x006D_0005 => Some(&[FrontLeft, FrontRight, BackLeft, BackRight, FrontCenter]), // MOV_CH_LAYOUT_PENTAGONAL
        // (110<<16)|6
        0x006E_0006 => Some(&[
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            FrontCenter,
            BackCenter,
        ]), // MOV_CH_LAYOUT_HEXAGONAL
        // (111<<16)|8
        0x006F_0008 => Some(&[
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            FrontCenter,
            BackCenter,
            SideLeft,
            SideRight,
        ]), // MOV_CH_LAYOUT_OCTAGONAL
        // (112<<16)|8
        0x0070_0008 => Some(&[
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            TopFrontLeft,
            TopFrontRight,
            TopBackLeft,
            TopBackRight,
        ]), // MOV_CH_LAYOUT_CUBE
        // (113<<16)|3
        0x0071_0003 => Some(&[FrontLeft, FrontRight, FrontCenter]), // MOV_CH_LAYOUT_MPEG_3_0_A
        // (114<<16)|3
        0x0072_0003 => Some(&[FrontCenter, FrontLeft, FrontRight]), // MOV_CH_LAYOUT_MPEG_3_0_B
        // (115<<16)|4
        0x0073_0004 => Some(&[FrontLeft, FrontRight, FrontCenter, BackCenter]), // MOV_CH_LAYOUT_MPEG_4_0_A
        // (116<<16)|4
        0x0074_0004 => Some(&[FrontCenter, FrontLeft, FrontRight, BackCenter]), // MOV_CH_LAYOUT_MPEG_4_0_B
        // (117<<16)|5
        0x0075_0005 => Some(&[FrontLeft, FrontRight, FrontCenter, SideLeft, SideRight]), // MOV_CH_LAYOUT_MPEG_5_0_A
        // (118<<16)|5
        0x0076_0005 => Some(&[FrontLeft, FrontRight, SideLeft, SideRight, FrontCenter]), // MOV_CH_LAYOUT_MPEG_5_0_B
        // (119<<16)|5
        0x0077_0005 => Some(&[FrontLeft, FrontCenter, FrontRight, SideLeft, SideRight]), // MOV_CH_LAYOUT_MPEG_5_0_C
        // (120<<16)|5
        0x0078_0005 => Some(&[FrontCenter, FrontLeft, FrontRight, SideLeft, SideRight]), // MOV_CH_LAYOUT_MPEG_5_0_D
        // (121<<16)|6
        0x0079_0006 => Some(&[
            FrontLeft,
            FrontRight,
            FrontCenter,
            LowFrequency,
            SideLeft,
            SideRight,
        ]), // MOV_CH_LAYOUT_MPEG_5_1_A
        // (122<<16)|6
        0x007A_0006 => Some(&[
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            FrontCenter,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_MPEG_5_1_B
        // (123<<16)|6
        0x007B_0006 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_MPEG_5_1_C
        // (124<<16)|6
        0x007C_0006 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_MPEG_5_1_D
        // (125<<16)|7
        0x007D_0007 => Some(&[
            FrontLeft,
            FrontRight,
            FrontCenter,
            LowFrequency,
            SideLeft,
            SideRight,
            BackCenter,
        ]), // MOV_CH_LAYOUT_MPEG_6_1_A
        // (126<<16)|8
        0x007E_0008 => Some(&[
            FrontLeft,
            FrontRight,
            FrontCenter,
            LowFrequency,
            SideLeft,
            SideRight,
            FrontLeftOfCenter,
            FrontRightOfCenter,
        ]), // MOV_CH_LAYOUT_MPEG_7_1_A
        // (127<<16)|8
        0x007F_0008 => Some(&[
            FrontCenter,
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_MPEG_7_1_B
        // (128<<16)|8
        0x0080_0008 => Some(&[
            FrontLeft,
            FrontRight,
            FrontCenter,
            LowFrequency,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_MPEG_7_1_C
        // (129<<16)|8
        0x0081_0008 => Some(&[
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            FrontCenter,
            LowFrequency,
            FrontLeftOfCenter,
            FrontRightOfCenter,
        ]), // MOV_CH_LAYOUT_EMAGIC_DEFAULT_7_1
        // (130<<16)|8
        0x0082_0008 => Some(&[
            FrontLeft,
            FrontRight,
            FrontCenter,
            LowFrequency,
            SideLeft,
            SideRight,
            StereoLeft,
            StereoRight,
        ]), // MOV_CH_LAYOUT_SMPTE_DTV
        // (131<<16)|3
        0x0083_0003 => Some(&[FrontLeft, FrontRight, BackCenter]), // MOV_CH_LAYOUT_ITU_2_1
        // (132<<16)|4
        0x0084_0004 => Some(&[FrontLeft, FrontRight, SideLeft, SideRight]), // MOV_CH_LAYOUT_ITU_2_2
        // (133<<16)|3
        0x0085_0003 => Some(&[FrontLeft, FrontRight, LowFrequency]), // MOV_CH_LAYOUT_DVD_4
        // (134<<16)|4
        0x0086_0004 => Some(&[FrontLeft, FrontRight, LowFrequency, BackCenter]), // MOV_CH_LAYOUT_DVD_5
        // (135<<16)|5
        0x0087_0005 => Some(&[FrontLeft, FrontRight, LowFrequency, SideLeft, SideRight]), // MOV_CH_LAYOUT_DVD_6
        // (136<<16)|4
        0x0088_0004 => Some(&[FrontLeft, FrontRight, FrontCenter, LowFrequency]), // MOV_CH_LAYOUT_DVD_10
        // (137<<16)|5
        0x0089_0005 => Some(&[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackCenter]), // MOV_CH_LAYOUT_DVD_11
        // (138<<16)|5
        0x008A_0005 => Some(&[FrontLeft, FrontRight, SideLeft, SideRight, LowFrequency]), // MOV_CH_LAYOUT_DVD_18
        // (139<<16)|6
        0x008B_0006 => Some(&[
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            FrontCenter,
            BackCenter,
        ]), // MOV_CH_LAYOUT_AUDIOUNIT_6_0
        // (140<<16)|7
        0x008C_0007 => Some(&[
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            FrontCenter,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_AUDIOUNIT_7_0
        // (141<<16)|6
        0x008D_0006 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackCenter,
        ]), // MOV_CH_LAYOUT_AAC_6_0
        // (142<<16)|7
        0x008E_0007 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackCenter,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_AAC_6_1
        // (143<<16)|7
        0x008F_0007 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_AAC_7_0
        // (144<<16)|8
        0x0090_0008 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
            BackCenter,
        ]), // MOV_CH_LAYOUT_AAC_OCTAGONAL
        // (145<<16)|16 TMH_10_2_STD - contains AV_CHAN_NONE placeholders
        // (146<<16)|21 TMH_10_2_FULL - contains AV_CHAN_NONE placeholders
        // (147<<16)|0 DISCRETEINORDER - no fixed channel list
        // (148<<16)|7
        0x0094_0007 => Some(&[
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            FrontCenter,
            FrontLeftOfCenter,
            FrontRightOfCenter,
        ]), // MOV_CH_LAYOUT_AUDIOUNIT_7_0_FRONT
        // (149<<16)|2
        0x0095_0002 => Some(&[FrontCenter, LowFrequency]), // MOV_CH_LAYOUT_AC3_1_0_1
        // (150<<16)|3
        0x0096_0003 => Some(&[FrontLeft, FrontCenter, FrontRight]), // MOV_CH_LAYOUT_AC3_3_0
        // (151<<16)|4
        0x0097_0004 => Some(&[FrontLeft, FrontCenter, FrontRight, BackCenter]), // MOV_CH_LAYOUT_AC3_3_1
        // (152<<16)|4
        0x0098_0004 => Some(&[FrontLeft, FrontCenter, FrontRight, LowFrequency]), // MOV_CH_LAYOUT_AC3_3_0_1
        // (153<<16)|4
        0x0099_0004 => Some(&[FrontLeft, FrontRight, BackCenter, LowFrequency]), // MOV_CH_LAYOUT_AC3_2_1_1
        // (154<<16)|5
        0x009A_0005 => Some(&[FrontLeft, FrontCenter, FrontRight, BackCenter, LowFrequency]), // MOV_CH_LAYOUT_AC3_3_1_1
        // (155<<16)|6
        0x009B_0006 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            BackCenter,
        ]), // MOV_CH_LAYOUT_EAC3_6_0_A
        // (156<<16)|7
        0x009C_0007 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_EAC3_7_0_A
        // (157<<16)|7
        0x009D_0007 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            BackCenter,
        ]), // MOV_CH_LAYOUT_EAC3_6_1_A
        // (158<<16)|7
        0x009E_0007 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            TopCenter,
        ]), // MOV_CH_LAYOUT_EAC3_6_1_B
        // (159<<16)|7
        0x009F_0007 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            TopFrontCenter,
        ]), // MOV_CH_LAYOUT_EAC3_6_1_C
        // (160<<16)|8
        0x00A0_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_A
        // (161<<16)|8
        0x00A1_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            FrontLeftOfCenter,
            FrontRightOfCenter,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_B
        // (162<<16)|8
        0x00A2_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            SurroundDirectLeft,
            SurroundDirectRight,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_C
        // (163<<16)|8
        0x00A3_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            WideLeft,
            WideRight,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_D
        // (164<<16)|8
        0x00A4_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            TopFrontLeft,
            TopFrontRight,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_E
        // (165<<16)|8
        0x00A5_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            BackCenter,
            TopCenter,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_F
        // (166<<16)|8
        0x00A6_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            BackCenter,
            TopFrontCenter,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_G
        // (167<<16)|8
        0x00A7_0008 => Some(&[
            FrontLeft,
            FrontCenter,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            TopCenter,
            TopFrontCenter,
        ]), // MOV_CH_LAYOUT_EAC3_7_1_H
        // (168<<16)|4
        0x00A8_0004 => Some(&[FrontCenter, FrontLeft, FrontRight, LowFrequency]), // MOV_CH_LAYOUT_DTS_3_1
        // (169<<16)|5
        0x00A9_0005 => Some(&[FrontCenter, FrontLeft, FrontRight, BackCenter, LowFrequency]), // MOV_CH_LAYOUT_DTS_4_1
        // (170<<16)|6
        0x00AA_0006 => Some(&[
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
        ]), // MOV_CH_LAYOUT_DTS_6_0_A
        // (171<<16)|6
        0x00AB_0006 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            TopCenter,
        ]), // MOV_CH_LAYOUT_DTS_6_0_B
        // (172<<16)|6
        0x00AC_0006 => Some(&[
            FrontCenter,
            BackCenter,
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_DTS_6_0_C
        // (173<<16)|7
        0x00AD_0007 => Some(&[
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_6_1_A
        // (174<<16)|7
        0x00AE_0007 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            TopCenter,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_6_1_B
        // (175<<16)|7
        0x00AF_0007 => Some(&[
            FrontCenter,
            BackCenter,
            FrontLeft,
            FrontRight,
            BackLeft,
            BackRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_6_1_C
        // (176<<16)|7
        0x00B0_0007 => Some(&[
            FrontLeftOfCenter,
            FrontCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
        ]), // MOV_CH_LAYOUT_DTS_7_0
        // (177<<16)|8
        0x00B1_0008 => Some(&[
            FrontLeftOfCenter,
            FrontCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_7_1
        // (178<<16)|8
        0x00B2_0008 => Some(&[
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
        ]), // MOV_CH_LAYOUT_DTS_8_0_A
        // (179<<16)|8
        0x00B3_0008 => Some(&[
            FrontLeftOfCenter,
            FrontCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackCenter,
        ]), // MOV_CH_LAYOUT_DTS_8_0_B
        // (180<<16)|9
        0x00B4_0009 => Some(&[
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackLeft,
            BackRight,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_8_1_A
        // (181<<16)|9
        0x00B5_0009 => Some(&[
            FrontLeftOfCenter,
            FrontCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            BackCenter,
            LowFrequency,
        ]), // MOV_CH_LAYOUT_DTS_8_1_B
        // (182<<16)|7
        0x00B6_0007 => Some(&[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
            BackCenter,
        ]), // MOV_CH_LAYOUT_DTS_6_1_D
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// ID3v2 metadata chunk (ff_id3v2_read in libavformat/aiffdec.c)
// ---------------------------------------------------------------------------

/// Parse an AIFF `ID3 ` chunk as an ID3v2 tag, mirroring FFmpeg's
/// `ff_id3v2_read()` path in aiffdec.c. Text frames are merged into the
/// container metadata (first occurrence wins, like FFmpeg's ID3v2 reader)
/// and any `CHAP` frames are collected for chapter extraction.
///
/// `parse_tags` is used so concatenated ID3v2 tags inside one chunk are not
/// silently dropped. APIC extraction is not wired here because oxmpeg's
/// shared id3v2 reader currently skips APIC frames (see id3v2 module docs).
fn read_id3v2(
    io: &mut BufferedIo,
    metadata: &mut Metadata,
    id3_tags: &mut Vec<id3v2::Id3v2Tag>,
    size: u64,
) -> Result<()> {
    let data = io.read_up_to(size as usize)?;
    let read = data.len() as u64;
    if read < size {
        // Tolerate a truncated header like FFmpeg's "header parser hit EOF".
        let _ = io.skip(size - read);
    }
    if let Ok((tags, _)) = id3v2::parse_tags(&data) {
        for tag in tags {
            for (key, value) in tag.metadata.iter() {
                if metadata.get(key).is_none() {
                    metadata.set(key, value);
                }
            }
            id3_tags.push(tag);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct AiffDemuxer {
    /// Absolute offset of the first sound byte.
    data_offset: u64,
    /// Absolute offset just past the SSND payload.
    data_end: u64,
    /// Block align used to split packets at sample boundaries.
    block_align: u32,
    /// Samples per block (1 for every PCM codec).
    block_duration: i32,
    /// Samples per second, for seeking.
    sample_rate: u32,
    /// Bit rate from COMM, for seeking.
    bit_rate: i64,
    /// Next packet PTS in samples (the stream time base is 1/sample_rate).
    next_pts: i64,
    header_read: bool,
}

impl AiffDemuxer {
    fn new() -> Self {
        Self {
            data_offset: 0,
            data_end: 0,
            block_align: 0,
            block_duration: 1,
            sample_rate: 0,
            bit_rate: 0,
            next_pts: 0,
            header_read: false,
        }
    }

    /// Parse a COMM chunk, filling `params` and returning the frame count.
    ///
    /// Follows `get_aiff_header()` in aiffdec.c. The caller handles the
    /// chunk padding byte.
    fn parse_comm(
        &mut self,
        io: &mut BufferedIo,
        size: i64,
        version: u32,
        params: &mut CodecParameters,
    ) -> Result<u32> {
        if size < 18 {
            return Err(Error::InvalidData);
        }
        let mut remaining = size;

        let channels = u32::from(io.read_u16be()?);
        if params.channel_layout.nb_channels > 0
            && params.channel_layout.nb_channels != channels as i32
        {
            return Err(Error::InvalidData);
        }
        let num_frames = io.read_u32be()?;
        let mut bits = u32::from(io.read_u16be()?);

        let mut extended = [0u8; 10];
        extended[..2].copy_from_slice(&io.read_u16be()?.to_be_bytes());
        extended[2..].copy_from_slice(&io.read_u64be()?.to_be_bytes());
        let sample_rate = decode_sample_rate(&extended).ok_or(Error::InvalidData)?;
        remaining -= 18;

        // AIFF-C keeps the version and a compression tag inside COMM.
        let mut version = version;
        let mut codec_tag = 0u32;
        let mut codec_id = CodecId::None;
        if remaining < 4 {
            version = AIFF;
        } else if version == AIFF_C_VERSION1 {
            let tag = read_tag(io)?;
            codec_tag = u32::from_le_bytes(tag);
            codec_id = codec_tag_to_id(&tag);
            remaining -= 4;
        }

        if version != AIFF_C_VERSION1 || codec_id == CodecId::PcmS16be {
            // Plain AIFF (or AIFF-C 'NONE'/'twos'): the sample size decides.
            codec_id = aiff_codec_get_id(bits);
            bits = bits_per_sample(codec_id);
            self.block_duration = 1;
        } else {
            // Every codec this demuxer decodes (PCM, float PCM, A-law,
            // mu-law) consumes one block per frame.
            self.block_duration = 1;
        }

        if self.block_align == 0 {
            // av_get_bits_per_sample(codec_id), falling back to the COMM
            // value for codecs we do not know (FFmpeg would set a codec
            // specific block align for those).
            let codec_bits = bits_per_sample(codec_id);
            let align_bits = if codec_bits > 0 { codec_bits } else { bits };
            self.block_align = (align_bits * channels) >> 3;
        }

        self.sample_rate = sample_rate;
        if self.block_duration > 0 {
            self.bit_rate = (i64::from(sample_rate) * i64::from(self.block_align) * 8)
                / i64::from(self.block_duration);
            if self.bit_rate < 0 {
                self.bit_rate = 0;
            }
        }

        params.codec_id = codec_id;
        params.media_type = MediaType::Audio;
        params.sample_rate = sample_rate;
        params.sample_format = codec_id_to_sample_format(codec_id);
        params.channel_layout = default_channel_layout(channels);
        params.bits_per_coded_sample = bits;
        params.codec_tag = codec_tag;
        params.block_align = self.block_align;
        params.bit_rate = self.bit_rate;

        if remaining > 0 {
            io.skip(remaining as u64)?;
        }
        Ok(num_frames)
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for AiffDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        if read_tag(io)? != *b"FORM" {
            return Err(Error::InvalidData);
        }
        let mut filesize = i64::from(io.read_u32be()?);
        if filesize < 4 {
            return Err(Error::InvalidData);
        }
        let form_type = read_tag(io)?;
        let mut version = AIFF_C_VERSION1;
        if form_type == *b"AIFF" {
            version = AIFF;
        } else if form_type != *b"AIFC" {
            return Err(Error::InvalidData);
        }
        filesize -= 4;

        let mut params = CodecParameters::new(CodecId::None, MediaType::Audio);
        let mut metadata = Metadata::new();
        let mut id3_tags: Vec<id3v2::Id3v2Tag> = Vec::new();
        let mut num_frames = 0u32;
        let mut offset = 0u64;
        let mut got_sound = false;

        while filesize > 0 {
            let chunk_tag = match read_tag(io) {
                Ok(tag) => tag,
                // A truncated FORM size at EOF is tolerated once the sound
                // chunk and COMM were seen, like FFmpeg's "header parser hit
                // EOF" path.
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let size = i64::from(io.read_u32be()?);
            let padding = size & 1;
            filesize -= size + 8;

            if chunk_tag == *b"COMM" {
                num_frames = self.parse_comm(io, size, version, &mut params)?;
                // COMM after SSND: the header is complete.
                if offset > 0 {
                    got_sound = true;
                }
            } else if chunk_tag == *b"SSND" {
                if size < 8 {
                    return Err(Error::InvalidData);
                }
                self.data_end = io.tell()?.saturating_add(size as u64);
                let data_offset = u64::from(io.read_u32be()?);
                let _block_size = io.read_u32be()?;
                offset = data_offset.saturating_add(io.tell()?);
                self.data_offset = offset;
                if self.block_align > 0 && !io.is_seekable() {
                    // Assume COMM was already parsed.
                    got_sound = true;
                } else if !io.is_seekable() {
                    return Err(Error::InvalidData);
                } else {
                    io.skip((size - 8) as u64)?;
                }
            } else if chunk_tag == *b"FVER" {
                version = io.read_u32be()?;
            } else if chunk_tag == *b"NAME" {
                read_meta(io, &mut metadata, "title", size as u64)?;
            } else if chunk_tag == *b"AUTH" {
                read_meta(io, &mut metadata, "author", size as u64)?;
            } else if chunk_tag == *b"(c) " {
                read_meta(io, &mut metadata, "copyright", size as u64)?;
            } else if chunk_tag == *b"ANNO" {
                read_meta(io, &mut metadata, "comment", size as u64)?;
            } else if chunk_tag == *b"ID3 " {
                read_id3v2(io, &mut metadata, &mut id3_tags, size as u64)?;
            } else if chunk_tag == *b"CHAN" {
                parse_chan(io, &mut params.channel_layout, size as u64)?;
            } else {
                // 'wave' extradata and unknown chunks are skipped.
                io.skip(size as u64)?;
            }

            if got_sound {
                break;
            }
            if padding != 0 {
                filesize -= 1;
                io.skip(1)?;
            }
        }

        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }
        if self.block_duration < 0 || params.sample_rate == 0 {
            return Err(Error::InvalidData);
        }

        // Position the stream at the first block.
        io.seek(offset)?;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, self.sample_rate as i32);
        stream.nb_frames = i64::from(num_frames);
        stream.duration = i64::from(num_frames) * i64::from(self.block_duration);
        let duration = stream.duration;

        debug!(
            data_offset = offset,
            data_end = self.data_end,
            block_align = self.block_align,
            sample_rate = self.sample_rate,
            num_frames,
            "AIFF header"
        );

        self.next_pts = 0;
        self.header_read = true;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time: 0,
            chapters: id3v2::chapters(&id3_tags),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }

        let pos = io.tell()?;
        let max_size = self.data_end.saturating_sub(pos);
        if max_size == 0 {
            return Err(Error::Eof);
        }

        // aiff_read_packet(): align the 4096-byte cap down to whole blocks.
        let mut size = (MAX_SIZE / self.block_align) * self.block_align;
        if size == 0 {
            return Err(Error::InvalidData);
        }
        size = size.min(max_size.min(u64::from(u32::MAX)) as u32);

        let data = io.read_up_to(size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }
        let duration =
            (data.len() as i64 / i64::from(self.block_align)) * i64::from(self.block_duration);

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = duration;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pos = pos as i64;

        self.next_pts += duration;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read || stream_index != 0 {
            return Err(Error::InvalidArgument);
        }
        if self.sample_rate == 0 || self.block_align == 0 {
            return Err(Error::InvalidArgument);
        }

        // ff_pcm_read_seek() from libavformat/pcm.c; with time_base
        // 1/sample_rate this reduces to timestamp samples * block_align bytes.
        let byte_rate = if self.bit_rate > 0 {
            self.bit_rate / 8
        } else {
            i64::from(self.block_align) * i64::from(self.sample_rate)
        };
        if byte_rate <= 0 {
            return Err(Error::InvalidArgument);
        }

        let timestamp = timestamp.max(0);
        let num = (timestamp as i128) * i128::from(byte_rate);
        let den = i128::from(self.sample_rate) * i128::from(self.block_align);
        let samples = if flags.contains(SeekFlags::BACKWARD) {
            num.div_euclid(den)
        } else {
            // Round up, like AV_ROUND_UP in ff_pcm_read_seek().
            num / den + i128::from(num % den != 0)
        };
        let samples = samples.max(0) as u64;
        let offset = samples * u64::from(self.block_align);
        let target = self.data_offset.saturating_add(offset).min(self.data_end);

        io.seek(target)?;
        self.next_pts =
            target.saturating_sub(self.data_offset) as i64 / i64::from(self.block_align);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

struct AiffDemuxerFactory;

impl DemuxerFactory for AiffDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "aiff",
            long_name: "Audio IFF",
            extensions: "aif,aiff,afc,aifc",
            mime_types: "audio/aiff",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // aiff_probe() from libavformat/aiffdec.c.
        let buf = data.buf;
        if buf.len() < 12 {
            return 0;
        }
        if &buf[0..4] == b"FORM"
            && u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) >= 4
            && buf[8] == b'A'
            && buf[9] == b'I'
            && buf[10] == b'F'
            && (buf[11] == b'F' || buf[11] == b'C')
        {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AiffDemuxer::new()))
    }
}

inventory::submit!(&AiffDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

    struct CursorIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl CursorIo {
        fn new(data: Vec<u8>) -> Self {
            Self { data, pos: 0 }
        }
    }

    impl IoContext for CursorIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::Other("read-only".into()))
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new = match pos {
                SeekFrom::Start(n) => n as i64,
                SeekFrom::Current(n) => self.pos as i64 + n,
                SeekFrom::End(n) => self.data.len() as i64 + n,
            };
            if new < 0 {
                return Err(Error::InvalidData);
            }
            self.pos = new as usize;
            Ok(self.pos as u64)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn be16(v: u16) -> [u8; 2] {
        v.to_be_bytes()
    }
    fn be32(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }
    fn extended_44100() -> [u8; 10] {
        // 44100.0 in 80-bit IEEE 754: exponent 0x400E, mantissa 0xAC44_0000_0000_0000
        let mut out = [0u8; 10];
        out[0..2].copy_from_slice(&0x400Eu16.to_be_bytes());
        out[2..10].copy_from_slice(&0xAC44_0000_0000_0000u64.to_be_bytes());
        out
    }

    fn comm_chunk(num_frames: u32, channels: u16, bits: u16) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&be16(channels));
        body.extend_from_slice(&be32(num_frames));
        body.extend_from_slice(&be16(bits));
        body.extend_from_slice(&extended_44100());
        chunk(b"COMM", &body)
    }

    fn ssnd_chunk(num_frames: u32, channels: u16, bits: u16) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0)); // offset
        body.extend_from_slice(&be32(0)); // block_size
        let bytes_per_frame = (bits / 8) as usize * channels as usize;
        body.extend(std::iter::repeat_n(
            0u8,
            num_frames as usize * bytes_per_frame,
        ));
        chunk(b"SSND", &body)
    }

    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend_from_slice(&be32(body.len() as u32));
        out.extend_from_slice(body);
        if !body.len().is_multiple_of(2) {
            out.push(0); // IFF padding byte, not counted in chunk size
        }
        out
    }

    fn aiff_file(chunks: &[Vec<u8>]) -> Vec<u8> {
        let mut form_body = Vec::new();
        form_body.extend_from_slice(b"AIFF");
        for c in chunks {
            form_body.extend_from_slice(c);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"FORM");
        out.extend_from_slice(&be32(form_body.len() as u32));
        out.extend_from_slice(&form_body);
        out
    }

    fn chan_body(layout_tag: u32, bitmap: u32, descrs: &[(u32, u32)]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&be32(layout_tag));
        body.extend_from_slice(&be32(bitmap));
        body.extend_from_slice(&be32(descrs.len() as u32));
        for (label, flags) in descrs {
            body.extend_from_slice(&be32(*label));
            body.extend_from_slice(&be32(*flags));
            // 3 coordinates as 32-bit LE floats (0.0) to match parser skip
            body.extend_from_slice(&0.0f32.to_le_bytes());
            body.extend_from_slice(&0.0f32.to_le_bytes());
            body.extend_from_slice(&0.0f32.to_le_bytes());
        }
        body
    }

    fn demux_bytes(bytes: &[u8]) -> Result<DemuxerHeader> {
        let mut demuxer = AiffDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo::new(bytes.to_vec())));
        demuxer.read_header(&mut io)
    }

    fn demux_bytes_and_packets(bytes: &[u8]) -> Result<(DemuxerHeader, Vec<Packet>)> {
        let mut demuxer = AiffDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo::new(bytes.to_vec())));
        let header = demuxer.read_header(&mut io)?;
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        Ok((header, packets))
    }

    #[test]
    fn chan_descriptions_num_descr_zero_rejected() {
        let body = chan_body(0, 0, &[]);
        // num_descr is 0 but nb_channels will be 2 from COMM
        let file = aiff_file(&[
            comm_chunk(10, 2, 16),
            chunk(b"CHAN", &body),
            ssnd_chunk(10, 2, 16),
        ]);
        let err = demux_bytes(&file).err().unwrap();
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn chan_descriptions_num_descr_less_than_nb_channels_rejected() {
        // 1 description but stereo COMM
        let body = chan_body(0, 0, &[(1, 0)]);
        let file = aiff_file(&[
            comm_chunk(10, 2, 16),
            chunk(b"CHAN", &body),
            ssnd_chunk(10, 2, 16),
        ]);
        let err = demux_bytes(&file).err().unwrap();
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn chan_descriptions_num_descr_greater_than_nb_channels_capped() {
        // 3 descriptions for stereo: should cap to 2 and apply first two.
        let body = chan_body(0, 0, &[(2, 0), (1, 0), (3, 0)]); // FR, FL, FC (extra)
        let file = aiff_file(&[
            comm_chunk(10, 2, 16),
            chunk(b"CHAN", &body),
            ssnd_chunk(10, 2, 16),
        ]);
        let header = demux_bytes(&file).unwrap();
        let layout = &header.streams[0].codec_params.channel_layout;
        assert_eq!(layout.nb_channels, 2);
        assert_eq!(
            layout.channels,
            vec![Channel::FrontRight, Channel::FrontLeft]
        );
        assert_eq!(layout.order, ChannelOrder::Custom);
    }

    #[test]
    fn chan_descriptions_label_zero_unmapped_is_intentional_divergence() {
        // Label 0 maps to AV_CHAN_UNUSED in FFmpeg. oxmpeg has no Unused
        // sentinel, so we intentionally do not apply a wrong partial layout.
        let body = chan_body(0, 0, &[(0, 0), (2, 0)]);
        let file = aiff_file(&[
            comm_chunk(10, 2, 16),
            chunk(b"CHAN", &body),
            ssnd_chunk(10, 2, 16),
        ]);
        let header = demux_bytes(&file).unwrap();
        let layout = &header.streams[0].codec_params.channel_layout;
        // COMM default remains.
        assert_eq!(layout.nb_channels, 2);
        assert_eq!(layout.channels, ChannelLayout::stereo().channels);
    }

    #[test]
    fn chan_descriptions_nb_channels_unset_rejected() {
        // CHAN before COMM means layout.nb_channels is still default 0 at parse
        // time? Actually parse_comm sets layout; we simulate by calling parse_chan
        // directly with unset layout.
        let body = chan_body(0, 0, &[(1, 0)]);
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body)));
        let mut layout = ChannelLayout {
            order: ChannelOrder::Unspec,
            nb_channels: 0,
            channels: Vec::new(),
        };
        let err = parse_chan(&mut io, &mut layout, 12 + 20).err().unwrap();
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn chan_size_too_small_rejected() {
        let mut io = BufferedIo::new(Box::new(CursorIo::new(vec![0u8; 11])));
        let mut layout = ChannelLayout::stereo();
        let err = parse_chan(&mut io, &mut layout, 11).err().unwrap();
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn chan_truncated_description_is_skipped() {
        // Claims 2 descriptions but body only has header + 1 description worth.
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0)); // layout_tag
        body.extend_from_slice(&be32(0)); // bitmap
        body.extend_from_slice(&be32(2)); // num_descr = 2
        // only 20 bytes (one description) present, but needed is 40
        body.extend_from_slice(&be32(1));
        body.extend_from_slice(&be32(0));
        body.extend_from_slice(&[0u8; 12]);
        // total body size is 12+20 = 32, but num_descr says 2 (needs 40)
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body.clone())));
        let mut layout = ChannelLayout::stereo();
        // Should not error; should skip the chunk gracefully.
        parse_chan(&mut io, &mut layout, body.len() as u64).unwrap();
        // Layout unchanged.
        assert_eq!(layout.channels, ChannelLayout::stereo().channels);
    }

    #[test]
    fn chan_bitmap_count_mismatch_ignored() {
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0x0001_0000)); // USE_BITMAP
        body.extend_from_slice(&be32(0x3)); // stereo mask but ...
        body.extend_from_slice(&be32(0)); // num_descr
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body.clone())));
        let mut layout = ChannelLayout::mono(); // nb_channels = 1, mismatch
        parse_chan(&mut io, &mut layout, body.len() as u64).unwrap();
        // Mismatch => layout unchanged.
        assert_eq!(layout.channels, ChannelLayout::mono().channels);
    }

    #[test]
    fn chan_bitmap_applies_when_matching() {
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0x0001_0000)); // USE_BITMAP
        body.extend_from_slice(&be32(0x3)); // FL|FR
        body.extend_from_slice(&be32(0));
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body.clone())));
        let mut layout = ChannelLayout::stereo();
        parse_chan(&mut io, &mut layout, body.len() as u64).unwrap();
        assert_eq!(layout.channels, ChannelLayout::stereo().channels);
    }

    #[test]
    fn chan_unknown_standard_tag_sets_nb_channels_but_not_layout() {
        // Use a bogus tag with low 16 = 2 but not in table.
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0xDEAD_0002)); // unknown tag, 2 channels
        body.extend_from_slice(&be32(0));
        body.extend_from_slice(&be32(0));
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body.clone())));
        let mut layout = ChannelLayout {
            order: ChannelOrder::Unspec,
            nb_channels: 0,
            channels: Vec::new(),
        };
        parse_chan(&mut io, &mut layout, body.len() as u64).unwrap();
        // FFmpeg sets nb_channels from tag when unset, even if tag unknown.
        assert_eq!(layout.nb_channels, 2);
        assert!(layout.channels.is_empty());
    }

    #[test]
    fn chan_unknown_standard_tag_count_mismatch_ignored() {
        let mut body = Vec::new();
        body.extend_from_slice(&be32(0xDEAD_0006)); // unknown tag, 6 channels
        body.extend_from_slice(&be32(0));
        body.extend_from_slice(&be32(0));
        let mut io = BufferedIo::new(Box::new(CursorIo::new(body.clone())));
        let mut layout = ChannelLayout::stereo(); // nb_channels = 2
        parse_chan(&mut io, &mut layout, body.len() as u64).unwrap();
        // Mismatch: should not overwrite.
        assert_eq!(layout.nb_channels, 2);
        assert_eq!(layout.channels, ChannelLayout::stereo().channels);
    }

    fn id3v2_tag_with_title(title: &str) -> Vec<u8> {
        // Minimal ID3v2.3 tag with a single TIT2 frame.
        let mut frame_payload = Vec::new();
        frame_payload.push(0x03); // UTF-8 encoding
        frame_payload.extend_from_slice(title.as_bytes());

        let mut frame = Vec::new();
        frame.extend_from_slice(b"TIT2");
        frame.extend_from_slice(&(frame_payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&[0u8, 0u8]); // flags
        frame.extend_from_slice(&frame_payload);

        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3");
        tag.push(3); // version
        tag.push(0); // revision
        tag.push(0); // flags
        // syncsafe size
        let size = frame.len() as u32;
        tag.push(((size >> 21) & 0x7f) as u8);
        tag.push(((size >> 14) & 0x7f) as u8);
        tag.push(((size >> 7) & 0x7f) as u8);
        tag.push((size & 0x7f) as u8);
        tag.extend_from_slice(&frame);
        tag
    }

    fn id3v2_tag_with_chapter() -> Vec<u8> {
        // ID3v2.3 tag with a CHAP frame containing a TIT2 subframe.
        let title = b"Intro";
        let mut sub = Vec::new();
        // TIT2 subframe
        let mut sub_payload = Vec::new();
        sub_payload.push(0x03); // UTF-8
        sub_payload.extend_from_slice(title);
        sub.extend_from_slice(b"TIT2");
        sub.extend_from_slice(&(sub_payload.len() as u32).to_be_bytes());
        sub.extend_from_slice(&[0u8, 0u8]);
        sub.extend_from_slice(&sub_payload);

        let mut chap_payload = Vec::new();
        chap_payload.extend_from_slice(b"ch1\0"); // element id
        chap_payload.extend_from_slice(&0u32.to_be_bytes()); // start ms
        chap_payload.extend_from_slice(&1000u32.to_be_bytes()); // end ms
        chap_payload.extend_from_slice(&0xFFFF_FFFFu32.to_be_bytes()); // start offset
        chap_payload.extend_from_slice(&0xFFFF_FFFFu32.to_be_bytes()); // end offset
        chap_payload.extend_from_slice(&sub);

        let mut frame = Vec::new();
        frame.extend_from_slice(b"CHAP");
        frame.extend_from_slice(&(chap_payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&[0u8, 0u8]);
        frame.extend_from_slice(&chap_payload);

        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3");
        tag.push(3); // version 2.3
        tag.push(0);
        tag.push(0);
        let size = frame.len() as u32;
        tag.push(((size >> 21) & 0x7f) as u8);
        tag.push(((size >> 14) & 0x7f) as u8);
        tag.push(((size >> 7) & 0x7f) as u8);
        tag.push((size & 0x7f) as u8);
        tag.extend_from_slice(&frame);
        tag
    }

    #[test]
    fn odd_size_chan_then_ssnd_still_parses_packets() {
        // CHAN body with odd size (21 bytes) so IFF padding applies.
        // Must not desync SSND.
        let mut chan = Vec::new();
        chan.extend_from_slice(&be32(0x0001_0000)); // USE_BITMAP
        chan.extend_from_slice(&be32(0x4)); // mono (FC) mask
        chan.extend_from_slice(&be32(0)); // num_descr
        // body is 12 bytes now; make it odd by adding 1 extra byte
        chan.push(0xAA);
        assert_eq!(chan.len(), 13);
        let chan_chunk = {
            let mut out = Vec::new();
            out.extend_from_slice(b"CHAN");
            out.extend_from_slice(&be32(chan.len() as u32)); // odd size 13
            out.extend_from_slice(&chan);
            out.push(0); // padding byte
            out
        };

        let file = aiff_file(&[comm_chunk(8, 1, 16), chan_chunk, ssnd_chunk(8, 1, 16)]);
        let (header, packets) = demux_bytes_and_packets(&file).unwrap();
        assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 1);
        let total: usize = packets.iter().map(|p| p.data.size()).sum();
        assert_eq!(total, 16); // 8 frames * 1ch * 2 bytes
    }

    #[test]
    fn odd_size_id3_then_ssnd_still_parses_packets() {
        let mut id3 = id3v2_tag_with_title("Odd");
        // Make ID3 body odd-sized by appending one pad byte inside the chunk body
        // (ID3 parser will ignore extra bytes; chunk size becomes odd).
        id3.push(0x00);
        assert_eq!(id3.len() % 2, 1);
        let id3_chunk = {
            let mut out = Vec::new();
            out.extend_from_slice(b"ID3 ");
            out.extend_from_slice(&be32(id3.len() as u32));
            out.extend_from_slice(&id3);
            out.push(0); // IFF padding
            out
        };
        let file = aiff_file(&[comm_chunk(8, 1, 16), id3_chunk, ssnd_chunk(8, 1, 16)]);
        let (header, packets) = demux_bytes_and_packets(&file).unwrap();
        assert_eq!(header.metadata.get("title"), Some("Odd"));
        let total: usize = packets.iter().map(|p| p.data.size()).sum();
        assert_eq!(total, 16);
    }

    #[test]
    fn id3_chapter_extraction_end_to_end() {
        let id3 = id3v2_tag_with_chapter();
        let file = aiff_file(&[
            comm_chunk(8, 1, 16),
            chunk(b"ID3 ", &id3),
            ssnd_chunk(8, 1, 16),
        ]);
        let (header, _) = demux_bytes_and_packets(&file).unwrap();
        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        assert_eq!(header.chapters[0].start, 0);
        assert_eq!(header.chapters[0].end, 1000);
    }
}
