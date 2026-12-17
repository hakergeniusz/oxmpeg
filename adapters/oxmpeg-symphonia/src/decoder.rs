use std::collections::VecDeque;

use symphonia::core::codecs::audio::{
    AudioCodecParameters, AudioDecoder, AudioDecoderOptions as SymphoniaDecoderOptions,
};
use symphonia::core::packet::Packet as SymphoniaPacket;
use symphonia::core::units::{Duration as SymphoniaDuration, Timestamp as SymphoniaTimestamp};

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketSideDataType};

use crate::codec_map::oxmpeg_to_symphonia;
use crate::error::from_symphonia;
use crate::sample_format::audio_buffer_to_frame;

/// Convert FFmpeg-style Xiph-laced Vorbis extradata (count byte, lacing
/// lengths for the first two headers, then all three headers concatenated)
/// into the raw `ident || setup` byte stream symphonia's Vorbis decoder
/// expects as `extra_data` (it reads the ident header first and requires the
/// setup header to follow immediately; the comment header is skipped).
///
/// If the data does not look like Xiph-laced extradata it is returned
/// unchanged.
fn vorbis_extradata_for_symphonia(ed: &[u8]) -> Vec<u8> {
    // FFmpeg's vorbis extradata starts with 2 (three headers) followed by
    // lacing values for the ident and comment headers.
    if ed.len() < 4 || ed[0] != 2 {
        return ed.to_vec();
    }
    let mut pos = 1usize;
    let mut lens = [0usize; 2];
    for slot in 0..2 {
        loop {
            if pos >= ed.len() {
                return ed.to_vec();
            }
            let b = ed[pos];
            pos += 1;
            lens[slot] += b as usize;
            if b < 255 {
                break;
            }
        }
    }
    let headers_start = pos;
    let len1 = lens[0];
    let len2 = lens[1];
    let len3 = ed.len().saturating_sub(headers_start + len1 + len2);
    if headers_start + len1 + len2 + len3 != ed.len() {
        return ed.to_vec();
    }
    let ident = &ed[headers_start..headers_start + len1];
    let setup = &ed[headers_start + len1 + len2..];
    // Sanity: ident must be a Vorbis identification header.
    if ident.len() < 7 || ident[0] != 1 || &ident[1..7] != b"vorbis" {
        return ed.to_vec();
    }
    let mut out = Vec::with_capacity(ident.len() + setup.len());
    out.extend_from_slice(ident);
    out.extend_from_slice(setup);
    out
}

/// Check if a codec ID is a PCM or ADPCM variant (these require
/// `max_frames_per_packet` to be set on symphonia's CodecParameters).
fn is_pcm_or_adpcm(id: CodecId) -> bool {
    matches!(
        id,
        CodecId::PcmS16le
            | CodecId::PcmS16be
            | CodecId::PcmS24le
            | CodecId::PcmS24be
            | CodecId::PcmS32le
            | CodecId::PcmS32be
            | CodecId::PcmU8
            | CodecId::PcmU16le
            | CodecId::PcmU16be
            | CodecId::PcmU24le
            | CodecId::PcmU24be
            | CodecId::PcmU32le
            | CodecId::PcmU32be
            | CodecId::PcmF32le
            | CodecId::PcmF32be
            | CodecId::PcmF64le
            | CodecId::PcmF64be
            | CodecId::PcmAlaw
            | CodecId::PcmMulaw
            | CodecId::AdpcmMs
            | CodecId::AdpcmImaWav
    )
}

/// Effective gapless trim for a packet: the explicit `trim_start`/`trim_end`
/// fields when set, otherwise the FFmpeg-compatible `SkipSamples` side data
/// (four-byte little-endian start and end counts) that demuxers such as Ogg
/// emit without filling the convenience fields.
pub(crate) fn packet_trim(pkt: &Packet) -> (u32, u32) {
    let mut trim_start = pkt.trim_start;
    let mut trim_end = pkt.trim_end;
    if (trim_start == 0 || trim_end == 0)
        && let Some(side) = pkt
            .side_data
            .iter()
            .find(|side| side.data_type == PacketSideDataType::SkipSamples && side.data.len() >= 8)
    {
        if trim_start == 0 {
            trim_start =
                u32::from_le_bytes([side.data[0], side.data[1], side.data[2], side.data[3]]);
        }
        if trim_end == 0 {
            trim_end = u32::from_le_bytes([side.data[4], side.data[5], side.data[6], side.data[7]]);
        }
    }
    (trim_start, trim_end)
}

/// Trim samples from the start and/or end of an audio frame for gapless playback.
///
/// This removes encoder delay (trim_start) and padding (trim_end) samples from
/// the decoded audio data, adjusting nb_samples, duration, PTS, and plane buffers.
pub(crate) fn trim_frame(mut frame: Frame, trim_start: usize, trim_end: usize) -> Result<Frame> {
    if let FrameData::Audio(ref mut audio) = frame.data {
        let nb_channels = audio.channel_layout.nb_channels.max(1) as usize;
        let bytes_per_sample = audio.format.bytes_per_sample();
        let total_samples = audio.nb_samples as usize;

        let new_start = trim_start.min(total_samples);
        // FFmpeg's discard_samples() only applies discard_padding when it does
        // not exceed the frame's original sample count.
        let trim_end = if trim_end > total_samples {
            0
        } else {
            trim_end
        };
        let new_end = total_samples.saturating_sub(trim_end).max(new_start);
        let new_nb_samples = new_end - new_start;

        if new_nb_samples == 0 {
            audio.nb_samples = 0;
            audio.planes.clear();
            frame.duration = 0;
            return Ok(frame);
        }

        let frame_size = nb_channels * bytes_per_sample;
        let start_byte = new_start * frame_size;
        let end_byte = new_end * frame_size;

        for plane in &mut audio.planes {
            let data = plane.buffer.data();
            let actual_end = end_byte.min(data.len());
            let trimmed = data[start_byte..actual_end].to_vec();
            plane.buffer = Buffer::from_slice(&trimmed);
            plane.offset = 0;
            plane.linesize = trimmed.len();
        }

        audio.nb_samples = new_nb_samples as u32;
        frame.duration = new_nb_samples as i64;

        // Note: PTS is NOT adjusted here. When trim comes from symphonia's
        // gapless mode (MP3, OGG), the packet TS is already adjusted.
        // When trim comes from iTunSMPB (AAC), the demuxer adjusts the
        // packet PTS directly.
    }
    Ok(frame)
}

/// Symphonia decoder wrapper — implements oxmpeg's Decoder trait using
/// a symphonia decoder underneath.
struct SymphoniaDecoderWrapper {
    inner: Box<dyn AudioDecoder>,
    pending_packets: VecDeque<Packet>,
    drained: bool,
    sample_rate: u32,
    channel_layout: ChannelLayout,
    codec_descriptor: CodecDescriptor,
    /// Track number to use in symphonia packets (always 0 for single-stream).
    track_id: u32,
}

impl SymphoniaDecoderWrapper {
    fn new(params: CodecParameters, track_id: u32) -> Result<Self> {
        let symphonia_codec = oxmpeg_to_symphonia(params.codec_id);

        // Build a symphonia AudioCodecParameters
        let mut sp = AudioCodecParameters::new();
        sp.for_codec(symphonia_codec)
            .with_sample_rate(params.sample_rate);

        if params.channel_layout.nb_channels > 0 {
            let channels = crate::channel_layout::layout_to_channels(&params.channel_layout);
            sp.with_channels(channels);
        }

        if !params.extradata.is_empty() {
            let extradata = if params.codec_id == CodecId::Vorbis {
                vorbis_extradata_for_symphonia(&params.extradata)
            } else {
                params.extradata.clone()
            };
            sp.with_extra_data(extradata.into());
        }

        if params.bits_per_coded_sample > 0 {
            sp.with_bits_per_coded_sample(params.bits_per_coded_sample);
        }

        if params.bits_per_raw_sample > 0 {
            sp.with_bits_per_sample(params.bits_per_raw_sample);
        }

        // PCM and ADPCM codecs require max_frames_per_packet to be set. It must
        // be at least the demuxer's packet size: FFmpeg's ff_pcm_default_packet_size
        // emits up to 8192 samples for common PCM rates, and a native demuxer can
        // deliver those whole. 1152 silently dropped the tail of such packets.
        if is_pcm_or_adpcm(params.codec_id) {
            sp.with_max_frames_per_packet(1 << 16);
        }

        // Keep symphonia's gapless handling enabled: the 0.5 decoders (Vorbis,
        // MP3) trimmed packets internally and the first packet was silenced,
        // and this adapter additionally applies the packet trim fields in
        // receive_frame. Gapless=false would make the Vorbis decoder emit an
        // extra first block that 0.5 never produced.
        let opts = SymphoniaDecoderOptions::default();

        let registry = symphonia::default::get_codecs();
        let inner = registry
            .make_audio_decoder(&sp, &opts)
            .map_err(from_symphonia)?;

        Ok(Self {
            inner,
            pending_packets: VecDeque::new(),
            drained: false,
            sample_rate: params.sample_rate,
            channel_layout: params.channel_layout,
            codec_descriptor: CodecDescriptor {
                id: params.codec_id,
                media_type: MediaType::Audio,
                name: params.codec_id.name(),
                long_name: "Symphonia audio decoder",
                properties: CodecProperties::empty(),
                profiles: &[],
            },
            track_id,
        })
    }
}

impl Decoder for SymphoniaDecoderWrapper {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                self.pending_packets.push_back(pkt.clone());
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            let Some(pkt) = self.pending_packets.pop_front() else {
                return if self.drained {
                    Err(Error::Eof)
                } else {
                    Err(Error::Again)
                };
            };

            // Convert oxmpeg Packet to symphonia Packet
            let data = pkt.data.data().to_vec();
            let sym_pkt = SymphoniaPacket::new(
                self.track_id,
                SymphoniaTimestamp::new(pkt.pts),
                SymphoniaDuration::new(pkt.duration as u64),
                data,
            );

            let decoded = self.inner.decode(&sym_pkt).map_err(from_symphonia)?;

            // Update channel layout from decoded output if not yet known.
            // Some codecs (AAC) determine channels from the bitstream, not
            // from container metadata.
            let spec = decoded.spec();
            if self.channel_layout.nb_channels == 0 && spec.channels().count() > 0 {
                self.channel_layout = crate::channel_layout::channels_to_layout(
                    spec.channels(),
                    spec.channels().count(),
                );
            }

            let mut frame = audio_buffer_to_frame(
                &decoded,
                self.sample_rate,
                self.channel_layout.clone(),
                pkt.pts,
            )?;

            // Apply gapless trim if the packet carries trim information.
            // The native Ogg demuxer exposes the EOS granulepos trimming as
            // SkipSamples side data, so read both sources.
            let (trim_start, trim_end) = packet_trim(&pkt);
            if trim_start > 0 || trim_end > 0 {
                frame = trim_frame(frame, trim_start as usize, trim_end as usize)?;
                // FFmpeg's discard_samples() drops a frame whose samples were
                // all trimmed; keep draining instead of returning an empty one.
                if frame.audio().is_some_and(|audio| audio.nb_samples == 0) {
                    continue;
                }
            }

            return Ok(frame);
        }
    }

    fn flush(&mut self) {
        self.inner.reset();
        self.pending_packets.clear();
        self.drained = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

// --- Factory registration macro ---

macro_rules! register_symphonia_decoder {
    ($factory_name:ident, $codec_id:expr, $name:expr, $long_name:expr, $props:expr) => {
        register_symphonia_decoder_pri!($factory_name, $codec_id, $name, $long_name, $props, 50);
    };
}

macro_rules! register_symphonia_decoder_pri {
    ($factory_name:ident, $codec_id:expr, $name:expr, $long_name:expr, $props:expr, $pri:expr) => {
        struct $factory_name;

        impl DecoderFactory for $factory_name {
            fn descriptor(&self) -> &DecoderDescriptor {
                static DESC: DecoderDescriptor = DecoderDescriptor {
                    codec_id: $codec_id,
                    name: $name,
                    long_name: $long_name,
                    media_type: MediaType::Audio,
                    capabilities: CodecCapabilities::empty(),
                    properties: $props,
                    priority: $pri,
                };
                &DESC
            }

            fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
                Ok(Box::new(SymphoniaDecoderWrapper::new(params, 0)?))
            }
        }

        inventory::submit!(&$factory_name as &dyn DecoderFactory);
    };
}

// Lossless codecs
register_symphonia_decoder!(
    SymphoniaFlacDecoderFactory,
    CodecId::Flac,
    "flac_symphonia",
    "FLAC (Free Lossless Audio Codec) [symphonia]",
    CodecProperties::LOSSLESS
);
register_symphonia_decoder!(
    SymphoniaAlacDecoderFactory,
    CodecId::Alac,
    "alac_symphonia",
    "ALAC (Apple Lossless Audio Codec) [symphonia]",
    CodecProperties::LOSSLESS
);
register_symphonia_decoder!(
    SymphoniaWavPackDecoderFactory,
    CodecId::WavPack,
    "wavpack_symphonia",
    "WavPack [symphonia]",
    CodecProperties::LOSSLESS
);

// Lossy codecs
register_symphonia_decoder!(
    SymphoniaMp1DecoderFactory,
    CodecId::Mp1,
    "mp1_symphonia",
    "MP1 (MPEG audio layer 1) [symphonia]",
    CodecProperties::LOSSY
);
register_symphonia_decoder!(
    SymphoniaMp2DecoderFactory,
    CodecId::Mp2,
    "mp2_symphonia",
    "MP2 (MPEG audio layer 2) [symphonia]",
    CodecProperties::LOSSY
);
register_symphonia_decoder!(
    SymphoniaMp3DecoderFactory,
    CodecId::Mp3,
    "mp3_symphonia",
    "MP3 (MPEG audio layer 3) [symphonia]",
    CodecProperties::LOSSY
);
register_symphonia_decoder!(
    SymphoniaAacDecoderFactory,
    CodecId::Aac,
    "aac_symphonia",
    "AAC (Advanced Audio Coding) [symphonia]",
    CodecProperties::LOSSY
);
register_symphonia_decoder!(
    SymphoniaVorbisDecoderFactory,
    CodecId::Vorbis,
    "vorbis_symphonia",
    "Vorbis [symphonia]",
    CodecProperties::LOSSY
);

// ADPCM
register_symphonia_decoder!(
    SymphoniaAdpcmImaWavDecoderFactory,
    CodecId::AdpcmImaWav,
    "adpcm_ima_wav_symphonia",
    "ADPCM IMA WAV [symphonia]",
    CodecProperties::LOSSY
);
register_symphonia_decoder!(
    SymphoniaAdpcmMsDecoderFactory,
    CodecId::AdpcmMs,
    "adpcm_ms_symphonia",
    "ADPCM Microsoft [symphonia]",
    CodecProperties::LOSSY
);

// PCM decoders — replace native implementations with symphonia (priority 100)
register_symphonia_decoder_pri!(
    SymphoniaPcmS16leFactory,
    CodecId::PcmS16le,
    "pcm_s16le",
    "PCM signed 16-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmS16beFactory,
    CodecId::PcmS16be,
    "pcm_s16be",
    "PCM signed 16-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU8Factory,
    CodecId::PcmU8,
    "pcm_u8",
    "PCM unsigned 8-bit [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU16leFactory,
    CodecId::PcmU16le,
    "pcm_u16le",
    "PCM unsigned 16-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU16beFactory,
    CodecId::PcmU16be,
    "pcm_u16be",
    "PCM unsigned 16-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmS32leFactory,
    CodecId::PcmS32le,
    "pcm_s32le",
    "PCM signed 32-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmS32beFactory,
    CodecId::PcmS32be,
    "pcm_s32be",
    "PCM signed 32-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU32leFactory,
    CodecId::PcmU32le,
    "pcm_u32le",
    "PCM unsigned 32-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU32beFactory,
    CodecId::PcmU32be,
    "pcm_u32be",
    "PCM unsigned 32-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmS24leFactory,
    CodecId::PcmS24le,
    "pcm_s24le",
    "PCM signed 24-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmS24beFactory,
    CodecId::PcmS24be,
    "pcm_s24be",
    "PCM signed 24-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU24leFactory,
    CodecId::PcmU24le,
    "pcm_u24le",
    "PCM unsigned 24-bit little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmU24beFactory,
    CodecId::PcmU24be,
    "pcm_u24be",
    "PCM unsigned 24-bit big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmF32leFactory,
    CodecId::PcmF32le,
    "pcm_f32le",
    "PCM 32-bit float little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmF32beFactory,
    CodecId::PcmF32be,
    "pcm_f32be",
    "PCM 32-bit float big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmF64leFactory,
    CodecId::PcmF64le,
    "pcm_f64le",
    "PCM 64-bit float little-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);
register_symphonia_decoder_pri!(
    SymphoniaPcmF64beFactory,
    CodecId::PcmF64be,
    "pcm_f64be",
    "PCM 64-bit float big-endian [symphonia]",
    CodecProperties::LOSSLESS,
    100
);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::packet::PacketSideData;

    #[test]
    fn packet_trim_reads_skip_samples_side_data() {
        let mut pkt = Packet::new();
        let data = [11u32.to_le_bytes(), 52u32.to_le_bytes()]
            .iter()
            .flatten()
            .copied()
            .chain([0, 0])
            .collect();
        pkt.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data,
        });
        assert_eq!(packet_trim(&pkt), (11, 52));
    }

    #[test]
    fn packet_trim_prefers_explicit_fields() {
        let mut pkt = Packet::new();
        pkt.trim_start = 3;
        pkt.trim_end = 7;
        let data = [11u32.to_le_bytes(), 52u32.to_le_bytes()]
            .iter()
            .flatten()
            .copied()
            .chain([0, 0])
            .collect();
        pkt.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data,
        });
        assert_eq!(packet_trim(&pkt), (3, 7));
    }

    #[test]
    fn packet_trim_ignores_short_or_unrelated_side_data() {
        let mut pkt = Packet::new();
        pkt.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data: vec![1, 2, 3],
        });
        pkt.side_data.push(PacketSideData {
            data_type: PacketSideDataType::NewExtradata,
            data: [11u32.to_le_bytes(), 52u32.to_le_bytes()].concat(),
        });
        assert_eq!(packet_trim(&pkt), (0, 0));
    }
}
