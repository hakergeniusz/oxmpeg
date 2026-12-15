#![forbid(unsafe_code)]
//! ADTS (AAC) muxer, translated from FFmpeg's `libavformat/adtsenc.c`.
//!
//! Every packet gets a 7-byte ADTS header (no CRC) followed by the raw AAC
//! access unit.  The header carries the MPEG-4 audio object type (profile),
//! the sampling frequency index, the channel configuration and the total
//! frame length, which is what raw AAC decoders (and the ADTS demuxer) need
//! to resynchronise.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::trace;

/// Size of a fixed ADTS header (`ADTS_HEADER_SIZE`).
pub const ADTS_HEADER_SIZE: usize = 7;

/// Maximum ADTS frame length the 13-bit field can express.
pub const ADTS_MAX_FRAME_BYTES: usize = (1 << 14) - 1;

/// `ff_mpeg4audio_sample_rates` (`libavcodec/mpeg4audio_sample_rates.c`).
pub const MPEG4_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Sampling frequency index for `rate`, if it is an MPEG-4 table rate.
pub fn sample_rate_index(rate: u32) -> Option<u8> {
    MPEG4_SAMPLE_RATES
        .iter()
        .position(|&r| r == rate)
        .map(|p| p as u8)
}

/// Map a channel layout to the ADTS channel configuration.
///
/// Explicit layouts matching a standard configuration (1-7) map to it;
/// explicit layouts without one (PCE layouts such as 5.1(side)) map to 0 so
/// the header does not claim a standard configuration the in-band PCE
/// contradicts.  Layouts with no channel list keep the plain channel-count
/// mapping, preserving re-muxing of streams whose layout was never resolved
/// beyond a count.
pub fn channel_config(layout: &oxmpeg_core::channel_layout::ChannelLayout) -> u8 {
    use oxmpeg_core::channel_layout::Channel;
    if !layout.channels.is_empty() {
        return match layout.channels.as_slice() {
            [Channel::FrontCenter] => 1,
            [Channel::FrontLeft, Channel::FrontRight] => 2,
            [
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
            ] => 3,
            [
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::BackCenter,
            ] => 4,
            [
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::BackLeft,
                Channel::BackRight,
            ] => 5,
            [
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::BackLeft,
                Channel::BackRight,
            ] => 6,
            [
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::BackLeft,
                Channel::BackRight,
                Channel::FrontLeftOfCenter,
                Channel::FrontRightOfCenter,
            ] => 7,
            _ => 0,
        };
    }
    match layout.nb_channels {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 5,
        6 => 6,
        8 => 7,
        n => n.clamp(0, 7) as u8,
    }
}

/// Write one ADTS header.
///
/// `profile` is the MPEG-4 audio object type minus one (1 for AAC-LC),
/// `frame_len` the total length including this header.
pub fn write_adts_header(
    out: &mut [u8; ADTS_HEADER_SIZE],
    profile: u8,
    sample_rate_index: u8,
    channel_config: u8,
    frame_len: usize,
) -> Result<()> {
    if frame_len > ADTS_MAX_FRAME_BYTES {
        return Err(Error::InvalidArgument);
    }
    let mut bits: u64 = 0;
    let mut n = 0u32;
    let mut put = |v: u32, len: u32| {
        bits = (bits << len) | v as u64;
        n += len;
    };
    put(0xfff, 12); // syncword
    put(0, 1); // ID: MPEG-4
    put(0, 2); // layer
    put(1, 1); // protection_absent
    put(profile as u32 & 0x3, 2); // profile_objecttype
    put(sample_rate_index as u32 & 0xf, 4);
    put(0, 1); // private_bit
    put(channel_config as u32 & 0x7, 3);
    put(0, 1); // original_copy
    put(0, 1); // home
    put(0, 1); // copyright_identification_bit
    put(0, 1); // copyright_identification_start
    put(frame_len as u32, 13); // aac_frame_length
    put(0x7ff, 11); // adts_buffer_fullness (VBR)
    put(0, 2); // number_of_raw_data_blocks_in_frame
    debug_assert_eq!(n, 56);
    out.copy_from_slice(&bits.to_be_bytes()[1..8]);
    Ok(())
}

/// ADTS muxer state.
#[derive(Default)]
pub struct AdtsMuxer {
    profile: u8,
    sample_rate_index: u8,
    channel_config: u8,
    initialized: bool,
}

impl AdtsMuxer {
    /// Create an ADTS muxer.
    pub fn new() -> Self {
        Self {
            profile: 1, // AAC-LC
            ..Self::default()
        }
    }

    fn init_from(&mut self, par: &CodecParameters) -> Result<()> {
        if par.codec_id != CodecId::Aac {
            return Err(Error::InvalidArgument);
        }
        let idx = sample_rate_index(par.sample_rate).ok_or(Error::InvalidArgument)?;
        self.sample_rate_index = idx;
        self.channel_config = channel_config(&par.channel_layout);
        self.profile = 1; // AAC-LC: object type 2 minus one
        self.initialized = true;
        trace!(
            sample_rate_index = self.sample_rate_index,
            channel_config = self.channel_config,
            "ADTS stream configured"
        );
        Ok(())
    }
}

impl Muxer for AdtsMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        self.init_from(&stream.codec_params)
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        if !self.initialized {
            return Err(Error::InvalidArgument);
        }
        let mut hdr = [0u8; ADTS_HEADER_SIZE];
        write_adts_header(
            &mut hdr,
            self.profile,
            self.sample_rate_index,
            self.channel_config,
            ADTS_HEADER_SIZE + data.len(),
        )?;
        io.write_bytes(&hdr)?;
        io.write_bytes(data)?;
        Ok(())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

/// Muxer factory registration, following the pattern of the other muxers.
struct AdtsMuxerFactory;

impl MuxerFactory for AdtsMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "adts",
            long_name: "ADTS AAC (Advanced Audio Coding)",
            extensions: "aac,adts",
            mime_types: "audio/aac",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::Aac,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AdtsMuxer::new()))
    }
}

inventory::submit!(&AdtsMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_aac::adts::parse_adts_header_buf;

    #[test]
    fn header_roundtrips_through_parser() {
        let mut hdr = [0u8; ADTS_HEADER_SIZE];
        write_adts_header(&mut hdr, 1, 4, 1, 7 + 100).unwrap();
        let parsed = parse_adts_header_buf(&hdr).expect("header parses");
        assert_eq!(parsed.object_type, 2);
        assert_eq!(parsed.sample_rate, 44100);
        assert_eq!(parsed.sampling_index, 4);
        assert_eq!(parsed.chan_config, 1);
        assert_eq!(parsed.frame_length, 107);
        assert!(parsed.crc_absent);
        assert_eq!(parsed.num_aac_frames, 1);
    }

    #[test]
    fn rejects_oversized_frame() {
        let mut hdr = [0u8; ADTS_HEADER_SIZE];
        assert!(write_adts_header(&mut hdr, 1, 4, 1, ADTS_MAX_FRAME_BYTES).is_ok());
        assert!(write_adts_header(&mut hdr, 1, 4, 1, ADTS_MAX_FRAME_BYTES + 1).is_err());
    }

    #[test]
    fn channel_config_maps_standard_and_pce_layouts() {
        use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
        assert_eq!(channel_config(&ChannelLayout::mono()), 1);
        assert_eq!(channel_config(&ChannelLayout::stereo()), 2);
        assert_eq!(channel_config(&ChannelLayout::surround_5_1()), 6);
        // 5.1(side) has no standard configuration: the PCE defines it.
        let side = ChannelLayout {
            order: ChannelOrder::Native,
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
        assert_eq!(channel_config(&side), 0);
        // Unresolved layouts keep the channel-count fallback.
        assert_eq!(channel_config(&ChannelLayout::unspec(6)), 6);
        assert_eq!(channel_config(&ChannelLayout::unspec(8)), 7);
    }

    #[test]
    fn sample_rate_index_table() {
        assert_eq!(sample_rate_index(44100), Some(4));
        assert_eq!(sample_rate_index(48000), Some(3));
        assert_eq!(sample_rate_index(12345), None);
    }
}
