// Stream parameter probing for AAC.
//
// ADTS frames repeat the sample rate and channel configuration in every
// header, so a container that only names the codec (MPEG-TS) can be completed
// from the first packet. Mirrors the decoder-side parameter discovery that
// avformat_find_stream_info() performs in FFmpeg.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::stream_info::StreamInfoProbe;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;

use crate::adts::parse_adts_header_buf;

/// AAC stream info probe.
pub struct AacStreamInfoProbe;

impl StreamInfoProbe for AacStreamInfoProbe {
    fn codec_id(&self) -> CodecId {
        CodecId::Aac
    }

    fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool {
        if params.sample_rate > 0 && params.channel_layout.nb_channels > 0 {
            return false;
        }
        let Some(header) = parse_adts_header_buf(data) else {
            return false;
        };

        let mut changed = false;
        if params.sample_rate == 0 {
            params.sample_rate = header.sample_rate;
            changed = true;
        }
        if params.channel_layout.nb_channels == 0 && header.chan_config > 0 {
            params.channel_layout = match header.chan_config {
                1 => ChannelLayout::mono(),
                2 => ChannelLayout::stereo(),
                n => ChannelLayout::unspec(n as i32),
            };
            changed = true;
        }
        changed
    }
}

inventory::submit!(&AacStreamInfoProbe as &dyn StreamInfoProbe);

#[cfg(test)]
mod tests {
    use oxmpeg_core::media_type::MediaType;

    use super::*;

    /// ADTS header: AAC-LC, 44100 Hz, stereo, 7-byte frame.
    fn adts_header() -> [u8; 7] {
        [0xFF, 0xF1, 0x50, 0x80, 0x00, 0xE0, 0x00]
    }

    #[test]
    fn adts_packet_fills_sample_rate_and_channels() {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        assert!(AacStreamInfoProbe.probe(&mut params, &adts_header()));
        assert_eq!(params.sample_rate, 44100);
        assert_eq!(params.channel_layout.nb_channels, 2);
    }

    #[test]
    fn non_adts_packet_is_ignored() {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        assert!(!AacStreamInfoProbe.probe(&mut params, &[0x00, 0x01, 0x02]));
        assert_eq!(params.sample_rate, 0);
    }
}
