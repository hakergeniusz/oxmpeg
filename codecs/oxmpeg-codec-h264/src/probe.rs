// Stream parameter probing for H.264.
//
// FFmpeg's avformat_find_stream_info() lets the h264 parser/decoder inspect
// packets when the container header does not describe the stream. A container
// header may only name the codec (MPEG-TS carries the codec id in the PMT and
// no SPS), a raw Annex B stream may begin with non-SPS NALs, and avcC
// extradata may be the only place the SPS appears. The probe walks the NAL
// units of each packet (Annex B or length-prefixed, selected from the
// extradata), parses the first SPS and fills the geometry and pixel format it
// describes.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::stream_info::StreamInfoProbe;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::pixel_format::PixelFormat;

use crate::decoder::pixel_format_for;
use crate::nal::{NalUnitType, split_annex_b, split_nalff};
use crate::sps::{Sps, parse_sps};

/// H.264 stream info probe.
pub struct H264StreamInfoProbe;

/// Copy the SPS geometry and pixel format into `params`.
/// Returns true when something changed.
fn apply_sps(params: &mut CodecParameters, sps: &Sps) -> bool {
    let width = sps.width();
    let height = sps.height();
    let pixel_format = pixel_format_for(sps.bit_depth_luma, sps.chroma_format_idc);
    let changed =
        params.width != width || params.height != height || params.pixel_format != pixel_format;
    params.width = width;
    params.height = height;
    params.pixel_format = pixel_format;
    changed
}

/// First SPS stored in avcC extradata (ISO/IEC 14496-15 5.3.3.1).
fn sps_from_avcc(extradata: &[u8]) -> Option<Sps> {
    if extradata.len() < 7 || extradata[0] != 1 {
        return None;
    }
    let mut pos = 5; // configurationVersion..lengthSizeMinusOne
    let num_sps = (extradata[pos] & 0x1f) as usize;
    pos += 1;
    for _ in 0..num_sps {
        if pos + 2 > extradata.len() {
            return None;
        }
        let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
        pos += 2;
        if pos + len > extradata.len() {
            return None;
        }
        // The record stores the complete NAL unit (header + EBSP payload);
        // reuse the Annex B splitter for header parsing and EPB removal.
        let mut annexb = Vec::with_capacity(4 + len);
        annexb.extend_from_slice(&[0, 0, 0, 1]);
        annexb.extend_from_slice(&extradata[pos..pos + len]);
        pos += len;
        if let Some(sps) = split_annex_b(&annexb)
            .into_iter()
            .find(|nalu| nalu.nal_type == NalUnitType::Sps)
            .and_then(|nalu| parse_sps(&nalu.data).ok())
        {
            return Some(sps);
        }
    }
    None
}

impl StreamInfoProbe for H264StreamInfoProbe {
    fn codec_id(&self) -> CodecId {
        CodecId::H264
    }

    fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool {
        if params.width > 0 && params.height > 0 && params.pixel_format != PixelFormat::None {
            return false;
        }

        let mut changed = false;
        if let Some(sps) = sps_from_avcc(&params.extradata) {
            changed |= apply_sps(params, &sps);
        }

        // avcC extradata means the packets are length-prefixed; anything else
        // is treated as an Annex B byte stream.
        let nals = if params.extradata.len() >= 5 && params.extradata[0] == 1 {
            let length_size = (params.extradata[4] & 3) + 1;
            split_nalff(data, length_size)
        } else {
            split_annex_b(data)
        };
        for nalu in nals {
            if nalu.nal_type != NalUnitType::Sps {
                continue;
            }
            if let Ok(sps) = parse_sps(&nalu.data) {
                changed |= apply_sps(params, &sps);
                break;
            }
        }
        changed
    }
}

inventory::submit!(&H264StreamInfoProbe as &dyn StreamInfoProbe);

#[cfg(test)]
mod tests {
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::pixel_format::PixelFormat;

    use super::*;

    /// Baseline 320x240 SPS payload (the hand-crafted vector from the
    /// `sps.rs` tests, without the NAL header).
    const SPS: &[u8] = &[0x42, 0x80, 0x1E, 0xF4, 0x0A, 0x0F, 0xC0];

    fn annex_b_sps() -> Vec<u8> {
        let mut data = vec![0, 0, 0, 1, 0x67];
        data.extend_from_slice(SPS);
        data
    }

    #[test]
    fn annex_b_packet_fills_geometry() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.pixel_format = PixelFormat::None;
        let mut packet = annex_b_sps();
        packet.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88]);

        assert!(H264StreamInfoProbe.probe(&mut params, &packet));
        assert_eq!(params.width, 320);
        assert_eq!(params.height, 240);
        assert_eq!(params.pixel_format, PixelFormat::Yuv420p);
    }

    #[test]
    fn avcc_extradata_fills_geometry_without_sps_in_packet() {
        let sps = annex_b_sps();
        let sps = &sps[4..]; // NAL header + payload
        let mut extradata = vec![1, 0x42, 0x80, 0x1E, 0xFF, 0xE1, 0, sps.len() as u8];
        extradata.extend_from_slice(sps);
        extradata.push(0); // num PPS

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.pixel_format = PixelFormat::None;
        params.extradata = extradata;

        // Length-prefixed slice NAL (lengthSizeMinusOne = 3), no SPS.
        let packet = [0u8, 0, 0, 2, 0x65, 0x88];
        assert!(H264StreamInfoProbe.probe(&mut params, &packet));
        assert_eq!(params.width, 320);
        assert_eq!(params.height, 240);
    }

    #[test]
    fn complete_parameters_are_left_alone() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 1920;
        params.height = 1080;
        params.pixel_format = PixelFormat::Yuv420p;

        assert!(!H264StreamInfoProbe.probe(&mut params, &annex_b_sps()));
        assert_eq!(params.width, 1920);
        assert_eq!(params.height, 1080);
    }
}
