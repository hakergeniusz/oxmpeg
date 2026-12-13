// Stream parameter probing for HEVC.
//
// FFmpeg's avformat_find_stream_info() lets the HEVC parser/decoder inspect
// packets when the container header does not describe the stream. The probe
// decodes the VPS/SPS/PPS carried by each packet (Annex B or hvcC
// length-prefixed, selected from the extradata), also consults the extradata
// itself, and fills the geometry and pixel format from the first SPS.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::stream_info::StreamInfoProbe;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::pixel_format::PixelFormat;

use crate::nal::annex_b_split;
use crate::ps::{ParamSets, is_hvcc};

/// HEVC stream info probe.
pub struct HevcStreamInfoProbe;

/// Visit each NAL unit of `data`.
///
/// `nal_length_size == 0` selects Annex B start-code splitting.
fn for_each_nal(data: &[u8], nal_length_size: usize, mut visit: impl FnMut(&[u8])) {
    if nal_length_size == 0 {
        for nal in annex_b_split(data) {
            visit(nal);
        }
        return;
    }
    let mut pos = 0usize;
    while pos + nal_length_size <= data.len() {
        let mut len = 0usize;
        for &b in &data[pos..pos + nal_length_size] {
            len = (len << 8) | b as usize;
        }
        pos += nal_length_size;
        if len == 0 || pos + len > data.len() {
            break;
        }
        visit(&data[pos..pos + len]);
        pos += len;
    }
}

impl StreamInfoProbe for HevcStreamInfoProbe {
    fn codec_id(&self) -> CodecId {
        CodecId::Hevc
    }

    fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool {
        if params.width > 0 && params.height > 0 && params.pixel_format != PixelFormat::None {
            return false;
        }

        let mut ps = ParamSets::new();
        if !params.extradata.is_empty() {
            let _ = ps.decode_extradata(&params.extradata);
        }
        let nal_length_size = if is_hvcc(&params.extradata) {
            (params.extradata[21] & 3) as usize + 1
        } else {
            0
        };
        for_each_nal(data, nal_length_size, |nal| {
            // A truncated or unknown NAL must not discard the parameter sets
            // decoded before it.
            let _ = ps.decode_nal(nal);
        });

        let Some(sps) = ps.sps_list.iter().flatten().next() else {
            return false;
        };
        let width = sps.cropped_width();
        let height = sps.cropped_height();
        let pixel_format = sps.pix_fmt.unwrap_or(params.pixel_format);
        let changed =
            params.width != width || params.height != height || params.pixel_format != pixel_format;
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        changed
    }
}

inventory::submit!(&HevcStreamInfoProbe as &dyn StreamInfoProbe);
