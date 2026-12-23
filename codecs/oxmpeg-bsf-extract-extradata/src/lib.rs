#![forbid(unsafe_code)]
//! Extract parameter sets from H.264 Annex B packets.
//!
//! FFmpeg reference: `libavcodec/bsf/extract_extradata.c`
//! (`extract_extradata_h2645` over `ff_h2645_packet_split`).
//!
//! Every SPS/PPS NAL unit found in a packet is copied into
//! `AV_PKT_DATA_NEW_EXTRADATA` side data, each preceded by a four-byte Annex B
//! start code, so muxers can build their codec configuration record. With
//! `remove=1` the parameter sets are stripped from the packet as well, exactly
//! like the reference filter's `remove` option.
//!
//! Only the H.264 branch is implemented; the FFmpeg filter also covers AV1,
//! HEVC, VVC, MPEG-1/2/4, VC-1, AVS2/3, CAVS and LCEVC.

use oxmpeg_codec::bitstream_filter::{
    BitstreamFilter, BitstreamFilterDescriptor, BitstreamFilterFactory,
};
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

// libavcodec/h264.h: enum H264NALUnitType.
const H264_NAL_SPS: u8 = 7;
const H264_NAL_PPS: u8 = 8;

/// Mask selecting `nal_unit_type` from the H.264 NAL header byte.
const NAL_TYPE_MASK: u8 = 0x1f;

/// One NAL unit located in the input packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Nal {
    /// Offset of the NAL payload (start code excluded) in the packet.
    start: usize,
    /// Payload length in bytes, emulation prevention bytes included.
    /// Corresponds to `H2645NAL.raw_size`.
    len: usize,
    /// `nal_unit_type` from the NAL header.
    typ: u8,
}

/// `find_next_start_code()`: offset just past the next `00 00 01`, or the end
/// of the buffer when there is none.
///
/// The strict `i + 3 < len` bound matches the C loop, which cannot see a start
/// code occupying the last three bytes of the buffer.
fn find_next_start_code(buf: &[u8]) -> usize {
    if buf.len() <= 3 {
        return buf.len();
    }
    let mut i = 0;
    while i + 3 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// Raw NAL length as computed by `ff_h2645_extract_rbsp()`.
///
/// The slow path stops at the first `00 00 01`; the zeros that precede it have
/// already been copied into the NAL, so the consumed length is the offset of
/// that start code (saturating at 0 when the NAL begins with one). Without a
/// following start code the whole remainder is consumed. Emulation
/// prevention sequences do not change the raw index arithmetic.
fn raw_nal_size(data: &[u8]) -> usize {
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            // `i` is the first zero of the start code. The slow path has
            // already copied the zeros before `00 00 01` into the NAL, so the
            // consumed length is exactly `i`.
            return i;
        }
        i += 1;
    }
    data.len()
}

/// Remove emulation prevention bytes (`00 00 03` -> `00 00`).
fn ebsp_to_rbsp(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if i + 2 < raw.len() && raw[i] == 0 && raw[i + 1] == 0 && raw[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    out
}

/// NAL type, or `None` when `ff_h2645_packet_split()` would discard the NAL.
///
/// A NAL whose RBSP is empty after trailing-zero removal has `size_bits == 0`
/// and is skipped; a set `forbidden_zero_bit` makes `h264_parse_nal_header()`
/// fail and is skipped too.
fn nal_type(raw: &[u8]) -> Option<u8> {
    let rbsp = ebsp_to_rbsp(raw);
    // get_bit_length(): trailing zero bytes carry no bits.
    rbsp.iter().rposition(|&b| b != 0)?;
    let header = rbsp[0];
    if header & 0x80 != 0 {
        return None;
    }
    Some(header & NAL_TYPE_MASK)
}

/// Split an Annex B packet the way `ff_h2645_packet_split()` does for H.264.
///
/// Leading garbage before the first start code is skipped, NALs are kept with
/// their raw (escaped) payload, and trailing bytes shorter than a start code
/// are dropped.
fn split_annex_b(data: &[u8]) -> Result<Vec<Nal>> {
    let mut nals = Vec::new();
    let mut pos = 0usize;
    while data.len() - pos >= 4 {
        pos += find_next_start_code(&data[pos..]);
        if pos >= data.len() {
            // No more start codes. FFmpeg errors only when nothing was found.
            return if nals.is_empty() {
                Err(Error::InvalidData)
            } else {
                Ok(nals)
            };
        }
        let len = raw_nal_size(&data[pos..]);
        if let Some(typ) = nal_type(&data[pos..pos + len]) {
            nals.push(Nal {
                start: pos,
                len,
                typ,
            });
        }
        pos += len;
    }
    Ok(nals)
}

/// `ff_h2645_unit_requires_zero_byte()` for H.264.
fn requires_zero_byte(typ: u8, nal_index: usize) -> bool {
    nal_index == 0 || typ == H264_NAL_SPS || typ == H264_NAL_PPS
}

/// Whether a NAL type belongs in the extracted extradata.
fn is_extradata_nal(typ: u8) -> bool {
    typ == H264_NAL_SPS || typ == H264_NAL_PPS
}

/// H.264 `extract_extradata` bitstream filter state.
///
/// Matches FFmpeg's `ExtractExtradataContext` for the H.264 branch.
#[derive(Debug, Clone, Default)]
pub struct ExtractExtradata {
    /// `remove` option: strip the parameter sets from the packet.
    remove: bool,
}

impl ExtractExtradata {
    /// Create a filter with FFmpeg's defaults (`remove = 0`): the packet is
    /// left untouched and only the side data is added.
    pub fn new() -> Self {
        Self { remove: false }
    }

    /// Create a filter with an explicit `remove` value.
    pub fn with_remove(remove: bool) -> Self {
        Self { remove }
    }

    /// Whether the parameter sets are stripped from the packet.
    pub fn remove(&self) -> bool {
        self.remove
    }
}

impl BitstreamFilter for ExtractExtradata {
    fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
        let data = packet.data.data();
        let nals = split_annex_b(data)?;

        let mut extradata = Vec::new();
        let mut has_sps = false;
        let mut filtered_size = 0usize;
        let mut filtered_nb_nals = 0usize;
        for nal in &nals {
            if is_extradata_nal(nal.typ) {
                extradata.extend_from_slice(&1u32.to_be_bytes()); // start code
                extradata.extend_from_slice(&data[nal.start..nal.start + nal.len]);
                has_sps |= nal.typ == H264_NAL_SPS;
            } else {
                filtered_size +=
                    nal.len + 3 + usize::from(requires_zero_byte(nal.typ, filtered_nb_nals));
                filtered_nb_nals += 1;
            }
        }

        let mut out = packet.clone();
        // FFmpeg requires an SPS before emitting anything: PPS-only packets
        // carry no usable configuration.
        if extradata.is_empty() || !has_sps {
            return Ok(vec![out]);
        }

        if self.remove {
            let mut filtered = Vec::with_capacity(filtered_size);
            let mut nal_index = 0usize;
            for nal in &nals {
                if is_extradata_nal(nal.typ) {
                    continue;
                }
                if requires_zero_byte(nal.typ, nal_index) {
                    filtered.push(0); // zero_byte
                }
                nal_index += 1;
                filtered.extend_from_slice(&[0, 0, 1]); // start code
                filtered.extend_from_slice(&data[nal.start..nal.start + nal.len]);
            }
            debug_assert_eq!(filtered.len(), filtered_size);
            out.data = Buffer::from_slice(&filtered);
        }

        out.side_data.push(PacketSideData {
            data_type: PacketSideDataType::NewExtradata,
            data: extradata,
        });
        Ok(vec![out])
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        // Nothing is buffered between packets, matching the C filter's
        // missing flush callback.
        Ok(Vec::new())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "remove" => match value {
                "0" => {
                    self.remove = false;
                    Ok(())
                }
                "1" => {
                    self.remove = true;
                    Ok(())
                }
                _ => Err(Error::InvalidArgument),
            },
            _ => Err(Error::OptionNotFound),
        }
    }

    fn set_parameters(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::H264 {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }
}

struct ExtractExtradataFactory;

static DESCRIPTOR: BitstreamFilterDescriptor = BitstreamFilterDescriptor {
    name: "extract_extradata",
    long_name: "Extract extradata from H.264 bitstream",
    codec_id: CodecId::H264,
    priority: 50,
};

impl BitstreamFilterFactory for ExtractExtradataFactory {
    fn descriptor(&self) -> &BitstreamFilterDescriptor {
        &DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn BitstreamFilter>> {
        Ok(Box::new(ExtractExtradata::new()))
    }
}

inventory::submit!(&ExtractExtradataFactory as &'static dyn BitstreamFilterFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_codec::bitstream_filter::{
        create_initialized_bitstream_filter, find_bitstream_filter, find_bitstream_filter_for,
    };
    use oxmpeg_core::media_type::MediaType;

    use super::*;

    fn pkt(data: &[u8]) -> Packet {
        Packet::from_slice(data)
    }

    fn new_extradata(packets: &[Packet]) -> Option<&[u8]> {
        packets
            .iter()
            .flat_map(|p| &p.side_data)
            .find(|sd| sd.data_type == PacketSideDataType::NewExtradata)
            .map(|sd| sd.data.as_slice())
    }

    const SPS: &[u8] = &[0x67, 0x64, 0x00, 0x1e, 0xac, 0xd9];
    const PPS: &[u8] = &[0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
    const IDR: &[u8] = &[0x65, 0x88, 0x84, 0x00, 0x21];

    /// Three-byte start codes: with no extra zero before the next start code
    /// a NAL's raw size is exactly its length.
    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for nal in nals {
            out.extend_from_slice(&[0, 0, 1]);
            out.extend_from_slice(nal);
        }
        out
    }

    #[test]
    fn extracts_sps_and_pps_as_side_data() {
        let data = annexb(&[SPS, PPS, IDR]);
        let out = ExtractExtradata::new().filter(&pkt(&data)).unwrap();
        assert_eq!(out.len(), 1);

        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(SPS);
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(PPS);
        assert_eq!(new_extradata(&out), Some(expected.as_slice()));

        // Default `remove = 0`: the packet itself is untouched.
        assert_eq!(out[0].data.data(), data.as_slice());
    }

    #[test]
    fn remove_strips_parameter_sets_and_writes_annexb_start_codes() {
        let data = annexb(&[SPS, PPS, IDR]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        assert!(new_extradata(&out).is_some());

        // The IDR is the first written NAL, so it gets a zero byte plus the
        // three-byte start code.
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(IDR);
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn remove_keeps_non_parameter_set_nals_in_order() {
        let sei = [0x06, 0x05, 0x01];
        let data = annexb(&[IDR, &sei]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        // No SPS/PPS at all: nothing to extract, nothing removed.
        assert!(new_extradata(&out).is_none());
        assert_eq!(out[0].data.data(), data.as_slice());

        let data = annexb(&[SPS, IDR, &sei]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(IDR);
        expected.extend_from_slice(&[0, 0, 1]);
        expected.extend_from_slice(&sei);
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn four_byte_start_code_leaves_a_trailing_zero_in_the_nal() {
        // ff_h2645_extract_rbsp() stops at the first zero of `00 00 01`; with
        // a four-byte start code the extra zero is part of the raw NAL.
        let mut data = Vec::new();
        data.extend_from_slice(&[0, 0, 0, 1, 0x65, 0xaa, 0xbb]);
        data.extend_from_slice(&[0, 0, 0, 1, 0x06, 0xcc]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        // Nothing was extracted (no SPS), so the packet is returned as-is.
        assert_eq!(out[0].data.data(), data.as_slice());

        // With an SPS in front, the rebuilt stream shows the preserved zero:
        // IDR raw data is `65 aa bb 00`, then the next start code.
        let mut data = Vec::new();
        data.extend_from_slice(&[0, 0, 0, 1]);
        data.extend_from_slice(SPS);
        data.extend_from_slice(&[0, 0, 0, 1, 0x65, 0xaa, 0xbb]);
        data.extend_from_slice(&[0, 0, 0, 1, 0x06, 0xcc]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        let expected = [
            0, 0, 0, 1, 0x65, 0xaa, 0xbb, 0x00, // zero kept from the 4-byte start code
            0, 0, 1, 0x06, 0xcc,
        ];
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn pps_without_sps_extracts_nothing() {
        let data = annexb(&[PPS, IDR]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        assert!(new_extradata(&out).is_none());
        assert_eq!(out[0].data.data(), data.as_slice());
    }

    #[test]
    fn escaped_bytes_do_not_end_the_nal() {
        // `00 00 03 01` is an emulation prevention sequence, not a start code.
        let slice = [0x65, 0x00, 0x00, 0x03, 0x01, 0xaa];
        let data = annexb(&[SPS, &slice]);
        let out = ExtractExtradata::with_remove(true)
            .filter(&pkt(&data))
            .unwrap();
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(&slice);
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn invalid_and_short_packets() {
        // Too short to contain a start code: ff_h2645_packet_split returns 0.
        let out = ExtractExtradata::new()
            .filter(&pkt(&[0x65, 0x88, 0x84]))
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), &[0x65, 0x88, 0x84]);

        // Four or more bytes without any start code is AVERROR_INVALIDDATA.
        assert_eq!(
            ExtractExtradata::new()
                .filter(&pkt(&[0x65, 0x88, 0x84, 0x00]))
                .err(),
            Some(Error::InvalidData)
        );

        // A lone start code has no NAL after it.
        assert_eq!(
            ExtractExtradata::new().filter(&pkt(&[0, 0, 0, 1])).err(),
            Some(Error::InvalidData)
        );
    }

    #[test]
    fn forbidden_bit_and_empty_nals_are_skipped() {
        let bad = [0xe5, 0xaa]; // forbidden_zero_bit set
        let empty = [0x00, 0x00];
        let data = annexb(&[&bad, &empty, SPS, IDR]);
        let out = ExtractExtradata::new().filter(&pkt(&data)).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(SPS);
        assert_eq!(new_extradata(&out), Some(expected.as_slice()));
    }

    #[test]
    fn leading_garbage_is_skipped() {
        let mut data = vec![0xde, 0xad, 0xbe, 0xef];
        data.extend_from_slice(&annexb(&[SPS, IDR]));
        let out = ExtractExtradata::new().filter(&pkt(&data)).unwrap();
        assert!(new_extradata(&out).is_some());
    }

    #[test]
    fn options_and_parameters() {
        let mut bsf = ExtractExtradata::new();
        assert!(!bsf.remove());
        bsf.set_option("remove", "1").unwrap();
        assert!(bsf.remove());
        bsf.set_option("remove", "0").unwrap();
        assert!(!bsf.remove());
        assert_eq!(bsf.set_option("remove", "2"), Err(Error::InvalidArgument));
        assert_eq!(bsf.set_option("nope", "1"), Err(Error::OptionNotFound));

        let h264 = CodecParameters::new(CodecId::H264, MediaType::Video);
        assert!(bsf.set_parameters(&h264).is_ok());
        let hevc = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        assert_eq!(bsf.set_parameters(&hevc), Err(Error::InvalidArgument));
    }

    #[test]
    fn registered_by_name_and_codec() {
        let factory = find_bitstream_filter("extract_extradata").expect("registered");
        assert_eq!(factory.descriptor().codec_id, CodecId::H264);

        // h264_mp4toannexb has priority 100 and stays the auto-selected
        // filter for H.264.
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut bsf =
            create_initialized_bitstream_filter("extract_extradata", &params).expect("init");
        let out = bsf.filter(&pkt(&annexb(&[SPS, PPS, IDR]))).unwrap();
        assert!(new_extradata(&out).is_some());
        assert!(find_bitstream_filter_for(CodecId::H264).is_some());
    }
}
