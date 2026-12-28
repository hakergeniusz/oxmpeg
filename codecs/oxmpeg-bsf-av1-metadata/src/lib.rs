#![forbid(unsafe_code)]
//! AV1 metadata bitstream filter.
//! FFmpeg reference: `libavcodec/bsf/av1_metadata.c`.
//!
//! The IVF muxer attaches this filter (`av1_metadata`) so every AV1 packet
//! stored in IVF starts with a Temporal Delimiter OBU (`12 00`), matching
//! FFmpeg's `ivf_init`, which calls `ff_stream_add_bitstream_filter(
//! s->streams[0], "av1_metadata", "td=insert")`.
//!
//! This implementation supports the `td` option (`insert` / `remove`) and
//! defaults to `insert`. The IVF muxer declares the filter with `td=insert`
//! via `Muxer::bitstream_filter_specs`.

use oxmpeg_codec::bitstream_filter::{
    BitstreamFilter, BitstreamFilterDescriptor, BitstreamFilterFactory,
};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

/// Temporal Delimiter OBU (OBU_TEMPORAL_DELIMITER, empty payload), canonical
/// two-byte form: obu_type=2, extension_flag=0, has_size_field=1 => 0x12,
/// leb128 payload size 0 => 0x00.
const TD_OBU: &[u8] = &[0x12, 0x00];
const OBU_TYPE_TEMPORAL_DELIMITER: u8 = 2;

/// Returns the type and total byte length of the first OBU in `data`, or
/// `None` if the header does not parse. Mirrors the OBU header walk in
/// FFmpeg's cbs_av1.
fn first_obu(data: &[u8]) -> Option<(u8, usize)> {
    let b0 = *data.first()?;
    let obu_type = (b0 >> 3) & 0x0F;
    let obu_extension_flag = (b0 >> 2) & 1 == 1;
    let obu_has_size_field = (b0 >> 1) & 1 == 1;
    let mut idx = 1usize;
    if obu_extension_flag {
        // obu_extension_header occupies one more byte.
        if idx >= data.len() {
            return None;
        }
        idx += 1;
    }
    if obu_has_size_field {
        // obu_size is coded as LEB128.
        let mut leb_len = 0usize;
        let mut size: u64 = 0;
        loop {
            if idx >= data.len() {
                return None;
            }
            let b = data[idx];
            idx += 1;
            size |= u64::from(b & 0x7F) << (leb_len * 7);
            leb_len += 1;
            if b & 0x80 == 0 {
                break;
            }
            if leb_len > 8 {
                return None;
            }
        }
        let payload_len = usize::try_from(size).ok()?;
        let total = idx.checked_add(payload_len)?;
        if total > data.len() {
            return None;
        }
        Some((obu_type, total))
    } else {
        // No size field means the OBU runs to end of packet.
        Some((obu_type, data.len()))
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum TdMode {
    #[default]
    Insert,
    Remove,
}

/// State of the `av1_metadata` filter, matching FFmpeg's `AV1MetadataContext`
/// for the `td` element it exposes.
pub struct Av1Metadata {
    td: TdMode,
}

impl Av1Metadata {
    pub fn new() -> Self {
        Self { td: TdMode::Insert }
    }
}

impl Default for Av1Metadata {
    fn default() -> Self {
        Self::new()
    }
}

impl BitstreamFilter for Av1Metadata {
    fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
        let data = packet.data.data();

        match self.td {
            TdMode::Insert => {
                // If a Temporal Delimiter is already the first OBU, leave the
                // packet untouched; otherwise prepend one.
                if matches!(first_obu(data), Some((OBU_TYPE_TEMPORAL_DELIMITER, _))) {
                    return Ok(vec![packet.clone()]);
                }
                let mut out = Vec::with_capacity(TD_OBU.len() + data.len());
                out.extend_from_slice(TD_OBU);
                out.extend_from_slice(data);
                let mut out_packet = packet.clone();
                out_packet.data = Buffer::from_slice(&out);
                Ok(vec![out_packet])
            }
            TdMode::Remove => {
                if let Some((OBU_TYPE_TEMPORAL_DELIMITER, td_len)) = first_obu(data) {
                    let mut out_packet = packet.clone();
                    out_packet.data = Buffer::from_slice(&data[td_len..]);
                    Ok(vec![out_packet])
                } else {
                    Ok(vec![packet.clone()])
                }
            }
        }
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(Vec::new())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "td" => match value {
                "insert" => {
                    self.td = TdMode::Insert;
                    Ok(())
                }
                "remove" => {
                    self.td = TdMode::Remove;
                    Ok(())
                }
                _ => Err(Error::OptionNotFound),
            },
            _ => Err(Error::OptionNotFound),
        }
    }
}

static DESCRIPTOR: BitstreamFilterDescriptor = BitstreamFilterDescriptor {
    name: "av1_metadata",
    long_name: "AV1 metadata bitstream filter",
    codec_id: CodecId::Av1,
    priority: 100,
};

/// Factory for the `av1_metadata` bitstream filter.
pub struct Av1MetadataFactory;

impl BitstreamFilterFactory for Av1MetadataFactory {
    fn descriptor(&self) -> &BitstreamFilterDescriptor {
        &DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn BitstreamFilter>> {
        Ok(Box::new(Av1Metadata::new()))
    }
}

inventory::submit!(&Av1MetadataFactory as &'static dyn BitstreamFilterFactory);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_prepends_td_obu() {
        let mut filter = Av1Metadata::new();
        let packet = Packet::from_slice(&[0x32, 0x00, 0xaa]); // a frame OBU
        let out = filter.filter(&packet).unwrap();
        assert_eq!(out.len(), 1);
        let mut expected = TD_OBU.to_vec();
        expected.extend_from_slice(&[0x32, 0x00, 0xaa]);
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn insert_does_not_duplicate_existing_td() {
        let mut filter = Av1Metadata::new();
        let packet = Packet::from_slice(TD_OBU);
        let out = filter.filter(&packet).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), TD_OBU);
    }

    #[test]
    fn remove_strips_leading_td() {
        let mut filter = Av1Metadata::new();
        filter.set_option("td", "remove").unwrap();
        let packet = Packet::from_slice(&[0x12, 0x00, 0x32, 0x00, 0xaa]);
        let out = filter.filter(&packet).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), &[0x32, 0x00, 0xaa]);
    }

    #[test]
    fn remove_leaves_non_td_packet_unchanged() {
        let mut filter = Av1Metadata::new();
        filter.set_option("td", "remove").unwrap();
        let packet = Packet::from_slice(&[0x32, 0x00, 0xaa]);
        let out = filter.filter(&packet).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), &[0x32, 0x00, 0xaa]);
    }

    #[test]
    fn unknown_option_is_rejected() {
        let mut filter = Av1Metadata::new();
        assert_eq!(filter.set_option("bogus", "1"), Err(Error::OptionNotFound));
    }

    #[test]
    fn factory_registered_by_name() {
        let factory = oxmpeg_codec::bitstream_filter::find_bitstream_filter("av1_metadata")
            .expect("av1_metadata registered");
        assert_eq!(factory.descriptor().name, "av1_metadata");
        assert_eq!(factory.descriptor().codec_id, CodecId::Av1);
    }
}
