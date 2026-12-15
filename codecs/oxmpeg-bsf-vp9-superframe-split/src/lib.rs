#![forbid(unsafe_code)]
//! VP9 superframe split bitstream filter.
//!
//! FFmpeg reference: `libavcodec/bsf/vp9_superframe_split.c`.
//!
//! This bitstream filter splits VP9 superframes into packets containing just
//! one frame. A superframe packet is a concatenation of coded frames followed
//! by an index of little-endian frame sizes, delimited by the same marker byte
//! at both ends. Packets without a valid index pass through unchanged.

use oxmpeg_codec::bitstream_filter::{
    BitstreamFilter, BitstreamFilterDescriptor, BitstreamFilterFactory,
};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::timestamp::NOPTS_VALUE;

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

/// MSB-first bit reader with zero padding past the end, matching the
/// `GetBitContext` reads in vp9_superframe_split.c.
struct BitReader<'a> {
    data: &'a [u8],
    index: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, index: 0 }
    }

    /// `get_bits1()`: read one bit, MSB first.
    fn get_bit(&mut self) -> u32 {
        let byte = self.data.get(self.index / 8).copied().unwrap_or(0);
        let bit = (byte >> (7 - (self.index % 8))) & 1;
        self.index += 1;
        u32::from(bit)
    }

    fn skip_bits(&mut self, n: usize) {
        self.index += n;
    }
}

/// Whether a VP9 frame has `show_frame == 0` (an invisible / alt-ref frame).
///
/// Mirrors the header parse at the end of `vp9_superframe_split_filter()`,
/// which clears the PTS of invisible frames.
fn frame_is_invisible(data: &[u8]) -> bool {
    let mut gb = BitReader::new(data);
    gb.skip_bits(2); // frame_marker
    let profile = gb.get_bit() | (gb.get_bit() << 1);
    if profile == 3 {
        gb.get_bit(); // reserved profile bit
    }
    if gb.get_bit() != 0 {
        // show_existing_frame: the frame is shown, hence visible.
        return false;
    }
    gb.get_bit(); // keyframe
    gb.get_bit() == 0 // show_frame
}

/// State of the `vp9_superframe_split` filter.
///
/// FFmpeg keeps a `buffer_pkt` plus the parsed frame sizes and returns one
/// frame per `filter()` call. The oxmpeg trait returns a packet list, so the
/// whole superframe is split in a single call and no state needs to persist.
#[derive(Debug, Clone, Copy, Default)]
pub struct Vp9SuperframeSplit;

impl Vp9SuperframeSplit {
    /// Create the split filter.
    pub fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for Vp9SuperframeSplit {
    fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(vec![packet.clone()]);
        }

        let marker = data[data.len() - 1];
        if marker & 0xE0 != 0xC0 {
            return Ok(vec![packet.clone()]);
        }
        let length_size = 1 + usize::from((marker >> 3) & 0x3);
        let nb_frames = 1 + usize::from(marker & 0x7);
        let idx_size = 2 + nb_frames * length_size;
        if data.len() < idx_size || data[data.len() - idx_size] != marker {
            return Ok(vec![packet.clone()]);
        }

        // bytestream2_init(&bc, in->data + in->size + 1 - idx_size,
        //                  nb_frames * length_size)
        let mut pos = data.len() + 1 - idx_size;
        let mut total_size: i64 = 0;
        let mut sizes = Vec::with_capacity(nb_frames);
        for _ in 0..nb_frames {
            // int frame_size, like the C code: the shift wraps into the sign
            // bit for a 4-byte size, and a negative size is rejected below.
            let mut frame_size: i32 = 0;
            for j in 0..length_size {
                frame_size |= i32::from(data[pos]) << (j * 8);
                pos += 1;
            }
            total_size += i64::from(frame_size);
            if frame_size <= 0 || total_size > (data.len() - idx_size) as i64 {
                // FFmpeg: "Invalid frame size in a superframe" (EINVAL).
                return Err(Error::InvalidArgument);
            }
            sizes.push(frame_size as usize);
        }

        let mut out = Vec::with_capacity(nb_frames);
        let mut offset = 0usize;
        for size in sizes {
            let sub = &data[offset..offset + size];
            let mut frame = packet.clone();
            frame.data = Buffer::from_slice(sub);
            if frame_is_invisible(sub) {
                // FFmpeg clears the PTS of invisible frames.
                frame.pts = NOPTS_VALUE;
            }
            out.push(frame);
            offset += size;
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        // Nothing is buffered between calls.
        Ok(Vec::new())
    }
}

static DESCRIPTOR: BitstreamFilterDescriptor = BitstreamFilterDescriptor {
    name: "vp9_superframe_split",
    long_name: "VP9 superframe split bitstream filter",
    codec_id: CodecId::Vp9,
    priority: 50,
};

/// Factory for the `vp9_superframe_split` bitstream filter.
pub struct Vp9SuperframeSplitFactory;

impl BitstreamFilterFactory for Vp9SuperframeSplitFactory {
    fn descriptor(&self) -> &BitstreamFilterDescriptor {
        &DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn BitstreamFilter>> {
        Ok(Box::new(Vp9SuperframeSplit::new()))
    }
}

inventory::submit!(&Vp9SuperframeSplitFactory as &dyn BitstreamFilterFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::bitstream_filter::find_bitstream_filter;

    fn frame(first: u8, payload: &[u8]) -> Vec<u8> {
        let mut f = vec![first];
        f.extend_from_slice(payload);
        f
    }

    fn pkt(data: &[u8]) -> Packet {
        Packet::from_slice(data)
    }

    /// Build a VP9 superframe exactly like FFmpeg's vp9_superframe merge does:
    /// frames concatenated, then marker, little-endian sizes, marker.
    fn superframe(frames: &[&[u8]]) -> Vec<u8> {
        let max = frames.iter().map(|f| f.len()).max().unwrap_or(0) as u32;
        let mag = (if max == 0 { 0 } else { max.ilog2() } >> 3) as usize;
        let marker = 0xC0u8 + ((mag as u8) << 3) + (frames.len() as u8 - 1);
        let mut out = Vec::new();
        for f in frames {
            out.extend_from_slice(f);
        }
        out.push(marker);
        for f in frames {
            let sz = f.len() as u32;
            for i in 0..=mag {
                out.push((sz >> (8 * i)) as u8);
            }
        }
        out.push(marker);
        out
    }

    #[test]
    fn splits_a_two_frame_superframe() {
        let a = frame(0x84, &[1, 2, 3]); // invisible
        let b = frame(0x86, &[4, 5]); // visible
        let sf = superframe(&[&a, &b]);

        let mut filter = Vp9SuperframeSplit::new();
        let out = filter.filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].data.data(), a.as_slice());
        assert_eq!(out[1].data.data(), b.as_slice());
    }

    #[test]
    fn invisible_frames_lose_their_pts() {
        let a = frame(0x84, &[1]); // invisible
        let b = frame(0x86, &[2]); // visible
        let sf = superframe(&[&a, &b]);

        let mut packet = pkt(&sf);
        packet.pts = 1234;
        packet.dts = 1200;
        let out = Vp9SuperframeSplit::new().filter(&packet).unwrap();
        assert_eq!(out[0].pts, NOPTS_VALUE);
        assert_eq!(out[0].dts, 1200);
        assert_eq!(out[1].pts, 1234);
        assert_eq!(out[1].dts, 1200);
    }

    #[test]
    fn splits_a_maximal_eight_frame_superframe() {
        let frames: Vec<Vec<u8>> = (0..8).map(|i| frame(0x86, &[i])).collect();
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
        let sf = superframe(&refs);
        assert_eq!(sf[sf.len() - 1] & 0x7, 7); // 8 frames

        let out = Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 8);
        for (got, want) in out.iter().zip(&frames) {
            assert_eq!(got.data.data(), want.as_slice());
        }
    }

    #[test]
    fn splits_with_two_byte_sizes() {
        let a = frame(0x84, &[0xaa; 299]); // 300 bytes
        let b = frame(0x86, &[0xbb; 500]); // 501 bytes
        let sf = superframe(&[&a, &b]);

        let out = Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].data.data(), a.as_slice());
        assert_eq!(out[1].data.data(), b.as_slice());
    }

    #[test]
    fn splits_with_three_byte_sizes() {
        let a = frame(0x84, &[0xaa; 65535]); // 65536 bytes
        let b = frame(0x86, &[0xbb; 3]);
        let sf = superframe(&[&a, &b]);

        let out = Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].data.data(), a.as_slice());
        assert_eq!(out[1].data.data(), b.as_slice());
    }

    #[test]
    fn non_superframes_pass_through() {
        // Plain frame, no marker at all.
        let plain = frame(0x82, &[1, 2, 3]);
        let out = Vp9SuperframeSplit::new().filter(&pkt(&plain)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), plain.as_slice());

        // Marker-looking last byte but no matching leading marker.
        let fake = vec![0x82, 0x11, 0x22, 0xc1, 0x01, 0x01];
        let out = Vp9SuperframeSplit::new().filter(&pkt(&fake)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), fake.as_slice());

        // Empty packet.
        let out = Vp9SuperframeSplit::new().filter(&Packet::new()).unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].data.data().is_empty());
    }

    #[test]
    fn zero_frame_size_is_rejected() {
        let mut sf = vec![0x82, 0x82]; // two payload bytes
        sf.extend_from_slice(&[0xc1, 0x00, 0x02, 0xc1]);
        assert_eq!(
            Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap_err(),
            Error::InvalidArgument
        );
    }

    #[test]
    fn sizes_summing_past_the_payload_are_rejected() {
        let mut sf = vec![0x82, 0x82]; // two payload bytes
        sf.extend_from_slice(&[0xc1, 0x02, 0x01, 0xc1]);
        assert_eq!(
            Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap_err(),
            Error::InvalidArgument
        );
    }

    #[test]
    fn truncated_index_passes_through() {
        // Marker says two 1-byte sizes, but the index does not fit.
        let sf = vec![0xc1];
        let out = Vp9SuperframeSplit::new().filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), sf.as_slice());
    }

    #[test]
    fn registered_by_name() {
        let factory =
            find_bitstream_filter("vp9_superframe_split").expect("vp9_superframe_split registered");
        assert_eq!(factory.descriptor().codec_id, CodecId::Vp9);
        assert_eq!(factory.descriptor().priority, 50);
        let mut filter = factory.create().unwrap();
        let out = filter.filter(&pkt(&frame(0x82, &[1]))).unwrap();
        assert_eq!(out.len(), 1);
    }
}
