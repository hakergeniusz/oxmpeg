#![forbid(unsafe_code)]
//! VP9 invisible (alt-ref) frame to superframe merge bitstream filter.
//!
//! FFmpeg reference: `libavcodec/bsf/vp9_superframe.c`.
//!
//! VP9 packets may carry several coded frames wrapped in a *superframe*: the
//! frames are concatenated and followed by an index of little-endian frame
//! sizes, delimited by the same marker byte at both ends. This filter caches
//! invisible (alt-ref) frames and merges each run of them with the next
//! visible frame, which is the layout muxers storing VP9 in WebM/MP4 expect.
//! Packets that already carry a superframe index pass through unchanged.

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

/// `MAX_CACHE` from vp9_superframe.c: the cache holds a run of invisible
/// frames plus the visible frame that terminates it.
const MAX_CACHE: usize = 8;

/// `av_log2()` from libavutil/common.h: floor(log2(v)), with `av_log2(0) == 0`.
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { v.ilog2() }
}

/// MSB-first bit reader with zero padding past the end, matching the
/// `GetBitContext` reads in vp9_superframe.c.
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

/// Whether a VP9 frame has `show_frame == 0` (an invisible / alt-ref frame),
/// mirroring the header parse in `vp9_superframe_filter()`.
fn frame_is_invisible(data: &[u8]) -> bool {
    let mut gb = BitReader::new(data);
    gb.skip_bits(2); // frame marker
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

/// `stats()` + `merge_superframe()` from vp9_superframe.c: concatenate
/// `frames` and append the superframe index.
///
/// The marker is `110` followed by the size-width (`mag`, 0..=3 bytes) and
/// the frame count minus one, and is repeated after the index.
fn merge_superframe(frames: &[Packet]) -> Vec<u8> {
    debug_assert!(!frames.is_empty() && frames.len() <= MAX_CACHE);

    let mut max = 0u32;
    let mut sum = 0usize;
    for frame in frames {
        let sz = frame.size() as u32;
        max = max.max(sz);
        sum += sz as usize;
    }

    let mag = (av_log2(max) >> 3) as usize;
    let marker = 0xC0u8 + ((mag as u8) << 3) + (frames.len() as u8 - 1);

    let mut out = Vec::with_capacity(sum + 2 + (mag + 1) * frames.len());
    for frame in frames {
        out.extend_from_slice(frame.data.data());
    }

    // write superframe with marker 110[mag:2][nframes:3]
    out.push(marker);
    for frame in frames {
        let sz = frame.size() as u32;
        for i in 0..=mag {
            out.push((sz >> (8 * i)) as u8);
        }
    }
    out.push(marker);
    out
}

/// State of the `vp9_superframe` filter, matching FFmpeg's `VP9BSFContext`.
#[derive(Debug, Clone, Default)]
pub struct Vp9Superframe {
    /// Cached invisible frames, oldest first.
    cache: Vec<Packet>,
}

impl Vp9Superframe {
    /// Create a filter with an empty frame cache.
    pub fn new() -> Self {
        Self::default()
    }
}

impl BitstreamFilter for Vp9Superframe {
    fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
        let data = packet.data.data();

        if data.is_empty() {
            // In case the cache is empty, side-data-only packets pass through
            // unchanged. Otherwise, such a packet makes no sense.
            if self.cache.is_empty() {
                return Ok(vec![packet.clone()]);
            }
            return Err(Error::InvalidData);
        }

        let marker = data[data.len() - 1];
        let mut uses_superframe_syntax = false;
        if marker & 0xE0 == 0xC0 {
            let nbytes = 1 + usize::from((marker >> 3) & 0x3);
            let n_frames = 1 + usize::from(marker & 0x7);
            let idx_sz = 2 + n_frames * nbytes;
            uses_superframe_syntax = data.len() >= idx_sz && data[data.len() - idx_sz] == marker;
        }

        let invisible = frame_is_invisible(data);

        if uses_superframe_syntax && !self.cache.is_empty() {
            // FFmpeg: "Mixing of superframe syntax and naked VP9 frames not
            // supported" (AVERROR(ENOSYS)).
            return Err(Error::PatchwelcomeNotImplemented);
        }
        if (!invisible || uses_superframe_syntax) && self.cache.is_empty() {
            // Nothing to merge: pass the packet through.
            return Ok(vec![packet.clone()]);
        }
        if self.cache.len() + 1 >= MAX_CACHE {
            // FFmpeg: "Too many invisible frames" (AVERROR_INVALIDDATA).
            return Err(Error::InvalidData);
        }

        self.cache.push(packet.clone());
        if invisible {
            // FFmpeg returns AVERROR(EAGAIN) until a visible frame arrives.
            return Ok(Vec::new());
        }

        // A visible frame terminates the run: build the superframe and take
        // the packet properties from it, like av_packet_copy_props() does.
        let merged = merge_superframe(&self.cache);
        let mut out = self
            .cache
            .last()
            .expect("cache is non-empty after push")
            .clone();
        out.data = Buffer::from_slice(&merged);
        self.cache.clear();
        Ok(vec![out])
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        // FFmpeg's vp9_superframe_flush() drops cached invisible frames.
        self.cache.clear();
        Ok(Vec::new())
    }
}

static DESCRIPTOR: BitstreamFilterDescriptor = BitstreamFilterDescriptor {
    name: "vp9_superframe",
    long_name: "VP9 invisible (alt-ref) frame to superframe merge bitstream filter",
    codec_id: CodecId::Vp9,
    priority: 100,
};

/// Factory for the `vp9_superframe` bitstream filter.
pub struct Vp9SuperframeFactory;

impl BitstreamFilterFactory for Vp9SuperframeFactory {
    fn descriptor(&self) -> &BitstreamFilterDescriptor {
        &DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn BitstreamFilter>> {
        Ok(Box::new(Vp9Superframe::new()))
    }
}

inventory::submit!(&Vp9SuperframeFactory as &dyn BitstreamFilterFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::bitstream_filter::find_bitstream_filter;
    use oxmpeg_core::packet::{PacketFlags, PacketSideData, PacketSideDataType};

    /// A VP9-looking frame: `first` is the uncompressed header byte, the rest
    /// is arbitrary payload.
    fn frame(first: u8, payload: &[u8]) -> Vec<u8> {
        let mut f = vec![first];
        f.extend_from_slice(payload);
        f
    }

    fn pkt(data: &[u8]) -> Packet {
        Packet::from_slice(data)
    }

    #[test]
    fn frame_header_classification() {
        // keyframe visible, inter visible, inter invisible, keyframe invisible
        assert!(!frame_is_invisible(&frame(0x82, &[])));
        assert!(!frame_is_invisible(&frame(0x86, &[])));
        assert!(frame_is_invisible(&frame(0x84, &[])));
        assert!(frame_is_invisible(&frame(0x80, &[])));
        // show_existing_frame is always visible.
        assert!(!frame_is_invisible(&frame(0x88, &[])));
        // profile 3 consumes one extra bit before show_existing_frame:
        // bits 10 11 0(profile) 0(show_existing) 0(frame_type) 0/1(show_frame)
        assert!(frame_is_invisible(&frame(0b1011_0000, &[])));
        assert!(!frame_is_invisible(&frame(0b1011_0001, &[])));
        // Reads past the end are zero bits, like FFmpeg's padded input.
        assert!(frame_is_invisible(&[]));
    }

    #[test]
    fn merges_invisible_and_visible_frames_mag0() {
        let mut bsf = Vp9Superframe::new();
        let invisible = frame(0x80, &[0xaa, 0xbb]); // 3 bytes
        let visible = frame(0x82, &[0xcc]); // 2 bytes

        assert!(bsf.filter(&pkt(&invisible)).unwrap().is_empty());

        let out = bsf.filter(&pkt(&visible)).unwrap();
        assert_eq!(out.len(), 1);
        let expected = [
            &invisible[..],
            &visible[..],
            &[0xc1], // marker: 110 00 001 (1-byte sizes, 2 frames)
            &[3],    // size of frame 0
            &[2],    // size of frame 1
            &[0xc1], // trailing marker
        ]
        .concat();
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn merges_with_two_byte_sizes_mag1() {
        let mut bsf = Vp9Superframe::new();
        let invisible = frame(0x84, &[0u8; 299]); // 300 bytes
        let visible = frame(0x86, &[0u8; 9]); // 10 bytes

        assert!(bsf.filter(&pkt(&invisible)).unwrap().is_empty());
        let out = bsf.filter(&pkt(&visible)).unwrap();

        // mag = av_log2(300) >> 3 = 1; marker = 0xC0 + 8 + 1.
        let expected = [
            &invisible[..],
            &visible[..],
            &[0xc9, 0x2c, 0x01, 0x0a, 0x00, 0xc9],
        ]
        .concat();
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn merges_with_three_byte_sizes_mag2() {
        let mut bsf = Vp9Superframe::new();
        let invisible = frame(0x84, &[0u8; 65535]); // 65536 bytes
        let visible = frame(0x86, &[0x01]); // 2 bytes

        assert!(bsf.filter(&pkt(&invisible)).unwrap().is_empty());
        let out = bsf.filter(&pkt(&visible)).unwrap();

        // mag = av_log2(65536) >> 3 = 2; marker = 0xC0 + 16 + 1.
        let expected = [
            &invisible[..],
            &visible[..],
            &[0xd1, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0xd1],
        ]
        .concat();
        assert_eq!(out[0].data.data(), expected.as_slice());
    }

    #[test]
    fn at_most_seven_frames_are_merged() {
        let mut bsf = Vp9Superframe::new();
        for _ in 0..6 {
            assert!(bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap().is_empty());
        }
        // The sixth cached frame plus the visible one is the seventh frame.
        let out = bsf.filter(&pkt(&frame(0x86, &[2]))).unwrap();
        assert_eq!(out.len(), 1);
        let data = out[0].data.data();
        assert_eq!(data[data.len() - 1] & 0x7, 6); // n_frames - 1

        // An eighth frame, visible or not, is rejected.
        // (MAX_CACHE is 8, and the C check is n_cache + 1 >= MAX_CACHE.)
    }

    #[test]
    fn too_many_invisible_frames_is_an_error() {
        let mut bsf = Vp9Superframe::new();
        for _ in 0..7 {
            assert!(bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap().is_empty());
        }
        assert_eq!(
            bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap_err(),
            Error::InvalidData
        );
        assert_eq!(
            bsf.filter(&pkt(&frame(0x86, &[1]))).unwrap_err(),
            Error::InvalidData
        );
    }

    #[test]
    fn valid_superframe_passes_through() {
        let mut bsf = Vp9Superframe::new();
        assert!(bsf.filter(&pkt(&frame(0x80, &[0xaa]))).unwrap().is_empty());
        let merged = bsf.filter(&pkt(&frame(0x82, &[0xbb]))).unwrap();
        let sf = merged[0].data.data().to_vec();

        let mut fresh = Vp9Superframe::new();
        let out = fresh.filter(&pkt(&sf)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), sf.as_slice());
    }

    #[test]
    fn mixing_superframe_syntax_with_cached_frames_is_an_error() {
        // Build a valid superframe with a fresh filter.
        let mut builder = Vp9Superframe::new();
        assert!(
            builder
                .filter(&pkt(&frame(0x80, &[0xaa])))
                .unwrap()
                .is_empty()
        );
        let sf = builder
            .filter(&pkt(&frame(0x82, &[0xbb])))
            .unwrap()
            .remove(0)
            .data
            .data()
            .to_vec();

        let mut bsf = Vp9Superframe::new();
        assert!(bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap().is_empty());
        assert_eq!(
            bsf.filter(&pkt(&sf)).unwrap_err(),
            Error::PatchwelcomeNotImplemented
        );
    }

    #[test]
    fn empty_packets_pass_through_only_with_an_empty_cache() {
        let mut bsf = Vp9Superframe::new();
        let out = bsf.filter(&Packet::new()).unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].data.data().is_empty());

        assert!(bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap().is_empty());
        assert_eq!(bsf.filter(&pkt(&[])).unwrap_err(), Error::InvalidData);
    }

    #[test]
    fn merged_packet_takes_properties_from_the_visible_frame() {
        let mut bsf = Vp9Superframe::new();

        let mut invisible = pkt(&frame(0x84, &[1]));
        invisible.pts = 5;

        let mut visible = pkt(&frame(0x86, &[2]));
        visible.pts = 42;
        visible.dts = 40;
        visible.flags = PacketFlags::KEY;
        visible.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data: vec![7],
        });

        assert!(bsf.filter(&invisible).unwrap().is_empty());
        let out = bsf.filter(&visible).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pts, 42);
        assert_eq!(out[0].dts, 40);
        assert_eq!(out[0].flags, PacketFlags::KEY);
        assert!(
            out[0]
                .side_data
                .iter()
                .any(|s| s.data_type == PacketSideDataType::SkipSamples)
        );
    }

    #[test]
    fn flush_drops_cached_frames() {
        let mut bsf = Vp9Superframe::new();
        assert!(bsf.filter(&pkt(&frame(0x84, &[1]))).unwrap().is_empty());
        assert!(bsf.flush().unwrap().is_empty());
        // Cache is empty again: the next visible frame passes through.
        let out = bsf.filter(&pkt(&frame(0x86, &[2]))).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), frame(0x86, &[2]).as_slice());
    }

    #[test]
    fn registered_by_name() {
        let factory = find_bitstream_filter("vp9_superframe").expect("vp9_superframe registered");
        assert_eq!(factory.descriptor().codec_id, CodecId::Vp9);
        assert_eq!(factory.descriptor().priority, 100);
        let mut filter = factory.create().unwrap();
        let out = filter.filter(&pkt(&frame(0x82, &[1]))).unwrap();
        assert_eq!(out.len(), 1);
    }
}
