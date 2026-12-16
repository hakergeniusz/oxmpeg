#![forbid(unsafe_code)]
//! AC-3 / E-AC-3 syncframe header parsing.
//!
//! Ports the header walk of FFmpeg's `ff_ac3_parse_header()`
//! (libavcodec/ac3_parser.c), the frame size / sample rate / bitrate / channel
//! tables from libavcodec/ac3tab.c, and the CRC-16/ANSI check used by the raw
//! demuxer probe (libavformat/ac3dec.c `ac3_eac3_probe`).
//!
//! Both AC-3 (bsid <= 10) and E-AC-3 (bsid 11..16) syncframes start with the
//! 0x0B77 syncword. The header layout differs after it:
//!
//! - AC-3: `crc1` (16 bits) precedes the `fscod`/`frmsizecod` pair, and the
//!   frame ends with `crc2`; both CRCs are part of the frame size. The
//!   payload size is therefore `frame_size - 2 - crc2_size` (the codec
//!   handles the split, the demuxer only needs the total).
//! - E-AC-3: no leading `crc1`; the frame size comes from `frmsiz` and the
//!   block count from `numblkscod`.

use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;

/// Syncword at the start of every AC-3 / E-AC-3 syncframe.
pub const AC3_SYNC_WORD: u16 = 0x0b77;

/// Bytes needed to parse the header up to `lfeon` (FFmpeg's AC3_HEADER_SIZE).
pub const AC3_HEADER_SIZE: usize = 7;

/// Highest bitstream id FFmpeg accepts (libavcodec/ac3_parser.c).
pub const AC3_MAX_BITSTREAM_ID: u8 = 16;

/// Highest bitstream id that still denotes legacy AC-3.
pub const AC3_LAST_LEGACY_BITSTREAM_ID: u8 = 10;

/// Frame size in 16-bit words, indexed by `[frmsizecod][fscod]`.
///
/// ATSC A/52 Table 5.18 Frame Size Code Table, copied from FFmpeg's
/// `ff_ac3_frame_size_tab` (libavcodec/ac3tab.c).
pub const AC3_FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

/// Sample rates indexed by `fscod` (FFmpeg's `ff_ac3_sample_rate_tab`).
pub const AC3_SAMPLE_RATE_TAB: [u32; 3] = [48_000, 44_100, 32_000];

/// Bitrates in kbit/s indexed by `frmsizecod >> 1` (FFmpeg's `ff_ac3_bitrate_tab`).
pub const AC3_BITRATE_TAB: [u16; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// Full-bandwidth channel count indexed by `acmod` (FFmpeg's `ff_ac3_channels_tab`).
pub const AC3_CHANNELS_TAB: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Audio blocks per syncframe indexed by E-AC-3 `numblkscod`.
pub const EAC3_BLOCKS: [u8; 4] = [1, 2, 3, 6];

/// E-AC-3 `strmtyp` values (FFmpeg's `EAC3FrameType`).
pub const EAC3_FRAME_TYPE_INDEPENDENT: u8 = 0;
pub const EAC3_FRAME_TYPE_DEPENDENT: u8 = 1;
pub const EAC3_FRAME_TYPE_AC3_CONVERT: u8 = 2;
pub const EAC3_FRAME_TYPE_RESERVED: u8 = 3;

/// Error parsing an AC-3 / E-AC-3 syncframe header.
///
/// Mirrors FFmpeg's `AC3ParseError` codes for the checks that decide whether
/// a sync candidate is a real frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ac3ParseError {
    /// The 0x0B77 syncword is missing.
    Sync,
    /// `bsid` is above 16 (not AC-3 or E-AC-3).
    BitstreamId,
    /// `fscod` (or `fscod2`) selects a reserved sample rate.
    SampleRate,
    /// `frmsizecod` is above 37 or the E-AC-3 frame is shorter than a header.
    FrameSize,
    /// The buffer is shorter than a 7-byte header.
    Short,
}

/// Fields of an AC-3 / E-AC-3 syncframe header needed to size and describe it.
///
/// The fields up to `lfe_on` follow FFmpeg's `AC3HeaderInfo`; the values
/// derived from them (sample rate, bitrate, channels, frame size) replicate
/// `ff_ac3_parse_header()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ac3Header {
    /// Always 0x0B77 after a successful parse.
    pub sync_word: u16,
    /// AC-3 CRC of the first part of the frame; 0 for E-AC-3 (no `crc1`).
    pub crc1: u16,
    /// `bsid`: <= 10 is AC-3, 11..=16 is E-AC-3.
    pub bitstream_id: u8,
    /// Sample rate in Hz (already halved for `bsid` 9/10 and `fscod` 3).
    pub sample_rate: u32,
    /// Bitrate in bits/s.
    pub bit_rate: u32,
    /// Full-bandwidth channels plus LFE.
    pub channels: u8,
    /// Total syncframe size in bytes, CRCs included.
    pub frame_size: usize,
    /// 6 for AC-3, 1/2/3/6 for E-AC-3.
    pub num_blocks: u8,
    /// E-AC-3 `strmtyp`; AC-3 is reported as `AC3_CONVERT` like FFmpeg.
    pub frame_type: u8,
    /// E-AC-3 substream id; 0 for AC-3.
    pub substream_id: u8,
    /// `acmod`.
    pub channel_mode: u8,
    /// `lfeon`.
    pub lfe_on: bool,
    /// AC-3 `bsmod`; 0 for E-AC-3 (not parsed there).
    pub bitstream_mode: u8,
}

impl Ac3Header {
    /// Whether this is an E-AC-3 (enhanced) syncframe.
    pub fn is_eac3(&self) -> bool {
        self.bitstream_id > AC3_LAST_LEGACY_BITSTREAM_ID
    }

    /// PCM samples produced by one syncframe (blocks * 256).
    pub fn samples(&self) -> u32 {
        u32::from(self.num_blocks) * 256
    }

    /// Codec id matching this syncframe.
    pub fn codec_id(&self) -> CodecId {
        if self.is_eac3() {
            CodecId::Eac3
        } else {
            CodecId::Ac3
        }
    }

    /// Whether FFmpeg's parser would accept this as a primary syncframe.
    ///
    /// E-AC-3 rejects the reserved frame type and dependent substreams
    /// (`eac3_parse_header()`); legacy AC-3 frames are always primary.
    pub fn is_primary(&self) -> bool {
        if !self.is_eac3() {
            return true;
        }
        self.frame_type != EAC3_FRAME_TYPE_RESERVED && self.substream_id == 0
    }
}

/// MSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() * 8 - self.bit
    }

    fn read(&mut self, n: u32) -> Result<u32, Ac3ParseError> {
        if self.remaining() < n as usize {
            return Err(Ac3ParseError::Short);
        }
        let mut value = 0u32;
        for _ in 0..n {
            let byte = self.data[self.bit >> 3];
            let bit = (byte >> (7 - (self.bit & 7))) & 1;
            value = (value << 1) | u32::from(bit);
            self.bit += 1;
        }
        Ok(value)
    }

    fn peek(&self, n: u32) -> Result<u32, Ac3ParseError> {
        let mut ahead = BitReader {
            data: self.data,
            bit: self.bit,
        };
        ahead.read(n)
    }

    fn skip(&mut self, n: u32) -> Result<(), Ac3ParseError> {
        if self.remaining() < n as usize {
            return Err(Ac3ParseError::Short);
        }
        self.bit += n as usize;
        Ok(())
    }
}

/// Parse an AC-3 or E-AC-3 syncframe header.
///
/// Replicates FFmpeg's `ff_ac3_parse_header()` for the fields up to
/// `lfe_on`: the syncword, the `bsid` read-ahead that distinguishes AC-3
/// from E-AC-3, the legacy `crc1`/sample rate/frame size code path, and the
/// E-AC-3 `frmsiz`/block-count path. `buf` must hold at least
/// [`AC3_HEADER_SIZE`] bytes.
pub fn parse_header(buf: &[u8]) -> Result<Ac3Header, Ac3ParseError> {
    if buf.len() < AC3_HEADER_SIZE {
        return Err(Ac3ParseError::Short);
    }
    let mut br = BitReader::new(buf);

    let sync_word = br.read(16)? as u16;
    if sync_word != AC3_SYNC_WORD {
        return Err(Ac3ParseError::Sync);
    }

    // Read ahead to bsid to distinguish between AC-3 and E-AC-3.
    let bitstream_id = (br.peek(29)? & 0x1f) as u8;
    if bitstream_id > AC3_MAX_BITSTREAM_ID {
        return Err(Ac3ParseError::BitstreamId);
    }

    let mut hdr = Ac3Header {
        sync_word,
        crc1: 0,
        bitstream_id,
        sample_rate: 0,
        bit_rate: 0,
        channels: 0,
        frame_size: 0,
        num_blocks: 6,
        frame_type: EAC3_FRAME_TYPE_AC3_CONVERT,
        substream_id: 0,
        channel_mode: 0,
        lfe_on: false,
        bitstream_mode: 0,
    };

    if bitstream_id <= AC3_LAST_LEGACY_BITSTREAM_ID {
        // Normal AC-3.
        hdr.crc1 = br.read(16)? as u16;
        let sr_code = br.read(2)? as usize;
        if sr_code == 3 {
            return Err(Ac3ParseError::SampleRate);
        }
        let frame_size_code = br.read(6)? as usize;
        if frame_size_code > 37 {
            return Err(Ac3ParseError::FrameSize);
        }
        let bit_rate_code = frame_size_code >> 1;

        br.skip(5)?; // bsid, already read ahead
        hdr.bitstream_mode = br.read(3)? as u8;
        hdr.channel_mode = br.read(3)? as u8;
        if hdr.channel_mode == 2 {
            br.skip(2)?; // dsurmod
        } else {
            if hdr.channel_mode & 1 != 0 && hdr.channel_mode != 1 {
                br.skip(2)?; // cmixlev
            }
            if hdr.channel_mode & 4 != 0 {
                br.skip(2)?; // surmixlev
            }
        }
        hdr.lfe_on = br.read(1)? != 0;

        let sr_shift = bitstream_id.max(8) - 8;
        hdr.sample_rate = AC3_SAMPLE_RATE_TAB[sr_code] >> sr_shift;
        hdr.bit_rate = (u32::from(AC3_BITRATE_TAB[bit_rate_code]) * 1000) >> sr_shift;
        hdr.channels = AC3_CHANNELS_TAB[hdr.channel_mode as usize] + u8::from(hdr.lfe_on);
        hdr.frame_size = AC3_FRAME_SIZE_TAB[frame_size_code][sr_code] as usize * 2;
    } else {
        // Enhanced AC-3.
        hdr.frame_type = br.read(2)? as u8;
        hdr.substream_id = br.read(3)? as u8;

        hdr.frame_size = ((br.read(11)? as usize) + 1) << 1;
        if hdr.frame_size < AC3_HEADER_SIZE {
            return Err(Ac3ParseError::FrameSize);
        }

        let sr_code = br.read(2)? as usize;
        if sr_code == 3 {
            let sr_code2 = br.read(2)? as usize;
            if sr_code2 == 3 {
                return Err(Ac3ParseError::SampleRate);
            }
            hdr.sample_rate = AC3_SAMPLE_RATE_TAB[sr_code2] / 2;
        } else {
            hdr.num_blocks = EAC3_BLOCKS[br.read(2)? as usize];
            hdr.sample_rate = AC3_SAMPLE_RATE_TAB[sr_code];
        }

        hdr.channel_mode = br.read(3)? as u8;
        hdr.lfe_on = br.read(1)? != 0;
        br.skip(5)?; // bsid, already read ahead

        hdr.channels = AC3_CHANNELS_TAB[hdr.channel_mode as usize] + u8::from(hdr.lfe_on);
        hdr.bit_rate = (8 * hdr.frame_size as u64 * u64::from(hdr.sample_rate)
            / (u64::from(hdr.num_blocks) * 256)) as u32;
    }

    Ok(hdr)
}

/// Channel layout for an `acmod`/`lfeon` pair, following FFmpeg's
/// `ff_ac3_channel_layout_tab` (libavcodec/ac3_channel_layout_tab.h) plus the
/// LFE bit.
pub fn channel_layout(channel_mode: u8, lfe_on: bool) -> ChannelLayout {
    let base: &[Channel] = match channel_mode {
        0 | 2 => &[Channel::FrontLeft, Channel::FrontRight],
        1 => &[Channel::FrontCenter],
        3 => &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
        ],
        4 => &[Channel::FrontLeft, Channel::FrontRight, Channel::BackCenter],
        5 => &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::BackCenter,
        ],
        6 => &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::BackLeft,
            Channel::BackRight,
        ],
        _ => &[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::SideLeft,
            Channel::SideRight,
        ],
    };
    let mut channels = base.to_vec();
    if lfe_on {
        channels.push(Channel::LowFrequency);
    }
    ChannelLayout {
        order: ChannelOrder::Native,
        nb_channels: channels.len() as i32,
        channels,
    }
}

/// Find the next 0x0B77 syncword in `data`.
pub fn find_sync(data: &[u8]) -> Option<usize> {
    data.windows(2).position(|pair| pair == [0x0b, 0x77])
}

/// CRC-16/ANSI as FFmpeg's `AV_CRC_16_ANSI`: polynomial 0x8005, MSB-first,
/// initial value 0, no final xor.
///
/// A complete AC-3 or E-AC-3 syncframe has CRC 0 over everything after the
/// syncword (`frame[2..frame_size]`), which is exactly the check the raw
/// demuxer probe and the AC-3 decoder use.
pub fn crc16_ansi(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MSB-first bit writer so the synthetic headers read like the A/52 syntax.
    struct BitWriter {
        bits: Vec<bool>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn put(&mut self, value: u32, n: u32) {
            for shift in (0..n).rev() {
                self.bits.push((value >> shift) & 1 != 0);
            }
        }

        fn finish(self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8)];
            for (i, bit) in self.bits.iter().enumerate() {
                if *bit {
                    out[i / 8] |= 1 << (7 - i % 8);
                }
            }
            out
        }
    }

    fn ac3_frame(
        fscod: u32,
        frmsizecod: u32,
        bsid: u32,
        acmod: u32,
        lfeon: u32,
        crc1: u16,
    ) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(0x0b77, 16);
        w.put(u32::from(crc1), 16);
        w.put(fscod, 2);
        w.put(frmsizecod, 6);
        w.put(bsid, 5);
        w.put(0, 3); // bsmod
        w.put(acmod, 3);
        if acmod == 2 {
            w.put(0, 2); // dsurmod
        } else {
            if acmod & 1 != 0 && acmod != 1 {
                w.put(0, 2); // cmixlev
            }
            if acmod & 4 != 0 {
                w.put(0, 2); // surmixlev
            }
        }
        w.put(lfeon, 1);
        // Trailing bits of the real header plus a fake crc2 the demuxer must
        // treat as part of the frame.
        w.put(0xdead, 16);
        w.finish()
    }

    #[derive(Clone, Copy)]
    struct Eac3Spec {
        strmtyp: u32,
        substreamid: u32,
        frmsiz: u32,
        fscod: u32,
        numblkscod: u32,
        acmod: u32,
        lfeon: u32,
        bsid: u32,
    }

    impl Default for Eac3Spec {
        fn default() -> Self {
            Self {
                strmtyp: 0,
                substreamid: 0,
                frmsiz: 63,
                fscod: 0,
                numblkscod: 0,
                acmod: 2,
                lfeon: 0,
                bsid: 16,
            }
        }
    }

    fn eac3_frame(spec: Eac3Spec) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(0x0b77, 16);
        w.put(spec.strmtyp, 2);
        w.put(spec.substreamid, 3);
        w.put(spec.frmsiz, 11);
        w.put(spec.fscod, 2);
        if spec.fscod == 3 {
            w.put(1, 2); // fscod2 = 44100 Hz
        } else {
            w.put(spec.numblkscod, 2);
        }
        w.put(spec.acmod, 3);
        w.put(spec.lfeon, 1);
        w.put(spec.bsid, 5);
        w.put(0xdead, 16);
        w.finish()
    }

    #[test]
    fn parses_legacy_ac3_header() {
        // frmsizecod 32 -> bitrate code 16 (512 kbit/s), 1024 words at 48 kHz.
        let frame = ac3_frame(0, 32, 8, 2, 1, 0xbeef);
        let hdr = parse_header(&frame).unwrap();
        assert_eq!(hdr.sync_word, AC3_SYNC_WORD);
        assert_eq!(hdr.crc1, 0xbeef);
        assert_eq!(hdr.bitstream_id, 8);
        assert!(!hdr.is_eac3());
        assert_eq!(hdr.codec_id(), CodecId::Ac3);
        assert_eq!(hdr.sample_rate, 48_000);
        assert_eq!(hdr.bit_rate, 512_000);
        assert_eq!(hdr.channels, 3);
        assert_eq!(hdr.frame_size, 2048);
        assert_eq!(hdr.num_blocks, 6);
        assert_eq!(hdr.samples(), 1536);
        assert_eq!(hdr.frame_type, EAC3_FRAME_TYPE_AC3_CONVERT);
        assert_eq!(hdr.substream_id, 0);
        assert!(hdr.is_primary());
    }

    #[test]
    fn ac3_half_rate_bsid_halves_rate_and_bitrate_only() {
        let full = parse_header(&ac3_frame(1, 20, 8, 1, 0, 0)).unwrap();
        let half = parse_header(&ac3_frame(1, 20, 9, 1, 0, 0)).unwrap();
        assert_eq!(full.sample_rate, 44_100);
        assert_eq!(half.sample_rate, 22_050);
        assert_eq!(half.bit_rate, full.bit_rate / 2);
        // The frame size is not shifted.
        assert_eq!(half.frame_size, full.frame_size);
    }

    #[test]
    fn every_frame_size_code_matches_the_table() {
        for frmsizecod in 0..38u32 {
            for fscod in 0..3u32 {
                let hdr = parse_header(&ac3_frame(fscod, frmsizecod, 8, 2, 0, 0)).unwrap();
                assert_eq!(
                    hdr.frame_size,
                    AC3_FRAME_SIZE_TAB[frmsizecod as usize][fscod as usize] as usize * 2,
                    "frmsizecod {frmsizecod} fscod {fscod}"
                );
            }
        }
    }

    #[test]
    fn ac3_crc1_is_skipped_not_interpreted() {
        // Same fields, different crc1: only the stored crc1 may differ.
        let mut a = parse_header(&ac3_frame(0, 32, 8, 7, 1, 0x0000)).unwrap();
        let mut b = parse_header(&ac3_frame(0, 32, 8, 7, 1, 0xffff)).unwrap();
        assert_eq!(a.crc1, 0);
        assert_eq!(b.crc1, 0xffff);
        a.crc1 = 0;
        b.crc1 = 0;
        assert_eq!(a, b);
        assert_eq!(a.frame_size, b.frame_size);
    }

    #[test]
    fn ac3_frame_size_includes_trailing_crc2() {
        // The header's own fake crc2 bytes lie past the 7-byte header, and the
        // size is the full syncframe from the table (CRC-1 and CRC-2 inside).
        let frame = ac3_frame(0, 0, 8, 2, 0, 0);
        let hdr = parse_header(&frame).unwrap();
        assert_eq!(hdr.frame_size, 128);
        assert!(hdr.frame_size > AC3_HEADER_SIZE + 2);
    }

    #[test]
    fn parses_eac3_header() {
        // frmsiz 191 -> 384-byte frame, 6 blocks, 2.0+1 channels, bsid 16.
        let frame = eac3_frame(Eac3Spec {
            frmsiz: 191,
            numblkscod: 3,
            lfeon: 1,
            ..Eac3Spec::default()
        });
        let hdr = parse_header(&frame).unwrap();
        assert!(hdr.is_eac3());
        assert_eq!(hdr.codec_id(), CodecId::Eac3);
        assert_eq!(hdr.bitstream_id, 16);
        assert_eq!(hdr.frame_size, 384);
        assert_eq!(hdr.sample_rate, 48_000);
        assert_eq!(hdr.num_blocks, 6);
        assert_eq!(hdr.channels, 3);
        assert_eq!(hdr.bit_rate, 8 * 384 * 48_000 / (6 * 256));
        assert_eq!(hdr.crc1, 0);
        assert_eq!(hdr.frame_type, EAC3_FRAME_TYPE_INDEPENDENT);
        assert!(hdr.is_primary());
    }

    #[test]
    fn eac3_block_counts_follow_numblkscod() {
        for (code, blocks) in [1u8, 2, 3, 6].into_iter().enumerate() {
            let hdr = parse_header(&eac3_frame(Eac3Spec {
                numblkscod: code as u32,
                ..Eac3Spec::default()
            }))
            .unwrap();
            assert_eq!(hdr.num_blocks, blocks);
            assert_eq!(hdr.samples(), u32::from(blocks) * 256);
        }
    }

    #[test]
    fn eac3_half_rate_fscod_3_keeps_six_blocks() {
        let hdr = parse_header(&eac3_frame(Eac3Spec {
            fscod: 3,
            ..Eac3Spec::default()
        }))
        .unwrap();
        assert_eq!(hdr.sample_rate, 22_050);
        assert_eq!(hdr.num_blocks, 6);
    }

    #[test]
    fn eac3_dependent_substream_is_not_primary() {
        let hdr = parse_header(&eac3_frame(Eac3Spec {
            strmtyp: 1,
            substreamid: 2,
            ..Eac3Spec::default()
        }))
        .unwrap();
        assert_eq!(hdr.frame_type, EAC3_FRAME_TYPE_DEPENDENT);
        assert_eq!(hdr.substream_id, 2);
        assert!(!hdr.is_primary());
    }

    #[test]
    fn eac3_reserved_frame_type_is_not_primary() {
        let hdr = parse_header(&eac3_frame(Eac3Spec {
            strmtyp: 3,
            ..Eac3Spec::default()
        }))
        .unwrap();
        assert_eq!(hdr.frame_type, EAC3_FRAME_TYPE_RESERVED);
        assert!(!hdr.is_primary());
    }

    #[test]
    fn rejects_bad_sync() {
        let mut frame = ac3_frame(0, 32, 8, 2, 0, 0);
        frame[0] = 0x77;
        assert_eq!(parse_header(&frame), Err(Ac3ParseError::Sync));
    }

    #[test]
    fn rejects_short_buffer() {
        let frame = ac3_frame(0, 32, 8, 2, 0, 0);
        assert_eq!(parse_header(&frame[..6]), Err(Ac3ParseError::Short));
    }

    #[test]
    fn rejects_bitstream_id_above_16() {
        assert_eq!(
            parse_header(&ac3_frame(0, 32, 17, 2, 0, 0)),
            Err(Ac3ParseError::BitstreamId)
        );
    }

    #[test]
    fn rejects_reserved_sample_rate() {
        assert_eq!(
            parse_header(&ac3_frame(3, 32, 8, 2, 0, 0)),
            Err(Ac3ParseError::SampleRate)
        );
    }

    #[test]
    fn rejects_frame_size_code_above_37() {
        assert_eq!(
            parse_header(&ac3_frame(0, 38, 8, 2, 0, 0)),
            Err(Ac3ParseError::FrameSize)
        );
    }

    #[test]
    fn rejects_eac3_frame_shorter_than_header() {
        // frmsiz 2 -> 6 bytes, below the 7-byte header.
        assert_eq!(
            parse_header(&eac3_frame(Eac3Spec {
                frmsiz: 2,
                ..Eac3Spec::default()
            })),
            Err(Ac3ParseError::FrameSize)
        );
    }

    #[test]
    fn finds_sync_at_any_offset() {
        let mut data = vec![0u8; 5];
        data.extend_from_slice(&[0x0b, 0x77, 0x00]);
        assert_eq!(find_sync(&data), Some(5));
        assert_eq!(find_sync(&[0x0b]), None);
    }

    #[test]
    fn crc16_ansi_matches_the_standard_check_value() {
        // CRC-16/ANSI (poly 0x8005, init 0, MSB-first) of "123456789".
        assert_eq!(crc16_ansi(b"123456789"), 0xfee8);
    }
}
