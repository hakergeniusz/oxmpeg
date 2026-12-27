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

/// MPEG-4 audio element id of a program config element (`ID_PCE`).
const TYPE_PCE: u32 = 5;

/// MSB-first bit reader for the AudioSpecificConfig (`GetBitContext`
/// subset). Reads past the end return zero, like FFmpeg's padded input.
struct BitReader<'a> {
    data: &'a [u8],
    index: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, index: 0 }
    }

    fn get_bits(&mut self, n: usize) -> u32 {
        let mut value = 0u32;
        for _ in 0..n {
            let byte = self.data.get(self.index / 8).copied().unwrap_or(0);
            let bit = (byte >> (7 - (self.index % 8))) & 1;
            value = (value << 1) | u32::from(bit);
            self.index += 1;
        }
        value
    }

    /// `align_get_bits()`: skip to the next byte boundary.
    fn align(&mut self) {
        self.index = (self.index + 7) & !7;
    }
}

/// MSB-first bit writer over a growing buffer (`PutBitContext` subset).
#[derive(Default)]
struct BitWriter {
    data: Vec<u8>,
    index: usize,
}

impl BitWriter {
    fn put_bits(&mut self, n: usize, value: u32) {
        for i in (0..n).rev() {
            if self.index.is_multiple_of(8) {
                self.data.push(0);
            }
            if (value >> i) & 1 != 0 {
                let byte = self.data.len() - 1;
                self.data[byte] |= 1 << (7 - (self.index % 8));
            }
            self.index += 1;
        }
    }

    /// `align_put_bits()`: pad with zeros to the next byte boundary.
    fn align(&mut self) {
        while !self.index.is_multiple_of(8) {
            self.put_bits(1, 0);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.data
    }
}

/// `get_object_type()` from libavcodec/mpeg4audio.c.
fn get_object_type(gb: &mut BitReader<'_>) -> u32 {
    let mut object_type = gb.get_bits(5);
    if object_type == 31 {
        object_type = 32 + gb.get_bits(6);
    }
    object_type
}

/// `get_sample_rate()` from libavcodec/mpeg4audio.c.
fn get_sample_rate(gb: &mut BitReader<'_>) -> u32 {
    let index = gb.get_bits(4);
    if index == 0x0f {
        gb.get_bits(24)
    } else {
        MPEG4_SAMPLE_RATES.get(index as usize).copied().unwrap_or(0)
    }
}

/// `ff_pce_copy_bits()` from libavcodec/mpeg4audio_copy_pce.h.
fn pce_copy_bits(pb: &mut BitWriter, gb: &mut BitReader<'_>, n: usize) -> u32 {
    let el = gb.get_bits(n);
    pb.put_bits(n, el);
    el
}

/// `ff_copy_pce_data()`: copy one PCE, re-aligning it inside `pb`'s own
/// bitstream. Returns the number of channel elements copied.
fn copy_pce_data(pb: &mut BitWriter, gb: &mut BitReader<'_>) -> u32 {
    pce_copy_bits(pb, gb, 10); // tag, object type, sampling index
    let mut five_bit_ch = pce_copy_bits(pb, gb, 4); // front
    five_bit_ch += pce_copy_bits(pb, gb, 4); // side
    five_bit_ch += pce_copy_bits(pb, gb, 4); // back
    let mut four_bit_ch = pce_copy_bits(pb, gb, 2); // LFE
    four_bit_ch += pce_copy_bits(pb, gb, 3); // assoc data
    five_bit_ch += pce_copy_bits(pb, gb, 4); // coupling
    if pce_copy_bits(pb, gb, 1) != 0 {
        pce_copy_bits(pb, gb, 4); // mono mixdown
    }
    if pce_copy_bits(pb, gb, 1) != 0 {
        pce_copy_bits(pb, gb, 4); // stereo mixdown
    }
    if pce_copy_bits(pb, gb, 1) != 0 {
        pce_copy_bits(pb, gb, 3); // matrix mixdown
    }
    let mut bits = (five_bit_ch * 5 + four_bit_ch * 4) as usize;
    while bits > 16 {
        pce_copy_bits(pb, gb, 16);
        bits -= 16;
    }
    if bits != 0 {
        pce_copy_bits(pb, gb, bits);
    }
    pb.align();
    gb.align();
    let mut comment_size = pce_copy_bits(pb, gb, 8);
    while comment_size > 0 {
        pce_copy_bits(pb, gb, 8);
        comment_size -= 1;
    }
    five_bit_ch + four_bit_ch
}

/// AudioSpecificConfig fields the ADTS muxer needs.
#[derive(Debug)]
struct AscInfo {
    /// ADTS channel configuration (0 for PCE-based streams).
    chan_config: u8,
    /// In-band PCE element to prepend to the first raw data block.
    pce: Option<Vec<u8>>,
}

/// Parse an AudioSpecificConfig (`adts_decode_extradata`): the channel
/// configuration for the ADTS header and, for configuration 0, the PCE
/// rewritten as an in-band element.
fn parse_asc(asc: &[u8]) -> Result<AscInfo> {
    let mut gb = BitReader::new(asc);
    let mut object_type = get_object_type(&mut gb);
    let _sample_rate = get_sample_rate(&mut gb);
    let chan_config = gb.get_bits(4) as u8;

    if object_type == 5 || object_type == 29 {
        let _ext_sample_rate = get_sample_rate(&mut gb);
        object_type = get_object_type(&mut gb);
    }
    // ADTS carries the profile in two bits (object type minus one).
    if object_type == 0 || object_type > 4 {
        return Err(Error::InvalidData);
    }
    if chan_config > 7 {
        return Err(Error::InvalidData);
    }

    // GASpecificConfig flags.
    gb.get_bits(1); // frame length
    if gb.get_bits(1) != 0 {
        gb.get_bits(14); // core coder delay
    }
    gb.get_bits(1); // extension

    let mut pce = None;
    if chan_config == 0 {
        let mut pb = BitWriter::default();
        pb.put_bits(3, TYPE_PCE);
        if copy_pce_data(&mut pb, &mut gb) == 0 {
            // Configuration 0 without a PCE cannot describe its layout.
            return Err(Error::InvalidData);
        }
        pce = Some(pb.finish());
    }
    Ok(AscInfo { chan_config, pce })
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
    /// In-band PCE to prepend to the next packet (configuration 0).
    pce_data: Vec<u8>,
    /// `pce_data` has not been written yet.
    pce_pending: bool,
    /// A PCE (in-band or transferred) was already written for this stream.
    pce_written: bool,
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
        self.pce_data.clear();
        self.pce_pending = false;
        self.pce_written = false;
        if !par.extradata.is_empty() {
            // The AudioSpecificConfig is authoritative for the header
            // configuration; configuration 0 carries the PCE a decoder
            // needs before the first audio element.
            let info = parse_asc(&par.extradata)?;
            self.channel_config = info.chan_config;
            if let Some(pce) = info.pce {
                self.pce_data = pce;
                self.pce_pending = true;
            }
        }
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
        // Configuration 0 needs a PCE in the first raw data block: the
        // extradata PCE (AudioSpecificConfig) is transferred to the first
        // packet, or the packet already carries one. Anything else cannot be
        // configured. FFmpeg's adtsenc.c writes the extradata PCE
        // unconditionally whenever pce_size is set, even if the access unit
        // already begins with an in-band PCE element, and consumes pce_size
        // afterwards.
        let starts_with_pce = data.first().is_some_and(|b| (b >> 5) as u32 == TYPE_PCE);
        let mut pce_prefix: &[u8] = &[];
        if self.channel_config == 0 {
            if self.pce_pending {
                // FFmpeg: pce_data is written before pkt->data regardless of
                // the packet's first byte.
                pce_prefix = &self.pce_data;
            } else if starts_with_pce {
                // The packet carries the PCE itself.
            } else if !self.pce_written {
                return Err(Error::InvalidData);
            }
        }
        let mut hdr = [0u8; ADTS_HEADER_SIZE];
        write_adts_header(
            &mut hdr,
            self.profile,
            self.sample_rate_index,
            self.channel_config,
            ADTS_HEADER_SIZE + pce_prefix.len() + data.len(),
        )?;
        io.write_bytes(&hdr)?;
        if !pce_prefix.is_empty() {
            io.write_bytes(pce_prefix)?;
        }
        io.write_bytes(data)?;
        // Commit the PCE state only after the packet was written: a failed
        // header or write leaves it pending for the next packet.
        if starts_with_pce || !pce_prefix.is_empty() {
            self.pce_pending = false;
            self.pce_written = true;
        }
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
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use super::*;
    use oxmpeg_codec_aac::adts::parse_adts_header_buf;
    use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::demuxer::Stream;
    use oxmpeg_format::io::{BufferedIo, IoContext};

    /// In-memory seekable IO shared with the caller.
    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl MemoryIo {
        fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    shared: Arc::clone(&shared),
                    pos: 0,
                },
                shared,
            )
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let shared = self.shared.lock().unwrap();
            let n = buf.len().min(shared.len().saturating_sub(self.pos));
            buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut shared = self.shared.lock().unwrap();
            let end = self.pos + buf.len();
            if end > shared.len() {
                shared.resize(end, 0);
            }
            shared[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let shared = self.shared.lock().unwrap();
            let new = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(d) => shared.len() as i64 + d,
                SeekFrom::Current(d) => self.pos as i64 + d,
            };
            self.pos = new.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// AudioSpecificConfig of 5.1(side): AAC-LC 44100 configuration 0 with a
    /// PCE (front SCE0, front CPE0, side CPE1, LFE0).
    const ASC_5_1_SIDE: [u8; 10] = [0x12, 0x00, 0x05, 0x08, 0x41, 0x00, 0x01, 0x08, 0x80, 0x00];
    /// The same PCE as an in-band element.
    const PCE_5_1_SIDE: [u8; 8] = [0xa0, 0xa1, 0x08, 0x20, 0x00, 0x21, 0x10, 0x00];

    /// 5.1(side): no standard ADTS configuration, so the header says 0.
    fn layout_5_1_side() -> ChannelLayout {
        ChannelLayout {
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
        }
    }

    /// Mux 5.1(side) packets (configuration 0) with the given extradata.
    fn mux_5_1_side(extradata: &[u8], packets: &[&[u8]]) -> Result<Vec<u8>> {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout = layout_5_1_side();
        params.extradata = extradata.to_vec();
        let (io, shared) = MemoryIo::new();
        let mut out = BufferedIo::new(Box::new(io));
        let mut muxer = AdtsMuxer::new();
        muxer.write_header(&mut out, &[Stream::new(0, params)])?;
        for p in packets {
            muxer.write_packet(&mut out, &Packet::from_slice(p))?;
        }
        muxer.write_trailer(&mut out)?;
        out.flush()?;
        let bytes = shared.lock().unwrap().clone();
        Ok(bytes)
    }

    #[test]
    fn asc_pce_is_rewritten_for_the_raw_block() {
        let info = parse_asc(&ASC_5_1_SIDE).unwrap();
        assert_eq!(info.chan_config, 0);
        assert_eq!(info.pce.unwrap(), PCE_5_1_SIDE.to_vec());
        // Standard configurations keep the two-byte config and no PCE.
        let info = parse_asc(&[0x12, 0x30]).unwrap();
        assert_eq!(info.chan_config, 6);
        assert!(info.pce.is_none());
    }

    #[test]
    fn asc_config_zero_without_pce_is_rejected() {
        assert_eq!(parse_asc(&[0x12, 0x00]).unwrap_err(), Error::InvalidData);
    }

    #[test]
    fn config_zero_pce_is_transferred_from_extradata() {
        let out = mux_5_1_side(&ASC_5_1_SIDE, &[&[0x21, 0x10, 0x00], &[0x21, 0x10, 0x00]]).unwrap();
        let hdr = parse_adts_header_buf(&out[..ADTS_HEADER_SIZE]).expect("header");
        assert_eq!(hdr.chan_config, 0);
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 8 + 3);
        assert_eq!(&out[ADTS_HEADER_SIZE..ADTS_HEADER_SIZE + 8], &PCE_5_1_SIDE);
        assert_eq!(
            &out[ADTS_HEADER_SIZE + 8..ADTS_HEADER_SIZE + 8 + 3],
            &[0x21, 0x10, 0x00]
        );
        // The PCE is written once: the second frame is copied unchanged.
        let second = ADTS_HEADER_SIZE + 8 + 3;
        let hdr = parse_adts_header_buf(&out[second..second + ADTS_HEADER_SIZE]).expect("header");
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 3);
        assert_eq!(&out[second + ADTS_HEADER_SIZE..], &[0x21, 0x10, 0x00]);
    }

    #[test]
    fn config_zero_preserves_a_packet_pce() {
        // Issue #424: with configuration 0, FFmpeg's adtsenc.c writes the
        // extradata PCE unconditionally on the first packet, even when the
        // access unit already begins with an in-band PCE element (0xA0). The
        // extradata PCE comes first, then the packet's own PCE; pce_size is
        // consumed afterwards.
        let mut first = PCE_5_1_SIDE.to_vec();
        first.extend_from_slice(&[0x21, 0x10]);
        let out = mux_5_1_side(&ASC_5_1_SIDE, &[&first, &[0x21, 0x10]]).unwrap();
        let hdr = parse_adts_header_buf(&out[..ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.chan_config, 0);
        // Frame 1: header + extradata PCE + in-band PCE + payload.
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 8 + 8 + 2);
        assert_eq!(&out[ADTS_HEADER_SIZE..ADTS_HEADER_SIZE + 8], &PCE_5_1_SIDE);
        assert_eq!(
            &out[ADTS_HEADER_SIZE + 8..ADTS_HEADER_SIZE + 16],
            &PCE_5_1_SIDE
        );
        assert_eq!(
            &out[ADTS_HEADER_SIZE + 16..ADTS_HEADER_SIZE + 18],
            &[0x21, 0x10]
        );
        // pce_size is consumed after the first packet: frame 2 has no prefix.
        let second = ADTS_HEADER_SIZE + 8 + 8 + 2;
        let hdr = parse_adts_header_buf(&out[second..second + ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 2);
        assert_eq!(&out[second + ADTS_HEADER_SIZE..], &[0x21, 0x10]);

        // Without extradata the first packet's PCE is enough for the stream.
        let out = mux_5_1_side(&[], &[&first, &[0x21, 0x10]]).unwrap();
        assert_eq!(&out[ADTS_HEADER_SIZE..ADTS_HEADER_SIZE + 8], &PCE_5_1_SIDE);
        let second = ADTS_HEADER_SIZE + 8 + 2;
        let hdr = parse_adts_header_buf(&out[second..second + ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 2);
        assert_eq!(&out[second + ADTS_HEADER_SIZE..], &[0x21, 0x10]);
    }

    #[test]
    fn config_zero_writes_extradata_pce_unconditionally() {
        // Issue #424 regression: FFmpeg writes the extradata PCE on the first
        // packet whenever pce_size is set, even if the access unit already
        // begins with a PCE element. pce_size is consumed after the first
        // packet, so later packets are not prefixed again.
        let mut pce_pkt = PCE_5_1_SIDE.to_vec();
        pce_pkt.extend_from_slice(&[0x21, 0x10]);
        let out = mux_5_1_side(&ASC_5_1_SIDE, &[&pce_pkt, &pce_pkt, &[0x21, 0x10]]).unwrap();

        // Frame 1: extradata PCE first, then the packet's own PCE.
        let hdr = parse_adts_header_buf(&out[..ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 8 + 8 + 2);
        assert_eq!(&out[ADTS_HEADER_SIZE..ADTS_HEADER_SIZE + 8], &PCE_5_1_SIDE);
        assert_eq!(
            &out[ADTS_HEADER_SIZE + 8..ADTS_HEADER_SIZE + 16],
            &PCE_5_1_SIDE
        );
        assert_eq!(
            &out[ADTS_HEADER_SIZE + 16..ADTS_HEADER_SIZE + 18],
            &[0x21, 0x10]
        );

        // Frame 2: pce_size consumed, the packet's PCE stands alone.
        let second = ADTS_HEADER_SIZE + 8 + 8 + 2;
        let hdr = parse_adts_header_buf(&out[second..second + ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 8 + 2);
        assert_eq!(
            &out[second + ADTS_HEADER_SIZE..second + ADTS_HEADER_SIZE + 8],
            &PCE_5_1_SIDE
        );
        assert_eq!(
            &out[second + ADTS_HEADER_SIZE + 8..second + ADTS_HEADER_SIZE + 10],
            &[0x21, 0x10]
        );

        // Frame 3: no PCE source left, nothing is prefixed.
        let third = second + ADTS_HEADER_SIZE + 8 + 2;
        let hdr = parse_adts_header_buf(&out[third..third + ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.frame_length as usize, ADTS_HEADER_SIZE + 2);
        assert_eq!(&out[third + ADTS_HEADER_SIZE..], &[0x21, 0x10]);
    }

    #[test]
    fn config_zero_without_any_pce_is_rejected() {
        // No extradata and no in-band PCE: the decoder could not configure
        // the stream from a configuration-0 header.
        assert_eq!(
            mux_5_1_side(&[], &[&[0x21, 0x10]]).unwrap_err(),
            Error::InvalidData
        );
    }

    #[test]
    fn failed_packet_keeps_the_pce_pending() {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout = layout_5_1_side();
        params.extradata = ASC_5_1_SIDE.to_vec();
        let (io, shared) = MemoryIo::new();
        let mut out = BufferedIo::new(Box::new(io));
        let mut muxer = AdtsMuxer::new();
        muxer
            .write_header(&mut out, &[Stream::new(0, params)])
            .unwrap();

        // Too large for the 13-bit frame length: rejected before any byte is
        // written, so the PCE must stay pending.
        let big = vec![0u8; ADTS_MAX_FRAME_BYTES];
        assert_eq!(
            muxer
                .write_packet(&mut out, &Packet::from_slice(&big))
                .err(),
            Some(Error::InvalidArgument)
        );
        // Same for a packet that already starts with a PCE.
        let mut big_pce = vec![0u8; ADTS_MAX_FRAME_BYTES];
        big_pce[0] = 0xa0;
        assert_eq!(
            muxer
                .write_packet(&mut out, &Packet::from_slice(&big_pce))
                .err(),
            Some(Error::InvalidArgument)
        );

        // The next packet still carries the transferred PCE.
        muxer
            .write_packet(&mut out, &Packet::from_slice(&[0x21, 0x10]))
            .unwrap();
        out.flush().unwrap();
        let bytes = shared.lock().unwrap().clone();
        assert_eq!(
            &bytes[ADTS_HEADER_SIZE..ADTS_HEADER_SIZE + 8],
            &PCE_5_1_SIDE
        );
    }

    #[test]
    fn asc_channel_config_overrides_the_layout() {
        // 12 30 is configuration 6 even though the layout maps to 0.
        let out = mux_5_1_side(&[0x12, 0x30], &[&[0x21, 0x10]]).unwrap();
        let hdr = parse_adts_header_buf(&out[..ADTS_HEADER_SIZE]).unwrap();
        assert_eq!(hdr.chan_config, 6);
        assert_eq!(&out[ADTS_HEADER_SIZE..], &[0x21, 0x10]);
    }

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
