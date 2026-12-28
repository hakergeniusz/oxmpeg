//! Native WavPack demuxer, ported from FFmpeg `libavformat/wvdec.c`
//! (with `wv.c`/`wv.h` for the block header).
//!
//! A WavPack file is a sequence of `wvpk` blocks. One "frame" can span
//! several blocks (multichannel audio, one block per channel pair) and is
//! emitted as one packet: all block headers and payloads concatenated,
//! exactly as FFmpeg's demuxer does.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, warn};

pub(crate) const WV_HEADER_SIZE: usize = 32;
/// Specs say the maximum block size is 1 MB.
const WV_BLOCK_LIMIT: u32 = 1_048_576;

const WV_MONO: u32 = 0x0000_0004;
const WV_DSD: u32 = 0x8000_0000;
const WV_FLAG_INITIAL_BLOCK: u32 = 1 << 11;
const WV_FLAG_FINAL_BLOCK: u32 = 1 << 12;

/// `AV_CH_LAYOUT_MONO` / `AV_CH_LAYOUT_STEREO`.
const AV_CH_LAYOUT_MONO: u32 = 0x4;
const AV_CH_LAYOUT_STEREO: u32 = 0x3;

/// `wv_rates` from `wvdec.c`; index 15 means "custom rate".
const WV_RATES: [i64; 16] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000, -1,
];

/// `WvHeader` from `libavformat/wv.h`.
#[derive(Clone, Copy, Default)]
pub struct WvHeader {
    /// Size of the block data, excluding the 32-byte header.
    pub blocksize: u32,
    pub version: u16,
    pub total_samples: u32,
    pub block_idx: u32,
    pub samples: u32,
    pub flags: u32,
    pub crc: u32,
    pub initial: bool,
    pub final_block: bool,
}

/// `ff_wv_parse_header()` from `libavformat/wv.c`.
pub fn parse_header(data: &[u8; WV_HEADER_SIZE]) -> Result<WvHeader> {
    if &data[0..4] != b"wvpk" {
        return Err(Error::InvalidData);
    }
    let mut h = WvHeader {
        blocksize: u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        version: u16::from_le_bytes([data[8], data[9]]),
        total_samples: u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
        block_idx: u32::from_le_bytes([data[16], data[17], data[18], data[19]]),
        samples: u32::from_le_bytes([data[20], data[21], data[22], data[23]]),
        flags: u32::from_le_bytes([data[24], data[25], data[26], data[27]]),
        crc: u32::from_le_bytes([data[28], data[29], data[30], data[31]]),
        initial: false,
        final_block: false,
    };
    if h.blocksize < 24 || h.blocksize > WV_BLOCK_LIMIT {
        return Err(Error::InvalidData);
    }
    h.blocksize -= 24;
    h.initial = h.flags & WV_FLAG_INITIAL_BLOCK != 0;
    h.final_block = h.flags & WV_FLAG_FINAL_BLOCK != 0;
    Ok(h)
}

fn u24le(data: &[u8]) -> u32 {
    u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16)
}

/// `wv_probe()` from `wvdec.c`.
fn wv_probe(buf: &[u8]) -> i32 {
    if buf.len() <= 32 {
        return 0;
    }
    let blocksize = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let version = u16::from_le_bytes([buf[8], buf[9]]);
    if &buf[0..4] == b"wvpk"
        && (24..=WV_BLOCK_LIMIT).contains(&blocksize)
        && (0x402..=0x410).contains(&version)
    {
        PROBE_SCORE_MAX
    } else {
        0
    }
}

/// One entry of the block index: the byte offset of a block header and that
/// block's index, which is the packet PTS in the `1/rate` time base (FFmpeg
/// sets `pkt->pts = wc->header.block_idx`).
#[derive(Clone, Copy)]
struct BlockIndex {
    /// Byte offset of the block header, usable with [`BufferedIo::seek`].
    pos: u64,
    /// Block index / packet PTS in the stream time base.
    timestamp: i64,
}

/// WavPack demuxer state, equivalent to FFmpeg's `WVContext`.
pub struct WvDemuxer {
    header: WvHeader,
    block_header: [u8; WV_HEADER_SIZE],
    rate: u32,
    chan: u32,
    bpp: u32,
    chmask: u32,
    multichannel: bool,
    block_parsed: bool,
    /// A block header must be read before the next packet (after a seek).
    need_header: bool,
    pos: u64,
    apetag_start: Option<u64>,
    eof: bool,
    /// Index of every block: byte offset -> block index (PTS). Built during
    /// `read_header` by scanning the stream, mirroring FFmpeg's generic index
    /// (`AVFMT_GENERIC_INDEX` in `wvdec.c` + `ff_index_search_timestamp` in
    /// `utils.c`), which the WavPack demuxer relies on for timestamp seeking.
    index: Vec<BlockIndex>,
}

impl WvDemuxer {
    /// Create a new demuxer.
    pub fn new() -> Self {
        Self {
            header: WvHeader::default(),
            block_header: [0; WV_HEADER_SIZE],
            rate: 0,
            chan: 0,
            bpp: 0,
            chmask: 0,
            multichannel: false,
            block_parsed: false,
            need_header: false,
            pos: 0,
            apetag_start: None,
            eof: false,
            index: Vec::new(),
        }
    }

    /// `wv_read_block_header()` from `wvdec.c`.
    fn read_block_header(&mut self, io: &mut BufferedIo) -> Result<WvHeader> {
        self.pos = io.tell()?;

        // Don't return bogus packets with the APE tag data.
        if let Some(start) = self.apetag_start
            && self.pos >= start
        {
            return Err(Error::Eof);
        }

        let data = io.read_up_to(WV_HEADER_SIZE)?;
        if data.len() != WV_HEADER_SIZE {
            return Err(Error::Eof);
        }
        let mut header = [0u8; WV_HEADER_SIZE];
        header.copy_from_slice(&data);
        self.block_header = header;

        let h = parse_header(&header)?;
        self.header = h;

        if h.version < 0x402 || h.version > 0x410 {
            debug!("wavpack: unsupported WV version 0x{:03X}", h.version);
            return Err(Error::PatchwelcomeNotImplemented);
        }

        // Blocks with zero samples carry no audio information.
        if h.samples == 0 {
            return Ok(h);
        }

        let flags = h.flags;
        let mut rate_x = 1u32;
        let bpp = ((flags & 3) + 1) << 3;
        let mut chan = 1 + u32::from(flags & WV_MONO == 0);
        let mut chmask = if flags & WV_MONO != 0 {
            AV_CH_LAYOUT_MONO
        } else {
            AV_CH_LAYOUT_STEREO
        };
        let mut rate = WV_RATES[((flags >> 23) & 0xF) as usize];
        self.multichannel = !(h.initial && h.final_block);
        if self.multichannel {
            chan = self.chan;
            chmask = self.chmask;
        }
        if (rate == -1 || chan == 0 || flags & WV_DSD != 0) && !self.block_parsed {
            let block_end = io.tell()?.saturating_add(u64::from(h.blocksize));
            if !io.is_seekable() {
                debug!("wavpack: cannot determine additional parameters");
                return Err(Error::InvalidData);
            }
            while io.tell()? < block_end {
                let Ok(id) = io.read_u8() else { break };
                let mut size = if id & 0x80 != 0 {
                    let mut b = [0u8; 3];
                    io.read_exact(&mut b)?;
                    u24le(&b)
                } else {
                    match io.read_u8() {
                        Ok(v) => u32::from(v),
                        Err(_) => break,
                    }
                };
                size <<= 1;
                if id & 0x40 != 0 {
                    size = size.wrapping_sub(1);
                }
                match id & 0x3F {
                    0xD => {
                        if size <= 1 {
                            debug!("wavpack: insufficient channel information");
                            return Err(Error::InvalidData);
                        }
                        chan = u32::from(io.read_u8()?);
                        match size - 2 {
                            0 => chmask = u32::from(io.read_u8()?),
                            1 => {
                                let mut b = [0u8; 2];
                                io.read_exact(&mut b)?;
                                chmask = u32::from(u16::from_le_bytes(b));
                            }
                            2 => {
                                let mut b = [0u8; 3];
                                io.read_exact(&mut b)?;
                                chmask = u24le(&b);
                            }
                            3 => {
                                let mut b = [0u8; 4];
                                io.read_exact(&mut b)?;
                                chmask = u32::from_le_bytes(b);
                            }
                            4 => {
                                io.skip(1)?;
                                chan |= (u32::from(io.read_u8()?) & 0xF) << 8;
                                chan += 1;
                                let mut b = [0u8; 3];
                                io.read_exact(&mut b)?;
                                chmask = u24le(&b);
                            }
                            5 => {
                                io.skip(1)?;
                                chan |= (u32::from(io.read_u8()?) & 0xF) << 8;
                                chan += 1;
                                let mut b = [0u8; 4];
                                io.read_exact(&mut b)?;
                                chmask = u32::from_le_bytes(b);
                            }
                            _ => {
                                debug!("wavpack: invalid channel info size {size}");
                                return Err(Error::InvalidData);
                            }
                        }
                    }
                    0xE => {
                        if size <= 1 {
                            debug!("wavpack: invalid DSD block");
                            return Err(Error::InvalidData);
                        }
                        rate_x = 1u32 << (io.read_u8()? & 0x1f);
                        if size > 1 {
                            io.skip(u64::from(size - 1))?;
                        }
                    }
                    0x27 => {
                        let mut b = [0u8; 3];
                        io.read_exact(&mut b)?;
                        rate = i64::from(u24le(&b));
                    }
                    _ => io.skip(u64::from(size))?,
                }
                if id & 0x40 != 0 {
                    io.skip(1)?;
                }
            }
            if rate == -1 || (rate as u64) * u64::from(rate_x) >= i32::MAX as u64 {
                debug!("wavpack: cannot determine custom sampling rate");
                return Err(Error::InvalidData);
            }
            io.seek(block_end - u64::from(h.blocksize))?;
        }

        if self.bpp == 0 {
            self.bpp = bpp;
        }
        if self.chan == 0 {
            self.chan = chan;
        }
        if self.chmask == 0 {
            self.chmask = chmask;
        }
        if self.rate == 0 {
            self.rate = (rate as u32).wrapping_mul(rate_x);
        }

        if flags != 0 && bpp != self.bpp {
            debug!("wavpack: bits per sample differ ({bpp} vs {})", self.bpp);
            return Err(Error::InvalidData);
        }
        if flags != 0 && !self.multichannel && chan != self.chan {
            debug!("wavpack: channels differ ({chan} vs {})", self.chan);
            return Err(Error::InvalidData);
        }
        if flags != 0
            && rate != -1
            && flags & WV_DSD == 0
            && (rate as u32).wrapping_mul(rate_x) != self.rate
        {
            debug!(
                "wavpack: sampling rate differs ({} vs {})",
                rate * i64::from(rate_x),
                self.rate
            );
            return Err(Error::InvalidData);
        }

        Ok(h)
    }

    /// `ff_index_search_timestamp()` over the block index: binary search for
    /// `wanted`, returning the last entry at or before it when seeking
    /// backward and the first entry at or after it otherwise. Results are
    /// clamped to the first/last block, so seeking before the first timestamp
    /// or past the last one lands on the nearest block (like FFmpeg).
    fn find_timestamp(&self, wanted: i64, flags: SeekFlags) -> Option<usize> {
        if self.index.is_empty() {
            return None;
        }
        let mut a: i64 = -1;
        let mut b: i64 = self.index.len() as i64;
        while b - a > 1 {
            let m = (a + b) >> 1;
            let timestamp = self.index[m as usize].timestamp;
            if timestamp >= wanted {
                b = m;
            }
            if timestamp <= wanted {
                a = m;
            }
        }
        let mut m = if flags.contains(SeekFlags::BACKWARD) {
            a
        } else {
            b
        };
        if m < 0 {
            m = 0;
        }
        if m >= self.index.len() as i64 {
            m = self.index.len() as i64 - 1;
        }
        Some(m as usize)
    }
}

impl Default for WvDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Locate an APE tag at the end of the file, mirroring the start computation
/// of `ff_ape_parse_tag()` (metadata itself is not exported yet).
fn find_ape_tag_start(io: &mut BufferedIo) -> Result<Option<u64>> {
    const APE_TAG_FOOTER_BYTES: u64 = 32;
    let file_size = io.size()?;
    if file_size < APE_TAG_FOOTER_BYTES {
        return Ok(None);
    }
    io.seek(file_size - APE_TAG_FOOTER_BYTES)?;
    let mut footer = [0u8; 8];
    io.read_exact(&mut footer)?;
    if &footer != b"APETAGEX" {
        return Ok(None);
    }
    let mut body = [0u8; 24];
    io.read_exact(&mut body)?;
    let version = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
    if version > 2000 {
        return Ok(None);
    }
    let tag_bytes = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    if tag_bytes.wrapping_sub(APE_TAG_FOOTER_BYTES as u32) > 16 * 1024 * 1024 {
        return Ok(None);
    }
    if u64::from(tag_bytes) > file_size - APE_TAG_FOOTER_BYTES {
        return Ok(None);
    }
    let fields = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
    if fields > 65536 {
        return Ok(None);
    }
    let flags = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
    // APE_TAG_FLAG_IS_HEADER: this is a header, not a footer.
    if flags & (1 << 29) != 0 {
        return Ok(None);
    }
    let mut total = u64::from(tag_bytes);
    // APE_TAG_FLAG_CONTAINS_HEADER
    if flags & (1 << 31) != 0 {
        total += APE_TAG_FOOTER_BYTES;
    }
    Ok(Some(file_size - total))
}

impl Demuxer for WvDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        loop {
            let h = self.read_block_header(io)?;
            if h.samples == 0 {
                io.skip(u64::from(h.blocksize))?;
            } else {
                break;
            }
        }

        // Position of the first block that carries audio: read_packet() starts
        // here, so the index scan below ends by restoring this position.
        let first_pos = self.pos;

        // Locate the trailing APE tag so the index scan stops before tag data.
        if io.is_seekable() {
            let cur = io.tell()?;
            self.apetag_start = find_ape_tag_start(io)?;
            io.seek(cur)?;
        }

        // Build an index of every block: byte offset of its header and its
        // block index, which is the packet PTS in the 1/rate time base. This
        // mirrors FFmpeg's generic index (wvdec.c uses AVFMT_GENERIC_INDEX and
        // libavformat/utils.c builds and searches it), which the WavPack
        // demuxer relies on for timestamp seeking.
        self.index.push(BlockIndex {
            pos: first_pos,
            timestamp: i64::from(self.header.block_idx),
        });
        loop {
            io.skip(u64::from(self.header.blocksize))?;
            match self.read_block_header(io) {
                Ok(_) => self.index.push(BlockIndex {
                    pos: self.pos,
                    timestamp: i64::from(self.header.block_idx),
                }),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }

        // Reset the demuxer so read_packet() emits from the first block,
        // exactly as if read_header() had stopped there.
        io.seek(first_pos)?;
        self.read_block_header(io)?;
        self.block_parsed = false;
        self.need_header = false;
        self.eof = false;

        let mut params = CodecParameters::new(CodecId::WavPack, MediaType::Audio);
        params.extradata = vec![
            (self.header.version & 0xFF) as u8,
            (self.header.version >> 8) as u8,
        ];
        params.sample_rate = self.rate;
        params.channel_layout = ChannelLayout::from_wav_channel_mask(self.chmask);
        params.bits_per_coded_sample = self.bpp;
        params.time_base = Rational::new(1, self.rate as i32);

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, self.rate as i32);
        if self.header.total_samples != 0xFFFF_FFFF {
            stream.duration = i64::from(self.header.total_samples);
        }
        let duration = stream.duration;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if self.eof {
            return Err(Error::Eof);
        }
        if self.block_parsed || self.need_header {
            match self.read_block_header(io) {
                Ok(_) => {}
                Err(Error::Eof) => {
                    self.eof = true;
                    return Err(Error::Eof);
                }
                Err(e) => return Err(e),
            }
        }
        self.need_header = false;

        let pos = self.pos;
        let mut data = Vec::with_capacity(WV_HEADER_SIZE + self.header.blocksize as usize);
        data.extend_from_slice(&self.block_header);
        let payload = io.read_up_to(self.header.blocksize as usize)?;
        if payload.len() != self.header.blocksize as usize {
            self.eof = true;
            return Err(Error::Eof);
        }
        data.extend_from_slice(&payload);

        while self.header.flags & WV_FLAG_FINAL_BLOCK == 0 {
            self.read_block_header(io)?;
            data.extend_from_slice(&self.block_header);
            let payload = io.read_up_to(self.header.blocksize as usize)?;
            if payload.len() != self.header.blocksize as usize {
                self.eof = true;
                return Err(Error::Eof);
            }
            data.extend_from_slice(&payload);
        }

        let mut packet = Packet::from_slice(&data);
        packet.stream_index = 0;
        packet.pos = pos as i64;
        packet.pts = i64::from(self.header.block_idx);
        if self.header.samples > i32::MAX as u32 {
            warn!(
                "wavpack: too many samples in block: {}",
                self.header.samples
            );
        } else {
            packet.duration = i64::from(self.header.samples);
        }
        self.block_parsed = true;
        Ok(packet)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 {
            return Err(Error::StreamNotFound);
        }
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            self.block_parsed = false;
            self.need_header = true;
            self.eof = false;
            return Ok(());
        }
        // FFmpeg's wv demuxer has no read_seek; it relies on the generic
        // packet index (AVFMT_GENERIC_INDEX). oxmpeg keeps that index in
        // `self.index`, built during read_header, and searches it by timestamp
        // (the block index, in the 1/rate time base).
        let index = self
            .find_timestamp(timestamp, flags)
            .ok_or(Error::InvalidArgument)?;
        let entry = self.index[index];
        io.seek(entry.pos)?;
        self.block_parsed = false;
        self.need_header = true;
        self.eof = false;
        Ok(())
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

struct WvDemuxerFactory;

impl DemuxerFactory for WvDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "wv",
            long_name: "WavPack",
            extensions: "wv",
            mime_types: "audio/x-wavpack",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        wv_probe(data.buf)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WvDemuxer::new()))
    }
}

inventory::submit!(&WvDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_format::io::IoContext;

    use super::*;

    fn header_bytes(blocksize: u32, version: u16, samples: u32, flags: u32) -> [u8; 32] {
        let mut h = [0u8; 32];
        h[0..4].copy_from_slice(b"wvpk");
        h[4..8].copy_from_slice(&blocksize.to_le_bytes());
        h[8..10].copy_from_slice(&version.to_le_bytes());
        h[12..16].copy_from_slice(&100u32.to_le_bytes());
        h[16..20].copy_from_slice(&7u32.to_le_bytes());
        h[20..24].copy_from_slice(&samples.to_le_bytes());
        h[24..28].copy_from_slice(&flags.to_le_bytes());
        h[28..32].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        h
    }

    #[test]
    fn parses_block_header() {
        let h = parse_header(&header_bytes(1024, 0x410, 441, 0x9)).unwrap();
        assert_eq!(h.blocksize, 1024 - 24);
        assert_eq!(h.version, 0x410);
        assert_eq!(h.total_samples, 100);
        assert_eq!(h.block_idx, 7);
        assert_eq!(h.samples, 441);
        assert_eq!(h.flags, 0x9);
        assert_eq!(h.crc, 0xDEAD_BEEF);
        assert!(!h.initial);
        assert!(!h.final_block);
    }

    #[test]
    fn rejects_bad_magic_and_size() {
        let mut h = header_bytes(1024, 0x410, 441, 0x9);
        h[0] = b'x';
        assert!(parse_header(&h).is_err());
        let h = header_bytes(8, 0x410, 441, 0x9);
        assert!(parse_header(&h).is_err());
    }

    #[test]
    fn probes_wavpack_files() {
        let h = header_bytes(1024, 0x410, 441, 0x9);
        let mut buf = h.to_vec();
        buf.push(0);
        assert_eq!(wv_probe(&buf), PROBE_SCORE_MAX);
        assert_eq!(wv_probe(b"not a wavpack file"), 0);
    }

    /// In-memory seekable I/O for tag-locating tests.
    struct MemIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let p = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = p.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn ape_footer(tag_bytes: u32, flags: u32) -> Vec<u8> {
        let mut footer = Vec::new();
        footer.extend_from_slice(b"APETAGEX");
        footer.extend_from_slice(&2000u32.to_le_bytes());
        footer.extend_from_slice(&tag_bytes.to_le_bytes());
        footer.extend_from_slice(&0u32.to_le_bytes());
        footer.extend_from_slice(&flags.to_le_bytes());
        footer.extend_from_slice(&[0u8; 8]);
        footer
    }

    fn buffered(data: Vec<u8>) -> BufferedIo {
        BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
    }

    #[test]
    fn locates_trailing_ape_tag() {
        let mut data = vec![0u8; 1000];
        data.extend_from_slice(&ape_footer(32, 0));
        let mut io = buffered(data);
        assert_eq!(find_ape_tag_start(&mut io).unwrap(), Some(1000));
    }

    #[test]
    fn ape_tag_with_header_starts_32_bytes_earlier() {
        // tag_bytes counts the items and the footer; the header flag adds
        // the 32-byte header on top.
        let mut data = vec![0u8; 1000];
        data.extend_from_slice(&[0u8; 16]);
        data.extend_from_slice(&ape_footer(48, 1 << 31));
        let file_size = data.len() as u64;
        let mut io = buffered(data);
        assert_eq!(
            find_ape_tag_start(&mut io).unwrap(),
            Some(file_size - 48 - 32)
        );
    }

    #[test]
    fn no_ape_tag_returns_none() {
        let mut io = buffered(vec![0u8; 1000]);
        assert_eq!(find_ape_tag_start(&mut io).unwrap(), None);
    }

    #[test]
    fn byte_seek_restarts_at_a_block_boundary() {
        // Two one-block frames with 100 samples each, payload filled with a
        // marker byte so packets can be compared.
        let mut data = Vec::new();
        for marker in [0xAAu8, 0xBB] {
            let h = header_bytes(32, 0x410, 100, WV_FLAG_INITIAL_BLOCK | WV_FLAG_FINAL_BLOCK);
            data.extend_from_slice(&h);
            data.extend_from_slice(&[marker; 8]);
        }
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();
        let first = dmx.read_packet(&mut io).unwrap();
        assert_eq!(first.data.data()[32], 0xAA);
        let second = dmx.read_packet(&mut io).unwrap();
        assert_eq!(second.data.data()[32], 0xBB);

        dmx.seek(&mut io, 0, 0, SeekFlags::BYTE).unwrap();
        let again = dmx.read_packet(&mut io).unwrap();
        assert_eq!(again.data.data(), first.data.data());
    }

    /// Build an in-memory WavPack stream of `count` one-block frames, each
    /// holding `samples` samples and a distinct marker byte at payload offset
    /// 0, so packets can be told apart and their PTS (block index) checked.
    fn make_stream(count: u32, samples: u32) -> Vec<u8> {
        let mut data = Vec::new();
        for i in 0..count {
            let marker = 0xA0u8.wrapping_add(i as u8);
            let mut h = header_bytes(
                32,
                0x410,
                samples,
                WV_FLAG_INITIAL_BLOCK | WV_FLAG_FINAL_BLOCK,
            );
            h[16..20].copy_from_slice(&i.to_le_bytes()); // block index == PTS
            data.extend_from_slice(&h);
            data.extend_from_slice(&[marker; 8]);
        }
        data
    }

    /// Read every packet of `dmx`, returning their PTS values in order.
    fn drain_pts(dmx: &mut WvDemuxer, io: &mut BufferedIo) -> Vec<i64> {
        let mut pts = Vec::new();
        loop {
            match dmx.read_packet(io) {
                Ok(pkt) => pts.push(pkt.pts),
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected read error: {e:?}"),
            }
        }
        pts
    }

    #[test]
    fn timestamp_seek_lands_on_requested_block() {
        let data = make_stream(5, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();
        // read_header scans the whole stream and indexes every block.
        assert_eq!(dmx.index.len(), 5);
        assert_eq!(
            dmx.index.iter().map(|e| e.timestamp).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );

        // Seek to block index 2: the next packet must be block 2 (marker 0xA2).
        dmx.seek(&mut io, 0, 2, SeekFlags::empty()).unwrap();
        let pkt = dmx.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 2);
        assert_eq!(pkt.data.data()[32], 0xA2);

        // Reading continues forward from there.
        let pts = drain_pts(&mut dmx, &mut io);
        assert_eq!(pts, [3, 4]);
    }

    #[test]
    fn timestamp_seek_before_first_clamps_to_first_block() {
        let data = make_stream(4, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();

        dmx.seek(&mut io, 0, -5, SeekFlags::empty()).unwrap();
        let pkt = dmx.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 0);
        assert_eq!(pkt.data.data()[32], 0xA0);
    }

    #[test]
    fn timestamp_seek_past_last_clamps_to_last_block() {
        let data = make_stream(4, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();

        dmx.seek(&mut io, 0, 1000, SeekFlags::empty()).unwrap();
        let pkt = dmx.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 3);
        assert_eq!(pkt.data.data()[32], 0xA3);
    }

    #[test]
    fn timestamp_seek_backward_lands_at_or_before() {
        let data = make_stream(6, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();

        // BACKWARD to timestamp 3 lands on block 3 (<= 3).
        dmx.seek(&mut io, 0, 3, SeekFlags::BACKWARD).unwrap();
        assert_eq!(dmx.read_packet(&mut io).unwrap().pts, 3);

        // BACKWARD to timestamp 2 lands on block 2 (<= 2).
        dmx.seek(&mut io, 0, 2, SeekFlags::BACKWARD).unwrap();
        assert_eq!(dmx.read_packet(&mut io).unwrap().pts, 2);
    }

    #[test]
    fn timestamp_seek_without_header_is_rejected() {
        let data = make_stream(3, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        assert!(dmx.seek(&mut io, 0, 0, SeekFlags::empty()).is_err());
    }

    #[test]
    fn timestamp_seek_then_byte_seek_restart_roundtrips() {
        let data = make_stream(3, 100);
        let mut io = buffered(data);
        let mut dmx = WvDemuxer::new();
        dmx.read_header(&mut io).unwrap();

        dmx.seek(&mut io, 0, 1, SeekFlags::empty()).unwrap();
        assert_eq!(dmx.read_packet(&mut io).unwrap().pts, 1);

        dmx.seek(&mut io, 0, 0, SeekFlags::BYTE).unwrap();
        let pts = drain_pts(&mut dmx, &mut io);
        assert_eq!(pts, [0, 1, 2]);
    }
}
