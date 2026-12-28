// Native CAF (Apple Core Audio Format) demuxer for oxmpeg.
//
// C reference:
//   libavformat/cafdec.c  (probe, read_header, read_desc_chunk, read_pakt_chunk,
//                          read_info_chunk, read_packet, read_seek)
//   libavformat/isom.h    (ff_mov_get_lpcm_codec_id)
//   libavformat/mov_chan.c (ff_mov_read_chan)
//
// Scope: the CAF container is parsed in full (desc/data/pakt/chan/info/kuki and
// unknown chunks are skipped), packets are framed exactly like FFmpeg, and the
// `lpcm` essence maps to the matching oxmpeg PCM codec. Variable-size packets
// (which need a packet table plus index entries) are rejected; constant-size
// packets, the case every LPCM file uses, are supported.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::{BufferedIo, read_tag};
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, warn};

/// Maximum packet size, `CAF_MAX_PKT_SIZE` in cafdec.c.
const CAF_MAX_PKT_SIZE: usize = 4096;

/// Upper bound for a chunk payload we materialize in memory while parsing.
const MAX_CHUNK_PARSE: u64 = 1 << 20;

/// Parsed packet table (`pakt`) values, mirroring the fields read in
/// `read_pakt_chunk()`.
#[derive(Debug, Clone, Copy)]
struct Pakt {
    num_packets: i64,
    valid_frames: i64,
    priming: u32,
    remainder: u32,
}

/// CAF demuxer state, mirroring `CafContext` plus the stream bookkeeping.
pub struct CafDemuxer {
    bytes_per_packet: u32,
    frames_per_packet: u32,
    num_packets: i64,
    packet_cnt: i64,
    frame_cnt: i64,
    data_start: u64,
    /// Raw data size in bytes, or -1 when the data chunk size is unknown.
    data_size: i64,
    remainder: u32,
    /// Decoded samples to skip on the next packet (`caf->skip_samples` in
    /// FFmpeg). Initialized to the packet-table priming and cleared after the
    /// first packet that carries it.
    skip_samples: u32,
    /// Valid (trimmed) stream duration in frames, matching FFmpeg's
    /// `st->duration` used by the skip/discard calculation.
    valid_duration: i64,
    pakt: Option<Pakt>,
    header_read: bool,
}

impl CafDemuxer {
    pub fn new() -> Self {
        Self {
            bytes_per_packet: 0,
            frames_per_packet: 0,
            num_packets: 0,
            packet_cnt: 0,
            frame_cnt: 0,
            data_start: 0,
            data_size: 0,
            remainder: 0,
            skip_samples: 0,
            valid_duration: 0,
            pakt: None,
            header_read: false,
        }
    }

    /// `read_desc_chunk()`: parse the 32-byte audio description payload.
    fn read_desc_chunk(&mut self, io: &mut BufferedIo) -> Result<CodecParameters> {
        let rate_bits = io.read_u64be()?;
        let rate = f64::from_bits(rate_bits);
        // av_clipd(av_int2double(...), 0, INT_MAX)
        let sample_rate = if rate.is_nan() {
            0
        } else {
            rate.clamp(0.0, i32::MAX as f64) as u32
        };
        let codec_tag = io.read_u32le()?;
        let tag_bytes = codec_tag.to_le_bytes();
        let flags = io.read_u32be()?;
        self.bytes_per_packet = io.read_u32be()?;
        self.frames_per_packet = io.read_u32be()?;
        let channels = io.read_u32be()?;
        let bits_per_channel = io.read_u32be()?;

        // The C code reads these into signed ints and rejects negative values.
        if self.bytes_per_packet > i32::MAX as u32
            || self.frames_per_packet > i32::MAX as u32
            || channels > i32::MAX as u32
        {
            return Err(Error::InvalidData);
        }
        if sample_rate == 0 || channels == 0 {
            return Err(Error::InvalidData);
        }

        let codec_id = if &tag_bytes == b"lpcm" {
            lpcm_codec_id(bits_per_channel, flags)
        } else {
            caf_codec_id_from_tag(&tag_bytes)
        };

        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = sample_rate;
        params.codec_tag = codec_tag;
        params.block_align = self.bytes_per_packet;
        params.bits_per_coded_sample = bits_per_channel;
        params.channel_layout = default_channel_layout(channels);
        params.sample_format = codec_id_to_sample_format(codec_id);

        // Constant-size packets give a bit rate without a packet table.
        if self.frames_per_packet > 0 && self.bytes_per_packet > 0 {
            let bit_rate = u128::from(sample_rate) * u128::from(self.bytes_per_packet) * 8
                / u128::from(self.frames_per_packet);
            params.bit_rate = bit_rate.min(i64::MAX as u128) as i64;
        }

        debug!(
            sample_rate,
            ?codec_id,
            codec_tag,
            flags,
            bytes_per_packet = self.bytes_per_packet,
            frames_per_packet = self.frames_per_packet,
            channels,
            bits_per_channel,
            "CAF desc chunk"
        );
        Ok(params)
    }

    /// `read_pakt_chunk()`: packet table values used for duration/priming.
    fn read_pakt_chunk(&mut self, io: &mut BufferedIo) -> Result<()> {
        let num_packets = io.read_u64be()?;
        let valid_frames = io.read_u64be()?;
        let priming = io.read_u32be()?;
        let remainder = io.read_u32be()?;

        // Both are SInt32 in the file format; reject values the C code's
        // unsigned-to-signed truncation would make negative.
        if num_packets > i64::MAX as u64
            || valid_frames > i64::MAX as u64
            || priming > i32::MAX as u32
            || remainder > i32::MAX as u32
            || valid_frames > i64::MAX as u64 - u64::from(priming) - u64::from(remainder)
        {
            return Err(Error::InvalidData);
        }

        self.pakt = Some(Pakt {
            num_packets: num_packets as i64,
            valid_frames: valid_frames as i64,
            priming,
            remainder,
        });
        self.remainder = remainder;
        self.skip_samples = priming;
        self.frame_cnt = -(i64::from(priming));
        Ok(())
    }
}

impl Default for CafDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `ff_get_pcm_code_id()` as called by `ff_mov_get_lpcm_codec_id()` for CAF.
///
/// CAF linear PCM flags: bit 0 = float, bit 1 = little-endian. The C caller
/// passes `(flags ^ 0x2) | 0x4`, which flips the endianness bit (CAF marks
/// little-endian, MOV marks big-endian) and forces the signed-integer flag.
fn lpcm_codec_id(bits: u32, flags: u32) -> CodecId {
    if bits == 0 || bits > 64 {
        return CodecId::None;
    }
    let float = flags & 1 != 0;
    let big_endian = (flags ^ 0x2) & 0x2 != 0;

    if float {
        match (bits, big_endian) {
            (32, false) => CodecId::PcmF32le,
            (32, true) => CodecId::PcmF32be,
            (64, false) => CodecId::PcmF64le,
            (64, true) => CodecId::PcmF64be,
            _ => CodecId::None,
        }
    } else {
        // The C code rounds the bit depth up to whole bytes and indexes the
        // signed branch (sflags has bit 2 set).
        match ((bits + 7) >> 3, big_endian) {
            (1, _) => CodecId::PcmS8,
            (2, false) => CodecId::PcmS16le,
            (2, true) => CodecId::PcmS16be,
            (3, false) => CodecId::PcmS24le,
            (3, true) => CodecId::PcmS24be,
            (4, false) => CodecId::PcmS32le,
            (4, true) => CodecId::PcmS32be,
            // 64-bit integer PCM has no CodecId in oxmpeg yet.
            _ => CodecId::None,
        }
    }
}

fn codec_id_to_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        // A-law / mu-law are decoded to signed 16-bit PCM.
        CodecId::PcmAlaw | CodecId::PcmMulaw => SampleFormat::S16,
        _ => SampleFormat::None,
    }
}

/// Fallback layout when there is no usable `chan` chunk.
fn default_channel_layout(channels: u32) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

/// `ff_mov_read_chan()` for the subset CAF files use: an explicit bitmap, or
/// one of the common layout tags. Returns `None` when the chunk carries no
/// information we can map.
fn read_chan_chunk(io: &mut BufferedIo, size: u64, channels: i32) -> Result<Option<ChannelLayout>> {
    if size < 12 {
        return Err(Error::InvalidData);
    }
    let layout_tag = io.read_u32be()?;
    let bitmap = io.read_u32be()?;
    let num_descr = io.read_u32be()?;
    if size < 12 + u64::from(num_descr) * 20 {
        return Ok(None);
    }

    const USE_BITMAP: u32 = 1 << 16;
    let layout = if layout_tag == USE_BITMAP {
        let count = bitmap.count_ones() as i32;
        if count == channels || channels == 0 {
            Some(ChannelLayout::from_wav_channel_mask(bitmap))
        } else {
            None
        }
    } else {
        match layout_tag >> 16 {
            100 => Some(ChannelLayout::mono()),
            101 => Some(ChannelLayout::stereo()),
            121 => Some(ChannelLayout::surround_5_1()),
            128 => Some(ChannelLayout::surround_7_1()),
            _ => None,
        }
    };

    // Skip the rest of the chunk (channel descriptions, if any).
    let consumed = 12;
    if size > consumed {
        io.skip(size - consumed)?;
    }
    Ok(layout)
}

/// Map a CAF codec tag to a CodecId, mirroring `ff_codec_caf_tags`.
fn caf_codec_id_from_tag(tag: &[u8; 4]) -> CodecId {
    match tag {
        b"aac " | b"aacl" => CodecId::Aac,
        b"ac-3" => CodecId::Ac3,
        b"alac" => CodecId::Alac,
        b"alaw" => CodecId::PcmAlaw,
        b"ulaw" => CodecId::PcmMulaw,
        b"flac" => CodecId::Flac,
        b"opus" => CodecId::Opus,
        b".mp1" => CodecId::Mp1,
        b".mp2" => CodecId::Mp2,
        b".mp3" => CodecId::Mp3,
        // ADPCM CAF cookies carry codec-specific `wave`/WAVEFORMATEX data
        // (FFmpeg parses via ff_mov_read_wfex). Until we parse that format,
        // leave these tags unmapped to avoid exposing a recognized codec with
        // raw/wrong extradata.
        b"lpcm" => CodecId::None, // handled separately
        _ => CodecId::None,
    }
}

struct BufCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BufCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.buf.len() {
            return Err(Error::InvalidData);
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn read_u16be(&mut self) -> Result<u16> {
        if self.remaining() < 2 {
            return Err(Error::InvalidData);
        }
        let v = u16::from_be_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
    fn read_u32be(&mut self) -> Result<u32> {
        if self.remaining() < 4 {
            return Err(Error::InvalidData);
        }
        let v = u32::from_be_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }
    fn read_u24be(&mut self) -> Result<u32> {
        if self.remaining() < 3 {
            return Err(Error::InvalidData);
        }
        let v = ((self.buf[self.pos] as u32) << 16)
            | ((self.buf[self.pos + 1] as u32) << 8)
            | (self.buf[self.pos + 2] as u32);
        self.pos += 3;
        Ok(v)
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(Error::InvalidData);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        if self.remaining() < n {
            return Err(Error::InvalidData);
        }
        self.pos += n;
        Ok(())
    }
}

/// MPEG-4 descriptor variable-length encoding, mirroring ff_mp4_read_descr_len().
fn mp4_read_descr_len(c: &mut BufCursor<'_>) -> Result<u32> {
    let mut len = 0u32;
    let mut count = 4;
    while count > 0 {
        count -= 1;
        let b = c.read_u8()?;
        len = (len << 7) | u32::from(b & 0x7f);
        if (b & 0x80) == 0 {
            break;
        }
    }
    Ok(len)
}

/// Read an MPEG-4 descriptor tag and length, mirroring ff_mp4_read_descr().
fn mp4_read_descr(c: &mut BufCursor<'_>) -> Result<(u8, u32)> {
    let tag = c.read_u8()?;
    let len = mp4_read_descr_len(c)?;
    Ok((tag, len))
}

/// Parse an ES descriptor header, mirroring ff_mp4_parse_es_descr().
fn mp4_parse_es_descr(c: &mut BufCursor<'_>) -> Result<()> {
    let _es_id = c.read_u16be()?;
    let flags = c.read_u8()?;
    if (flags & 0x80) != 0 {
        // streamDependenceFlag
        c.read_u16be()?;
    }
    if (flags & 0x40) != 0 {
        // URL_Flag
        let len = c.read_u8()? as usize;
        c.skip(len)?;
    }
    if (flags & 0x20) != 0 {
        // OCRstreamFlag
        c.read_u16be()?;
    }
    Ok(())
}

/// Parse AAC ESDS magic cookie and extract DecoderSpecificInfo (AudioSpecificConfig).
/// Mirrors ff_mov_read_esds() / ff_mp4_read_dec_config_descr() for the fields we need.
fn parse_aac_esds(data: &[u8]) -> Result<Vec<u8>> {
    const MP4_ES_DESCR_TAG: u8 = 0x03;
    const MP4_DEC_CONFIG_DESCR_TAG: u8 = 0x04;

    let mut c = BufCursor::new(data);
    if c.remaining() == 0 {
        return Err(Error::InvalidData);
    }

    let first = c.read_u8()?;
    let tag = if first == MP4_ES_DESCR_TAG {
        let _len = mp4_read_descr_len(&mut c)?;
        MP4_ES_DESCR_TAG
    } else {
        // version/flags prefix: skip remaining 3 bytes, then read descriptor
        c.skip(3)?;
        let (t, _len) = mp4_read_descr(&mut c)?;
        t
    };

    if tag == MP4_ES_DESCR_TAG {
        mp4_parse_es_descr(&mut c)?;
    } else {
        // ff_mov_read_esds: avio_rb16(pb); /* ID */
        c.read_u16be()?;
    }

    let (tag, _len) = mp4_read_descr(&mut c)?;
    if tag != MP4_DEC_CONFIG_DESCR_TAG {
        return Err(Error::InvalidData);
    }
    read_dec_config_descr(&mut c)
}

fn read_dec_config_descr(c: &mut BufCursor<'_>) -> Result<Vec<u8>> {
    const MP4_DEC_SPECIFIC_DESCR_TAG: u8 = 0x05;

    let _object_type_id = c.read_u8()?;
    let _stream_type = c.read_u8()?;
    let _buffer_size_db = c.read_u24be()?;
    let _max_bitrate = c.read_u32be()?;
    let _avg_bitrate = c.read_u32be()?;

    if c.remaining() == 0 {
        return Err(Error::InvalidData);
    }
    let (tag, len) = mp4_read_descr(c)?;
    if tag != MP4_DEC_SPECIFIC_DESCR_TAG {
        return Err(Error::InvalidData);
    }
    if len == 0 || len > (1 << 30) {
        return Err(Error::InvalidData);
    }
    let bytes = c.read_bytes(len as usize)?;
    Ok(bytes.to_vec())
}

/// Read CAF kuki (magic cookie) chunk, mirroring FFmpeg read_kuki_chunk().
fn read_kuki_chunk(data: &[u8], size: u64, params: &mut CodecParameters) -> Result<()> {
    if size > (i32::MAX as u64 - 64) {
        return Err(Error::InvalidData);
    }

    match params.codec_id {
        CodecId::Aac => {
            let extradata = parse_aac_esds(data)?;
            if extradata.is_empty() || params.codec_id != CodecId::Aac {
                return Err(Error::InvalidData);
            }
            params.extradata = extradata;
        }
        CodecId::Alac => {
            const ALAC_PREAMBLE: usize = 12;
            const ALAC_HEADER: usize = 36;
            const ALAC_NEW_KUKI: usize = 24;
            if data.len() < ALAC_NEW_KUKI || size < ALAC_NEW_KUKI as u64 {
                return Err(Error::InvalidData);
            }
            let mut extradata = vec![0u8; ALAC_HEADER];
            if data.len() >= ALAC_PREAMBLE && &data[4..12] == b"frmaalac" {
                // Old style cookie: skip 12-byte preamble, read 36-byte header.
                if data.len() < ALAC_PREAMBLE + ALAC_HEADER
                    || size < (ALAC_PREAMBLE + ALAC_HEADER) as u64
                {
                    return Err(Error::InvalidData);
                }
                extradata.copy_from_slice(&data[ALAC_PREAMBLE..ALAC_PREAMBLE + ALAC_HEADER]);
            } else {
                // New style cookie: fabricate the 12-byte header.
                extradata[0..4].copy_from_slice(&36u32.to_be_bytes());
                extradata[4..8].copy_from_slice(b"alac");
                extradata[8..12].copy_from_slice(&0u32.to_be_bytes());
                extradata[12..24].copy_from_slice(&data[0..12]);
                if data.len() < ALAC_NEW_KUKI {
                    return Err(Error::InvalidData);
                }
                extradata[24..36].copy_from_slice(&data[12..24]);
            }
            params.extradata = extradata;
        }
        CodecId::Flac => {
            // First 4 bytes: size of embedded dfLa box (top byte must be 0).
            // Next 4 bytes: 'dfLa' tag.
            if data.len() < 8 {
                return Err(Error::InvalidData);
            }
            let dfla_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            let tag = &data[4..8];
            if (dfla_size >> 24) != 0 || tag != b"dfLa" {
                return Err(Error::InvalidData);
            }
            // ff_isom_read_dfla reads 8-byte header then STREAMINFO (34 bytes).
            // data layout here: [dfla_size(4)][dfLa(4)][header(8)][streaminfo(34)...]
            const FLAC_STREAMINFO_SIZE: usize = 34;
            let payload = &data[8..];
            if payload.len() < 8 + FLAC_STREAMINFO_SIZE {
                return Err(Error::InvalidData);
            }
            // header[0] must be 0, and header[4..8] must be a STREAMINFO block header.
            let header = &payload[0..8];
            if header[0] != 0 {
                return Err(Error::InvalidData);
            }
            // is_flac_streaminfo: type == 0 (STREAMINFO) and size == 34
            let block_header = &header[4..8];
            let block_type = block_header[0] & 0x7f;
            let block_size = ((block_header[1] as usize) << 16)
                | ((block_header[2] as usize) << 8)
                | (block_header[3] as usize);
            if block_type != 0 || block_size != FLAC_STREAMINFO_SIZE {
                return Err(Error::InvalidData);
            }
            params.extradata = payload[8..8 + FLAC_STREAMINFO_SIZE].to_vec();
        }
        CodecId::Opus => {
            // Synthesize OpusHead, mirroring FFmpeg. Pre-skip is patched at end of header.
            if params.channel_layout.nb_channels > 2 {
                return Err(Error::PatchwelcomeNotImplemented);
            }
            let mut extradata = vec![0u8; 19];
            extradata[0..8].copy_from_slice(b"OpusHead");
            extradata[8] = 1; // version
            extradata[9] = params.channel_layout.nb_channels as u8;
            // pre-skip (little-endian u16) at [10..12] - set to 0 here, fixed later
            extradata[10] = 0;
            extradata[11] = 0;
            // input sample rate (little-endian u32) at [12..16]
            extradata[12..16].copy_from_slice(&(params.sample_rate).to_le_bytes());
            // output gain (little-endian u16) at [16..18]
            extradata[16] = 0;
            extradata[17] = 0;
            // channel mapping family
            extradata[18] = 0;
            params.extradata = extradata;
        }
        _ => {
            // Default: ff_get_extradata() equivalent - store raw cookie bytes.
            if !data.is_empty() {
                params.extradata = data.to_vec();
            }
        }
    }

    Ok(())
}

/// `read_info_chunk()`: a count followed by NUL-terminated key/value pairs.
fn read_info_chunk(io: &mut BufferedIo, size: u64, metadata: &mut Metadata) -> Result<()> {
    let nb_entries = io.read_u32be()?;
    if 3 * u64::from(nb_entries) > size {
        return Ok(());
    }
    for _ in 0..nb_entries {
        let key = read_c_string(io)?;
        let value = read_c_string(io)?;
        if key.is_empty() {
            continue;
        }
        metadata.set(key, value);
    }
    Ok(())
}

/// Read a NUL-terminated string, keeping at most 1024 bytes like the C
/// `avio_get_str()` buffers.
fn read_c_string(io: &mut BufferedIo) -> Result<String> {
    let mut bytes = Vec::new();
    loop {
        match io.read_u8() {
            Ok(0) => break,
            Ok(b) => {
                if bytes.len() < 1024 {
                    bytes.push(b);
                }
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

impl Demuxer for CafDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        if read_tag(io)? != *b"caff" {
            return Err(Error::InvalidData);
        }
        let _version = io.read_u16be()?;
        let _file_flags = io.read_u16be()?;

        if read_tag(io)? != *b"desc" {
            return Err(Error::InvalidData);
        }
        if io.read_u64be()? != 32 {
            return Err(Error::InvalidData);
        }
        let mut params = self.read_desc_chunk(io)?;
        let mut metadata = Metadata::new();
        let mut chan_layout: Option<ChannelLayout> = None;
        let mut found_data = false;

        loop {
            // Stop at the data chunk when seeking is unsupported or its size
            // is unknown: the payload is streamed from here on.
            if found_data && (self.data_size < 0 || !io.is_seekable()) {
                break;
            }

            let tag = match read_tag(io) {
                Ok(tag) => tag,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let size = match io.read_u64be() {
                Ok(size) => size,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let pos = io.tell()?;
            if pos.checked_add(size).is_none() {
                return Err(Error::InvalidData);
            }

            match &tag {
                b"data" => {
                    let _edit_count = io.read_u32be()?;
                    self.data_start = io.tell()?;
                    self.data_size = if size > i64::MAX as u64 {
                        -1
                    } else {
                        size as i64 - 4
                    };
                    if self.data_size > 0 && io.is_seekable() {
                        io.skip(self.data_size as u64)?;
                    }
                    found_data = true;
                }
                b"chan" => {
                    if let Some(layout) =
                        read_chan_chunk(io, size, params.channel_layout.nb_channels)?
                    {
                        chan_layout = Some(layout);
                    }
                }
                b"kuki" => {
                    let len = size.min(MAX_CHUNK_PARSE) as usize;
                    if len > 0 {
                        let data = io.read_bytes(len)?;
                        read_kuki_chunk(&data, size, &mut params)?;
                    }
                }
                b"pakt" => {
                    if size < 24 {
                        return Err(Error::InvalidData);
                    }
                    self.read_pakt_chunk(io)?;
                }
                b"info" => {
                    read_info_chunk(io, size, &mut metadata)?;
                }
                // `free` and unknown chunks are skipped below, like FFmpeg.
                _ => {}
            }

            // Skip the rest of the chunk, without skipping data on pipes.
            if size > 0 && (&tag != b"data" || io.is_seekable()) {
                if io.is_seekable() {
                    io.seek(pos + size)?;
                } else {
                    let consumed = io.tell()? - pos;
                    if consumed < size {
                        io.skip(size - consumed)?;
                    }
                }
            }
        }

        if !found_data {
            return Err(Error::InvalidData);
        }

        if let Some(layout) = chan_layout
            && layout.nb_channels == params.channel_layout.nb_channels
        {
            params.channel_layout = layout;
        }

        let mut nb_frames = 0i64;
        if let Some(pakt) = self.pakt {
            nb_frames = pakt.valid_frames + i64::from(pakt.priming) + i64::from(pakt.remainder);
            // Mirror FFmpeg: set Opus pre-skip from priming once known.
            if params.codec_id == CodecId::Opus && params.extradata.len() == 19 {
                if pakt.priming > u16::MAX as u32 {
                    warn!(
                        priming = pakt.priming,
                        "CAF Opus pre-skip exceeds u16 OpusHead field; clamping"
                    );
                }
                let pre_skip = pakt.priming.min(u16::MAX as u32) as u16;
                params.extradata[10..12].copy_from_slice(&pre_skip.to_le_bytes());
            }
        }
        let duration = if self.bytes_per_packet > 0 && self.frames_per_packet > 0 {
            if self.data_size > 0 {
                nb_frames = (self.data_size as u64 / u64::from(self.bytes_per_packet)) as i64
                    * i64::from(self.frames_per_packet);
            }
            if let Some(pakt) = self.pakt {
                // read_pakt_chunk() may run before the data chunk is known,
                // so a zero packet count is completed from the data size.
                let mut num_packets = pakt.num_packets;
                if num_packets == 0 {
                    if self.data_size > 0 {
                        num_packets = self.data_size / i64::from(self.bytes_per_packet);
                    } else {
                        num_packets = nb_frames / i64::from(self.frames_per_packet)
                            + i64::from(nb_frames % i64::from(self.frames_per_packet) != 0);
                    }
                }
                // FFmpeg read_pakt_chunk(): compute duration minus priming,
                // reject if it is smaller than remainder, then subtract remainder.
                let duration =
                    i64::from(self.frames_per_packet) * num_packets - i64::from(pakt.priming);
                if duration < i64::from(pakt.remainder) {
                    return Err(Error::InvalidData);
                }
                self.num_packets = num_packets;
                duration - i64::from(pakt.remainder)
            } else {
                self.num_packets = nb_frames / i64::from(self.frames_per_packet);
                nb_frames
            }
        } else {
            // Variable packet sizes need the packet table and its index
            // entries; not implemented here.
            return Err(Error::InvalidData);
        };

        // Position the stream at the start of the data payload.
        if self.data_size >= 0 {
            io.seek(self.data_start)?;
        }

        self.header_read = true;
        self.valid_duration = duration;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, stream.codec_params.sample_rate as i32);
        stream.duration = duration;
        stream.nb_frames = nb_frames;

        debug!(
            data_start = self.data_start,
            data_size = self.data_size,
            block_align = stream.codec_params.block_align,
            duration,
            nb_frames,
            sample_rate = stream.codec_params.sample_rate,
            "CAF header"
        );

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }

        let pos = io.tell()?;
        let mut left = CAF_MAX_PKT_SIZE as i64;
        if self.data_size > 0 {
            // Exact signed difference: a position past the data end is an
            // error, not EOF (cafdec.c computes this in int64_t).
            let end = i128::from(self.data_start) + i128::from(self.data_size);
            let left_exact = end - i128::from(pos);
            if left_exact == 0 {
                return Err(Error::Eof);
            }
            if left_exact < 0 {
                return Err(Error::InvalidData);
            }
            left = left_exact.min(i128::from(i64::MAX)) as i64;
        }

        let mut pkt_frames = i64::from(self.frames_per_packet);
        let mut pkt_size = i64::from(self.bytes_per_packet);

        if pkt_size > 0 && pkt_frames == 1 {
            // Frame a whole number of samples into one packet (pcm_packet_size).
            pkt_size = (CAF_MAX_PKT_SIZE as i64 / pkt_size) * pkt_size;
            pkt_size = pkt_size.min(left);
            pkt_frames = pkt_size / i64::from(self.bytes_per_packet);
        } else if pkt_frames < 1 || pkt_size < 1 {
            return Err(Error::InvalidData);
        }

        if pkt_size > left {
            return Err(Error::InvalidData);
        }

        let data = io.read_up_to(pkt_size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }

        let mut pkt = Packet::new();
        pkt.data = oxmpeg_core::buffer::Buffer::from_slice(&data);
        pkt.duration = pkt_frames;
        pkt.pts = self.frame_cnt;
        pkt.dts = self.frame_cnt;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pos = pos as i64;

        // FFmpeg's cafdec.c read_packet() attaches AV_PKT_DATA_SKIP_SAMPLES
        // side data (10 bytes: skip_start u32le, discard_end u32le, two
        // reason bytes) when priming and/or remainder apply. Priming is sent
        // on the first packet; discard is the number of decoded samples past
        // the valid duration that fall inside this packet.
        //
        // Divergence: FFmpeg rescales skip/discard via trim_samples() (AAC
        // implicit-SBR time base case) and, for ALAC/FLAC/Opus remainder,
        // derives coded samples with ff_mov_packet_samples() before trimming.
        // This demuxer currently supports only constant-frame packets
        // (lpcm/alaw/ulaw mapped); those cases do not apply here.
        let mut discard: u32 = 0;
        if self.remainder > 0 {
            let end = self.frame_cnt.saturating_add(pkt_frames);
            let over = (end - self.valid_duration).clamp(0, pkt_frames);
            discard = u32::try_from(over).unwrap_or(u32::MAX);
        }
        if self.skip_samples > 0 || discard > 0 {
            let mut side = Vec::with_capacity(10);
            side.extend_from_slice(&self.skip_samples.to_le_bytes());
            side.extend_from_slice(&discard.to_le_bytes());
            side.push(0); // reason for start skip
            side.push(0); // reason for end discard
            pkt.side_data.push(oxmpeg_core::packet::PacketSideData {
                data_type: PacketSideDataType::SkipSamples,
                data: side,
            });
            self.skip_samples = 0;
        }

        self.packet_cnt += 1;
        self.frame_cnt += pkt_frames;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read || stream_index != 0 {
            return Err(Error::InvalidArgument);
        }
        let timestamp = timestamp.max(0);

        if self.frames_per_packet == 0 || self.bytes_per_packet == 0 {
            return Err(Error::InvalidArgument);
        }

        // read_seek(): byte position from the frame position.
        let mut pos =
            i64::from(self.bytes_per_packet) * (timestamp / i64::from(self.frames_per_packet));
        if self.data_size > 0 {
            pos = pos.min(self.data_size);
        }
        let packet_cnt = pos / i64::from(self.bytes_per_packet);
        let frame_cnt = i64::from(self.frames_per_packet) * packet_cnt
            - self.pakt.map(|p| i64::from(p.priming)).unwrap_or(0);

        io.seek(self.data_start.saturating_add(pos as u64))?;
        // FFmpeg read_seek(): skip the remaining priming when landing inside it.
        self.skip_samples = (-frame_cnt).max(0).min(i64::from(u32::MAX)) as u32;
        self.packet_cnt = packet_cnt;
        self.frame_cnt = frame_cnt;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

pub(crate) struct CafDemuxerFactory;

impl DemuxerFactory for CafDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "caf",
            long_name: "Apple CAF (Core Audio Format)",
            extensions: "caf",
            mime_types: "audio/x-caf",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // probe() from cafdec.c.
        let buf = data.buf;
        if buf.len() < 20 {
            return 0;
        }
        if &buf[0..4] != b"caff" {
            return 0;
        }
        if u16::from_be_bytes([buf[4], buf[5]]) != 1 {
            return 0;
        }
        if &buf[8..12] != b"desc" {
            return 0;
        }
        if u64::from_be_bytes(buf[12..20].try_into().expect("20-byte buffer")) != 32 {
            return 0;
        }
        PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(CafDemuxer::new()))
    }
}

inventory::submit!(&CafDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    use oxmpeg_core::packet::{Packet, PacketSideDataType};
    use oxmpeg_format::io::IoContext;

    #[test]
    fn lpcm_mapping_matches_ffmpeg() {
        // Flags as written by the CAF muxer: 2 = LE integer, 3 = LE float,
        // 0 = BE integer, 1 = BE float.
        assert_eq!(lpcm_codec_id(16, 2), CodecId::PcmS16le);
        assert_eq!(lpcm_codec_id(32, 2), CodecId::PcmS32le);
        assert_eq!(lpcm_codec_id(32, 3), CodecId::PcmF32le);
        assert_eq!(lpcm_codec_id(16, 0), CodecId::PcmS16be);
        assert_eq!(lpcm_codec_id(32, 1), CodecId::PcmF32be);
        assert_eq!(lpcm_codec_id(24, 0), CodecId::PcmS24be);
        assert_eq!(lpcm_codec_id(8, 2), CodecId::PcmS8);
        assert_eq!(lpcm_codec_id(64, 3), CodecId::PcmF64le);
        // 64-bit integer PCM is not represented in CodecId yet.
        assert_eq!(lpcm_codec_id(64, 2), CodecId::None);
        assert_eq!(lpcm_codec_id(0, 2), CodecId::None);
    }

    #[test]
    fn probe_matches_ffmpeg() {
        let factory = CafDemuxerFactory;
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"caff");
        buf[4..6].copy_from_slice(&1u16.to_be_bytes());
        buf[8..12].copy_from_slice(b"desc");
        buf[12..20].copy_from_slice(&32u64.to_be_bytes());
        let probe = ProbeData {
            filename: "test.caf",
            buf: &buf,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);

        // Wrong version, wrong chunk, wrong size and short buffers all fail.
        let mut bad = buf.clone();
        bad[5] = 2;
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x",
                buf: &bad
            }),
            0
        );
        let mut bad = buf.clone();
        bad[8..12].copy_from_slice(b"free");
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x",
                buf: &bad
            }),
            0
        );
        let mut bad = buf.clone();
        bad[12..20].copy_from_slice(&31u64.to_be_bytes());
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x",
                buf: &bad
            }),
            0
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x",
                buf: &buf[..19]
            }),
            0
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x",
                buf: b"RIFF...."
            }),
            0
        );
    }

    /// In-memory I/O context for synthetic CAF streams.
    struct MemIo {
        data: Vec<u8>,
        pos: usize,
        seekable: bool,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument)
        }
        fn seek(&mut self, pos: std::io::SeekFrom) -> Result<u64> {
            if !self.seekable {
                return Err(Error::InvalidArgument);
            }
            self.pos = match pos {
                std::io::SeekFrom::Start(p) => p as usize,
                std::io::SeekFrom::Current(p) => (self.pos as i64 + p).max(0) as usize,
                std::io::SeekFrom::End(p) => (self.data.len() as i64 + p).max(0) as usize,
            };
            Ok(self.pos as u64)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            self.seekable
        }
    }

    /// Build a minimal CAF byte stream: `caff` header, an LPCM stereo `desc`
    /// chunk, a `pakt` chunk with the given priming and remainder, and a
    /// `data` chunk holding `data_len` zero bytes. `pakt_num_packets` is the
    /// packet count stored in the packet table; pass `0` to let the demuxer
    /// derive it from the data size (like FFmpeg when `pakt` precedes `data`).
    fn make_caf_with_data_len(
        bytes_per_packet: u32,
        frames_per_packet: u32,
        priming: u32,
        remainder: u32,
        pakt_num_packets: i64,
        data_len: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"caff");
        buf.extend_from_slice(&1u16.to_be_bytes()); // version
        buf.extend_from_slice(&0u16.to_be_bytes()); // flags
        // desc chunk, 32-byte payload.
        buf.extend_from_slice(b"desc");
        buf.extend_from_slice(&32u64.to_be_bytes());
        let rate: f64 = 44100.0;
        buf.extend_from_slice(&rate.to_be_bytes());
        buf.extend_from_slice(b"lpcm"); // codec tag, little-endian
        buf.extend_from_slice(&2u32.to_be_bytes()); // flags: LE integer
        buf.extend_from_slice(&bytes_per_packet.to_be_bytes());
        buf.extend_from_slice(&frames_per_packet.to_be_bytes());
        buf.extend_from_slice(&2u32.to_be_bytes()); // channels
        buf.extend_from_slice(&16u32.to_be_bytes()); // bits per channel
        // pakt chunk.
        buf.extend_from_slice(b"pakt");
        buf.extend_from_slice(&24u64.to_be_bytes());
        buf.extend_from_slice(&(pakt_num_packets as u64).to_be_bytes());
        let valid_frames = i64::from(frames_per_packet) * pakt_num_packets
            - i64::from(priming)
            - i64::from(remainder);
        buf.extend_from_slice(&(valid_frames as u64).to_be_bytes());
        buf.extend_from_slice(&priming.to_be_bytes());
        buf.extend_from_slice(&remainder.to_be_bytes());
        // data chunk: 4-byte edit count + payload.
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(4u64 + data_len as u64).to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes()); // edit count
        buf.resize(buf.len() + data_len, 0);
        buf
    }

    /// Build a minimal CAF byte stream: `caff` header, an LPCM stereo `desc`
    /// chunk, a `pakt` chunk with the given priming and remainder, and a
    /// `data` chunk holding `num_packets * bytes_per_packet` zero bytes.
    fn make_caf(
        bytes_per_packet: u32,
        frames_per_packet: u32,
        priming: u32,
        remainder: u32,
        num_packets: i64,
    ) -> Vec<u8> {
        let data_len = (num_packets as usize) * (bytes_per_packet as usize);
        make_caf_with_data_len(
            bytes_per_packet,
            frames_per_packet,
            priming,
            remainder,
            num_packets,
            data_len,
        )
    }

    /// Returns the SkipSamples side data payload of a packet, if present.
    fn skip_samples_side_data(pkt: &Packet) -> Option<&[u8]> {
        pkt.side_data
            .iter()
            .find(|sd| sd.data_type == PacketSideDataType::SkipSamples)
            .map(|sd| sd.data.as_slice())
    }

    fn skip_samples_payload(skip_start: u32, discard_end: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity(10);
        data.extend_from_slice(&skip_start.to_le_bytes());
        data.extend_from_slice(&discard_end.to_le_bytes());
        data.push(0);
        data.push(0);
        data
    }

    #[test]
    fn read_packet_attaches_skip_samples_side_data() {
        // 3 packets of 4096 bytes (1024 frames) each; priming on the first
        // packet, remainder on the last. Matches FFmpeg cafdec.c: 10-byte
        // AV_PKT_DATA_SKIP_SAMPLES (skip_start u32le, discard_end u32le,
        // two reason bytes).
        let bytes_per_packet = 4096u32;
        let frames_per_packet = 1024u32;
        let priming = 512u32;
        let remainder = 256u32;
        let num_packets = 3i64;
        let caf = make_caf(
            bytes_per_packet,
            frames_per_packet,
            priming,
            remainder,
            num_packets,
        );
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);

        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e}"),
            }
        }
        assert_eq!(packets.len(), num_packets as usize);
        for pkt in &packets {
            assert_eq!(pkt.duration, i64::from(frames_per_packet));
        }

        // First packet carries priming (start skip) and no end discard.
        assert_eq!(
            skip_samples_side_data(&packets[0]),
            Some(skip_samples_payload(priming, 0).as_slice())
        );
        // Middle packets carry no skip-samples side data.
        for pkt in &packets[1..num_packets as usize - 1] {
            assert!(
                skip_samples_side_data(pkt).is_none(),
                "middle packet must not carry skip samples"
            );
        }
        // Last packet carries the remainder (end discard) and no start skip.
        assert_eq!(
            skip_samples_side_data(packets.last().unwrap()),
            Some(skip_samples_payload(0, remainder).as_slice())
        );
    }

    #[test]
    fn read_packet_attaches_skip_samples_single_packet() {
        // When the only packet is both first and last, one side data carries
        // both priming and remainder (FFmpeg emits one AV_PKT_DATA_SKIP_SAMPLES).
        let caf = make_caf(4096, 1024, 64, 32, 1);
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        demuxer.read_header(&mut io).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.duration, 1024);
        assert_eq!(
            skip_samples_side_data(&pkt),
            Some(skip_samples_payload(64, 32).as_slice())
        );
        assert!(matches!(demuxer.read_packet(&mut io), Err(Error::Eof)));
    }

    #[test]
    fn read_packet_no_skip_samples_without_priming_or_remainder() {
        let caf = make_caf(4096, 1024, 0, 0, 3);
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        demuxer.read_header(&mut io).unwrap();
        let mut count = 0;
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => {
                    assert!(
                        skip_samples_side_data(&pkt).is_none(),
                        "no skip samples when priming and remainder are zero"
                    );
                    assert_eq!(pkt.duration, 1024);
                    count += 1;
                }
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e}"),
            }
        }
        assert_eq!(count, 3);
    }

    #[test]
    fn seek_recomputes_skip_samples_and_reemits_side_data() {
        // FFmpeg read_seek(): caf->frame_cnt = frames_per_packet * packet_cnt - priming,
        // caf->skip_samples = trim_samples(st, FFMAX(-frame_cnt, 0)).
        // Seeking back to the start must re-emit priming on the first packet and
        // discard on the last packet, matching the initial read.
        let bytes_per_packet = 4096u32;
        let frames_per_packet = 1024u32;
        let priming = 512u32;
        let remainder = 256u32;
        let caf = make_caf(bytes_per_packet, frames_per_packet, priming, remainder, 3);
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        // Drain once to consume priming.
        let first = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            skip_samples_side_data(&first),
            Some(skip_samples_payload(priming, 0).as_slice())
        );
        let _middle = demuxer.read_packet(&mut io).unwrap();
        let last = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            skip_samples_side_data(&last),
            Some(skip_samples_payload(0, remainder).as_slice())
        );
        assert!(matches!(demuxer.read_packet(&mut io), Err(Error::Eof)));

        // Seek to start: priming must be re-emitted, discard still on last packet.
        demuxer.seek(&mut io, 0, 0, SeekFlags::empty()).unwrap();
        let first = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(first.pts, -(i64::from(priming)));
        assert_eq!(
            skip_samples_side_data(&first),
            Some(skip_samples_payload(priming, 0).as_slice())
        );
        let middle = demuxer.read_packet(&mut io).unwrap();
        assert!(skip_samples_side_data(&middle).is_none());
        let last = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            skip_samples_side_data(&last),
            Some(skip_samples_payload(0, remainder).as_slice())
        );

        // Seek past priming (timestamp lands on second packet): no start skip,
        // but the final packet must still carry the remainder discard.
        demuxer
            .seek(&mut io, 0, i64::from(frames_per_packet), SeekFlags::empty())
            .unwrap();
        let second = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            second.pts,
            i64::from(frames_per_packet) - i64::from(priming)
        );
        assert!(
            skip_samples_side_data(&second).is_none(),
            "priming must not be re-emitted when seek lands past it"
        );
        let last = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            skip_samples_side_data(&last),
            Some(skip_samples_payload(0, remainder).as_slice())
        );
    }

    #[test]
    fn read_header_rejects_negative_duration() {
        // FFmpeg read_pakt_chunk(): rejects when st->duration < remainder (invalid data).
        // Here priming+remainder exceeds total frames, so duration would be negative.
        let bytes_per_packet = 4096u32;
        let frames_per_packet = 1024u32;
        let priming = 0u32;
        let remainder = 2048u32; // larger than 1 packet of 1024 frames
        let num_packets = 1i64;
        let data_len = (num_packets as usize) * (bytes_per_packet as usize);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"caff");
        buf.extend_from_slice(&1u16.to_be_bytes());
        buf.extend_from_slice(&0u16.to_be_bytes());
        buf.extend_from_slice(b"desc");
        buf.extend_from_slice(&32u64.to_be_bytes());
        let rate: f64 = 44100.0;
        buf.extend_from_slice(&rate.to_be_bytes());
        buf.extend_from_slice(b"lpcm");
        buf.extend_from_slice(&2u32.to_be_bytes());
        buf.extend_from_slice(&bytes_per_packet.to_be_bytes());
        buf.extend_from_slice(&frames_per_packet.to_be_bytes());
        buf.extend_from_slice(&2u32.to_be_bytes());
        buf.extend_from_slice(&16u32.to_be_bytes());
        buf.extend_from_slice(b"pakt");
        buf.extend_from_slice(&24u64.to_be_bytes());
        buf.extend_from_slice(&(num_packets as u64).to_be_bytes());
        // valid_frames stored as 0 (inconsistent but passes pakt chunk validation).
        buf.extend_from_slice(&0u64.to_be_bytes());
        buf.extend_from_slice(&priming.to_be_bytes());
        buf.extend_from_slice(&remainder.to_be_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(4u64 + data_len as u64).to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.resize(buf.len() + data_len, 0);

        let mut io = BufferedIo::new(Box::new(MemIo {
            data: buf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        assert!(matches!(
            demuxer.read_header(&mut io),
            Err(Error::InvalidData)
        ));
    }

    #[test]
    fn desc_constant_fpp_duration_from_pakt_priming_and_remainder() {
        // FFmpeg read_pakt_chunk(): st->duration = frames_per_packet * num_packets - priming,
        // then st->duration -= remainder.  (libavformat/cafdec.c:318 and 332)
        // Here: 1024 * 3 - 512 - 256 = 2304 frames.
        let bytes_per_packet = 4096u32;
        let frames_per_packet = 1024u32;
        let priming = 512u32;
        let remainder = 256u32;
        let num_packets = 3i64;
        let caf = make_caf(
            bytes_per_packet,
            frames_per_packet,
            priming,
            remainder,
            num_packets,
        );
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.duration, 2304);
        assert_eq!(header.streams[0].duration, 2304);
        assert_eq!(demuxer.num_packets, num_packets);
    }

    #[test]
    fn desc_constant_fpp_pakt_num_packets_zero_derives_from_data_size() {
        // FFmpeg: when the packet table reports zero packets and the data size is
        // known, num_packets = data_size / bytes_per_packet. (cafdec.c:306-310)
        // Here: 1024 * (8192 / 4096) - 0 - 0 = 2048 frames.
        let bytes_per_packet = 4096u32;
        let frames_per_packet = 1024u32;
        let priming = 0u32;
        let remainder = 0u32;
        let pakt_num_packets = 0i64;
        let data_packets = 2i64;
        let caf = make_caf_with_data_len(
            bytes_per_packet,
            frames_per_packet,
            priming,
            remainder,
            pakt_num_packets,
            data_packets as usize * bytes_per_packet as usize,
        );
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: caf,
            pos: 0,
            seekable: true,
        }));
        let mut demuxer = CafDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.duration, 2048);
        assert_eq!(header.streams[0].duration, 2048);
        assert_eq!(demuxer.num_packets, data_packets);
    }

    fn push_u16be(v: &mut Vec<u8>, n: u16) {
        v.extend_from_slice(&n.to_be_bytes());
    }
    fn push_u32be(v: &mut Vec<u8>, n: u32) {
        v.extend_from_slice(&n.to_be_bytes());
    }
    fn push_u64be(v: &mut Vec<u8>, n: u64) {
        v.extend_from_slice(&n.to_be_bytes());
    }
    fn push_u32le(v: &mut Vec<u8>, n: u32) {
        v.extend_from_slice(&n.to_le_bytes());
    }
    fn push_tag(v: &mut Vec<u8>, tag: &[u8; 4]) {
        v.extend_from_slice(tag);
    }
    fn push_f64be(v: &mut Vec<u8>, n: f64) {
        v.extend_from_slice(&n.to_be_bytes());
    }

    fn build_caf(
        codec_tag: [u8; 4],
        sample_rate: f64,
        channels: u32,
        bits: u32,
        bpp: u32,
        fpp: u32,
        kuki: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        push_tag(&mut out, b"caff");
        push_u16be(&mut out, 1); // version
        push_u16be(&mut out, 0); // flags
        // desc chunk
        push_tag(&mut out, b"desc");
        push_u64be(&mut out, 32);
        push_f64be(&mut out, sample_rate);
        push_u32le(&mut out, u32::from_le_bytes(codec_tag));
        push_u32be(&mut out, 0); // flags
        push_u32be(&mut out, bpp);
        push_u32be(&mut out, fpp);
        push_u32be(&mut out, channels);
        push_u32be(&mut out, bits);

        if let Some(kuki) = kuki {
            push_tag(&mut out, b"kuki");
            push_u64be(&mut out, kuki.len() as u64);
            out.extend_from_slice(kuki);
        }

        // data chunk (empty payload = 4 bytes edit count only)
        push_tag(&mut out, b"data");
        push_u64be(&mut out, 4);
        push_u32be(&mut out, 0); // edit count
        out
    }

    fn demux_bytes(data: &[u8]) -> Result<DemuxerHeader> {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_caf_kuki_{}_{}.caf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(data).unwrap();
        }
        let mut io = BufferedIo::new(Box::new(
            oxmpeg_format::io::FileIo::open(path.to_str().unwrap()).unwrap(),
        ));
        let mut demuxer = CafDemuxer::new();
        let res = demuxer.read_header(&mut io);
        let _ = std::fs::remove_file(&path);
        res
    }

    #[test]
    fn kuki_aac_extracts_decoder_specific_info() {
        // ESDS with version+flags + ES_Descriptor + DecoderConfigDescriptor + DecoderSpecificInfo(ASC=12 10)
        let esds: Vec<u8> = vec![
            0x00, 0x00, 0x00, 0x00, // version/flags
            0x03, 0x16, // ES_Descriptor tag, len 22
            0x00, 0x00, 0x00, // ES_ID + flags
            0x04, 0x11, // DecoderConfigDescriptor tag, len 17
            0x40, // objectTypeIndication (AAC)
            0x15, // streamType
            0x00, 0x00, 0x00, // bufferSizeDB
            0x00, 0x01, 0xf4, 0x00, // maxBitrate
            0x00, 0x01, 0xf4, 0x00, // avgBitrate
            0x05, 0x02, // DecoderSpecificInfo tag, len 2
            0x12, 0x10, // AudioSpecificConfig
        ];
        let caf = build_caf(*b"aac ", 44100.0, 2, 0, 4, 1024, Some(&esds));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Aac);
        assert_eq!(p.extradata, vec![0x12, 0x10]);
    }

    #[test]
    fn kuki_alac_old_style_builds_extradata() {
        // Old-style ALAC magic cookie: 'frmaalac' marker at preamble[4..12], then 36-byte header
        let mut kuki = Vec::new();
        // preamble (12 bytes): first 4 bytes arbitrary, then "frmaalac"
        kuki.extend_from_slice(&[0x00, 0x00, 0x00, 0x02]);
        kuki.extend_from_slice(b"frmaalac");
        // 36-byte ALACSpecificConfig
        let mut alac_header = vec![0u8; 36];
        alac_header[0] = 0x00; // frameLength high
        alac_header[1] = 0x02; // compatibleVersion-ish / example bytes
        // fill with recognizable pattern
        for (i, b) in alac_header.iter_mut().enumerate() {
            *b = (i as u8) + 1;
        }
        kuki.extend_from_slice(&alac_header);

        let caf = build_caf(*b"alac", 44100.0, 2, 16, 4, 4096, Some(&kuki));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Alac);
        assert_eq!(p.extradata.len(), 36);
        assert_eq!(&p.extradata[..], &alac_header[..]);
    }

    #[test]
    fn kuki_alac_new_style_builds_extradata() {
        // New-style ALAC magic cookie: 24 bytes (no frmaalac marker). Extradata becomes 36 bytes.
        let mut kuki = vec![0u8; 24];
        for (i, b) in kuki.iter_mut().enumerate() {
            *b = (i as u8) + 0x10;
        }
        let caf = build_caf(*b"alac", 44100.0, 2, 16, 4, 4096, Some(&kuki));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Alac);
        assert_eq!(p.extradata.len(), 36);
        // First 12 bytes are fabricated: 36 (BE u32), 'alac', 0 (u32)
        assert_eq!(&p.extradata[0..4], &36u32.to_be_bytes());
        assert_eq!(&p.extradata[4..8], b"alac");
        assert_eq!(&p.extradata[8..12], &0u32.to_be_bytes());
        // remaining 24 bytes copied from kuki (preamble 12 + 12 read)
        assert_eq!(&p.extradata[12..24], &kuki[0..12]);
        assert_eq!(&p.extradata[24..36], &kuki[12..24]);
    }

    #[test]
    fn kuki_flac_extracts_streaminfo() {
        // dfLa box: 4-byte size + 'dfLa' + 4-byte version/flags? (header read by ff_isom_read_dfla)
        // ff_isom_read_dfla reads 8 bytes header, checks header[0]==0 and is_flac_streaminfo(header+4)
        // then reads FLAC_STREAMINFO_SIZE (34) bytes as extradata.
        let mut kuki = Vec::new();
        // first word: size of dfLa box (arbitrary but top byte must be 0)
        push_u32be(&mut kuki, 0x0000002a); // 42 bytes
        kuki.extend_from_slice(b"dfLa");
        // 8-byte header for ff_isom_read_dfla: [0]=0, [1..4] something, [4..8] streaminfo block header
        // is_flac_streaminfo checks flac_parse_block_header on header+4: type must be 0 (STREAMINFO), size 34
        // A STREAMINFO block header: 1 byte (last-block flag | type=0) + 3 bytes length=34
        let mut dfla_header = [0u8; 8];
        dfla_header[0] = 0; // version/flags byte 0
        dfla_header[1] = 0;
        dfla_header[2] = 0;
        dfla_header[3] = 0;
        dfla_header[4] = 0x80; // last-metadata-block=1, type=0 (STREAMINFO)
        dfla_header[5] = 0x00; // length high
        dfla_header[6] = 0x00;
        dfla_header[7] = 0x22; // length = 34
        kuki.extend_from_slice(&dfla_header);
        // 34 bytes of STREAMINFO
        let streaminfo: Vec<u8> = (1u8..=34).collect();
        kuki.extend_from_slice(&streaminfo);

        let caf = build_caf(*b"flac", 44100.0, 2, 16, 4, 4096, Some(&kuki));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Flac);
        assert_eq!(p.extradata, streaminfo);
    }

    #[test]
    fn kuki_opus_builds_opushead() {
        // Opus kuki payload is opaque/ignored by FFmpeg (it skips it) and it synthesizes OpusHead.
        let kuki = vec![0u8; 16]; // arbitrary
        let caf = build_caf(*b"opus", 48000.0, 2, 0, 4, 960, Some(&kuki));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Opus);
        assert_eq!(p.extradata.len(), 19);
        assert_eq!(&p.extradata[0..8], b"OpusHead");
        assert_eq!(p.extradata[8], 1); // version
        assert_eq!(p.extradata[9], 2); // channels
        // pre-skip (little-endian u16 at offset 10) - 0 when no pakt/priming
        assert_eq!(u16::from_le_bytes([p.extradata[10], p.extradata[11]]), 0);
        // sample rate (little-endian u32 at offset 12)
        assert_eq!(
            u32::from_le_bytes([
                p.extradata[12],
                p.extradata[13],
                p.extradata[14],
                p.extradata[15]
            ]),
            48000
        );
    }

    fn build_caf_opus_with_pakt(priming: u32, remainder: u32) -> Vec<u8> {
        let mut out = Vec::new();
        push_tag(&mut out, b"caff");
        push_u16be(&mut out, 1); // version
        push_u16be(&mut out, 0); // flags

        // desc chunk
        push_tag(&mut out, b"desc");
        push_u64be(&mut out, 32);
        push_f64be(&mut out, 48000.0);
        push_u32le(&mut out, u32::from_le_bytes(*b"opus"));
        push_u32be(&mut out, 0); // flags
        push_u32be(&mut out, 4); // bytes_per_packet
        push_u32be(&mut out, 960); // frames_per_packet
        push_u32be(&mut out, 2); // channels
        push_u32be(&mut out, 0); // bits_per_channel

        // kuki (opaque for Opus; FFmpeg synthesizes OpusHead)
        let kuki = [0u8; 16];
        push_tag(&mut out, b"kuki");
        push_u64be(&mut out, kuki.len() as u64);
        out.extend_from_slice(&kuki);

        // pakt chunk
        push_tag(&mut out, b"pakt");
        push_u64be(&mut out, 24);
        push_u64be(&mut out, 1); // num_packets
        push_u64be(&mut out, 960); // valid_frames
        push_u32be(&mut out, priming);
        push_u32be(&mut out, remainder);

        // data chunk: edit_count + one packet (4 bytes)
        push_tag(&mut out, b"data");
        push_u64be(&mut out, 8);
        push_u32be(&mut out, 0); // edit count
        out.extend_from_slice(&[0u8; 4]);
        out
    }

    #[test]
    fn kuki_opus_patches_preskip_from_pakt_priming() {
        let caf = build_caf_opus_with_pakt(312, 0);
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Opus);
        assert_eq!(&p.extradata[0..8], b"OpusHead");
        assert_eq!(u16::from_le_bytes([p.extradata[10], p.extradata[11]]), 312);
    }

    #[test]
    fn kuki_aac_direct_es_descr_extracts_decoder_specific_info() {
        // Direct ES_Descriptor form (no version/flags prefix), supported by parse_aac_esds().
        let esds: Vec<u8> = vec![
            0x03, 0x16, // ES_Descriptor tag, len 22
            0x00, 0x00, 0x00, // ES_ID + flags
            0x04, 0x11, // DecoderConfigDescriptor tag, len 17
            0x40, // objectTypeIndication (AAC)
            0x15, // streamType
            0x00, 0x00, 0x00, // bufferSizeDB
            0x00, 0x01, 0xf4, 0x00, // maxBitrate
            0x00, 0x01, 0xf4, 0x00, // avgBitrate
            0x05, 0x02, // DecoderSpecificInfo tag, len 2
            0x12, 0x10, // AudioSpecificConfig
        ];
        let caf = build_caf(*b"aac ", 44100.0, 2, 0, 4, 1024, Some(&esds));
        let header = demux_bytes(&caf).expect("read_header");
        let p = &header.streams[0].codec_params;
        assert_eq!(p.codec_id, CodecId::Aac);
        assert_eq!(p.extradata, vec![0x12, 0x10]);
    }
}
