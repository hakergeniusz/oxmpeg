#![forbid(unsafe_code)]
//! MPEG-1/2 Program Stream (MPEG-PS) demuxer.
//!
//! Ported from FFmpeg's `libavformat/mpeg.c` (with `mpeg.h`): pack headers are
//! skipped by scanning for start codes, PES headers are parsed for PTS/DTS,
//! the program stream map assigns elementary stream types, and private stream
//! 1 payloads are split into their substreams (AC-3, DTS, LPCM/MLP/TrueHD,
//! DVD subpictures).
//!
//! One architectural difference: FFmpeg opens a PS with
//! `AVFMTCTX_NOHEADER` and creates streams on demand while demuxing, because
//! `AVStream`s can be added to an `AVFormatContext` at any time. oxmpeg fixes
//! the stream list in [`Demuxer::read_header`], so the input is pre-scanned
//! for PES headers instead (up to [`HEADER_SCAN_BYTES`], the same order of
//! magnitude as FFmpeg's default probesize) and rewound. Streams that only
//! appear later than the scan window are not declared, which matches what
//! `avformat_find_stream_info()` discovers in practice.

mod constants;

use std::collections::HashMap;
use std::io::SeekFrom;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace, warn};

use constants::{
    AUDIO_ID, PACK_START_CODE, PADDING_STREAM, PRIVATE_STREAM_1, PRIVATE_STREAM_2,
    PROGRAM_STREAM_MAP, STREAM_TYPE_AUDIO_AAC, STREAM_TYPE_AUDIO_AC3, STREAM_TYPE_AUDIO_MPEG1,
    STREAM_TYPE_AUDIO_MPEG2, STREAM_TYPE_VIDEO_H264, STREAM_TYPE_VIDEO_HEVC,
    STREAM_TYPE_VIDEO_MPEG1, STREAM_TYPE_VIDEO_MPEG2, STREAM_TYPE_VIDEO_MPEG4,
    STREAM_TYPE_VIDEO_VVC, SYSTEM_HEADER_START_CODE, VIDEO_ID,
};

/// `MAX_SYNC_SIZE` in FFmpeg `mpeg.c`: bytes scanned for one start code.
const MAX_SYNC_SIZE: usize = 100_000;

/// Bytes pre-scanned at open to discover the streams, matching the order of
/// magnitude of FFmpeg's default `probesize` (5,000,000) used by
/// `avformat_find_stream_info()` for the same discovery.
const HEADER_SCAN_BYTES: usize = 5_000_000;

/// Timestamp of a PS packet: 90 kHz.
const PS_TIME_BASE: i32 = 90_000;

/// One PES packet header, mirroring the outputs of FFmpeg's
/// `mpegps_read_pes_header()`: the (possibly rewritten) start code, the
/// remaining payload length and the PTS/DTS.
#[derive(Debug, Clone, Copy)]
struct PesHeader {
    /// Stream id, or a substream id for private stream 1, or a PES-extension
    /// id such as `0xfd55` for VC-1.
    startcode: u32,
    /// Payload bytes left in this PES packet.
    len: i64,
    pts: i64,
    dts: i64,
    /// Byte position of the start code that introduced this packet.
    pos: u64,
}

/// `MpegDemuxContext` in FFmpeg `mpeg.c`, reduced to the state required by the
/// synchronous [`Demuxer`] trait.
struct MpegPsDemuxer {
    /// Three-byte shift register of `find_next_start_code()`.
    header_state: u32,
    /// Program stream map: stream id -> stream type.
    psm_es_type: [u8; 256],
    /// `-1` not Sofdec, `0` unknown, `1` Sofdec (FFmpeg uses an int).
    sofdec: i32,
    /// Set once a DVD navigation pack (PCI/DSI structure) was recognised.
    dvd: bool,
    /// `IMKH` CCTV variant, detected by the file signature.
    imkh_cctv: bool,
    /// The current private stream 1 packet carries raw AC-3.
    raw_ac3: bool,
    streams: Vec<Stream>,
    /// Stream id per stream index (FFmpeg's `AVStream::id`).
    stream_ids: Vec<u32>,
    id_to_stream: HashMap<u32, usize>,
    last_pos: u64,
    header_read: bool,
}

impl MpegPsDemuxer {
    fn new() -> Self {
        Self {
            header_state: 0xff,
            psm_es_type: [0; 256],
            sofdec: 0,
            dvd: false,
            imkh_cctv: false,
            raw_ac3: false,
            streams: Vec::new(),
            stream_ids: Vec::new(),
            id_to_stream: HashMap::new(),
            last_pos: 0,
            header_read: false,
        }
    }

    /// FFmpeg's `find_next_start_code()`: scan up to `size` bytes for the next
    /// `00 00 01 xx` start code, carrying the three-byte shift state across
    /// calls. Returns the start code (`0x1xx`) or -1, plus whether EOF was hit.
    fn find_next_start_code(
        &mut self,
        io: &mut BufferedIo,
        size: &mut usize,
    ) -> Result<(i32, bool)> {
        while *size > 0 {
            let v = match io.read_u8() {
                Ok(v) => v,
                Err(Error::Eof) => return Ok((-1, true)),
                Err(e) => return Err(e),
            };
            *size -= 1;
            self.header_state = ((self.header_state << 8) | u32::from(v)) & 0xffffff;
            if self.header_state & 0xffffff00 == 0x100 {
                return Ok((self.header_state as i32, false));
            }
        }
        Ok((-1, false))
    }

    /// `ff_parse_pes_pts()` from FFmpeg `mpeg.h`: the five-byte PES timestamp.
    fn parse_pes_pts(buf: &[u8; 5]) -> i64 {
        (i64::from(buf[0] & 0x0e) << 29)
            | (i64::from(u16::from_be_bytes([buf[1], buf[2]]) >> 1) << 15)
            | i64::from(u16::from_be_bytes([buf[3], buf[4]]) >> 1)
    }

    /// FFmpeg's `get_pts()`: read a PES timestamp whose first byte is either
    /// already known (`c`) or read from the stream.
    fn get_pts(io: &mut BufferedIo, c: Option<u8>) -> i64 {
        let mut buf = [0u8; 5];
        match c {
            Some(c) => buf[0] = c,
            None => match io.read_u8() {
                Ok(v) => buf[0] = v,
                Err(_) => return NOPTS_VALUE,
            },
        }
        match io.read_exact(&mut buf[1..]) {
            Ok(()) => Self::parse_pes_pts(&buf),
            Err(_) => NOPTS_VALUE,
        }
    }

    /// Read up to `n` bytes and rewind, so they are seen again by the packet
    /// read path. Used for the codec classification peeks FFmpeg does with
    /// `ffio_ensure_seekback()` + `avio_seek(pb, -n, SEEK_CUR)`.
    fn peek_bytes(io: &mut BufferedIo, n: usize) -> Result<Vec<u8>> {
        let pos = io.tell()?;
        let data = io.read_up_to(n)?;
        io.seek(pos)?;
        Ok(data)
    }

    /// `mpegps_psm_parse()` in FFmpeg `mpeg.c`: record the stream type of every
    /// elementary stream listed in a program stream map.
    fn parse_psm(&mut self, io: &mut BufferedIo) -> Result<()> {
        let psm_length = i64::from(io.read_u16be()?);
        io.read_u8()?;
        io.read_u8()?;
        let ps_info_length = i64::from(io.read_u16be()?);
        io.skip(ps_info_length.max(0) as u64)?;
        /* es_map_length is ignored in favour of psm_length, like FFmpeg */
        io.read_u16be()?;
        let mut es_map_length = psm_length - ps_info_length - 10;
        while es_map_length >= 4 {
            let type_ = io.read_u8()?;
            let es_id = io.read_u8()?;
            let es_info_length = i64::from(io.read_u16be()?);
            self.psm_es_type[es_id as usize] = type_;
            io.skip(es_info_length.max(0) as u64)?;
            es_map_length -= 4 + es_info_length;
        }
        io.read_u32be()?; /* crc32 */
        Ok(())
    }

    /// `mpegps_read_pes_header()` in FFmpeg `mpeg.c`.
    fn read_pes_header(&mut self, io: &mut BufferedIo) -> Result<PesHeader> {
        let mut last_sync = io.tell()?;
        'error_redo: loop {
            // On a pipe the rewind may only reach as far as the buffer still
            // holds; FFmpeg ignores the seek result too and keeps scanning.
            let _ = io.seek(last_sync);
            loop {
                self.header_state = 0xff;
                let mut size = MAX_SYNC_SIZE;
                let (startcode, eof) = self.find_next_start_code(io, &mut size)?;
                last_sync = io.tell()?;
                if startcode < 0 {
                    if eof {
                        return Err(Error::Eof);
                    }
                    // FFmpeg returns FFERROR_REDO, which resumes the scan
                    // from the current position on the next call.
                    continue;
                }
                let mut startcode = startcode as u32;

                match startcode {
                    PACK_START_CODE | SYSTEM_HEADER_START_CODE => continue,
                    PADDING_STREAM => {
                        let len = io.read_u16be()?;
                        io.skip(u64::from(len))?;
                        continue;
                    }
                    PROGRAM_STREAM_MAP => {
                        self.parse_psm(io)?;
                        continue;
                    }
                    PRIVATE_STREAM_2 => {
                        if self.sofdec == 0 {
                            if !self.private_stream_2_detect(io)? {
                                continue;
                            }
                        } else if !self.dvd {
                            let len = io.read_u16be()?;
                            io.skip(u64::from(len))?;
                            continue;
                        }
                    }
                    _ => {}
                }

                /* find matching stream */
                if !((0x1c0..=0x1df).contains(&startcode)
                    || (0x1e0..=0x1ef).contains(&startcode)
                    || startcode == PRIVATE_STREAM_1
                    || startcode == PRIVATE_STREAM_2
                    || startcode == 0x1fd)
                {
                    continue;
                }
                let pos = io.tell()? - 4;
                let mut len = i64::from(io.read_u16be()?);
                let mut pts = NOPTS_VALUE;
                let mut dts = NOPTS_VALUE;
                if startcode != PRIVATE_STREAM_2 {
                    /* stuffing */
                    let mut c;
                    loop {
                        if len < 1 {
                            continue 'error_redo;
                        }
                        c = io.read_u8()?;
                        len -= 1;
                        /* XXX: for MPEG-1, should test only bit 7 */
                        if c != 0xff {
                            break;
                        }
                    }
                    if (c & 0xc0) == 0x40 {
                        /* buffer scale & size */
                        io.read_u8()?;
                        c = io.read_u8()?;
                        len -= 2;
                    }
                    if (c & 0xe0) == 0x20 {
                        pts = Self::get_pts(io, Some(c));
                        dts = pts;
                        len -= 4;
                        if c & 0x10 != 0 {
                            dts = Self::get_pts(io, None);
                            len -= 5;
                        }
                    } else if (c & 0xc0) == 0x80 {
                        /* mpeg 2 PES */
                        let mut flags = io.read_u8()?;
                        let mut header_len = i64::from(io.read_u8()?);
                        len -= 2;
                        if header_len > len {
                            continue 'error_redo;
                        }
                        len -= header_len;
                        if flags & 0x80 != 0 {
                            pts = Self::get_pts(io, None);
                            dts = pts;
                            header_len -= 5;
                            if flags & 0x40 != 0 {
                                dts = Self::get_pts(io, None);
                                header_len -= 5;
                            }
                        }
                        if flags & 0x3f != 0 && header_len == 0 {
                            flags &= 0xc0;
                            warn!("Further flags set but no bytes left");
                        }
                        if flags & 0x01 != 0 {
                            /* PES extension */
                            let mut pes_ext = io.read_u8()?;
                            header_len -= 1;
                            /* Skip PES private data, program packet sequence
                             * counter and P-STD buffer */
                            let mut skip = i64::from((pes_ext >> 4) & 0xb);
                            skip += skip & 0x9;
                            if pes_ext & 0x40 != 0 || skip > header_len {
                                warn!(pes_ext, "invalid PES extension");
                                pes_ext = 0;
                                skip = 0;
                            }
                            io.skip(skip as u64)?;
                            header_len -= skip;
                            if pes_ext & 0x01 != 0 {
                                /* PES extension 2 */
                                let ext2_len = io.read_u8()?;
                                header_len -= 1;
                                if ext2_len & 0x7f > 0 {
                                    let id_ext = io.read_u8()?;
                                    if id_ext & 0x80 == 0 {
                                        startcode = ((startcode & 0xff) << 8) | u32::from(id_ext);
                                    }
                                    header_len -= 1;
                                }
                            }
                        }
                        if header_len < 0 {
                            continue 'error_redo;
                        }
                        io.skip(header_len as u64)?;
                    } else if c != 0xf {
                        continue;
                    }
                }

                if startcode == PRIVATE_STREAM_1 {
                    let pos = io.tell()?;
                    let sub = io.read_u8()?;
                    startcode = u32::from(sub);
                    self.raw_ac3 = false;
                    if sub == 0x0b {
                        if io.read_u8()? == 0x77 {
                            startcode = 0x80;
                            self.raw_ac3 = true;
                            io.seek(pos)?;
                        } else {
                            io.seek(pos + 1)?;
                        }
                    } else {
                        len -= 1;
                    }
                }
                if len < 0 {
                    continue 'error_redo;
                }
                return Ok(PesHeader {
                    startcode,
                    len,
                    pts,
                    dts,
                    pos,
                });
            }
        }
    }

    /// The DVD/Sofdec detection FFmpeg performs on private stream 2 packets.
    /// Returns whether the packet should be kept (DVD navigation data).
    fn private_stream_2_detect(&mut self, io: &mut BufferedIo) -> Result<bool> {
        let length_pos = io.tell()?;
        let len = usize::from(io.read_u16be()?);
        let ps2buf = io.read_up_to(len)?;
        if ps2buf.len() != len {
            io.skip((len - ps2buf.len()) as u64)?;
        } else {
            let mut sofdec = 0;
            if len >= 6
                && let Some(p) = ps2buf[..len - 5].iter().position(|&b| b == b'S')
                && ps2buf.get(p + 1..p + 6) == Some(&b"ofdec"[..])
            {
                sofdec = 1;
            }
            self.sofdec = sofdec;
            self.sofdec -= i32::from(self.sofdec == 0);

            if self.sofdec < 0 {
                if len == 980 && ps2buf[0] == 0 {
                    /* PCI structure? */
                    let startpts = u32::from_be_bytes([
                        ps2buf[0x0d],
                        ps2buf[0x0e],
                        ps2buf[0x0f],
                        ps2buf[0x10],
                    ]);
                    let endpts = u32::from_be_bytes([
                        ps2buf[0x11],
                        ps2buf[0x12],
                        ps2buf[0x13],
                        ps2buf[0x14],
                    ]);
                    let hours = (ps2buf[0x19] >> 4) * 10 + (ps2buf[0x19] & 0x0f);
                    let mins = (ps2buf[0x1a] >> 4) * 10 + (ps2buf[0x1a] & 0x0f);
                    let secs = (ps2buf[0x1b] >> 4) * 10 + (ps2buf[0x1b] & 0x0f);
                    self.dvd = hours <= 23
                        && mins <= 59
                        && secs <= 59
                        && (ps2buf[0x19] & 0x0f) < 10
                        && (ps2buf[0x1a] & 0x0f) < 10
                        && (ps2buf[0x1b] & 0x0f) < 10
                        && endpts >= startpts;
                } else if len == 1018 && ps2buf[0] == 1 {
                    /* DSI structure? */
                    let hours = (ps2buf[0x1d] >> 4) * 10 + (ps2buf[0x1d] & 0x0f);
                    let mins = (ps2buf[0x1e] >> 4) * 10 + (ps2buf[0x1e] & 0x0f);
                    let secs = (ps2buf[0x1f] >> 4) * 10 + (ps2buf[0x1f] & 0x0f);
                    self.dvd = hours <= 23
                        && mins <= 59
                        && secs <= 59
                        && (ps2buf[0x1d] & 0x0f) < 10
                        && (ps2buf[0x1e] & 0x0f) < 10
                        && (ps2buf[0x1f] & 0x0f) < 10;
                }
            }
        }
        Ok(self.dvd && io.seek(length_pos).is_ok())
    }

    /// Codec mapping of a new elementary stream, following
    /// `mpegps_read_packet()`: PSM stream type first, then the stream id
    /// ranges, with the payload peeks FFmpeg performs (`request_probe` for
    /// video, LPCM/MLP classification for private audio).
    fn map_codec(
        &mut self,
        io: &mut BufferedIo,
        startcode: u32,
        len: i64,
    ) -> Result<Option<(CodecId, MediaType)>> {
        let es_type = self.psm_es_type[(startcode & 0xff) as usize];
        let mapped = match es_type {
            STREAM_TYPE_VIDEO_MPEG1 | STREAM_TYPE_VIDEO_MPEG2 => {
                Some((CodecId::Mpeg2video, MediaType::Video))
            }
            STREAM_TYPE_AUDIO_MPEG1 | STREAM_TYPE_AUDIO_MPEG2 => {
                Some((CodecId::Mp3, MediaType::Audio))
            }
            STREAM_TYPE_AUDIO_AAC => Some((CodecId::Aac, MediaType::Audio)),
            STREAM_TYPE_VIDEO_MPEG4 => Some((CodecId::Mpeg4, MediaType::Video)),
            STREAM_TYPE_VIDEO_H264 => Some((CodecId::H264, MediaType::Video)),
            STREAM_TYPE_VIDEO_HEVC => Some((CodecId::Hevc, MediaType::Video)),
            // FFmpeg maps STREAM_TYPE_VIDEO_VVC to VVC; oxmpeg-core has no
            // VVC codec id yet.
            STREAM_TYPE_VIDEO_VVC => None,
            STREAM_TYPE_AUDIO_AC3 => Some((CodecId::Ac3, MediaType::Audio)),
            0x90 => Some((CodecId::PcmAlaw, MediaType::Audio)),
            0x91 if self.imkh_cctv => Some((CodecId::PcmMulaw, MediaType::Audio)),
            _ => None,
        };
        if let Some(mapped) = mapped {
            return Ok(Some(mapped));
        }

        if (0x1e0..=0x1ef).contains(&startcode) {
            let peek_len = len.clamp(0, 64) as usize;
            let peek = Self::peek_bytes(io, peek_len)?;
            // FFmpeg's AVS (CAVS) signature; oxmpeg has no CAVS codec id.
            if peek.len() >= 8
                && peek.starts_with(&[0, 0, 1, 0xb0])
                && (peek[6] != 0 || peek[7] != 1)
            {
                return Ok(None);
            }
            return Ok(Some((sniff_mpeg_video(&peek), MediaType::Video)));
        }
        if startcode == PRIVATE_STREAM_2 {
            return Ok(Some((CodecId::DvdNav, MediaType::Data)));
        }
        if (0x1c0..=0x1df).contains(&startcode) {
            if self.sofdec > 0 {
                // FFmpeg uses ADPCM_ADX here; oxmpeg has no ADX codec id.
                return Ok(None);
            }
            if self.imkh_cctv && startcode == 0x1c0 && len > 80 {
                return Ok(Some((CodecId::PcmAlaw, MediaType::Audio)));
            }
            return Ok(Some((CodecId::Mp2, MediaType::Audio)));
        }
        if (0x80..=0x87).contains(&startcode) {
            return Ok(Some((CodecId::Ac3, MediaType::Audio)));
        }
        if (0x88..=0x8f).contains(&startcode) || (0x98..=0x9f).contains(&startcode) {
            /* 0x90 - 0x97 is reserved for SDDS in DVD specs */
            return Ok(Some((CodecId::Dts, MediaType::Audio)));
        }
        if (0xa0..=0xaf).contains(&startcode) {
            if len < 6 {
                return Ok(None);
            }
            let header = Self::peek_bytes(io, 6)?;
            if header.len() < 6 {
                return Ok(None);
            }
            /* DVD-Video LPCM has the dynamic range control byte here, while
             * DVD-Audio LPCM and MLP do not. Only substream 0xa0 carries
             * LPCM in DVD-Audio AOBs, MLP uses substream 0xa1. */
            let pcm_dvd = header[5] == 0x80;
            let pcm_dvda = startcode == 0xa0 && !pcm_dvd;
            let codec = if pcm_dvda {
                CodecId::PcmDvda
            } else if !pcm_dvd {
                CodecId::Mlp
            } else {
                CodecId::PcmDvd
            };
            return Ok(Some((codec, MediaType::Audio)));
        }
        if (0xb0..=0xbf).contains(&startcode) {
            return Ok(Some((CodecId::TrueHd, MediaType::Audio)));
        }
        if (0xc0..=0xcf).contains(&startcode) {
            /* Used for both AC-3 and E-AC-3 in EVOB files */
            return Ok(Some((CodecId::Ac3, MediaType::Audio)));
        }
        if (0x20..=0x3f).contains(&startcode) {
            return Ok(Some((CodecId::SubDvdSubtitle, MediaType::Subtitle)));
        }
        if (0xfd55..=0xfd5f).contains(&startcode) {
            return Ok(Some((CodecId::Vc1, MediaType::Video)));
        }
        /* 0x69/0x49 (IVTV VBI) has no codec id in oxmpeg-core. */
        Ok(None)
    }

    /// Find or create the stream for `startcode`. With `allow_new` false (after
    /// the header scan) unknown streams are skipped: the stream list was
    /// already fixed in [`Demuxer::read_header`].
    fn resolve_stream(
        &mut self,
        io: &mut BufferedIo,
        startcode: u32,
        len: i64,
        allow_new: bool,
    ) -> Result<Option<usize>> {
        if let Some(&idx) = self.id_to_stream.get(&startcode) {
            return Ok(Some(idx));
        }
        if !allow_new {
            debug!(
                startcode = format_args!("0x{startcode:x}"),
                "skipping undeclared MPEG-PS stream"
            );
            return Ok(None);
        }
        let Some((codec_id, media_type)) = self.map_codec(io, startcode, len)? else {
            return Ok(None);
        };
        let mut params = CodecParameters::new(codec_id, media_type);
        params.time_base = Rational::new(1, PS_TIME_BASE);
        if matches!(codec_id, CodecId::PcmMulaw | CodecId::PcmAlaw) {
            params.channel_layout = ChannelLayout::mono();
            params.sample_rate = 8000;
        }
        let mut stream = Stream::new(self.streams.len(), params);
        stream.time_base = Rational::new(1, PS_TIME_BASE);
        let idx = self.streams.len();
        debug!(
            startcode = format_args!("0x{startcode:x}"),
            idx,
            codec = codec_id.name(),
            "new MPEG-PS stream"
        );
        self.streams.push(stream);
        self.stream_ids.push(startcode);
        self.id_to_stream.insert(startcode, idx);
        Ok(Some(idx))
    }

    /// Pre-scan the input for streams (see the module docs), then rewind.
    fn scan_streams(&mut self, io: &mut BufferedIo) -> Result<()> {
        let start = io.tell()?;
        let seekable = io.is_seekable();
        let window = io.read_up_to(HEADER_SCAN_BYTES)?;
        if window.is_empty() {
            return Ok(());
        }
        {
            let mut mem = BufferedIo::new(Box::new(ScanIo::new(window.clone())));
            loop {
                let header = match self.read_pes_header(&mut mem) {
                    Ok(header) => header,
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                };
                self.resolve_stream(&mut mem, header.startcode, header.len, true)?;
                if mem.skip(header.len.max(0) as u64).is_err() {
                    break;
                }
            }
        }
        if seekable {
            io.seek(start)?;
        } else {
            // A pipe cannot be rewound: replay the scanned bytes.
            io.prepend(&window);
        }
        Ok(())
    }

    /// `mpegps_read_packet()` in FFmpeg `mpeg.c`.
    fn read_packet_ps(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            let header = self.read_pes_header(io)?;
            let startcode = header.startcode;
            let mut len = header.len;

            if (0x80..=0xcf).contains(&startcode) {
                if len < 4 {
                    io.skip(len.max(0) as u64)?;
                    continue;
                }
                if !self.raw_ac3 {
                    if (0xa0..=0xaf).contains(&startcode) {
                        // FFmpeg classifies LPCM/MLP here; the classification
                        // is repeated when the stream is created. A packet
                        // shorter than the 6-byte header is dropped.
                        if len < 6 {
                            io.skip(len as u64)?;
                            continue;
                        }
                    } else {
                        /* audio: skip header */
                        io.skip(3)?;
                        len -= 3;
                        if (0xb0..=0xbf).contains(&startcode) {
                            /* MLP/TrueHD audio has a 4-byte header */
                            io.read_u8()?;
                            len -= 1;
                        }
                    }
                }
            }

            let Some(stream_index) = self.resolve_stream(io, startcode, len, false)? else {
                io.skip(len.max(0) as u64)?;
                continue;
            };

            let codec_id = self.streams[stream_index].codec_params.codec_id;
            if (0xa0..=0xaf).contains(&startcode) && !self.raw_ac3 {
                /* Skip the substream headers of codecs whose decoders do not
                 * expect them. AV_CODEC_ID_PCM_DVDA parses the header from
                 * the packet. */
                let header_len = match codec_id {
                    CodecId::Mlp => 9,
                    CodecId::PcmDvd => 3,
                    _ => 0,
                };
                if len <= header_len {
                    io.skip(len.max(0) as u64)?;
                    continue;
                }
                io.skip(header_len as u64)?;
                len -= header_len;
            } else if (0xa0..=0xaf).contains(&startcode) && codec_id == CodecId::Mlp {
                if len < 6 {
                    io.skip(len.max(0) as u64)?;
                    continue;
                }
                io.skip(6)?;
                len -= 6;
            }

            let data = io.read_up_to(len.max(0) as usize)?;
            let mut pkt = Packet::from_slice(&data);
            pkt.pts = header.pts;
            pkt.dts = header.dts;
            pkt.pos = header.pos as i64;
            pkt.stream_index = stream_index;
            trace!(
                stream_index,
                pts = header.pts,
                dts = header.dts,
                size = pkt.size(),
                "MPEG-PS packet"
            );
            return Ok(pkt);
        }
    }

    /// Reset parsing state after a seek.
    fn reset_after_seek(&mut self, io: &mut BufferedIo) -> Result<()> {
        self.header_state = 0xff;
        self.raw_ac3 = false;
        self.last_pos = io.tell()?;
        Ok(())
    }
}

/// Guess the video codec of a `0x1e0-0x1ef` PES stream from the start of its
/// payload, standing in for FFmpeg's `request_probe` codec probe.
fn sniff_mpeg_video(peek: &[u8]) -> CodecId {
    let mut i = 0;
    while i + 3 < peek.len() {
        if peek[i..i + 3] == [0, 0, 1] {
            let code = peek[i + 3];
            match code {
                0xb3 => {
                    // Sequence header: an MPEG-2 sequence extension follows
                    // in the next bytes, MPEG-1 has none.
                    let rest = &peek[i + 4..];
                    return if rest.windows(4).any(|w| w == [0, 0, 1, 0xb5]) {
                        CodecId::Mpeg2video
                    } else {
                        CodecId::Mpeg1video
                    };
                }
                // H.264 NAL units (forbidden_zero_bit is clear).
                _ if code & 0x80 == 0 && matches!(code & 0x1f, 1 | 5 | 6 | 7 | 8 | 9) => {
                    return CodecId::H264;
                }
                // HEVC NAL units.
                _ if matches!((code >> 1) & 0x3f, 32 | 33 | 34 | 19 | 20 | 21 | 39) => {
                    return CodecId::Hevc;
                }
                _ => {}
            }
        }
        i += 1;
    }
    CodecId::Mpeg2video
}

/// `check_pes()` in FFmpeg `mpeg.c`: does this start code look like a PES
/// packet header? `p` starts at the start code's last byte (the stream id).
fn check_pes(p: &[u8]) -> bool {
    let at = |i: usize| p.get(i).copied().unwrap_or(0);
    let pes2 = (at(3) & 0xc0) == 0x80
        && (at(4) & 0xc0) != 0x40
        && ((at(4) & 0xc0) == 0x00 || (at(4) & 0xc0) >> 2 == (at(6) & 0xf0));

    let mut i = 3;
    while i < p.len() && p[i] == 0xff {
        i += 1;
    }
    if at(i) & 0xc0 == 0x40 {
        i += 2;
    }
    let b = at(i);
    let pes1 = if b & 0xf0 == 0x20 {
        at(i) & at(i + 2) & at(i + 4) & 1 != 0
    } else if b & 0xf0 == 0x30 {
        at(i) & at(i + 2) & at(i + 4) & at(i + 5) & at(i + 7) & at(i + 9) & 1 != 0
    } else {
        b == 0x0f
    };
    pes1 || pes2
}

/// `check_pack_header()` in FFmpeg `mpeg.c`. `buf` starts at the start code's
/// last byte, so `buf[1]` is the first byte after it.
fn check_pack_header(buf: &[u8]) -> bool {
    let b = buf.get(1).copied().unwrap_or(0);
    (b & 0xc0) == 0x40 || (b & 0xf0) == 0x20
}

/// `mpegps_probe()` in FFmpeg `mpeg.c`.
fn mpegps_probe(buf: &[u8]) -> i32 {
    let mut code: u32 = u32::MAX;
    let mut sys = 0i64;
    let mut pspack = 0i64;
    let mut priv1 = 0i64;
    let mut vid = 0i64;
    let mut audio = 0i64;
    let mut invalid = 0i64;
    let mut score = 0;
    let mut endpes = 0i64;

    let mut i = 0usize;
    while i < buf.len() {
        code = (code << 8).wrapping_add(u32::from(buf[i]));
        if code & 0xffffff00 == 0x100 {
            let len = i64::from(buf.get(i + 1).copied().unwrap_or(0)) << 8
                | i64::from(buf.get(i + 2).copied().unwrap_or(0));
            let pes = endpes <= i as i64 && check_pes(&buf[i..]);
            let pack = check_pack_header(&buf[i..]);

            if code == SYSTEM_HEADER_START_CODE {
                sys += 1;
            } else if code == PACK_START_CODE && pack {
                pspack += 1;
            } else if code & 0xf0 == VIDEO_ID && pes {
                endpes = i as i64 + len;
                vid += 1;
            } else if code & 0xe0 == AUDIO_ID && pes {
                audio += 1;
                i += len as usize;
            } else if code == PRIVATE_STREAM_1 && pes {
                priv1 += 1;
                i += len as usize;
            } else if code == 0x1fd && pes {
                vid += 1;
            } else if (code & 0xf0 == VIDEO_ID
                || code & 0xe0 == AUDIO_ID
                || code == PRIVATE_STREAM_1)
                && !pes
            {
                invalid += 1;
            }
        }
        i += 1;
    }

    if vid + audio > invalid + 1 {
        /* invalid VDR files and short PES streams */
        score = PROBE_SCORE_EXTENSION / 2;
    }
    if sys > invalid && sys * 9 <= pspack * 10 {
        return if audio > 12 || vid > 3 || pspack > 2 {
            PROBE_SCORE_EXTENSION + 2
        } else {
            PROBE_SCORE_EXTENSION / 2 + i32::from(audio + vid + pspack > 1)
        };
    }
    if pspack > invalid && (priv1 + vid + audio) * 10 >= pspack * 9 {
        return if pspack > 2 {
            PROBE_SCORE_EXTENSION + 2
        } else {
            PROBE_SCORE_EXTENSION / 2
        };
    }
    if ((vid != 0) ^ (audio != 0))
        && (audio > 4 || vid > 1)
        && sys == 0
        && pspack == 0
        && buf.len() > 2048
        && vid + audio > invalid
    {
        return if audio > 12 || vid > 6 + 2 * invalid {
            PROBE_SCORE_EXTENSION + 1
        } else {
            PROBE_SCORE_EXTENSION / 2
        };
    }
    score
}

impl Demuxer for MpegPsDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let last_pos = io.tell()?;
        self.header_state = 0xff;

        // mpegps_read_header(): IMKH (CCTV) / Sofdec signatures.
        let magic = io.read_up_to(6)?;
        if magic.starts_with(b"IMKH") {
            self.imkh_cctv = true;
        } else if magic.starts_with(b"Sofdec") {
            self.sofdec = 1;
        } else {
            io.seek(last_pos)?;
        }

        self.scan_streams(io)?;
        self.last_pos = io.tell()?;
        self.header_read = true;
        debug!(streams = self.streams.len(), "MPEG-PS header scan done");
        Ok(DemuxerHeader {
            streams: self.streams.clone(),
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        // An external seek invalidates the carried start code state.
        if io.tell()? != self.last_pos {
            self.header_state = 0xff;
            self.raw_ac3 = false;
        }
        let pkt = self.read_packet_ps(io)?;
        self.last_pos = io.tell()?;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        // A seek rewinds the byte stream, which a pipe cannot do.
        if !io.is_seekable() {
            return Err(Error::InvalidData);
        }
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            return self.reset_after_seek(io);
        }
        if stream_index >= self.streams.len() {
            return Err(Error::StreamNotFound);
        }
        // No index: scan PES headers from the start for the requested stream
        // and land on the first packet at or after the target.
        let id = self.stream_ids[stream_index];
        io.seek(0)?;
        self.header_state = 0xff;
        self.raw_ac3 = false;
        let mut best_before: Option<u64> = None;
        loop {
            let header = match self.read_pes_header(io) {
                Ok(header) => header,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            if header.startcode == id && header.pts != NOPTS_VALUE {
                if header.pts >= timestamp {
                    // Default: first packet at or after the target.
                    // BACKWARD: the last one before it.
                    let pos = if flags.contains(SeekFlags::BACKWARD) {
                        best_before.unwrap_or(header.pos)
                    } else {
                        header.pos
                    };
                    io.seek(pos)?;
                    return self.reset_after_seek(io);
                }
                best_before = Some(header.pos);
            }
            io.skip(header.len.max(0) as u64)?;
        }
        if let Some(pos) = best_before {
            io.seek(pos)?;
        }
        self.reset_after_seek(io)
    }

    /// The program stream is made of variable-size packs, but a byte offset is
    /// still a valid landing spot: the parser resynchronises on the next
    /// start code, so `AVSEEK_FLAG_BYTE` seeks are supported like FFmpeg's.
    fn supports_byte_seek(&self) -> bool {
        true
    }

    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
        self.streams.clear();
        self.stream_ids.clear();
        self.id_to_stream.clear();
        self.psm_es_type = [0; 256];
        self.header_state = 0xff;
        self.raw_ac3 = false;
        self.header_read = false;
        Ok(())
    }
}

/// In-memory [`IoContext`] over the scan window. The window is parsed with
/// the same PES reader as the real input, and replayed afterwards.
struct ScanIo {
    data: Vec<u8>,
    pos: usize,
}

impl ScanIo {
    fn new(data: Vec<u8>) -> Self {
        Self { data, pos: 0 }
    }
}

impl IoContext for ScanIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = (self.data.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let new = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => self.data.len() as i64 + d,
        };
        if new < 0 {
            return Err(Error::InvalidData);
        }
        self.pos = (new as usize).min(self.data.len());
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

struct MpegPsDemuxerFactory;

impl DemuxerFactory for MpegPsDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mpeg",
            long_name: "MPEG-PS (MPEG-2 Program Stream)",
            extensions: "mpg,mpeg,m2p,m2t,m2v,m1v,mpv,evob,vob,vro,mpe",
            mime_types: "video/mpeg",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        mpegps_probe(data.buf)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(MpegPsDemuxer::new()))
    }
}

inventory::submit!(&MpegPsDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_format::io::{BufferedIo, IoContext};

    use super::*;

    /// Minimal in-memory `IoContext` for unit tests.
    struct MemIo {
        data: Vec<u8>,
        pos: u64,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos as usize);
            let n = remaining.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos as usize..self.pos as usize + n]);
            self.pos += n as u64;
            Ok(n)
        }
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            self.data.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p,
                SeekFrom::Current(d) => (self.pos as i64 + d).max(0) as u64,
                SeekFrom::End(d) => (self.data.len() as i64 + d).max(0) as u64,
            };
            Ok(self.pos)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn mem_io(data: Vec<u8>) -> BufferedIo {
        BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
    }

    /// An MPEG-2 pack header (10-byte payload after the start code).
    fn pack_mpeg2() -> Vec<u8> {
        vec![
            0, 0, 1, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x43, 0x3b, 0x7b, 0xf8,
        ]
    }

    /// An MPEG-1 pack header (8-byte payload after the start code).
    fn pack_mpeg1() -> Vec<u8> {
        vec![
            0, 0, 1, 0xba, 0x21, 0x00, 0x01, 0x00, 0x01, 0xa1, 0x9c, 0x6d,
        ]
    }

    fn system_header() -> Vec<u8> {
        let payload = [
            0xa1u8, 0x9d, 0xbd, 0x04, 0x21, 0xff, 0xe0, 0xe0, 0xe6, 0xbd, 0xc0, 0x20,
        ];
        let mut v = vec![0, 0, 1, 0xbb];
        v.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        v.extend_from_slice(&payload);
        v
    }

    /// A five-byte PES timestamp; `marker` is 0x2 for PTS-only, 0x3 for a
    /// leading PTS and 0x1 for a following DTS.
    fn pts_field(marker: u8, ts: i64) -> [u8; 5] {
        let p = ts as u64;
        [
            (marker << 4) | ((((p >> 30) & 0x07) as u8) << 1) | 1,
            ((p >> 22) & 0xff) as u8,
            (((p >> 14) & 0xff) as u8) | 1,
            ((p >> 7) & 0xff) as u8,
            (((p & 0x7f) as u8) << 1) | 1,
        ]
    }

    /// An MPEG-2 PES packet (0x80 marker, optional PTS/DTS).
    fn pes(stream_id: u8, pts: Option<i64>, dts: Option<i64>, payload: &[u8]) -> Vec<u8> {
        let mut opt = Vec::new();
        let mut flags = 0u8;
        if let Some(p) = pts {
            flags |= 0x80;
            opt.extend_from_slice(&pts_field(0x2, p));
        }
        if let Some(d) = dts {
            flags |= 0x40;
            opt.extend_from_slice(&pts_field(0x1, d));
        }
        let mut v = vec![0, 0, 1, stream_id];
        let len = 3 + opt.len() + payload.len();
        v.extend_from_slice(&(len as u16).to_be_bytes());
        v.push(0x80);
        v.push(flags);
        v.push(opt.len() as u8);
        v.extend_from_slice(&opt);
        v.extend_from_slice(payload);
        v
    }

    /// An MPEG-1 PES packet carrying PTS and DTS.
    fn pes_mpeg1(stream_id: u8, pts: i64, dts: i64, payload: &[u8]) -> Vec<u8> {
        let mut opt = Vec::new();
        opt.extend_from_slice(&pts_field(0x3, pts));
        opt.extend_from_slice(&pts_field(0x1, dts));
        let mut v = vec![0, 0, 1, stream_id];
        v.extend_from_slice(&((opt.len() + payload.len()) as u16).to_be_bytes());
        v.extend_from_slice(&opt);
        v.extend_from_slice(payload);
        v
    }

    fn padding(n: usize) -> Vec<u8> {
        let mut v = vec![0, 0, 1, 0xbe];
        v.extend_from_slice(&(n as u16).to_be_bytes());
        v.extend(std::iter::repeat_n(0xff, n));
        v
    }

    /// A program stream map declaring `(stream_type, es_id)` entries.
    fn psm(entries: &[(u8, u8)]) -> Vec<u8> {
        let mut es_map = Vec::new();
        for &(t, id) in entries {
            es_map.push(t);
            es_map.push(id);
            es_map.extend_from_slice(&0u16.to_be_bytes());
        }
        let mut body = vec![0xe0, 0xff];
        body.extend_from_slice(&0u16.to_be_bytes()); // program_stream_info_length
        body.extend_from_slice(&(es_map.len() as u16).to_be_bytes());
        body.extend_from_slice(&es_map);
        body.extend_from_slice(&0u32.to_be_bytes()); // crc32
        let mut v = vec![0, 0, 1, 0xbc];
        v.extend_from_slice(&(body.len() as u16).to_be_bytes());
        v.extend_from_slice(&body);
        v
    }

    fn mpeg2_seq() -> Vec<u8> {
        vec![
            0, 0, 1, 0xb3, 0x14, 0x00, 0xf0, 0x13, 0xff, 0xff, 0xe0, 0x18, 0, 0, 1, 0xb5, 0x80, 0,
            0, 0,
        ]
    }

    fn mpeg1_seq() -> Vec<u8> {
        vec![
            0, 0, 1, 0xb3, 0x14, 0x00, 0xf0, 0x13, 0xff, 0xff, 0xe0, 0x18, 0, 0, 1, 0x00, 0x00,
            0x08,
        ]
    }

    fn open(data: Vec<u8>) -> (MpegPsDemuxer, BufferedIo) {
        let mut io = mem_io(data);
        let mut d = MpegPsDemuxer::new();
        d.read_header(&mut io).unwrap();
        (d, io)
    }

    #[test]
    fn probe_detects_program_stream() {
        let mut data = Vec::new();
        for _ in 0..5 {
            data.extend_from_slice(&pack_mpeg2());
            data.extend_from_slice(&system_header());
            data.extend_from_slice(&pes(0xe0, Some(9000), None, &mpeg2_seq()));
            data.extend_from_slice(&pes(
                0xbd,
                Some(9000),
                None,
                &[0x80, 0, 0, 0, 0x0b, 0x77, 0x11, 0x22],
            ));
        }
        assert!(mpegps_probe(&data) > 0);
        assert_eq!(
            mpegps_probe(b"hello world, definitely not a program stream"),
            0
        );
    }

    #[test]
    fn probe_prefers_program_stream_over_bare_pes() {
        // A bare PES stream scores extension+1 at most; PS with packs scores
        // extension+2.
        let mut bare = Vec::new();
        for _ in 0..15 {
            bare.extend_from_slice(&pes(0xc0, Some(1), None, &[0xff; 200]));
        }
        let mut ps = Vec::new();
        for _ in 0..5 {
            ps.extend_from_slice(&pack_mpeg2());
            ps.extend_from_slice(&pes(0xe0, Some(1), None, &mpeg2_seq()));
        }
        assert!(mpegps_probe(&ps) > mpegps_probe(&bare));
    }

    #[test]
    fn demuxes_video_ac3_and_subpicture() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&system_header());
        data.extend_from_slice(&pes(0xe0, Some(9000), Some(8000), &mpeg2_seq()));
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(
            0xbd,
            Some(9100),
            None,
            &[0x80, 0, 0, 0, 0x0b, 0x77, 0xaa, 0xbb],
        ));
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xbd, Some(9200), None, &[0x20, 0x01, 0x02, 0x03]));
        let (mut d, mut io) = open(data);

        assert_eq!(d.streams.len(), 3);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::Mpeg2video);
        assert_eq!(d.streams[0].codec_params.media_type, MediaType::Video);
        assert_eq!(d.streams[1].codec_params.codec_id, CodecId::Ac3);
        assert_eq!(d.streams[1].codec_params.media_type, MediaType::Audio);
        assert_eq!(d.streams[2].codec_params.codec_id, CodecId::SubDvdSubtitle);
        assert_eq!(d.streams[2].codec_params.media_type, MediaType::Subtitle);

        let video = d.read_packet(&mut io).unwrap();
        assert_eq!(video.stream_index, 0);
        assert_eq!((video.pts, video.dts), (9000, 8000));
        assert_eq!(video.data.data(), &mpeg2_seq()[..]);

        let ac3 = d.read_packet(&mut io).unwrap();
        assert_eq!(ac3.stream_index, 1);
        assert_eq!(ac3.pts, 9100);
        assert_eq!(ac3.data.data(), &[0x0b, 0x77, 0xaa, 0xbb]);

        let sub = d.read_packet(&mut io).unwrap();
        assert_eq!(sub.stream_index, 2);
        assert_eq!(sub.pts, 9200);
        assert_eq!(sub.data.data(), &[0x01, 0x02, 0x03]);
    }

    #[test]
    fn mpeg1_video_pts_dts() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg1());
        data.extend_from_slice(&pes_mpeg1(0xe0, 12345, 12000, &mpeg1_seq()));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::Mpeg1video);
        let pkt = d.read_packet(&mut io).unwrap();
        assert_eq!((pkt.pts, pkt.dts), (12345, 12000));
    }

    #[test]
    fn padding_and_system_headers_are_skipped() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg1());
        data.extend_from_slice(&padding(300));
        data.extend_from_slice(&system_header());
        data.extend_from_slice(&pack_mpeg1());
        data.extend_from_slice(&pes(0xe0, Some(42), None, &mpeg2_seq()));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 42);
    }

    #[test]
    fn psm_overrides_default_codec() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&psm(&[(0x03, 0xc0)]));
        data.extend_from_slice(&pes(0xc0, Some(7), None, &[0xff, 0xfb, 0x90, 0x64]));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::Mp3);
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 7);
    }

    #[test]
    fn raw_ac3_private_stream() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xbd, Some(5), None, &[0x0b, 0x77, 0x01, 0x02]));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::Ac3);
        let pkt = d.read_packet(&mut io).unwrap();
        assert_eq!(pkt.data.data(), &[0x0b, 0x77, 0x01, 0x02]);
    }

    #[test]
    fn same_substream_shares_one_stream() {
        let mut data = Vec::new();
        for pts in [100, 200] {
            data.extend_from_slice(&pack_mpeg2());
            data.extend_from_slice(&pes(0xbd, Some(pts), None, &[0x88, 0, 0, 0, 0x7f, 0xfe]));
        }
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::Dts);
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 100);
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 200);
    }

    #[test]
    fn dvd_nav_private_stream_2() {
        // A PCI structure: 980 bytes starting with 0, plausible BCD timecode
        // and endpts >= startpts.
        let mut pci = vec![0u8; 980];
        pci[0x0d..0x11].copy_from_slice(&100u32.to_be_bytes());
        pci[0x11..0x15].copy_from_slice(&200u32.to_be_bytes());
        pci[0x19] = 0x01;
        pci[0x1a] = 0x02;
        pci[0x1b] = 0x03;

        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&[0, 0, 1, 0xbf]);
        data.extend_from_slice(&(pci.len() as u16).to_be_bytes());
        data.extend_from_slice(&pci);
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xe0, Some(3), None, &mpeg2_seq()));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 2);
        assert_eq!(d.streams[0].codec_params.codec_id, CodecId::DvdNav);
        assert_eq!(d.streams[0].codec_params.media_type, MediaType::Data);
        let nav = d.read_packet(&mut io).unwrap();
        assert_eq!(nav.stream_index, 0);
        assert_eq!(nav.data.size(), 980);
        assert_eq!(d.read_packet(&mut io).unwrap().stream_index, 1);
    }

    #[test]
    fn non_dvd_private_stream_2_is_skipped() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&[0, 0, 1, 0xbf, 0x00, 0x04, 1, 2, 3, 4]);
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xe0, Some(1), None, &mpeg2_seq()));
        let (mut d, mut io) = open(data);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.read_packet(&mut io).unwrap().stream_index, 0);
    }

    #[test]
    fn byte_seek_lands_on_position() {
        let first = pes(0xe0, Some(100), None, &mpeg2_seq());
        let second = pes(0xe0, Some(200), None, &mpeg2_seq());
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&first);
        let second_pos = data.len() as i64;
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&second);
        let (mut d, mut io) = open(data);
        assert!(d.supports_byte_seek());
        d.seek(&mut io, 0, second_pos, SeekFlags::BYTE).unwrap();
        let pkt = d.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 200);
    }

    #[test]
    fn timestamp_seek_finds_target() {
        let mut data = Vec::new();
        for pts in [0, 900, 1800, 2700] {
            data.extend_from_slice(&pack_mpeg2());
            data.extend_from_slice(&pes(0xe0, Some(pts), None, &mpeg2_seq()));
        }
        let (mut d, mut io) = open(data);
        d.seek(&mut io, 0, 1000, SeekFlags::empty()).unwrap();
        let pkt = d.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 1800);
        d.seek(&mut io, 0, 1000, SeekFlags::BACKWARD).unwrap();
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 900);
    }

    #[test]
    fn truncated_stream_ends_cleanly() {
        let mut data = Vec::new();
        data.extend_from_slice(&pack_mpeg2());
        data.extend_from_slice(&pes(0xe0, Some(1), None, &mpeg2_seq()));
        // Half a pack header at the end.
        data.extend_from_slice(&[0, 0, 1, 0xba, 0x44]);
        let (mut d, mut io) = open(data);
        assert_eq!(d.read_packet(&mut io).unwrap().pts, 1);
        assert_eq!(d.read_packet(&mut io).unwrap_err(), Error::Eof);
    }
}
