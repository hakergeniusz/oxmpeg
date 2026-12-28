#![forbid(unsafe_code)]
// AVI demuxer for oxmpeg, translated from FFmpeg's libavformat/avidec.c.
//
// RIFF layout:
//   'RIFF' <size> 'AVI '
//     LIST 'hdrl'
//       'avih' <main AVI header>
//       LIST 'strl' (one per stream)
//         'strh' <stream header>
//         'strf' <stream format: BITMAPINFOHEADER or WAVEFORMATEX>
//         'strd' <optional codec private data>
//       LIST 'odml' ('dmlh' <OpenDML extended header>)
//       'indx' <OpenDML master index, one per stream>
//     LIST 'INFO' <metadata>
//     LIST 'movi'
//       '##dc' <compressed video> / '##wb' <audio> / '##pc' <palette>
//       'ix##' <OpenDML leaf index at the end of the list>
//     'idx1' <optional AVI index>
//   'RIFF' <size> 'AVIX'          (repeated until EOF for > 1 GiB files)
//     LIST 'movi'
//       '##dc' / '##wb' / 'ix##'   (chunk numbering continues)
//
// The first RIFF carries the headers; every following AVIX RIFF only carries
// another `movi` list. Packet reading walks the file linearly across all RIFFs
// (`avi_sync()`), which is also how FFmpeg reads OpenDML files; the OpenDML
// master index is parsed for non-interleaved reading and keyframe flags.
//
// Timestamps are derived from each stream's `strh` scale/rate pair; the AVI
// frame counter is advanced by `get_duration()` exactly as in FFmpeg.

mod tags;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use oxmpeg_format_mp3_demux::mpa;
use tracing::{debug, trace};

use tags::{bmp_tag_to_codec_id, mov_tag_to_codec_id, tag_pixel_format, wav_tag_to_codec_id};

// ---------------------------------------------------------------------------
// Constants from libavformat/avi.h and the FFmpeg source
// ---------------------------------------------------------------------------

/// `AVIF_MUSTUSEINDEX`: force non-interleaved mode.
const AVIF_MUSTUSEINDEX: u32 = 0x0000_0020;
/// `AVIIF_INDEX`: idx1 entry flag marking a keyframe.
const AVIIF_INDEX: u32 = 0x0000_0010;
/// `AVINDEX_KEYFRAME`: internal index entry flag marking a keyframe.
const AVINDEX_KEYFRAME: u32 = 0x0001;
/// `AV_TIME_BASE`: microseconds per second.
const AV_TIME_BASE: i64 = 1_000_000;
/// `MAX_ODML_DEPTH`: recursion limit for nested OpenDML index chunks.
const MAX_ODML_DEPTH: i32 = 1000;
/// Largest amount of audio buffered while waiting for a frame boundary.
/// Streams that never yield a valid boundary are emitted as one packet at
/// this size, so a bad stream cannot grow the buffer without bound.
const MAX_GROUPED_AUDIO: usize = 1 << 20;

const TAG_RIFF: u32 = u32::from_le_bytes(*b"RIFF");
const TAG_ON2: u32 = u32::from_le_bytes(*b"ON2 ");
const TAG_LIST: u32 = u32::from_le_bytes(*b"LIST");
const TAG_MOVI: u32 = u32::from_le_bytes(*b"movi");
const TAG_INFO: u32 = u32::from_le_bytes(*b"INFO");
const TAG_AVIH: u32 = u32::from_le_bytes(*b"avih");
const TAG_AMVH: u32 = u32::from_le_bytes(*b"amvh");
const TAG_STRH: u32 = u32::from_le_bytes(*b"strh");
const TAG_STRF: u32 = u32::from_le_bytes(*b"strf");
const TAG_STRD: u32 = u32::from_le_bytes(*b"strd");
const TAG_VPRP: u32 = u32::from_le_bytes(*b"vprp");
const TAG_IDX1: u32 = u32::from_le_bytes(*b"idx1");
const TAG_IDIT: u32 = u32::from_le_bytes(*b"IDIT");
const TAG_NDX: u32 = u32::from_le_bytes(*b"ndx ");
const TAG_JUNK: u32 = u32::from_le_bytes(*b"JUNK");
const TAG_VIDS: u32 = u32::from_le_bytes(*b"vids");
const TAG_AUDS: u32 = u32::from_le_bytes(*b"auds");
const TAG_TXTS: u32 = u32::from_le_bytes(*b"txts");
const TAG_DATS: u32 = u32::from_le_bytes(*b"dats");
const TAG_PADS: u32 = u32::from_le_bytes(*b"pads");
const TAG_DXSB: u32 = u32::from_le_bytes(*b"DXSB");
const TAG_DXSA: u32 = u32::from_le_bytes(*b"DXSA");
const TAG_DMLH: u32 = u32::from_le_bytes(*b"dmlh");
const TAG_INDX: u32 = u32::from_le_bytes(*b"indx");

/// AVI metadata tags read by `avi_read_tag()` (avidec.c:323).
const METADATA_TAGS: [u32; 9] = [
    u32::from_le_bytes(*b"strn"),
    u32::from_le_bytes(*b"isbj"),
    u32::from_le_bytes(*b"inam"),
    u32::from_le_bytes(*b"iart"),
    u32::from_le_bytes(*b"icop"),
    u32::from_le_bytes(*b"icmt"),
    u32::from_le_bytes(*b"ignr"),
    u32::from_le_bytes(*b"iprd"),
    u32::from_le_bytes(*b"isft"),
];

/// Valid RIFF form types (`avi_headers` in avidec.c).
const AVI_HEADERS: [[u8; 4]; 5] = [*b"AVI ", *b"AVIX", *b"AVI\x19", *b"ON2f", *b"AMV "];

/// `avi_metadata_conv` (avidec.c:119): native AVI metadata keys to the
/// generic names FFmpeg exposes.
const AVI_METADATA_CONV: [(&str, &str); 9] = [
    ("strn", "title"),
    ("isbj", "subject"),
    ("inam", "title"),
    ("iart", "artist"),
    ("icop", "copyright"),
    ("icmt", "comment"),
    ("ignr", "genre"),
    ("iprd", "product"),
    ("isft", "software"),
];

/// `ff_riff_info_conv` (riff.c:636): RIFF INFO fourccs to generic names.
const RIFF_INFO_CONV: [(&str, &str); 13] = [
    ("IART", "artist"),
    ("ICMT", "comment"),
    ("ICOP", "copyright"),
    ("ICRD", "date"),
    ("IGNR", "genre"),
    ("ILNG", "language"),
    ("INAM", "title"),
    ("IPRD", "album"),
    ("IPRT", "track"),
    ("ITRK", "track"),
    ("ISFT", "encoder"),
    ("ISMP", "timecode"),
    ("ITCH", "encoded_by"),
];

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct IndexEntry {
    /// Absolute file offset of the chunk header.
    pos: u64,
    /// Frame counter (or byte counter) at this entry.
    timestamp: i64,
    size: u32,
    /// `AVINDEX_*` flags.
    flags: u32,
}

#[derive(Debug, Clone)]
struct AviStreamState {
    /// Current frame (video) or byte (audio) counter used to compute the PTS.
    frame_offset: i64,
    /// Bytes remaining in the current `movi` chunk.
    remaining: u32,
    packet_size: u32,
    handler: u32,
    scale: u32,
    rate: u32,
    /// Size of one sample (or packet) in bytes, from `strh`.
    sample_size: i32,
    /// Block align variable used to emulate bugs in the MS dshow demuxer.
    dshow_block_align: u32,
    /// Temporary storage used while parsing idx1.
    cum_len: i64,
    /// Normally 'd'<<8 + 'c' or 'w'<<8 + 'b'.
    prefix: u32,
    prefix_count: i32,
    /// Number of frames declared in `strh`.
    nb_frames: i64,
    index: Vec<IndexEntry>,
    codec_type: MediaType,
    /// Codec resolved from `strf`, used to pick the audio grouping strategy.
    codec_id: CodecId,
}

impl AviStreamState {
    fn new() -> Self {
        Self {
            frame_offset: 0,
            remaining: 0,
            packet_size: 0,
            handler: 0,
            scale: 1,
            rate: 25,
            sample_size: 0,
            dshow_block_align: 0,
            cum_len: 0,
            prefix: 0,
            prefix_count: 0,
            nb_frames: 0,
            index: Vec::new(),
            codec_type: MediaType::Data,
            codec_id: CodecId::None,
        }
    }
}

/// Audio bytes buffered for one stream while chunks are regrouped.
///
/// AVI audio chunks are not necessarily aligned to codec frames: MP3 can
/// store one frame in several chunks (or several frames in one chunk), and
/// PCM-style chunks can be shorter than `dwSampleSize`. FFmpeg's AVI demuxer
/// returns whole chunks and relies on libavcodec parsers to fix the
/// boundaries; Oxmpeg has no parser layer, so the demuxer groups the buffered
/// bytes itself.
#[derive(Debug, Default)]
struct AudioPending {
    /// Bytes read from `movi` chunks but not yet emitted.
    data: Vec<u8>,
    /// File offset of the first buffered byte.
    start_pos: u64,
    /// Next byte to feed to the MPEG audio header scan.
    scan: usize,
    /// Rolling 32-bit MPEG audio header candidate.
    state: u32,
    /// Payload bytes left in the MPEG audio frame whose header was found.
    frame_left: u32,
}

struct AviDemuxer {
    streams_state: Vec<AviStreamState>,
    riff_end: u64,
    movi_end: u64,
    fsize: u64,
    movi_list: u64,
    last_pkt_pos: u64,
    /// Currently active stream for a partially read chunk; -1 means resync.
    stream_index: i32,
    index_loaded: bool,
    non_interleaved: bool,
    header_read: bool,
    frame_period: u32,
    /// Set by the `dmlh` chunk: the file is OpenDML (multi-RIFF).
    is_odml: bool,
    /// Recursion depth while reading nested OpenDML index chunks.
    odml_depth: i32,
    /// Index bytes consumed by `read_odml_index()` (loop guard).
    odml_read: i64,
    /// Highest index position read by `read_odml_index()` (loop guard).
    odml_max_pos: i64,
    /// Highest packet DTS seen, used to detect poor interleaving.
    dts_max: i64,
    /// Per-stream audio bytes buffered for regrouping.
    audio_pending: Vec<AudioPending>,
    /// Completed grouped packets, returned before reading further chunks.
    grouped_packets: VecDeque<Packet>,
}

impl AviDemuxer {
    fn new() -> Self {
        Self {
            streams_state: Vec::new(),
            riff_end: 0,
            movi_end: 0,
            fsize: 0,
            movi_list: 0,
            last_pkt_pos: 0,
            stream_index: -1,
            index_loaded: false,
            non_interleaved: false,
            header_read: false,
            frame_period: 0,
            is_odml: false,
            odml_depth: 0,
            odml_read: 0,
            odml_max_pos: 0,
            dts_max: 0,
            audio_pending: Vec::new(),
            grouped_packets: VecDeque::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn tag_bytes(tag: u32) -> [u8; 4] {
    tag.to_le_bytes()
}

/// `get_duration()` from avidec.c:147.
fn get_duration(ast: &AviStreamState, len: i32) -> i64 {
    if ast.sample_size != 0 {
        i64::from(len)
    } else if ast.dshow_block_align != 0 {
        (i64::from(len) + i64::from(ast.dshow_block_align) - 1) / i64::from(ast.dshow_block_align)
    } else {
        1
    }
}

/// `get_stream_idx()` from avidec.c:1238. Returns 100 for an invalid tag.
fn get_stream_idx(d: &[u8; 2]) -> usize {
    if d[0].is_ascii_digit() && d[1].is_ascii_digit() {
        ((d[0] - b'0') as usize) * 10 + (d[1] - b'0') as usize
    } else {
        100
    }
}

/// `av_index_search_timestamp()` from seek.c:245, for the `AVSEEK_FLAG_ANY`
/// callers used by the AVI demuxer (no discarded frames in AVI).
///
/// Returns the last entry with `timestamp <= wanted` when `backward` is set,
/// otherwise the first entry with `timestamp >= wanted`; -1 past the end.
fn index_search_timestamp(entries: &[IndexEntry], wanted: i64, backward: bool) -> i32 {
    let mut a: i32 = -1;
    let mut b: i32 = entries.len() as i32;
    if b != 0 && entries[(b - 1) as usize].timestamp < wanted {
        a = b - 1;
    }
    while b - a > 1 {
        let m = (a + b) >> 1;
        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted {
            b = m;
        }
        if timestamp <= wanted {
            a = m;
        }
    }
    let m = if backward { a } else { b };
    if m == entries.len() as i32 { -1 } else { m }
}

/// `av_add_index_entry()` from seek.c: inserts keeping entries sorted by
/// timestamp, after any existing entry with the same timestamp.
fn add_index_entry(index: &mut Vec<IndexEntry>, entry: IndexEntry) {
    if index.is_empty() || index[index.len() - 1].timestamp < entry.timestamp {
        index.push(entry);
        return;
    }
    let mut a: i32 = -1;
    let mut b = index.len() as i32;
    while b - a > 1 {
        let m = (a + b) >> 1;
        if index[m as usize].timestamp >= entry.timestamp {
            b = m;
        }
        if index[m as usize].timestamp <= entry.timestamp {
            a = m;
        }
    }
    index.insert(a.max(0) as usize, entry);
}

/// Read a chunk header, translating a clean EOF into `InvalidData` for the
/// header parser (matching `if (avio_feof(pb)) return AVERROR_INVALIDDATA;`).
fn read_chunk_header(io: &mut BufferedIo) -> Result<(u32, u32)> {
    let tag = match io.read_u32le() {
        Ok(v) => v,
        Err(Error::Eof) => return Err(Error::InvalidData),
        Err(e) => return Err(e),
    };
    let size = match io.read_u32le() {
        Ok(v) => v,
        Err(Error::Eof) => return Err(Error::InvalidData),
        Err(e) => return Err(e),
    };
    Ok((tag, size))
}

/// Skip a chunk padded to an even boundary, as done for most header tags.
fn skip_chunk(io: &mut BufferedIo, size: u32) -> Result<()> {
    io.skip(u64::from(size) + u64::from(size & 1))
}

/// `ff_metadata_conv(&metadata, NULL, conv)`: rename native keys to their
/// generic names (case-insensitively). Unmapped entries keep their key.
fn metadata_conv(metadata: &mut Metadata, conv: &[(&str, &str)]) {
    let entries: Vec<(String, String)> = metadata
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    *metadata = Metadata::new();
    for (key, value) in entries {
        let key = conv
            .iter()
            .find(|(native, _)| key.eq_ignore_ascii_case(native))
            .map_or(key, |(_, generic)| (*generic).to_string());
        metadata.set(key, value);
    }
}

/// Read metadata strings from a `LIST INFO` chunk (`ff_read_riff_info`).
fn read_riff_info(io: &mut BufferedIo, size: u64, metadata: &mut Metadata) -> Result<()> {
    let end = io.tell()?.saturating_add(size);
    while io.tell()? + 8 <= end {
        let tag = match io.read_u32le() {
            Ok(v) => v,
            Err(_) => break,
        };
        let chunk_size = match io.read_u32le() {
            Ok(v) => v,
            Err(_) => break,
        };
        let pos = io.tell()?;
        if u64::from(chunk_size) > end.saturating_sub(pos) {
            break;
        }
        let value = io.read_bytes(chunk_size as usize)?;
        if chunk_size & 1 != 0 {
            io.skip(1)?;
        }
        let key = String::from_utf8_lossy(&tag_bytes(tag)).into_owned();
        let value = value.split(|b| *b == 0).next().unwrap_or(&value);
        metadata.set(key, String::from_utf8_lossy(value).into_owned());
    }
    Ok(())
}

/// `avi_read_tag()` from avidec.c:323. String metadata is NUL terminated and
/// chunk sizes are padded to an even boundary.
fn read_avi_tag(
    io: &mut BufferedIo,
    tag: u32,
    size: u32,
    metadata: Option<&mut Metadata>,
) -> Result<()> {
    if size == u32::MAX {
        return Err(Error::InvalidArgument);
    }
    let padded = size.wrapping_add(size & 1);
    let mut value = io.read_bytes(padded as usize)?;
    let end = value.iter().position(|b| *b == 0).unwrap_or(value.len());
    value.truncate(end);
    if let Some(metadata) = metadata {
        let key = String::from_utf8_lossy(&tag_bytes(tag)).into_owned();
        metadata.set(key, String::from_utf8_lossy(&value).into_owned());
    }
    Ok(())
}

/// `ff_get_extradata()` equivalent: read up to `len` bytes (truncated files
/// yield whatever is left, matching `av_get_packet` behaviour).
fn get_extradata(io: &mut BufferedIo, len: usize) -> Result<Vec<u8>> {
    io.read_up_to(len)
}

// ---------------------------------------------------------------------------
// Header parsing helpers (inlined from avidec.c)
// ---------------------------------------------------------------------------

impl AviDemuxer {
    /// Parse the `avih` / `amvh` main header (avidec.c:589-604).
    fn parse_avih(
        &mut self,
        io: &mut BufferedIo,
        size: u32,
        avih_width: &mut u32,
        avih_height: &mut u32,
    ) -> Result<()> {
        self.frame_period = io.read_u32le()?;
        let _max_bytes_per_sec = io.read_u32le()?;
        let _padding = io.read_u32le()?;
        let flags = io.read_u32le()?;
        self.non_interleaved |= flags & AVIF_MUSTUSEINDEX != 0;

        io.skip(8)?;
        let _total_frames = io.read_u32le()?;
        let _initial_frames = io.read_u32le()?;
        *avih_width = io.read_u32le()?;
        *avih_height = io.read_u32le()?;

        let consumed = 10 * 4;
        if size > consumed {
            skip_chunk(io, size - consumed)?;
        }
        Ok(())
    }

    /// Parse a `strh` stream header (avidec.c:605-762). A `pads` stream is
    /// skipped and returns `None`.
    #[allow(clippy::too_many_arguments)]
    fn parse_strh(
        &mut self,
        io: &mut BufferedIo,
        size: u32,
        stream_index: &mut i32,
        codec_type: &mut MediaType,
        amv_file_format: bool,
    ) -> Result<Option<(AviStreamState, Stream)>> {
        let mut tag1 = io.read_u32le()?;
        let handler = io.read_u32le()?;
        if tag1 == TAG_PADS {
            skip_chunk(io, size.saturating_sub(8))?;
            return Ok(None);
        }

        *stream_index += 1;
        let idx = *stream_index as usize;
        let mut state = AviStreamState::new();
        state.handler = handler;

        if amv_file_format {
            tag1 = if idx == 0 { TAG_VIDS } else { TAG_AUDS };
        }

        let _flags = io.read_u32le()?;
        let _priority = io.read_u16le()?;
        let _language = io.read_u16le()?;
        let _initial_frame = io.read_u32le()?;
        state.scale = io.read_u32le()?;
        state.rate = io.read_u32le()?;
        if state.scale == 0 || state.rate == 0 {
            if self.frame_period != 0 {
                state.rate = 1_000_000;
                state.scale = self.frame_period;
            } else {
                state.rate = 25;
                state.scale = 1;
            }
        }

        let start = io.read_u32le()?;
        let nb_frames = io.read_u32le()?;
        let _buffer_size = io.read_u32le()?;
        let _quality = io.read_u32le()?;
        state.sample_size = io.read_i32le()?;
        if state.sample_size < 0 {
            state.sample_size = 0;
        }
        state.cum_len = i64::from(start) * i64::from(state.sample_size.max(1));
        state.frame_offset = state.cum_len;
        state.nb_frames = i64::from(nb_frames);

        *codec_type = match tag1 {
            TAG_VIDS => MediaType::Video,
            TAG_AUDS => MediaType::Audio,
            TAG_TXTS => MediaType::Subtitle,
            TAG_DATS => MediaType::Data,
            _ => MediaType::Data,
        };
        state.codec_type = *codec_type;
        if *codec_type == MediaType::Video {
            state.sample_size = 0;
        }

        if size > 48 {
            skip_chunk(io, size - 48)?;
        }

        let mut params = CodecParameters::new(CodecId::None, *codec_type);
        params.time_base = Rational::new(state.scale as i32, state.rate as i32);
        params.codec_tag = handler;
        let mut stream = Stream::new(idx, params);
        stream.time_base = Rational::new(state.scale as i32, state.rate as i32);
        stream.nb_frames = i64::from(nb_frames);
        if *codec_type == MediaType::Video {
            stream.duration = i64::from(nb_frames);
        }
        Ok(Some((state, stream)))
    }

    /// Parse a `strf` chunk: BITMAPINFOHEADER for video, WAVEFORMATEX for audio.
    #[allow(clippy::too_many_arguments)]
    fn parse_strf(
        &mut self,
        io: &mut BufferedIo,
        size: u32,
        stream_index: usize,
        amv_file_format: bool,
        avih_width: u32,
        avih_height: u32,
        stream: &mut Stream,
    ) -> Result<()> {
        let codec_type = self.streams_state[stream_index].codec_type;
        match codec_type {
            MediaType::Video => {
                let params = &mut stream.codec_params;
                if amv_file_format {
                    params.width = avih_width;
                    params.height = avih_height;
                    params.codec_id = CodecId::Mpeg4;
                    params.codec_tag = u32::from_le_bytes(*b"AMV ");
                    skip_chunk(io, size)?;
                    return Ok(());
                }

                let esize = io.read_u32le()?;
                let width = io.read_i32le()?;
                let height = io.read_i32le()?;
                let _planes = io.read_u16le()?;
                let bits = io.read_u16le()?;
                let compression = io.read_u32le()?;
                let _image_size = io.read_u32le()?;
                let _xppm = io.read_u32le()?;
                let _yppm = io.read_u32le()?;
                let _clr_used = io.read_u32le()?;
                let _clr_important = io.read_u32le()?;

                if compression == TAG_DXSB || compression == TAG_DXSA {
                    params.media_type = MediaType::Subtitle;
                    params.codec_tag = compression;
                    params.codec_id = CodecId::SubXsub;
                    self.streams_state[stream_index].codec_type = MediaType::Subtitle;
                    return Ok(());
                }

                params.width = width.unsigned_abs();
                params.height = height.unsigned_abs();
                params.bits_per_coded_sample = u32::from(bits);
                params.codec_tag = compression;
                params.codec_id = bmp_tag_to_codec_id(compression);
                if params.codec_id == CodecId::None {
                    // If codec is not found yet, try with the mov tags.
                    params.codec_id = mov_tag_to_codec_id(compression);
                }
                // Codecs whose profile travels in the fourcc (ProRes) need a
                // pixel-format hint for the decoder adapter.
                params.pixel_format = tag_pixel_format(compression);

                // This is needed to get the pict type which is necessary for
                // generating correct pts.
                if compression == 0 && params.height > 0 {
                    params.extradata.extend_from_slice(b"BottomUp");
                }

                let mut consumed = 40u32;
                if size > 40 && u64::from(size) < self.fsize {
                    let mut extradata_size = size - 40;
                    if esize == size - 1 && esize & 1 != 0 {
                        extradata_size = esize - 40;
                    }
                    let data = get_extradata(io, extradata_size as usize)?;
                    consumed += data.len() as u32;
                    params.extradata = data;
                }
                if params.extradata.len() & 1 != 0 {
                    io.skip(1)?;
                    consumed += 1;
                }
                if size > consumed {
                    skip_chunk(io, size - consumed)?;
                }
            }
            MediaType::Audio => {
                let params = &mut stream.codec_params;
                if size < 14 {
                    return Err(Error::InvalidData);
                }
                let id = io.read_u16le()?;
                let channels = io.read_u16le()?;
                let sample_rate = io.read_u32le()?;
                let byte_rate = io.read_u32le()?;
                let block_align = io.read_u16le()?;
                let bits = if size == 14 { 8 } else { io.read_u16le()? };

                params.media_type = MediaType::Audio;
                params.codec_tag = u32::from(id);
                params.codec_id = wav_tag_to_codec_id(id, bits);
                params.sample_rate = sample_rate;
                params.channel_layout = ChannelLayout::unspec(i32::from(channels));
                params.bits_per_coded_sample = u32::from(bits);
                params.block_align = u32::from(block_align);
                params.bit_rate = i64::from(byte_rate) * 8;

                let ast = &mut self.streams_state[stream_index];
                ast.codec_id = params.codec_id;
                ast.dshow_block_align = u32::from(block_align);
                if ast.sample_size != 0
                    && block_align != 0
                    && ast.sample_size != i32::from(block_align)
                {
                    ast.sample_size = i32::from(block_align);
                }

                let mut consumed = if size == 14 { 14 } else { 16 };
                if size >= 18 {
                    let cb_size = io.read_u16le()?;
                    let cb = u32::from(cb_size).min(size.saturating_sub(18));
                    if cb > 0 {
                        params.extradata = io.read_bytes(cb as usize)?;
                    }
                    consumed = 18 + params.extradata.len() as u32;
                }
                if size & 1 != 0 {
                    io.skip(1)?;
                    consumed += 1;
                }
                if size > consumed {
                    skip_chunk(io, size - consumed)?;
                }
            }
            _ => {
                stream.codec_params.media_type = MediaType::Data;
                stream.codec_params.codec_id = CodecId::None;
                stream.codec_params.codec_tag = 0;
                skip_chunk(io, size)?;
            }
        }
        Ok(())
    }

    /// `avi_read_idx1()` from avidec.c:1625-1709. The chunk offsets in idx1
    /// are relative to the `movi` fourcc; `data_offset` normalizes files whose
    /// first entry uses another origin (the `MMES` special case is not ported).
    fn load_idx1(&mut self, io: &mut BufferedIo, size: u32) -> Result<()> {
        let nb_entries = (size / 16) as usize;
        if nb_entries == 0 {
            return Err(Error::InvalidData);
        }

        // Locate the first packet to derive the index origin.
        let idx1_pos = io.tell()?;
        io.seek(self.movi_list.wrapping_add(4))?;
        let mut first_packet_pos = 0u64;
        if self.avi_sync(io, true).is_ok() {
            first_packet_pos = io.tell()?.wrapping_sub(8);
        }
        self.stream_index = -1;
        io.seek(idx1_pos)?;

        let mut any_key = false;
        let mut first_packet = true;
        let mut data_offset: i64 = 0;
        let mut last_pos: i64 = -1;
        let mut last_idx: i64 = -1;
        for _ in 0..nb_entries {
            let tag = io.read_u32le()?;
            let flags = io.read_u32le()?;
            let pos = i64::from(io.read_u32le()?);
            let len = io.read_u32le()?;

            let index = (tag & 0xff).wrapping_sub(u32::from(b'0')) * 10
                + (tag >> 8 & 0xff).wrapping_sub(u32::from(b'0'));
            let index = index as usize;
            if index >= self.streams_state.len() {
                continue;
            }
            // Skip 'xxpc' palette change entries in the index.
            if tag >> 16 & 0xff == u32::from(b'p') && tag >> 24 & 0xff == u32::from(b'c') {
                continue;
            }

            if first_packet && first_packet_pos != 0 {
                if self.movi_list.wrapping_add(4) as i64 != pos
                    || pos + 500 > first_packet_pos as i64
                {
                    data_offset = first_packet_pos as i64 - pos;
                }
                first_packet = false;
            }
            let pos = pos.wrapping_add(data_offset);

            let ast = &mut self.streams_state[index];
            // Even with a single stream, switch to non-interleaved so the
            // timestamps stay correct.
            if last_pos == pos {
                self.non_interleaved = true;
            }
            if last_idx != pos && len != 0 {
                let entry = IndexEntry {
                    pos: pos as u64,
                    timestamp: ast.cum_len,
                    size: len,
                    flags: if flags & AVIIF_INDEX != 0 {
                        AVINDEX_KEYFRAME
                    } else {
                        0
                    },
                };
                trace!(pos = entry.pos, size = entry.size, "AVI idx1 entry");
                add_index_entry(&mut ast.index, entry);
                last_idx = pos;
            }
            ast.cum_len += get_duration(ast, len as i32);
            last_pos = pos;
            any_key |= flags & AVIIF_INDEX != 0;
        }
        if !any_key {
            for ast in &mut self.streams_state {
                if let Some(first) = ast.index.first_mut() {
                    first.flags |= AVINDEX_KEYFRAME;
                }
            }
        }
        Ok(())
    }

    /// `avi_load_index()` from avidec.c:1814-1859.
    fn load_index(&mut self, io: &mut BufferedIo) -> Result<()> {
        let pos = io.tell()?;
        if self.movi_end == 0 || self.movi_end > self.fsize.saturating_add(8) {
            return Ok(());
        }
        if io.seek(self.movi_end).is_err() {
            let _ = io.seek(pos);
            return Ok(());
        }
        while let Ok(tag) = io.read_u32le() {
            let size = match io.read_u32le() {
                Ok(v) => v,
                Err(_) => break,
            };
            let next = io
                .tell()?
                .wrapping_add(u64::from(size))
                .wrapping_add(u64::from(size & 1));
            if tag == TAG_IDX1 {
                if self.load_idx1(io, size).is_ok() {
                    break;
                }
            } else if tag == TAG_LIST && size >= 4 {
                let _list_type = io.read_u32le()?;
            }
            if next > self.fsize.saturating_add(8) || io.seek(next).is_err() {
                break;
            }
        }
        let _ = io.seek(pos);
        Ok(())
    }

    /// `read_odml_index()` from avidec.c:175-295. Parses an OpenDML index
    /// chunk: either a master index (`indx`, `bIndexType == 0`, whose entries
    /// point at `ix##` leaf indexes) or a leaf index (`ix##`,
    /// `bIndexType == 1`, whose entries point at chunks in the `movi` lists).
    /// Index entries are per stream, so extended `movi` lists appear in each
    /// stream's index in file order.
    fn read_odml_index(&mut self, io: &mut BufferedIo, mut frame_num: i64) -> Result<()> {
        let longs_per_entry = io.read_u16le()?;
        let index_sub_type = io.read_u8()?;
        let index_type = io.read_u8()?;
        let entries_in_use = io.read_u32le()?;
        let chunk_id = io.read_u32le()?;
        let mut base = io.read_u64le()? as i64;
        let stream_id = ((chunk_id & 0xFF).wrapping_sub(u32::from(b'0')) * 10)
            + ((chunk_id >> 8 & 0xFF).wrapping_sub(u32::from(b'0')));

        trace!(
            longs_per_entry,
            index_type, entries_in_use, chunk_id, base, frame_num, "OpenDML index"
        );

        if stream_id as usize >= self.streams_state.len() {
            return Err(Error::InvalidData);
        }
        if index_sub_type != 0 || entries_in_use > i32::MAX as u32 {
            return Err(Error::InvalidData);
        }
        let _reserved = io.read_u32le()?;
        if index_type != 0 && longs_per_entry != 2 {
            return Err(Error::InvalidData);
        }
        if index_type > 1 {
            return Err(Error::InvalidData);
        }

        if self.fsize > 0 && base >= self.fsize as i64 {
            debug!(base, fsize = self.fsize, "ODML index invalid");
            if base >> 32 == (base & 0xFFFF_FFFF)
                && (base & 0xFFFF_FFFF) < self.fsize as i64
                && self.fsize <= 0xFFFF_FFFF
            {
                base &= 0xFFFF_FFFF;
            } else {
                return Err(Error::InvalidData);
            }
        }

        let mut last_pos: i64 = -1;
        for _ in 0..entries_in_use {
            self.odml_max_pos = self.odml_max_pos.max(io.tell()? as i64);
            // Reading the same bytes twice means the index is corrupt.
            if self.odml_read > self.odml_max_pos {
                return Err(Error::InvalidData);
            }
            if index_type == 1 {
                let pos = i64::from(io.read_u32le()?)
                    .wrapping_add(base)
                    .wrapping_sub(8);
                let len = io.read_u32le()? as i32;
                let key = len >= 0;
                let len = len & 0x7FFF_FFFF;
                self.odml_read += 8;
                trace!(pos, len, "OpenDML index entry");

                if last_pos == pos || pos == base.wrapping_sub(8) {
                    self.non_interleaved = true;
                }
                let ast = &mut self.streams_state[stream_id as usize];
                if last_pos != pos && len != 0 {
                    let entry = IndexEntry {
                        pos: pos as u64,
                        timestamp: ast.cum_len,
                        size: len as u32,
                        flags: if key { AVINDEX_KEYFRAME } else { 0 },
                    };
                    add_index_entry(&mut ast.index, entry);
                }
                ast.cum_len += get_duration(ast, len);
                last_pos = pos;
            } else {
                let offset = io.read_u64le()? as i64;
                let _size = io.read_u32le()?;
                let duration = io.read_u32le()?;
                self.odml_read += 16;

                if offset > i64::MAX - 8 {
                    return Err(Error::InvalidData);
                }
                let pos = io.tell()?;
                if self.odml_depth > MAX_ODML_DEPTH {
                    debug!("too deeply nested ODML indexes");
                    return Err(Error::InvalidData);
                }
                if offset < 0 {
                    return Err(Error::InvalidData);
                }
                io.seek((offset + 8) as u64)?;
                self.odml_depth += 1;
                let ret = self.read_odml_index(io, frame_num);
                self.odml_depth -= 1;
                frame_num = frame_num.wrapping_add(i64::from(duration));
                io.seek(pos)?;
                ret?;
            }
        }
        self.index_loaded = true;
        Ok(())
    }

    /// `clean_index()` from avidec.c:298-326: a stream with exactly one index
    /// entry is split into `max(sample_size, 1024)`-sized entries so
    /// non-interleaved reading can return packets smaller than the entry.
    fn clean_index(&mut self) {
        for ast in &mut self.streams_state {
            let n = ast.index.len();
            let mut max = ast.sample_size;
            if n != 1 || max == 0 {
                continue;
            }
            while max < 1024 {
                max += max;
            }
            let entry = ast.index[0].clone();
            let size = entry.size as i64;
            let mut j: i64 = 0;
            while j < size {
                let len = (i64::from(max)).min(size - j) as u32;
                add_index_entry(
                    &mut ast.index,
                    IndexEntry {
                        pos: entry.pos.wrapping_add(j as u64),
                        timestamp: entry.timestamp.wrapping_add(j),
                        size: len,
                        flags: AVINDEX_KEYFRAME,
                    },
                );
                j += i64::from(max);
            }
        }
    }

    /// `ni_prepare_read()` from avidec.c:1406-1467: in non-interleaved mode,
    /// pick the stream whose next packet has the smallest timestamp, seek to
    /// its index position and set up the partial-packet state.
    fn ni_prepare_read(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut best_ts = i64::MAX;
        let mut best_stream: Option<usize> = None;
        for (i, ast) in self.streams_state.iter().enumerate() {
            let mut ts = ast.frame_offset;
            if ast.index.is_empty() {
                continue;
            }
            let last_ts = ast.index[ast.index.len() - 1].timestamp;
            if ast.remaining == 0 && ts > last_ts {
                continue;
            }
            ts = rescale_q(
                ts,
                Rational::new(ast.scale as i32, ast.rate as i32),
                Rational::new(ast.sample_size.max(1), AV_TIME_BASE as i32),
            );
            trace!(
                ts,
                scale = ast.scale,
                rate = ast.rate,
                frame_offset = ast.frame_offset,
                "AVI ni candidate"
            );
            if ts < best_ts {
                best_ts = ts;
                best_stream = Some(i);
            }
        }
        let Some(best) = best_stream else {
            return Err(Error::Eof);
        };

        let ast = &mut self.streams_state[best];
        let best_ts = ast.frame_offset;
        let idx = if ast.remaining != 0 {
            index_search_timestamp(&ast.index, best_ts, true)
        } else {
            let idx = index_search_timestamp(&ast.index, best_ts, false);
            if idx >= 0 {
                ast.frame_offset = ast.index[idx as usize].timestamp;
            }
            idx
        };
        if idx < 0 {
            return Err(Error::Eof);
        }
        let entry = ast.index[idx as usize].clone();
        let pos = entry
            .pos
            .wrapping_add(u64::from(ast.packet_size.wrapping_sub(ast.remaining)));
        io.seek(pos.wrapping_add(8))?;
        self.stream_index = best as i32;
        if ast.remaining == 0 {
            ast.packet_size = entry.size;
            ast.remaining = entry.size;
        }
        Ok(())
    }

    /// `avi_sync()` from avidec.c:1252-1404. Scans for the next `##dc` /
    /// `##wb` chunk in the `movi` list and records its payload size.
    fn avi_sync(&mut self, io: &mut BufferedIo, exit_early: bool) -> Result<()> {
        let mut d = [0xffu32; 8];
        let mut i = io.tell()?;
        let sync = i;
        loop {
            for j in 0..7 {
                d[j] = d[j + 1];
            }
            d[7] = match io.read_u8() {
                Ok(v) => u32::from(v),
                Err(Error::Eof) => return Err(Error::Eof),
                Err(e) => return Err(e),
            };
            let size = d[4] | (d[5] << 8) | (d[6] << 16) | (d[7] << 24);
            let tag = u32::from_le_bytes([d[0] as u8, d[1] as u8, d[2] as u8, d[3] as u8]);

            if i.wrapping_add(u64::from(size)) > self.fsize || d[0] > 127 {
                i = i.wrapping_add(1);
                continue;
            }

            // parse ix##, JUNK, idx1 and ndx chunks
            if (d[0] == u32::from(b'i') && d[1] == u32::from(b'x'))
                || tag == TAG_JUNK
                || tag == TAG_IDX1
                || tag == TAG_NDX
            {
                io.skip(u64::from(size))?;
                i = io.tell()?;
                continue;
            }
            // parse stray LIST
            if tag == TAG_LIST {
                io.skip(4)?;
                i = io.tell()?;
                continue;
            }

            // A one-byte alignment heuristic from FFmpeg.
            if (i.wrapping_sub(self.last_pkt_pos) & 1) == 0
                && get_stream_idx(&[d[1] as u8, d[2] as u8]) < self.streams_state.len()
            {
                i = i.wrapping_add(1);
                continue;
            }

            let n = get_stream_idx(&[d[0] as u8, d[1] as u8]);
            // detect ##ix chunk and skip
            if d[2] == u32::from(b'i') && d[3] == u32::from(b'x') && n < self.streams_state.len() {
                io.skip(u64::from(size))?;
                i = io.tell()?;
                continue;
            }
            // ##wc chunks carry a chunk counter and are skipped by FFmpeg.
            if d[2] == u32::from(b'w') && d[3] == u32::from(b'c') && n < self.streams_state.len() {
                io.skip(16 * 3 + 8)?;
                i = io.tell()?;
                continue;
            }

            if n < self.streams_state.len() {
                let ast = &mut self.streams_state[n];
                if d[2] == u32::from(b'p') && d[3] == u32::from(b'c') && size <= 4 * 256 + 4 {
                    // Palette change chunk.
                    let first = io.read_u8()?;
                    let last = first.wrapping_add(io.read_u8()?).wrapping_sub(1);
                    let _flags = io.read_u16le()?;
                    let mut k = first;
                    loop {
                        let _bgr = io.read_u32be()?;
                        if k == last {
                            break;
                        }
                        k = k.wrapping_add(1);
                    }
                    i = io.tell()?;
                    continue;
                }
                let matches_prefix = d[2] * 256 + d[3] == ast.prefix;
                if ((ast.prefix_count < 5 || sync + 9 > i) && d[2] < 128 && d[3] < 128)
                    || matches_prefix
                {
                    if exit_early {
                        return Ok(());
                    }
                    if matches_prefix {
                        ast.prefix_count += 1;
                    } else {
                        ast.prefix = d[2] * 256 + d[3];
                        ast.prefix_count = 0;
                    }
                    // avi_sync(): discard zero-sized chunks but still advance
                    // the frame counter (FFmpeg's AVDISCARD_DEFAULT path).
                    if size == 0 {
                        ast.frame_offset = ast.frame_offset.wrapping_add(get_duration(ast, 0));
                        i = io.tell()?;
                        continue;
                    }
                    self.stream_index = n as i32;
                    ast.packet_size = size.wrapping_add(8);
                    ast.remaining = size;
                    if size != 0 {
                        let pos = io.tell()?.wrapping_sub(8);
                        if ast.index.last().is_none_or(|e| e.pos < pos) {
                            add_index_entry(
                                &mut ast.index,
                                IndexEntry {
                                    pos,
                                    timestamp: ast.frame_offset,
                                    size,
                                    flags: AVINDEX_KEYFRAME,
                                },
                            );
                        }
                    }
                    return Ok(());
                }
            }

            i = i.wrapping_add(1);
        }
    }

    /// Whether chunks of stream `n` are regrouped before being returned.
    ///
    /// MPEG audio is regrouped on frame boundaries (FFmpeg does this in the
    /// MPEG audio parser), and other audio streams on `dwSampleSize` blocks
    /// when it is large enough to be a real block size. In non-interleaved
    /// mode the reader jumps around the file, so buffering across chunks is
    /// disabled there.
    fn groups_audio(&self, n: usize) -> bool {
        if self.non_interleaved {
            return false;
        }
        let ast = &self.streams_state[n];
        ast.codec_type == MediaType::Audio
            && (is_mpeg_audio(ast.codec_id)
                || (32..=MAX_GROUPED_AUDIO as i32).contains(&ast.sample_size))
    }

    /// Length of the next grouped audio packet available for stream `n`, or
    /// `None` when more chunks are needed.
    fn extract_audio_group(&mut self, n: usize) -> Option<usize> {
        let mpeg_audio = is_mpeg_audio(self.streams_state[n].codec_id);
        let p = &mut self.audio_pending[n];
        if !mpeg_audio {
            let target = self.streams_state[n].sample_size as usize;
            return (p.data.len() >= target).then_some(target);
        }
        // Same state machine as FFmpeg's MPEG audio parser
        // (mpegaudio_parser.c): scan for a valid frame header, then consume
        // the frame. Everything up to the end of the frame, including any
        // garbage before the header, becomes one packet (ff_combine_frame).
        let mut i = p.scan;
        while i < p.data.len() {
            let b = p.data[i];
            i += 1;
            if p.frame_left > 0 {
                p.frame_left -= 1;
                if p.frame_left == 0 {
                    p.scan = 0;
                    p.state = 0;
                    return Some(i);
                }
                continue;
            }
            p.state = (p.state << 8) | u32::from(b);
            if let Some(h) = mpa::decode_header(p.state)
                && h.frame_size >= 4
            {
                p.frame_left = h.frame_size - 4;
                if p.frame_left == 0 {
                    p.scan = 0;
                    p.state = 0;
                    return Some(i);
                }
            }
        }
        p.scan = i;
        None
    }

    /// Buffer one audio chunk and queue every group it completes.
    fn queue_audio(&mut self, n: usize, data: &[u8], pos: u64) {
        if self.audio_pending[n].data.is_empty() {
            self.audio_pending[n].start_pos = pos;
        }
        self.audio_pending[n].data.extend_from_slice(data);
        while let Some(len) = self.extract_audio_group(n) {
            self.emit_audio(n, len);
        }
        // Unparseable audio is not buffered without bound: emit it as one
        // packet instead.
        if self.audio_pending[n].data.len() > MAX_GROUPED_AUDIO {
            let len = self.audio_pending[n].data.len();
            self.emit_audio(n, len);
        }
    }

    /// Turn the first `len` buffered audio bytes of stream `n` into a packet.
    fn emit_audio(&mut self, n: usize, len: usize) {
        let payload: Vec<u8> = self.audio_pending[n].data.drain(..len).collect();
        let pos = self.audio_pending[n].start_pos;
        self.audio_pending[n].start_pos = pos.wrapping_add(len as u64);
        if self.audio_pending[n].data.is_empty() {
            // A partial scan does not survive an emptied buffer (the cap and
            // EOF flushes drain bytes the scanner has not framed).
            let p = &mut self.audio_pending[n];
            p.scan = 0;
            p.state = 0;
            p.frame_left = 0;
        }

        let ast = &mut self.streams_state[n];
        let dts = if ast.sample_size != 0 {
            ast.frame_offset / i64::from(ast.sample_size)
        } else {
            ast.frame_offset
        };
        let duration = get_duration(ast, len as i32);
        ast.frame_offset = ast.frame_offset.wrapping_add(duration);

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&payload);
        pkt.pts = dts;
        pkt.dts = dts;
        pkt.duration = duration;
        pkt.stream_index = n;
        pkt.pos = pos as i64;
        pkt.flags |= PacketFlags::KEY;
        trace!(stream = n, dts, size = len, "AVI grouped audio packet");
        self.note_dts(n, dts);
        self.grouped_packets.push_back(pkt);
    }

    /// Flush every partially buffered audio stream into the packet queue.
    fn flush_audio_streams(&mut self) {
        for n in 0..self.audio_pending.len() {
            if !self.audio_pending[n].data.is_empty() {
                let len = self.audio_pending[n].data.len();
                self.emit_audio(n, len);
            }
        }
    }

    /// End of input: return any buffered audio packet, then EOF.
    fn eof_or_flush(&mut self) -> Result<Packet> {
        self.flush_audio_streams();
        self.grouped_packets.pop_front().ok_or(Error::Eof)
    }

    /// avi_read_packet(): switch to non-interleaved mode when the packet DTS
    /// moves backwards by more than two seconds.
    fn note_dts(&mut self, n: usize, dts: i64) {
        let ast = &self.streams_state[n];
        if self.non_interleaved || ast.index.len() <= 1 || !self.index_loaded {
            return;
        }
        let dts = rescale_q(
            dts,
            Rational::new(ast.scale as i32, ast.rate as i32),
            Rational::new(1, AV_TIME_BASE as i32),
        );
        if self.dts_max < dts {
            self.dts_max = dts;
        } else if (self.dts_max.wrapping_sub(dts)) as u64 > 2 * AV_TIME_BASE as u64 {
            self.non_interleaved = true;
            debug!("Switching to NI mode, due to poor interleaving");
        }
    }
}

/// MPEG audio streams whose chunks are regrouped on frame boundaries.
fn is_mpeg_audio(codec_id: CodecId) -> bool {
    matches!(codec_id, CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3)
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for AviDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        self.stream_index = -1;

        // get_riff(): check the RIFF header.
        let riff_tag = io.read_u32le()?;
        let riff_size = io.read_u32le()?;
        let mut header = [0u8; 4];
        io.read_exact(&mut header)?;
        if (riff_tag != TAG_RIFF && riff_tag != TAG_ON2) || !AVI_HEADERS.contains(&header) {
            return Err(Error::InvalidData);
        }
        // header[7] == 0x19 means "generated by a totally broken muxer".
        self.riff_end = 8u64.wrapping_add(u64::from(riff_size));
        self.fsize = io.size().unwrap_or(self.riff_end);
        if self.fsize == 0 || self.fsize < self.riff_end {
            self.fsize = self.riff_end;
        }

        let mut streams: Vec<Stream> = Vec::new();
        let mut metadata = Metadata::new();
        let mut codec_type = MediaType::Data;
        let mut stream_index: i32 = -1;
        let mut avih_width = 0u32;
        let mut avih_height = 0u32;
        let mut amv_file_format = false;

        loop {
            let (tag, size) = read_chunk_header(io)?;
            trace!(tag = ?tag_bytes(tag), size, "AVI header tag");

            match tag {
                TAG_LIST => {
                    let tag1 = io.read_u32le()?;
                    if tag1 == TAG_MOVI {
                        self.movi_list = io.tell()?.saturating_sub(4);
                        self.movi_end = if size != 0 {
                            self.movi_list
                                .wrapping_add(u64::from(size))
                                .wrapping_add(u64::from(size & 1))
                        } else {
                            self.fsize
                        };
                        debug!(
                            movi_list = self.movi_list,
                            movi_end = self.movi_end,
                            "AVI movi list"
                        );
                        break;
                    } else if tag1 == TAG_INFO {
                        if size < 4 {
                            return Err(Error::InvalidData);
                        }
                        read_riff_info(io, u64::from(size - 4), &mut metadata)?;
                    }
                    // Otherwise the list contents are parsed as top-level
                    // chunks (FFmpeg does not skip unknown lists here).
                }
                TAG_AVIH | TAG_AMVH => {
                    amv_file_format |= tag == TAG_AMVH;
                    self.parse_avih(io, size, &mut avih_width, &mut avih_height)?;
                }
                TAG_STRH => {
                    if let Some((state, stream)) = self.parse_strh(
                        io,
                        size,
                        &mut stream_index,
                        &mut codec_type,
                        amv_file_format,
                    )? {
                        self.streams_state.push(state);
                        streams.push(stream);
                    }
                }
                TAG_STRF => {
                    if size == 0
                        && (codec_type == MediaType::Audio || codec_type == MediaType::Video)
                    {
                        break;
                    }
                    let idx = stream_index;
                    if idx < 0 || idx as usize >= self.streams_state.len() {
                        skip_chunk(io, size)?;
                    } else {
                        self.parse_strf(
                            io,
                            size,
                            idx as usize,
                            amv_file_format,
                            avih_width,
                            avih_height,
                            &mut streams[idx as usize],
                        )?;
                    }
                }
                TAG_STRD => {
                    let idx = stream_index;
                    if idx < 0 || idx as usize >= self.streams_state.len() {
                        skip_chunk(io, size)?;
                    } else {
                        let st = &mut streams[idx as usize];
                        if !st.codec_params.extradata.is_empty()
                            || st.codec_params.codec_tag == u32::from_le_bytes(*b"H264")
                        {
                            skip_chunk(io, size)?;
                        } else if size < 1 << 30 {
                            st.codec_params.extradata = get_extradata(io, size as usize)?;
                            if size & 1 != 0 {
                                io.skip(1)?;
                            }
                        } else {
                            skip_chunk(io, size)?;
                        }
                    }
                }
                TAG_VPRP => {
                    // Video properties header (avidec.c:1005-1032): the sample
                    // aspect ratio is the active aspect divided by the active
                    // frame size. The remaining fields (display size, field
                    // layout) are not exposed by FFmpeg's demuxer either.
                    let idx = stream_index;
                    if idx >= 0 && (idx as usize) < streams.len() && size > 9 * 4 {
                        let st = &mut streams[idx as usize];
                        io.read_u32le()?; // video format
                        io.read_u32le()?; // video standard
                        io.read_u32le()?; // frame rate
                        io.read_u32le()?; // frame width
                        io.read_u32le()?; // frame height
                        let aspect_den = i64::from(io.read_u16le()?);
                        let aspect_num = i64::from(io.read_u16le()?);
                        let active_num = i64::from(io.read_u32le()?);
                        let active_den = i64::from(io.read_u32le()?);
                        io.read_u32le()?; // fields per frame
                        if aspect_num != 0 && aspect_den != 0 && active_num != 0 && active_den != 0
                        {
                            let aspect = Rational::new(aspect_num as i32, aspect_den as i32);
                            let active = Rational::new(active_num as i32, active_den as i32);
                            st.sample_aspect_ratio = aspect / active;
                            trace!(
                                aspect = ?aspect,
                                active = ?active,
                                "vprp sample aspect ratio"
                            );
                        }
                        // FFmpeg skips the remainder without RIFF padding.
                        io.skip(u64::from(size) - 9 * 4)?;
                    } else {
                        io.skip(u64::from(size))?;
                    }
                }
                TAG_IDX1 | TAG_NDX | TAG_JUNK => {
                    skip_chunk(io, size)?;
                }
                TAG_DMLH => {
                    // OpenDML extended header: marks the file as multi-RIFF.
                    self.is_odml = true;
                    skip_chunk(io, size)?;
                }
                TAG_INDX => {
                    // OpenDML master index; entries point at the `ix##` leaf
                    // indexes inside the movi lists.
                    let pos = io.tell()?;
                    if let Err(e) = self.read_odml_index(io, 0) {
                        debug!("ignoring invalid OpenDML index: {e}");
                    }
                    io.seek(pos + u64::from(size))?;
                }
                TAG_IDIT => {
                    // IDIT holds an AVI creation-time string (e.g.
                    // "Mon Mar 10 15:04:43 2003"). Keep it verbatim.
                    let date_size = size.min(63);
                    let mut date = io.read_bytes(date_size.wrapping_add(date_size & 1) as usize)?;
                    if let Some(end) = date.iter().position(|b| *b == 0) {
                        date.truncate(end);
                    }
                    let value = String::from_utf8_lossy(&date).into_owned();
                    if let Some(last) = streams.last_mut() {
                        last.metadata.set("creation_time", value);
                    } else {
                        metadata.set("creation_time", value);
                    }
                    if size > date_size {
                        skip_chunk(io, size - date_size)?;
                    }
                }
                tag if METADATA_TAGS.contains(&tag) => {
                    if let Some(last) = streams.last_mut() {
                        read_avi_tag(io, tag, size, Some(&mut last.metadata))?;
                    } else {
                        read_avi_tag(io, tag, size, Some(&mut metadata))?;
                    }
                }
                _ if size > 1_000_000 => {
                    // "Something went wrong during header parsing, I will
                    // ignore it and try to continue anyway."
                    debug!(tag = ?tag_bytes(tag), size, "oversized AVI header tag, stopping");
                    self.movi_list = io.tell()?.saturating_sub(4);
                    self.movi_end = self.fsize;
                    break;
                }
                _ => {
                    skip_chunk(io, size)?;
                }
            }
        }

        if stream_index != streams.len() as i32 - 1 || streams.is_empty() {
            return Err(Error::InvalidData);
        }

        // avi_load_index(): the idx1 index sits at the end of the movi list.
        // Skipped when the OpenDML master index already provided one.
        if !self.index_loaded {
            self.load_index(io)?;
        }
        self.index_loaded = true;

        for (i, st) in streams.iter_mut().enumerate() {
            st.nb_frames = self.streams_state[i].nb_frames;
        }
        self.audio_pending = (0..streams.len())
            .map(|_| AudioPending::default())
            .collect();

        debug!(
            is_odml = self.is_odml,
            non_interleaved = self.non_interleaved,
            "AVI header parsed"
        );
        if self.non_interleaved {
            debug!("non-interleaved AVI");
            self.clean_index();
        }

        // avidec.c:1116: expose the on-disk RIFF fourccs under the generic
        // metadata names, first through avi_metadata_conv, then through
        // ff_riff_info_conv. The order matters: e.g. `ISFT` first becomes
        // `software` and is no longer matched by the second table.
        metadata_conv(&mut metadata, &AVI_METADATA_CONV);
        metadata_conv(&mut metadata, &RIFF_INFO_CONV);
        for stream in &mut streams {
            metadata_conv(&mut stream.metadata, &AVI_METADATA_CONV);
            metadata_conv(&mut stream.metadata, &RIFF_INFO_CONV);
        }

        self.header_read = true;
        Ok(DemuxerHeader {
            streams,
            metadata,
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
        loop {
            // Grouped audio packets come before any new chunk.
            if let Some(pkt) = self.grouped_packets.pop_front() {
                return Ok(pkt);
            }
            if self.non_interleaved {
                // Buffering across chunks is disabled in NI mode; emit what
                // was buffered before the switch.
                self.flush_audio_streams();
                if let Some(pkt) = self.grouped_packets.pop_front() {
                    return Ok(pkt);
                }
                self.ni_prepare_read(io)?;
            }
            if self.stream_index < 0 {
                match self.avi_sync(io, false) {
                    Ok(()) => {}
                    Err(Error::Eof) => return self.eof_or_flush(),
                    Err(e) => return Err(e),
                }
            }

            let n = self.stream_index as usize;
            if n >= self.streams_state.len() {
                return Err(Error::InvalidData);
            }

            // avi_read_packet(): size selection for audio vs video streams.
            let mut size = {
                let ast = &self.streams_state[n];
                if ast.sample_size <= 1 {
                    i32::MAX
                } else if ast.sample_size < 32 {
                    1024 * ast.sample_size
                } else {
                    ast.sample_size
                }
            };
            // Regrouped streams read whole chunks; the grouping decides the
            // packet boundaries.
            if self.groups_audio(n) {
                size = self.streams_state[n].remaining as i32;
            }
            if size < 0 || (size as u64) > u64::from(self.streams_state[n].remaining) {
                size = self.streams_state[n].remaining as i32;
            }

            let pos = io.tell()?;
            self.last_pkt_pos = pos;
            let data = if size == 0 {
                Vec::new()
            } else {
                match io.read_up_to(size as usize) {
                    Ok(data) => data,
                    Err(Error::Eof) => return self.eof_or_flush(),
                    Err(e) => return Err(e),
                }
            };
            if data.is_empty() && size > 0 {
                return self.eof_or_flush();
            }

            if self.groups_audio(n) {
                self.queue_audio(n, &data, pos);
                let ast = &mut self.streams_state[n];
                ast.remaining = ast.remaining.wrapping_sub(data.len() as u32);
                if ast.remaining == 0 {
                    self.stream_index = -1;
                    ast.packet_size = 0;
                }
                continue;
            }

            let (pkt, dts, remaining) = {
                let ast = &mut self.streams_state[n];
                let mut dts = ast.frame_offset;
                if ast.sample_size != 0 {
                    dts /= i64::from(ast.sample_size);
                }

                // Keyframe detection: video streams with an index use the
                // index flags; AVI has no keyframe flag for all other packets.
                let mut is_key = true;
                if ast.codec_type == MediaType::Video {
                    let idx = index_search_timestamp(&ast.index, ast.frame_offset, false);
                    if idx >= 0 {
                        let e = &ast.index[idx as usize];
                        if e.timestamp == ast.frame_offset {
                            is_key = e.flags & AVINDEX_KEYFRAME != 0;
                        }
                    }
                }

                let duration = get_duration(ast, data.len() as i32);
                let mut pkt = Packet::new();
                pkt.data = Buffer::from_slice(&data);
                pkt.pts = dts;
                pkt.dts = dts;
                pkt.duration = duration;
                pkt.stream_index = n;
                pkt.pos = pos as i64;
                if is_key {
                    pkt.flags |= PacketFlags::KEY;
                }

                ast.frame_offset = ast.frame_offset.wrapping_add(duration);
                ast.remaining = ast.remaining.wrapping_sub(data.len() as u32);
                if ast.remaining == 0 {
                    self.stream_index = -1;
                    ast.packet_size = 0;
                }
                (pkt, dts, ast.remaining)
            };

            self.note_dts(n, dts);
            trace!(stream = n, dts, size = data.len(), remaining, "AVI packet");
            return Ok(pkt);
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        // Load the index if it has not been loaded yet
        if !self.index_loaded {
            self.load_index(io)?;
        }

        // Bounds check
        if stream_index >= self.streams_state.len() {
            return Err(Error::InvalidData);
        }

        let ast = &mut self.streams_state[stream_index];

        // Scale timestamp by sample size, matching FFmpeg's avi_read_seek
        let adjusted_ts = timestamp * i64::max(1, ast.sample_size as i64);

        // Binary search for the index entry with the given timestamp
        let idx =
            index_search_timestamp(&ast.index, adjusted_ts, flags.contains(SeekFlags::BACKWARD));
        if idx < 0 {
            return Err(Error::InvalidData);
        }

        let entry = ast.index[idx as usize].clone();

        // Seek to the chunk position (entry.pos is the offset of the chunk data)
        io.seek(entry.pos)?;

        // Update stream state as in FFmpeg's ni_prepare_read / avi_read_seek
        ast.packet_size = entry.size;
        ast.remaining = entry.size;
        self.stream_index = stream_index as i32;
        ast.frame_offset = entry.timestamp;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DemuxerFactory + registration
// ---------------------------------------------------------------------------

struct AviDemuxerFactory;

impl DemuxerFactory for AviDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "avi",
            long_name: "AVI (Audio Video Interleaved)",
            extensions: "avi",
            mime_types: "video/x-msvideo",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() < 12 {
            return 0;
        }
        let first = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if first != TAG_RIFF && first != TAG_ON2 {
            return 0;
        }
        let form = [buf[8], buf[9], buf[10], buf[11]];
        if AVI_HEADERS.contains(&form) {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AviDemuxer::new()))
    }
}

inventory::submit!(&AviDemuxerFactory as &dyn DemuxerFactory);
