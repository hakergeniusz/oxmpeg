#![forbid(unsafe_code)]
// AVI muxer for oxmpeg, translated from FFmpeg's libavformat/avienc.c.
//
// Single-RIFF layout (the `riff_id == 1` path in FFmpeg):
//
//   'RIFF' <size> 'AVI '
//     LIST 'hdrl'
//       'avih' <main AVI header>
//       LIST 'strl' (one per stream)
//         'strh' <stream header>
//         'strf' <stream format: BITMAPINFOHEADER or WAVEFORMATEX>
//         'JUNK' -> OpenDML master index placeholder
//       'JUNK' -> 'odml' 'dmlh' placeholder
//     LIST 'INFO' <metadata>            (optional)
//     'JUNK' <padding>                  (1016 bytes by default)
//     'JUNK' <alignment>                (optional, `movi_alignment`)
//     LIST 'movi'
//       '##dc' <compressed video> / '##wb' <audio>
//     'JUNK' <alignment>                (optional, `movi_alignment`)
//     'idx1' <index>
//
// `movi_alignment` pads the movi LIST and the idx1 index to a byte boundary
// (2048 for DVD/optical authoring). It defaults to 0, which is FFmpeg's
// behavior: plain FFmpeg writes no alignment JUNK.
//
// The hdrl/movi/idx1 list sizes and the avih/strh frame counters are patched
// through the seekable BufferedIo, exactly like FFmpeg's `ff_end_tag()` and
// `avi_write_counters()`. Once the output exceeds AVI_MAX_RIFF_SIZE the file is
// continued as an OpenDML AVI: the movi list is closed and a new `AVIX` RIFF is
// started, with the OpenDML master index (`indx`/`ix##`) written as in
// FFmpeg's `avi_write_ix()`. Unlike FFmpeg's streaming path, which leaves the
// sizes unpatched, a non-seekable output is rejected.

mod riff;

#[cfg(test)]
mod tests;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::trace;

// ---------------------------------------------------------------------------
// Constants from libavformat/avi.h and avienc.c
// ---------------------------------------------------------------------------

/// `AVI_MAX_RIFF_SIZE`: the AVI 1.0 RIFF size limit.
const AVI_MAX_RIFF_SIZE: u64 = 0x4000_0000;
/// `AVI_MAX_STREAM_COUNT`.
const AVI_MAX_STREAM_COUNT: usize = 100;

const AVI_MASTER_INDEX_PREFIX_SIZE: u64 = 8 + 2 + 1 + 1 + 4 + 8 + 4 + 4;
const AVI_MASTER_INDEX_ENTRY_SIZE: u64 = 16;
const AVI_MASTER_INDEX_SIZE_DEFAULT: u64 = 256;

/// `AVIF_HASINDEX`: index at end of file.
const AVIF_HASINDEX: u32 = 0x0000_0010;
/// `AVIF_ISINTERLEAVED`.
const AVIF_ISINTERLEAVED: u32 = 0x0000_0100;
/// `AVIF_TRUSTCKTYPE`: use CKType to find key frames.
const AVIF_TRUSTCKTYPE: u32 = 0x0000_0800;
/// `AVIIF_INDEX`-style keyframe flag written into idx1 entries.
const AVIIF_KEYFRAME: u32 = 0x0000_0010;
/// `AV_TIME_BASE`.
const AV_TIME_BASE: i32 = 1_000_000;

/// RIFF INFO tags written by `ff_riff_write_info()`, in order (riffenc.c:338).
const RIFF_TAGS: [&str; 36] = [
    "IARL", "IART", "IAS1", "IAS2", "IAS3", "IAS4", "IAS5", "IAS6", "IAS7", "IAS8", "IAS9", "ICMS",
    "ICMT", "ICOP", "ICRD", "ICRP", "IDIM", "IDPI", "IENG", "IGNR", "IKEY", "ILGT", "ILNG", "IMED",
    "INAM", "IPLT", "IPRD", "IPRT", "ITRK", "ISBJ", "ISFT", "ISHP", "ISMP", "ISRC", "ISRF", "ITCH",
];

/// `ff_riff_info_conv`: standard metadata key for each RIFF INFO tag.
const RIFF_INFO_CONV: [(&str, &str); 10] = [
    ("IART", "artist"),
    ("ICMT", "comment"),
    ("ICOP", "copyright"),
    ("ICRD", "date"),
    ("IGNR", "genre"),
    ("ILNG", "language"),
    ("INAM", "title"),
    ("IPRD", "product"),
    ("ISFT", "encoder"),
    ("ITCH", "encoded_by"),
];

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// One entry of the idx1 index (`AVIIentry`).
#[derive(Debug, Clone)]
struct IndexEntry {
    tag: [u8; 4],
    flags: u32,
    /// Chunk offset relative to the 'movi' fourcc.
    pos: u32,
    len: u32,
}

/// Per-stream muxer state (`AVIStream` plus its `AVIIndex`).
#[derive(Debug)]
struct AviStreamState {
    /// File offset of the strh `dwLength` field.
    frames_hdr_strm: u64,
    packet_count: u32,
    audio_strm_length: u64,
    /// Index entries of the current RIFF.
    entries: Vec<IndexEntry>,
    max_size: u32,
    last_dts: i64,
    block_align: u32,
    codec_type: MediaType,
    codec_id: CodecId,
    /// File offset of the OpenDML master index (`indx` or its JUNK placeholder).
    indx_start: u64,
    /// `audio_strm_length` at the start of the current RIFF.
    audio_strm_offset: u64,
    /// First RIFF id covered by the current master index.
    master_odml_riff_id_base: i32,
}

impl AviStreamState {
    fn new(stream: &Stream) -> Self {
        Self {
            frames_hdr_strm: 0,
            packet_count: 0,
            audio_strm_length: 0,
            entries: Vec::new(),
            max_size: 0,
            last_dts: 0,
            block_align: stream.codec_params.block_align,
            codec_type: stream.codec_params.media_type,
            codec_id: stream.codec_params.codec_id,
            indx_start: 0,
            audio_strm_offset: 0,
            master_odml_riff_id_base: 0,
        }
    }
}

/// AVI muxer state (`AVIContext` plus the stream list).
struct AviMuxer {
    streams: Vec<AviStreamState>,
    riff_start: u64,
    movi_list: u64,
    odml_list: u64,
    frames_hdr_all: u64,
    /// `AVIContext.riff_id`: 1 for the first RIFF, then one per AVIX RIFF.
    riff_id: i32,
    master_index_max_size: u64,
    /// `AVI_MAX_RIFF_SIZE` in production; tests lower it to force OpenDML.
    max_riff_size: u64,
    metadata: Vec<(String, String)>,
    options: Vec<(String, String)>,
    reserve_index_space: u32,
    write_channel_mask: bool,
    flipped_raw_rgb: bool,
    /// Byte boundary for the movi LIST and idx1 padding (0 disables it).
    movi_alignment: u32,
    io_seekable: bool,
    header_written: bool,
}

impl AviMuxer {
    fn new() -> Self {
        Self {
            streams: Vec::new(),
            riff_start: 0,
            movi_list: 0,
            odml_list: 0,
            frames_hdr_all: 0,
            riff_id: 0,
            master_index_max_size: AVI_MASTER_INDEX_SIZE_DEFAULT,
            max_riff_size: AVI_MAX_RIFF_SIZE,
            metadata: Vec::new(),
            options: Vec::new(),
            reserve_index_space: 0,
            // FFmpeg's defaults: write_channel_mask = 1, flipped_raw_rgb = 0.
            write_channel_mask: true,
            flipped_raw_rgb: false,
            movi_alignment: 0,
            io_seekable: false,
            header_written: false,
        }
    }

    /// Look up a container metadata value for a RIFF INFO tag, applying
    /// FFmpeg's `ff_metadata_conv()` standard-key mapping.
    fn metadata_value(&self, tag: &str) -> Option<&str> {
        if let Some((_, value)) = self.metadata.iter().find(|(key, _)| key == tag) {
            return Some(value);
        }
        let standard = RIFF_INFO_CONV
            .iter()
            .find(|(riff_tag, _)| *riff_tag == tag)?
            .1;
        self.metadata
            .iter()
            .find(|(key, _)| key == standard)
            .map(|(_, value)| value.as_str())
    }

    /// `ff_riff_write_info()`: a `LIST INFO` chunk with the known tags, or
    /// nothing when no tag matches.
    fn write_riff_info(&self, io: &mut BufferedIo) -> Result<()> {
        let entries: Vec<(&str, &str)> = RIFF_TAGS
            .iter()
            .filter_map(|tag| self.metadata_value(tag).map(|value| (*tag, value)))
            .collect();
        if entries.is_empty() {
            return Ok(());
        }
        let list = start_tag(io, b"LIST")?;
        io.write_bytes(b"INFO")?;
        for (tag, value) in entries {
            write_riff_info_tag(io, tag.as_bytes(), value)?;
        }
        end_tag(io, list)
    }

    /// `avi_start_new_riff()`: open a new RIFF (`AVI ` for the header, `AVIX`
    /// once the file outgrows the AVI 1.0 offset range) with a list inside.
    /// Returns the position of the list payload (after `LIST` + size).
    fn start_new_riff(
        &mut self,
        io: &mut BufferedIo,
        riff_tag: &[u8; 4],
        list_tag: &[u8; 4],
    ) -> Result<u64> {
        self.riff_id += 1;
        for st in &mut self.streams {
            st.audio_strm_offset = st.audio_strm_length;
            // indexes.entry = 0: the per-RIFF index starts over.
            st.entries.clear();
        }
        self.riff_start = start_tag(io, b"RIFF")?;
        io.write_bytes(riff_tag)?;
        let list = start_tag(io, b"LIST")?;
        io.write_bytes(list_tag)?;
        Ok(list)
    }

    /// `write_odml_master()`: reserve space for the OpenDML master index. The
    /// chunk is a JUNK placeholder until entries are written into it.
    /// Returns the position of its payload (`indx_start`).
    fn write_odml_master(&self, io: &mut BufferedIo, stream_index: usize) -> Result<u64> {
        let start = start_tag(io, b"JUNK")?;
        io.write_u16le(4)?; // wLongsPerEntry
        io.write_u8(0)?; // bIndexSubType (0 == frame index)
        io.write_u8(0)?; // bIndexType (0 == AVI_INDEX_OF_INDEXES)
        io.write_u32le(0)?; // nEntriesInUse, filled out later
        io.write_bytes(&riff::stream2fourcc(
            stream_index,
            self.streams[stream_index].codec_type,
        ))?; // dwChunkId
        // dwReserved[3] + 16 bytes per master index entry.
        let zeros = vec![0u8; (3 * 4) as usize + 16 * self.master_index_max_size as usize];
        io.write_bytes(&zeros)?;
        end_tag(io, start)?;
        Ok(start)
    }

    /// `update_odml_entry()`: fill one entry of the OpenDML master index with
    /// the position and size of a leaf index chunk.
    fn update_odml_entry(
        &self,
        io: &mut BufferedIo,
        stream_index: usize,
        ix: u64,
        size: u32,
    ) -> Result<()> {
        let pos = io.tell()?;
        let st = &self.streams[stream_index];
        let n = self.riff_id - st.master_odml_riff_id_base;

        io.seek(st.indx_start.checked_sub(8).ok_or(Error::InvalidData)?)?;
        io.write_bytes(b"indx")?; // enabling this entry
        io.seek(st.indx_start.saturating_add(4))?;
        io.write_u32le(n as u32)?; // nEntriesInUse
        io.seek(st.indx_start.saturating_add(8 + 16 * n as u64))?;
        io.write_u64le(ix)?; // qwOffset
        io.write_u32le(size)?; // dwSize
        if st.codec_type == MediaType::Audio && st.block_align > 0 {
            // dwDuration is the sample count for audio.
            let audio_segm_size = st.audio_strm_length - st.audio_strm_offset;
            io.write_u32le((audio_segm_size / u64::from(st.block_align)) as u32)?;
        } else {
            io.write_u32le(st.entries.len() as u32)?; // dwDuration (packet count)
        }

        io.seek(pos)?;
        Ok(())
    }

    /// `avi_write_ix()`: write the OpenDML leaf indexes (`ix##`) and point the
    /// master index entries at them.
    fn write_ix(&mut self, io: &mut BufferedIo) -> Result<()> {
        for i in 0..self.streams.len() {
            let master_full = {
                let st = &self.streams[i];
                self.riff_id - st.master_odml_riff_id_base == self.master_index_max_size as i32
            };
            if master_full {
                let pos = io.tell()?;
                let size = (AVI_MASTER_INDEX_PREFIX_SIZE
                    + AVI_MASTER_INDEX_ENTRY_SIZE * self.master_index_max_size)
                    as u32;
                self.update_odml_entry(io, i, pos, size)?;
                let indx_start = self.write_odml_master(io, i)?;
                let st = &mut self.streams[i];
                st.indx_start = indx_start;
                st.master_odml_riff_id_base = self.riff_id - 1;
                debug_assert_eq!(io.tell()? - pos, u64::from(size));
            }
        }

        for i in 0..self.streams.len() {
            let fourcc = riff::stream2fourcc(i, self.streams[i].codec_type);
            // FFmpeg: ix_tag[] = "ix00"; ix_tag[3] = '0' + i;
            let ix_tag = [b'i', b'x', b'0', b'0'.wrapping_add(i as u8)];
            let entries = &self.streams[i].entries;

            let ix = io.tell()?;
            io.write_bytes(&ix_tag)?;
            io.write_u32le((entries.len() * 8 + 24) as u32)?; // chunk size
            io.write_u16le(2)?; // wLongsPerEntry
            io.write_u8(0)?; // bIndexSubType (0 == frame index)
            io.write_u8(1)?; // bIndexType (1 == AVI_INDEX_OF_CHUNKS)
            io.write_u32le(entries.len() as u32)?; // nEntriesInUse
            io.write_bytes(&fourcc)?; // dwChunkId
            io.write_u64le(self.movi_list)?; // qwBaseOffset
            io.write_u32le(0)?; // dwReserved_3 (must be 0)
            for entry in entries {
                io.write_u32le(entry.pos.wrapping_add(8))?;
                io.write_u32le(
                    (entry.len & !0x8000_0000)
                        | if entry.flags & AVIIF_KEYFRAME != 0 {
                            0
                        } else {
                            0x8000_0000
                        },
                )?;
            }
            let size = (io.tell()? - ix) as u32;
            self.update_odml_entry(io, i, ix, size)?;
        }
        Ok(())
    }

    /// Pad with a `JUNK` chunk so the next chunk starts at a
    /// `movi_alignment`-byte boundary. FFmpeg has no such option; it is meant
    /// for DVD/optical authoring, where the movi payload and the index should
    /// start on a sector boundary. Disabled when `movi_alignment` is 0.
    fn write_alignment_padding(&self, io: &mut BufferedIo) -> Result<()> {
        let alignment = u64::from(self.movi_alignment);
        if alignment == 0 {
            return Ok(());
        }
        let pos = io.tell()?;
        // Every chunk written so far is even-sized and `movi_alignment` is
        // validated even, so `padding` below is even and `end_tag` adds no
        // extra pad byte.
        debug_assert_eq!(pos & 1, 0, "chunk positions are even");
        if pos % alignment == 0 {
            return Ok(());
        }
        // The JUNK header itself is 8 bytes, so only the remainder after it
        // is written as payload.
        let padding = (alignment - (pos + 8) % alignment) % alignment;
        let start = start_tag(io, b"JUNK")?;
        // Chunked so a large alignment does not allocate the whole filler.
        let zeros = [0u8; 1024];
        let mut remaining = padding;
        while remaining > 0 {
            let n = remaining.min(zeros.len() as u64) as usize;
            io.write_bytes(&zeros[..n])?;
            remaining -= n as u64;
        }
        end_tag(io, start)
    }

    /// `write_skip_frames()`: pad gaps in the DTS sequence of a stream with
    /// empty chunks so the AVI frame counter stays in sync with the DTS.
    fn write_skip_frames(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        dts: i64,
    ) -> Result<()> {
        loop {
            let st = &self.streams[stream_index];
            let packet_count = i64::from(st.packet_count);
            if !(st.block_align == 0
                && dts != NOPTS_VALUE
                && dts > packet_count
                && packet_count != 0)
            {
                break;
            }
            if dts - packet_count > 60000 {
                // Too large number of skipped frames.
                return Err(Error::InvalidArgument);
            }
            let mut empty = Packet::new();
            empty.stream_index = stream_index;
            self.write_packet_internal(io, &empty)?;
        }
        Ok(())
    }

    /// `avi_write_packet_internal()`.
    fn write_packet_internal(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let stream_index = packet.stream_index;
        let seekable = self.io_seekable;
        let Some(st) = self.streams.get_mut(stream_index) else {
            return Err(Error::InvalidArgument);
        };
        if packet.dts != NOPTS_VALUE {
            st.last_dts = packet.dts.saturating_add(packet.duration);
        }
        st.packet_count = st.packet_count.wrapping_add(1);

        // Make sure to put an OpenDML chunk when the file size exceeds the
        // AVI 1.0 limits.
        if self.io_seekable && io.tell()?.saturating_sub(self.riff_start) > self.max_riff_size {
            self.write_ix(io)?;
            end_tag(io, self.movi_list)?;

            if self.riff_id == 1 {
                self.write_alignment_padding(io)?;
                self.write_idx1(io)?;
            }

            end_tag(io, self.riff_start)?;
            self.movi_list = self.start_new_riff(io, b"AVIX", b"movi")?;
        }

        let st = &mut self.streams[stream_index];
        let size = packet.data.size() as u32;
        let tag = riff::stream2fourcc(stream_index, st.codec_type);
        let flags = if packet.flags.contains(PacketFlags::KEY) {
            AVIIF_KEYFRAME
        } else {
            0
        };
        if st.codec_type == MediaType::Audio {
            st.audio_strm_length += u64::from(size);
        }
        if seekable {
            let pos = io
                .tell()?
                .checked_sub(self.movi_list)
                .ok_or(Error::InvalidData)?;
            st.entries.push(IndexEntry {
                tag: [0; 4],
                flags,
                pos: pos as u32,
                len: size,
            });
            st.max_size = st.max_size.max(size);
        }

        io.write_bytes(&tag)?;
        io.write_u32le(size)?;
        io.write_bytes(packet.data.data())?;
        if size & 1 != 0 {
            io.write_u8(0)?;
        }
        Ok(())
    }

    /// `avi_write_idx1()`: the flat index, in movi chunk order.
    fn write_idx1(&mut self, io: &mut BufferedIo) -> Result<()> {
        let idx_chunk = start_tag(io, b"idx1")?;
        let mut written = vec![0usize; self.streams.len()];
        loop {
            let mut chosen: Option<(usize, IndexEntry)> = None;
            for (i, st) in self.streams.iter().enumerate() {
                let Some(entry) = st.entries.get(written[i]) else {
                    continue;
                };
                if chosen
                    .as_ref()
                    .is_none_or(|(_, candidate)| entry.pos < candidate.pos)
                {
                    chosen = Some((i, entry.clone()));
                }
            }
            let Some((stream_index, entry)) = chosen else {
                break;
            };
            let tag = if entry.tag != [0; 4] {
                entry.tag
            } else {
                riff::stream2fourcc(stream_index, self.streams[stream_index].codec_type)
            };
            io.write_bytes(&tag)?;
            io.write_u32le(entry.flags)?;
            io.write_u32le(entry.pos)?;
            io.write_u32le(entry.len)?;
            written[stream_index] += 1;
        }
        end_tag(io, idx_chunk)?;
        self.write_counters(io, self.riff_id)
    }

    /// `avi_write_counters()`: patch dwLength in each strh and, for the first
    /// RIFF, dwTotalFrames in avih.
    fn write_counters(&mut self, io: &mut BufferedIo, riff_id: i32) -> Result<()> {
        let file_size = io.tell()?;
        let mut nb_frames = 0u32;
        for i in 0..self.streams.len() {
            let st = &self.streams[i];
            io.seek(st.frames_hdr_strm)?;
            if st.block_align == 0 {
                io.write_u32le(st.packet_count)?;
            } else {
                io.write_u32le((st.audio_strm_length / u64::from(st.block_align)) as u32)?;
            }
            if st.codec_type == MediaType::Video {
                nb_frames = nb_frames.max(st.packet_count);
            }
        }
        if riff_id == 1 {
            io.seek(self.frames_hdr_all)?;
            io.write_u32le(nb_frames)?;
        }
        io.seek(file_size)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RIFF helpers (ff_start_tag / ff_end_tag)
// ---------------------------------------------------------------------------

/// `ff_start_tag()`: write the tag and a placeholder size, return the position
/// of the size field + 4 (the start of the payload).
fn start_tag(io: &mut BufferedIo, tag: &[u8; 4]) -> Result<u64> {
    io.write_bytes(tag)?;
    io.write_u32le(u32::MAX)?;
    io.tell()
}

/// `ff_end_tag()`: pad to an even size if needed and patch the chunk size.
fn end_tag(io: &mut BufferedIo, start: u64) -> Result<()> {
    let mut pos = io.tell()?;
    if pos & 1 != 0 {
        io.write_u8(0)?;
    }
    io.seek(start.checked_sub(4).ok_or(Error::InvalidData)?)?;
    io.write_u32le((pos - start) as u32)?;
    pos = (pos + 1) & !1;
    io.seek(pos)?;
    Ok(())
}

/// Write the `vprp` video properties header (avienc.c:512-563).
///
/// `au_scale`/`au_byterate` are the values written to strh; FFmpeg derives the
/// frame rate from `st->time_base`, which the AVI muxer has just set to
/// `au_scale/au_byterate`.
fn write_vprp(
    io: &mut BufferedIo,
    par: &CodecParameters,
    stream: &Stream,
    au_scale: i64,
    au_byterate: i64,
) -> Result<()> {
    let vprp = start_tag(io, b"vprp")?;

    // dar = sample_aspect_ratio * (width / height), reduced to 16-bit parts.
    let mut dar = stream.sample_aspect_ratio * Rational::new(par.width as i32, par.height as i32);
    dar.reduce(0xFFFF);
    // Field order is not modeled, so every frame is progressive.
    let fields: u32 = 1;

    io.write_u32le(0)?; // video format = unknown
    io.write_u32le(0)?; // video standard = unknown
    // TODO: should be avg_frame_rate, as in FFmpeg.
    let frame_rate = if au_scale > 0 {
        (2 * au_byterate + au_scale - 1) / (2 * au_scale)
    } else {
        0
    };
    io.write_u32le(frame_rate as u32)?;
    io.write_u32le(par.width)?; // frame width in pixels
    io.write_u32le(par.height)?; // frame height in pixels
    io.write_u16le(dar.den as u16)?; // aspect denominator
    io.write_u16le(dar.num as u16)?; // aspect numerator
    io.write_u32le(par.width)?; // frame width
    io.write_u32le(par.height)?; // frame height
    io.write_u32le(fields)?; // fields per frame
    for _ in 0..fields {
        io.write_u32le(par.height / fields)?; // compressed bitmap height
        io.write_u32le(par.width)?; // compressed bitmap width
        io.write_u32le(par.height / fields)?; // valid bitmap height
        io.write_u32le(par.width)?; // valid bitmap width
        io.write_u32le(0)?; // valid bitmap X offset
        io.write_u32le(0)?; // valid bitmap Y offset
        io.write_u32le(0)?; // valid X offset in T
        io.write_u32le(0)?; // valid Y start line
    }

    end_tag(io, vprp)
}

/// `ff_riff_write_info_tag()`.
fn write_riff_info_tag(io: &mut BufferedIo, tag: &[u8], value: &str) -> Result<()> {
    if value.is_empty() {
        return Ok(());
    }
    let len = value.len() + 1;
    io.write_bytes(tag)?;
    io.write_u32le(len as u32)?;
    io.write_bytes(value.as_bytes())?;
    io.write_u8(0)?;
    if len & 1 != 0 {
        io.write_u8(0)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Muxer trait implementation
// ---------------------------------------------------------------------------

impl Muxer for AviMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        if streams.len() > AVI_MAX_STREAM_COUNT {
            // "AVI does not support >100 streams".
            return Err(Error::InvalidArgument);
        }
        if !io.is_seekable() {
            // FFmpeg's streaming path leaves the RIFF sizes unpatched; Oxmpeg
            // only supports seekable output where the sizes can be corrected.
            return Err(Error::InvalidArgument);
        }
        self.io_seekable = true;

        // avi_init(): size the OpenDML master index.
        self.master_index_max_size = if self.reserve_index_space > 0 {
            let size = (u64::from(self.reserve_index_space) - AVI_MASTER_INDEX_PREFIX_SIZE)
                / AVI_MASTER_INDEX_ENTRY_SIZE;
            size.max(16)
        } else {
            AVI_MASTER_INDEX_SIZE_DEFAULT
        };

        self.streams = streams.iter().map(AviStreamState::new).collect();

        let mut bitrate: i64 = 0;
        let mut video_par: Option<&CodecParameters> = None;
        let mut video_time_base = Rational::new(0, 1);
        let mut max_stream_duration: i64 = 0;
        for stream in streams {
            let par = &stream.codec_params;
            bitrate = bitrate
                .saturating_add(par.bit_rate)
                .min(i64::from(i32::MAX));
            if stream.duration > 0 {
                let duration = rescale_q(
                    stream.duration,
                    stream.time_base,
                    Rational::new(1, AV_TIME_BASE),
                );
                max_stream_duration = max_stream_duration.max(duration);
            }
            if par.media_type == MediaType::Video {
                video_par = Some(par);
                video_time_base = stream.time_base;
            }
        }

        // Guess the master index size from bitrate and duration.
        if self.reserve_index_space == 0 {
            let duration_est = if max_stream_duration > 0 {
                max_stream_duration as f64 / f64::from(AV_TIME_BASE)
            } else {
                10.0 * 60.0 * 60.0 // default to 10 hours
            };
            let filesize_est = duration_est * (bitrate as f64 / 8.0) * 1.10;
            let guess = (filesize_est / AVI_MAX_RIFF_SIZE as f64).ceil() as u64 + 1;
            self.master_index_max_size = self.master_index_max_size.max(guess);
        }

        self.riff_id = 0;
        let list1 = self.start_new_riff(io, b"AVI ", b"hdrl")?;

        // Main AVI header.
        io.write_bytes(b"avih")?;
        io.write_u32le(14 * 4)?;
        let micro_sec_per_frame = if video_par.is_some() && video_time_base.den > 0 {
            (1_000_000i64 * i64::from(video_time_base.num) / i64::from(video_time_base.den)) as u32
        } else {
            0
        };
        io.write_u32le(micro_sec_per_frame)?;
        io.write_u32le((bitrate / 8) as u32)?; // dwMaxBytesPerSec, not quite exact
        io.write_u32le(0)?; // dwPaddingGranularity
        io.write_u32le(AVIF_TRUSTCKTYPE | AVIF_HASINDEX | AVIF_ISINTERLEAVED)?; // dwFlags
        self.frames_hdr_all = io.tell()?;
        io.write_u32le(0)?; // dwTotalFrames, filled later
        io.write_u32le(0)?; // dwInitialFrames
        io.write_u32le(streams.len() as u32)?; // dwStreams
        io.write_u32le(1024 * 1024)?; // dwSuggestedBufferSize
        if let Some(par) = video_par {
            io.write_u32le(par.width)?;
            io.write_u32le(par.height)?;
        } else {
            io.write_u32le(0)?;
            io.write_u32le(0)?;
        }
        io.write_bytes(&[0u8; 4 * 4])?; // dwReserved[4]

        // Stream list.
        for (i, stream) in streams.iter().enumerate() {
            let par = &stream.codec_params;
            if par.width > 65535 || par.height > 65535 {
                // "dimensions are too big".
                return Err(Error::InvalidArgument);
            }

            let list2 = start_tag(io, b"LIST")?;
            io.write_bytes(b"strl")?;

            // Stream generic header.
            let strh = start_tag(io, b"strh")?;
            match par.media_type {
                MediaType::Subtitle => {
                    // XSUB subtitles behave like video tracks, other
                    // subtitles are not supported.
                    if par.codec_id != CodecId::SubXsub {
                        return Err(Error::PatchwelcomeNotImplemented);
                    }
                    io.write_bytes(b"vids")?;
                }
                MediaType::Video => io.write_bytes(b"vids")?,
                MediaType::Audio => io.write_bytes(b"auds")?,
                MediaType::Data => io.write_bytes(b"dats")?,
                MediaType::Attachment => io.write_bytes(b"dats")?,
            }
            if par.media_type == MediaType::Video || par.codec_id == CodecId::SubXsub {
                io.write_u32le(par.codec_tag)?;
            } else {
                io.write_u32le(1)?;
            }
            io.write_u32le(0)?; // dwFlags
            io.write_u16le(0)?; // wPriority
            io.write_u16le(0)?; // wLanguage
            io.write_u32le(0)?; // dwInitialFrames

            let (au_byterate, au_ssize, au_scale) = riff::parse_specific_params(stream);
            let (mut au_scale, mut au_byterate) = (au_scale, au_byterate);
            if par.media_type == MediaType::Video
                && par.codec_id != CodecId::SubXsub
                && au_byterate > 1000 * au_scale
            {
                au_byterate = 600;
                au_scale = 1;
            }
            // avpriv_set_pts_info(st, 64, au_scale, au_byterate) is not
            // applied: the caller owns the Stream and packets already arrive
            // in the stream time base.
            if par.codec_id == CodecId::SubXsub {
                au_scale = 0;
                au_byterate = 0;
            }
            io.write_u32le(au_scale as u32)?; // dwScale
            io.write_u32le(au_byterate as u32)?; // dwRate
            io.write_u32le(0)?; // dwStart
            self.streams[i].frames_hdr_strm = io.tell()?;
            io.write_u32le(0)?; // dwLength, filled later
            io.write_u32le(match par.media_type {
                MediaType::Video => 1024 * 1024,
                MediaType::Audio => 12 * 1024,
                _ => 0,
            })?; // dwSuggestedBufferSize
            io.write_u32le(u32::MAX)?; // dwQuality (-1)
            io.write_u32le(au_ssize as u32)?; // dwSampleSize
            io.write_u32le(0)?; // rcFrame left/top
            io.write_u16le(par.width as u16)?;
            io.write_u16le(par.height as u16)?;
            end_tag(io, strh)?;

            if par.media_type != MediaType::Data {
                let strf = start_tag(io, b"strf")?;
                match par.media_type {
                    MediaType::Video => riff::put_bmp_header(io, par, self.flipped_raw_rgb)?,
                    MediaType::Subtitle if par.codec_id == CodecId::SubXsub => {
                        riff::put_bmp_header(io, par, self.flipped_raw_rgb)?;
                    }
                    MediaType::Audio => riff::put_wav_header(io, par, !self.write_channel_mask)?,
                    _ => return Err(Error::InvalidArgument),
                }
                end_tag(io, strf)?;

                if let Some(title) = stream.metadata.get("title") {
                    write_riff_info_tag(io, b"strn", title)?;
                }
            }

            let indx_start = self.write_odml_master(io, i)?;
            self.streams[i].indx_start = indx_start;

            // Video properties header, only for video streams with a known
            // sample aspect ratio.
            if par.media_type == MediaType::Video
                && stream.sample_aspect_ratio.num > 0
                && stream.sample_aspect_ratio.den > 0
            {
                write_vprp(io, par, stream, au_scale, au_byterate)?;
            }

            end_tag(io, list2)?;
        }

        // AVI could become an OpenDML one if it grows beyond the 2 GB range.
        self.odml_list = start_tag(io, b"JUNK")?;
        io.write_bytes(b"odml")?;
        io.write_bytes(b"dmlh")?;
        io.write_u32le(248)?;
        io.write_bytes(&[0u8; 248])?;
        end_tag(io, self.odml_list)?;

        end_tag(io, list1)?;

        self.write_riff_info(io)?;

        // Some padding for easier tag editing.
        let padding = 1016u32;
        if padding != 0 {
            let list2 = start_tag(io, b"JUNK")?;
            io.write_bytes(&vec![0u8; padding.next_multiple_of(4) as usize])?;
            end_tag(io, list2)?;
        }

        // Optional sector alignment of the movi payload (movi_alignment).
        self.write_alignment_padding(io)?;

        self.movi_list = start_tag(io, b"LIST")?;
        io.write_bytes(b"movi")?;

        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        if packet.stream_index >= self.streams.len() {
            return Err(Error::InvalidArgument);
        }
        // FFmpeg additionally validates the H.264 Annex B start code for
        // streams tagged "H264"; that check never changes the output bytes.
        self.write_skip_frames(io, packet.stream_index, packet.dts)?;
        self.write_packet_internal(io, packet)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.header_written {
            return Ok(());
        }
        for i in 0..self.streams.len() {
            let last_dts = self.streams[i].last_dts;
            self.write_skip_frames(io, i, last_dts)?;
        }

        if self.riff_id == 1 {
            end_tag(io, self.movi_list)?;
            self.write_alignment_padding(io)?;
            self.write_idx1(io)?;
            end_tag(io, self.riff_start)?;
        } else {
            self.write_ix(io)?;
            end_tag(io, self.movi_list)?;
            end_tag(io, self.riff_start)?;

            // Make this AVI an OpenDML one and store the total frame count in
            // dmlh. The odml JUNK was already sized by ff_end_tag.
            let file_size = io.tell()?;
            io.seek(self.odml_list.checked_sub(8).ok_or(Error::InvalidData)?)?;
            io.write_bytes(b"LIST")?;
            io.seek(self.odml_list.saturating_add(12))?;
            let mut nb_frames = 0u32;
            for st in &self.streams {
                if st.codec_type == MediaType::Video {
                    nb_frames = nb_frames.max(st.packet_count);
                } else if matches!(st.codec_id, CodecId::Mp2 | CodecId::Mp3) {
                    nb_frames = nb_frames.wrapping_add(st.packet_count);
                }
            }
            io.write_u32le(nb_frames)?;
            io.seek(file_size)?;

            self.write_counters(io, self.riff_id)?;
            if self.riff_id as u64 >= self.master_index_max_size {
                trace!(
                    riff_id = self.riff_id,
                    "output not strictly OpenDML compliant"
                );
            }
        }

        // Patch the largest chunk size into strh.
        let file_size = io.tell()?;
        for i in 0..self.streams.len() {
            let st = &self.streams[i];
            io.seek(st.frames_hdr_strm + 4)?;
            io.write_u32le(st.max_size)?;
        }
        io.seek(file_size)?;

        self.header_written = false;
        trace!(file_size, "AVI trailer written");
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "reserve_index_space" => {
                self.reserve_index_space = value.parse().map_err(|_| Error::InvalidArgument)?;
            }
            "write_channel_mask" => self.write_channel_mask = parse_bool(value)?,
            "flipped_raw_rgb" => self.flipped_raw_rgb = parse_bool(value)?,
            "movi_alignment" => {
                let alignment: u32 = value.parse().map_err(|_| Error::InvalidArgument)?;
                // JUNK chunks are even-sized, so only even boundaries are
                // reachable; 0 disables the padding.
                if alignment & 1 != 0 {
                    return Err(Error::InvalidArgument);
                }
                self.movi_alignment = alignment;
            }
            _ => {}
        }
        if let Some(option) = self.options.iter_mut().find(|(k, _)| k == key) {
            option.1 = value.to_string();
        } else {
            self.options.push((key.to_string(), value.to_string()));
        }
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        if let Some(entry) = self.metadata.iter_mut().find(|(k, _)| k == key) {
            entry.1 = value.to_string();
        } else {
            self.metadata.push((key.to_string(), value.to_string()));
        }
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

fn parse_bool(value: &str) -> Result<bool> {
    match value {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(Error::InvalidArgument),
    }
}

// ---------------------------------------------------------------------------
// MuxerFactory + registration
// ---------------------------------------------------------------------------

struct AviMuxerFactory;

impl MuxerFactory for AviMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "avi",
            long_name: "AVI (Audio Video Interleaved)",
            extensions: "avi",
            mime_types: "video/x-msvideo",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::Mp3,
            video_codec: CodecId::Mpeg4,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AviMuxer::new()))
    }
}

inventory::submit!(&AviMuxerFactory as &dyn MuxerFactory);
