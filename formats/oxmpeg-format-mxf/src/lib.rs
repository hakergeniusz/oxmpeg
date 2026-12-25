#![forbid(unsafe_code)]
// MXF demuxer for oxmpeg, translated from FFmpeg's libavformat/mxfdec.c
// (LGPL-2.1-or-later). Scope of this milestone: probe, header metadata
// (partition packs, primer, header metadata sets in the header partition
// and index table segments in the footer partition), stream construction
// from MaterialPackage -> SourceClip -> SourcePackage -> Descriptor (one
// stream per essence track, with BodySID-aware essence distribution into the
// matching stream), and frame-wrapped essence packets plus clip-wrapped PCM
// audio splitting.
// Index-table seeking (mxf_read_seek) is implemented. Encrypted essence,
// MCA channel labels and colour metadata are not implemented yet; unknown
// essence types surface as CodecId::None.
// OP-Atom (SMPTE 390m, OperationalPattern 1A) is handled for the single-file
// case: one essence track per file, matched by BodySID, clip-wrapped, with
// packets split by the index EditUnitByteCount and a synthesized index segment
// when the index lives in a separate file. Multi-file OP-Atom (external
// essence references, e.g. Avid MediaFiles) is not resolved: external file
// names and physical source packages are an external concern, and only essence
// present in the opened file is demuxed.
// The minimal OP1a PCM muxer lives in muxer.rs.

mod muxer;
#[cfg(test)]
mod muxer_tests;
mod tables;
#[cfg(test)]
mod tests;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace};

use tables::{
    ContainerUl, INTRA_ONLY_CODING_ULS, INTRA_ONLY_CONTAINER_UL, WrappingIndicatorType,
    data_definition_media_type, lookup_codec_ul, lookup_container_ul, mxf_match_uid,
    pixel_format_ul,
};

const KLV_KEY_PREFIX: [u8; 4] = [0x06, 0x0e, 0x2b, 0x34];
const HEADER_PARTITION_PREFIX: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01,
];
const ESSENCE_PREFIX: [u8; 12] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01,
];
const AVID_ESSENCE_PREFIX: [u8; 12] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0e, 0x04, 0x03, 0x01,
];
const CANOPUS_ESSENCE_PREFIX: [u8; 12] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x0a, 0x0e, 0x0f, 0x03, 0x01,
];
const SYSTEM_ITEM_CP_PREFIX: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x04,
];
const SYSTEM_ITEM_GC_PREFIX: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x14,
];
const RIP_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x11, 0x01, 0x00,
];
const PRIMER_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01, 0x00,
];
const RUN_IN_MAX: u64 = 65536;
const MAX_INDEX_SEGMENTS: usize = 4096;

fn is_partition_pack_key(key: &[u8; 16]) -> bool {
    key[..13] == HEADER_PARTITION_PREFIX && (2..=4).contains(&key[13])
}

fn is_essence_key(key: &[u8; 16]) -> bool {
    key[..12] == ESSENCE_PREFIX
        || key[..12] == AVID_ESSENCE_PREFIX
        || key[..12] == CANOPUS_ESSENCE_PREFIX
}

fn is_system_item_key(key: &[u8; 16]) -> bool {
    key[..13] == SYSTEM_ITEM_CP_PREFIX || key[..13] == SYSTEM_ITEM_GC_PREFIX
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SetKind {
    Preface,
    Identification,
    ContentStorage,
    MaterialPackage,
    SourcePackage,
    Sequence,
    EssenceGroup,
    SourceClip,
    TaggedValue,
    Descriptor,
    MultipleDescriptor,
    Track,
    TimecodeComponent,
    IndexTableSegment,
    EssenceContainerData,
    Unknown,
}

fn set_kind_from_key(key: &[u8; 16]) -> SetKind {
    // Keys from mxf_metadata_read_table in mxfdec.c, matched ignoring the
    // version byte at index 7 like mxf_match_uid(). Local (0x53) sets carry
    // the distinguishing byte at index 14 (e.g. Preface ...01 01 2f 00);
    // the IndexTableSegment key is the exception (...0d 01 02 01 01 10 01 00).
    const INDEX_SEGMENT_KEY: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x10, 0x01,
        0x00,
    ];
    if mxf_match_uid(&INDEX_SEGMENT_KEY, key, 16) {
        return SetKind::IndexTableSegment;
    }
    const LOCAL_SET_PREFIX: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
        0x00,
    ];
    if !mxf_match_uid(&LOCAL_SET_PREFIX, key, 14) {
        return SetKind::Unknown;
    }
    match key[14] {
        0x2f => SetKind::Preface,
        0x30 => SetKind::Identification,
        0x18 => SetKind::ContentStorage,
        0x37 => SetKind::SourcePackage,
        0x36 => SetKind::MaterialPackage,
        0x0f => SetKind::Sequence,
        0x05 => SetKind::EssenceGroup,
        0x11 => SetKind::SourceClip,
        0x3f => SetKind::TaggedValue,
        0x44 => SetKind::MultipleDescriptor,
        0x42 | 0x28 | 0x29 | 0x48 | 0x47 | 0x51 | 0x5b | 0x5c | 0x5e | 0x64 => SetKind::Descriptor,
        0x3a | 0x3b => SetKind::Track,
        0x14 => SetKind::TimecodeComponent,
        0x23 => SetKind::EssenceContainerData,
        _ => SetKind::Unknown,
    }
}

#[derive(Debug, Clone)]
struct LocalTag {
    tag: u16,
    #[allow(dead_code)]
    uid: [u8; 16],
    value: Vec<u8>,
}

#[derive(Debug, Clone)]
struct RawSet {
    kind: SetKind,
    instance_uid: [u8; 16],
    locals: Vec<LocalTag>,
}

impl RawSet {
    fn get(&self, tag: u16) -> Option<&[u8]> {
        self.locals
            .iter()
            .rev()
            .find(|l| l.tag == tag)
            .map(|l| l.value.as_slice())
    }
    fn u8v(&self, tag: u16) -> Option<u8> {
        self.get(tag).and_then(|v| v.first().copied())
    }
    fn u16be(&self, tag: u16) -> Option<u16> {
        self.get(tag)
            .and_then(|v| v.get(1..2).map(|_| u16::from_be_bytes([v[0], v[1]])))
    }
    fn u32be(&self, tag: u16) -> Option<u32> {
        self.get(tag).and_then(|v| {
            v.get(3..4)
                .map(|_| u32::from_be_bytes([v[0], v[1], v[2], v[3]]))
        })
    }
    fn u64be(&self, tag: u16) -> Option<u64> {
        self.get(tag).and_then(|v| {
            v.get(7..8)
                .map(|_| u64::from_be_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]))
        })
    }
    fn uid16(&self, tag: u16) -> Option<[u8; 16]> {
        self.get(tag).and_then(|v| <[u8; 16]>::try_from(v).ok())
    }
    fn rational(&self, tag: u16) -> Option<Rational> {
        let v = self.get(tag)?;
        if v.len() < 8 {
            return None;
        }
        let num = u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as i32;
        let den = u32::from_be_bytes([v[4], v[5], v[6], v[7]]) as i32;
        Some(Rational::new(num, den))
    }
    fn ref_array(&self, tag: u16) -> Vec<[u8; 16]> {
        let Some(v) = self.get(tag) else {
            return Vec::new();
        };
        if v.len() < 8 {
            return Vec::new();
        }
        let count = u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as usize;
        // v[4..8] is the (always 16) object size.
        let mut out = Vec::new();
        for i in 0..count {
            let start = 8 + i * 16;
            let Some(slice) = v.get(start..start + 16) else {
                break;
            };
            out.push(<[u8; 16]>::try_from(slice).unwrap_or([0; 16]));
        }
        out
    }
    fn utf16be(&self, tag: u16) -> Option<String> {
        self.get(tag).map(decode_utf16be)
    }
    fn umid(&self, tag: u16) -> Option<([u8; 16], [u8; 16])> {
        let v = self.get(tag)?;
        if v.len() < 32 {
            return None;
        }
        Some((
            <[u8; 16]>::try_from(&v[..16]).ok()?,
            <[u8; 16]>::try_from(&v[16..32]).ok()?,
        ))
    }
}

fn decode_utf16be(bytes: &[u8]) -> String {
    let mut units = Vec::new();
    for pair in bytes.chunks_exact(2) {
        let u = u16::from_be_bytes([pair[0], pair[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

fn decode_utf16le(bytes: &[u8]) -> String {
    let mut units = Vec::new();
    for pair in bytes.chunks_exact(2) {
        let u = u16::from_le_bytes([pair[0], pair[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn hex_upper(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn format_uuid(uid: &[u8; 16]) -> String {
    let h = hex_lower(uid);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

fn format_umid(ul: &[u8; 16], uid: &[u8; 16]) -> String {
    format!("0x{}{}", hex_upper(ul), hex_upper(uid))
}

fn format_op_ul(ul: &[u8; 16]) -> String {
    format!(
        "{}.{}.{}.{}",
        hex_lower(&ul[0..4]),
        hex_lower(&ul[4..8]),
        hex_lower(&ul[8..12]),
        hex_lower(&ul[12..16])
    )
}

fn format_version(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 10 {
        return None;
    }
    let mut parts = [0u16; 5];
    for i in 0..5 {
        parts[i] = u16::from_be_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    }
    Some(format!(
        "{}.{}.{}.{}.{}",
        parts[0], parts[1], parts[2], parts[3], parts[4]
    ))
}

/// Days from civil date (Howard Hinnant's algorithm), days since 1970-01-01.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let mp = ((m + 9) % 12) as i64;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn mxf_timestamp_to_iso(ts: u64) -> Option<String> {
    if ts == 0 {
        return None;
    }
    let year = ((ts >> 48) & 0xffff) as i64;
    let month = (((ts >> 40) & 0xff) as i64 - 1).clamp(0, 11) + 1;
    let day = ((ts >> 32) & 0xff).clamp(1, 31);
    let hour = ((ts >> 24) & 0xff).min(23);
    let min = ((ts >> 16) & 0xff).min(59);
    let sec = ((ts >> 8) & 0xff).min(59);
    let msec = (((ts & 0xff) * 4).min(999)) * 1000;
    let days = days_from_civil(year, month as u32, day as u32);
    let us = days.checked_mul(86_400_000_000)?.checked_add(
        hour as i64 * 3_600_000_000
            + min as i64 * 60_000_000
            + sec as i64 * 1_000_000
            + msec as i64,
    )?;
    let _ = us;
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{msec:06}Z"
    ))
}

fn format_timecode(start_frame: u64, rate: u32, drop_frame: bool) -> Option<String> {
    if rate == 0 {
        return None;
    }
    let fps = u64::from(rate);
    let frame = if drop_frame && fps == 30 {
        let d = start_frame / 17982;
        let m = start_frame % 17982;
        let m = if m >= 2 { 2 * ((m - 2) / 1798) } else { 0 };
        start_frame + 18 * d + m
    } else {
        start_frame
    };
    let f = frame % fps;
    let total_seconds = frame / fps;
    let s = total_seconds % 60;
    let total_minutes = total_seconds / 60;
    let m = total_minutes % 60;
    let h = total_minutes / 60;
    let sep = if drop_frame { ';' } else { ':' };
    Some(format!("{h:02}:{m:02}:{s:02}{sep}{f:02}"))
}

#[derive(Debug, Clone)]
struct Klv {
    key: [u8; 16],
    offset: u64,
    length: u64,
    value_pos: u64,
    next: u64,
}

#[derive(Debug, Clone)]
struct Partition {
    pack_ofs: u64,
    #[allow(dead_code)] // recorded for parity with mxf_read_partition_pack
    typ: u8,
    body_sid: u32,
    #[allow(dead_code)]
    index_sid: u32,
    body_offset: u64,
    essence_offset: u64,
    essence_length: u64,
    first_essence: Option<Klv>,
}

#[derive(Debug, Clone)]
struct IndexEntry {
    temporal: i8,
    flags: u8,
    #[allow(dead_code)]
    stream_offset: u64,
}

#[derive(Debug, Clone)]
struct IndexSegment {
    body_sid: u32,
    index_sid: u32,
    edit_unit_byte_count: u32,
    index_edit_rate: Rational,
    index_start_position: u64,
    index_duration: u64,
    entries: Vec<IndexEntry>,
    /// Absolute essence offset of the segment's first edit unit, filled in by
    /// `compute_index_offsets` (mxf_compute_index_tables()).
    offset: u64,
}

#[derive(Debug, Clone)]
struct IndexPtes {
    ptses: Vec<i64>,
    /// Temporal offset of each decode-order entry, as int8_t in FFmpeg.
    offsets: Vec<i8>,
    first_dts: i64,
    key_flags: Vec<bool>,
    /// Keyframe flags in presentation order (FFmpeg's fake_index[].flags).
    display_key_flags: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wrapping {
    Frame,
    Clip,
    Unknown,
}

fn wrapping_kind(container_ul: &[u8; 16], op_atom: bool) -> Wrapping {
    if op_atom {
        return Wrapping::Clip;
    }
    let row: Option<&ContainerUl> =
        lookup_container_ul(tables::PICTURE_CONTAINER_ULS, container_ul)
            .or_else(|| lookup_container_ul(tables::SOUND_CONTAINER_ULS, container_ul));
    let Some(row) = row else {
        return Wrapping::Unknown;
    };
    if row.wrapping_indicator_pos == 0 {
        return Wrapping::Unknown;
    }
    let mut val = i32::from(container_ul[row.wrapping_indicator_pos]);
    match row.wrapping_indicator_type {
        WrappingIndicatorType::RawVWrap => val %= 4,
        WrappingIndicatorType::RawAWrap => {
            if val == 3 || val == 4 {
                val -= 2;
            }
        }
        WrappingIndicatorType::D10D11Wrap => {
            if val == 2 {
                val = 1;
            }
        }
        WrappingIndicatorType::J2kWrap => {
            if val != 2 {
                val = 1;
            }
        }
        WrappingIndicatorType::Normal => {}
    }
    match val {
        1 => Wrapping::Frame,
        2 => Wrapping::Clip,
        _ => Wrapping::Unknown,
    }
}

fn is_pcm_codec(codec_id: CodecId) -> bool {
    // FFmpeg's is_pcm() range: PCM_S16LE..PCM_S24DAUD.
    matches!(
        codec_id,
        CodecId::PcmS16le
            | CodecId::PcmS16be
            | CodecId::PcmU16le
            | CodecId::PcmU16be
            | CodecId::PcmS8
            | CodecId::PcmU8
            | CodecId::PcmMulaw
            | CodecId::PcmAlaw
            | CodecId::PcmS32le
            | CodecId::PcmS32be
            | CodecId::PcmU32le
            | CodecId::PcmU32be
            | CodecId::PcmS24le
            | CodecId::PcmS24be
            | CodecId::PcmU24le
            | CodecId::PcmU24be
    )
}

fn pcm_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        CodecId::PcmAlaw | CodecId::PcmMulaw => SampleFormat::S16,
        _ => SampleFormat::None,
    }
}

fn pcm_bits(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be | CodecId::PcmU16le | CodecId::PcmU16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmU24le | CodecId::PcmU24be => 24,
        CodecId::PcmF32le
        | CodecId::PcmF32be
        | CodecId::PcmS32le
        | CodecId::PcmS32be
        | CodecId::PcmU32le
        | CodecId::PcmU32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

#[derive(Debug, Clone)]
struct TrackState {
    active: bool,
    track_number: [u8; 4],
    body_sid: u32,
    index_sid: u32,
    edit_rate: Rational,
    wrapping: Wrapping,
    intra_only: bool,
    media_type: MediaType,
    codec_id: CodecId,
    sample_rate: u32,
    counter: i64,
    ptses: Option<IndexPtes>,
    edit_units_per_packet: i64,
    bytes_per_unit: i64,
    /// SourceClip/descriptor duration in edit units (MXFTrack::original_duration).
    original_duration: i64,
    /// Stream time base, used by mxf_compute_sample_count().
    stream_time_base: Rational,
    /// Stream duration in `stream_time_base` units (AVStream::duration).
    stream_duration: i64,
    /// Bytes per packet while reading clip-wrapped essence (0 = whole KLV).
    packet_bytes: u64,
}

struct BuiltStreams {
    streams: Vec<Stream>,
    tracks: Vec<TrackState>,
    metadata: Metadata,
    duration: i64,
    start_time: i64,
}

struct MxfDemuxer {
    run_in: u64,
    file_size: u64,
    partitions: Vec<Partition>,
    current_partition: Option<usize>,
    sets: Vec<RawSet>,
    local_tags: Vec<(u16, [u8; 16])>,
    op_ul: Option<[u8; 16]>,
    op_atom: bool,
    footer_partition: u64,
    essence_offset: u64,
    tracks: Vec<TrackState>,
    segments: Vec<IndexSegment>,
    header_read: bool,
    current_klv_remaining: u64,
    current_klv_stream: Option<usize>,
}

impl MxfDemuxer {
    fn new() -> Self {
        Self {
            run_in: 0,
            file_size: 0,
            partitions: Vec::new(),
            current_partition: None,
            sets: Vec::new(),
            local_tags: Vec::new(),
            op_ul: None,
            op_atom: false,
            footer_partition: 0,
            essence_offset: 0,
            tracks: Vec::new(),
            segments: Vec::new(),
            header_read: false,
            current_klv_remaining: 0,
            current_klv_stream: None,
        }
    }

    fn find_set(&self, kind: SetKind, uid: &[u8; 16]) -> Option<&RawSet> {
        self.sets
            .iter()
            .rev()
            .find(|s| s.kind == kind && s.instance_uid == *uid)
    }

    fn find_set_kind(&self, kind: SetKind) -> Option<&RawSet> {
        self.sets.iter().rev().find(|s| s.kind == kind)
    }

    fn seek_forward(io: &mut BufferedIo, target: u64) -> Result<()> {
        let cur = io.tell()?;
        if target > cur {
            if io.is_seekable() {
                io.seek(target)?;
            } else {
                io.skip(target - cur)?;
            }
        }
        Ok(())
    }

    fn read_klv(&self, io: &mut BufferedIo) -> Result<Klv> {
        // mxf_read_sync_klv(): slide a 32-bit window until the KLV prefix.
        let mut key32 = io.read_u32be()?;
        while key32 != 0x060e_2b34 {
            let b = io.read_u8()?;
            key32 = (key32 << 8) | u32::from(b);
        }
        let tell = io.tell()?;
        if tell < 4 {
            return Err(Error::InvalidData);
        }
        let offset = tell - 4;
        if offset < self.run_in {
            return Err(Error::InvalidData);
        }
        let mut key = [0u8; 16];
        key[..4].copy_from_slice(&KLV_KEY_PREFIX);
        io.read_exact(&mut key[4..])?;
        let (length, llen) = self.read_ber_length(io)?;
        let value_pos = io.tell()?;
        let next = value_pos.checked_add(length).ok_or(Error::InvalidData)?;
        let _ = llen;
        Ok(Klv {
            key,
            offset,
            length,
            value_pos,
            next,
        })
    }

    fn read_ber_length(&self, io: &mut BufferedIo) -> Result<(u64, u64)> {
        let first = io.read_u8()?;
        if first & 0x80 == 0 {
            return Ok((u64::from(first), 1));
        }
        let n = u64::from(first & 0x7f);
        if n == 0 {
            // Indeterminate length: extends to end of file.
            let pos = io.tell()?;
            if self.file_size > pos {
                return Ok((self.file_size - pos, 1));
            }
            return Err(Error::InvalidData);
        }
        if n > 8 {
            return Err(Error::InvalidData);
        }
        let mut size: u64 = 0;
        for _ in 0..n {
            size = (size << 8) | u64::from(io.read_u8()?);
        }
        if size > i64::MAX as u64 {
            return Err(Error::InvalidData);
        }
        Ok((size, n + 1))
    }

    fn read_partition_pack(&mut self, io: &mut BufferedIo, klv: &Klv) -> Result<()> {
        let typ = klv.key[13];
        if !(2..=4).contains(&typ) {
            return Err(Error::InvalidData);
        }
        io.skip(4)?; // major/minor version
        let _kag_size = io.read_u32be()?;
        let this_partition = io.read_u64be()?;
        if this_partition != klv.offset - self.run_in {
            debug!(
                this_partition,
                expected = klv.offset - self.run_in,
                "MXF ThisPartition mismatch"
            );
            return Err(Error::InvalidData);
        }
        let mut previous_partition = io.read_u64be()?;
        let footer_partition = io.read_u64be()?;
        let _header_byte_count = io.read_u64be()?;
        let _index_byte_count = io.read_u64be()?;
        let index_sid = io.read_u32be()?;
        let body_offset = io.read_u64be()?;
        let body_sid = io.read_u32be()?;
        let mut op = [0u8; 16];
        io.read_exact(&mut op)?;
        let nb_essence_containers = io.read_u32be()?;

        if typ == 2 {
            self.op_ul = Some(op);
            if op[12] == 1 && op[13] == 1 {
                self.op_atom = false;
            } else if op[12] == 0x10 {
                // FFmpeg: OPAtom with one EC; with != 1 ECs it guesses
                // OP1a when there are ECs and OPAtom when there are none.
                self.op_atom = nb_essence_containers <= 1;
            } else {
                self.op_atom = false;
            }
        }
        if this_partition != 0 && previous_partition == this_partition {
            previous_partition = self
                .partitions
                .last()
                .map(|p| p.pack_ofs - self.run_in)
                .unwrap_or(0);
        }
        let _ = previous_partition;
        if footer_partition != 0 {
            self.footer_partition = footer_partition;
        }
        trace!(
            offset = klv.offset,
            typ, body_sid, index_sid, "MXF partition pack"
        );
        if !self.partitions.iter().any(|p| p.pack_ofs == klv.offset) {
            self.partitions.push(Partition {
                pack_ofs: klv.offset,
                typ,
                body_sid,
                index_sid,
                body_offset,
                essence_offset: 0,
                essence_length: 0,
                first_essence: None,
            });
            self.current_partition = Some(self.partitions.len() - 1);
        } else if let Some(pos) = self
            .partitions
            .iter()
            .position(|p| p.pack_ofs == klv.offset)
        {
            self.current_partition = Some(pos);
        }
        Self::seek_forward(io, klv.next)
    }

    fn read_primer(&mut self, io: &mut BufferedIo, klv: &Klv) -> Result<()> {
        let item_num = io.read_u32be()?;
        let item_len = io.read_u32be()?;
        if item_len != 18 {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        if item_num > 65536 {
            return Err(Error::InvalidData);
        }
        let total = usize::try_from(item_num)
            .ok()
            .and_then(|n| n.checked_mul(18));
        let Some(total) = total else {
            return Err(Error::InvalidData);
        };
        let data = io.read_up_to(total)?;
        if data.len() < total {
            return Err(Error::InvalidData);
        }
        let mut tags = Vec::with_capacity(item_num as usize);
        for chunk in data.chunks_exact(18) {
            let tag = u16::from_be_bytes([chunk[0], chunk[1]]);
            let mut uid = [0u8; 16];
            uid.copy_from_slice(&chunk[2..18]);
            tags.push((tag, uid));
        }
        self.local_tags = tags;
        Self::seek_forward(io, klv.next)
    }

    fn read_local_set(&mut self, io: &mut BufferedIo, klv: &Klv, kind: SetKind) -> Result<()> {
        if klv.length > (1 << 24) {
            return Self::seek_forward(io, klv.next);
        }
        let end = klv.next;
        let mut set = RawSet {
            kind,
            instance_uid: [0; 16],
            locals: Vec::new(),
        };
        while io.tell()? + 4 <= end {
            let tag = io.read_u16be()?;
            let size = u64::from(io.read_u16be()?);
            let next = io.tell()?.checked_add(size).ok_or(Error::InvalidData)?;
            if size == 0 {
                continue;
            }
            let mut uid = [0u8; 16];
            if tag > 0x7fff {
                for (lt, lu) in &self.local_tags {
                    if *lt == tag {
                        uid = *lu;
                    }
                }
            }
            let value = io.read_up_to(size as usize)?;
            if u64::try_from(value.len()).unwrap_or(u64::MAX) < size {
                return Err(Error::InvalidData);
            }
            if tag == 0x3c0a && value.len() >= 16 {
                set.instance_uid.copy_from_slice(&value[..16]);
            }
            set.locals.push(LocalTag { tag, uid, value });
            if io.tell()? > end {
                return Err(Error::InvalidData);
            }
            Self::seek_forward(io, next)?;
        }
        Self::seek_forward(io, klv.next)?;
        if kind != SetKind::Unknown {
            self.sets.push(set);
        }
        Ok(())
    }

    fn process_metadata_klv(&mut self, io: &mut BufferedIo, klv: &Klv) -> Result<()> {
        if is_partition_pack_key(&klv.key) {
            return self.read_partition_pack(io, klv);
        }
        if klv.key == PRIMER_KEY {
            return self.read_primer(io, klv);
        }
        let kind = if klv.key[5] == 0x53 {
            set_kind_from_key(&klv.key)
        } else {
            SetKind::Unknown
        };
        if kind != SetKind::Unknown {
            return self.read_local_set(io, klv, kind);
        }
        Self::seek_forward(io, klv.next)
    }

    fn read_random_index_pack(&mut self, io: &mut BufferedIo) -> Option<()> {
        let file_size = self.file_size;
        if file_size < 45 || !io.is_seekable() {
            return None;
        }
        let max_rip = (((file_size - self.run_in) / 105) * 12 + 28).min(i64::MAX as u64);
        io.seek(file_size - 4).ok()?;
        let length = u64::from(io.read_u32be().ok()?);
        if length < 45 || length > max_rip || length > file_size {
            return None;
        }
        io.seek(file_size - length).ok()?;
        let klv = self.read_klv(io).ok()?;
        if klv.key != RIP_KEY
            || klv.next != file_size
            || klv.length <= 4
            || (klv.length - 4) % 12 != 0
        {
            return None;
        }
        io.seek(klv.value_pos + klv.length - 12).ok()?;
        let footer = io.read_u64be().ok()?;
        if self.run_in + footer >= file_size {
            debug!(footer, "bad FooterPartition in RIP, ignoring");
            return None;
        }
        self.footer_partition = footer;
        Some(())
    }

    fn parse_footer_index(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !io.is_seekable() || self.footer_partition == 0 {
            return Ok(());
        }
        let footer_pos = self.run_in + self.footer_partition;
        if self.file_size != 0 && footer_pos >= self.file_size {
            return Ok(());
        }
        io.seek(footer_pos)?;
        for _ in 0..4096 {
            let klv = match self.read_klv(io) {
                Ok(k) => k,
                Err(_) => break,
            };
            if klv.key == RIP_KEY || is_essence_key(&klv.key) {
                break;
            }
            if self.process_metadata_klv(io, &klv).is_err() {
                break;
            }
        }
        Ok(())
    }

    fn segments_from_sets(&self) -> Vec<IndexSegment> {
        let mut segments = Vec::new();
        for set in self
            .sets
            .iter()
            .filter(|s| s.kind == SetKind::IndexTableSegment)
        {
            let mut entries = Vec::new();
            if let Some(v) = set.get(0x3f0a)
                && v.len() >= 8
            {
                let count = u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as usize;
                let entry_len = u32::from_be_bytes([v[4], v[5], v[6], v[7]]) as usize;
                if entry_len >= 11 && count <= 10_000_000 {
                    for i in 0..count {
                        let start = 8 + i * entry_len;
                        let Some(e) = v.get(start..start + entry_len) else {
                            break;
                        };
                        let stream_offset =
                            u64::from_be_bytes([e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10]]);
                        entries.push(IndexEntry {
                            temporal: e[0] as i8,
                            flags: e[2],
                            stream_offset,
                        });
                    }
                }
            }
            segments.push(IndexSegment {
                body_sid: set.u32be(0x3f07).unwrap_or(0),
                index_sid: set.u32be(0x3f06).unwrap_or(0),
                edit_unit_byte_count: set.u32be(0x3f05).unwrap_or(0),
                index_edit_rate: set.rational(0x3f0b).unwrap_or(Rational::new(0, 1)),
                index_start_position: set.u64be(0x3f0c).unwrap_or(0),
                index_duration: set.u64be(0x3f0d).unwrap_or(0),
                entries,
                offset: 0,
            });
        }
        segments.sort_by(|a, b| {
            (
                a.body_sid,
                a.index_sid,
                a.index_start_position,
                std::cmp::Reverse(a.index_duration),
            )
                .cmp(&(
                    b.body_sid,
                    b.index_sid,
                    b.index_start_position,
                    std::cmp::Reverse(b.index_duration),
                ))
        });
        segments.dedup_by(|a, b| {
            a.body_sid == b.body_sid
                && a.index_sid == b.index_sid
                && a.index_start_position == b.index_start_position
        });
        segments.truncate(MAX_INDEX_SEGMENTS);
        segments
    }

    fn compute_ptses(segments: &[IndexSegment], index_sid: u32) -> Option<IndexPtes> {
        let segs: Vec<&IndexSegment> = segments
            .iter()
            .filter(|s| s.index_sid == index_sid)
            .collect();
        if segs.is_empty() || segs.iter().any(|s| s.entries.is_empty()) {
            return None;
        }
        let mut total: usize = 0;
        for s in &segs {
            let dur = usize::try_from(s.index_duration).ok()?;
            total = total.checked_add(dur)?;
        }
        if total == 0 || total > 100_000_000 {
            return None;
        }
        for s in &segs {
            let dur = s.index_duration;
            let n = s.entries.len() as u64;
            if n != dur && n != dur + 1 && n != 2 * dur + 1 {
                return None;
            }
        }
        let mut ptses = vec![NOPTS_VALUE; total];
        let mut key_flags = vec![false; total];
        let mut offsets = vec![0i8; total];
        let mut max_temporal: i32 = -128;
        let mut x: usize = 0;
        for s in &segs {
            let dur = s.index_duration;
            let delta: usize = if s.entries.len() as u64 == 2 * dur + 1 {
                2
            } else {
                1
            };
            let mut n = s.entries.len();
            if n as u64 == delta as u64 * dur + 1 {
                n -= 1;
            }
            let mut j = 0usize;
            while j < n {
                let entry = &s.entries[j];
                let offset = i32::from(entry.temporal) / delta as i32;
                key_flags[x] = entry.flags & 0x30 == 0;
                let index = x as i64 + i64::from(offset);
                if index >= 0 && (index as usize) < total {
                    offsets[x] = offset as i8;
                    ptses[index as usize] = x as i64;
                }
                if offset > max_temporal {
                    max_temporal = offset;
                }
                x += 1;
                j += delta;
            }
        }
        let mut display_key_flags = vec![false; total];
        for (x, &p) in ptses.iter().enumerate() {
            if p != NOPTS_VALUE
                && let Ok(p) = usize::try_from(p)
                && p < total
            {
                display_key_flags[p] = key_flags[x];
            }
        }
        Some(IndexPtes {
            ptses,
            offsets,
            first_dts: i64::from(-max_temporal),
            key_flags,
            display_key_flags,
        })
    }

    /// mxf_compute_index_tables(): fixes zero IndexDurations and invalid
    /// IndexEditRates, then assigns each segment its absolute essence offset.
    fn compute_index_offsets(&mut self) {
        let track_info: Vec<(u32, Rational, i64)> = self
            .tracks
            .iter()
            .map(|t| (t.index_sid, t.edit_rate, t.original_duration))
            .collect();
        let mut start = 0usize;
        while start < self.segments.len() {
            let index_sid = self.segments[start].index_sid;
            let mut end = start + 1;
            while end < self.segments.len() && self.segments[end].index_sid == index_sid {
                end += 1;
            }
            let track = track_info.iter().find(|(sid, _, _)| *sid == index_sid);
            let mut offset_temp: u64 = 0;
            for k in start..end {
                let seg = &mut self.segments[k];
                if (seg.index_edit_rate.num <= 0 || seg.index_edit_rate.den <= 0)
                    && let Some((_, edit_rate, _)) = track
                {
                    seg.index_edit_rate = *edit_rate;
                }
                seg.offset = offset_temp;
                let segment_bytes =
                    u64::from(seg.edit_unit_byte_count).saturating_mul(seg.index_duration);
                offset_temp = offset_temp.saturating_add(segment_bytes);
                if seg.index_duration == 0 {
                    // Assume the first stream's duration is reasonable.
                    if let Some((_, _, original_duration)) = track {
                        seg.index_duration = (*original_duration).max(0) as u64;
                    }
                    break;
                }
            }
            start = end;
        }
    }

    /// mxf_compute_essence_containers(): figures out the essence offset and
    /// length of each partition. Only partitions seen during the forward
    /// header scan are known here, so partitions after the first essence KLV
    /// keep zero lengths (accepted by mxf_absolute_bodysid_offset()).
    fn compute_essence_containers(&mut self) {
        for x in 0..self.partitions.len() {
            let body_sid = self.partitions[x].body_sid;
            if body_sid == 0 {
                continue;
            }
            let wrapping = if self.op_atom {
                Wrapping::Clip
            } else {
                self.tracks
                    .iter()
                    .find(|t| t.body_sid == body_sid && t.wrapping != Wrapping::Unknown)
                    .map(|t| t.wrapping)
                    .unwrap_or(Wrapping::Unknown)
            };
            let Some(klv) = self.partitions[x].first_essence.clone() else {
                continue;
            };
            if wrapping == Wrapping::Clip {
                self.partitions[x].essence_offset = klv.value_pos;
                self.partitions[x].essence_length = klv.length;
            } else {
                self.partitions[x].essence_offset = klv.offset;
                if x < self.partitions.len() - 1 {
                    let next = self.partitions[x + 1].pack_ofs.saturating_sub(self.run_in);
                    self.partitions[x].essence_length =
                        next.saturating_sub(self.partitions[x].essence_offset);
                }
            }
        }
    }

    /// mxf_handle_missing_index_segment(): OP-Atom essence can carry its index
    /// in a separate file. When a clip-wrapped track has no IndexTableSegment
    /// and the file holds a single essence partition, guess a constant edit
    /// unit byte count so packetization and seeking still work.
    fn handle_missing_index_segments(&mut self) {
        for i in 0..self.tracks.len() {
            let (
                wrapping,
                body_sid,
                mut index_sid,
                media_type,
                codec_id,
                bytes_per_unit,
                stream_duration,
                stream_time_base,
            ) = {
                let t = &self.tracks[i];
                (
                    t.wrapping,
                    t.body_sid,
                    t.index_sid,
                    t.media_type,
                    t.codec_id,
                    t.bytes_per_unit,
                    t.stream_duration,
                    t.stream_time_base,
                )
            };
            if wrapping != Wrapping::Clip {
                continue;
            }
            if self.segments.iter().any(|s| s.body_sid == body_sid) {
                continue;
            }
            let mut essence_partitions = self.partitions.iter().filter(|p| p.body_sid == body_sid);
            let Some(partition) = essence_partitions.next() else {
                continue;
            };
            // Only handle files with a single essence partition.
            if essence_partitions.next().is_some() {
                continue;
            }
            let first_essence_length = partition
                .first_essence
                .as_ref()
                .map(|k| k.length)
                .unwrap_or(0);
            let edit_unit_byte_count = if media_type == MediaType::Audio && is_pcm_codec(codec_id) {
                // bytes_per_unit is an i64; only positive values that fit in
                // u32 are usable as an edit unit byte count.
                match u32::try_from(bytes_per_unit) {
                    Ok(v) if v > 0 => v,
                    _ => 0,
                }
            } else if stream_duration > 0
                && first_essence_length > 0
                && first_essence_length % stream_duration as u64 == 0
            {
                (first_essence_length / stream_duration as u64).min(u64::from(u32::MAX)) as u32
            } else {
                0
            };
            if edit_unit_byte_count == 0 {
                continue;
            }
            debug!(
                stream = i,
                edit_unit_byte_count, "guessing MXF index for stream"
            );
            if index_sid == 0 {
                index_sid = body_sid;
                self.tracks[i].index_sid = index_sid;
            }
            self.segments.push(IndexSegment {
                body_sid,
                index_sid,
                edit_unit_byte_count,
                index_edit_rate: stream_time_base.invert(),
                index_start_position: 0,
                index_duration: stream_duration.max(0) as u64,
                entries: Vec::new(),
                offset: 0,
            });
        }
    }

    /// mxf_compute_edit_units_per_packet(): group small clip-wrapped PCM edit
    /// units so one packet carries a whole audio frame, and record how many
    /// bytes one packet spans (index EditUnitByteCount, else PCM sample size).
    fn compute_edit_units_per_packet(&mut self) {
        for i in 0..self.tracks.len() {
            let index_sid = self.tracks[i].index_sid;
            let mut segs = self.segments.iter().filter(|s| s.index_sid == index_sid);
            let first = segs.next();
            let nb_segments = usize::from(first.is_some()) + segs.count();
            let eubc = first.map(|s| s.edit_unit_byte_count).unwrap_or(0);
            let track = &mut self.tracks[i];
            track.edit_units_per_packet = 1;
            track.packet_bytes = 0;
            if track.wrapping != Wrapping::Clip {
                continue;
            }
            if nb_segments == 1
                && eubc < 32
                && track.media_type == MediaType::Audio
                && is_pcm_codec(track.codec_id)
                && track.bytes_per_unit > 0
                && track.bytes_per_unit < 32
            {
                track.edit_units_per_packet =
                    (i64::from(track.edit_rate.num) / i64::from(track.edit_rate.den) / 25).max(1);
            }
            let unit = if eubc > 0 {
                u64::from(eubc)
            } else {
                track.bytes_per_unit.max(0) as u64
            };
            if unit > 0 {
                track.packet_bytes = unit.saturating_mul(track.edit_units_per_packet.max(1) as u64);
            }
        }
    }

    /// mxf_absolute_bodysid_offset(): absolute file offset of an essence
    /// container offset within a BodySID.
    fn absolute_bodysid_offset(
        &self,
        body_sid: u32,
        offset: u64,
        partition_out: &mut Option<usize>,
    ) -> Result<u64> {
        let n = self.partitions.len() as i64;
        let mut a: i64 = -1;
        let mut b: i64 = n;
        while b - a > 1 {
            let m0 = (a + b) >> 1;
            let mut m = m0;
            while m < b && self.partitions[m as usize].body_sid != body_sid {
                m += 1;
            }
            if m < b && self.partitions[m as usize].body_offset <= offset {
                a = m;
            } else {
                b = m0;
            }
        }
        if a >= 0 {
            let p = &self.partitions[a as usize];
            if p.first_essence.is_some()
                && (p.essence_length == 0 || p.essence_length > offset - p.body_offset)
            {
                *partition_out = Some(a as usize);
                return Ok(p.essence_offset + (offset - p.body_offset));
            }
        }
        Err(Error::InvalidData)
    }

    /// mxf_edit_unit_absolute_offset(): EditUnit -> absolute file offset.
    fn edit_unit_absolute_offset(
        &self,
        index_sid: u32,
        edit_unit: i64,
        edit_rate: Rational,
        edit_unit_out: &mut i64,
        offset_out: &mut i64,
        partition_out: &mut Option<usize>,
    ) -> Result<()> {
        let segs: Vec<&IndexSegment> = self
            .segments
            .iter()
            .filter(|s| s.index_sid == index_sid)
            .collect();
        if segs.is_empty() {
            return Err(Error::InvalidData);
        }
        let first = segs[0];
        let last = segs[segs.len() - 1];
        let mut edit_unit = rescale_q(edit_unit, first.index_edit_rate, edit_rate);
        let index_end = last
            .index_start_position
            .saturating_add(last.index_duration)
            .min(i64::MAX as u64) as i64;
        edit_unit = edit_unit
            .min(index_end)
            .max(first.index_start_position.min(i64::MAX as u64) as i64);
        if edit_unit < 0 {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let index_duration = index_end - first.index_start_position as i64;
        let mut i: i64 = 0;
        if index_duration > 0 && edit_unit <= i64::MAX / segs.len() as i64 {
            i = (segs.len() as i64 * edit_unit / index_duration).clamp(0, segs.len() as i64 - 1);
        }
        let mut dir: i64 = 0;
        while i >= 0 && i < segs.len() as i64 {
            let s = segs[i as usize];
            let start = s.index_start_position.min(i64::MAX as u64) as i64;
            let duration = s.index_duration.min(i64::MAX as u64) as i64;
            if start <= edit_unit && edit_unit < start.saturating_add(duration) {
                let mut index = edit_unit - start;
                let mut offset_temp: i64 = s.offset.min(i64::MAX as u64) as i64;
                if s.edit_unit_byte_count != 0 {
                    offset_temp = offset_temp
                        .checked_add(i64::from(s.edit_unit_byte_count).saturating_mul(index))
                        .ok_or(Error::InvalidData)?;
                } else {
                    if s.entries.len() as i64 == 2 * duration + 1 {
                        index *= 2; // Avid index
                    }
                    if index < 0 || index >= s.entries.len() as i64 {
                        return Err(Error::InvalidData);
                    }
                    offset_temp =
                        s.entries[index as usize].stream_offset.min(i64::MAX as u64) as i64;
                }
                *edit_unit_out = rescale_q(edit_unit, edit_rate, s.index_edit_rate);
                if offset_temp < 0 {
                    return Err(Error::InvalidData);
                }
                *offset_out =
                    self.absolute_bodysid_offset(s.body_sid, offset_temp as u64, partition_out)?
                        as i64;
                return Ok(());
            } else if dir == 0 {
                dir = if edit_unit < start { -1 } else { 1 };
            }
            i += dir;
        }
        debug!(index_sid, edit_unit, "failed to map EditUnit to an offset");
        Err(Error::InvalidData)
    }

    /// mxf_get_next_track_edit_unit(): smallest edit unit whose absolute
    /// offset is >= current_offset.
    fn get_next_track_edit_unit(&self, track_index: usize, current_offset: i64) -> Result<i64> {
        let track = &self.tracks[track_index];
        if track.index_sid == 0 || track.original_duration <= 0 {
            return Err(Error::InvalidData);
        }
        let mut a: i64 = -1;
        let mut b: i64 = track.original_duration;
        while b - 1 > a {
            let m = (((a as u64).wrapping_add(b as u64)) >> 1) as i64;
            let mut eu = 0i64;
            let mut off = 0i64;
            let mut part = None;
            self.edit_unit_absolute_offset(
                track.index_sid,
                m,
                track.edit_rate,
                &mut eu,
                &mut off,
                &mut part,
            )?;
            if off < current_offset {
                a = m;
            } else {
                b = m;
            }
        }
        Ok(b)
    }

    /// mxf_compute_sample_count(): edit unit -> sample count for a stream.
    fn compute_sample_count(&self, track_index: usize, edit_unit: i64) -> i64 {
        let track = &self.tracks[track_index];
        if track.media_type != MediaType::Audio {
            return edit_unit;
        }
        rescale_q(edit_unit, track.stream_time_base.invert(), track.edit_rate)
    }

    /// ff_index_search_timestamp() over the fake index built from IndexPTSes.
    fn index_search_timestamp(pt: &IndexPtes, wanted: i64, flags: SeekFlags) -> Result<usize> {
        let nb = pt.ptses.len() as i64;
        let mut a: i64 = -1;
        let mut b: i64 = nb;
        while b - a > 1 {
            let m = (a + b) >> 1;
            if m >= wanted {
                b = m;
            } else {
                a = m;
            }
        }
        let backward = flags.contains(SeekFlags::BACKWARD);
        let mut m = if backward { a } else { b };
        if !flags.contains(SeekFlags::ANY) {
            while m >= 0
                && m < nb
                && !pt
                    .display_key_flags
                    .get(m as usize)
                    .copied()
                    .unwrap_or(false)
            {
                m += if backward { -1 } else { 1 };
            }
        }
        if m < 0 || m >= nb {
            return Err(Error::InvalidData);
        }
        Ok(m as usize)
    }

    /// Index-table driven seek, ported from mxf_read_seek().
    fn seek_with_index(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        mut sample_time: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if stream_index >= self.tracks.len() || !io.is_seekable() {
            return Err(Error::InvalidData);
        }
        let mut st = stream_index;
        if self.tracks[st].media_type == MediaType::Audio {
            sample_time = rescale_q(
                sample_time,
                self.tracks[st].stream_time_base,
                self.tracks[st].edit_rate.invert(),
            );
        }
        if self.segments.is_empty() {
            // FFmpeg falls back to a rudimentary byte seek based on
            // AVFormatContext.bit_rate, which this demuxer does not know.
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let first_index_sid = self.segments[0].index_sid;
        if self.tracks[st].index_sid != first_index_sid {
            let mut remapped = None;
            for i in 0..self.tracks.len() {
                if self.tracks[i].index_sid == first_index_sid {
                    sample_time = rescale_q(
                        sample_time,
                        self.tracks[i].edit_rate,
                        self.tracks[st].edit_rate,
                    );
                    remapped = Some(i);
                    break;
                }
            }
            match remapped {
                Some(i) => st = i,
                None => return Err(Error::InvalidData),
            }
        }
        sample_time = sample_time.max(0);
        let pt = self.tracks[st].ptses.clone();
        if let Some(pt) = &pt {
            if !flags.contains(SeekFlags::ANY)
                && flags.contains(SeekFlags::BACKWARD)
                && pt.ptses.first().copied().unwrap_or(NOPTS_VALUE) != NOPTS_VALUE
            {
                let pts0 = pt.ptses[0];
                if sample_time < pts0
                    && pt
                        .display_key_flags
                        .get(pts0 as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    sample_time = pts0;
                }
            }
            sample_time = Self::index_search_timestamp(pt, sample_time, flags)? as i64;
            if let Some(&o) = pt.offsets.get(sample_time as usize) {
                sample_time += i64::from(o);
            }
        } else {
            // No IndexEntryArray (one or more CBR segments): don't seek past
            // the end.
            sample_time = sample_time.min(self.tracks[st].original_duration - 1);
        }

        let mut edit_unit = 0i64;
        let mut seekpos = 0i64;
        let mut partition = None;
        self.edit_unit_absolute_offset(
            first_index_sid,
            sample_time,
            self.tracks[st].edit_rate,
            &mut edit_unit,
            &mut seekpos,
            &mut partition,
        )?;
        sample_time = edit_unit;

        for i in 0..self.tracks.len() {
            if !self.tracks[i].active {
                continue;
            }
            let track_edit_unit = if i == st {
                sample_time
            } else {
                self.get_next_track_edit_unit(i, seekpos)
                    .unwrap_or(sample_time)
            };
            self.tracks[i].counter = self.compute_sample_count(i, track_edit_unit);
        }

        self.current_klv_remaining = 0;
        self.current_klv_stream = None;
        if self.tracks[st].wrapping == Wrapping::Clip
            && let Some(pi) = partition
            && let Some(klv) = self.partitions[pi].first_essence.clone()
        {
            let next = klv.next as i64;
            if seekpos < next - klv.length as i64 || seekpos >= next {
                return Err(Error::InvalidData);
            }
            if let Some(si) = self.stream_index_for_klv(&klv) {
                self.current_klv_remaining = klv.next - seekpos as u64;
                self.current_klv_stream = Some(si);
            }
        }
        io.seek(seekpos as u64)?;
        trace!(seekpos, sample_time, "MXF index seek");
        Ok(())
    }

    fn resolve_timecode(&self, track: &RawSet, seq: &RawSet, metadata: &mut Metadata) {
        let mut candidates: Vec<[u8; 16]> = Vec::new();
        if let Some(uref) = track.uid16(0x4803) {
            candidates.push(uref);
        }
        candidates.extend(seq.ref_array(0x1001));
        for uref in candidates {
            let Some(tc) = self.find_set(SetKind::TimecodeComponent, &uref) else {
                continue;
            };
            let (Some(start), Some(rate16)) = (tc.u64be(0x1501), tc.u16be(0x1502)) else {
                continue;
            };
            let drop = tc.u8v(0x1503).unwrap_or(0) == 1;
            if let Some(s) = format_timecode(start, u32::from(rate16), drop) {
                metadata.set("timecode", s);
                break;
            }
        }
    }

    fn resolve_sourceclip(&self, seq: &RawSet) -> Option<RawSet> {
        for uref in seq.ref_array(0x1001) {
            if let Some(clip) = self.find_set(SetKind::SourceClip, &uref) {
                return Some(clip.clone());
            }
            if let Some(group) = self.find_set(SetKind::EssenceGroup, &uref) {
                for gref in group.ref_array(0x0501) {
                    if let Some(clip) = self.find_set(SetKind::SourceClip, &gref) {
                        return Some(clip.clone());
                    }
                }
            }
        }
        None
    }

    fn resolve_source_package(&self, clip: &RawSet) -> Option<RawSet> {
        let (ul, uid) = clip.umid(0x1101)?;
        for set in self
            .sets
            .iter()
            .filter(|s| s.kind == SetKind::SourcePackage)
        {
            if let Some((pul, puid)) = set.umid(0x4401)
                && pul == ul
                && puid == uid
            {
                return Some(set.clone());
            }
        }
        None
    }

    fn resolve_descriptor(&self, source_package: &RawSet, track_id: u32) -> Option<RawSet> {
        let dref = source_package.uid16(0x4701)?;
        if let Some(desc) = self.find_set(SetKind::Descriptor, &dref) {
            return Some(desc.clone());
        }
        let multi = self.find_set(SetKind::MultipleDescriptor, &dref)?;
        for fref in multi.ref_array(0x3f01) {
            if let Some(fd) = self.find_set(SetKind::Descriptor, &fref)
                && fd.u32be(0x3006).unwrap_or(0) == track_id
            {
                return Some(fd.clone());
            }
        }
        None
    }

    fn build_streams(&self) -> Result<BuiltStreams> {
        let mut metadata = Metadata::new();
        if let Some(op) = self.op_ul {
            metadata.set("operational_pattern_ul", format_op_ul(&op));
        }
        for set in self
            .sets
            .iter()
            .filter(|s| s.kind == SetKind::Identification)
        {
            if let Some(v) = set.utf16be(0x3c01) {
                metadata.set("company_name", v);
            }
            if let Some(v) = set.utf16be(0x3c02) {
                metadata.set("product_name", v);
            }
            if let Some(v) = set.get(0x3c03).and_then(format_version) {
                metadata.set("product_version_num", v);
            }
            if let Some(v) = set.utf16be(0x3c04) {
                metadata.set("product_version", v);
            }
            if let Some(v) = set.uid16(0x3c05) {
                metadata.set("product_uid", format_uuid(&v));
            }
            if let Some(ts) = set.u64be(0x3c06)
                && let Some(v) = mxf_timestamp_to_iso(ts)
            {
                metadata.set("modification_date", v);
            }
            if let Some(v) = set.get(0x3c07).and_then(format_version) {
                metadata.set("toolkit_version_num", v);
            }
            if let Some(v) = set.utf16be(0x3c08) {
                metadata.set("application_platform", v);
            }
            if let Some(v) = set.uid16(0x3c09) {
                metadata.set("generation_uid", format_uuid(&v));
            }
            if let Some(v) = set.uid16(0x3c0a) {
                metadata.set("uid", format_uuid(&v));
            }
        }

        let packages_refs: Vec<[u8; 16]> = self
            .find_set_kind(SetKind::ContentStorage)
            .map(|cs| cs.ref_array(0x1901))
            .unwrap_or_default();
        let essence_data_refs: Vec<[u8; 16]> = self
            .find_set_kind(SetKind::ContentStorage)
            .map(|cs| cs.ref_array(0x1902))
            .unwrap_or_default();

        let material_package: RawSet = {
            let mut found = None;
            for uref in &packages_refs {
                if let Some(p) = self.find_set(SetKind::MaterialPackage, uref) {
                    found = Some(p.clone());
                    break;
                }
            }
            match found.or_else(|| self.find_set_kind(SetKind::MaterialPackage).cloned()) {
                Some(p) => p,
                None => return Err(Error::InvalidData),
            }
        };
        if let Some((ul, uid)) = material_package.umid(0x4401) {
            metadata.set("material_package_umid", format_umid(&ul, &uid));
        }
        if let Some(name) = material_package.utf16be(0x4402)
            && !name.is_empty()
        {
            metadata.set("material_package_name", name);
        }
        for cref in material_package.ref_array(0x4406) {
            if let Some(tag) = self.find_set(SetKind::TaggedValue, &cref) {
                let (Some(name), Some(raw)) = (tag.utf16be(0x5001), tag.get(0x5003)) else {
                    continue;
                };
                if raw.len() > 17 {
                    let value = if raw[..17]
                        == [
                            0x4c, 0x00, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x06, 0x0e, 0x2b,
                            0x34, 0x01, 0x04, 0x01, 0x01,
                        ] {
                        decode_utf16le(&raw[17..])
                    } else if raw[..17]
                        == [
                            0x42, 0x01, 0x10, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x0e, 0x2b,
                            0x34, 0x01, 0x04, 0x01, 0x01,
                        ]
                    {
                        decode_utf16be(&raw[17..])
                    } else {
                        continue;
                    };
                    metadata.set(format!("comment_{name}"), value);
                }
            }
        }

        let mut streams: Vec<Stream> = Vec::new();
        let mut tracks: Vec<TrackState> = Vec::new();

        for tref in material_package.ref_array(0x4403) {
            let Some(material_track) = self.find_set(SetKind::Track, &tref).cloned() else {
                continue;
            };
            let Some(seq_ref) = material_track.uid16(0x4803) else {
                continue;
            };
            let Some(material_seq) = self.find_set(SetKind::Sequence, &seq_ref).cloned() else {
                // Timecode-only material tracks have a TimecodeComponent
                // sequence reference; still capture the timecode.
                if let Some(tc) = self.find_set(SetKind::TimecodeComponent, &seq_ref)
                    && let (Some(start), Some(rate16)) = (tc.u64be(0x1501), tc.u16be(0x1502))
                {
                    let drop = tc.u8v(0x1503).unwrap_or(0) == 1;
                    if let Some(s) = format_timecode(start, u32::from(rate16), drop) {
                        metadata.set("timecode", s);
                    }
                }
                continue;
            };
            self.resolve_timecode(&material_track, &material_seq, &mut metadata);

            let clip = self.resolve_sourceclip(&material_seq);
            let edit_rate = match material_track.rational(0x4b01) {
                Some(r) if r.num > 0 && r.den > 0 => r,
                _ => Rational::new(25, 1),
            };

            let source_package = clip.as_ref().and_then(|c| self.resolve_source_package(c));
            let source_track_id = clip.as_ref().and_then(|c| c.u32be(0x1102));
            let source_track: Option<RawSet> = source_package.as_ref().and_then(|sp| {
                let want = source_track_id.unwrap_or(0);
                sp.ref_array(0x4403)
                    .iter()
                    .filter_map(|r| self.find_set(SetKind::Track, r))
                    .find(|t| t.u32be(0x4801).unwrap_or(0) == want)
                    .cloned()
            });

            if clip.is_none() {
                continue;
            }
            let clip = clip.unwrap();
            if source_package.is_none() || source_track.is_none() {
                // mxf_add_metadata_stream() fallback: a data stream that
                // receives no packets.
                let idx = streams.len();
                let mut params = CodecParameters::new(CodecId::None, MediaType::Data);
                params.time_base = edit_rate.invert();
                let mut stream = Stream::new(idx, params);
                stream.time_base = edit_rate.invert();
                if let Some(dd) = material_seq.uid16(0x0201) {
                    let mt = data_definition_media_type(&dd);
                    stream.metadata.set("data_type", mt.to_string());
                }
                if let Some((ul, uid)) = clip.umid(0x1101) {
                    stream
                        .metadata
                        .set("file_package_umid", format_umid(&ul, &uid));
                }
                let mut tn = [0u8; 4];
                if let Some(v) = material_track.get(0x4804)
                    && v.len() >= 4
                {
                    tn.copy_from_slice(&v[..4]);
                }
                streams.push(stream);
                tracks.push(TrackState {
                    active: false,
                    track_number: tn,
                    body_sid: 0,
                    index_sid: 0,
                    edit_rate,
                    wrapping: Wrapping::Unknown,
                    intra_only: false,
                    media_type: MediaType::Data,
                    codec_id: CodecId::None,
                    sample_rate: 0,
                    counter: 0,
                    ptses: None,
                    edit_units_per_packet: 1,
                    bytes_per_unit: 0,
                    original_duration: -1,
                    stream_time_base: edit_rate.invert(),
                    stream_duration: NOPTS_VALUE,
                    packet_bytes: 0,
                });
                continue;
            }
            let source_package = source_package.unwrap();
            let source_track = source_track.unwrap();
            let Some(source_seq_ref) = source_track.uid16(0x4803) else {
                return Err(Error::InvalidData);
            };
            let Some(source_seq) = self.find_set(SetKind::Sequence, &source_seq_ref).cloned()
            else {
                return Err(Error::InvalidData);
            };
            if material_seq.uid16(0x0201) != source_seq.uid16(0x0201) {
                debug!("MXF material/source DataDefinition mismatch, skipping track");
                continue;
            }
            let s_track_id = source_track.u32be(0x4801).unwrap_or(0);
            let descriptor = self.resolve_descriptor(&source_package, s_track_id);

            let (mut body_sid, mut index_sid) = (0u32, 0u32);
            if let Some((cul, cuid)) = clip.umid(0x1101) {
                for eref in &essence_data_refs {
                    if let Some(ed) = self.find_set(SetKind::EssenceContainerData, eref)
                        && let Some((pul, puid)) = ed.umid(0x2701)
                        && pul == cul
                        && puid == cuid
                    {
                        body_sid = ed.u32be(0x3f07).unwrap_or(0);
                        index_sid = ed.u32be(0x3f06).unwrap_or(0);
                        break;
                    }
                }
            }

            let data_def = source_seq.uid16(0x0201).unwrap_or([0; 16]);
            let media_type = data_definition_media_type(&data_def);
            let escaping = descriptor.as_ref();
            let essence_codec_ul = escaping
                .and_then(|d| d.uid16(0x3201).or_else(|| d.uid16(0x3d06)))
                .unwrap_or([0; 16]);
            let codec_tag_ul = escaping.and_then(|d| d.uid16(0x3005)).unwrap_or([0; 16]);
            let container_ul = escaping.and_then(|d| d.uid16(0x3004)).unwrap_or([0; 16]);

            let mut codec_id = if essence_codec_ul != [0; 16] {
                lookup_codec_ul(&essence_codec_ul)
            } else {
                CodecId::None
            };
            if codec_id == CodecId::None && codec_tag_ul != [0; 16] {
                codec_id = lookup_codec_ul(&codec_tag_ul);
            }
            if codec_id == CodecId::None && container_ul != [0; 16] {
                let row = if media_type == MediaType::Audio {
                    lookup_container_ul(tables::SOUND_CONTAINER_ULS, &container_ul)
                } else {
                    lookup_container_ul(tables::PICTURE_CONTAINER_ULS, &container_ul)
                };
                if let Some(row) = row {
                    codec_id = row.codec_id;
                }
            }
            let intra_only = mxf_match_uid(&INTRA_ONLY_CONTAINER_UL, &container_ul, 14)
                || INTRA_ONLY_CODING_ULS
                    .iter()
                    .any(|r| mxf_match_uid(&r.uid, &essence_codec_ul, r.matching_len));

            let channels = escaping.and_then(|d| d.u32be(0x3d07)).unwrap_or(0);
            let bits_per_sample = escaping.and_then(|d| d.u32be(0x3d01)).unwrap_or(0);
            if codec_id == CodecId::PcmS16le {
                if bits_per_sample > 16 && bits_per_sample <= 24 {
                    codec_id = CodecId::PcmS24le;
                } else if bits_per_sample == 32 {
                    codec_id = CodecId::PcmS32le;
                }
            } else if codec_id == CodecId::PcmS16be {
                if bits_per_sample > 16 && bits_per_sample <= 24 {
                    codec_id = CodecId::PcmS24be;
                } else if bits_per_sample == 32 {
                    codec_id = CodecId::PcmS32be;
                }
            }

            let wrapping = wrapping_kind(&container_ul, self.op_atom);

            let clip_duration = clip.u64be(0x0202);
            let desc_duration = escaping.and_then(|d| d.u64be(0x3002));
            let duration_edit: Option<i64> = {
                let clip_d = clip_duration.filter(|v| *v != u64::MAX).map(|v| v as i64);
                let desc_d = desc_duration.filter(|v| *v != u64::MAX).map(|v| v as i64);
                match (clip_d, desc_d) {
                    (Some(c), Some(d)) => Some(c.min(d)),
                    (Some(c), None) => Some(c),
                    (None, Some(d)) => Some(d),
                    (None, None) => None,
                }
            };

            let mut params = CodecParameters::new(codec_id, media_type);
            let mut stream_tb = edit_rate.invert();
            let mut stream_duration = NOPTS_VALUE;
            let mut nb_frames = 0i64;
            let mut sample_rate = 0u32;

            match media_type {
                MediaType::Video => {
                    params.time_base = stream_tb;
                    if let Some(d) = escaping {
                        params.width = d.u32be(0x3203).unwrap_or(0);
                        params.height = d.u32be(0x3202).unwrap_or(0);
                        match d.u8v(0x320c).unwrap_or(0) {
                            1 | 4 => {
                                params.height = params.height.saturating_mul(2);
                            }
                            _ => {}
                        }
                        params.bits_per_coded_sample = d.u32be(0x3301).unwrap_or(0);
                        if codec_id == CodecId::Prores {
                            params.codec_tag = match essence_codec_ul[14] {
                                1 => u32::from_le_bytes(*b"apco"),
                                2 => u32::from_le_bytes(*b"apcs"),
                                3 => u32::from_le_bytes(*b"apcn"),
                                4 => u32::from_le_bytes(*b"apch"),
                                5 => u32::from_le_bytes(*b"ap4h"),
                                6 => u32::from_le_bytes(*b"ap4x"),
                                _ => 0,
                            };
                        }
                        if codec_id == CodecId::Rawvideo {
                            params.pixel_format = pixel_format_ul(&essence_codec_ul);
                        }
                    }
                    if let Some(dur) = duration_edit {
                        stream_duration = dur;
                        nb_frames = dur;
                    }
                }
                MediaType::Audio => {
                    if let Some(d) = escaping
                        && let Some(sr) = d.rational(0x3d03)
                        && sr.num > 0
                        && sr.den > 0
                    {
                        sample_rate = (sr.num / sr.den) as u32;
                        stream_tb = Rational::new(sr.den, sr.num);
                    }
                    if sample_rate == 0 {
                        stream_tb = Rational::new(1, 48000);
                    }
                    params.sample_rate = sample_rate;
                    params.time_base = stream_tb;
                    params.channel_layout = ChannelLayout::unspec(channels as i32);
                    params.bits_per_coded_sample = pcm_bits(codec_id);
                    params.sample_format = pcm_sample_format(codec_id);
                    if is_pcm_codec(codec_id) && channels > 0 && params.bits_per_coded_sample > 0 {
                        params.block_align = channels * params.bits_per_coded_sample / 8;
                    }
                    if let Some(dur) = duration_edit {
                        stream_duration = rescale_q(dur, edit_rate.invert(), stream_tb);
                    }
                }
                _ => {
                    params.time_base = stream_tb;
                    if let Some(dur) = duration_edit {
                        stream_duration = dur;
                    }
                }
            }

            let idx = streams.len();
            let mut stream = Stream::new(idx, params.clone());
            stream.time_base = stream_tb;
            stream.duration = stream_duration;
            stream.nb_frames = nb_frames;
            if let Some((ul, uid)) = source_package.umid(0x4401) {
                stream
                    .metadata
                    .set("file_package_umid", format_umid(&ul, &uid));
            }
            if let Some(name) = source_package.utf16be(0x4402)
                && !name.is_empty()
            {
                stream.metadata.set("file_package_name", name);
            }
            if let Some(name) = material_track.utf16be(0x4802)
                && !name.is_empty()
            {
                stream.metadata.set("track_name", name);
            }
            if let Some(orig) = material_track.u64be(0x4b02)
                && orig != 0
            {
                stream
                    .metadata
                    .set("material_track_origin", orig.to_string());
            }
            if let Some(orig) = source_track.u64be(0x4b02)
                && orig != 0
            {
                stream.metadata.set("source_track_origin", orig.to_string());
            }
            streams.push(stream);

            let mut track_number = [0u8; 4];
            if let Some(v) = source_track.get(0x4804)
                && v.len() >= 4
            {
                track_number.copy_from_slice(&v[..4]);
            }
            let bits_coded = params.bits_per_coded_sample;
            let bytes_per_unit = if media_type == MediaType::Audio
                && is_pcm_codec(codec_id)
                && channels > 0
                && bits_coded > 0
            {
                i64::from(channels) * i64::from(bits_coded) / 8
            } else {
                0
            };
            tracks.push(TrackState {
                active: true,
                track_number,
                body_sid,
                index_sid,
                edit_rate,
                wrapping,
                intra_only,
                media_type,
                codec_id,
                sample_rate,
                counter: 0,
                ptses: None,
                edit_units_per_packet: 1,
                bytes_per_unit,
                original_duration: duration_edit.unwrap_or(-1),
                stream_time_base: stream_tb,
                stream_duration,
                packet_bytes: 0,
            });
        }

        // Format duration/start in AV_TIME_BASE (microsecond) units.
        let mut duration_us: i64 = 0;
        for st in &streams {
            if st.duration != NOPTS_VALUE && st.duration > 0 {
                let us = rescale_q(st.duration, st.time_base, Rational::new(1, 1_000_000));
                if us > duration_us {
                    duration_us = us;
                }
            }
        }
        Ok(BuiltStreams {
            streams,
            tracks,
            metadata,
            duration: duration_us,
            start_time: 0,
        })
    }

    fn body_sid_at(&self, offset: u64) -> u32 {
        let mut sid = 0;
        for p in &self.partitions {
            if p.pack_ofs <= offset {
                sid = p.body_sid;
            } else {
                break;
            }
        }
        sid
    }

    fn stream_index_for_klv(&self, klv: &Klv) -> Option<usize> {
        let track_number = &klv.key[12..16];
        let body_sid = self.body_sid_at(klv.offset);
        for (i, t) in self.tracks.iter().enumerate() {
            if !t.active {
                continue;
            }
            if t.track_number == *track_number
                && (body_sid == 0 || t.body_sid == 0 || t.body_sid == body_sid)
            {
                return Some(i);
            }
        }
        // OPAtom fallback: a single active stream takes any essence KLV.
        let active: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.active)
            .map(|(i, _)| i)
            .collect();
        if active.len() == 1 {
            return Some(active[0]);
        }
        None
    }

    fn make_packet(&mut self, stream_index: usize, data: Vec<u8>, pos: i64) -> Packet {
        let track = &mut self.tracks[stream_index];
        let mut pkt = Packet::new();
        pkt.stream_index = stream_index;
        pkt.pos = pos;
        match track.media_type {
            MediaType::Video => {
                let idx = track.counter;
                // Intra-only essence (AVC-Intra, D-10): every frame is a
                // keyframe when no index table says otherwise.
                let mut is_key = idx == 0 || track.intra_only;
                if let Some(pt) = &track.ptses {
                    let uidx = usize::try_from(idx).unwrap_or(usize::MAX);
                    if uidx < pt.ptses.len() && pt.ptses[uidx] != NOPTS_VALUE {
                        pkt.pts = pt.ptses[uidx];
                        pkt.dts = idx + pt.first_dts;
                        is_key = pt.key_flags.get(uidx).copied().unwrap_or(false);
                    } else {
                        pkt.pts = idx;
                        pkt.dts = idx;
                    }
                } else {
                    pkt.pts = idx;
                    pkt.dts = idx;
                }
                pkt.duration = 1;
                track.counter += 1;
                if is_key {
                    pkt.flags |= PacketFlags::KEY;
                }
            }
            MediaType::Audio => {
                let samples: i64 = if track.bytes_per_unit > 0 {
                    data.len() as i64 / track.bytes_per_unit
                } else if track.codec_id == CodecId::Aac {
                    1024
                } else if track.codec_id == CodecId::Mp2 || track.codec_id == CodecId::Mp1 {
                    1152
                } else if track.sample_rate > 0 && track.edit_rate.num > 0 {
                    i64::from(track.sample_rate) * i64::from(track.edit_rate.den)
                        / i64::from(track.edit_rate.num)
                } else {
                    0
                };
                pkt.pts = track.counter;
                pkt.dts = track.counter;
                pkt.duration = samples;
                track.counter += samples;
                pkt.flags |= PacketFlags::KEY;
            }
            _ => {
                pkt.pts = track.counter;
                pkt.dts = track.counter;
                pkt.duration = 1;
                track.counter += 1;
            }
        }
        pkt.data = Buffer::from_slice(&data);
        pkt
    }
}

impl Demuxer for MxfDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        self.file_size = io.size().unwrap_or(0);
        // mxf_read_sync() for the 14-byte header partition pack key.
        const SYNC_KEY: [u8; 14] = [
            0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x02,
        ];
        let mut i: i64 = 0;
        loop {
            let b = match io.read_u8() {
                Ok(v) => v,
                Err(_) => return Err(Error::InvalidData),
            };
            if b == SYNC_KEY[0] {
                i = 0;
            } else if b != SYNC_KEY[i as usize] {
                i = -1;
            }
            i += 1;
            if i >= 14 {
                break;
            }
        }
        let pos = io.tell()?;
        if pos < 14 {
            return Err(Error::InvalidData);
        }
        io.seek(pos - 14)?;
        self.run_in = io.tell()?;
        if self.run_in > RUN_IN_MAX {
            return Err(Error::InvalidData);
        }

        self.read_random_index_pack(io);
        if io.is_seekable() {
            io.seek(self.run_in)?;
        }

        let mut essence_offset: u64 = 0;
        for _ in 0..1_000_000 {
            let klv = match self.read_klv(io) {
                Ok(k) => k,
                Err(e) => {
                    trace!(error = ?e, "MXF header KLV read failed, stopping");
                    break;
                }
            };
            if klv.key == RIP_KEY {
                break;
            }
            if is_essence_key(&klv.key) || is_system_item_key(&klv.key) {
                if self.current_partition.is_none() {
                    return Err(Error::InvalidData);
                }
                if let Some(pi) = self.current_partition
                    && self.partitions[pi].first_essence.is_none()
                {
                    self.partitions[pi].first_essence = Some(klv.clone());
                }
                if essence_offset == 0 {
                    essence_offset = klv.offset;
                    self.essence_offset = klv.offset;
                }
                if is_essence_key(&klv.key) {
                    break;
                }
                // System items precede essence in a body partition; keep
                // scanning for the first essence KLV, but remember this
                // position as the packet-reading start (essence_offset).
                Self::seek_forward(io, klv.next)?;
                continue;
            }
            if self.process_metadata_klv(io, &klv).is_err() {
                // Partition pack mismatches etc. are fatal in FFmpeg.
                if is_partition_pack_key(&klv.key) && klv.key[13] == 2 && self.partitions.is_empty()
                {
                    return Err(Error::InvalidData);
                }
                // Otherwise skip this KLV and keep going.
                Self::seek_forward(io, klv.next)?;
            }
        }
        if essence_offset == 0 {
            return Err(Error::InvalidData);
        }

        self.parse_footer_index(io)?;
        self.segments = self.segments_from_sets();

        let built = self.build_streams()?;
        let streams = built.streams;
        let tracks = built.tracks;
        let metadata = built.metadata;
        let duration = built.duration;
        let start_time = built.start_time;
        self.tracks = tracks;
        self.handle_missing_index_segments();
        for i in 0..self.tracks.len() {
            let index_sid = self.tracks[i].index_sid;
            if index_sid != 0 {
                self.tracks[i].ptses = Self::compute_ptses(&self.segments, index_sid);
            }
        }
        self.compute_index_offsets();
        self.compute_essence_containers();
        self.compute_edit_units_per_packet();
        self.header_read = true;
        io.seek(self.essence_offset)?;
        trace!(
            streams = self.tracks.len(),
            essence_offset = self.essence_offset,
            "MXF header read"
        );
        Ok(DemuxerHeader {
            streams,
            metadata,
            duration,
            start_time,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        loop {
            if self.current_klv_remaining > 0 {
                let stream_index = self.current_klv_stream.ok_or(Error::InvalidData)?;
                let track = &self.tracks[stream_index];
                let chunk = if track.packet_bytes > 0 {
                    track.packet_bytes.min(self.current_klv_remaining)
                } else {
                    self.current_klv_remaining
                };
                let pos = io.tell()? as i64;
                let data = io.read_up_to(chunk as usize)?;
                if data.is_empty() {
                    self.current_klv_remaining = 0;
                    self.current_klv_stream = None;
                    return Err(Error::Eof);
                }
                self.current_klv_remaining -= data.len() as u64;
                if self.current_klv_remaining == 0 {
                    self.current_klv_stream = None;
                }
                return Ok(self.make_packet(stream_index, data, pos));
            }

            let klv = self.read_klv(io)?;
            if klv.key == RIP_KEY {
                return Err(Error::Eof);
            }
            if is_essence_key(&klv.key) {
                let Some(stream_index) = self.stream_index_for_klv(&klv) else {
                    Self::seek_forward(io, klv.next)?;
                    continue;
                };
                let track = &self.tracks[stream_index];
                if track.wrapping == Wrapping::Clip && track.packet_bytes > 0 {
                    self.current_klv_remaining = klv.length;
                    self.current_klv_stream = Some(stream_index);
                    continue;
                }
                if klv.length > (256 << 20) {
                    return Err(Error::InvalidData);
                }
                let data = io.read_up_to(klv.length as usize)?;
                if data.is_empty() {
                    return Err(Error::Eof);
                }
                let consumed = data.len() as u64;
                if consumed < klv.length {
                    Self::seek_forward(io, klv.next)?;
                }
                return Ok(self.make_packet(stream_index, data, klv.offset as i64));
            }
            Self::seek_forward(io, klv.next)?;
        }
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
        self.seek_with_index(io, stream_index, timestamp, flags)
    }
}

struct MxfDemuxerFactory;

impl DemuxerFactory for MxfDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mxf",
            long_name: "MXF (Material eXchange Format)",
            extensions: "mxf",
            mime_types: "application/mxf",
            flags: InputFormatFlags::from_bits_truncate(
                InputFormatFlags::SEEK_TO_PTS.bits() | InputFormatFlags::NOGENSEARCH.bits(),
            ),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() < 14 {
            return 0;
        }
        let mut i = 0usize;
        while i + 14 <= buf.len() {
            if buf[i..i + 13] == HEADER_PARTITION_PREFIX && (2..=4).contains(&buf[i + 13]) {
                return if i == 0 {
                    PROBE_SCORE_MAX
                } else {
                    PROBE_SCORE_MAX - 1
                };
            }
            i += 1;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(MxfDemuxer::new()))
    }
}

inventory::submit!(&MxfDemuxerFactory as &dyn DemuxerFactory);
