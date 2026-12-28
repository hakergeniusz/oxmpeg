// MP4 demuxer implementation.
//
// Reads standard (non-fragmented) MP4/M4A/M4V files with H.264 video and/or
// AAC audio. Builds a flat per-sample index at header time for O(1) packet
// reads and efficient seeking.
//
// Reference: ISO 14496-12 (ISOBMFF), ISO 14496-14 (MP4 file format).

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::color_primaries::ColorPrimaries;
use oxmpeg_core::color_trc::ColorTransferCharacteristic;
use oxmpeg_core::disposition::Disposition;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags,
    Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::boxes;
use crate::metadata::{TagKind, tag_info};

// ---------------------------------------------------------------------------
// Sample index
// ---------------------------------------------------------------------------

/// Pre-computed per-sample entry for O(1) packet reads.
#[derive(Clone, Copy)]
struct SampleEntry {
    /// Byte offset in the file.
    offset: u64,
    /// Byte length of the sample.
    size: u32,
    /// Decode timestamp in media timescale.
    dts: i64,
    /// Composition time offset (PTS = DTS + cts_offset).
    cts_offset: i32,
    /// Sample duration in media timescale.
    duration: u32,
    /// Whether this sample is a sync (keyframe) sample.
    is_keyframe: bool,
    /// Whether this sample is disposable, from sdtp (FFmpeg's
    /// AV_PKT_FLAG_DISPOSABLE when sample_is_depended_on is NO).
    is_disposable: bool,
    /// 1-based sample description index from stsc (0 when unknown).
    stsd_index: u32,
    /// Decoded samples to drop from the start of this packet, from the edit
    /// list (FFmpeg's AV_PKT_DATA_SKIP_SAMPLES priming trim).
    trim_start: u32,
    /// Decoded samples to drop from the end of this packet, from the edit
    /// list (FFmpeg's AV_PKT_DATA_SKIP_SAMPLES discard padding).
    trim_end: u32,
}

/// Sample table boxes of one track, as parsed from `stbl`.
struct SampleTables<'a> {
    stts: &'a [(u32, u32)],
    stsc: &'a [(u32, u32, u32)],
    fixed_sample_size: u32,
    sample_sizes: &'a [u32],
    chunk_offsets: &'a [u64],
    sync_samples: &'a [u32],
    /// Whether an stss box was present (FFmpeg's `keyframe_absent` is set
    /// when it exists but has no entries).
    stss_present: bool,
    partial_sync_samples: &'a [u32],
    ctts: &'a [(u32, i32)],
    sdtp: &'a [u8],
}

/// DTS shift implied by negative composition offsets.
///
/// FFmpeg's mov_read_ctts() calls mov_update_dts_shift(sc, duration) only when
/// `i + 2 < entries`, so the last two ctts *runs* (not samples) are excluded.
/// The shift is `max(-duration)` over those runs and moves the whole DTS
/// timeline back so that DTS stays <= PTS (libavformat/mov.c).
fn ctts_dts_shift(ctts: &[(u32, i32)]) -> i64 {
    let mut shift = 0i64;
    for (i, &(_, offset)) in ctts.iter().enumerate() {
        if i + 2 < ctts.len() && offset < 0 {
            shift = shift.max(-i64::from(offset));
        }
    }
    shift
}

/// Build the flat sample index from the parsed sample table boxes.
///
/// Combines stts (time-to-sample), stsc (sample-to-chunk), stsz (sample sizes),
/// stco/co64 (chunk offsets), stss (sync samples), ctts (composition offsets)
/// and sdtp (sample dependencies) into a single Vec<SampleEntry>.
/// `cslg` is passed so that a positive composition-to-dts shift is applied
/// once, by apply_cslg_shift(), rather than twice.
fn build_sample_index(tables: &SampleTables, cslg: Option<&boxes::Cslg>) -> Vec<SampleEntry> {
    let SampleTables {
        stts,
        stsc,
        fixed_sample_size,
        sample_sizes,
        chunk_offsets,
        sync_samples,
        stss_present,
        partial_sync_samples,
        ctts,
        sdtp,
    } = *tables;
    // Count total samples from stts
    let total_samples: u64 = stts.iter().map(|&(count, _)| count as u64).sum();
    let total_samples = total_samples as usize;
    if total_samples == 0 {
        return Vec::new();
    }

    let mut samples = Vec::with_capacity(total_samples);

    // Step 1: Expand stts → cumulative DTS and duration per sample
    let mut dts: i64 = 0;
    for &(count, delta) in stts {
        for _ in 0..count {
            samples.push(SampleEntry {
                offset: 0,
                size: 0,
                dts,
                cts_offset: 0,
                duration: delta,
                is_keyframe: false,
                is_disposable: false,
                stsd_index: 0,
                trim_start: 0,
                trim_end: 0,
            });
            dts += delta as i64;
        }
    }

    // Step 2: Expand ctts → composition time offsets. FFmpeg's
    // mov_build_index() applies `current_dts -= sc->dts_shift` to all samples,
    // and mov_finalize_packet() computes
    // `pts = dts + sc->dts_shift + ctts.offset`, so adding the shift back to
    // each ctts offset leaves PTS unchanged. Samples past the ctts runs get no
    // offset and keep a PTS equal to their shifted DTS, exactly like FFmpeg.
    //
    // When cslg carries a positive composition_to_dts_shift, apply_cslg_shift()
    // applies that baseline shift to the whole timeline. Deriving the shift
    // from ctts as well would double-shift DTS (libavformat/mov.c).
    let cslg_shift = cslg.map(|c| c.composition_to_dts_shift).unwrap_or(0);
    let dts_shift = if cslg_shift > 0 {
        0
    } else {
        ctts_dts_shift(ctts)
    };
    // mov_update_dts_shift() clamps the shift for INT_MIN offsets to INT_MAX.
    let dts_shift_i32 = i32::try_from(dts_shift).unwrap_or(i32::MAX);
    if !ctts.is_empty() {
        let mut sample_idx = 0;
        for &(count, offset) in ctts {
            for _ in 0..count {
                if sample_idx < samples.len() {
                    samples[sample_idx].cts_offset = offset.saturating_add(dts_shift_i32);
                    sample_idx += 1;
                }
            }
        }
    }

    // Step 2b: negative composition offsets mean DTS has to start before the
    // first sample so that DTS stays <= PTS.
    if dts_shift > 0 {
        for sample in &mut samples {
            sample.dts = sample.dts.saturating_sub(dts_shift);
        }
    }

    // Step 3: Compute file offsets via stsc + stco + stsz
    //
    // stsc entries are (first_chunk_1indexed, samples_per_chunk, desc_index).
    // They define ranges: entry[i] applies from first_chunk[i] to first_chunk[i+1]-1
    // (or to the last chunk for the final entry).
    let mut sample_idx: usize = 0;

    for (chunk_idx, &chunk_offset) in chunk_offsets.iter().enumerate() {
        let chunk_1indexed = chunk_idx as u32 + 1;

        // Find which stsc entry applies to this chunk.
        // The last entry whose first_chunk <= chunk_1indexed wins.
        let mut samples_in_chunk = 0u32;
        let mut stsd_index = 0u32;
        for entry in stsc.iter().rev() {
            if entry.0 <= chunk_1indexed {
                samples_in_chunk = entry.1;
                stsd_index = entry.2;
                break;
            }
        }

        let mut offset_in_chunk: u64 = 0;
        for _ in 0..samples_in_chunk {
            if sample_idx >= samples.len() {
                break;
            }
            let size = if fixed_sample_size > 0 {
                fixed_sample_size
            } else if sample_idx < sample_sizes.len() {
                sample_sizes[sample_idx]
            } else {
                0
            };
            samples[sample_idx].offset = chunk_offset + offset_in_chunk;
            samples[sample_idx].size = size;
            samples[sample_idx].stsd_index = stsd_index;
            offset_in_chunk += size as u64;
            sample_idx += 1;
        }
    }

    // Step 4: Mark keyframes from stss, mirroring mov_build_index() in
    // FFmpeg's mov.c. Entries are 1-indexed, but a table whose first entry is
    // 0 is treated as 0-indexed (`key_off`), and the cursor advances only when
    // an entry matches, so a malformed unsorted table marks the same samples
    // FFmpeg would. If stss is absent (or present but empty), every sample is
    // a sync sample (ISO/IEC 14496-12 8.6.6).
    if sync_samples.is_empty() {
        for s in &mut samples {
            s.is_keyframe = true;
        }
    } else {
        let key_off = usize::from(sync_samples[0] > 0);
        let mut stss_index = 0;
        for (i, s) in samples.iter_mut().enumerate() {
            if i + key_off == sync_samples[stss_index] as usize {
                s.is_keyframe = true;
                if stss_index + 1 < sync_samples.len() {
                    stss_index += 1;
                }
            }
        }
    }

    // Step 4b: Mark partial sync samples from stps, mirroring the combined
    // stss/stps pass in mov_build_index() (FFmpeg's mov.c). stps lists random
    // access points of open GOPs: FFmpeg's index marks them AVINDEX_KEYFRAME
    // too, without a separate partial flag, so they become KEY packets as
    // well. The two tables share the 1-based offset `key_off` (a table whose
    // first entry is 0 is treated as 0-indexed), and each cursor only
    // advances when an entry matches.
    if !partial_sync_samples.is_empty() {
        // Recompute the keyframe marks from both tables so the combined
        // cursor semantics match FFmpeg regardless of the stss pass above.
        for s in &mut samples {
            s.is_keyframe = false;
        }
        let key_off = if sync_samples.first().is_some_and(|&e| e > 0)
            || partial_sync_samples.first().is_some_and(|&e| e > 0)
        {
            1
        } else {
            0
        };
        // mov_read_stss() sets keyframe_absent only for a present-but-empty
        // stss; an absent stss leaves it 0 and the stss branch below then
        // matches every sample.
        let keyframe_absent = stss_present && sync_samples.is_empty();
        let mut stss_index = 0usize;
        let mut stps_index = 0usize;
        for (i, s) in samples.iter_mut().enumerate() {
            let sample_1indexed = i + key_off;
            if !keyframe_absent
                && (sync_samples.is_empty() || sample_1indexed == sync_samples[stss_index] as usize)
            {
                s.is_keyframe = true;
                if stss_index + 1 < sync_samples.len() {
                    stss_index += 1;
                }
            } else if sample_1indexed == partial_sync_samples[stps_index] as usize {
                s.is_keyframe = true;
                if stps_index + 1 < partial_sync_samples.len() {
                    stps_index += 1;
                }
            }
        }
    }

    // Step 5: Mark disposable samples from sdtp. FFmpeg's mov_read_packet()
    // sets AV_PKT_FLAG_DISPOSABLE when sample_is_depended_on is NO; sdtp may
    // be shorter than the sample table, so only covered samples are marked.
    for (i, s) in samples.iter_mut().enumerate() {
        if let Some(&flags) = sdtp.get(i) {
            let is_depended_on = (flags >> 2) & 0x3;
            s.is_disposable = is_depended_on == boxes::SDTP_DEPENDENCY_NO;
        }
    }

    samples
}

/// Use the `cslg` summary as a decode-timeline baseline hint: move DTS back by
/// the composition-to-decode shift and add the same amount to every
/// composition offset. Composition times (`dts + cts_offset`) are unchanged,
/// but the offsets become non-negative and DTS starts at `-shift`, matching
/// FFmpeg's `dts_shift` handling of negative `ctts` values in
/// `mov_build_index()` (mov.c). Only a positive shift is applied; a missing or
/// zero-shift `cslg` leaves the sample table untouched.
fn apply_cslg_shift(samples: &mut [SampleEntry], cslg: Option<&boxes::Cslg>) {
    let Some(cslg) = cslg else { return };
    let shift = cslg.composition_to_dts_shift;
    if shift <= 0 {
        return;
    }
    let shift_i32 = i32::try_from(shift).unwrap_or(i32::MAX);
    for sample in samples {
        sample.dts = sample.dts.saturating_sub(shift);
        sample.cts_offset = sample.cts_offset.saturating_add(shift_i32);
    }
}

// ---------------------------------------------------------------------------
// Track parsing state (temporary, used during read_header)
// ---------------------------------------------------------------------------

/// One `tfra` entry of the `mfra` index (ISO 14496-12 8.16.6): the earliest
/// presentation time of a fragment and the file offset of its `moof`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MfraEntry {
    time: u64,
    moof_offset: u64,
}

/// One `sidx` entry of the segment index (ISO 14496-12 8.16.3): the earliest
/// presentation time of a fragment and the absolute file offset of its `moof`,
/// plus the fragment's size, duration and whether it starts with a SAP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SidxEntry {
    time: u64,
    moof_offset: u64,
    size: u32,
    duration: u32,
    starts_with_sap: bool,
}

struct TrackParseState {
    handler_type: [u8; 4],
    /// Track ID from tkhd, referenced by `tref` boxes.
    track_id: u32,
    /// Track IDs referenced by this track's `tref/chap` box. The referenced
    /// track carries the QuickTime chapter titles as text samples.
    tref_chap: Vec<u32>,
    /// Track IDs referenced by this track's `tref/tmcd` box. The referenced
    /// track carries the QuickTime timecode.
    tref_tmcd: Vec<u32>,
    /// Index of the stream this track became, if it was exposed.
    stream_index: Option<usize>,
    /// Timecode fields of a `tmcd` sample entry, if this is a timecode track.
    tmcd: Option<TmcdInfo>,
    timescale: u32,
    duration: u64,
    width: u32,
    height: u32,
    /// Every sample description of the track, in stsd order.
    stsd_entries: Vec<boxes::StsdEntry>,
    stts: Vec<(u32, u32)>,
    stsc: Vec<(u32, u32, u32)>,
    fixed_sample_size: u32,
    sample_sizes: Vec<u32>,
    chunk_offsets: Vec<u64>,
    sync_samples: Vec<u32>,
    /// Whether an stss box was seen (an empty stss is not the same as none).
    stss_present: bool,
    /// Partial sync samples from stps (1-indexed, as stored in the box).
    partial_sync_samples: Vec<u32>,
    ctts: Vec<(u32, i32)>,
    /// Composition-to-decode summary from cslg, when present.
    cslg: Option<boxes::Cslg>,
    /// Per-sample dependency bytes from sdtp, in sample order.
    sdtp: Vec<u8>,
    /// Edit list entries from `edts/elst`, if present.
    elst: Vec<boxes::ElstEntry>,
    /// ISO 639-2/T language from `mdhd`, if specified.
    language: Option<String>,
    /// Track title from `trak/udta/name` (FFmpeg writes the stream title
    /// there; its demuxer exposes the atom as `name`).
    title: Option<String>,
    /// `creation_time` from `mdhd`, converted to ISO-8601 (`None` when
    /// absent or zero).
    creation_time: Option<String>,
    /// Samples collected from `moof` fragments, appended after the moov ones.
    frag_samples: Vec<SampleEntry>,
    /// Random access index entries from the file-level `mfra`, if present.
    mfra_entries: Vec<MfraEntry>,
    /// Segment index entries from `sidx`, if present (per track, keyed by
    /// `reference_ID` == track ID).
    sidx_entries: Vec<SidxEntry>,
}

impl TrackParseState {
    fn new() -> Self {
        Self {
            handler_type: [0; 4],
            track_id: 0,
            tref_chap: Vec::new(),
            tref_tmcd: Vec::new(),
            stream_index: None,
            tmcd: None,
            timescale: 0,
            duration: 0,
            width: 0,
            height: 0,
            stsd_entries: Vec::new(),
            stts: Vec::new(),
            stsc: Vec::new(),
            fixed_sample_size: 0,
            sample_sizes: Vec::new(),
            chunk_offsets: Vec::new(),
            sync_samples: Vec::new(),
            stss_present: false,
            partial_sync_samples: Vec::new(),
            ctts: Vec::new(),
            cslg: None,
            sdtp: Vec::new(),
            elst: Vec::new(),
            language: None,
            title: None,
            creation_time: None,
            frag_samples: Vec::new(),
            mfra_entries: Vec::new(),
            sidx_entries: Vec::new(),
        }
    }

    fn is_video(&self) -> bool {
        &self.handler_type == b"vide"
    }

    /// The sample table boxes collected for this track.
    fn sample_tables(&self) -> SampleTables<'_> {
        SampleTables {
            stts: &self.stts,
            stsc: &self.stsc,
            fixed_sample_size: self.fixed_sample_size,
            sample_sizes: &self.sample_sizes,
            chunk_offsets: &self.chunk_offsets,
            sync_samples: &self.sync_samples,
            stss_present: self.stss_present,
            partial_sync_samples: &self.partial_sync_samples,
            ctts: &self.ctts,
            sdtp: &self.sdtp,
        }
    }

    /// DTS of the end of the moov-provided sample table (0 when empty).
    /// Fragments with no `tfdt` continue the decode time from this point.
    fn initial_samples_end_dts(&self) -> i64 {
        self.stts
            .iter()
            .map(|&(count, delta)| count as i64 * delta as i64)
            .sum()
    }

    /// Number of samples in the moov-provided sample table.
    fn initial_sample_count(&self) -> u64 {
        self.stts
            .iter()
            .map(|&(count, _delta)| u64::from(count))
            .sum()
    }

    fn is_audio(&self) -> bool {
        &self.handler_type == b"soun"
    }

    /// Subtitle handler types FFmpeg's movenc writes for tx3g tracks
    /// (`sbtl`, see `mov_write_hdlr_tag()` in movenc.c) and for generic
    /// subtitle tracks (`text`).
    fn is_subtitle(&self) -> bool {
        &self.handler_type == b"sbtl" || &self.handler_type == b"text"
    }
}

/// Fields of a `tmcd` sample entry needed to decode its timecode sample
/// (`mov_parse_stsd_data()` in mov.c). They live in the entry extradata,
/// which starts after the 6-byte reserved field and the data-reference index.
#[derive(Debug, Clone, Copy)]
struct TmcdInfo {
    /// Timecode flags: 1 = drop frame, 2 = 24-hour max, 4 = allow negative.
    flags: u32,
    timescale: u32,
    frame_duration: u32,
    nb_frames: u8,
}

impl TmcdInfo {
    fn from_extradata(data: &[u8]) -> Option<Self> {
        if data.len() < 17 {
            return None;
        }
        Some(Self {
            flags: u32::from_be_bytes(data[4..8].try_into().ok()?),
            timescale: u32::from_be_bytes(data[8..12].try_into().ok()?),
            frame_duration: u32::from_be_bytes(data[12..16].try_into().ok()?),
            nb_frames: data[16],
        })
    }

    /// Frame rate the sample entry describes: timescale / frame_duration.
    fn rate(&self) -> Rational {
        Rational::new(self.timescale as i32, self.frame_duration as i32)
    }
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct Mp4TrackState {
    stream_index: usize,
    samples: Vec<SampleEntry>,
    current_sample: usize,
    timescale: u32,
    /// Per-description extradata, indexed by `SampleEntry::stsd_index - 1`.
    stsd_entries: Vec<boxes::StsdEntry>,
    /// Description index used by the last emitted sample (FFmpeg's
    /// `MOVStreamContext::last_stsd_index`).
    last_stsd_index: usize,
    /// Random access index entries from the file-level `mfra`, if present.
    mfra_entries: Vec<MfraEntry>,
    /// 1-based partial sync sample indices from stps, as stored in the box.
    partial_sync_samples: Vec<u32>,
    /// Segment index entries from `sidx`, if present (per track, keyed by
    /// `reference_ID` == track ID).
    sidx_entries: Vec<SidxEntry>,
}

impl Mp4TrackState {
    /// First sample of the fragment whose earliest presentation time is at or
    /// before `timestamp`, using the `mfra` random access index. `None` when
    /// there is no index or it does not land inside the sample table.
    fn mfra_sample_for(&self, timestamp: i64) -> Option<usize> {
        if self.mfra_entries.is_empty() || self.samples.is_empty() {
            return None;
        }
        let timestamp = timestamp.max(0) as u64;
        let entry = self
            .mfra_entries
            .partition_point(|e| e.time <= timestamp)
            .saturating_sub(1);
        let moof_offset = self.mfra_entries[entry].moof_offset;
        // Samples are stored in fragment order and their payload offsets come
        // after the moof that describes them, so the first sample at or past
        // the moof offset starts the indexed fragment.
        let idx = self.samples.partition_point(|s| s.offset < moof_offset);
        (idx < self.samples.len()).then_some(idx)
    }

    /// First sample of the fragment whose earliest presentation time is at or
    /// before `timestamp`, using the `sidx` segment index. `None` when there is
    /// no index or it does not land inside the sample table.
    fn sidx_sample_for(&self, timestamp: i64) -> Option<usize> {
        if self.sidx_entries.is_empty() || self.samples.is_empty() {
            return None;
        }
        let timestamp = timestamp.max(0) as u64;
        let entry = self
            .sidx_entries
            .partition_point(|e| e.time <= timestamp)
            .saturating_sub(1);
        let moof_offset = self.sidx_entries[entry].moof_offset;
        let idx = self.samples.partition_point(|s| s.offset < moof_offset);
        (idx < self.samples.len()).then_some(idx)
    }
}

pub struct Mp4Demuxer {
    tracks: Vec<Mp4TrackState>,
    /// Attached-picture packets (cover art) queued by `read_header`, in
    /// stream order. FFmpeg delivers them before any regular packet
    /// (`ff_read_packet` drains the raw packet buffer first).
    cover_packets: VecDeque<Packet>,
}

impl Default for Mp4Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp4Demuxer {
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            cover_packets: VecDeque::new(),
        }
    }

    /// 1-based sample indices listed in a stream's `stps` box (partial sync
    /// samples of an open GOP), as stored in the file. These samples are also
    /// emitted with the `KEY` packet flag, matching FFmpeg's
    /// `mov_build_index()`. Empty when the track has no stps or the stream
    /// index is unknown.
    pub fn partial_sync_samples(&self, stream_index: usize) -> &[u32] {
        self.tracks
            .iter()
            .find(|t| t.stream_index == stream_index)
            .map_or(&[], |t| &t.partial_sync_samples)
    }
}

/// One cover image found in an iTunes `covr` atom, waiting to become a
/// stream.
struct PendingCover {
    codec_id: CodecId,
    data: Vec<u8>,
}

impl Demuxer for Mp4Demuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let file_size = io.size().unwrap_or(u64::MAX);
        let mut movie_timescale = 1000u32;
        let mut movie_duration = 0u64;
        let mut track_states: Vec<TrackParseState> = Vec::new();
        let mut chapters: Vec<Chapter> = Vec::new();
        let mut metadata = Metadata::new();
        let mut covers: Vec<PendingCover> = Vec::new();
        let mut fragmented = false;
        let mut trex: Vec<TrexEntry> = Vec::new();

        // Scan top-level boxes until we find moov
        let mut pos: u64 = 0;
        let mut found_moov = false;

        while pos < file_size {
            io.seek(pos)?;
            let header = match boxes::read_box_header(io) {
                Ok(h) => h,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };

            let box_end = if header.size == 0 {
                file_size
            } else {
                pos + header.size
            };

            if &header.box_type == b"moov" {
                found_moov = true;
                parse_moov(
                    io,
                    box_end,
                    &mut movie_timescale,
                    &mut movie_duration,
                    &mut track_states,
                    &mut chapters,
                    &mut metadata,
                    &mut covers,
                    &mut fragmented,
                    &mut trex,
                )?;
                break;
            }

            // Skip non-moov boxes (ftyp, mdat, free, etc.)
            pos = box_end;
        }

        if !found_moov {
            return Err(Error::InvalidData);
        }

        // QuickTime chapter tracks carry text samples under a `text`
        // handler too; tracks referenced by any `tref/chap` are consumed as
        // chapters below and must not also surface as subtitle streams.
        let chapter_track_ids: Vec<u32> = track_states
            .iter()
            .flat_map(|t| t.tref_chap.iter().copied())
            .collect();
        // Fragmented files keep empty sample tables in moov; every sample is
        // described by the moof/trun boxes that follow (or precede) it.
        if fragmented {
            scan_fragments(io, file_size, &trex, &mut track_states)?;
            // FFmpeg disables advanced edit lists for fragmented MP4: the edit
            // list only shifts the fragment timestamps by its media time
            // (`MOVStreamContext::time_offset`).
            for tps in &mut track_states {
                let (time_offset, _) =
                    fragment_edit_times(&tps.elst, movie_timescale, tps.timescale);
                if time_offset != 0 {
                    for sample in &mut tps.frag_samples {
                        sample.dts = sample.dts.saturating_sub(time_offset);
                    }
                }
            }
            // The random access index sits after every fragment; read it from
            // the end so seek() can jump straight to a fragment start.
            if io.is_seekable() {
                read_mfra(io, file_size, &mut track_states)?;
                // The segment index (`sidx`, written right after `moov` by the
                // muxer) lists the (time, moof offset) of each fragment and is
                // the preferred seek index when present.
                read_sidx(io, file_size, &mut track_states)?;
            }
        }

        // Build streams and sample indices from parsed tracks
        let mut streams = Vec::new();

        for tps in &mut track_states {
            if !tps.is_video() && !tps.is_audio() && !tps.is_subtitle() {
                continue;
            }
            if tps.is_subtitle() && tps.track_id != 0 && chapter_track_ids.contains(&tps.track_id) {
                continue;
            }

            let stream_index = streams.len();
            if tps.stsd_entries.is_empty() {
                continue;
            }
            // FFmpeg's mov_read_trak: the primary extradata is the one of
            // entry[stsc[0].id - 1] when the first chunk already uses a later
            // sample description, otherwise entry 0.
            let primary_stsd_index = tps
                .stsc
                .first()
                .map(|e| e.2 as usize)
                .filter(|&id| id > 1 && id <= tps.stsd_entries.len())
                .unwrap_or(1)
                - 1;
            let stsd = &tps.stsd_entries[primary_stsd_index];

            let mut samples = build_sample_index(&tps.sample_tables(), tps.cslg.as_ref());
            apply_cslg_shift(&mut samples, tps.cslg.as_ref());
            samples.extend_from_slice(&tps.frag_samples);

            // Edit list: trim encoder priming/padding from decoded audio
            // samples (FFmpeg's mov_fix_index() skip_samples), then shift the
            // timeline so the first sample kept by the edit starts at zero.
            // Fragmented tracks take the fragment path below instead
            // (mov_build_index with advanced_editlist disabled).
            if !fragmented && matches!(&stsd.fourcc, b"mp4a" | b"opus" | b"Opus") {
                apply_edit_list(
                    &mut samples,
                    &tps.elst,
                    movie_timescale,
                    tps.timescale,
                    stsd.sample_rate,
                );
            }
            if !fragmented {
                shift_for_edit_list(&mut samples, &tps.elst, movie_timescale, tps.timescale);
            }

            let nb_frames = samples.len() as i64;
            // Fragmented tracks have no mdhd duration; the samples carry it.
            let track_duration = if fragmented {
                samples
                    .last()
                    .map(|s| s.dts + s.duration as i64)
                    .unwrap_or(0)
            } else {
                tps.duration as i64
            };

            if tps.is_video() {
                let codec_id = match &stsd.fourcc {
                    b"avc1" | b"avc3" => CodecId::H264,
                    b"hev1" | b"hvc1" => CodecId::Hevc,
                    b"av01" => CodecId::Av1,
                    b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" => CodecId::Prores,
                    _ => continue,
                };
                let mut params = CodecParameters::new(codec_id, MediaType::Video);
                params.width = tps.width.max(stsd.width as u32);
                params.height = tps.height.max(stsd.height as u32);
                params.pixel_format = if codec_id == CodecId::Prores {
                    prores_pixel_format(&stsd.fourcc)
                } else {
                    PixelFormat::Yuv420p
                };
                params.extradata = stsd.extradata.clone();
                params.time_base = Rational::new(1, tps.timescale as i32);
                // `mov_read_colr`: reserved code points carry no colour
                // information and are reset to unspecified.
                if let Some(color) = stsd.color {
                    params.color_primaries = match ColorPrimaries::from_code_point(color.primaries)
                    {
                        ColorPrimaries::Reserved0 | ColorPrimaries::Reserved => {
                            ColorPrimaries::Unspecified
                        }
                        primaries => primaries,
                    };
                    params.color_trc =
                        match ColorTransferCharacteristic::from_code_point(color.transfer) {
                            ColorTransferCharacteristic::Reserved0
                            | ColorTransferCharacteristic::Reserved => {
                                ColorTransferCharacteristic::Unspecified
                            }
                            trc => trc,
                        };
                    params.color_space = ColorSpace::from_code_point(color.matrix);
                    if let Some(full_range) = color.full_range {
                        params.color_range = ColorRange::from_full_range(full_range);
                    }
                }

                let mut stream = Stream::new(stream_index, params);
                stream.time_base = Rational::new(1, tps.timescale as i32);
                stream.duration = track_duration;
                stream.nb_frames = nb_frames;
                apply_track_metadata(&mut stream, tps);
                streams.push(stream);
            } else if tps.is_audio() {
                // Audio
                let codec_id = match &stsd.fourcc {
                    b"mp4a" => CodecId::Aac,
                    b"opus" | b"Opus" => CodecId::Opus,
                    _ => continue,
                };
                let mut params = CodecParameters::new(codec_id, MediaType::Audio);
                params.sample_rate = stsd.sample_rate;
                if codec_id == CodecId::Opus {
                    params.sample_format = SampleFormat::Flt;
                }
                params.channel_layout = if stsd.channel_count == 1 {
                    ChannelLayout::mono()
                } else if stsd.channel_count == 2 {
                    ChannelLayout::stereo()
                } else {
                    ChannelLayout::unspec(stsd.channel_count as i32)
                };
                params.extradata = stsd.extradata.clone();
                params.time_base = Rational::new(1, tps.timescale as i32);

                if fragmented {
                    // The edit list's media time is the AAC decoder's
                    // initial padding (mov_read_header): hand it over as the
                    // first packets' trim, like FFmpeg's skip_samples.
                    if codec_id == CodecId::Aac {
                        let (_, start_time) =
                            fragment_edit_times(&tps.elst, movie_timescale, tps.timescale);
                        let mut priming =
                            rescale_samples(start_time, stsd.sample_rate, tps.timescale);
                        for sample in samples.iter_mut() {
                            if priming == 0 {
                                break;
                            }
                            let take = priming.min(sample.duration);
                            sample.trim_start = sample.trim_start.saturating_add(take);
                            priming -= take;
                        }
                    }
                }

                let mut stream = Stream::new(stream_index, params);
                stream.time_base = Rational::new(1, tps.timescale as i32);
                // The simple fragmented edit list does not shorten the
                // stream; the fragments carry its duration.
                stream.duration = if fragmented {
                    track_duration
                } else {
                    edit_list_total(&tps.elst, movie_timescale, tps.timescale)
                        .map_or(track_duration, |total| track_duration.min(total))
                };
                stream.nb_frames = nb_frames;
                apply_track_metadata(&mut stream, tps);
                streams.push(stream);
            } else {
                // Subtitle: 3GPP timed text. Packets carry the raw tx3g
                // samples (2-byte text length, text, then style boxes),
                // matching FFmpeg's mov demuxer; decoding them into cue
                // text is the mov_text decoder's job. Empty samples are
                // cue boundaries and are delivered like any other packet.
                let codec_id = match &stsd.fourcc {
                    b"tx3g" | b"text" => CodecId::SubMovText,
                    _ => continue,
                };
                let timescale = tps.timescale.max(1);
                let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
                params.extradata = stsd.extradata.clone();
                params.time_base = Rational::new(1, timescale as i32);

                let mut stream = Stream::new(stream_index, params);
                stream.time_base = Rational::new(1, timescale as i32);
                stream.duration = tps.duration as i64;
                stream.nb_frames = nb_frames;
                apply_track_metadata(&mut stream, tps);
                streams.push(stream);
            }

            tps.stream_index = Some(stream_index);
            self.tracks.push(Mp4TrackState {
                stream_index,
                samples,
                current_sample: 0,
                timescale: tps.timescale,
                stsd_entries: tps.stsd_entries.clone(),
                last_stsd_index: primary_stsd_index,
                mfra_entries: tps.mfra_entries.clone(),
                partial_sync_samples: tps.partial_sync_samples.clone(),
                sidx_entries: tps.sidx_entries.clone(),
            });
        }

        // Cover art from `udta/meta/ilst/covr`: each image becomes an
        // attached-picture video stream whose single packet is the image
        // bytes, exactly like FFmpeg's mov_read_covr(). Streams are appended
        // after every regular track so earlier stream indices stay valid.
        self.cover_packets.clear();
        for cover in covers {
            let stream_index = streams.len();
            let mut params = CodecParameters::new(cover.codec_id, MediaType::Video);
            // FFmpeg's mov demuxer leaves attached-pic streams on the mov
            // default time base (1/90000).
            params.time_base = Rational::new(1, 90_000);
            let mut stream = Stream::new(stream_index, params);
            stream.time_base = Rational::new(1, 90_000);
            stream.disposition = Disposition::ATTACHED_PIC;
            streams.push(stream);

            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&cover.data);
            pkt.stream_index = stream_index;
            pkt.flags = PacketFlags::KEY;
            self.cover_packets.push_back(pkt);
        }

        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        // QuickTime chapter tracks are parsed after every trak: the `tref`
        // reference may point to a track that appears later in the file.
        read_qt_chapters(io, &track_states, &mut chapters)?;
        // Timecode tracks follow the chapters, like mov_read_timecode_track()
        // after mov_read_chapters() in mov.c.
        read_qt_timecodes(io, &track_states, &mut streams, &mut metadata)?;

        // Compute file-level duration in AV_TIME_BASE (1_000_000). The mvhd
        // duration of a fragmented file is zero (FFmpeg says so explicitly in
        // mov_read_trex), so fall back to the longest track.
        let duration = if fragmented {
            streams
                .iter()
                .map(|s| rescale_q(s.duration, s.time_base, Rational::new(1, 1_000_000)) as i64)
                .max()
                .unwrap_or(0)
        } else if movie_timescale > 0 && movie_duration > 0 {
            (movie_duration as i64 * 1_000_000) / movie_timescale as i64
        } else {
            0
        };

        Ok(DemuxerHeader {
            streams,
            metadata,
            duration,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        // Attached pictures are queued at header time and delivered first,
        // like FFmpeg's raw packet buffer.
        if let Some(pkt) = self.cover_packets.pop_front() {
            return Ok(pkt);
        }

        // Find the track with the lowest DTS among remaining samples
        let mut best_track: Option<usize> = None;
        let mut best_dts: i64 = i64::MAX;

        for (i, track) in self.tracks.iter().enumerate() {
            if track.current_sample >= track.samples.len() {
                continue;
            }
            let sample = &track.samples[track.current_sample];
            // Normalize DTS to a common timebase for comparison.
            // Multiply by 1_000_000 / timescale to get microseconds.
            let dts_us = if track.timescale > 0 {
                sample.dts * 1_000_000 / track.timescale as i64
            } else {
                sample.dts
            };
            if dts_us < best_dts {
                best_dts = dts_us;
                best_track = Some(i);
            }
        }

        let track_idx = best_track.ok_or(Error::Eof)?;
        let track = &mut self.tracks[track_idx];
        let sample = track.samples[track.current_sample];

        // Seek to sample position and read data
        io.seek(sample.offset)?;
        let data = io.read_bytes(sample.size as usize)?;

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&data);
        pkt.dts = sample.dts;
        pkt.pts = sample.dts + sample.cts_offset as i64;
        pkt.duration = sample.duration as i64;
        pkt.trim_start = sample.trim_start;
        pkt.trim_end = sample.trim_end;
        pkt.stream_index = track.stream_index;
        pkt.pos = sample.offset as i64;
        if sample.is_keyframe {
            pkt.flags = PacketFlags::KEY;
        }
        if sample.is_disposable {
            pkt.flags |= PacketFlags::DISPOSABLE;
        }

        // FFmpeg's mov_change_extradata(): when the sample description
        // changes, hand the decoder the new extradata as packet side data.
        if sample.stsd_index > 0 {
            let stsd_index = sample.stsd_index as usize - 1;
            if stsd_index < track.stsd_entries.len() && stsd_index != track.last_stsd_index {
                track.last_stsd_index = stsd_index;
                let extradata = &track.stsd_entries[stsd_index].extradata;
                if !extradata.is_empty() {
                    pkt.side_data.push(PacketSideData {
                        data_type: PacketSideDataType::NewExtradata,
                        data: extradata.clone(),
                    });
                }
            }
        }

        track.current_sample += 1;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        // Find the target track
        let track = self
            .tracks
            .iter_mut()
            .find(|t| t.stream_index == stream_index)
            .ok_or(Error::StreamNotFound)?;

        // Prefer the `sidx` segment index when present (it names the first
        // sample of the fragment covering the timestamp), then the `mfra`
        // random access index, then fall back to a binary search over the
        // sample table.
        let target_sample = track
            .sidx_sample_for(timestamp)
            .or_else(|| track.mfra_sample_for(timestamp))
            .unwrap_or_else(
                || match track.samples.binary_search_by_key(&timestamp, |s| s.dts) {
                    Ok(i) => i,
                    Err(i) => i.saturating_sub(1),
                },
            );

        // Walk backwards to find a keyframe
        let mut keyframe_idx = target_sample;
        while keyframe_idx > 0 && !track.samples[keyframe_idx].is_keyframe {
            keyframe_idx -= 1;
        }

        track.current_sample = keyframe_idx;

        // Reset other tracks to approximately the same time position
        let target_dts = track.samples[keyframe_idx].dts;
        let target_timescale = track.timescale;

        for other in self.tracks.iter_mut() {
            if other.stream_index == stream_index {
                continue;
            }
            // Convert target_dts to other track's timescale
            let other_dts = if target_timescale > 0 && other.timescale > 0 {
                target_dts * other.timescale as i64 / target_timescale as i64
            } else {
                target_dts
            };

            // Find the sample at or before other_dts
            let idx = match other.samples.binary_search_by_key(&other_dts, |s| s.dts) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };
            other.current_sample = idx;
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// moov box recursive parser
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn parse_moov(
    io: &mut BufferedIo,
    end_pos: u64,
    movie_timescale: &mut u32,
    movie_duration: &mut u64,
    tracks: &mut Vec<TrackParseState>,
    chapters: &mut Vec<Chapter>,
    metadata: &mut Metadata,
    covers: &mut Vec<PendingCover>,
    fragmented: &mut bool,
    trex: &mut Vec<TrexEntry>,
) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);

        match &header.box_type {
            b"mvhd" => {
                let mvhd = boxes::parse_mvhd(io)?;
                *movie_timescale = mvhd.timescale;
                *movie_duration = mvhd.duration;
                if let Some(secs) = boxes::creation_time_to_unix_seconds(mvhd.creation_time) {
                    metadata.set("creation_time", boxes::format_creation_time(secs));
                }
            }
            b"trak" => {
                let mut tps = TrackParseState::new();
                parse_trak(io, box_end, &mut tps)?;
                tracks.push(tps);
            }
            b"udta" => {
                parse_udta(io, box_end, chapters, metadata, covers)?;
            }
            b"meta" => {
                parse_meta(io, box_end, metadata, covers)?;
            }
            b"mvex" => {
                // Presence of mvex marks a fragmented file.
                *fragmented = true;
                parse_mvex(io, box_end, trex)?;
            }
            _ => {}
        }

        // Ensure we're at the box end
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Per-track defaults from a `trex` box (FFmpeg's `MOVTrackExt`).
struct TrexEntry {
    track_id: u32,
    stsd_id: u32,
    duration: u32,
    size: u32,
    flags: u32,
}

impl TrexEntry {
    fn for_track(trex: &[TrexEntry], track_id: u32) -> Option<&TrexEntry> {
        trex.iter().find(|t| t.track_id == track_id)
    }
}

/// Parse a `mvex` box, collecting the `trex` defaults used by `tfhd`.
fn parse_mvex(io: &mut BufferedIo, end_pos: u64, trex: &mut Vec<TrexEntry>) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);

        if &header.box_type == b"trex" {
            // Full-box header (4) plus the five mandatory u32 fields.
            ensure_box_budget(io, box_end, 4 + 20)?;
            let _ = boxes::read_full_box_header(io)?;
            trex.push(TrexEntry {
                track_id: io.read_u32be()?,
                stsd_id: io.read_u32be()?,
                duration: io.read_u32be()?,
                size: io.read_u32be()?,
                flags: io.read_u32be()?,
            });
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Largest tag payload accepted from `udta`; metadata strings are tiny and a
/// corrupt box must not trigger a huge allocation.
const MAX_TAG_SIZE: u64 = 16 * 1024 * 1024;

/// Parse a `udta` box: the Nero chapter list (`chpl`), the iTunes metadata
/// (`meta/ilst`, which carries string tags and cover art in `covr`) and
/// QuickTime-style string tags (`mov_read_udta_string()` in FFmpeg's mov.c).
fn parse_udta(
    io: &mut BufferedIo,
    end_pos: u64,
    chapters: &mut Vec<Chapter>,
    metadata: &mut Metadata,
    covers: &mut Vec<PendingCover>,
) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);
        let payload_size = header.payload_size().unwrap_or(box_end - io.tell()?);

        match &header.box_type {
            b"chpl" => {
                // Nero chapters use a 1/10_000_000 time base and store no end time.
                for (i, chpl) in boxes::parse_chpl(io, payload_size)?.iter().enumerate() {
                    let mut chapter = Chapter::new(
                        i as i64,
                        Rational::new(1, 10_000_000),
                        chpl.start as i64,
                        NOPTS_VALUE,
                    );
                    chapter.set_title(chpl.title.clone());
                    chapters.push(chapter);
                }
            }
            b"meta" => parse_meta(io, box_end, metadata, covers)?,
            atom => parse_udta_string(io, box_end, atom, metadata)?,
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse one QuickTime-style `udta` string tag: 16-bit length, 16-bit
/// language code, then the text. Falls back to the raw payload when the
/// length field does not fit (mov_read_udta_string's "retry raw" path).
fn parse_udta_string(
    io: &mut BufferedIo,
    end_pos: u64,
    atom: &[u8; 4],
    metadata: &mut Metadata,
) -> Result<()> {
    let Some((key, TagKind::Text)) = tag_info(atom) else {
        return Ok(());
    };
    let start = io.tell()?;
    let remaining = end_pos.saturating_sub(start);
    if remaining <= 4 || remaining > MAX_TAG_SIZE {
        return Ok(());
    }
    let len = io.read_u16be()? as u64;
    let _lang = io.read_u16be()?;
    let available = end_pos.saturating_sub(io.tell()?);
    let text = if len <= available {
        io.read_bytes(len as usize)?
    } else {
        io.seek(start)?;
        io.read_bytes(remaining as usize)?
    };
    set_text(metadata, key, &text, false);
    Ok(())
}

/// Parse a `meta` box. `meta` is a full box in ISO BMFF but a plain container
/// in QuickTime, so scan for the `hdlr` child and parse boxes from there, like
/// mov_read_meta(). The `hdlr` handler type selects the metadata variant:
/// `mdta` means the QuickTime keys/ilst layout, anything else the iTunes one.
fn parse_meta(
    io: &mut BufferedIo,
    end_pos: u64,
    metadata: &mut Metadata,
    covers: &mut Vec<PendingCover>,
) -> Result<()> {
    let mut word_pos = io.tell()?;
    while word_pos + 8 <= end_pos {
        io.seek(word_pos)?;
        let word = io.read_u32be()?;
        if &word.to_be_bytes() == b"hdlr" {
            // Rewind to the size field of the hdlr box and read its handler.
            io.seek(word_pos.saturating_sub(4))?;
            let header = boxes::read_box_header(io)?;
            let box_end = io
                .tell()?
                .saturating_sub(header.header_size as u64)
                .saturating_add(header.size)
                .min(end_pos);
            let payload_size = header.payload_size().unwrap_or(box_end - io.tell()?);
            let hdlr = boxes::parse_hdlr(io, payload_size)?;
            let current = io.tell()?;
            if current < box_end {
                io.skip(box_end - current)?;
            }
            if &hdlr.handler_type == b"mdta" {
                return parse_meta_mdta(io, end_pos, metadata);
            }
            return parse_meta_children(io, end_pos, metadata, covers);
        }
        word_pos += 4;
    }
    Ok(())
}

fn parse_meta_children(
    io: &mut BufferedIo,
    end_pos: u64,
    metadata: &mut Metadata,
    covers: &mut Vec<PendingCover>,
) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);

        if &header.box_type == b"ilst" {
            parse_ilst(io, box_end, metadata, covers)?;
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse the QuickTime `mdta` metadata variant: the `keys` box holds a table
/// of key strings and each `ilst` entry is indexed by number into it
/// (mov_read_keys() and the mdta branch of mov_read_udta_string()).
fn parse_meta_mdta(io: &mut BufferedIo, end_pos: u64, metadata: &mut Metadata) -> Result<()> {
    let start = io.tell()?;

    // FFmpeg resolves indices while reading sequentially, so `keys` must
    // precede `ilst`. Scan the whole meta payload for `keys` first anyway so
    // the order of the two boxes cannot silently drop every tag.
    let mut keys: Vec<Option<String>> = Vec::new();
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);
        if &header.box_type == b"keys" {
            parse_keys(io, box_end, &mut keys)?;
        }
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }

    io.seek(start)?;
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);
        if &header.box_type == b"ilst" {
            parse_ilst_mdta(io, box_end, &keys, metadata)?;
        }
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse a QuickTime `keys` box into the 1-based key table used by `ilst`
/// indices: a full-box header, an entry count, then one `(size, type, key)`
/// record per entry. Entries whose type is not `mdta` resolve to `None`.
fn parse_keys(io: &mut BufferedIo, end_pos: u64, keys: &mut Vec<Option<String>>) -> Result<()> {
    if end_pos.saturating_sub(io.tell()?) < 8 {
        return Ok(());
    }
    io.skip(4)?; // version + flags
    let count = io.read_u32be()?;
    for _ in 0..count {
        if end_pos.saturating_sub(io.tell()?) < 8 {
            break;
        }
        let key_size = io.read_u32be()? as u64;
        let mut key_type = [0u8; 4];
        io.read_exact(&mut key_type)?;
        if key_size < 8 {
            break;
        }
        let key_len = key_size - 8;
        if key_len > end_pos.saturating_sub(io.tell()?) {
            break;
        }
        if &key_type == b"mdta" {
            let bytes = io.read_bytes(key_len as usize)?;
            let key = String::from_utf8_lossy(&bytes);
            let key = key.trim_end_matches('\0');
            keys.push((!key.is_empty()).then(|| key.to_string()));
        } else {
            io.skip(key_len)?;
            keys.push(None);
        }
    }
    Ok(())
}

/// Parse an `mdta` `ilst`: each entry atom type is a big-endian 1-based index
/// into the `keys` table, and its `data` payload is interpreted like an
/// iTunes text tag.
fn parse_ilst_mdta(
    io: &mut BufferedIo,
    end_pos: u64,
    keys: &[Option<String>],
    metadata: &mut Metadata,
) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);

        let index = u32::from_be_bytes(header.box_type) as usize;
        if let Some(Some(key)) = index.checked_sub(1).and_then(|i| keys.get(i)) {
            parse_ilst_data(io, box_end, key, TagKind::Text, metadata)?;
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse an `ilst` box: one tag atom per metadata entry, each holding one or
/// more `data` boxes (mov_read_ilst() and the iTunes branch of
/// mov_read_udta_string()), plus `covr` atoms holding cover images.
fn parse_ilst(
    io: &mut BufferedIo,
    end_pos: u64,
    metadata: &mut Metadata,
    covers: &mut Vec<PendingCover>,
) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);

        if tag_info(&header.box_type).is_some() {
            parse_ilst_tag(io, box_end, &header.box_type, metadata)?;
        } else if &header.box_type == b"covr" {
            parse_covr(io, box_end, covers)?;
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

fn parse_ilst_tag(
    io: &mut BufferedIo,
    end_pos: u64,
    atom: &[u8; 4],
    metadata: &mut Metadata,
) -> Result<()> {
    let Some((key, kind)) = tag_info(atom) else {
        return Ok(());
    };
    parse_ilst_data(io, end_pos, key, kind, metadata)
}

/// Read the `data` boxes of one `ilst` entry and store their payloads under
/// `key`. Shared by the iTunes (4CC atom) and QuickTime (`mdta` index) paths.
fn parse_ilst_data(
    io: &mut BufferedIo,
    end_pos: u64,
    key: &str,
    kind: TagKind,
    metadata: &mut Metadata,
) -> Result<()> {
    loop {
        let remaining = end_pos.saturating_sub(io.tell()?);
        if remaining < 8 {
            break;
        }
        let data_size = io.read_u32be()? as u64;
        let mut fourcc = [0u8; 4];
        io.read_exact(&mut fourcc)?;
        // A `data` box with a 16-byte header (size, tag, type, locale).
        if &fourcc != b"data" || data_size < 16 || data_size > remaining || data_size > MAX_TAG_SIZE
        {
            break;
        }
        let data_type = io.read_u32be()?;
        let _locale = io.read_u32be()?;
        let payload = io.read_bytes((data_size - 16) as usize)?;
        apply_ilst_value(metadata, key, kind, data_type, &payload);
    }
    Ok(())
}

/// Parse a `covr` box: a sequence of `data` boxes, each holding a
/// 4-byte image type, a 4-byte locale and the image bytes (FFmpeg's
/// mov_read_udta_string covr path + mov_read_covr).
fn parse_covr(io: &mut BufferedIo, end_pos: u64, covers: &mut Vec<PendingCover>) -> Result<()> {
    while io.tell()? + 16 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);
        if &header.box_type != b"data" {
            let current = io.tell()?;
            if current < box_end {
                io.skip(box_end - current)?;
            }
            continue;
        }
        if box_end < io.tell()? + 8 {
            return Err(Error::InvalidData);
        }
        let data_type = io.read_u32be()?;
        let _locale = io.read_u32be()?;
        let len = (box_end - io.tell()?) as usize;
        let data = io.read_bytes(len)?;
        let codec_id = match data_type {
            // FFmpeg sniffs the PNG signature even when the data box claims
            // JPEG or PNG (mov_read_covr), because muxers get it wrong.
            0xd | 0xe => {
                if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
                    CodecId::Png
                } else {
                    CodecId::Mjpeg
                }
            }
            // FFmpeg also accepts BMP (0x1b); no BMP codec id exists here.
            other => {
                tracing::warn!("Unknown cover type: 0x{other:x}");
                continue;
            }
        };
        if !data.is_empty() {
            covers.push(PendingCover { codec_id, data });
        }
    }
    Ok(())
}

/// Store one `data` payload under its metadata key, mirroring the value
/// conversions of mov_read_udta_string().
fn apply_ilst_value(
    metadata: &mut Metadata,
    key: &str,
    kind: TagKind,
    data_type: u32,
    payload: &[u8],
) {
    match kind {
        TagKind::Text => match data_type {
            // 1 = UTF-8, 4 = UTF-8 sort; 0 is treated as text too.
            0 | 1 | 4 => set_text(metadata, key, payload, true),
            21 => {
                if let Some(value) = be_int(payload) {
                    metadata.set(key, value.to_string());
                }
            }
            22 => {
                if let Some(value) = be_uint(payload) {
                    metadata.set(key, value.to_string());
                }
            }
            23 if payload.len() >= 4 => {
                let bits = u32::from_be_bytes(payload[..4].try_into().unwrap());
                metadata.set(key, format!("{:.6}", f32::from_bits(bits)));
            }
            _ => {}
        },
        TagKind::Int8 => {
            if let Some(&value) = payload.first() {
                metadata.set(key, value.to_string());
            }
        }
        TagKind::Int8Bypass => {
            if let Some(&value) = payload.get(3) {
                metadata.set(key, value.to_string());
            }
        }
        TagKind::TrackDisc => {
            if payload.len() >= 4 {
                let current = u16::from_be_bytes([payload[2], payload[3]]);
                let total = if payload.len() >= 6 {
                    u16::from_be_bytes([payload[4], payload[5]])
                } else {
                    0
                };
                let value = if total == 0 {
                    current.to_string()
                } else {
                    format!("{current}/{total}")
                };
                metadata.set(key, value);
            }
        }
    }
}

/// Store a text payload. iTunes tags append to an existing value with ';'
/// (FFmpeg's AV_DICT_APPEND), QuickTime tags replace it.
fn set_text(metadata: &mut Metadata, key: &str, bytes: &[u8], append: bool) {
    let text = String::from_utf8_lossy(bytes);
    let text = text.trim_end_matches('\0');
    if text.is_empty() {
        return;
    }
    if append && let Some(existing) = metadata.get(key) {
        let joined = format!("{existing};{text}");
        metadata.set(key, joined);
        return;
    }
    metadata.set(key, text);
}

/// Big-endian signed integer of 1 to 4 bytes.
fn be_int(payload: &[u8]) -> Option<i32> {
    let len = payload.len().min(4);
    if len == 0 {
        return None;
    }
    let mut value = 0u32;
    for &byte in &payload[..len] {
        value = (value << 8) | byte as u32;
    }
    let bits = len as u32 * 8;
    Some(((value << (32 - bits)) as i32) >> (32 - bits))
}

/// Big-endian unsigned integer of 1 to 4 bytes.
fn be_uint(payload: &[u8]) -> Option<u32> {
    let len = payload.len().min(4);
    if len == 0 {
        return None;
    }
    let mut value = 0u32;
    for &byte in &payload[..len] {
        value = (value << 8) | byte as u32;
    }
    Some(value)
}

fn parse_trak(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);

        match &header.box_type {
            b"tkhd" => {
                let tkhd = boxes::parse_tkhd(io)?;
                tps.track_id = tkhd.track_id;
                tps.width = tkhd.width;
                tps.height = tkhd.height;
            }
            b"tref" => {
                parse_tref(io, box_end, tps)?;
            }
            b"edts" => {
                parse_edts(io, box_end, tps)?;
            }
            b"mdia" => {
                parse_mdia(io, box_end, tps)?;
            }
            b"udta" => {
                parse_track_udta(io, box_end, tps)?;
            }
            _ => {}
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse a `tref` box: track references such as `chap` (chapter track).
fn parse_tref(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);

        if &header.box_type == b"chap" {
            while io.tell()? + 4 <= box_end {
                tps.tref_chap.push(io.read_u32be()?);
            }
        } else if &header.box_type == b"tmcd" {
            // Timecode track reference from a video track to its tmcd track
            // (mov_read_tmcd() in mov.c).
            while io.tell()? + 4 <= box_end {
                tps.tref_tmcd.push(io.read_u32be()?);
            }
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse an `edts` box: the edit list maps presentation time onto media time
/// and carries the audio priming/padding for gapless playback.
fn parse_edts(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);
        let payload_size = header.payload_size().unwrap_or(box_end - io.tell()?);

        if &header.box_type == b"elst" {
            tps.elst = boxes::parse_elst(io, payload_size)?;
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Parse a track-level `udta`: FFmpeg writes the stream title as a `name`
/// atom (`mov_write_track_metadata()` in movenc.c).
fn parse_track_udta(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);

        if &header.box_type == b"name" {
            let len = box_end.saturating_sub(io.tell()?);
            let bytes = io.read_up_to(len as usize)?;
            tps.title = Some(String::from_utf8_lossy(&bytes).into_owned());
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Copy the track language and title parsed from the container into the
/// stream metadata used by muxers and the probe output.
fn apply_track_metadata(stream: &mut Stream, tps: &TrackParseState) {
    if let Some(language) = &tps.language {
        stream.metadata.set("language", language);
    }
    if let Some(title) = &tps.title {
        stream.metadata.set("title", title);
    }
    if let Some(creation_time) = &tps.creation_time {
        stream.metadata.set("creation_time", creation_time);
    }
}

fn parse_mdia(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);
        let payload_size = header.payload_size().unwrap_or(0);

        match &header.box_type {
            b"mdhd" => {
                let mdhd = boxes::parse_mdhd(io)?;
                tps.timescale = mdhd.timescale;
                tps.duration = mdhd.duration;
                tps.language = boxes::mdhd_language(mdhd.language);
                if let Some(secs) = boxes::creation_time_to_unix_seconds(mdhd.creation_time) {
                    tps.creation_time = Some(boxes::format_creation_time(secs));
                }
            }
            b"hdlr" => {
                let hdlr = boxes::parse_hdlr(io, payload_size)?;
                tps.handler_type = hdlr.handler_type;
            }
            b"minf" => {
                parse_minf(io, box_end, tps)?;
            }
            _ => {}
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

fn parse_minf(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);

        if &header.box_type == b"stbl" {
            parse_stbl(io, box_end, tps)?;
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

fn parse_stbl(io: &mut BufferedIo, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io.tell()?.saturating_sub(header.header_size as u64) + header.size;
        let box_end = box_end.min(end_pos);
        let payload_size = header.payload_size().unwrap_or(0);

        match &header.box_type {
            b"stsd" => {
                tps.stsd_entries = boxes::parse_stsd(io, payload_size)?;
                tps.tmcd = tps
                    .stsd_entries
                    .iter()
                    .find(|e| &e.fourcc == b"tmcd")
                    .and_then(|e| TmcdInfo::from_extradata(&e.extradata));
            }
            b"stts" => {
                tps.stts = boxes::parse_stts(io)?;
            }
            b"stsc" => {
                tps.stsc = boxes::parse_stsc(io)?;
            }
            b"stsz" => {
                let (fixed, per_sample) = boxes::parse_stsz(io)?;
                tps.fixed_sample_size = fixed;
                tps.sample_sizes = per_sample;
            }
            b"stz2" => {
                // Compact sample sizes: same per-sample table as stsz.
                let (fixed, per_sample) = boxes::parse_stz2(io)?;
                tps.fixed_sample_size = fixed;
                tps.sample_sizes = per_sample;
            }
            b"stco" => {
                tps.chunk_offsets = boxes::parse_stco(io)?;
            }
            b"co64" => {
                tps.chunk_offsets = boxes::parse_co64(io)?;
            }
            b"stss" => {
                tps.sync_samples = boxes::parse_stss(io)?;
                tps.stss_present = true;
            }
            b"stps" => {
                tps.partial_sync_samples = boxes::parse_stps(io)?;
            }
            b"ctts" => {
                tps.ctts = boxes::parse_ctts(io)?;
            }
            b"cslg" => {
                tps.cslg = boxes::parse_cslg(io, payload_size)?;
            }
            b"sdtp" => {
                // Payload minus the 4-byte version/flags header is one byte
                // per sample; there is no entry count.
                let entries = usize::try_from(payload_size.saturating_sub(4))
                    .map_err(|_| Error::InvalidData)?;
                tps.sdtp = boxes::parse_sdtp(io, entries)?;
            }
            _ => {
                let current = io.tell()?;
                if current < box_end {
                    io.skip(box_end - current)?;
                }
            }
        }

        // Ensure we're at the box end
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fragmented MP4 (moof)
// ---------------------------------------------------------------------------

// tfhd flags (ISO 14496-12 8.8.7.1).
const TFHD_BASE_DATA_OFFSET: u32 = 0x000001;
const TFHD_STSD_ID: u32 = 0x000002;
const TFHD_DEFAULT_DURATION: u32 = 0x000008;
const TFHD_DEFAULT_SIZE: u32 = 0x000010;
const TFHD_DEFAULT_FLAGS: u32 = 0x000020;
const TFHD_DEFAULT_BASE_IS_MOOF: u32 = 0x020000;

// trun flags (ISO 14496-12 8.8.8.1).
const TRUN_DATA_OFFSET: u32 = 0x000001;
const TRUN_FIRST_SAMPLE_FLAGS: u32 = 0x000004;
const TRUN_SAMPLE_DURATION: u32 = 0x000100;
const TRUN_SAMPLE_SIZE: u32 = 0x000200;
const TRUN_SAMPLE_FLAGS: u32 = 0x000400;
const TRUN_SAMPLE_CTS: u32 = 0x000800;

// Sample flags (MOV_FRAG_SAMPLE_FLAG_* in isom.h).
const FRAG_SAMPLE_FLAG_IS_NON_SYNC: u32 = 0x0001_0000;
const FRAG_SAMPLE_FLAG_DEPENDS_YES: u32 = 0x0100_0000;

/// Return `InvalidData` if the remaining box budget is smaller than `need`.
fn ensure_box_budget(io: &mut BufferedIo, end_pos: u64, need: u64) -> Result<()> {
    if io.tell()? + need > end_pos {
        return Err(Error::InvalidData);
    }
    Ok(())
}

/// Walk the top-level boxes and collect every sample described by a
/// `moof`/`traf`/`trun`. Mirrors the fragment handling of `mov_read_moof()`
/// and `mov_read_trun()` in FFmpeg's mov.c.
fn scan_fragments(
    io: &mut BufferedIo,
    file_size: u64,
    trex: &[TrexEntry],
    tracks: &mut [TrackParseState],
) -> Result<()> {
    let mut pos: u64 = 0;
    while pos + 8 <= file_size {
        io.seek(pos)?;
        let header = match boxes::read_box_header(io) {
            Ok(header) => header,
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        };
        let box_end = if header.size == 0 {
            file_size
        } else {
            pos + header.size
        };
        if &header.box_type == b"moof" {
            parse_moof(io, box_end, pos, trex, tracks, file_size)?;
        }
        if box_end <= pos {
            break;
        }
        pos = box_end;
    }
    Ok(())
}

/// Read the trailing `mfra` random access index and attach its `tfra` entries
/// to the matching tracks (`mov_read_mfra()` in FFmpeg's mov.c).
///
/// The box is located from the end of the file: its last four bytes hold the
/// total `mfra` size. A file without one, or with a malformed trailer, is left
/// without entries: the index only speeds up seeking, decoding does not need
/// it. The I/O position is restored afterwards.
fn read_mfra(io: &mut BufferedIo, file_size: u64, tracks: &mut [TrackParseState]) -> Result<()> {
    if file_size < 4 {
        return Ok(());
    }
    let original_pos = io.tell()?;
    io.seek(file_size - 4)?;
    let mfra_size = u64::from(io.read_u32be()?);
    if mfra_size == 0 || mfra_size > file_size {
        io.seek(original_pos)?;
        return Ok(());
    }
    let start = file_size - mfra_size;
    io.seek(start)?;
    let header = boxes::read_box_header(io)?;
    if &header.box_type != b"mfra" {
        io.seek(original_pos)?;
        return Ok(());
    }
    let end = if header.size == 0 {
        file_size
    } else {
        (start + header.size).min(file_size)
    };
    while io.tell()? + 8 <= end {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end);
        if &header.box_type == b"tfra" {
            parse_tfra(io, box_end, tracks)?;
        }
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    io.seek(original_pos)?;
    Ok(())
}

/// Parse one `tfra` box (`read_tfra()` in FFmpeg's mov.c): a track ID, the
/// byte widths of the traf/trun/sample numbers, and (time, moof offset)
/// entries. Version 1 entries use 64-bit time and offset, version 0 32-bit.
fn parse_tfra(io: &mut BufferedIo, end_pos: u64, tracks: &mut [TrackParseState]) -> Result<()> {
    ensure_box_budget(io, end_pos, 4)?;
    let (version, _flags) = boxes::read_full_box_header(io)?;
    ensure_box_budget(io, end_pos, 12)?;
    let track_id = io.read_u32be()?;
    let field_length = io.read_u32be()?;
    let item_count = io.read_u32be()?;

    // The low bits of field_length give the number of bytes of each number,
    // minus one (ISO 14496-12 8.16.6.2).
    let number_sizes = [
        ((field_length >> 4) & 3) + 1, // traf number
        ((field_length >> 2) & 3) + 1, // trun number
        (field_length & 3) + 1,        // sample number
    ];
    let entry_size =
        if version == 1 { 16 } else { 8 } + number_sizes.iter().map(|&s| u64::from(s)).sum::<u64>();
    // Bound the count by the room left in the box before looping over it.
    if u64::from(item_count).saturating_mul(entry_size) > end_pos.saturating_sub(io.tell()?) {
        return Err(Error::InvalidData);
    }

    let mut entries = Vec::with_capacity(item_count as usize);
    for _ in 0..item_count {
        let time = if version == 1 {
            io.read_u64be()?
        } else {
            u64::from(io.read_u32be()?)
        };
        let moof_offset = if version == 1 {
            io.read_u64be()?
        } else {
            u64::from(io.read_u32be()?)
        };
        for &size in &number_sizes {
            io.skip(u64::from(size))?;
        }
        entries.push(MfraEntry { time, moof_offset });
    }

    if let Some(track) = tracks.iter_mut().find(|t| t.track_id == track_id) {
        track.mfra_entries.extend(entries);
        // Entries follow fragment order, which is ascending for a normal
        // stream; sort anyway so the seek lookup can rely on binary search.
        track.mfra_entries.sort_by_key(|e| e.time);
    }
    Ok(())
}

/// Read the `sidx` segment index boxes and attach their entries to the
/// matching tracks (`mov_read_sidx()` in FFmpeg's mov.c). An `sidx` box lists
/// the (earliest presentation time, moof offset) of each fragment of one
/// track; the demuxer uses it for seeking when present. Version 1 uses
/// 64-bit times and offsets. `first_offset` is measured from the byte after
/// the box to the first referenced moof. The I/O position is restored
/// afterwards. A file without one, or with a malformed box, is left without
/// entries: the index only speeds up seeking, decoding does not need it.
fn read_sidx(io: &mut BufferedIo, file_size: u64, tracks: &mut [TrackParseState]) -> Result<()> {
    let original_pos = io.tell()?;
    let mut pos: u64 = 0;
    while pos + 8 <= file_size {
        io.seek(pos)?;
        let header = match boxes::read_box_header(io) {
            Ok(header) => header,
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        };
        let box_end = if header.size == 0 {
            file_size
        } else {
            pos + header.size
        };
        if &header.box_type == b"sidx" {
            parse_sidx(io, box_end, tracks)?;
        }
        if box_end <= pos {
            break;
        }
        pos = box_end;
    }
    io.seek(original_pos)?;
    Ok(())
}

/// Parse one `sidx` box (ISO 14496-12 8.16.3): reference_ID, timescale,
/// earliest_presentation_time, first_offset, then 12-byte entries
/// (`referenced_size|reference_type`, `duration`, SAP). `first_offset` is the
/// distance from the end of this box to the first referenced moof; subsequent
/// moofs are found by accumulating `referenced_size`.
fn parse_sidx(io: &mut BufferedIo, end_pos: u64, tracks: &mut [TrackParseState]) -> Result<()> {
    ensure_box_budget(io, end_pos, 4)?;
    let (version, _flags) = boxes::read_full_box_header(io)?;
    let fixed = if version == 1 { 24 } else { 16 };
    ensure_box_budget(io, end_pos, fixed)?;
    let reference_id = io.read_u32be()?;
    let _timescale = io.read_u32be()?;
    let earliest = if version == 1 {
        io.read_u64be()?
    } else {
        u64::from(io.read_u32be()?)
    };
    let first_offset = if version == 1 {
        io.read_u64be()?
    } else {
        u64::from(io.read_u32be()?)
    };
    ensure_box_budget(io, end_pos, 4)?;
    let _reserved = io.read_u16be()?;
    let reference_count = io.read_u16be()?;

    // first_offset is measured from the end of this box (end_pos) to the
    // first referenced moof (ISO 14496-12 8.16.3).
    let mut moof_offset = end_pos.saturating_add(first_offset);
    let mut time = earliest;
    let mut entries = Vec::with_capacity(reference_count as usize);
    let room = end_pos.saturating_sub(io.tell()?);
    if u64::from(reference_count).saturating_mul(12) > room {
        return Err(Error::InvalidData);
    }
    for _ in 0..reference_count {
        let referenced_size = io.read_u32be()?;
        let reference_type = referenced_size >> 31;
        let size = referenced_size & 0x7FFF_FFFF;
        let duration = io.read_u32be()?;
        let sap = io.read_u32be()?;
        let starts_with_sap = sap & 0x8000_0000 != 0;
        if reference_type == 0 {
            entries.push(SidxEntry {
                time,
                moof_offset,
                size,
                duration,
                starts_with_sap,
            });
        }
        moof_offset = moof_offset.saturating_add(u64::from(size));
        time = time.saturating_add(u64::from(duration));
    }

    if let Some(track) = tracks.iter_mut().find(|t| t.track_id == reference_id) {
        track.sidx_entries.extend(entries);
        // Entries follow fragment order, which is ascending for a normal
        // stream; sort anyway so the seek lookup can rely on binary search.
        track.sidx_entries.sort_by_key(|e| e.time);
    }
    Ok(())
}

/// Parse one `moof` box. `moof_offset` is the absolute position of its first
/// byte (FFmpeg's `MOVFragment.moof_offset`).
fn parse_moof(
    io: &mut BufferedIo,
    end_pos: u64,
    moof_offset: u64,
    trex: &[TrexEntry],
    tracks: &mut [TrackParseState],
    file_size: u64,
) -> Result<()> {
    // `implicit_offset` is where the next trun payload is expected when tfhd
    // carries neither base_data_offset nor default-base-is-moof; it advances
    // past every trun and resets at each moof (MOVFragment.implicit_offset).
    let mut implicit_offset = moof_offset;
    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);
        if &header.box_type == b"traf" {
            implicit_offset = parse_traf(
                io,
                box_end,
                moof_offset,
                implicit_offset,
                trex,
                tracks,
                file_size,
            )?;
        }
        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(())
}

/// Fields of the `traf` currently being parsed (FFmpeg's `MOVFragment`).
struct FragTraf {
    track_id: u32,
    base_data_offset: u64,
    stsd_id: u32,
    duration: u32,
    size: u32,
    flags: u32,
    tfdt: Option<u64>,
}

/// Parse one `traf`, feeding its `trun` samples to the matching track.
/// Returns the updated implicit data offset.
fn parse_traf(
    io: &mut BufferedIo,
    end_pos: u64,
    moof_offset: u64,
    mut implicit_offset: u64,
    trex: &[TrexEntry],
    tracks: &mut [TrackParseState],
    file_size: u64,
) -> Result<u64> {
    let mut traf = FragTraf {
        track_id: 0,
        base_data_offset: implicit_offset,
        stsd_id: 1,
        duration: 0,
        size: 0,
        flags: 0,
        tfdt: None,
    };
    // DTS continuation between several truns of the same traf.
    let mut next_dts: Option<i64> = None;

    while io.tell()? + 8 <= end_pos {
        let header = boxes::read_box_header(io)?;
        let box_end = io
            .tell()?
            .saturating_sub(header.header_size as u64)
            .saturating_add(header.size)
            .min(end_pos);

        match &header.box_type {
            b"tfhd" => {
                // Validate the box-local budget before reading mandatory or
                // signaled optional fields, so a lying size cannot consume
                // the following box's bytes without an error.
                ensure_box_budget(io, box_end, 4)?;
                let (_version, flags) = boxes::read_full_box_header(io)?;
                ensure_box_budget(io, box_end, 4)?;
                traf.track_id = io.read_u32be()?;
                let defaults = TrexEntry::for_track(trex, traf.track_id);
                traf.base_data_offset = if flags & TFHD_BASE_DATA_OFFSET != 0 {
                    ensure_box_budget(io, box_end, 8)?;
                    io.read_u64be()?
                } else if flags & TFHD_DEFAULT_BASE_IS_MOOF != 0 {
                    moof_offset
                } else {
                    implicit_offset
                };
                traf.stsd_id = if flags & TFHD_STSD_ID != 0 {
                    ensure_box_budget(io, box_end, 4)?;
                    io.read_u32be()?
                } else {
                    defaults.map_or(1, |t| t.stsd_id)
                };
                traf.duration = if flags & TFHD_DEFAULT_DURATION != 0 {
                    ensure_box_budget(io, box_end, 4)?;
                    io.read_u32be()?
                } else {
                    defaults.map_or(0, |t| t.duration)
                };
                traf.size = if flags & TFHD_DEFAULT_SIZE != 0 {
                    ensure_box_budget(io, box_end, 4)?;
                    io.read_u32be()?
                } else {
                    defaults.map_or(0, |t| t.size)
                };
                traf.flags = if flags & TFHD_DEFAULT_FLAGS != 0 {
                    ensure_box_budget(io, box_end, 4)?;
                    io.read_u32be()?
                } else {
                    defaults.map_or(0, |t| t.flags)
                };
                // A new tfhd restarts the trun run base: an offset-less run
                // starts at the tfhd base, not at the previous run's end.
                implicit_offset = traf.base_data_offset;
                // A new tfhd restarts the trun DTS continuation.
                next_dts = None;
            }
            b"tfdt" => {
                ensure_box_budget(io, box_end, 4)?;
                let (version, _flags) = boxes::read_full_box_header(io)?;
                traf.tfdt = Some(if version == 1 {
                    ensure_box_budget(io, box_end, 8)?;
                    io.read_u64be()?
                } else {
                    ensure_box_budget(io, box_end, 4)?;
                    io.read_u32be()? as u64
                });
            }
            b"trun" => {
                if let Some(track) = tracks.iter_mut().find(|t| t.track_id == traf.track_id) {
                    // An offset-less run continues at the end of the previous
                    // run in this traf; the caller threads the updated implicit
                    // base out through `implicit_offset`.
                    implicit_offset = parse_trun(
                        io,
                        box_end,
                        &traf,
                        &mut next_dts,
                        track,
                        implicit_offset,
                        file_size,
                    )?;
                }
            }
            _ => {}
        }

        let current = io.tell()?;
        if current < box_end {
            io.skip(box_end - current)?;
        }
    }
    Ok(implicit_offset)
}

/// Parse one `trun` and append its samples to `track`. Returns the offset just
/// past the last sample (the next implicit base data offset).
///
/// `run_base` is the base offset for a run without a data offset: the tfhd
/// base for the first run in the traf, or the end of the previous run. A run
/// with an explicit data offset is always addressed relative to the tfhd base.
fn parse_trun(
    io: &mut BufferedIo,
    end_pos: u64,
    traf: &FragTraf,
    next_dts: &mut Option<i64>,
    track: &mut TrackParseState,
    run_base: u64,
    file_size: u64,
) -> Result<u64> {
    // Version 1 marks composition offsets as signed; reading them as u32 and
    // casting to i32 yields the right value for both versions.
    ensure_box_budget(io, end_pos, 4 + 4)?;
    let (_version, flags) = boxes::read_full_box_header(io)?;
    let entry_count = io.read_u32be()?;
    // The data offset is signed (ISO 14496-12 8.8.8.1); FFmpeg reads it into a
    // signed int, and a backward offset must stay a backward offset.
    let data_offset = if flags & TRUN_DATA_OFFSET != 0 {
        ensure_box_budget(io, end_pos, 4)?;
        io.read_u32be()? as i32
    } else {
        0
    };
    let first_sample_flags = if flags & TRUN_FIRST_SAMPLE_FLAGS != 0 {
        ensure_box_budget(io, end_pos, 4)?;
        io.read_u32be()?
    } else {
        traf.flags
    };

    // Reject zero-size samples unless the trun carries explicit sizes, like
    // mov_read_trun() does before allocating.
    if entry_count > 0 && traf.size == 0 && flags & TRUN_SAMPLE_SIZE == 0 {
        return Err(Error::InvalidData);
    }

    let entry_size: u64 = 4 * u64::from((flags & TRUN_SAMPLE_DURATION != 0) as u8)
        + 4 * u64::from((flags & TRUN_SAMPLE_SIZE != 0) as u8)
        + 4 * u64::from((flags & TRUN_SAMPLE_FLAGS != 0) as u8)
        + 4 * u64::from((flags & TRUN_SAMPLE_CTS != 0) as u8);

    // Bound the entry count the way mov_read_trun() does: the sample index
    // cannot hold more entries than the input can hold (file size minus the
    // samples already indexed), and with per-entry fields the trun box must
    // also contain the declared table. A run with only defaults (entry_size
    // == 0) is bounded by the cumulative index budget and by its referenced
    // media range below.
    let existing = track
        .initial_sample_count()
        .saturating_add(track.frag_samples.len() as u64);
    let mut max_entries = file_size.saturating_sub(existing);
    if let Some(entries_in_box) = end_pos.saturating_sub(io.tell()?).checked_div(entry_size) {
        max_entries = max_entries.min(entries_in_box);
    }
    if u64::from(entry_count) > max_entries {
        return Err(Error::InvalidData);
    }

    let mut offset = if flags & TRUN_DATA_OFFSET != 0 {
        traf.base_data_offset
            .checked_add_signed(i64::from(data_offset))
            .ok_or(Error::InvalidData)?
    } else {
        run_base
    };
    if entry_size == 0 && entry_count > 0 {
        let referenced = u64::from(entry_count).saturating_mul(u64::from(traf.size));
        let end = offset.checked_add(referenced).ok_or(Error::InvalidData)?;
        if end > file_size {
            return Err(Error::InvalidData);
        }
    }
    // DTS: continue after the previous trun, else use tfdt, else the end of
    // the previous fragment, else the end of the initial sample table.
    let mut dts = next_dts
        .take()
        .or_else(|| traf.tfdt.map(|t| t as i64))
        .unwrap_or_else(|| {
            track.frag_samples.last().map_or_else(
                || {
                    let init_end = track.initial_samples_end_dts();
                    if init_end > 0 { init_end } else { 0 }
                },
                |s| s.dts + s.duration as i64,
            )
        });

    for i in 0..entry_count {
        // The budget check above guarantees the declared table fits; keep the
        // per-entry guard so a lying entry_count can never accept a short
        // prefix silently.
        if io.tell()?.saturating_add(entry_size) > end_pos {
            return Err(Error::InvalidData);
        }
        let duration = if flags & TRUN_SAMPLE_DURATION != 0 {
            io.read_u32be()?
        } else {
            traf.duration
        };
        let size = if flags & TRUN_SAMPLE_SIZE != 0 {
            io.read_u32be()?
        } else {
            traf.size
        };
        let sample_flags = if flags & TRUN_SAMPLE_FLAGS != 0 {
            io.read_u32be()?
        } else if i == 0 {
            first_sample_flags
        } else {
            traf.flags
        };
        let cts_offset = if flags & TRUN_SAMPLE_CTS != 0 {
            io.read_u32be()? as i32
        } else {
            0
        };

        track.frag_samples.push(SampleEntry {
            offset,
            size,
            dts,
            cts_offset,
            duration,
            is_keyframe: sample_flags
                & (FRAG_SAMPLE_FLAG_IS_NON_SYNC | FRAG_SAMPLE_FLAG_DEPENDS_YES)
                == 0,
            is_disposable: false,
            stsd_index: traf.stsd_id,
            trim_start: 0,
            trim_end: 0,
        });
        dts += duration as i64;
        offset += size as u64;
    }

    *next_dts = Some(dts);
    Ok(offset)
}

// ---------------------------------------------------------------------------
// QuickTime chapter tracks
// ---------------------------------------------------------------------------

/// Collect chapters from QuickTime chapter tracks (`tref/chap`).
///
/// A chapter track is an extra text track whose samples are chapter titles;
/// other tracks reference it through `tref`/`chap`. FFmpeg parses these after
/// the whole moov (`mov_read_chapters()` in mov.c) and merges them into the
/// chapters already found from `chpl` by id: `avpriv_new_chapter()` reuses an
/// existing chapter when the id matches, so the chapter track's timings and
/// end times win over the chpl ones.
fn read_qt_chapters(
    io: &mut BufferedIo,
    tracks: &[TrackParseState],
    chapters: &mut Vec<Chapter>,
) -> Result<()> {
    // Referenced chapter track ids, in reference order and deduplicated.
    let mut chapter_track_ids: Vec<u32> = Vec::new();
    for tps in tracks {
        for &id in &tps.tref_chap {
            if !chapter_track_ids.contains(&id) {
                chapter_track_ids.push(id);
            }
        }
    }

    for track_id in chapter_track_ids {
        let Some(tps) = tracks.iter().find(|t| t.track_id == track_id) else {
            continue;
        };
        // A video chapter track holds timed thumbnails; FFmpeg exposes it as
        // an attached-picture stream, which this demuxer does not support.
        if tps.is_video() {
            continue;
        }
        let samples = build_sample_index(&tps.sample_tables(), None);
        if samples.is_empty() {
            continue;
        }

        let time_base = Rational::new(1, tps.timescale.max(1) as i32);
        for (i, sample) in samples.iter().enumerate() {
            let end = if i + 1 < samples.len() {
                samples[i + 1].dts
            } else {
                tps.duration as i64
            };
            // FFmpeg ignores a stream duration shorter than the chapters.
            let end = if end < sample.dts { NOPTS_VALUE } else { end };

            io.seek(sample.offset)?;
            let data = io.read_bytes(sample.size as usize)?;
            let Some(title) = parse_qt_chapter_title(&data) else {
                continue;
            };
            upsert_chapter(chapters, i as i64, time_base, sample.dts, end, &title);
        }
    }
    Ok(())
}

/// Decode one QuickTime chapter title sample.
///
/// The sample starts with a 16-bit title length, then the title text. The
/// text is UTF-16 (BE or LE) when it starts with a BOM, UTF-8 otherwise
/// (mirrors the title handling in FFmpeg's `mov_read_chapters()`).
fn parse_qt_chapter_title(data: &[u8]) -> Option<String> {
    if data.len() < 2 {
        return None;
    }
    let len = u16::from_be_bytes([data[0], data[1]]) as usize;
    if len > data.len() - 2 {
        return None;
    }
    if len == 0 {
        return Some(String::new());
    }
    let text = &data[2..];
    // A one-byte title has no room for a BOM; treat it as UTF-8 below.
    let first = if text.len() >= 2 {
        u16::from_be_bytes([text[0], text[1]])
    } else {
        0
    };
    match first {
        0xfeff | 0xfffe => {
            let little_endian = first == 0xfffe;
            // Skip the 2-byte BOM, then decode `len` UTF-16 code units.
            let units: Vec<u16> = (0..len)
                .filter_map(|k| {
                    let pair = text.get(2 + 2 * k..2 + 2 * k + 2)?;
                    let unit = u16::from_be_bytes([pair[0], pair[1]]);
                    Some(if little_endian {
                        unit.swap_bytes()
                    } else {
                        unit
                    })
                })
                .collect();
            Some(String::from_utf16_lossy(&units))
        }
        _ => {
            let mut bytes = text[..len.min(text.len())].to_vec();
            if let Some(nul) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(nul);
            }
            Some(String::from_utf8_lossy(&bytes).into_owned())
        }
    }
}

/// Add or update a chapter by id, mirroring `avpriv_new_chapter()`: a later
/// source with the same id (the chapter track after chpl) overwrites the
/// earlier timing and title instead of adding a duplicate.
fn upsert_chapter(
    chapters: &mut Vec<Chapter>,
    id: i64,
    time_base: Rational,
    start: i64,
    end: i64,
    title: &str,
) {
    if end != NOPTS_VALUE && start > end {
        return;
    }
    if let Some(chapter) = chapters.iter_mut().find(|c| c.id == id) {
        chapter.time_base = time_base;
        chapter.start = start;
        chapter.end = end;
        chapter.set_title(title);
    } else {
        let mut chapter = Chapter::new(id, time_base, start, end);
        chapter.set_title(title);
        chapters.push(chapter);
    }
}

// ---------------------------------------------------------------------------
// QuickTime timecode tracks
// ---------------------------------------------------------------------------

/// Decode `tmcd` tracks into `timecode` metadata.
///
/// Mirrors `mov_read_timecode_track()` + `mov_parse_tmcd_streams()` in mov.c:
/// the track's single sample is a frame number; the sample entry supplies the
/// frame rate, the drop-frame flag and the stored frame count. The resulting
/// string is copied to every stream whose `tref/tmcd` points at the track, or
/// exported globally when nothing references it (`export_orphan_timecode()`).
fn read_qt_timecodes(
    io: &mut BufferedIo,
    tracks: &[TrackParseState],
    streams: &mut [Stream],
    metadata: &mut Metadata,
) -> Result<()> {
    for tps in tracks {
        let Some(info) = tps.tmcd else {
            continue;
        };
        if info.timescale == 0 || info.frame_duration == 0 || info.nb_frames == 0 {
            continue;
        }
        let mut samples = build_sample_index(&tps.sample_tables(), None);
        samples.extend_from_slice(&tps.frag_samples);
        let Some(sample) = samples.first() else {
            continue;
        };
        if sample.size < 4 {
            continue;
        }
        io.seek(sample.offset)?;
        let value = io.read_u32be()?;
        let Some(timecode) = tmcd_timecode(value, info) else {
            continue;
        };

        let mut referenced = false;
        for source in tracks {
            if !source.tref_tmcd.contains(&tps.track_id) {
                continue;
            }
            referenced = true;
            if let Some(stream) = source.stream_index.and_then(|index| streams.get_mut(index))
                && stream.metadata.get("timecode").is_none()
            {
                stream.metadata.set("timecode", &timecode);
            }
        }
        if !referenced && metadata.get("timecode").is_none() {
            metadata.set("timecode", &timecode);
        }
    }
    Ok(())
}

/// Turn a tmcd frame number into an SMPTE string
/// (`mov_read_timecode_track()` in mov.c).
fn tmcd_timecode(value: u32, info: TmcdInfo) -> Option<String> {
    let rate = info.rate();
    let rounded_rate = crate::timecode::fps_from_rate(rate);
    if rounded_rate <= 0 {
        return None;
    }
    let mut nb_frames = i64::from(info.nb_frames);
    // Work around files where nb_frames is rounded down from the frame rate.
    if nb_frames == i64::from(rate.num) / i64::from(rate.den) {
        nb_frames = rounded_rate;
    }
    // av_rescale(value, rounded_tc_rate, tmcd_nb_frames).
    let value = (i64::from(value) * rounded_rate + nb_frames / 2) / nb_frames;
    Some(crate::timecode::make_string(
        value,
        rounded_rate,
        info.flags,
    ))
}

/// Rescale `value` from `src` units to `dst` units, rounding to nearest
/// (FFmpeg's av_rescale default rounding). Non-negative inputs only.
fn rescale_units(value: i64, dst: i64, src: i64) -> i64 {
    if src <= 0 || value <= 0 {
        return 0;
    }
    ((value as i128 * dst as i128 + (src as i128) / 2) / src as i128) as i64
}

/// Convert a media-timescale offset to decoded audio samples.
fn rescale_samples(value: i64, sample_rate: u32, timescale: u32) -> u32 {
    rescale_units(value, i64::from(sample_rate), i64::from(timescale)).clamp(0, i64::from(u32::MAX))
        as u32
}

/// Keep ranges of the media timeline described by an edit list, in track
/// timescale units. Empty edits (media_time == -1) only delay presentation
/// and contribute no samples.
fn edit_list_ranges(
    elst: &[boxes::ElstEntry],
    movie_timescale: u32,
    timescale: u32,
) -> Vec<(i64, i64)> {
    let mut ranges = Vec::new();
    if movie_timescale == 0 || timescale == 0 {
        return ranges;
    }
    for edit in elst {
        if edit.media_time < 0 {
            continue;
        }
        // elst segment durations are in the movie timescale, media times in
        // the track timescale (get_edit_list_entry).
        let duration = rescale_units(
            edit.duration,
            i64::from(timescale),
            i64::from(movie_timescale),
        );
        if duration <= 0 {
            continue;
        }
        ranges.push((edit.media_time, edit.media_time.saturating_add(duration)));
    }
    ranges
}

/// Total presentation duration of an edit list in track timescale units.
fn edit_list_total(elst: &[boxes::ElstEntry], movie_timescale: u32, timescale: u32) -> Option<i64> {
    if elst.is_empty() || movie_timescale == 0 || timescale == 0 {
        return None;
    }
    Some(
        elst.iter()
            .map(|e| {
                rescale_units(
                    e.duration.max(0),
                    i64::from(timescale),
                    i64::from(movie_timescale),
                )
            })
            .sum(),
    )
}

/// Edit-list times of a fragmented track, mirroring FFmpeg's
/// `mov_build_index()` when `advanced_editlist` is disabled (it always is for
/// fragmented MP4): `(time_offset, start_time)` in track timescale units.
///
/// `time_offset` is the media time of the first non-empty edit minus the
/// duration of a leading empty edit; fragment timestamps are shifted by it.
/// `start_time` is that media time itself, exposed as the AAC decoder's
/// initial padding.
fn fragment_edit_times(
    elst: &[boxes::ElstEntry],
    movie_timescale: u32,
    timescale: u32,
) -> (i64, i64) {
    if elst.is_empty() || movie_timescale == 0 || timescale == 0 {
        return (0, 0);
    }
    let mut empty_duration = 0i64;
    let mut start_time = 0i64;
    let mut edit_start_index = 0usize;
    for (i, edit) in elst.iter().enumerate() {
        if i == 0 && edit.media_time == -1 {
            // The first empty edit is the stream start relative to the
            // presentation; its duration is in movie timescale units.
            empty_duration = rescale_units(
                edit.duration,
                i64::from(timescale),
                i64::from(movie_timescale),
            );
            edit_start_index = 1;
        } else if i == edit_start_index && edit.media_time >= 0 {
            start_time = edit.media_time;
        }
    }
    (start_time.saturating_sub(empty_duration), start_time)
}

/// Translate an edit list into per-sample priming/padding trims.
///
/// Mirrors FFmpeg's mov_fix_index(): samples before an edit's media time are
/// discarded (or partially skipped), samples past its end are padding. Each
/// sample is matched to the keep range it overlaps most.
fn apply_edit_list(
    samples: &mut [SampleEntry],
    elst: &[boxes::ElstEntry],
    movie_timescale: u32,
    timescale: u32,
    sample_rate: u32,
) {
    let ranges = edit_list_ranges(elst, movie_timescale, timescale);
    if ranges.is_empty() || sample_rate == 0 || timescale == 0 {
        return;
    }
    for sample in samples.iter_mut() {
        let start = sample.dts;
        let end = sample.dts.saturating_add(i64::from(sample.duration));
        let mut best: Option<(i64, i64)> = None;
        let mut best_overlap = 0i64;
        for &(range_start, range_end) in &ranges {
            let overlap = end.min(range_end) - start.max(range_start);
            if overlap > best_overlap {
                best_overlap = overlap;
                best = Some((range_start, range_end));
            }
        }
        match best {
            Some((range_start, range_end)) => {
                let skip = (range_start - start).clamp(0, i64::from(sample.duration));
                let pad = (end - range_end).clamp(0, i64::from(sample.duration));
                sample.trim_start = rescale_samples(skip, sample_rate, timescale);
                sample.trim_end = rescale_samples(pad, sample_rate, timescale);
            }
            // Entirely outside every edit: drop the whole packet.
            None => {
                sample.trim_start =
                    rescale_samples(i64::from(sample.duration), sample_rate, timescale);
                sample.trim_end = 0;
            }
        }
    }
}

/// Shift sample timestamps by the first edit's media time.
///
/// FFmpeg's mov_fix_index() rewrites the index timestamps so the first sample
/// kept by the edit list starts at zero; samples trimmed from the start then
/// get negative timestamps. That is what puts the first demuxed packet on the
/// presentation timeline: -1024 for AAC priming, and a negative DTS with a
/// non-negative PTS for B-frame video whose edit list removes the lead.
fn shift_for_edit_list(
    samples: &mut [SampleEntry],
    elst: &[boxes::ElstEntry],
    movie_timescale: u32,
    timescale: u32,
) {
    let ranges = edit_list_ranges(elst, movie_timescale, timescale);
    let Some(&(start, _)) = ranges.first() else {
        return;
    };
    for sample in samples {
        sample.dts = sample.dts.saturating_sub(start);
    }
}

/// Chroma layout and precision hinted by a ProRes sample-entry fourcc.
///
/// The frame header carries the authoritative profile, but the fourcc already
/// separates 4444/4444 XQ (4:4:4) from the 422 family (4:2:2). FFmpeg decodes
/// the 4444 profiles at 12-bit precision (`decode_init` in proresdec.c sets
/// `bits_per_raw_sample = 12` for `ap4h`/`ap4x`), while every 422 profile is
/// 10-bit.
fn prores_pixel_format(fourcc: &[u8; 4]) -> PixelFormat {
    match fourcc {
        b"ap4h" | b"ap4x" => PixelFormat::Yuv444p12le,
        _ => PixelFormat::Yuv422p10le,
    }
}

// ---------------------------------------------------------------------------
// Probe function
// ---------------------------------------------------------------------------

/// Probe score for MP4 files. Returns 0-100.
fn probe_mp4(data: &ProbeData<'_>) -> i32 {
    let buf = data.buf;
    if buf.len() < 8 {
        return 0;
    }

    // Check for ftyp box at offset 0
    if buf.len() >= 8 && &buf[4..8] == b"ftyp" {
        return 90;
    }

    // Check for moov/mdat/free/wide at offset 4..8 (some files start with these)
    if buf.len() >= 8
        && (&buf[4..8] == b"moov"
            || &buf[4..8] == b"mdat"
            || &buf[4..8] == b"free"
            || &buf[4..8] == b"wide")
    {
        return 70;
    }

    // Extension-based fallback
    let filename = data.filename.to_lowercase();
    if filename.ends_with(".mp4")
        || filename.ends_with(".m4a")
        || filename.ends_with(".m4v")
        || filename.ends_with(".mov")
    {
        return 50;
    }

    0
}

// ---------------------------------------------------------------------------
// Factory registration
// ---------------------------------------------------------------------------

struct Mp4DemuxerFactory;

impl DemuxerFactory for Mp4DemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mp4",
            long_name: "MP4 (MPEG-4 Part 14)",
            extensions: "mp4,m4a,m4v,mov",
            mime_types: "video/mp4,audio/mp4",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        probe_mp4(data)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Mp4Demuxer::new()))
    }
}

inventory::submit!(&Mp4DemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muxer::{FragmentOptions, Mp4Muxer, Mp4MuxerOptions};
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::io::{BufferedIo, FileIo};
    use oxmpeg_format::muxer::Muxer;

    /// Minimal avcC extradata for tests.
    fn test_avcc() -> Vec<u8> {
        vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00,
            0x02, 0x68, 0xCE,
        ]
    }

    /// Helper: mux an MP4 file with the given video packets and return the path.
    fn mux_test_mp4(
        path: &str,
        width: u32,
        height: u32,
        packets: &[(Vec<u8>, i64, i64, i64, bool)], // (data, pts, dts, duration, is_key)
    ) {
        mux_test_mp4_with_options(
            path,
            width,
            height,
            packets,
            crate::muxer::Mp4MuxerOptions::default(),
        );
    }

    /// Same as [`mux_test_mp4`] but with explicit muxer options.
    fn mux_test_mp4_with_options(
        path: &str,
        width: u32,
        height: u32,
        packets: &[(Vec<u8>, i64, i64, i64, bool)], // (data, pts, dts, duration, is_key)
        options: crate::muxer::Mp4MuxerOptions,
    ) {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = width;
        params.height = height;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(options);
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        for (data, pts, dts, duration, is_key) in packets {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(data);
            pkt.stream_index = 0;
            pkt.pts = *pts;
            pkt.dts = *dts;
            pkt.duration = *duration;
            if *is_key {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
    }

    #[test]
    fn test_sample_index_tracks_stsd_index() {
        // Two chunks of two samples; the second chunk switches to the second
        // sample description (stsc id 2), as in extradata-reload-multi-stsd.
        let stts = [(4u32, 1u32)];
        let stsc = [(1u32, 2u32, 1u32), (2, 2, 2)];
        let sizes = [10u32, 20, 30, 40];
        let chunks = [100u64, 200];
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[],
                ctts: &[],
                sdtp: &[],
            },
            None,
        );

        assert_eq!(samples.len(), 4);
        assert_eq!(samples[0].stsd_index, 1);
        assert_eq!(samples[1].stsd_index, 1);
        assert_eq!(samples[2].stsd_index, 2);
        assert_eq!(samples[3].stsd_index, 2);
        assert_eq!(samples[0].offset, 100);
        assert_eq!(samples[1].offset, 110);
        assert_eq!(samples[2].offset, 200);
        assert_eq!(samples[3].offset, 230);
    }

    #[test]
    fn test_sample_index_marks_sdtp_disposable() {
        // Three samples: sync, plain P, disposable B (sample_is_depended_on=NO).
        let stts = [(3u32, 1u32)];
        let stsc = [(1u32, 3u32, 1u32)];
        let sizes = [10u32, 10, 10];
        let chunks = [100u64];
        let sync = [1u32];
        let sdtp = [0x20u8, 0x10, 0x18];
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &sync,
                stss_present: true,
                partial_sync_samples: &[],
                ctts: &[],
                sdtp: &sdtp,
            },
            None,
        );

        assert!(samples[0].is_keyframe);
        assert!(!samples[0].is_disposable);
        assert!(!samples[1].is_keyframe);
        assert!(!samples[1].is_disposable);
        assert!(!samples[2].is_keyframe);
        assert!(samples[2].is_disposable);

        // A short sdtp table leaves the uncovered samples non-disposable.
        let short = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &sync,
                stss_present: true,
                partial_sync_samples: &[],
                ctts: &[],
                sdtp: &[0x20],
            },
            None,
        );
        assert!(short.iter().all(|s| !s.is_disposable));
    }

    #[test]
    fn test_sample_index_marks_stss_sync_samples() {
        // Five samples, stss (1-indexed) at positions 1 and 4.
        let stts = [(5u32, 1u32)];
        let stsc = [(1u32, 5u32, 1u32)];
        let sizes = [10u32; 5];
        let chunks = [100u64];
        let sync = [1u32, 4];
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &sync,
                stss_present: true,
                partial_sync_samples: &[],
                ctts: &[],
                sdtp: &[],
            },
            None,
        );
        assert_eq!(
            samples.iter().map(|s| s.is_keyframe).collect::<Vec<_>>(),
            [true, false, false, true, false]
        );

        // Absent stss: every sample is a sync sample.
        let absent = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[],
                ctts: &[],
                sdtp: &[],
            },
            None,
        );
        assert!(absent.iter().all(|s| s.is_keyframe));
    }

    #[test]
    fn test_sample_index_stss_ffmpeg_quirks() {
        let stts = [(5u32, 1u32)];
        let stsc = [(1u32, 5u32, 1u32)];
        let sizes = [10u32; 5];
        let chunks = [100u64];
        let build = |sync: &[u32]| {
            build_sample_index(
                &SampleTables {
                    stts: &stts,
                    stsc: &stsc,
                    fixed_sample_size: 0,
                    sample_sizes: &sizes,
                    chunk_offsets: &chunks,
                    sync_samples: sync,
                    stss_present: true,
                    partial_sync_samples: &[],
                    ctts: &[],
                    sdtp: &[],
                },
                None,
            )
            .iter()
            .map(|s| s.is_keyframe)
            .collect::<Vec<_>>()
        };

        // mov_build_index() treats a table whose first entry is 0 as
        // 0-indexed (key_off = 0), so [0, 3] marks samples 1 and 4.
        assert_eq!(build(&[0, 3]), [true, false, false, true, false]);
        // The stss cursor only advances on a match: an unsorted [4, 2] marks
        // sample 4, then never finds the already-passed 2.
        assert_eq!(build(&[4, 2]), [false, false, false, true, false]);
    }

    #[test]
    fn test_sample_index_marks_stps_partial_sync() {
        // Five samples: stss lists 1 and 4, stps lists 2. FFmpeg's
        // mov_build_index() marks both tables as random access points (the
        // index has no separate partial flag), so samples 1, 2 and 4 are key.
        let stts = [(5u32, 1u32)];
        let stsc = [(1u32, 5u32, 1u32)];
        let sizes = [10u32; 5];
        let chunks = [100u64];
        let sync = [1u32, 4];
        let partial = [2u32];
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &sync,
                stss_present: true,
                partial_sync_samples: &partial,
                ctts: &[],
                sdtp: &[],
            },
            None,
        );
        assert_eq!(
            samples.iter().map(|s| s.is_keyframe).collect::<Vec<_>>(),
            [true, true, false, true, false]
        );

        // stps with an absent stss: mov_build_index() takes the stss branch
        // for every sample because keyframe_count is 0, so all samples are
        // key and stps changes nothing (an FFmpeg quirk, kept for parity).
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[1],
                ctts: &[],
                sdtp: &[],
            },
            None,
        );
        assert!(samples.iter().all(|s| s.is_keyframe));

        // A present-but-empty stss is different: mov_read_stss() sets
        // keyframe_absent, so only the stps entry (sample 2) is key.
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: true,
                partial_sync_samples: &[2],
                ctts: &[],
                sdtp: &[],
            },
            None,
        );
        assert_eq!(
            samples.iter().map(|s| s.is_keyframe).collect::<Vec<_>>(),
            [false, true, false, false, false]
        );
    }

    #[test]
    fn test_sample_index_stps_ffmpeg_quirks() {
        let stts = [(5u32, 1u32)];
        let stsc = [(1u32, 5u32, 1u32)];
        let sizes = [10u32; 5];
        let chunks = [100u64];
        let build = |sync: &[u32], stss_present: bool, partial: &[u32]| {
            build_sample_index(
                &SampleTables {
                    stts: &stts,
                    stsc: &stsc,
                    fixed_sample_size: 0,
                    sample_sizes: &sizes,
                    chunk_offsets: &chunks,
                    sync_samples: sync,
                    stss_present,
                    partial_sync_samples: partial,
                    ctts: &[],
                    sdtp: &[],
                },
                None,
            )
            .iter()
            .map(|s| s.is_keyframe)
            .collect::<Vec<_>>()
        };

        // key_off is shared by both tables and is 0 when both start at 0:
        // stss [0] matches sample 1 only, and the stps cursor never leaves
        // its first entry, so [0, 4] marks nothing else.
        assert_eq!(
            build(&[0], true, &[0, 4]),
            [true, false, false, false, false]
        );
        // The stps cursor only advances on a match, so an unsorted [4, 2]
        // marks sample 4 and then never finds the already-passed 2.
        assert_eq!(
            build(&[1], true, &[4, 2]),
            [true, false, false, true, false]
        );
        // A sample listed in both tables matches the stss branch first, so
        // the stps cursor stays on its first entry and the rest is skipped.
        assert_eq!(
            build(&[1], true, &[1, 3]),
            [true, false, false, false, false]
        );
    }

    /// Write `data` to a temp file, demux it, and return the per-packet KEY
    /// flags plus the stps entries recorded for stream 0.
    fn demux_key_flags(data: &[u8], name: &str) -> (Vec<bool>, Vec<u32>) {
        let path = std::env::temp_dir().join(format!("oxmpeg_stps_{name}.mp4"));
        std::fs::write(&path, data).unwrap();
        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut flags = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            flags.push(pkt.flags.contains(PacketFlags::KEY));
        }
        let partial = demuxer.partial_sync_samples(0).to_vec();
        std::fs::remove_file(&path).ok();
        (flags, partial)
    }

    /// Run ffprobe on `path` with `noparse` (so packet flags come from the
    /// sample tables, not from parsing the payload) and return one bool per
    /// packet, `true` for KEY. `None` when ffprobe is not installed.
    fn ffprobe_key_flags(path: &str) -> Option<Vec<bool>> {
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-fflags",
                "noparse",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=flags",
                "-of",
                "csv=p=0",
                path,
            ])
            .output()
            .ok()?;
        assert!(
            output.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(|line| line.starts_with('K'))
                .collect(),
        )
    }

    /// Build an `stps` box (full box header, entry_count, 1-based entries).
    fn stps_box(entries: &[u32]) -> Vec<u8> {
        stps_box_raw(entries.len() as u32, entries)
    }

    /// Build an `stps` box with an explicit, possibly hostile entry_count.
    fn stps_box_raw(entry_count: u32, entries: &[u32]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(16u32 + 4 * entries.len() as u32).to_be_bytes());
        b.extend_from_slice(b"stps");
        b.extend_from_slice(&0u32.to_be_bytes()); // version + flags
        b.extend_from_slice(&entry_count.to_be_bytes());
        for e in entries {
            b.extend_from_slice(&e.to_be_bytes());
        }
        b
    }

    /// Insert `box_bytes` at the end of the first `stbl` box in `data`,
    /// fixing up the size of every ancestor box (moov/trak/mdia/minf).
    fn insert_into_stbl(data: &[u8], box_bytes: &[u8]) -> Vec<u8> {
        fn walk(buf: &[u8], box_bytes: &[u8], inserted: &mut bool) -> Vec<u8> {
            let mut out = Vec::with_capacity(buf.len() + box_bytes.len());
            let mut pos = 0;
            while pos + 8 <= buf.len() {
                let size32 = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap());
                // The muxer writes mdat with a 64-bit size (size 1 + largesize).
                let (size, header_len) = match size32 {
                    0 => (buf.len() - pos, 8),
                    1 if pos + 16 <= buf.len() => (
                        u64::from_be_bytes(buf[pos + 8..pos + 16].try_into().unwrap()) as usize,
                        16,
                    ),
                    1 => break,
                    n => (n as usize, 8),
                };
                if size < header_len || pos + size > buf.len() {
                    // Malformed box: keep the rest verbatim.
                    out.extend_from_slice(&buf[pos..]);
                    break;
                }
                let end = pos + size;
                let typ = &buf[pos + 4..pos + 8];
                let body = &buf[pos + header_len..end];
                let rebuilt = if *inserted {
                    None
                } else if typ == b"stbl" {
                    let mut new_body = body.to_vec();
                    new_body.extend_from_slice(box_bytes);
                    *inserted = true;
                    Some(new_body)
                } else if matches!(typ, b"moov" | b"trak" | b"mdia" | b"minf") {
                    Some(walk(body, box_bytes, inserted))
                } else {
                    None
                };
                match rebuilt {
                    Some(new_body) => {
                        out.extend_from_slice(&(8u32 + new_body.len() as u32).to_be_bytes());
                        out.extend_from_slice(typ);
                        out.extend_from_slice(&new_body);
                    }
                    None => out.extend_from_slice(&buf[pos..end]),
                }
                pos = end;
            }
            out
        }
        let mut inserted = false;
        let out = walk(data, box_bytes, &mut inserted);
        assert!(inserted, "no stbl box found");
        out
    }

    #[test]
    fn test_demux_stps_marks_partial_sync_packets() {
        let path = std::env::temp_dir().join("oxmpeg_test_mp4_stps.mp4");
        // Five packets in decode order, keyframes at positions 1 and 4.
        let packets: Vec<(Vec<u8>, i64, i64, i64, bool)> = (0..5)
            .map(|i| (vec![0xAB; 16], i as i64, i as i64, 1i64, i == 0 || i == 3))
            .collect();
        mux_test_mp4(path.to_str().unwrap(), 320, 240, &packets);
        let original = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();

        // Without stps: stss [1, 4] alone, unchanged from before stps support.
        let (flags, partial) = demux_key_flags(&original, "none");
        assert_eq!(flags, [true, false, false, true, false]);
        assert!(partial.is_empty());

        // Add stps listing sample 2: it becomes a random access point too.
        let patched = insert_into_stbl(&original, &stps_box(&[2]));
        let (flags, partial) = demux_key_flags(&patched, "two");
        assert_eq!(flags, [true, true, false, true, false]);
        assert_eq!(partial, [2]);

        // FFmpeg's demuxer reads the same stps: KEY flags agree.
        let probe_path = std::env::temp_dir().join("oxmpeg_stps_two_probe.mp4");
        std::fs::write(&probe_path, &patched).unwrap();
        if let Some(probe) = ffprobe_key_flags(probe_path.to_str().unwrap()) {
            assert_eq!(probe, flags, "ffprobe packet flags");
        }
        std::fs::remove_file(&probe_path).ok();

        // A hostile entry_count is bounded by the entries actually present:
        // no huge allocation, and running out of input is an error (FFmpeg's
        // mov_read_stps returns AVERROR_EOF on a truncated table).
        let hostile = insert_into_stbl(&original, &stps_box_raw(u32::MAX, &[7]));
        let hostile_path = std::env::temp_dir().join("oxmpeg_stps_hostile.mp4");
        std::fs::write(&hostile_path, &hostile).unwrap();
        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(hostile_path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        assert!(demuxer.read_header(&mut io).is_err());
        std::fs::remove_file(&hostile_path).ok();
    }

    #[test]
    fn test_parse_moov_reads_ffmpeg_stps() {
        // A real ffmpeg-made QuickTime file with an MPEG-2 open GOP:
        //   ffmpeg -f lavfi -i testsrc2=size=32x32:rate=10:duration=1 \
        //          -c:v mpeg2video -g 5 -bf 2 -q:v 31 open-gop.mov
        // FFmpeg's movenc writes stss for the closed-GOP I frame and stps for
        // the open-GOP ones (mov_write_stss_tag with MOV_PARTIAL_SYNC_SAMPLE).
        let data: &[u8] = include_bytes!("../tests/data/open-gop.mov");
        let path = std::env::temp_dir().join("oxmpeg_ffmpeg_open_gop.mov");
        std::fs::write(&path, data).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let file_size = io.size().unwrap();

        // Parse the moov directly: the demuxer rejects the MPEG-2 stream
        // itself, but the stbl tables are exactly what stps lives in.
        let mut tracks = Vec::new();
        let mut chapters = Vec::new();
        let mut metadata = Metadata::new();
        let mut covers = Vec::new();
        let mut fragmented = false;
        let mut trex = Vec::new();
        let mut movie_timescale = 0u32;
        let mut movie_duration = 0u64;
        let mut pos = 0u64;
        let mut found_moov = false;
        while pos < file_size {
            io.seek(pos).unwrap();
            let header = boxes::read_box_header(&mut io).unwrap();
            let box_end = pos + header.size;
            if &header.box_type == b"moov" {
                parse_moov(
                    &mut io,
                    box_end,
                    &mut movie_timescale,
                    &mut movie_duration,
                    &mut tracks,
                    &mut chapters,
                    &mut metadata,
                    &mut covers,
                    &mut fragmented,
                    &mut trex,
                )
                .unwrap();
                found_moov = true;
                break;
            }
            pos = box_end;
        }
        assert!(found_moov, "fixture has no moov");

        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].sync_samples, [1]);
        assert_eq!(tracks[0].partial_sync_samples, [5, 8]);

        // FFmpeg's demuxer agrees: with stss [1] and stps [5, 8], packets
        // 1, 5 and 8 are KEY.
        if let Some(probe) = ffprobe_key_flags(path.to_str().unwrap()) {
            let keys: Vec<usize> = probe
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| k.then_some(i + 1))
                .collect();
            assert_eq!(keys, [1, 5, 8], "ffprobe keyframe positions");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_sample_index_dts_shift_for_negative_ctts() {
        // A ctts run of -1024 (not among the last two runs) moves DTS back by
        // 1024 so DTS stays <= PTS, matching FFmpeg's mov_update_dts_shift().
        let stts = [(4u32, 1024u32)];
        let stsc = [(1u32, 4u32, 1u32)];
        let sizes = [10u32, 20, 30, 40];
        let chunks = [100u64];
        let ctts = [(1u32, 0i32), (1, -1024), (1, 0), (1, 0)];
        let samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[],
                ctts: &ctts,
                sdtp: &[],
            },
            None,
        );
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, vec![-1024, 0, 1024, 2048]);
        // Only DTS moves: PTS keeps its original values.
        let pts: Vec<i64> = samples
            .iter()
            .map(|s| s.dts + s.cts_offset as i64)
            .collect();
        assert_eq!(pts, vec![0, 0, 2048, 3072]);
    }

    #[test]
    fn test_ctts_dts_shift_skips_last_two_entries() {
        // FFmpeg's mov_read_ctts() calls mov_update_dts_shift(sc, duration)
        // only when `i + 2 < entries`, so the last two ctts *runs* (not
        // samples) are excluded from sc->dts_shift (libavformat/mov.c).
        // With two runs, no shift is derived and DTS starts at 0.
        let stts = [(100u32, 1u32)];
        let stsc = [(1u32, 100u32, 1u32)];
        let sizes = vec![1u32; 100];
        let chunks = [100u64];
        fn tables<'a>(
            stts: &'a [(u32, u32)],
            stsc: &'a [(u32, u32, u32)],
            sizes: &'a [u32],
            chunks: &'a [u64],
            ctts: &'a [(u32, i32)],
        ) -> SampleTables<'a> {
            SampleTables {
                stts,
                stsc,
                fixed_sample_size: 0,
                sample_sizes: sizes,
                chunk_offsets: chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[],
                ctts,
                sdtp: &[],
            }
        }
        let ctts = [(50u32, -512i32), (50, 0)];
        let samples = build_sample_index(&tables(&stts, &stsc, &sizes, &chunks, &ctts), None);
        assert_eq!(samples.len(), 100);
        assert_eq!(samples[0].dts, 0);
        assert_eq!(samples[99].dts, 99);
        assert_eq!(samples[0].cts_offset, -512);
        assert_eq!(samples[49].cts_offset, -512);
        assert_eq!(samples[50].cts_offset, 0);
        let pts: Vec<i64> = samples
            .iter()
            .map(|s| s.dts + i64::from(s.cts_offset))
            .collect();
        assert_eq!(pts[0], -512);
        assert_eq!(pts[49], -463);
        assert_eq!(pts[50], 50);
        assert_eq!(pts[99], 99);

        // A third run puts the -512 run outside the last two, so
        // mov_update_dts_shift() yields 512. mov_build_index() then shifts
        // every sample's DTS back by 512 while mov_finalize_packet() adds
        // sc->dts_shift to the raw ctts offset, preserving PTS.
        let ctts3 = [(50u32, -512i32), (49, 0), (1, 0)];
        let shifted = build_sample_index(&tables(&stts, &stsc, &sizes, &chunks, &ctts3), None);
        assert_eq!(shifted[0].dts, -512);
        assert_eq!(shifted[99].dts, -413);
        assert_eq!(shifted[0].cts_offset, 0);
        assert_eq!(shifted[50].cts_offset, 512);
        let pts3: Vec<i64> = shifted
            .iter()
            .map(|s| s.dts + i64::from(s.cts_offset))
            .collect();
        assert_eq!(pts3[0], -512);
        assert_eq!(pts3[49], -463);
        assert_eq!(pts3[50], 50);
        assert_eq!(pts3[99], 99);
    }

    #[test]
    fn test_sample_index_cslg_does_not_double_shift_negative_ctts() {
        // When cslg carries a positive composition_to_dts_shift,
        // apply_cslg_shift() applies that shift once to the whole sample
        // timeline. The ctts path in build_sample_index() must not apply a
        // second shift (libavformat/mov.c: mov_read_ctts(), mov_build_index(),
        // mov_finalize_packet()).
        let stts = [(4u32, 1u32)];
        let stsc = [(1u32, 4u32, 1u32)];
        let sizes = [10u32, 20, 30, 40];
        let chunks = [100u64];
        let ctts = [(1u32, 1i32), (1, -1), (1, 1), (1, -1)];
        let cslg = boxes::Cslg {
            composition_to_dts_shift: 1,
            least_decode_to_display_delta: -1,
            greatest_decode_to_display_delta: 1,
            composition_start_time: 0,
            composition_end_time: 4,
        };
        let mut samples = build_sample_index(
            &SampleTables {
                stts: &stts,
                stsc: &stsc,
                fixed_sample_size: 0,
                sample_sizes: &sizes,
                chunk_offsets: &chunks,
                sync_samples: &[],
                stss_present: false,
                partial_sync_samples: &[],
                ctts: &ctts,
                sdtp: &[],
            },
            Some(&cslg),
        );
        apply_cslg_shift(&mut samples, Some(&cslg));
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        let pts: Vec<i64> = samples
            .iter()
            .map(|s| s.dts + i64::from(s.cts_offset))
            .collect();
        // DTS shifted back once, PTS unchanged, matching ffprobe.
        assert_eq!(dts, vec![-1, 0, 1, 2]);
        assert_eq!(pts, vec![1, 0, 3, 2]);
    }

    fn sample(dts: i64, duration: u32) -> SampleEntry {
        SampleEntry {
            offset: 0,
            size: 0,
            dts,
            cts_offset: 0,
            duration,
            is_keyframe: true,
            is_disposable: false,
            stsd_index: 1,
            trim_start: 0,
            trim_end: 0,
        }
    }

    #[test]
    fn test_edit_list_sets_priming_and_padding_trims() {
        // Four AAC frames of 1024 samples; the edit keeps media [1024, 3072).
        let mut samples = vec![
            sample(0, 1024),
            sample(1024, 1024),
            sample(2048, 1024),
            sample(3072, 1024),
        ];
        let elst = [boxes::ElstEntry {
            duration: 2048,
            media_time: 1024,
        }];
        apply_edit_list(&mut samples, &elst, 48000, 48000, 48000);

        // Frame 0 is the priming frame: the whole packet is trimmed.
        assert_eq!(samples[0].trim_start, 1024);
        assert_eq!(samples[0].trim_end, 0);
        // Frames 1 and 2 are inside the edit.
        assert_eq!(samples[1].trim_start, 0);
        assert_eq!(samples[1].trim_end, 0);
        assert_eq!(samples[2].trim_start, 0);
        assert_eq!(samples[2].trim_end, 0);
        // Frame 3 is past the edit end: dropped.
        assert_eq!(samples[3].trim_start, 1024);
    }

    /// Fragmented edit lists only shift timestamps: media time minus a
    /// leading empty edit is the offset, media time itself is the padding.
    #[test]
    fn test_fragment_edit_times() {
        // AAC priming: one open-ended edit at 1024.
        let priming = [boxes::ElstEntry {
            duration: 0,
            media_time: 1024,
        }];
        assert_eq!(fragment_edit_times(&priming, 1000, 44100), (1024, 1024));

        // Start delay: empty edit of 1 s (movie timescale 1000) then the
        // real edit at 0. The offset is negative, so timestamps move forward.
        let delay = [
            boxes::ElstEntry {
                duration: 1000,
                media_time: -1,
            },
            boxes::ElstEntry {
                duration: 0,
                media_time: 0,
            },
        ];
        assert_eq!(
            fragment_edit_times(&delay, 1000, 44100),
            (-44100, 0),
            "the empty edit is rescaled to track timescale"
        );

        // No edit list: no shift.
        assert_eq!(fragment_edit_times(&[], 1000, 44100), (0, 0));
    }

    #[test]
    fn test_edit_list_rescales_movie_timescale() {
        // The elst segment duration is in movie timescale units (24000 here),
        // media_time in track timescale units (48000). 3000 movie units is
        // 0.125 s, i.e. 6000 samples at 48 kHz.
        let mut samples: Vec<SampleEntry> = (0..6).map(|i| sample(i * 1024, 1024)).collect();
        let elst = [boxes::ElstEntry {
            duration: 3000,
            media_time: 0,
        }];
        apply_edit_list(&mut samples, &elst, 24000, 48000, 48000);
        for s in &samples[..5] {
            assert_eq!(s.trim_start, 0);
            assert_eq!(s.trim_end, 0);
        }
        // Sample 5 spans [5120, 6144): 144 samples past the edit end.
        assert_eq!(samples[5].trim_start, 0);
        assert_eq!(samples[5].trim_end, 144);
    }

    #[test]
    fn test_edit_list_shifts_timeline_to_presentation() {
        // The edit starts at media time 1024: the first sample precedes it
        // and moves to -1024, the first kept sample starts at zero.
        let mut samples: Vec<SampleEntry> = (0..4).map(|i| sample(i * 1024, 1024)).collect();
        let elst = [boxes::ElstEntry {
            duration: 2048,
            media_time: 1024,
        }];
        shift_for_edit_list(&mut samples, &elst, 48000, 48000);
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, vec![-1024, 0, 1024, 2048]);
    }

    #[test]
    fn test_demux_roundtrip() {
        let path = "/tmp/oxmpeg_test_mp4_demux_roundtrip.mp4";

        // Write 5 packets with varying sizes
        let packets: Vec<(Vec<u8>, i64, i64, i64, bool)> = (0..5)
            .map(|i| (vec![0xAA; 100 + i * 20], i as i64, i as i64, 1i64, i == 0))
            .collect();
        mux_test_mp4(path, 320, 240, &packets);

        // Now demux it
        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();

        // Verify stream info
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
        assert_eq!(header.streams[0].codec_params.width, 320);
        assert_eq!(header.streams[0].codec_params.height, 240);
        assert!(!header.streams[0].codec_params.extradata.is_empty());

        // Read all packets back
        let mut read_packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => read_packets.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected error: {e:?}"),
            }
        }

        // Verify packet count and sizes
        assert_eq!(read_packets.len(), 5);
        for (i, pkt) in read_packets.iter().enumerate() {
            assert_eq!(pkt.data.size(), 100 + i * 20, "packet {i} size mismatch");
            assert_eq!(pkt.stream_index, 0);
            assert_eq!(pkt.dts, i as i64);
            assert_eq!(pkt.duration, 1);
        }

        // First packet should be keyframe
        assert!(read_packets[0].flags.contains(PacketFlags::KEY));
        // Others should not
        for pkt in &read_packets[1..] {
            assert!(!pkt.flags.contains(PacketFlags::KEY));
        }

        std::fs::remove_file(path).ok();
    }

    #[test]
    fn test_metadata_roundtrip() {
        let path = "/tmp/oxmpeg_test_mp4_metadata_roundtrip.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        muxer.set_metadata("title", "Metadata Title").unwrap();
        muxer.set_metadata("artist", "Some Artist").unwrap();
        muxer.set_metadata("album", "An Album").unwrap();
        muxer.set_metadata("comment", "A comment").unwrap();
        muxer.set_metadata("date", "2026").unwrap();
        muxer.set_metadata("genre", "Electronic").unwrap();
        muxer.set_metadata("copyright", "(c) 2026").unwrap();
        muxer.set_metadata("track", "3/11").unwrap();
        muxer.set_metadata("disc", "1/2").unwrap();
        muxer.set_metadata("media_type", "9").unwrap();
        muxer.set_metadata("compilation", "1").unwrap();
        muxer.set_metadata("episode_sort", "4").unwrap();
        // ©too is read back under FFmpeg's demux name "encoder".
        muxer.set_metadata("encoding_tool", "oxmpeg").unwrap();

        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0xAA; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();

        assert_eq!(header.metadata.get("title"), Some("Metadata Title"));
        assert_eq!(header.metadata.get("artist"), Some("Some Artist"));
        assert_eq!(header.metadata.get("album"), Some("An Album"));
        assert_eq!(header.metadata.get("comment"), Some("A comment"));
        assert_eq!(header.metadata.get("date"), Some("2026"));
        assert_eq!(header.metadata.get("genre"), Some("Electronic"));
        assert_eq!(header.metadata.get("copyright"), Some("(c) 2026"));
        assert_eq!(header.metadata.get("track"), Some("3/11"));
        assert_eq!(header.metadata.get("disc"), Some("1/2"));
        assert_eq!(header.metadata.get("media_type"), Some("9"));
        assert_eq!(header.metadata.get("compilation"), Some("1"));
        assert_eq!(header.metadata.get("episode_sort"), Some("4"));
        assert_eq!(header.metadata.get("encoder"), Some("oxmpeg"));

        // ffprobe must see the same tags.
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format_tags",
                "-of",
                "json",
                path,
            ])
            .output();
        std::fs::remove_file(path).ok();
        if let Ok(result) = output {
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let stdout = String::from_utf8_lossy(&result.stdout);
            for expected in [
                "\"title\": \"Metadata Title\"",
                "\"artist\": \"Some Artist\"",
                "\"album\": \"An Album\"",
                "\"comment\": \"A comment\"",
                "\"date\": \"2026\"",
                "\"genre\": \"Electronic\"",
                "\"track\": \"3/11\"",
                "\"disc\": \"1/2\"",
            ] {
                assert!(
                    stdout.contains(expected),
                    "ffprobe output missing {expected}: {stdout}"
                );
            }
        }
    }

    #[test]
    fn test_quicktime_udta_string() {
        let path = "/tmp/oxmpeg_test_mp4_qt_udta.mp4";
        let text = b"QuickTime Title";

        // A QuickTime-style udta string: atom size, atom type, 16-bit string
        // length, 16-bit language, then the text.
        let mut content = Vec::new();
        content.extend_from_slice(&((8 + 4 + text.len()) as u32).to_be_bytes());
        content.extend_from_slice(b"\xa9nam");
        content.extend_from_slice(&(text.len() as u16).to_be_bytes());
        content.extend_from_slice(&0x55C4u16.to_be_bytes());
        content.extend_from_slice(text);

        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        io.write_bytes(&content).unwrap();
        io.flush().unwrap();
        drop(io);

        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let mut metadata = Metadata::new();
        let mut chapters = Vec::new();
        let mut covers = Vec::new();
        parse_udta(
            &mut io,
            content.len() as u64,
            &mut chapters,
            &mut metadata,
            &mut covers,
        )
        .unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(metadata.get("title"), Some("QuickTime Title"));
    }

    /// QuickTime `mdta` metadata: the `keys` table names the tags and `ilst`
    /// entries are indexed by their 1-based position instead of a 4CC.
    #[test]
    fn test_mdta_keys_roundtrip() {
        let path = "/tmp/oxmpeg_test_mp4_mdta.mp4";
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10];
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        muxer.set_option("movflags", "use_metadata_tags").unwrap();
        muxer
            .set_metadata("com.apple.quicktime.creationdate", "2024-01-02T03:04:05Z")
            .unwrap();
        muxer
            .set_metadata("com.apple.quicktime.location.ISO6709", "+12.3456-012.3456/")
            .unwrap();
        muxer.set_metadata("title", "Mdta Title").unwrap();

        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0xAA; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // The file must carry an mdta handler and a keys box.
        let data = std::fs::read(path).expect("read file");
        assert!(data.windows(4).any(|w| w == b"mdta"));
        assert!(data.windows(4).any(|w| w == b"keys"));

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(
            header.metadata.get("com.apple.quicktime.creationdate"),
            Some("2024-01-02T03:04:05Z")
        );
        assert_eq!(
            header.metadata.get("com.apple.quicktime.location.ISO6709"),
            Some("+12.3456-012.3456/")
        );
        assert_eq!(header.metadata.get("title"), Some("Mdta Title"));
    }

    /// An FFmpeg-made `mdta` file (`-movflags use_metadata_tags`) demuxes
    /// under the key strings from its `keys` box.
    #[test]
    fn test_mdta_ffmpeg_file() {
        let path = "/tmp/oxmpeg_test_mp4_mdta_ffmpeg.m4a";
        let output = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=duration=0.1",
                "-c:a",
                "aac",
                "-metadata",
                "com.apple.quicktime.creationdate=2024-01-02T03:04:05Z",
                "-metadata",
                "com.apple.quicktime.location.ISO6709=+12.3456-012.3456/",
                "-movflags",
                "use_metadata_tags",
                path,
            ])
            .output();
        let Ok(output) = output else {
            return; // ffmpeg not installed
        };
        if !output.status.success() {
            return;
        }

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(
            header.metadata.get("com.apple.quicktime.creationdate"),
            Some("2024-01-02T03:04:05Z")
        );
        assert_eq!(
            header.metadata.get("com.apple.quicktime.location.ISO6709"),
            Some("+12.3456-012.3456/")
        );
        assert!(
            header
                .metadata
                .get("encoder")
                .unwrap_or_default()
                .starts_with("Lavf")
        );

        // Remux with use_metadata_tags: every demuxed key must survive.
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10];
        let stream = Stream::new(0, params);
        let mut muxer = Mp4Muxer::new();
        muxer.set_option("movflags", "use_metadata_tags").unwrap();
        for (key, value) in header.metadata.iter() {
            muxer.set_metadata(key, value).unwrap();
        }
        let remux_path = "/tmp/oxmpeg_test_mp4_mdta_remux.m4a";
        let file_io = FileIo::create(remux_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0xAA; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(remux_path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let remuxed = demuxer.read_header(&mut io).unwrap();
        std::fs::remove_file(remux_path).ok();
        assert_eq!(
            remuxed.metadata.get("com.apple.quicktime.creationdate"),
            Some("2024-01-02T03:04:05Z")
        );
        assert_eq!(
            remuxed.metadata.get("com.apple.quicktime.location.ISO6709"),
            Some("+12.3456-012.3456/")
        );
        assert_eq!(
            remuxed.metadata.get("encoder"),
            header.metadata.get("encoder")
        );
    }

    #[test]
    fn test_qt_chapter_title_decoding() {
        // UTF-8: 16-bit title length followed by the bytes.
        assert_eq!(
            parse_qt_chapter_title(b"\x00\x05Intro"),
            Some("Intro".into())
        );
        // Empty title.
        assert_eq!(parse_qt_chapter_title(b"\x00\x00"), Some(String::new()));
        // One-byte title: no room for a BOM.
        assert_eq!(parse_qt_chapter_title(b"\x00\x01A"), Some("A".into()));
        // A length beyond the sample is ignored (FFmpeg skips the sample).
        assert_eq!(parse_qt_chapter_title(b"\x00\x10short"), None);

        // UTF-16BE and UTF-16LE, distinguished by the BOM.
        let utf16: Vec<u16> = "Hi".encode_utf16().collect();
        let mut be = vec![0, 2, 0xfe, 0xff];
        be.extend(utf16.iter().flat_map(|u| u.to_be_bytes()));
        assert_eq!(parse_qt_chapter_title(&be), Some("Hi".into()));
        let mut le = vec![0, 2, 0xff, 0xfe];
        le.extend(utf16.iter().flat_map(|u| u.to_le_bytes()));
        assert_eq!(parse_qt_chapter_title(&le), Some("Hi".into()));
    }

    #[test]
    fn test_tmcd_info_from_extradata() {
        // Layout of mov_parse_stsd_data(): flags, timecode flags, timescale,
        // frame duration, frame count.
        let mut data = vec![0u8; 18];
        data[4..8].copy_from_slice(&1u32.to_be_bytes());
        data[8..12].copy_from_slice(&30000u32.to_be_bytes());
        data[12..16].copy_from_slice(&1001u32.to_be_bytes());
        data[16] = 30;
        let info = TmcdInfo::from_extradata(&data).expect("tmcd info");
        assert_eq!(info.flags, 1);
        assert_eq!(info.rate(), Rational::new(30000, 1001));
        assert_eq!(info.nb_frames, 30);
        // Truncated entries are rejected.
        assert!(TmcdInfo::from_extradata(&data[..16]).is_none());
    }

    #[test]
    fn test_demux_probe() {
        // ftyp header → score 90
        let mut ftyp_buf = vec![0u8; 32];
        ftyp_buf[4..8].copy_from_slice(b"ftyp");
        let probe = ProbeData {
            filename: "test.mp4",
            buf: &ftyp_buf,
        };
        assert_eq!(probe_mp4(&probe), 90);

        // moov header → score 70
        let mut moov_buf = vec![0u8; 32];
        moov_buf[4..8].copy_from_slice(b"moov");
        let probe = ProbeData {
            filename: "test.bin",
            buf: &moov_buf,
        };
        assert_eq!(probe_mp4(&probe), 70);

        // Extension only → score 50
        let probe = ProbeData {
            filename: "test.mp4",
            buf: &[0u8; 32],
        };
        assert_eq!(probe_mp4(&probe), 50);

        // No match → score 0
        let probe = ProbeData {
            filename: "test.wav",
            buf: b"RIFF....WAVE",
        };
        assert_eq!(probe_mp4(&probe), 0);
    }

    #[test]
    fn test_demux_seek() {
        let path = "/tmp/oxmpeg_test_mp4_demux_seek.mp4";

        // Write packets with keyframes at 0 and 3
        let packets: Vec<(Vec<u8>, i64, i64, i64, bool)> = (0..6)
            .map(|i| {
                let is_key = i == 0 || i == 3;
                (vec![i as u8; 50], i as i64, i as i64, 1i64, is_key)
            })
            .collect();
        mux_test_mp4(path, 320, 240, &packets);

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();

        // Seek to DTS=4 — should snap back to keyframe at DTS=3
        demuxer.seek(&mut io, 0, 4, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 3);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        // Seek to DTS=0 — should be at the beginning
        demuxer.seek(&mut io, 0, 0, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 0);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        std::fs::remove_file(path).ok();
    }

    /// Fragmented file with a trailing mfra: the index is parsed at header
    /// time and seek() uses it to land on the fragment start.
    #[test]
    fn test_demux_fragmented_seek_uses_mfra() {
        let path = "/tmp/oxmpeg_test_mp4_frag_seek.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            fragment: Some(FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..6i64 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0x40 + i as u8; 32]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            // Keyframes at 0 and 3: two fragments of three samples.
            if i == 0 || i == 3 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();

        // The trailing mfra was parsed: one entry per fragment start.
        let entries = demuxer.tracks[0].mfra_entries.clone();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].time, 0);
        assert_eq!(entries[1].time, 3);
        // Timestamp 4 falls in the second fragment, whose first sample is 3.
        assert_eq!(demuxer.tracks[0].mfra_sample_for(4), Some(3));

        demuxer.seek(&mut io, 0, 4, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 3);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        demuxer.seek(&mut io, 0, 0, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 0);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        std::fs::remove_file(path).ok();
    }

    /// The demuxer reads `sidx` (written by the muxer between `moov` and the
    /// first `moof`) and uses its (time, moof offset) entries for seeking,
    /// mirroring `test_demux_fragmented_seek_uses_mfra`.
    #[test]
    fn test_demux_fragmented_seek_uses_sidx() {
        let path = "/tmp/oxmpeg_test_mp4_sidx_seek.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            fragment: Some(FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..6i64 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0x40 + i as u8; 32]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            // Keyframes at 0 and 3: two fragments of three samples.
            if i == 0 || i == 3 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();

        // The sidx segment index was parsed: one entry per fragment start.
        let entries = demuxer.tracks[0].sidx_entries.clone();
        assert!(!entries.is_empty(), "sidx entries should be parsed");
        assert_eq!(entries[0].time, 0);
        // Timestamp 4 falls in the second fragment, whose first sample is 3.
        assert_eq!(demuxer.tracks[0].sidx_sample_for(4), Some(3));

        demuxer.seek(&mut io, 0, 4, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 3);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        demuxer.seek(&mut io, 0, 0, SeekFlags::BACKWARD).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.dts, 0);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        std::fs::remove_file(path).ok();
    }

    #[test]
    fn test_demux_cts_offsets() {
        let path = "/tmp/oxmpeg_test_mp4_demux_cts.mp4";

        // Mux with CTS offsets (PTS != DTS for B-frame reordering)
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        // DTS order: 0, 1, 2, 3
        // PTS order: 1, 0, 3, 2 (simulating B-frame reorder)
        let frame_data: Vec<(i64, i64, bool)> = vec![
            (1, 0, true),  // I-frame: pts=1, dts=0
            (0, 1, false), // B-frame: pts=0, dts=1
            (3, 2, false), // P-frame: pts=3, dts=2
            (2, 3, false), // B-frame: pts=2, dts=3
        ];

        for (pts, dts, is_key) in &frame_data {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 64]);
            pkt.stream_index = 0;
            pkt.pts = *pts;
            pkt.dts = *dts;
            pkt.duration = 1;
            if *is_key {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Demux and verify PTS/DTS
        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();

        let mut read_pkts = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => read_pkts.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected error: {e:?}"),
            }
        }

        assert_eq!(read_pkts.len(), 4);
        // The cslg shift (1, from the -1 ctts entry) moves the decode
        // baseline back: DTS starts at -1 and stays monotonic, while the
        // composition offsets are raised by 1 and PTS is unchanged. This
        // mirrors FFmpeg's sc->dts_shift in mov_build_index() and
        // mov_finalize_packet() (libavformat/mov.c); cslg shifts the timeline
        // only once instead of stacking a second ctts-derived shift.
        for (i, pkt) in read_pkts.iter().enumerate() {
            assert_eq!(pkt.dts, i as i64 - 1, "dts mismatch at {i}");
        }
        // Verify PTS matches what we wrote
        assert_eq!(read_pkts[0].pts, 1); // I: pts=1, dts=-1
        assert_eq!(read_pkts[1].pts, 0); // B: pts=0, dts=0
        assert_eq!(read_pkts[2].pts, 3); // P: pts=3, dts=1
        assert_eq!(read_pkts[3].pts, 2); // B: pts=2, dts=2

        // ffprobe on the same file must report the same timeline.
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_packets",
                "-show_entries",
                "packet=pts,dts",
                "-of",
                "csv=p=0",
                path,
            ])
            .output();
        if let Ok(result) = output {
            assert!(result.status.success(), "ffprobe failed");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let first = stdout.lines().next().unwrap_or_default();
            assert!(first.starts_with("1,-1"), "ffprobe first packet: {first}");
        }

        std::fs::remove_file(path).ok();
    }

    #[test]
    fn test_demux_faststart() {
        let path = "/tmp/oxmpeg_test_mp4_demux_faststart.mp4";

        // Use faststart (moov before mdat)
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 30);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = crate::muxer::Mp4Muxer::with_options(crate::muxer::Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 80]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Demux — faststart puts moov before mdat, demuxer should handle both layouts
        let mut demuxer = Mp4Demuxer::new();
        let file_io = FileIo::open(path).expect("open file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();

        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.width, 160);
        assert_eq!(header.streams[0].codec_params.height, 120);

        let mut count = 0;
        while demuxer.read_packet(&mut io).is_ok() {
            count += 1;
        }
        assert_eq!(count, 3);

        std::fs::remove_file(path).ok();
    }

    /// stz2 (compact sample sizes) parses into the same packets as the stsz
    /// equivalent of the same stream.
    #[test]
    fn test_demux_stz2_matches_stsz() {
        let stsz_path = "/tmp/oxmpeg_test_mp4_stz2_stsz.mp4";
        let stz2_path = "/tmp/oxmpeg_test_mp4_stz2_compact.mp4";
        let packets: Vec<(Vec<u8>, i64, i64, i64, bool)> = vec![
            (vec![1u8; 64], 0, 0, 1, true),
            (vec![2u8; 32], 1, 1, 1, false),
            (vec![3u8; 100], 2, 2, 1, false),
        ];
        mux_test_mp4(stsz_path, 320, 240, &packets);
        mux_test_mp4_with_options(
            stz2_path,
            320,
            240,
            &packets,
            crate::muxer::Mp4MuxerOptions {
                compact_sample_sizes: true,
                ..Default::default()
            },
        );

        // The compact file really is 8-bit stz2 (sizes 32..100), not stsz.
        let data = std::fs::read(stz2_path).unwrap();
        let pos = data
            .windows(4)
            .position(|w| w == b"stz2")
            .expect("stz2 box");
        assert_eq!(data[pos + 11], 8, "expected an 8-bit stz2 field");
        assert!(!data.windows(4).any(|w| w == b"stsz"));

        let read_packets = |path: &str| -> Vec<(Vec<u8>, i64, i64, i64, bool)> {
            let mut demuxer = Mp4Demuxer::new();
            let file_io = FileIo::open(path).expect("open file");
            let mut io = BufferedIo::new(Box::new(file_io));
            demuxer.read_header(&mut io).unwrap();
            let mut out = Vec::new();
            while let Ok(pkt) = demuxer.read_packet(&mut io) {
                out.push((
                    pkt.data.data().to_vec(),
                    pkt.pts,
                    pkt.dts,
                    pkt.duration,
                    pkt.flags.contains(PacketFlags::KEY),
                ));
            }
            out
        };

        let from_stsz = read_packets(stsz_path);
        let from_stz2 = read_packets(stz2_path);
        assert_eq!(from_stz2, from_stsz, "stz2 packets differ from stsz");

        std::fs::remove_file(stsz_path).ok();
        std::fs::remove_file(stz2_path).ok();
    }
}
