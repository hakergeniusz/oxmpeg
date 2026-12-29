// MP4 muxer implementation.
//
// Two-pass approach: mdat is written first (incrementally), moov is written at
// the end with all sample tables. Requires a seekable output.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::color_primaries::ColorPrimaries;
use oxmpeg_core::color_trc::ColorTransferCharacteristic;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::Muxer;

use crate::atoms::{self, FragSample};
use crate::boxes::{parse_creation_time_unix, unix_seconds_to_creation_time};
use crate::timecode;

/// Per-track state accumulated during muxing.
pub struct TrackState {
    pub stream_index: usize,
    pub codec_id: CodecId,
    pub media_type: MediaType,
    pub timescale: u32,

    // Video
    pub width: u32,
    pub height: u32,
    /// Color description carried into the `colr` box of the sample entry.
    pub color_range: ColorRange,
    pub color_space: ColorSpace,
    pub color_primaries: ColorPrimaries,
    pub color_trc: ColorTransferCharacteristic,

    // Audio
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub bit_rate: i64,

    pub extradata: Vec<u8>,

    /// ISO 639-2/T language of the track (`Stream::metadata["language"]`),
    /// packed into the mdhd language field. `None` writes "und".
    pub language: Option<String>,
    /// Track title (`Stream::metadata["title"]`), written as `udta/name`
    /// like FFmpeg's mov_write_track_metadata().
    pub title: Option<String>,
    /// `creation_time` from stream metadata, in seconds since the QuickTime
    /// epoch (1904-01-01). 0 when unset.
    pub creation_time: u64,

    // Sample table data (accumulated during write_packet)
    pub sample_count: u32,
    pub sample_sizes: Vec<u32>,
    pub sample_durations: Vec<u32>,
    pub chunk_offsets: Vec<u64>,
    pub sync_samples: Vec<u32>,
    pub cts_offsets: Vec<i32>,
    pub has_cts: bool,
    /// Per-sample `AV_PKT_FLAG_DISPOSABLE`, parallel to the sample tables.
    /// The `sdtp` box is written only when a video sample is disposable,
    /// matching FFmpeg's `has_disposable` gate in movenc.c.
    pub sample_disposable: Vec<bool>,

    pub duration_ts: u64,

    /// Samples trimmed from the start of the track by the edit list
    /// (encoder priming), accumulated from packet trims.
    pub edit_trim_start: u64,
    /// Samples trimmed from the end of the track by the edit list
    /// (encoder padding), accumulated from packet trims.
    pub edit_trim_end: u64,

    // Subtitle (tx3g) defaults, derived from the stream extradata in
    // `write_header`: a verbatim timed-text config when the extradata
    // already is one (stream copy from an MP4), the ASS header styles when
    // the extradata is an ASS script header, otherwise FFmpeg's default
    // ASS style (Arial, 16pt, white), matching the header FFmpeg's SRT
    // demuxer synthesizes so movtextdec round-trips stay tag-free.
    /// Verbatim tx3g configuration bytes (display flags through the `ftab`
    /// box), written into the sample entry unchanged when present.
    pub tx3g_config: Option<Vec<u8>>,
    /// Font names of the `ftab` box, in font-ID order (ID = index + 1).
    pub tx3g_fonts: Vec<String>,
    pub tx3g_default_font_id: u16,
    pub tx3g_default_flags: u8,
    pub tx3g_default_fontsize: u8,
    /// RGBA text color of the default style record.
    pub tx3g_default_color: u32,
    /// RGBA background color of the default style.
    pub tx3g_bg_color: u32,
    /// ASS styles parsed from an ASS-header extradata, for resolving ASS
    /// packet style names during conversion.
    pub ass_styles: Vec<AssStyleInfo>,
    /// Whether the last subtitle sample written is an empty end sample
    /// (FFmpeg's `last_sample_is_subtitle_end` in movenc.c).
    pub subtitle_last_is_end: bool,

    // Fragmented output (only used when fragmentation is enabled).
    /// Samples buffered for the fragment currently being built.
    pub frag_samples: Vec<FragSample>,
    /// One record per written fragment, for the `sidx` segment index
    /// (`MOVFragmentInfo` in FFmpeg's movenc.h).
    pub frag_infos: Vec<FragInfo>,
    /// DTS of the first sample of the track: the `tfdt` base for fragmented
    /// output, and the composition lead removed by the edit list otherwise.
    pub start_dts: Option<i64>,

    /// Synthetic QuickTime chapter text track (`mov_create_chapter_track()`
    /// in FFmpeg's movenc.c), written from the container chapters. It has no
    /// backing stream; its samples are the chapter titles.
    pub chapter_track: bool,

    /// Synthetic QuickTime timecode track (`tmcd`), written when a video
    /// stream carries `timecode` metadata. Like the chapter track it has no
    /// backing stream; its single sample is the starting frame number.
    pub tmcd: Option<TmcdTrackInfo>,
    /// Cover-art stream (`AV_DISPOSITION_ATTACHED_PIC`). No samples are
    /// written for it; its first packet is stored in `cover_image` and
    /// emitted as a `covr` atom in the moov `udta/meta/ilst` box
    /// (`is_cover_image()` in FFmpeg's movenc.c).
    pub attached_pic: bool,
    /// Cover image bytes captured from the attached-pic stream.
    pub cover_image: Option<Vec<u8>>,
}

/// Sample-entry fields of a synthetic QuickTime timecode track.
#[derive(Debug, Clone, Copy)]
pub struct TmcdTrackInfo {
    /// Timecode flags (`MOV_TIMECODE_FLAG_*` in movenc.c): 1 = drop frame.
    pub flags: u32,
    /// Frame duration in the track timescale.
    pub frame_duration: u32,
    /// Rounded frames per second, stored as one byte in the sample entry.
    pub nb_frames: u8,
    /// Track index of the video track this timecode describes.
    pub source_track_index: usize,
}

/// One written fragment as seen by the segment index (`MOVFragmentInfo` in
/// FFmpeg's movenc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FragInfo {
    /// File offset of the fragment's `moof`, before any `sidx` insertion.
    pub moof_offset: u64,
    /// Size of the whole subsegment: `moof` plus `mdat`, headers included.
    pub size: u64,
    /// Media duration of this track's samples in the fragment, in the
    /// track timescale.
    pub duration: u64,
    /// Presentation time of the first sample in the track timeline (the
    /// `tfdt` base plus its composition offset), clamped to zero.
    pub time: i64,
    /// Whether the fragment starts with a sync sample (a SAP).
    pub starts_with_sap: bool,
}

/// One ASS `[V4+ Styles]` row, reduced to what timed-text styling needs.
#[derive(Debug, Clone)]
pub struct AssStyleInfo {
    pub name: String,
    pub font_name: String,
    pub font_size: u8,
    /// Primary color as RGBA (converted from ASS `&HAABBGGRR&`).
    pub primary_color: u32,
    /// Back (background) color as RGBA.
    pub back_color: u32,
    /// Face-style flags: 1 bold, 2 italic, 4 underline (tx3g bit order).
    pub flags: u8,
}

impl TrackState {
    /// Media duration left after the edit-list trims.
    pub fn presentation_duration_ts(&self) -> u64 {
        self.duration_ts
            .saturating_sub(self.edit_trim_start)
            .saturating_sub(self.edit_trim_end)
    }

    /// Media time where presentation starts, in track timescale units.
    ///
    /// This is the larger of the priming trim and the negative composition
    /// lead (`-start_dts`): with B-frames the first packet usually has
    /// `dts < pts`, so the sample table's DTS timeline starts before the
    /// first presented sample (FFmpeg's `start_ct` in `mov_write_edts_tag`).
    pub fn edit_media_time(&self) -> u64 {
        let negative_lead = match self.start_dts {
            Some(dts) if dts < 0 => dts.unsigned_abs(),
            _ => 0,
        };
        self.edit_trim_start.max(negative_lead)
    }

    /// Whether the track needs an edit list for priming/padding trims or a
    /// negative composition lead.
    pub fn has_edit_list(&self) -> bool {
        self.edit_media_time() > 0 || self.edit_trim_end > 0
    }

    /// Whether the initial moov of a fragmented file needs an edit list for
    /// this track: encoder priming to trim or a nonzero start offset to
    /// express as an empty edit. The fragmented edit list has no duration,
    /// so padding trims alone do not need one.
    pub fn fragmented_edit_needed(&self) -> bool {
        self.edit_trim_start > 0 || self.start_dts.is_some_and(|dts| dts != 0)
    }

    /// Synthetic QuickTime chapter text track (`mov_create_chapter_track()`
    /// in FFmpeg's movenc.c). The samples are written in the trailer, after
    /// every media sample, so the track starts empty.
    fn chapter_track(timescale: u32) -> Self {
        Self {
            // Never matches a packet's stream index.
            stream_index: usize::MAX,
            codec_id: CodecId::SubText,
            media_type: MediaType::Subtitle,
            timescale,
            width: 0,
            height: 0,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_rate: 0,
            channels: 0,
            bits_per_sample: 0,
            bit_rate: 0,
            extradata: Vec::new(),
            language: None,
            title: None,
            creation_time: 0,
            sample_count: 0,
            sample_sizes: Vec::new(),
            sample_durations: Vec::new(),
            chunk_offsets: Vec::new(),
            sync_samples: Vec::new(),
            cts_offsets: Vec::new(),
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts: 0,
            edit_trim_start: 0,
            edit_trim_end: 0,
            tx3g_config: None,
            tx3g_fonts: Vec::new(),
            tx3g_default_font_id: 1,
            tx3g_default_flags: 0,
            tx3g_default_fontsize: 0x12,
            tx3g_default_color: 0xFFFF_FFFF,
            tx3g_bg_color: 0,
            ass_styles: Vec::new(),
            subtitle_last_is_end: false,
            frag_samples: Vec::new(),
            frag_infos: Vec::new(),
            start_dts: None,
            chapter_track: true,
            tmcd: None,
            attached_pic: false,
            cover_image: None,
        }
    }

    /// Synthetic QuickTime timecode track (`tmcd`). It carries one sample,
    /// the starting frame number, whose duration spans the source track.
    fn tmcd_track(timescale: u32, info: TmcdTrackInfo) -> Self {
        Self {
            // Never matches a packet's stream index.
            stream_index: usize::MAX,
            codec_id: CodecId::None,
            media_type: MediaType::Data,
            timescale,
            width: 0,
            height: 0,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_rate: 0,
            channels: 0,
            bits_per_sample: 0,
            bit_rate: 0,
            extradata: Vec::new(),
            language: None,
            title: None,
            sample_count: 0,
            sample_sizes: Vec::new(),
            sample_durations: Vec::new(),
            chunk_offsets: Vec::new(),
            sync_samples: Vec::new(),
            cts_offsets: Vec::new(),
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts: 0,
            edit_trim_start: 0,
            edit_trim_end: 0,
            tx3g_config: None,
            tx3g_fonts: Vec::new(),
            tx3g_default_font_id: 1,
            tx3g_default_flags: 0,
            tx3g_default_fontsize: 0x12,
            tx3g_default_color: 0xFFFF_FFFF,
            tx3g_bg_color: 0,
            ass_styles: Vec::new(),
            subtitle_last_is_end: false,
            frag_samples: Vec::new(),
            frag_infos: Vec::new(),
            start_dts: None,
            chapter_track: false,
            creation_time: 0,
            tmcd: Some(info),
            attached_pic: false,
            cover_image: None,
        }
    }
}

/// Length of the NAL unit length field of an avcC sample entry
/// (`lengthSizeMinusOne + 1`, ISO/IEC 14496-15 5.3.3.1.1), defaulting to 4
/// when the extradata is not an avcC record.
fn avcc_length_size(extradata: &[u8]) -> usize {
    if extradata.len() >= 5 && extradata[0] == 1 {
        (extradata[4] & 0x03) as usize + 1
    } else {
        4
    }
}

/// Whether `data` starts with an Annex B start code (`00 00 01` or
/// `00 00 00 01`).
fn starts_with_start_code(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// Whether `data` is exactly a sequence of length-prefixed NAL units, the
/// framing an avcC sample entry announces. Used to leave already-conforming
/// samples alone: a 1-byte NAL (an access unit delimiter, say) prefixed with
/// a 4-byte length is byte-identical to an Annex B start code.
fn parses_as_nalff(data: &[u8], length_size: usize) -> bool {
    let mut pos = 0;
    let mut count = 0;
    while pos + length_size <= data.len() {
        let mut len = 0usize;
        for &byte in &data[pos..pos + length_size] {
            len = (len << 8) | byte as usize;
        }
        pos += length_size;
        if len == 0 || pos + len > data.len() {
            return false;
        }
        // NAL header sanity: forbidden_zero_bit clear, a real unit type.
        if data[pos] & 0x80 != 0 || data[pos] & 0x1f == 0 {
            return false;
        }
        pos += len;
        count += 1;
    }
    pos == data.len() && count > 0
}

/// Append `nal` with a `length_size`-byte big-endian length prefix, trimming
/// the trailing zero bytes that Annex B framing leaves before a start code.
fn push_length_prefixed(out: &mut Vec<u8>, nal: &[u8], length_size: usize) {
    let mut end = nal.len();
    while end > 0 && nal[end - 1] == 0 {
        end -= 1;
    }
    let nal = &nal[..end];
    if nal.is_empty() {
        return;
    }
    let len = (nal.len() as u32).to_be_bytes();
    out.extend_from_slice(&len[4 - length_size..]);
    out.extend_from_slice(nal);
}

/// Re-frame one Annex B access unit as length-prefixed NAL units, the
/// conversion FFmpeg's mov muxer performs in `mov_write_packet()` via
/// `ff_nal_parse_units()` (`libavformat/nal.c`): trailing zero bytes of each
/// NAL unit are dropped and each unit is prefixed with its length.
fn annexb_to_nalff(data: &[u8], length_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut pos = 0;
    // Start of the NAL unit after the last start code seen.
    let mut nal_start: Option<usize> = None;
    while pos + 2 < data.len() {
        if data[pos] == 0 && data[pos + 1] == 0 && data[pos + 2] == 1 {
            if let Some(start) = nal_start {
                push_length_prefixed(&mut out, &data[start..pos], length_size);
            }
            pos += 3;
            nal_start = Some(pos);
        } else {
            pos += 1;
        }
    }
    if let Some(start) = nal_start {
        push_length_prefixed(&mut out, &data[start..], length_size);
    }
    out
}

/// Fragmentation knobs, the subset of FFmpeg's `movflags` that changes the
/// file layout. Enabling fragmentation switches the muxer to the streaming
/// layout of `movflags +frag_keyframe+empty_moov+delay_moov`: `ftyp` first,
/// then a `moov` with `mvex` (written right before the first fragment so its
/// edit list can describe the first packets), then one `moof`+`mdat` per
/// fragment, so no box size ever has to be patched and the output can go to a
/// non-seekable pipe.
#[derive(Clone, Copy, Default)]
pub struct FragmentOptions {
    /// Start a new fragment at every video keyframe.
    pub frag_keyframe: bool,
    /// Start a new fragment at every packet.
    pub frag_every_frame: bool,
    /// Start a new fragment once the pending data would exceed this many
    /// bytes (0 = no size limit). A fragment may be exactly this large, like
    /// FFmpeg's `frag_size`, which only cuts when the next packet would push
    /// it over.
    pub frag_size: u32,
    /// Signal `default-base-is-moof` in tfhd instead of an absolute
    /// `base_data_offset` (`-movflags +default_base_moof`).
    pub default_base_moof: bool,
}

/// Options for controlling MP4 muxer behavior.
#[derive(Default)]
pub struct Mp4MuxerOptions {
    /// Place moov before mdat for progressive playback (equivalent to `-movflags +faststart`).
    pub faststart: bool,
    /// Write the compact `stz2` sample-size box instead of `stsz` when every
    /// sample size fits a 4/8/16-bit field (equivalent to the oxmpeg
    /// `-movflags +compact_sample_sizes` extension; FFmpeg has no such flag).
    /// Off by default so the output stays byte-identical to FFmpeg's.
    pub compact_sample_sizes: bool,
    /// Write fragmented MP4 (`None` = regular two-pass MP4).
    pub fragment: Option<FragmentOptions>,
}

/// MP4 muxer state.
pub struct Mp4Muxer {
    tracks: Vec<TrackState>,
    /// File offset where the mdat box starts (at the size field).
    mdat_pos: u64,
    /// File offset of the 64-bit largesize field in the mdat header.
    mdat_largesize_pos: u64,
    /// Movie-level timescale (typically 1000).
    movie_timescale: u32,
    /// Enable moov-before-mdat relocation.
    faststart: bool,
    /// Write stz2 instead of stsz when the sizes fit a compact field.
    compact_sample_sizes: bool,
    /// Write metadata in the QuickTime `mdta` layout instead of iTunes
    /// (`-movflags +use_metadata_tags`).
    use_metadata_tags: bool,
    /// Chapters to write into moov/udta/chpl.
    chapters: Vec<Chapter>,
    /// Container-level metadata (`-metadata key=value` without a stream
    /// specifier), written into moov/udta/meta/ilst.
    metadata: Metadata,
    /// Timecodes found on video streams at header time, with the track they
    /// belong to. The tmcd tracks themselves are created in the trailer, once
    /// each stream's average frame rate is measurable from its samples.
    pending_timecodes: Vec<(usize, String)>,
    /// Fragmented output options (`None` = regular two-pass MP4).
    fragment: Option<FragmentOptions>,
    /// Sequence number of the next `moof` (mfhd).
    frag_sequence: u32,
    /// Total payload bytes buffered in the current fragment.
    pending_frag_bytes: u64,
    /// File offset just past the initial `moov`, where fragments start and
    /// where the `sidx` boxes are inserted at trailer time. `Some` enables
    /// segment-index writing and is only set for seekable fragmented output:
    /// a non-seekable sink cannot shift the fragments to make room.
    sidx_header_pos: Option<u64>,
    /// Whether `write_header` has run: layout-changing options are rejected
    /// once the header (and its moov placement) is already on the wire.
    header_written: bool,
    /// Whether the moov of a fragmented file has been written. It goes out
    /// lazily, right before the first fragment, so the edit list can use the
    /// first packets' timestamps and priming (FFmpeg's `delay_moov`).
    moov_written: bool,
}

impl Default for Mp4Muxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp4Muxer {
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            mdat_pos: 0,
            mdat_largesize_pos: 0,
            movie_timescale: 1000,
            faststart: false,
            compact_sample_sizes: false,
            use_metadata_tags: false,
            chapters: Vec::new(),
            metadata: Metadata::new(),
            pending_timecodes: Vec::new(),
            fragment: None,
            // mfhd sequence numbers are 1-based (ISO 14496-12 8.8.5.1);
            // FFmpeg's first fragment is numbered 1 too.
            frag_sequence: 1,
            pending_frag_bytes: 0,
            sidx_header_pos: None,
            header_written: false,
            moov_written: false,
        }
    }

    pub fn with_options(options: Mp4MuxerOptions) -> Self {
        Self {
            tracks: Vec::new(),
            mdat_pos: 0,
            mdat_largesize_pos: 0,
            movie_timescale: 1000,
            faststart: options.faststart,
            compact_sample_sizes: options.compact_sample_sizes,
            use_metadata_tags: false,
            chapters: Vec::new(),
            metadata: Metadata::new(),
            pending_timecodes: Vec::new(),
            fragment: options.fragment,
            frag_sequence: 1,
            pending_frag_bytes: 0,
            sidx_header_pos: None,
            header_written: false,
            moov_written: false,
        }
    }

    fn find_track(&self, stream_index: usize) -> Option<usize> {
        self.tracks
            .iter()
            .position(|t| t.stream_index == stream_index)
    }

    /// Write the QuickTime chapter title samples into mdat and fill the
    /// synthetic track's sample table. Mirrors `mov_create_chapter_track()`:
    /// each sample is a 16-bit title length, the title bytes and an `encd`
    /// box declaring UTF-8, with the chapter span as its duration.
    fn write_chapter_samples(&mut self, io: &mut BufferedIo, track_idx: usize) -> Result<()> {
        let movie_timescale = self.movie_timescale;
        let target = Rational::new(1, movie_timescale as i32);
        let movie_duration = self
            .tracks
            .iter()
            .filter(|t| !t.chapter_track)
            .map(|t| atoms::track_movie_duration(t, movie_timescale))
            .max()
            .unwrap_or(0);
        let chapters = self.chapters.clone();
        let starts: Vec<i64> = chapters
            .iter()
            .map(|c| rescale_q(c.start, c.time_base, target))
            .collect();
        let first_start = starts.first().copied().unwrap_or(0);

        for (i, chapter) in chapters.iter().enumerate() {
            let start = starts[i];
            // An open-ended chapter runs to the next one, or to the end of the
            // media for the last one (compute_chapters_end in demux.c).
            let end = if chapter.end != NOPTS_VALUE {
                rescale_q(chapter.end, chapter.time_base, target)
            } else if let Some(&next) = starts.get(i + 1) {
                next
            } else {
                movie_duration as i64
            };
            let duration = (end - start).max(0) as u32;

            let title = chapter.title().unwrap_or("");
            let title = &title.as_bytes()[..title.len().min(u16::MAX as usize)];
            let mut sample = Vec::with_capacity(2 + title.len() + 12);
            sample.extend_from_slice(&(title.len() as u16).to_be_bytes());
            sample.extend_from_slice(title);
            sample.extend_from_slice(&[0, 0, 0, 12, b'e', b'n', b'c', b'd', 0, 0, 1, 0]);

            let offset = io.tell()?;
            io.write_bytes(&sample)?;

            let track = &mut self.tracks[track_idx];
            track.sample_count += 1;
            track.sample_sizes.push(sample.len() as u32);
            track.chunk_offsets.push(offset);
            track.sample_durations.push(duration);
            // FFmpeg's track_duration is the last sample end minus the first
            // sample start (`pkt->dts - start_dts + pkt->duration`), not the
            // sum of the durations, so gaps between chapters count.
            track.duration_ts = (end - first_start).max(0) as u64;
            track.sync_samples.push(track.sample_count);
            track.cts_offsets.push(0);
        }
        Ok(())
    }

    /// Capture the timecode metadata of each video stream (FFmpeg's
    /// `mov_write_header()`: the global metadata wins over the stream's own).
    fn collect_timecodes(&mut self, streams: &[Stream]) {
        for stream in streams {
            if stream.codec_params.media_type != MediaType::Video {
                continue;
            }
            let Some(value) = self
                .metadata
                .get("timecode")
                .or_else(|| stream.metadata.get("timecode"))
                .map(str::to_string)
            else {
                continue;
            };
            if let Some(idx) = self.find_track(stream.index) {
                self.pending_timecodes.push((idx, value));
            }
        }
    }

    /// Create the `tmcd` tracks and write their single sample, mirroring
    /// `mov_create_timecode_track()`: the sample entry carries the frame rate,
    /// the sample is the starting frame number, and its duration spans the
    /// source video track.
    fn write_timecode_tracks(&mut self, io: &mut BufferedIo) -> Result<()> {
        let pending = std::mem::take(&mut self.pending_timecodes);
        for (source_idx, value) in pending {
            let Some(rate) = measured_frame_rate(&self.tracks[source_idx]) else {
                continue;
            };
            let Some(tc) = timecode::parse(&value, rate) else {
                continue;
            };
            // mov_write_tmcd_tag() stores the frame count in one byte.
            // High frame rate (>255 fps) values are passed through; the QuickTime
            // byte field stores the lower 8 bits, matching FFmpeg's handling.
            // mov_create_timecode_track(): drop-frame tracks count
            // hundredths, NTSC rates keep the exact numerator.
            let timescale = if tc.drop {
                (tc.fps * 1000) as u32
            } else if rate.den == 1001 {
                rate.num as u32
            } else {
                tc.fps as u32
            };
            if timescale == 0 {
                continue;
            }
            let frame_duration =
                rescale_nearest(u64::from(timescale), rate.den as u64, rate.num as u64) as u32;
            let info = TmcdTrackInfo {
                flags: if tc.drop {
                    timecode::TIMECODE_FLAG_DROPFRAME
                } else {
                    0
                },
                frame_duration,
                nb_frames: tc.fps as u8,
                source_track_index: source_idx,
            };

            let mut track = TrackState::tmcd_track(timescale, info);
            let source = &self.tracks[source_idx];
            let duration = rescale_nearest(
                source.duration_ts,
                u64::from(timescale),
                u64::from(source.timescale.max(1)),
            ) as u32;

            let offset = io.tell()?;
            io.write_bytes(&(tc.start as u32).to_be_bytes())?;
            track.sample_count = 1;
            track.sample_sizes.push(4);
            track.chunk_offsets.push(offset);
            track.sample_durations.push(duration);
            track.duration_ts = u64::from(duration);
            track.sync_samples.push(1);
            track.cts_offsets.push(0);
            self.tracks.push(track);
        }
        Ok(())
    }
}

impl Muxer for Mp4Muxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        // Two-pass muxing requires seek to patch mdat size; fragmented
        // output is fully sequential and works on a pipe.
        if self.fragment.is_none() && !io.is_seekable() {
            return Err(Error::Other("MP4 muxer requires seekable output".into()));
        }

        // Validate codecs and initialize track state
        let has_video = streams
            .iter()
            .any(|s| s.codec_params.media_type == MediaType::Video && !s.is_attached_pic());
        let has_audio = streams
            .iter()
            .any(|s| s.codec_params.media_type == MediaType::Audio);

        // Cover art is written as a `covr` atom in moov, which a fragmented
        // layout emits before any packet (and therefore before the cover
        // packet) arrives.
        if self.fragment.is_some() && streams.iter().any(Stream::is_attached_pic) {
            return Err(Error::PatchwelcomeNotImplemented);
        }

        for stream in streams {
            let params = &stream.codec_params;
            let attached_pic = stream.is_attached_pic();

            // A cover is stored verbatim in `covr`, not as a sample entry, so
            // its codec does not have to be a supported track codec.
            if !attached_pic && !is_supported_codec(params.codec_id) {
                return Err(Error::PatchwelcomeNotImplemented);
            }

            let timescale = if attached_pic {
                1
            } else {
                compute_timescale(params, stream.time_base)
            };

            // Timed-text defaults for subtitle tracks (no-ops otherwise).
            let sub_defaults = subtitle_defaults(params);

            self.tracks.push(TrackState {
                stream_index: stream.index,
                codec_id: params.codec_id,
                media_type: params.media_type,
                timescale,
                width: params.width,
                height: params.height,
                color_range: params.color_range,
                color_space: params.color_space,
                color_primaries: params.color_primaries,
                color_trc: params.color_trc,
                sample_rate: params.sample_rate,
                channels: params.channel_layout.nb_channels as u16,
                bits_per_sample: params.bits_per_coded_sample as u16,
                bit_rate: params.bit_rate,
                extradata: params.extradata.clone(),
                language: stream.metadata.get("language").map(str::to_string),
                title: stream.metadata.get("title").map(str::to_string),
                creation_time: stream
                    .metadata
                    .get("creation_time")
                    .and_then(parse_creation_time_unix)
                    .and_then(unix_seconds_to_creation_time)
                    .unwrap_or(0),
                sample_count: 0,
                sample_sizes: Vec::new(),
                sample_durations: Vec::new(),
                chunk_offsets: Vec::new(),
                sync_samples: Vec::new(),
                cts_offsets: Vec::new(),
                has_cts: false,
                sample_disposable: Vec::new(),
                duration_ts: 0,
                edit_trim_start: 0,
                edit_trim_end: 0,
                tx3g_config: sub_defaults.config,
                tx3g_fonts: sub_defaults.fonts,
                tx3g_default_font_id: sub_defaults.font_id,
                tx3g_default_flags: sub_defaults.flags,
                tx3g_default_fontsize: sub_defaults.fontsize,
                tx3g_default_color: sub_defaults.color,
                tx3g_bg_color: sub_defaults.bg_color,
                ass_styles: sub_defaults.ass_styles,
                subtitle_last_is_end: false,
                frag_samples: Vec::new(),
                frag_infos: Vec::new(),
                start_dts: None,
                chapter_track: false,
                tmcd: None,
                attached_pic,
                cover_image: None,
            });
        }

        // One tmcd track per video stream carrying a timecode (FFmpeg's
        // mov_write_header()). Fragmented output writes its moov up front and
        // keeps track metadata out, like the chapter track.
        // Always collect timecodes; fragmented output needs them too
        // (fragmented layout still requires pending_timecodes for tmcd tracks).
        self.collect_timecodes(streams);

        // Validate extradata requirements
        for track in &self.tracks {
            if track.attached_pic {
                // The covr `data` box type is derived from the codec; only
                // the image codecs FFmpeg lists in codec_cover_image_tags[]
                // (JPEG, PNG, BMP) can be stored. BMP has no CodecId here.
                if !matches!(track.codec_id, CodecId::Mjpeg | CodecId::Png) {
                    return Err(Error::PatchwelcomeNotImplemented);
                }
                continue;
            }
            match track.codec_id {
                CodecId::H264 => {
                    if track.extradata.is_empty() {
                        return Err(Error::InvalidArgument);
                    }
                    if track.extradata[0] != 0x01 {
                        return Err(Error::InvalidData);
                    }
                }
                CodecId::Av1 if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                CodecId::Hevc if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                CodecId::Aac if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                // Opus extradata is an Ogg OpusHead: "OpusHead" magic +
                // version + channels + pre-skip + input sample rate +
                // output gain + mapping family (+ optional channel mapping
                // table), 19 bytes minimum, matching FFmpeg's
                // mov_write_dops_tag() in movenc.c.
                CodecId::Opus if track.extradata.len() < 19 => {
                    return Err(Error::InvalidData);
                }
                _ => {}
            }
        }

        if self.fragment.is_some() {
            // Fragmentation at video keyframes cannot make progress without a
            // video track: no sample would ever trigger a cut, so all payloads
            // would buffer until the trailer. Reject the configuration early
            // and point the caller at a trigger that works without video.
            let options = self.fragment.unwrap_or_default();
            // Without a video track the keyframe trigger can never fire; only
            // `frag_every_frame` or `frag_size` can trigger a cut.
            if !has_video && !options.frag_every_frame && options.frag_size == 0 {
                return Err(Error::Other(
                    "fragmented audio-only output with +frag_keyframe cannot make progress; use +frag_every_frame or +frag_size".into(),
                ));
            }
        }

        // Write ftyp
        let ftyp = atoms::write_ftyp(has_video, has_audio);
        io.write_bytes(&ftyp)?;

        if self.fragment.is_some() {
            // Streaming layout: ftyp now, then the moov (with mvex) right
            // before the first fragment and moof+mdat per fragment after it.
            // The moov is delayed so the edit list can use the first
            // packets' timestamps and priming (FFmpeg's delay_moov). faststart
            // does not apply (movenc.c ignores it for fragmented output too).
            io.flush()?;
            self.header_written = true;
            return Ok(());
        }

        // Write extended mdat header (16 bytes: size=1 + "mdat" + largesize placeholder)
        self.mdat_pos = io.tell()?;
        io.write_u32be(1)?; // size = 1 means "use largesize"
        io.write_bytes(b"mdat")?;
        self.mdat_largesize_pos = io.tell()?;
        io.write_bytes(&0u64.to_be_bytes())?; // largesize placeholder

        io.flush()?;
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let track_idx = self
            .find_track(packet.stream_index)
            .ok_or(Error::StreamNotFound)?;

        // Cover art: keep the first picture; it is written into `covr` with
        // the moov, not into mdat (FFmpeg's mov_write_packet cover branch).
        if self.tracks[track_idx].attached_pic {
            if self.tracks[track_idx].cover_image.is_none() {
                self.tracks[track_idx].cover_image = Some(packet.data.data().to_vec());
            } else {
                tracing::warn!(
                    "Got more than one picture in stream {}, ignoring.",
                    packet.stream_index
                );
            }
            return Ok(());
        }

        // Fragmented output buffers raw samples; subtitle cue-boundary
        // handling does not apply in that layout.
        if self.fragment.is_some() {
            return self.write_packet_fragmented(io, packet, track_idx);
        }

        // Subtitle samples need cue-boundary handling (empty samples at
        // gaps and at the ends) plus tx3g sample conversion.
        if self.tracks[track_idx].media_type == MediaType::Subtitle {
            return self.write_subtitle_packet(io, track_idx, packet);
        }

        let offset = io.tell()?;
        let converted = self.h264_sample(track_idx, packet.data.data());
        let data = converted.as_deref().unwrap_or(packet.data.data());
        io.write_bytes(data)?;

        let track = &mut self.tracks[track_idx];
        track.sample_count += 1;
        track.sample_sizes.push(data.len() as u32);
        track.chunk_offsets.push(offset);
        // First DTS drives the edit list that removes the negative
        // composition lead of B-frame streams (FFmpeg's `start_ct`).
        if packet.dts != i64::MIN {
            track.start_dts.get_or_insert(packet.dts);
        }

        // Duration: use packet.duration if available, otherwise default to 1
        let duration = if packet.duration > 0 {
            packet.duration as u32
        } else {
            1
        };
        track.sample_durations.push(duration);
        track.duration_ts += duration as u64;

        // Sync samples (keyframes) — 1-indexed
        if packet.flags.contains(PacketFlags::KEY) {
            track.sync_samples.push(track.sample_count);
        }

        // Disposable samples feed sdtp (FFmpeg's MOV_DISPOSABLE_SAMPLE).
        // Only video tracks get an sdtp box, so only they are recorded.
        if track.media_type == MediaType::Video {
            track
                .sample_disposable
                .push(packet.flags.contains(PacketFlags::DISPOSABLE));
        }

        // CTS offset (pts - dts)
        let cts_offset = if packet.pts != i64::MIN && packet.dts != i64::MIN {
            (packet.pts - packet.dts) as i32
        } else {
            0
        };
        track.cts_offsets.push(cts_offset);
        if cts_offset != 0 {
            track.has_cts = true;
        }

        // Encoder priming/padding trims become the track's edit list. They
        // are counted in decoded samples, which equal media time units for
        // audio (the track timescale is the sample rate).
        if track.media_type == MediaType::Audio {
            track.edit_trim_start += u64::from(packet.trim_start);
            track.edit_trim_end += u64::from(packet.trim_end);
        }

        Ok(())
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.fragment.is_some() {
            // Flush the last fragment; no mdat size or moov patching here.
            self.flush_fragment(io)?;
            // A fragmented file without any packet still needs its moov.
            self.write_pending_moov(io)?;
            io.flush()?;
            // Insert the segment index now that every fragment's size and
            // duration is known (`mov_write_trailer`'s global_sidx pass),
            // then the random access index at the very end.
            if let Some(header_pos) = self.sidx_header_pos {
                self.write_sidx(io, header_pos)?;
                let mfra = atoms::write_mfra(&self.tracks);
                io.write_bytes(&mfra)?;
            }
            io.flush()?;
            return Ok(());
        }

        io.flush()?;

        // Terminate dangling subtitle cues with an empty end sample, like
        // FFmpeg's mov_write_trailer() -> mov_write_subtitle_end_packet().
        // The end sample has duration 0 (its stts delta is 0).
        for i in 0..self.tracks.len() {
            if self.tracks[i].media_type == MediaType::Subtitle
                && !self.tracks[i].chapter_track
                && !self.tracks[i].subtitle_last_is_end
            {
                self.write_subtitle_sample(io, i, &[0, 0], 0)?;
            }
        }
        // QuickTime chapter track: reserved here rather than in the header so
        // chapters set after write_header still get a track (FFmpeg adds it in
        // mov_write_trailer in that case too). Fragmented output returned
        // above and keeps the Nero `chpl` box only.
        if !self.chapters.is_empty() && !self.tracks.iter().any(|t| t.chapter_track) {
            self.tracks
                .push(TrackState::chapter_track(self.movie_timescale));
        }
        // Chapter samples go into mdat like any other track, but only here,
        // once the media duration is known for open-ended chapters.
        if let Some(idx) = self.tracks.iter().position(|t| t.chapter_track) {
            self.write_chapter_samples(io, idx)?;
        }
        // Timecode tracks need the video samples written first: their frame
        // rate comes from the average sample duration, not from the header.
        self.write_timecode_tracks(io)?;
        io.flush()?;

        let mdat_end = io.tell()?;
        let mdat_size = mdat_end - self.mdat_pos;

        // Patch 64-bit largesize in the extended mdat header
        io.seek(self.mdat_largesize_pos)?;
        io.write_bytes(&mdat_size.to_be_bytes())?;
        io.flush()?;

        if self.faststart {
            // Build moov with adjusted chunk offsets (shifted forward by moov size)
            let moov = self.build_faststart_moov()?;
            let moov_size = moov.len() as u64;

            // Shift mdat data forward by moov_size using backwards chunk copy
            shift_data_forward(io, self.mdat_pos, mdat_size, moov_size)?;

            // Write moov into the gap before mdat
            io.seek(self.mdat_pos)?;
            io.write_bytes(&moov)?;
            io.flush()?;
        } else {
            // Standard layout: moov at end
            io.seek(mdat_end)?;
            let moov = atoms::write_moov(
                &self.tracks,
                self.movie_timescale,
                &self.chapters,
                &self.metadata,
                self.compact_sample_sizes,
                self.use_metadata_tags,
            );
            io.write_bytes(&moov)?;
            io.flush()?;
        }

        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        // Layout options are only honored before the header is written: once
        // the header (and its moov placement) is on the wire, changing them
        // would silently produce a file that ignores the option.
        if self.header_written && (key == "movflags" || key == "frag_size") {
            return Err(Error::Other(format!(
                "layout-changing option {key:?} cannot be set after the MP4 header is written"
            )));
        }
        match key {
            "movflags" => {
                for flag in value.split('+').filter(|flag| !flag.is_empty()) {
                    match flag {
                        "faststart" => self.faststart = true,
                        "compact_sample_sizes" => self.compact_sample_sizes = true,
                        "use_metadata_tags" => self.use_metadata_tags = true,
                        "frag_keyframe" => self.frag_options().frag_keyframe = true,
                        "frag_every_frame" => self.frag_options().frag_every_frame = true,
                        "default_base_moof" => self.frag_options().default_base_moof = true,
                        // empty_moov is implied by our fragmented layout (the
                        // moov is always written before any sample) and the
                        // remaining FFmpeg flags do not change our box layout.
                        _ => {}
                    }
                }
                Ok(())
            }
            "frag_size" => {
                self.frag_options().frag_size =
                    value.parse().map_err(|_| Error::InvalidArgument)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl Mp4Muxer {
    /// The sample bytes to write for `track_idx`: H.264 Annex B access units
    /// are re-framed to the length-prefixed form the avcC sample entry
    /// announces, like FFmpeg's mov muxer. `None` means the sample is
    /// already in the right framing.
    fn h264_sample(&self, track_idx: usize, data: &[u8]) -> Option<Vec<u8>> {
        let track = &self.tracks[track_idx];
        if track.codec_id != CodecId::H264 || track.media_type != MediaType::Video {
            return None;
        }
        let length_size = avcc_length_size(&track.extradata);
        (starts_with_start_code(data) && !parses_as_nalff(data, length_size))
            .then(|| annexb_to_nalff(data, length_size))
    }

    /// Write one already-converted tx3g sample and record it in the
    /// track's sample tables.
    fn write_subtitle_sample(
        &mut self,
        io: &mut BufferedIo,
        track_idx: usize,
        data: &[u8],
        duration: u32,
    ) -> Result<()> {
        let offset = io.tell()?;
        io.write_bytes(data)?;

        let track = &mut self.tracks[track_idx];
        track.sample_count += 1;
        track.sample_sizes.push(data.len() as u32);
        track.chunk_offsets.push(offset);
        track.sample_durations.push(duration);
        track.duration_ts += duration as u64;
        track.cts_offsets.push(0);
        track.sync_samples.push(track.sample_count);
        track.subtitle_last_is_end = data == [0, 0];
        Ok(())
    }

    /// Mux one subtitle packet as a tx3g sample.
    ///
    /// Packet timestamps are in the stream time base, which equals the
    /// track timescale (see `compute_timescale`). Following FFmpeg's
    /// movenc subtitle handling: an empty sample fills the gap before the
    /// first cue and between cues whose start is past the previous cue's
    /// end; adjacent cues get no empty sample between them.
    fn write_subtitle_packet(
        &mut self,
        io: &mut BufferedIo,
        track_idx: usize,
        packet: &Packet,
    ) -> Result<()> {
        let sample = {
            let track = &self.tracks[track_idx];
            tx3g_sample_for_packet(track, packet)
        };

        let cue_start = if packet.pts != i64::MIN {
            packet.pts
        } else if packet.dts != i64::MIN {
            packet.dts
        } else {
            self.tracks[track_idx].duration_ts as i64
        }
        .max(0) as u64;
        let mut duration = if packet.duration > 0 {
            packet.duration as u64
        } else {
            1
        };

        let track_end = self.tracks[track_idx].duration_ts;
        if cue_start > track_end {
            // Gap (or leading silence before the first cue): empty samples.
            // stts stores a u32 duration per sample, so a larger gap is split.
            // Bound the count first: a bogus timestamp must not write millions
            // of samples.
            let gap = cue_start - track_end;
            let samples = gap.div_ceil(u32::MAX as u64);
            if samples > MAX_SUBTITLE_GAP_SAMPLES {
                return Err(Error::Other(format!(
                    "subtitle gap of {gap} ticks needs {samples} empty samples, over the limit of {MAX_SUBTITLE_GAP_SAMPLES}"
                )));
            }
            let mut remaining = gap;
            for _ in 0..samples {
                let part = remaining.min(u32::MAX as u64);
                self.write_subtitle_sample(io, track_idx, &[0, 0], part as u32)?;
                remaining -= part;
            }
        } else if cue_start < track_end {
            // Overlapping cue: clamp its start to the previous cue's end.
            let overlap = track_end - cue_start;
            duration = duration.saturating_sub(overlap).max(1);
        }

        let duration = u32::try_from(duration).map_err(|_| {
            Error::Other(format!(
                "subtitle cue duration {duration} exceeds the u32 range of stts"
            ))
        })?;
        self.write_subtitle_sample(io, track_idx, &sample, duration)
    }

    /// Fragmentation options, creating them on first use (enabling
    /// fragmentation).
    fn frag_options(&mut self) -> &mut FragmentOptions {
        self.fragment.get_or_insert_with(FragmentOptions::default)
    }

    /// Fragment path of [`Muxer::write_packet`]: buffer the sample and cut a
    /// fragment at keyframes, exactly like the flush conditions in FFmpeg's
    /// `mov_write_single_packet()`.
    fn write_packet_fragmented(
        &mut self,
        io: &mut BufferedIo,
        packet: &Packet,
        track_idx: usize,
    ) -> Result<()> {
        let options = self.fragment.unwrap_or_default();
        // FFmpeg defaults to frag_keyframe when fragmenting without a trigger.
        let frag_keyframe =
            options.frag_keyframe || (!options.frag_every_frame && options.frag_size == 0);
        let converted = self.h264_sample(track_idx, packet.data.data());
        let data = converted.as_deref().unwrap_or(packet.data.data());
        let data_len = data.len() as u64;
        let is_key = packet.flags.contains(PacketFlags::KEY);
        let is_video = self.tracks[track_idx].media_type == MediaType::Video;
        let track_pending = !self.tracks[track_idx].frag_samples.is_empty();
        let cut = (frag_keyframe && is_video && track_pending && is_key)
            || options.frag_every_frame
            || (options.frag_size > 0
                && self.pending_frag_bytes + data_len > options.frag_size as u64);
        if cut {
            self.flush_fragment(io)?;
        }
        self.pending_frag_bytes += data_len;

        let dts = if packet.dts != i64::MIN {
            packet.dts
        } else if packet.pts != i64::MIN {
            packet.pts
        } else {
            0
        };
        let duration = if packet.duration > 0 {
            packet.duration as u32
        } else {
            1
        };
        let cts = if packet.pts != i64::MIN && packet.dts != i64::MIN {
            (packet.pts - packet.dts) as i32
        } else {
            0
        };

        let track = &mut self.tracks[track_idx];
        track.start_dts.get_or_insert(dts);
        // Encoder priming becomes the initial moov's edit list. The moov is
        // written before the first fragment, so only trims of samples
        // buffered by then can be recorded; the padding trim has no place in
        // a fragmented edit list (its real edit is open ended).
        if track.media_type == MediaType::Audio {
            track.edit_trim_start += u64::from(packet.trim_start);
            track.edit_trim_end += u64::from(packet.trim_end);
        }
        track.frag_samples.push(FragSample {
            data: data.to_vec(),
            dts,
            duration,
            cts,
            is_key,
        });
        track.duration_ts += duration as u64;
        Ok(())
    }

    /// Write the initial moov of a fragmented file if it is still pending.
    /// It goes out right before the first fragment so its edit list can
    /// describe the first packets (FFmpeg's `delay_moov` writes the moov at
    /// the first `mov_flush_fragment()`).
    fn write_pending_moov(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.moov_written {
            return Ok(());
        }
        let moov = atoms::write_moov_fragmented(
            &self.tracks,
            self.movie_timescale,
            &self.chapters,
            &self.metadata,
            self.use_metadata_tags,
        );
        io.write_bytes(&moov)?;
        self.moov_written = true;
        // Seekable output gets a segment index before the first fragment.
        // Its size is only known once every fragment is written, so it is
        // inserted by the trailer, which shifts the fragments forward
        // (movenc.c's global_sidx second pass). A non-seekable sink keeps
        // the plain streaming layout: no shifting there.
        if io.is_seekable() && self.sidx_header_pos.is_none() {
            self.sidx_header_pos = Some(io.tell()?);
        }
        Ok(())
    }

    /// Write the buffered samples as one `moof`+`mdat` pair and reset the
    /// buffers (`mov_flush_fragment()` in movenc.c).
    fn flush_fragment(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.tracks.iter().all(|t| t.frag_samples.is_empty()) {
            return Ok(());
        }
        // The initial moov precedes the first fragment.
        self.write_pending_moov(io)?;
        let options = self.fragment.unwrap_or_default();
        let moof_start = io.tell()?;

        // The trailer-inserted sidx shifts every fragment forward. Addresses
        // relative to the moof survive the shift; absolute base_data_offset
        // values do not, so the indexed layout uses default-base-is-moof
        // (movenc.c forces it for +global_sidx too).
        let default_base_moof = options.default_base_moof || self.sidx_header_pos.is_some();

        // First pass: measure the moof with a zero data offset. Every field is
        // fixed-width, so the second pass with the real offsets is the same
        // size (mov_write_moof_tag() also builds the box twice).
        let probe = atoms::write_moof(
            self.frag_sequence,
            &self.tracks,
            moof_start,
            default_base_moof,
            0,
        );
        let moof_size = probe.len() as u64;
        let moof = atoms::write_moof(
            self.frag_sequence,
            &self.tracks,
            moof_start,
            default_base_moof,
            moof_size,
        );
        debug_assert_eq!(moof.len() as u64, moof_size);

        let payload_size: u64 = self
            .tracks
            .iter()
            .flat_map(|t| t.frag_samples.iter())
            .map(|s| s.data.len() as u64)
            .sum();
        let mdat_size = u32::try_from(payload_size + 8)
            .map_err(|_| Error::Other("fragment mdat too large".into()))?;

        // Record the fragment in each track's index log before draining the
        // samples. Every track references the same moof+mdat subsegment. The
        // log is only kept when the trailer will write a sidx; a pipe stream
        // would otherwise grow it forever.
        if self.sidx_header_pos.is_some() {
            let subsegment_size = moof_size + u64::from(mdat_size);
            for track in &mut self.tracks {
                let Some(first) = track.frag_samples.first() else {
                    continue;
                };
                let duration: u64 = track
                    .frag_samples
                    .iter()
                    .map(|s| u64::from(s.duration))
                    .sum();
                let base_dts = track.start_dts.unwrap_or(first.dts);
                let time = (first.dts - base_dts + i64::from(first.cts)).max(0);
                let starts_with_sap = first.is_key || track.media_type == MediaType::Audio;
                track.frag_infos.push(FragInfo {
                    moof_offset: moof_start,
                    size: subsegment_size,
                    duration,
                    time,
                    starts_with_sap,
                });
            }
        }

        io.write_bytes(&moof)?;
        io.write_u32be(mdat_size)?;
        io.write_bytes(b"mdat")?;
        for track in &mut self.tracks {
            for sample in track.frag_samples.drain(..) {
                io.write_bytes(&sample.data)?;
            }
        }
        self.frag_sequence += 1;
        self.pending_frag_bytes = 0;
        io.flush()?;
        Ok(())
    }

    /// Insert the `sidx` segment index after the initial `moov`.
    ///
    /// The index size is only known once every fragment is written, so the
    /// fragments are shifted forward by that size and the index is written
    /// into the gap (`mov_write_sidx_tags()` plus `shift_data()` in movenc.c,
    /// the global_sidx second pass). Only called for seekable output: a
    /// non-seekable sink cannot shift the fragments to make room.
    ///
    /// The recorded fragment offsets are moved with the data so the `mfra`
    /// written afterwards points at the final `moof` positions, and the I/O
    /// position is restored to the end of the file for the trailer boxes.
    fn write_sidx(&mut self, io: &mut BufferedIo, header_pos: u64) -> Result<()> {
        let boxes = atoms::write_sidx_boxes(&self.tracks, header_pos);
        if boxes.is_empty() {
            return Ok(());
        }
        let total: u64 = boxes.iter().map(|b| b.len() as u64).sum();
        let data_end = io.tell()?;
        shift_data_forward(io, header_pos, data_end - header_pos, total)?;
        io.seek(header_pos)?;
        for b in &boxes {
            io.write_bytes(b)?;
        }
        // The fragments live `total` bytes further into the file now; the
        // offsets collected while writing them must follow the shift before
        // they are written into tfra entries.
        for track in &mut self.tracks {
            for info in &mut track.frag_infos {
                info.moof_offset += total;
            }
        }
        io.seek(data_end + total)?;
        Ok(())
    }

    /// Build moov with chunk offsets adjusted for faststart relocation.
    ///
    /// Handles stco→co64 size convergence: adding offset bytes may push offsets
    /// past u32::MAX, upgrading stco to co64 and changing moov size. Converges
    /// in at most 2 iterations since co64 is the maximum size.
    fn build_faststart_moov(&mut self) -> Result<Vec<u8>> {
        // Save original chunk offsets
        let original_offsets: Vec<Vec<u64>> = self
            .tracks
            .iter()
            .map(|t| t.chunk_offsets.clone())
            .collect();

        // Iteration 1: trial build to get moov size
        let trial_moov = atoms::write_moov(
            &self.tracks,
            self.movie_timescale,
            &self.chapters,
            &self.metadata,
            self.compact_sample_sizes,
            self.use_metadata_tags,
        );
        let mut moov_size = trial_moov.len() as u64;

        for max_iter in 0..2 {
            // Adjust all chunk offsets by +moov_size
            for (track, orig) in self.tracks.iter_mut().zip(original_offsets.iter()) {
                track.chunk_offsets = orig.iter().map(|&o| o + moov_size).collect();
            }

            let moov = atoms::write_moov(
                &self.tracks,
                self.movie_timescale,
                &self.chapters,
                &self.metadata,
                self.compact_sample_sizes,
                self.use_metadata_tags,
            );
            let new_size = moov.len() as u64;

            if new_size == moov_size || max_iter == 1 {
                return Ok(moov);
            }

            // Size changed (stco upgraded to co64), retry with new size
            moov_size = new_size;
        }

        unreachable!()
    }
}

/// Copy `len` bytes from position `start` to `start + shift`, working backwards
/// in chunks so the destination never overwrites data that has not been read
/// yet.
///
/// Mirrors FFmpeg's `ff_format_shift_data()` (libavformat/mux_utils.c): the
/// source is read with `avio_read()` semantics, so a short read simply ends
/// the copy instead of failing. A source shorter than `len` therefore moves
/// what is actually there; `read_exact` would abort the whole trailer with
/// `Eof` even though every existing byte could have been relocated.
fn shift_data_forward(io: &mut BufferedIo, start: u64, len: u64, shift: u64) -> Result<()> {
    if len == 0 || shift == 0 {
        return Ok(());
    }

    const CHUNK_SIZE: u64 = 8 * 1024 * 1024; // 8 MiB
    let mut remaining = len;

    while remaining > 0 {
        let chunk = remaining.min(CHUNK_SIZE);
        let read_pos = start + remaining - chunk;

        io.seek(read_pos)?;
        let data = io.read_up_to(chunk as usize)?;
        if data.is_empty() {
            break;
        }

        io.seek(read_pos + shift)?;
        io.write_bytes(&data)?;
        io.flush()?;

        if (data.len() as u64) < chunk {
            // End of the source data: nothing left to relocate.
            break;
        }
        remaining -= chunk;
    }

    Ok(())
}

/// Average frame rate of a muxed video track, from its sample count and
/// accumulated duration. This stands in for FFmpeg's `st->avg_frame_rate`,
/// which the workspace's `CodecParameters` does not carry.
fn measured_frame_rate(track: &TrackState) -> Option<Rational> {
    if track.sample_count == 0 || track.duration_ts == 0 || track.timescale == 0 {
        return None;
    }
    let mut num = u64::from(track.sample_count) * u64::from(track.timescale);
    let mut den = track.duration_ts;
    let g = gcd(num, den);
    num /= g;
    den /= g;
    if num == 0 || num > i32::MAX as u64 || den > i32::MAX as u64 {
        return None;
    }
    Some(Rational::new(num as i32, den as i32))
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// Rescale `value * mul / div` rounding to nearest, like `av_rescale()`'s
/// default rounding.
fn rescale_nearest(value: u64, mul: u64, div: u64) -> u64 {
    if div == 0 {
        return 0;
    }
    ((u128::from(value) * u128::from(mul) + u128::from(div) / 2) / u128::from(div)) as u64
}

/// Check if a codec is supported by the MP4 muxer.
fn is_supported_codec(codec_id: CodecId) -> bool {
    matches!(
        codec_id,
        CodecId::H264
            | CodecId::Hevc
            | CodecId::Av1
            | CodecId::Prores
            | CodecId::Aac
            | CodecId::PcmS16be
            | CodecId::PcmS16le
            | CodecId::PcmS24be
            | CodecId::PcmS24le
            | CodecId::PcmS32be
            | CodecId::PcmS32le
            | CodecId::PcmF32be
            | CodecId::PcmF32le
            | CodecId::PcmF64be
            | CodecId::PcmF64le
            | CodecId::Opus
            | CodecId::Vp9
            | CodecId::Flac
            // Text subtitle codecs are converted to mov_text (tx3g) samples
            // at the muxer level; see tx3g_sample_for_packet().
            | CodecId::SubMovText
            | CodecId::SubSrt
            | CodecId::SubWebvtt
            | CodecId::SubSsa
            | CodecId::SubText
    )
}

/// Compute media timescale for a track from its codec parameters.
///
/// `stream_tb` is the `Stream::time_base` fallback for streams whose codec
/// parameters carry no valid time base (some demuxers only stamp the
/// stream). Subtitles take the time-base denominator as their timescale,
/// like FFmpeg's movenc (`track->timescale = st->time_base.den`).
fn compute_timescale(
    params: &oxmpeg_codec::decoder::CodecParameters,
    stream_tb: oxmpeg_core::rational::Rational,
) -> u32 {
    let time_base = if params.time_base.num > 0 && params.time_base.den > 0 {
        params.time_base
    } else {
        stream_tb
    };
    match params.media_type {
        MediaType::Audio => {
            if params.sample_rate > 0 {
                params.sample_rate
            } else {
                44100 // fallback
            }
        }
        // Video and subtitle tracks use the time-base denominator.
        MediaType::Video | MediaType::Subtitle if time_base.den > 0 => time_base.den as u32,
        MediaType::Video => 90000, // fallback (common for MPEG-TS / H.264)
        _ => 1000,
    }
}

// ---------------------------------------------------------------------------
// Timed-text (tx3g) subtitle conversion
//
// Packet payloads accepted by the MP4 muxer for subtitle tracks:
// - SubMovText: raw tx3g samples pass through unchanged (stream copy from
//   an MP4 source, the shape FFmpeg's mov demuxer produces); anything else
//   is treated as bare cue text.
// - SubSrt / SubText: bare cue text, possibly with SRT markup tags.
// - SubWebvtt: bare cue text or the Matroska id/settings/text form.
// - SubSsa: ASS packet form `readorder,layer,Style,Name,Margins,Effect,Text`
//   (or a full `Dialogue:` line), with ASS override tags in the text.
//
// Text is converted to a plain-text tx3g sample plus `styl` style records
// for the spans whose style differs from the track default, mirroring
// FFmpeg's movtextenc.c (character offsets count Unicode scalars).
// ---------------------------------------------------------------------------

/// tx3g face-style flag bits (`STYLE_FLAG_*` in movtextenc.c).
const TX3G_FLAG_BOLD: u8 = 1 << 0;
const TX3G_FLAG_ITALIC: u8 = 1 << 1;
const TX3G_FLAG_UNDERLINE: u8 = 1 << 2;

/// Upper bound on the empty samples written to fill one subtitle gap. `stts`
/// stores a u32 duration per sample, so longer gaps are split; the bound keeps
/// a bogus timestamp from writing millions of samples.
const MAX_SUBTITLE_GAP_SAMPLES: u64 = 1024;

/// A fully resolved style for one text span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResStyle {
    font_id: u16,
    flags: u8,
    fontsize: u8,
    /// RGBA.
    color: u32,
}

impl ResStyle {
    fn track_default(track: &TrackState) -> Self {
        Self {
            font_id: track.tx3g_default_font_id,
            flags: track.tx3g_default_flags,
            fontsize: track.tx3g_default_fontsize,
            color: track.tx3g_default_color,
        }
    }
}

/// Timed-text defaults derived from a stream's extradata.
struct SubtitleDefaults {
    config: Option<Vec<u8>>,
    fonts: Vec<String>,
    font_id: u16,
    flags: u8,
    fontsize: u8,
    color: u32,
    bg_color: u32,
    ass_styles: Vec<AssStyleInfo>,
}

impl SubtitleDefaults {
    fn empty() -> Self {
        Self {
            config: None,
            fonts: Vec::new(),
            font_id: 1,
            flags: 0,
            fontsize: 0x12,
            color: 0xFFFF_FFFF,
            bg_color: 0,
            ass_styles: Vec::new(),
        }
    }
}

/// Derive tx3g defaults from stream parameters: a verbatim tx3g config
/// when the extradata already is one, ASS header styles when it is an ASS
/// script header, otherwise FFmpeg's mov_text encoder defaults.
fn subtitle_defaults(params: &oxmpeg_codec::decoder::CodecParameters) -> SubtitleDefaults {
    let mut defaults = SubtitleDefaults::empty();
    if params.media_type != MediaType::Subtitle {
        return defaults;
    }
    if let Some(cfg) = parse_tx3g_config(&params.extradata) {
        defaults.config = Some(params.extradata.clone());
        defaults.fonts = cfg.fonts;
        defaults.font_id = cfg.font_id;
        defaults.flags = cfg.flags;
        defaults.fontsize = cfg.fontsize;
        defaults.color = cfg.color;
        defaults.bg_color = cfg.bg_color;
        return defaults;
    }
    let styles = parse_ass_styles(&params.extradata);
    if !styles.is_empty() {
        if let Some(style) = ass_default_style(&styles) {
            defaults.fontsize = style.font_size;
            defaults.color = style.primary_color;
            defaults.flags = style.flags;
            defaults.bg_color = style.back_color;
        }
        defaults.fonts = fonts_from_styles(&styles);
        defaults.ass_styles = styles;
        return defaults;
    }
    // FFmpeg's default ASS header (`ff_ass_subtitle_header_default`):
    // Arial 16pt white on opaque black. Using it when no extradata
    // describes a style keeps FFmpeg's movtextdec from wrapping every
    // cue in <font face="..." size="..."> tags on SRT extraction.
    defaults.fonts = vec!["Arial".to_string()];
    defaults.fontsize = 16;
    defaults.bg_color = 0x0000_00FF;
    defaults
}

/// Parsed pieces of a tx3g sample-entry configuration (extradata).
struct Tx3gConfig {
    fonts: Vec<String>,
    font_id: u16,
    flags: u8,
    fontsize: u8,
    color: u32,
    bg_color: u32,
}

/// Parse a tx3g config blob: display flags (4), justification (2),
/// background color (4), box record (8), default style record (12), then
/// the `ftab` box. Returns None when the layout does not match.
fn parse_tx3g_config(bytes: &[u8]) -> Option<Tx3gConfig> {
    // 30 bytes of fixed fields + 10 bytes of ftab header/entry count.
    if bytes.len() < 40 {
        return None;
    }
    let bg_color = u32::from_be_bytes(bytes[6..10].try_into().ok()?);
    let font_id = u16::from_be_bytes(bytes[22..24].try_into().ok()?);
    let flags = bytes[24];
    let fontsize = bytes[25];
    let color = u32::from_be_bytes(bytes[26..30].try_into().ok()?);

    let ftab_size = u32::from_be_bytes(bytes[30..34].try_into().ok()?) as usize;
    if ftab_size < 10 || 30 + ftab_size > bytes.len() || &bytes[34..38] != b"ftab" {
        return None;
    }
    let count = u16::from_be_bytes(bytes[38..40].try_into().ok()?) as usize;
    if count == 0 {
        return None;
    }
    let mut fonts = Vec::with_capacity(count);
    let mut pos = 40usize;
    let ftab_end = 30 + ftab_size;
    for _ in 0..count {
        if pos + 3 > ftab_end {
            return None;
        }
        let name_len = bytes[pos + 2] as usize;
        pos += 3;
        if pos + name_len > ftab_end {
            return None;
        }
        fonts.push(String::from_utf8_lossy(&bytes[pos..pos + name_len]).into_owned());
        pos += name_len;
    }
    Some(Tx3gConfig {
        fonts,
        font_id,
        flags,
        fontsize,
        color,
        bg_color,
    })
}

/// Parse ASS color `&HAABBGGRR&` (alpha optional) into RGBA, the conversion
/// movtextenc.c applies (`BGR_TO_RGB(c & 0xffffff) << 8 | 255 - (c >> 24)`).
fn ass_color_to_rgba(value: u32) -> u32 {
    let alpha = 255 - (value >> 24);
    let bb = (value >> 16) & 0xFF;
    let gg = (value >> 8) & 0xFF;
    let rr = value & 0xFF;
    (rr << 24) | (gg << 16) | (bb << 8) | alpha
}

/// Parse an ASS color literal (`&H...&`, bare hex, or decimal) into RGBA.
fn parse_ass_color(text: &str) -> Option<u32> {
    let text = text.trim();
    let hex = text
        .strip_prefix("&H")
        .or_else(|| text.strip_prefix("&h"))
        .map(|rest| rest.trim_end_matches('&'))
        .unwrap_or(text);
    let value = if hex.len() > 2 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        text.parse::<u32>().ok()?
    };
    Some(ass_color_to_rgba(value))
}

fn ass_bool(text: &str) -> bool {
    text.trim().parse::<i32>().is_ok_and(|v| v != 0)
}

/// Parse the `[V4+ Styles]` section of an ASS header into style rows.
/// Returns an empty vec when the extradata is not an ASS header.
fn parse_ass_styles(extradata: &[u8]) -> Vec<AssStyleInfo> {
    if extradata.is_empty() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(extradata);
    let mut in_styles = false;
    let mut columns: Vec<&str> = vec![
        "Name",
        "Fontname",
        "Fontsize",
        "PrimaryColour",
        "SecondaryColour",
        "OutlineColour",
        "BackColour",
        "Bold",
        "Italic",
        "Underline",
    ];
    let mut styles = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_styles = line.eq_ignore_ascii_case("[V4+ Styles]");
            continue;
        }
        if !in_styles {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Format:") {
            columns = rest.split(',').map(str::trim).collect();
            continue;
        }
        let Some(rest) = line.strip_prefix("Style:") else {
            continue;
        };
        let fields: Vec<&str> = rest.trim().split(',').collect();
        let field = |name: &str| -> &str {
            columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(name))
                .and_then(|i| fields.get(i).copied())
                .unwrap_or("")
        };
        let mut flags = 0u8;
        if ass_bool(field("Bold")) {
            flags |= TX3G_FLAG_BOLD;
        }
        if ass_bool(field("Italic")) {
            flags |= TX3G_FLAG_ITALIC;
        }
        if ass_bool(field("Underline")) {
            flags |= TX3G_FLAG_UNDERLINE;
        }
        let font_size = field("Fontsize")
            .trim()
            .parse::<f32>()
            .map(|v| (v + 0.5).clamp(0.0, 255.0) as u8)
            .unwrap_or(0x12);
        styles.push(AssStyleInfo {
            name: field("Name").trim().to_string(),
            font_name: field("Fontname").trim().to_string(),
            font_size,
            primary_color: parse_ass_color(field("PrimaryColour")).unwrap_or(0xFFFF_FFFF),
            back_color: parse_ass_color(field("BackColour")).unwrap_or(0),
            flags,
        });
    }
    styles
}

/// The ASS default style: the row named "Default", else the first row
/// (mirrors `ff_ass_style_get(..., "Default")` fallback in movtextenc.c).
fn ass_default_style(styles: &[AssStyleInfo]) -> Option<&AssStyleInfo> {
    styles
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case("Default"))
        .or_else(|| styles.first())
}

/// Font table in movtextenc.c order: the default style's font first, then
/// each remaining style's font that is not already listed.
fn fonts_from_styles(styles: &[AssStyleInfo]) -> Vec<String> {
    let mut fonts: Vec<String> = Vec::new();
    let mut push = |name: &str| {
        if !name.is_empty() && !fonts.iter().any(|f| f == name) {
            fonts.push(name.to_string());
        }
    };
    if let Some(style) = ass_default_style(styles) {
        push(&style.font_name);
    }
    for style in styles {
        push(&style.font_name);
    }
    if fonts.is_empty() {
        fonts.push("Serif".to_string());
    }
    fonts
}

fn font_id_for_name(fonts: &[String], name: &str) -> u16 {
    fonts
        .iter()
        .position(|f| f == name)
        .map_or(1, |i| i as u16 + 1)
}

/// Whether `data` is a raw tx3g sample: a 16-bit text length, the text,
/// then a sequence of boxes that exactly fills the remainder.
fn is_tx3g_sample(data: &[u8]) -> bool {
    if data.len() < 2 {
        return false;
    }
    let text_len = u16::from_be_bytes([data[0], data[1]]) as usize;
    if text_len > data.len() - 2 {
        return false;
    }
    let mut rest = &data[2 + text_len..];
    while !rest.is_empty() {
        if rest.len() < 8 {
            return false;
        }
        let size = u32::from_be_bytes(rest[0..4].try_into().unwrap()) as usize;
        if size < 8 || size > rest.len() {
            return false;
        }
        rest = &rest[size..];
    }
    true
}

/// Accumulates plain text and style spans (character offsets).
struct SegBuilder {
    text: String,
    char_len: usize,
    spans: Vec<(usize, usize, ResStyle)>,
    cur: ResStyle,
    seg_start: usize,
}

impl SegBuilder {
    fn new(cur: ResStyle) -> Self {
        Self {
            text: String::new(),
            char_len: 0,
            spans: Vec::new(),
            cur,
            seg_start: 0,
        }
    }

    fn push_text(&mut self, s: &str) {
        self.char_len += s.chars().count();
        self.text.push_str(s);
    }

    fn set_style(&mut self, style: ResStyle) {
        if style != self.cur {
            if self.char_len > self.seg_start {
                self.spans.push((self.seg_start, self.char_len, self.cur));
            }
            self.seg_start = self.char_len;
            self.cur = style;
        }
    }

    fn finish(mut self) -> (String, Vec<(usize, usize, ResStyle)>) {
        if self.char_len > self.seg_start {
            let span = (self.seg_start, self.char_len, self.cur);
            self.spans.push(span);
        }
        (self.text, self.spans)
    }
}

fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(idx) = rest.find('&') {
        out.push_str(&rest[..idx]);
        rest = &rest[idx..];
        let Some(semi) = rest.find(';') else {
            break;
        };
        let entity = &rest[1..semi];
        let replacement: Option<String> = match entity {
            "amp" => Some("&".into()),
            "lt" => Some("<".into()),
            "gt" => Some(">".into()),
            "quot" => Some("\"".into()),
            "apos" => Some("'".into()),
            _ => {
                let code = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse::<u32>().ok()));
                code.and_then(char::from_u32).map(|c| c.to_string())
            }
        };
        match replacement {
            Some(replacement) => {
                out.push_str(&replacement);
                rest = &rest[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_html_color(value: &str) -> Option<u32> {
    let value = value.trim().trim_matches('"').trim_matches('\'');
    let rgb = match value.strip_prefix('#') {
        Some(hex) if hex.len() == 3 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let v = u32::from_str_radix(hex, 16).ok()?;
            let r = (v >> 8) & 0xF;
            let g = (v >> 4) & 0xF;
            let b = v & 0xF;
            ((r << 4 | r) << 16) | ((g << 4 | g) << 8) | (b << 4 | b)
        }
        Some(hex) if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            u32::from_str_radix(hex, 16).ok()?
        }
        _ if value.len() == 6 && value.bytes().all(|b| b.is_ascii_hexdigit()) => {
            u32::from_str_radix(value, 16).ok()?
        }
        _ => match value.to_ascii_lowercase().as_str() {
            "black" => 0x000000,
            "white" => 0xFFFFFF,
            "red" => 0xFF0000,
            "green" => 0x008000,
            "blue" => 0x0000FF,
            "yellow" => 0xFFFF00,
            "cyan" => 0x00FFFF,
            "magenta" => 0xFF00FF,
            _ => return None,
        },
    };
    Some(((rgb >> 16) << 24) | (((rgb >> 8) & 0xFF) << 16) | ((rgb & 0xFF) << 8) | 0xFF)
}

/// Parse bare cue text with SRT/WebVTT markup (`<b>`, `<i>`, `<u>`,
/// `<font color="...">`) into plain text plus style spans.
fn parse_markup_text(input: &str, default: ResStyle) -> (String, Vec<(usize, usize, ResStyle)>) {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut builder = SegBuilder::new(default);
    let mut flags = default.flags;
    let mut color = default.color;
    let mut color_stack: Vec<u32> = Vec::new();
    let apply = |builder: &mut SegBuilder, flags: u8, color: u32| {
        builder.set_style(ResStyle {
            flags,
            color,
            ..default
        });
    };

    let bytes = normalized.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let Some(lt_rel) = normalized[pos..].find('<') else {
            let text = decode_entities(&normalized[pos..]);
            builder.push_text(&text);
            break;
        };
        let lt = pos + lt_rel;
        if lt > pos {
            let text = decode_entities(&normalized[pos..lt]);
            builder.push_text(&text);
        }
        let Some(gt_rel) = normalized[lt..].find('>') else {
            let text = decode_entities(&normalized[lt..]);
            builder.push_text(&text);
            break;
        };
        let gt = lt + gt_rel;
        let tag = normalized[lt + 1..gt].trim().to_ascii_lowercase();
        let (closing, name) = match tag.strip_prefix('/') {
            Some(rest) => (true, rest.trim_start()),
            None => (false, tag.as_str()),
        };
        let name: String = name
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        match name.as_str() {
            "b" => {
                if closing {
                    flags &= !TX3G_FLAG_BOLD;
                } else {
                    flags |= TX3G_FLAG_BOLD;
                }
                apply(&mut builder, flags, color);
            }
            "i" => {
                if closing {
                    flags &= !TX3G_FLAG_ITALIC;
                } else {
                    flags |= TX3G_FLAG_ITALIC;
                }
                apply(&mut builder, flags, color);
            }
            "u" => {
                if closing {
                    flags &= !TX3G_FLAG_UNDERLINE;
                } else {
                    flags |= TX3G_FLAG_UNDERLINE;
                }
                apply(&mut builder, flags, color);
            }
            "font" if !closing => {
                if let Some(attr) = tag.find("color") {
                    let after = tag[attr + "color".len()..]
                        .trim_start()
                        .strip_prefix('=')
                        .map(str::trim_start)
                        .unwrap_or_else(|| tag[attr + "color".len()..].trim_start());
                    let raw = if let Some(rest) =
                        after.strip_prefix('"').or_else(|| after.strip_prefix('\''))
                    {
                        let quote = after.chars().next().unwrap_or('"');
                        rest.split(quote).next().unwrap_or(rest)
                    } else {
                        after.split_whitespace().next().unwrap_or("")
                    };
                    if let Some(parsed) = parse_html_color(raw) {
                        color_stack.push(color);
                        color = parsed;
                        apply(&mut builder, flags, color);
                    }
                }
            }
            "font" => {
                if let Some(prev) = color_stack.pop() {
                    color = prev;
                    apply(&mut builder, flags, color);
                }
            }
            "br" if !closing => builder.push_text("\n"),
            _ => {}
        }
        pos = gt + 1;
    }
    builder.finish()
}

fn strip_webvtt_header(text: &str) -> String {
    let mut lines = text.lines();
    for line in &mut lines {
        if line.contains("-->") {
            return lines.collect::<Vec<_>>().join("\n");
        }
    }
    // No timing line: Matroska D_WEBVTT packets are id/settings/text with
    // the two header lines possibly empty ("\n\ntext"). Bare SubWebvtt text
    // is indistinguishable from that framing, so only leading empty lines are
    // removed: treating the first two lines as a header would truncate a bare
    // multiline cue.
    if let Some(rest) = text.strip_prefix("\n\n") {
        rest.to_string()
    } else if let Some(rest) = text.strip_prefix('\n') {
        rest.to_string()
    } else {
        text.to_string()
    }
}

/// Resolve an ASS style name against the track's parsed header styles.
fn resolve_ass_style<'a>(styles: &'a [AssStyleInfo], name: &str) -> Option<&'a AssStyleInfo> {
    if !name.is_empty()
        && let Some(style) = styles.iter().find(|s| s.name == name)
    {
        return Some(style);
    }
    ass_default_style(styles)
}

fn ass_tag_value(rest: &str) -> f64 {
    rest.trim().parse::<f64>().unwrap_or(0.0)
}

/// Convert an ASS packet (or `Dialogue:` line) to plain text plus spans.
fn parse_ass_packet(track: &TrackState, data: &[u8]) -> (String, Vec<(usize, usize, ResStyle)>) {
    let full = String::from_utf8_lossy(data).into_owned();
    let (style_name, body) = if let Some(rest) = full.strip_prefix("Dialogue:") {
        let fields: Vec<&str> = rest.splitn(10, ',').collect();
        if fields.len() == 10 {
            (fields[3].trim().to_string(), fields[9].to_string())
        } else {
            (String::new(), full.clone())
        }
    } else {
        let fields: Vec<&str> = full.splitn(9, ',').collect();
        if fields.len() == 9 {
            (fields[2].trim().to_string(), fields[8].to_string())
        } else {
            (String::new(), full.clone())
        }
    };

    let default = ResStyle::track_default(track);
    let base = resolve_ass_style(&track.ass_styles, &style_name)
        .map(|s| ResStyle {
            font_id: if s.font_name.is_empty() {
                default.font_id
            } else {
                font_id_for_name(&track.tx3g_fonts, &s.font_name)
            },
            flags: s.flags,
            fontsize: s.font_size,
            color: s.primary_color,
        })
        .unwrap_or(default);
    let mut builder = SegBuilder::new(base);
    let mut cur = base;

    let chars: Vec<char> = body.chars().collect();
    let mut i = 0usize;
    let mut run_start = 0usize;
    while i < chars.len() {
        match chars[i] {
            '{' => {
                if run_start < i {
                    let run: String = chars[run_start..i].iter().collect();
                    builder.push_text(&run);
                }
                let mut j = i + 1;
                while j < chars.len() && chars[j] != '}' {
                    j += 1;
                }
                let block: String = chars[i + 1..j].iter().collect();
                for tag in block.split('\\') {
                    let tag = tag.trim();
                    if tag.is_empty() {
                        continue;
                    }
                    if let Some(rest) = tag.strip_prefix("1c") {
                        if let Some(color) = parse_ass_color(rest) {
                            cur.color = color;
                        }
                    } else if let Some(rest) = tag.strip_prefix("1a") {
                        if let Some(parsed) = parse_ass_color(rest) {
                            cur.color = (cur.color & 0xFFFF_FF00) | (parsed & 0xFF);
                        }
                    } else if let Some(rest) = tag.strip_prefix("fn") {
                        let name = rest.trim();
                        if !name.is_empty() {
                            cur.font_id = font_id_for_name(&track.tx3g_fonts, name);
                        }
                    } else if let Some(rest) = tag.strip_prefix("fs") {
                        cur.fontsize = (ass_tag_value(rest) + 0.5).clamp(0.0, 255.0) as u8;
                    } else if let Some(rest) = tag.strip_prefix('r') {
                        if let Some(style) = resolve_ass_style(&track.ass_styles, rest.trim()) {
                            cur = ResStyle {
                                font_id: if style.font_name.is_empty() {
                                    default.font_id
                                } else {
                                    font_id_for_name(&track.tx3g_fonts, &style.font_name)
                                },
                                flags: style.flags,
                                fontsize: style.font_size,
                                color: style.primary_color,
                            };
                        } else {
                            cur = base;
                        }
                    } else {
                        let name_end = tag
                            .find(|c: char| !c.is_ascii_alphabetic())
                            .unwrap_or(tag.len());
                        let (name, rest) = tag.split_at(name_end);
                        match name {
                            "b" => {
                                if ass_tag_value(rest) != 0.0 {
                                    cur.flags |= TX3G_FLAG_BOLD;
                                } else {
                                    cur.flags &= !TX3G_FLAG_BOLD;
                                }
                            }
                            "i" => {
                                if ass_tag_value(rest) != 0.0 {
                                    cur.flags |= TX3G_FLAG_ITALIC;
                                } else {
                                    cur.flags &= !TX3G_FLAG_ITALIC;
                                }
                            }
                            "u" => {
                                if ass_tag_value(rest) != 0.0 {
                                    cur.flags |= TX3G_FLAG_UNDERLINE;
                                } else {
                                    cur.flags &= !TX3G_FLAG_UNDERLINE;
                                }
                            }
                            _ => {}
                        }
                    }
                    builder.set_style(cur);
                }
                i = if j < chars.len() { j + 1 } else { j };
                run_start = i;
            }
            '\\' if i + 1 < chars.len() && matches!(chars[i + 1], 'N' | 'n' | 'h') => {
                if run_start < i {
                    let run: String = chars[run_start..i].iter().collect();
                    builder.push_text(&run);
                }
                builder.push_text(if chars[i + 1] == 'h' { " " } else { "\n" });
                i += 2;
                run_start = i;
            }
            _ => i += 1,
        }
    }
    if run_start < chars.len() {
        let run: String = chars[run_start..].iter().collect();
        builder.push_text(&run);
    }
    builder.finish()
}

/// Build a tx3g sample (length-prefixed text + optional `styl` box) from
/// plain text and style spans. Spans matching the track default style are
/// not recorded, like movtextenc.c.
fn build_tx3g_sample(
    track: &TrackState,
    text: &str,
    spans: &[(usize, usize, ResStyle)],
) -> Vec<u8> {
    let default = ResStyle::track_default(track);
    let mut text_bytes = text.as_bytes();
    if text_bytes.len() > u16::MAX as usize {
        let mut len = u16::MAX as usize;
        while len > 0 && !text.is_char_boundary(len) {
            len -= 1;
        }
        text_bytes = &text_bytes[..len];
    }
    let char_count = text[..text_bytes.len()].chars().count();
    let records: Vec<(u16, u16, ResStyle)> = spans
        .iter()
        .filter(|(_, _, style)| *style != default)
        .filter_map(|&(start, end, style)| {
            let end = end.min(char_count) as u16;
            let start = start.min(char_count) as u16;
            (start < end).then_some((start, end, style))
        })
        .collect();

    let mut out = Vec::with_capacity(2 + text_bytes.len() + 10 + records.len() * 12);
    out.extend_from_slice(&(text_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(text_bytes);
    if !records.is_empty() {
        out.extend_from_slice(&((records.len() * 12 + 10) as u32).to_be_bytes());
        out.extend_from_slice(b"styl");
        out.extend_from_slice(&(records.len() as u16).to_be_bytes());
        for (start, end, style) in records {
            out.extend_from_slice(&start.to_be_bytes());
            out.extend_from_slice(&end.to_be_bytes());
            out.extend_from_slice(&style.font_id.to_be_bytes());
            out.push(style.flags);
            out.push(style.fontsize);
            out.extend_from_slice(&style.color.to_be_bytes());
        }
    }
    out
}

/// Convert one subtitle packet payload to a tx3g sample (see the section
/// comment above for the accepted shapes).
fn tx3g_sample_for_packet(track: &TrackState, packet: &Packet) -> Vec<u8> {
    let data = packet.data.data();
    if data.is_empty() {
        return vec![0, 0];
    }
    if track.codec_id == CodecId::SubMovText && is_tx3g_sample(data) {
        return data.to_vec();
    }
    let default = ResStyle::track_default(track);
    let (text, spans) = match track.codec_id {
        CodecId::SubSsa => parse_ass_packet(track, data),
        CodecId::SubWebvtt => {
            let body = strip_webvtt_header(&String::from_utf8_lossy(data));
            parse_markup_text(&body, default)
        }
        _ => parse_markup_text(&String::from_utf8_lossy(data), default),
    };
    build_tx3g_sample(track, &text, &spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader};
    use oxmpeg_format::io::{BufferedIo, FileIo};

    /// Roundtrip test: create a minimal H.264 MP4, verify it has the expected
    /// box structure (ftyp, mdat, moov).
    #[test]
    fn test_mp4_muxer_basic_structure() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_muxer.mp4";

        // Set up a video stream
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25); // 25 fps
        // Minimal avcC extradata (version 1, profile 66 baseline, level 30)
        params.extradata = vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF,
            0xE1, // configurationVersion, profile, compat, level, NALU len - 1, numSPS
            0x00, 0x04, // SPS length
            0x67, 0x42, 0xC0, 0x1E, // fake SPS
            0x01, // numPPS
            0x00, 0x02, // PPS length
            0x68, 0xCE, // fake PPS
        ];

        let stream = Stream::new(0, params);

        // Create muxer and write
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer
            .write_header(&mut io, &[stream])
            .expect("write_header");

        // Write 3 packets (keyframe, non-key, non-key)
        for i in 0..3 {
            let data = vec![0u8; 100 + i * 10]; // varying sizes
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).expect("write_packet");
        }

        muxer.write_trailer(&mut io).expect("write_trailer");
        drop(io);

        // Read back and verify box structure
        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();
        // No composition reordering: cslg is not meaningful and is omitted.
        assert!(!data.windows(4).any(|w| w == b"cslg"));

        // Parse top-level boxes
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "mdat", "moov"]);

        // Verify ftyp contains isom brand
        let (_, ftyp_start, ftyp_size) = &boxes[0];
        let ftyp_data = &data[*ftyp_start..*ftyp_start + *ftyp_size];
        assert_eq!(&ftyp_data[8..12], b"isom"); // major brand

        // Verify mdat size accounts for packet data (100 + 110 + 120 = 330 + 16 extended header)
        let (_, _, mdat_size) = &boxes[1];
        assert_eq!(*mdat_size, 330 + 16);

        // Verify moov has mvhd and trak inside
        let (_, moov_start, moov_size) = &boxes[2];
        let moov_data = &data[*moov_start + 8..*moov_start + *moov_size];
        let inner_boxes = parse_top_level_boxes(moov_data);
        let inner_types: Vec<&str> = inner_boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(inner_types, vec!["mvhd", "trak"]);
    }

    /// Verify ffprobe can read the MP4 we produce.
    #[test]
    fn test_mp4_ffprobe_validates() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_ffprobe.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // Minimal avcC
        params.extradata = vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00,
            0x02, 0x68, 0xCE,
        ];

        let stream = Stream::new(0, params);
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..5 {
            let data = vec![0u8; 200];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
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

        // Run ffprobe on the output
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                tmp_path,
            ])
            .output();

        std::fs::remove_file(tmp_path).ok();

        match output {
            Ok(result) => {
                let stdout = String::from_utf8_lossy(&result.stdout);
                let stderr = String::from_utf8_lossy(&result.stderr);
                assert!(result.status.success(), "ffprobe failed: {}", stderr);
                // Verify it detected the video stream
                assert!(stdout.contains("\"codec_type\": \"video\""));
                assert!(stdout.contains("\"width\": 320"));
                assert!(stdout.contains("\"height\": 240"));
            }
            Err(_) => {
                // ffprobe not available — skip silently
            }
        }
    }

    /// Mux three H.264 packets with `params` to `path` and return the bytes.
    fn mux_h264_mp4(path: &std::path::Path, params: CodecParameters) -> Vec<u8> {
        let stream = Stream::new(0, params);
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(path.to_str().unwrap()).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3 {
            let pkt = test_packet(0, i, i, 1, i == 0, &[0u8; 64]);
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);
        std::fs::read(path).expect("read muxed file")
    }

    /// Stream parameters of the first stream of the MP4 at `path`.
    fn demux_first_stream_params(path: &std::path::Path) -> CodecParameters {
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        header.streams[0].codec_params.clone()
    }

    /// `colr` box: nclx with BT.709 primaries/transfer/matrix and the
    /// limited-range flag, written into the avc1 sample entry, then read back
    /// by our demuxer and by ffprobe.
    #[test]
    fn test_colr_nclx_roundtrip() {
        let path =
            std::env::temp_dir().join(format!("oxmpeg_colr_roundtrip_{}.mp4", std::process::id()));

        let mut params = test_h264_params();
        params.color_primaries = ColorPrimaries::Bt709;
        params.color_trc = ColorTransferCharacteristic::Bt709;
        params.color_space = ColorSpace::Bt709;
        params.color_range = ColorRange::Mpeg;

        let data = mux_h264_mp4(&path, params.clone());

        // Raw box: colr -> nclx, pri 1, trc 1, matrix 1, limited range.
        let colr = data
            .windows(4)
            .position(|w| w == b"colr")
            .expect("colr box written");
        assert_eq!(
            &data[colr + 4..colr + 15],
            &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0]
        );

        let demuxed = demux_first_stream_params(&path);
        assert_eq!(demuxed.color_primaries, params.color_primaries);
        assert_eq!(demuxed.color_trc, params.color_trc);
        assert_eq!(demuxed.color_space, params.color_space);
        assert_eq!(demuxed.color_range, params.color_range);

        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=color_primaries,color_transfer,color_space,color_range",
                "-of",
                "default=noprint_wrappers=1",
                path.to_str().unwrap(),
            ])
            .output();
        std::fs::remove_file(&path).ok();
        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(stdout.contains("color_primaries=bt709"), "got: {stdout}");
            assert!(stdout.contains("color_transfer=bt709"), "got: {stdout}");
            assert!(stdout.contains("color_space=bt709"), "got: {stdout}");
            assert!(stdout.contains("color_range=tv"), "got: {stdout}");
        }
    }

    /// Without a complete colour description no colr box is written, and the
    /// output stays byte-identical to the pre-existing no-metadata output.
    #[test]
    fn test_colr_absent_without_color_info() {
        let path =
            std::env::temp_dir().join(format!("oxmpeg_colr_absent_{}.mp4", std::process::id()));

        let baseline = mux_h264_mp4(&path, test_h264_params());
        assert!(!baseline.windows(4).any(|w| w == b"colr"));

        // Range alone cannot be written (FFmpeg requires primaries, transfer
        // and matrix), so the output is unchanged.
        let mut range_only = test_h264_params();
        range_only.color_range = ColorRange::Jpeg;
        assert_eq!(baseline, mux_h264_mp4(&path, range_only));

        // Same for an incomplete primaries-only description.
        let mut primaries_only = test_h264_params();
        primaries_only.color_primaries = ColorPrimaries::Bt709;
        assert_eq!(baseline, mux_h264_mp4(&path, primaries_only));

        std::fs::remove_file(&path).ok();
    }

    /// OpusHead extradata (19 bytes, mapping family 0): `OpusHead` magic +
    /// version 1 + 2 channels + pre-skip 0 + 48000 Hz input rate + 0 output
    /// gain + family 0.
    fn test_opus_head() -> Vec<u8> {
        let mut h = b"OpusHead".to_vec();
        h.push(1); // version
        h.push(2); // channels
        h.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
        h.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate
        h.extend_from_slice(&0i16.to_le_bytes()); // output gain
        h.push(0); // mapping family
        h
    }

    /// Opus stream parameters for the MP4 roundtrip test.
    fn test_opus_params() -> CodecParameters {
        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.sample_rate = 48_000;
        params.channel_layout.nb_channels = 2;
        params.extradata = test_opus_head();
        params.time_base = Rational::new(1, 48_000);
        params
    }

    /// Mux Opus audio, verify the `Opus`/`dOps` stsd bytes, demux with our
    /// own MP4 demuxer, and cross-check with ffprobe when available.
    #[test]
    fn test_mp4_mux_opus_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_mp4_opus_roundtrip_{}.mp4",
            std::process::id()
        ));

        let stream = Stream::new(0, test_opus_params());

        let payloads: Vec<Vec<u8>> = vec![vec![0x01; 100], vec![0x02; 150], vec![0x03; 200]];
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, (i * 960) as i64, (i * 960) as i64, 960, true, p))
            .collect();

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(path.to_str().unwrap()).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for pkt in &packets {
            muxer.write_packet(&mut io, pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(&path).expect("read muxed file");

        // stsd carries an Opus sample entry with a dOps box. The OpusHead
        // magic in extradata also contains "Opus"; require the box shape
        // [size(4)]"Opus" so the sample entry is found, not the extradata.
        let opus_pos = data
            .windows(4)
            .enumerate()
            .filter(|(i, w)| *w == b"Opus" && *i >= 4 && data[i - 4..*i].len() == 4)
            .map(|(i, _)| i - 4)
            .next()
            .expect("Opus sample entry written");
        assert_eq!(&data[opus_pos + 4..opus_pos + 8], b"Opus");

        // Expected dOps payload: version + channels as plain bytes,
        // pre-skip/input-rate/gain little-endian (Ogg OpusHead layout),
        // then the mapping family, mirroring FFmpeg's mov_write_dops_tag().
        let head = test_opus_head();
        let channels = head[9].max(1);
        let pre_skip = u16::from_le_bytes([head[10], head[11]]);
        let input_rate = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        let output_gain = i16::from_le_bytes([head[16], head[17]]);
        let family = head[18];
        let mut expected_dops = Vec::new();
        expected_dops.push(0); // version
        expected_dops.push(channels);
        expected_dops.extend_from_slice(&pre_skip.to_le_bytes());
        expected_dops.extend_from_slice(&input_rate.to_le_bytes());
        expected_dops.extend_from_slice(&output_gain.to_le_bytes());
        expected_dops.push(family);

        let dops_pos = data
            .windows(4)
            .skip(opus_pos)
            .position(|w| w == b"dOps")
            .map(|p| opus_pos + p)
            .expect("dOps box written");
        assert_eq!(&data[dops_pos..dops_pos + 4], b"dOps");
        let dops_size =
            u32::from_be_bytes(data[dops_pos - 4..dops_pos].try_into().unwrap()) as usize;
        // dOps is a plain box: [size(4)][type(4)] then payload, so the
        // payload starts right after the 4-byte type field.
        let dops_payload = &data[dops_pos + 4..dops_pos + 4 + (dops_size - 8)];
        assert_eq!(dops_payload, &expected_dops[..]);

        // Demux roundtrip with the oxmpeg MP4 demuxer: codec, timescale,
        // packet data and timestamps survive.
        let (header, got) = demux_bytes(&data, "opus");
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Opus);
        assert_eq!(header.streams[0].codec_params.sample_rate, 48_000);
        assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 2);
        assert_eq!(got.len(), payloads.len());
        for (i, pkt) in got.iter().enumerate() {
            assert_eq!(pkt.data.data(), &payloads[i], "packet {i} payload");
            assert_eq!(pkt.dts, (i * 960) as i64, "packet {i} dts");
            assert_eq!(pkt.pts, (i * 960) as i64, "packet {i} pts");
        }

        // ffprobe cross-check, when available.
        let probe_path =
            std::env::temp_dir().join(format!("oxmpeg_mp4_opus_probe_{}.mp4", std::process::id()));
        std::fs::write(&probe_path, &data).expect("write probe mp4");
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "json",
                probe_path.to_str().unwrap(),
            ])
            .output();
        std::fs::remove_file(&probe_path).ok();
        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(stdout.contains("opus"), "ffprobe codec: {stdout}");
            assert!(stdout.contains("48000"), "ffprobe sample rate: {stdout}");
            assert!(
                stdout.contains("\"channels\": 2"),
                "ffprobe channels: {stdout}"
            );
        }

        std::fs::remove_file(&path).ok();
    }

    /// Opus extradata shorter than 19 bytes is rejected, like FFmpeg's
    /// mov_write_dops_tag().
    #[test]
    fn test_mp4_mux_opus_rejects_short_extradata() {
        let mut params = test_opus_params();
        params.extradata = b"OpusHead\x01\x02\x00\x00".to_vec(); // 13 bytes < 19
        let stream = Stream::new(0, params);
        let mut muxer = Mp4Muxer::new();
        let path =
            std::env::temp_dir().join(format!("oxmpeg_mp4_opus_bad_{}.mp4", std::process::id()));
        let file_io = FileIo::create(path.to_str().unwrap()).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        assert!(matches!(err, Error::InvalidData));
        std::fs::remove_file(&path).ok();
    }

    /// Non-seekable writer that shares its buffer, so a test can inspect the
    /// bytes a pipe would have received.
    #[derive(Clone)]
    struct SharedPipeWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl oxmpeg_format::io::IoContext for SharedPipeWriter {
        fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
            Ok(0)
        }
        fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, _pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
            Err(Error::Other("not seekable".into()))
        }
        fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.lock().unwrap().len() as u64)
        }
        fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    /// Seekable writer over a shared in-memory buffer: read-back and
    /// repositioning (the sidx insertion shifts the fragments) without
    /// touching the disk.
    #[derive(Clone)]
    struct SharedSeekableWriter {
        data: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        pos: u64,
    }

    impl oxmpeg_format::io::IoContext for SharedSeekableWriter {
        fn read(&mut self, buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
            let data = self.data.lock().unwrap();
            let start = (self.pos as usize).min(data.len());
            let n = (data.len() - start).min(buf.len());
            buf[..n].copy_from_slice(&data[start..start + n]);
            self.pos += n as u64;
            Ok(n)
        }
        fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
            let mut data = self.data.lock().unwrap();
            let start = self.pos as usize;
            if data.len() < start {
                data.resize(start, 0);
            }
            let end = start + buf.len();
            if data.len() < end {
                data.resize(end, 0);
            }
            data[start..end].copy_from_slice(buf);
            self.pos = end as u64;
            Ok(buf.len())
        }
        fn seek(&mut self, pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
            let len = self.data.lock().unwrap().len() as i64;
            let target = match pos {
                std::io::SeekFrom::Start(p) => p as i64,
                std::io::SeekFrom::Current(d) => self.pos as i64 + d,
                std::io::SeekFrom::End(d) => len + d,
            };
            if target < 0 {
                return Err(Error::InvalidArgument);
            }
            self.pos = target as u64;
            Ok(self.pos)
        }
        fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.pos)
        }
        fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.data.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// Fragment a short H.264 stream into a non-seekable sink and read it back
    /// with the demuxer: ftyp+moov(mvex) then one moof+mdat per keyframe.
    #[test]
    fn test_fragmented_output_non_seekable_roundtrip() {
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
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedPipeWriter(sink.clone())));

        muxer.write_header(&mut io, &[stream]).unwrap();

        let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0xA0 + i as u8; 100 + i * 7]).collect();
        for (i, payload) in payloads.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            // Keyframes at 0 and 3 cut fragments of 3 and 2 samples.
            if i == 0 || i == 3 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = sink.lock().unwrap().clone();

        // Sequential layout: no size patching, one moof+mdat per fragment.
        let boxes = parse_top_level_boxes(&data);
        let types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(types, vec!["ftyp", "moov", "moof", "mdat", "moof", "mdat"]);
        assert!(
            !data.windows(4).any(|w| w == b"mfra"),
            "a non-seekable sink cannot carry a trailing mfra index"
        );
        for name in [
            b"mvex", b"trex", b"mfhd", b"traf", b"tfhd", b"tfdt", b"trun",
        ] {
            assert!(
                data.windows(4).any(|w| w == name),
                "missing box {}",
                String::from_utf8_lossy(name)
            );
        }
        assert!(
            !data.windows(4).any(|w| w == b"edts"),
            "an unedited video track must not get an edit list"
        );

        // Demux it back: same packets, same PTS/DTS.
        let path = std::env::temp_dir().join("oxmpeg_test_mp4_frag_roundtrip.mp4");
        std::fs::write(&path, &data).expect("write fragmented mp4");
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
        assert!(header.duration > 0, "fragmented duration must be derived");

        let mut got = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            got.push((pkt.dts, pkt.pts, pkt.data.data().to_vec()));
        }
        assert_eq!(got.len(), payloads.len());
        for (i, (dts, pts, data)) in got.iter().enumerate() {
            assert_eq!(*dts, i as i64);
            assert_eq!(*pts, i as i64);
            assert_eq!(data, &payloads[i]);
        }
        std::fs::remove_file(&path).ok();

        // And ffprobe must accept the pipe bytes.
        let probe_path = std::env::temp_dir().join("oxmpeg_test_mp4_frag_probe.mp4");
        std::fs::write(&probe_path, &data).unwrap();
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                probe_path.to_str().unwrap(),
            ])
            .output();
        std::fs::remove_file(&probe_path).ok();
        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(stdout.contains("\"codec_type\": \"video\""));
            assert!(stdout.contains("\"width\": 320"));
        }
    }

    /// Seekable fragmented output: a sidx sits between moov and the first
    /// moof, and its entries describe exactly the fragments that were written.
    #[test]
    fn test_fragmented_seekable_sidx_matches_fragments() {
        let stream = Stream::new(0, test_h264_params());
        // Six video samples, keyframes at 0 and 3: two fragments of three.
        let payloads: Vec<Vec<u8>> = (0..6).map(|i| vec![0xA0 + i as u8; 80 + i * 9]).collect();
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, i as i64, i as i64, 1, i == 0 || i == 3, p))
            .collect();
        let data = mux_fragmented_seekable(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let boxes = parse_top_level_boxes(&data);
        let types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(
            types,
            vec![
                "ftyp", "moov", "sidx", "moof", "mdat", "moof", "mdat", "mfra"
            ],
            "sidx must sit right after moov and before the first moof"
        );

        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 2);
        for frag in &frags {
            for traf in &frag.trafs {
                // Inserting the sidx shifted the whole file; absolute
                // base offsets would be stale, so tfhd must be moof-relative.
                assert!(traf.base_data_offset.is_none());
            }
        }

        let (_, sidx_start, sidx_size) = boxes[2];
        let sidx = summarize_sidx(&data, sidx_start);
        assert_eq!(sidx.track_id, 1);
        assert_eq!(sidx.timescale, 25);
        assert_eq!(sidx.earliest_presentation_time, 0);
        assert_eq!(sidx.entries.len(), frags.len());
        // first_offset is measured from the end of the sidx to the first moof.
        assert_eq!(
            sidx.first_offset,
            frags[0].moof_start as u64 - (sidx_start + sidx_size) as u64
        );
        for (i, (size, duration, sap)) in sidx.entries.iter().enumerate() {
            let frag = &frags[i];
            let expected_size = (frag.moof_size + frag.mdat_size) as u32;
            let expected_duration: u32 = frag.trafs[0].sample_durations.iter().sum();
            assert_eq!(*size, expected_size, "fragment {i} referenced_size");
            assert_eq!(*duration, expected_duration, "fragment {i} duration");
            assert!(*sap, "fragment {i} starts on a keyframe");
        }

        // The demuxer still reads the shifted file back.
        let (_, demuxed) = demux_bytes(&data, "sidx");
        assert_eq!(demuxed.len(), packets.len());

        // ffprobe must accept it as well.
        if let Some(probed) = ffprobe_packets(&data, "sidx") {
            assert_eq!(probed.len(), packets.len());
        }
    }

    /// One sidx per track, each carrying that track's own fragment durations
    /// while referencing the same shared moof+mdat subsegments.
    #[test]
    fn test_fragmented_seekable_sidx_per_track() {
        let video = Stream::new(0, test_h264_params());
        let audio = Stream::new(1, test_aac_params());
        let packets = vec![
            test_packet(0, 0, 0, 1, true, &[0x10; 40]),
            test_packet(1, 0, 0, 1024, true, &[0x20; 30]),
            test_packet(0, 1, 1, 1, false, &[0x11; 41]),
            test_packet(1, 1024, 1024, 1024, true, &[0x21; 31]),
            test_packet(0, 2, 2, 1, false, &[0x12; 42]),
            // The keyframe cuts the first fragment.
            test_packet(0, 3, 3, 1, true, &[0x13; 43]),
            test_packet(1, 2048, 2048, 1024, true, &[0x22; 32]),
            test_packet(0, 4, 4, 1, false, &[0x14; 44]),
        ];
        let data = mux_fragmented_seekable(
            &[video, audio],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let boxes = parse_top_level_boxes(&data);
        let sidxs: Vec<(usize, usize)> = boxes
            .iter()
            .filter(|(t, _, _)| t == "sidx")
            .map(|(_, start, size)| (*start, *size))
            .collect();
        assert_eq!(sidxs.len(), 2, "one sidx per track");
        let first = summarize_sidx(&data, sidxs[0].0);
        let second = summarize_sidx(&data, sidxs[1].0);
        assert_eq!((first.track_id, second.track_id), (1, 2));
        assert_eq!((first.timescale, second.timescale), (25, 44100));
        // Fragment 1 holds v0..v2 and a0..a1; fragment 2 holds v3, v4 and a2.
        let video_durations: Vec<u32> = first.entries.iter().map(|e| e.1).collect();
        let audio_durations: Vec<u32> = second.entries.iter().map(|e| e.1).collect();
        assert_eq!(video_durations, vec![3, 2]);
        assert_eq!(audio_durations, vec![2048, 1024]);
        // Both tracks reference the same moof+mdat subsegments.
        for (a, b) in first.entries.iter().zip(second.entries.iter()) {
            assert_eq!(a.0, b.0, "shared subsegment sizes");
        }
        if let Some(probed) = ffprobe_packets(&data, "sidx_multi") {
            assert_eq!(probed.len(), packets.len());
        }
    }

    /// Seekable fragmented output ends with `mfra`: one `tfra` per track whose
    /// entries name each fragment's earliest presentation time and the offset
    /// of its `moof`, plus `mfro` carrying the total box size.
    #[test]
    fn test_fragmented_seekable_mfra_matches_fragments() {
        let stream = Stream::new(0, test_h264_params());
        // Six video samples, keyframes at 0 and 3: two fragments of three.
        let payloads: Vec<Vec<u8>> = (0..6).map(|i| vec![0xA0 + i as u8; 80 + i * 9]).collect();
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, i as i64, i as i64, 1, i == 0 || i == 3, p))
            .collect();
        let data = mux_fragmented_seekable(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let boxes = parse_top_level_boxes(&data);
        assert_eq!(
            boxes.last().unwrap().0,
            "mfra",
            "mfra must be the trailing box"
        );
        let (_, mfra_start, mfra_size) = *boxes.last().unwrap();
        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 2);

        let mfra = summarize_mfra(&data, mfra_start);
        assert_eq!(mfra.size, mfra_size);
        assert_eq!(
            mfra.mfro_size as usize, mfra_size,
            "mfro stores the total mfra size"
        );
        assert_eq!(mfra.tracks.len(), 1, "one tfra per track");
        let (track_id, entries) = &mfra.tracks[0];
        assert_eq!(*track_id, 1);
        assert_eq!(entries.len(), frags.len());
        for (i, (time, offset, traf, trun, sample)) in entries.iter().enumerate() {
            assert_eq!(
                *time,
                frags[i].trafs[0].tfdt.unwrap(),
                "fragment {i}: tfra time is the moof's tfdt"
            );
            assert_eq!(
                *offset, frags[i].moof_start as u64,
                "fragment {i}: tfra offset points at the moof"
            );
            assert_eq!(
                &data[*offset as usize + 4..*offset as usize + 8],
                b"moof",
                "fragment {i}: indexed box is a moof"
            );
            assert_eq!((*traf, *trun, *sample), (1, 1, 1));
        }
    }

    /// Every track gets its own `tfra`, with that track's presentation times
    /// and fragment offsets even though all tracks share the moofs.
    #[test]
    fn test_fragmented_seekable_mfra_per_track() {
        let video = Stream::new(0, test_h264_params());
        let audio = Stream::new(1, test_aac_params());
        let packets = vec![
            test_packet(0, 0, 0, 1, true, &[0x10; 40]),
            test_packet(1, 0, 0, 1024, true, &[0x20; 30]),
            test_packet(0, 1, 1, 1, false, &[0x11; 41]),
            test_packet(1, 1024, 1024, 1024, true, &[0x21; 31]),
            test_packet(0, 2, 2, 1, false, &[0x12; 42]),
            // The video keyframe cuts the first fragment.
            test_packet(0, 3, 3, 1, true, &[0x13; 43]),
            test_packet(1, 2048, 2048, 1024, true, &[0x22; 32]),
            test_packet(0, 4, 4, 1, false, &[0x14; 44]),
        ];
        let data = mux_fragmented_seekable(
            &[video, audio],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let boxes = parse_top_level_boxes(&data);
        let (_, mfra_start, _) = *boxes.last().unwrap();
        let mfra = summarize_mfra(&data, mfra_start);
        assert_eq!(mfra.tracks.len(), 2, "one tfra per track");
        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 2);
        for (track_idx, (track_id, entries)) in mfra.tracks.iter().enumerate() {
            assert_eq!(*track_id, track_idx as u32 + 1);
            assert_eq!(entries.len(), frags.len());
            for (i, (time, offset, ..)) in entries.iter().enumerate() {
                assert_eq!(
                    *offset, frags[i].moof_start as u64,
                    "track {track_id} fragment {i}: shared moof offset"
                );
                let traf = frags[i]
                    .trafs
                    .iter()
                    .find(|t| t.track_id == *track_id)
                    .expect("track must have a traf in every indexed fragment");
                assert_eq!(
                    *time,
                    traf.tfdt.unwrap(),
                    "track {track_id} fragment {i}: tfra time is the traf's tfdt"
                );
            }
        }
    }

    /// Regular two-pass output is untouched by the segment index: no sidx,
    /// same top-level layout as before.
    #[test]
    fn test_non_fragmented_output_has_no_sidx() {
        let stream = Stream::new(0, test_h264_params());
        let mut muxer = Mp4Muxer::new();
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedSeekableWriter {
            data: sink.clone(),
            pos: 0,
        }));
        muxer.write_header(&mut io, &[stream]).unwrap();
        let pkt = test_packet(0, 0, 0, 1, true, &[0x30; 64]);
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let data = sink.lock().unwrap().clone();
        let types: Vec<String> = parse_top_level_boxes(&data)
            .iter()
            .map(|(t, _, _)| t.clone())
            .collect();
        assert_eq!(types, vec!["ftyp", "mdat", "moov"]);
        assert!(!data.windows(4).any(|w| w == b"sidx"));
        assert!(
            !data.windows(4).any(|w| w == b"mfra"),
            "non-fragmented output has no fragment index"
        );
    }

    /// The H.264 encoder emits Annex B access units while the avcC sample
    /// entry announces length-prefixed NAL units. The muxer re-frames them,
    /// like FFmpeg's mov muxer, so a decoder that trusts the avcC framing can
    /// read the samples back.
    #[test]
    fn test_h264_annexb_samples_are_reframed_as_nalff() {
        let stream = Stream::new(0, test_h264_params());
        let mut muxer = Mp4Muxer::new();
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedSeekableWriter {
            data: sink.clone(),
            pos: 0,
        }));
        muxer.write_header(&mut io, &[stream]).unwrap();
        let annexb = [
            0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1E, // SPS
            0, 0, 0, 1, 0x68, 0xCE, // PPS
            0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00, // IDR with a trailing zero
        ];
        muxer
            .write_packet(&mut io, &test_packet(0, 0, 0, 1, true, &annexb))
            .unwrap();
        // A sample already in NALFF form (a 1-byte AUD) is left alone: its
        // bytes are indistinguishable from an Annex B start code.
        let nalff = [0, 0, 0, 1, 0x09];
        muxer
            .write_packet(&mut io, &test_packet(0, 1, 1, 1, false, &nalff))
            .unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let data = sink.lock().unwrap().clone();

        let (_, packets) = demux_bytes(&data, "annexb_reframe");
        assert_eq!(packets.len(), 2);
        assert_eq!(
            packets[0].data.data(),
            &[
                0, 0, 0, 4, 0x67, 0x42, 0xC0, 0x1E, // SPS, trailing zero trimmed
                0, 0, 0, 2, 0x68, 0xCE, // PPS
                0, 0, 0, 3, 0x65, 0x88, 0x84, // IDR
            ]
        );
        assert_eq!(packets[1].data.data(), nalff);
    }

    /// The fragmented path buffers samples before writing them, so it must
    /// re-frame them at buffering time as well.
    #[test]
    fn test_h264_fragmented_annexb_samples_are_reframed() {
        let stream = Stream::new(0, test_h264_params());
        let packets = vec![test_packet(0, 0, 0, 1, true, &[0, 0, 0, 1, 0x65, 0x88])];
        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );
        let (_, demuxed) = demux_bytes(&data, "annexb_frag_reframe");
        assert_eq!(demuxed.len(), 1);
        assert_eq!(demuxed[0].data.data(), &[0, 0, 0, 2, 0x65, 0x88]);
    }

    // ------------------------------------------------------------------
    // Fragmented output edge cases
    // ------------------------------------------------------------------

    fn test_h264_params() -> CodecParameters {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        params
    }

    fn test_aac_params() -> CodecParameters {
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.extradata = vec![0x12, 0x10]; // AAC-LC 44100 stereo
        params
    }

    fn test_packet(
        stream_index: usize,
        dts: i64,
        pts: i64,
        duration: i64,
        key: bool,
        data: &[u8],
    ) -> Packet {
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(data);
        pkt.stream_index = stream_index;
        pkt.pts = pts;
        pkt.dts = dts;
        pkt.duration = duration;
        if key {
            pkt.flags = PacketFlags::KEY;
        }
        pkt
    }

    /// Mux `packets` into a non-seekable sink with the given fragment options
    /// and return the bytes a pipe would have received.
    fn mux_fragmented(streams: &[Stream], options: FragmentOptions, packets: &[Packet]) -> Vec<u8> {
        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            fragment: Some(options),
            ..Default::default()
        });
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedPipeWriter(sink.clone())));
        muxer.write_header(&mut io, streams).unwrap();
        for pkt in packets {
            muxer.write_packet(&mut io, pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);
        sink.lock().unwrap().clone()
    }

    /// Like [`mux_fragmented`], but into a seekable sink, the layout that gets
    /// a `sidx` segment index.
    fn mux_fragmented_seekable(
        streams: &[Stream],
        options: FragmentOptions,
        packets: &[Packet],
    ) -> Vec<u8> {
        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            fragment: Some(options),
            ..Default::default()
        });
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedSeekableWriter {
            data: sink.clone(),
            pos: 0,
        }));
        muxer.write_header(&mut io, streams).unwrap();
        for pkt in packets {
            muxer.write_packet(&mut io, pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        sink.lock().unwrap().clone()
    }

    /// Decoded fields of one `sidx` box.
    #[derive(Debug)]
    struct SidxSummary {
        track_id: u32,
        timescale: u32,
        earliest_presentation_time: u64,
        first_offset: u64,
        /// (referenced_size, subsegment_duration, starts_with_SAP)
        entries: Vec<(u32, u32, bool)>,
    }

    fn summarize_sidx(data: &[u8], start: usize) -> SidxSummary {
        let size = u32::from_be_bytes(data[start..start + 4].try_into().unwrap()) as usize;
        assert_eq!(&data[start + 4..start + 8], b"sidx");
        let mut off = start + 8;
        let version = data[off];
        let flags = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) & 0x00FF_FFFF;
        assert_eq!(flags, 0, "sidx flags");
        off += 4;
        let track_id = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
        off += 4;
        let timescale = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
        off += 4;
        let (earliest_presentation_time, first_offset) = if version == 1 {
            let e = u64::from_be_bytes(data[off..off + 8].try_into().unwrap());
            let f = u64::from_be_bytes(data[off + 8..off + 16].try_into().unwrap());
            off += 16;
            (e, f)
        } else {
            let e = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as u64;
            let f = u32::from_be_bytes(data[off + 4..off + 8].try_into().unwrap()) as u64;
            off += 8;
            (e, f)
        };
        off += 2; // reserved
        let count = u16::from_be_bytes(data[off..off + 2].try_into().unwrap());
        off += 2;
        let mut entries = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let ref_word = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
            assert_eq!(ref_word >> 31, 0, "reference_type must be media");
            let duration = u32::from_be_bytes(data[off + 4..off + 8].try_into().unwrap());
            let sap = u32::from_be_bytes(data[off + 8..off + 12].try_into().unwrap());
            assert_eq!(sap & 0x7000_0000, 0, "SAP_type/delta");
            entries.push((ref_word & 0x7FFF_FFFF, duration, sap >> 31 == 1));
            off += 12;
        }
        assert_eq!(off, start + size, "sidx size must match its entries");
        SidxSummary {
            track_id,
            timescale,
            earliest_presentation_time,
            first_offset,
            entries,
        }
    }

    /// One decoded `tfra` entry: time, moof offset, traf, trun, sample.
    type TfraEntry = (u64, u64, u8, u8, u8);
    /// One track's `tfra` payload: track ID and its entries.
    type TfraTrack = (u32, Vec<TfraEntry>);

    /// Decoded contents of one `mfra` box.
    #[derive(Debug)]
    struct MfraSummary {
        /// Total box size announced by its header.
        size: usize,
        /// Total size stored in `mfro`.
        mfro_size: u32,
        /// Per track: track ID and (time, moof offset, traf, trun, sample).
        tracks: Vec<TfraTrack>,
    }

    fn summarize_mfra(data: &[u8], start: usize) -> MfraSummary {
        let size = u32::from_be_bytes(data[start..start + 4].try_into().unwrap()) as usize;
        assert_eq!(&data[start + 4..start + 8], b"mfra");
        let end = start + size;
        let mut off = start + 8;
        let mut mfro_size = None;
        let mut tracks = Vec::new();
        while off + 8 <= end {
            let box_size = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            let typ = &data[off + 4..off + 8];
            match typ {
                b"tfra" => {
                    assert_eq!(data[off + 8], 1, "tfra version");
                    let flags =
                        u32::from_be_bytes(data[off + 8..off + 12].try_into().unwrap()) & 0xFF_FFFF;
                    assert_eq!(flags, 0, "tfra flags");
                    let track_id = u32::from_be_bytes(data[off + 12..off + 16].try_into().unwrap());
                    let field_length =
                        u32::from_be_bytes(data[off + 16..off + 20].try_into().unwrap());
                    assert_eq!(field_length, 0, "traf/trun/sample numbers are 1 byte");
                    let count = u32::from_be_bytes(data[off + 20..off + 24].try_into().unwrap());
                    let mut e = off + 24;
                    let mut entries = Vec::new();
                    for _ in 0..count {
                        let time = u64::from_be_bytes(data[e..e + 8].try_into().unwrap());
                        let offset = u64::from_be_bytes(data[e + 8..e + 16].try_into().unwrap());
                        entries.push((time, offset, data[e + 16], data[e + 17], data[e + 18]));
                        e += 19;
                    }
                    assert_eq!(e, off + box_size, "tfra size must match its entries");
                    tracks.push((track_id, entries));
                }
                b"mfro" => {
                    assert_eq!(box_size, 16);
                    assert_eq!(
                        u32::from_be_bytes(data[off + 8..off + 12].try_into().unwrap()),
                        0,
                        "mfro version + flags"
                    );
                    mfro_size = Some(u32::from_be_bytes(
                        data[off + 12..off + 16].try_into().unwrap(),
                    ));
                }
                other => panic!("unexpected box in mfra: {other:?}"),
            }
            off += box_size;
        }
        assert_eq!(off, end, "mfra size must match its children");
        MfraSummary {
            size,
            mfro_size: mfro_size.expect("mfra must end with mfro"),
            tracks,
        }
    }

    /// Write `data` to a temp file and read it back with our own demuxer.
    fn demux_bytes(data: &[u8], name: &str) -> (DemuxerHeader, Vec<Packet>) {
        let path = std::env::temp_dir().join(format!("oxmpeg_frag_edge_{name}.mp4"));
        std::fs::write(&path, data).expect("write fragmented mp4");
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            packets.push(pkt);
        }
        std::fs::remove_file(&path).ok();
        (header, packets)
    }

    /// Read `data` back with ffprobe and return (stream_index, pts, dts, size)
    /// per packet, or `None` when ffprobe is not installed. This is the
    /// external check on our fragment tables: FFmpeg's own demuxer must see
    /// the same samples and timestamps we muxed.
    ///
    /// (`ffprobe -show_fragments` does not exist in every ffprobe build, so
    /// the fragment structure itself is checked by `fragmented_structure`;
    /// ffprobe validates the resulting packet stream.)
    fn ffprobe_packets(data: &[u8], name: &str) -> Option<Vec<(usize, i64, i64, usize)>> {
        let path = std::env::temp_dir().join(format!("oxmpeg_frag_edge_probe_{name}.mp4"));
        std::fs::write(&path, data).expect("write fragmented mp4");
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "packet=stream_index,pts,dts,size",
                "-of",
                "compact",
                path.to_str().unwrap(),
            ])
            .output();
        std::fs::remove_file(&path).ok();
        let result = output.ok()?;
        assert!(
            result.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let stdout = String::from_utf8_lossy(&result.stdout);
        let mut packets = Vec::new();
        for line in stdout.lines() {
            let mut stream_index = 0usize;
            let mut pts = 0i64;
            let mut dts = 0i64;
            let mut size = 0usize;
            for field in line.split('|') {
                if let Some(v) = field.strip_prefix("stream_index=") {
                    stream_index = v.parse().unwrap();
                } else if let Some(v) = field.strip_prefix("pts=") {
                    pts = v.parse().unwrap();
                } else if let Some(v) = field.strip_prefix("dts=") {
                    dts = v.parse().unwrap();
                } else if let Some(v) = field.strip_prefix("size=") {
                    size = v.parse().unwrap();
                }
            }
            packets.push((stream_index, pts, dts, size));
        }
        Some(packets)
    }

    /// Child boxes of the box at `start..start+size`: (fourcc, start, size).
    fn child_boxes(data: &[u8], start: usize, size: usize) -> Vec<([u8; 4], usize, usize)> {
        let mut out = Vec::new();
        let mut offset = start + 8;
        let end = start + size;
        while offset + 8 <= end {
            let size32 = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
            let typ: [u8; 4] = data[offset + 4..offset + 8].try_into().unwrap();
            let (box_size, header) = match size32 {
                0 => (end - offset, 8),
                1 => {
                    if offset + 16 > end {
                        break;
                    }
                    (
                        u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap())
                            as usize,
                        16,
                    )
                }
                n => (n as usize, 8),
            };
            if box_size < header || offset + box_size > end {
                break;
            }
            out.push((typ, offset, box_size));
            offset += box_size;
        }
        out
    }

    /// Decoded fields of one `traf`, with tfhd defaults resolved into the
    /// per-sample tables the way a demuxer would.
    #[derive(Debug, Default)]
    struct TrafSummary {
        track_id: u32,
        tfhd_flags: u32,
        base_data_offset: Option<u64>,
        default_duration: u32,
        default_size: u32,
        default_flags: u32,
        tfdt: Option<u64>,
        data_offset: Option<i32>,
        first_sample_flags: Option<u32>,
        trun_version: Option<u8>,
        sample_sizes: Vec<u32>,
        sample_durations: Vec<u32>,
        sample_flags: Vec<u32>,
        cts: Vec<i32>,
    }

    fn summarize_traf(data: &[u8], start: usize, size: usize) -> TrafSummary {
        let mut t = TrafSummary::default();
        for (typ, cstart, _csize) in child_boxes(data, start, size) {
            let body = cstart + 8;
            match &typ {
                b"tfhd" => {
                    let flags =
                        u32::from_be_bytes(data[body..body + 4].try_into().unwrap()) & 0x00FF_FFFF;
                    t.tfhd_flags = flags;
                    t.track_id = u32::from_be_bytes(data[body + 4..body + 8].try_into().unwrap());
                    let mut off = body + 8;
                    if flags & 0x000001 != 0 {
                        // base_data_offset
                        t.base_data_offset =
                            Some(u64::from_be_bytes(data[off..off + 8].try_into().unwrap()));
                        off += 8;
                    }
                    if flags & 0x000008 != 0 {
                        t.default_duration =
                            u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                        off += 4;
                    }
                    if flags & 0x000010 != 0 {
                        t.default_size = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                        off += 4;
                    }
                    if flags & 0x000020 != 0 {
                        t.default_flags =
                            u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                    }
                }
                b"tfdt" => {
                    let version = data[body];
                    t.tfdt = Some(if version == 1 {
                        u64::from_be_bytes(data[body + 4..body + 12].try_into().unwrap())
                    } else {
                        u32::from_be_bytes(data[body + 4..body + 8].try_into().unwrap()) as u64
                    });
                }
                b"trun" => {
                    let flags =
                        u32::from_be_bytes(data[body..body + 4].try_into().unwrap()) & 0x00FF_FFFF;
                    t.trun_version = Some(data[body]);
                    let count = u32::from_be_bytes(data[body + 4..body + 8].try_into().unwrap());
                    let mut off = body + 8;
                    if flags & 0x000001 != 0 {
                        t.data_offset =
                            Some(i32::from_be_bytes(data[off..off + 4].try_into().unwrap()));
                        off += 4;
                    }
                    if flags & 0x000004 != 0 {
                        t.first_sample_flags =
                            Some(u32::from_be_bytes(data[off..off + 4].try_into().unwrap()));
                        off += 4;
                    }
                    for i in 0..count {
                        let duration = if flags & 0x000100 != 0 {
                            let v = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                            off += 4;
                            v
                        } else {
                            t.default_duration
                        };
                        let sample_size = if flags & 0x000200 != 0 {
                            let v = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                            off += 4;
                            v
                        } else {
                            t.default_size
                        };
                        let sample_flags = if flags & 0x000400 != 0 {
                            let v = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                            off += 4;
                            v
                        } else if i == 0 {
                            t.first_sample_flags.unwrap_or(t.default_flags)
                        } else {
                            t.default_flags
                        };
                        let cts = if flags & 0x000800 != 0 {
                            let v = i32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                            off += 4;
                            v
                        } else {
                            0
                        };
                        t.sample_sizes.push(sample_size);
                        t.sample_durations.push(duration);
                        t.sample_flags.push(sample_flags);
                        t.cts.push(cts);
                    }
                }
                _ => {}
            }
        }
        t
    }

    /// Structural view of one `moof`+`mdat` pair.
    #[derive(Debug)]
    struct FragSummary {
        moof_start: usize,
        moof_size: usize,
        sequence: u32,
        mdat_size: usize,
        trafs: Vec<TrafSummary>,
    }

    /// Walk the file and summarize every fragment, asserting the moof/mdat
    /// pairing on the way.
    fn fragmented_structure(data: &[u8]) -> Vec<FragSummary> {
        let boxes = parse_top_level_boxes(data);
        let mut out = Vec::new();
        let mut i = 0;
        while i < boxes.len() {
            let (name, start, size) = &boxes[i];
            if name != "moof" {
                i += 1;
                continue;
            }
            assert!(
                i + 1 < boxes.len() && boxes[i + 1].0 == "mdat",
                "moof must be immediately followed by mdat"
            );
            let mut frag = FragSummary {
                moof_start: *start,
                moof_size: *size,
                sequence: 0,
                mdat_size: boxes[i + 1].2,
                trafs: Vec::new(),
            };
            for (typ, cstart, csize) in child_boxes(data, *start, *size) {
                match &typ {
                    b"mfhd" => {
                        frag.sequence =
                            u32::from_be_bytes(data[cstart + 12..cstart + 16].try_into().unwrap());
                    }
                    b"traf" => frag.trafs.push(summarize_traf(data, cstart, csize)),
                    _ => {}
                }
            }
            out.push(frag);
            i += 2;
        }
        out
    }

    /// Audio-only fragmented output with `frag_every_frame`: one moof+mdat per
    /// packet, mfhd sequence numbers 1..=N, each mdat exactly one payload.
    #[test]
    fn test_fragmented_audio_only_every_frame() {
        let stream = Stream::new(0, test_aac_params());
        let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0x10 + i as u8; 90 + i * 13]).collect();
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ts = i as i64 * 1024;
                test_packet(0, ts, ts, 1024, true, p)
            })
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_every_frame: true,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), payloads.len());
        for (i, frag) in frags.iter().enumerate() {
            assert_eq!(
                frag.sequence,
                i as u32 + 1,
                "mfhd sequence starts at 1 and increments (ISO 14496-12 8.8.5.1)"
            );
            assert_eq!(frag.trafs.len(), 1);
            let traf = &frag.trafs[0];
            assert_eq!(traf.track_id, 1);
            assert_eq!(traf.sample_sizes, vec![payloads[i].len() as u32]);
            assert_eq!(traf.sample_durations, vec![1024]);
            assert_eq!(traf.tfdt, Some(i as u64 * 1024));
            assert_eq!(frag.mdat_size, 8 + payloads[i].len());
        }

        // Our demuxer reads every sample back with its timestamps.
        let (header, out) = demux_bytes(&data, "audio_every_frame");
        assert_eq!(header.streams.len(), 1);
        assert_eq!(out.len(), payloads.len());
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.dts, i as i64 * 1024);
            assert_eq!(pkt.pts, i as i64 * 1024);
            assert_eq!(pkt.data.data(), payloads[i].as_slice());
        }

        // FFmpeg's demuxer must see the same packet stream.
        if let Some(probed) = ffprobe_packets(&data, "audio_every_frame") {
            assert_eq!(probed.len(), payloads.len());
            for (i, (stream_index, pts, dts, size)) in probed.iter().enumerate() {
                assert_eq!(*stream_index, 0);
                assert_eq!(*dts, i as i64 * 1024);
                assert_eq!(*pts, i as i64 * 1024);
                assert_eq!(*size, payloads[i].len());
            }
        }
    }

    /// tfhd defaults are written only when the trun does not carry the value
    /// for every sample: a per-sample table shadows its default, while
    /// first_sample_flags still leaves the default for the remaining samples.
    #[test]
    fn test_fragment_tfhd_defaults_elided_when_trun_covers_them() {
        let stream = Stream::new(0, test_h264_params());
        let payloads = [vec![0x40; 40], vec![0x41; 41], vec![0x42; 42]];
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, i as i64, i as i64, 1, i == 0, p))
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        let traf = &frags[0].trafs[0];
        // Constant durations keep the duration default...
        assert_eq!(traf.tfhd_flags & 0x000008, 0x000008);
        // ...varying sizes are fully covered by the trun size table...
        assert_eq!(traf.tfhd_flags & 0x000010, 0);
        // ...and a differing first sample still falls back to the flags
        // default after its first_sample_flags entry.
        assert_eq!(traf.tfhd_flags & 0x000020, 0x000020);
        assert_eq!(traf.first_sample_flags, Some(0x0200_0000));
        assert_eq!(traf.sample_sizes, vec![40, 41, 42]);

        // The values a demuxer reconstructs are unchanged.
        let (_, out) = demux_bytes(&data, "defaults_elided");
        assert_eq!(out.len(), payloads.len());
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.data.data(), payloads[i].as_slice());
            assert_eq!(pkt.flags.contains(PacketFlags::KEY), i == 0);
        }
    }

    /// A fragment holding one video sample uses that sample's flags as the
    /// tfhd default instead of writing a first_sample_flags entry that only
    /// restates it.
    #[test]
    fn test_single_sample_fragment_uses_its_flags_as_default() {
        let stream = Stream::new(0, test_h264_params());
        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_every_frame: true,
                ..Default::default()
            },
            &[test_packet(0, 0, 0, 1, true, &[0x50; 32])],
        );

        let frags = fragmented_structure(&data);
        let traf = &frags[0].trafs[0];
        assert_eq!(traf.default_flags, 0x0200_0000);
        assert_eq!(traf.first_sample_flags, None);
        assert_eq!(traf.sample_flags, vec![0x0200_0000]);
    }

    /// Audio-only `frag_size`: a fragment may be exactly `frag_size` bytes but
    /// never more, so the cut happens only when the next packet would push it
    /// over (FFmpeg's strict comparison). 7 x 100 bytes with a limit of 300
    /// groups as [3, 3, 1].
    #[test]
    fn test_fragmented_audio_only_frag_size() {
        let stream = Stream::new(0, test_aac_params());
        let payloads: Vec<Vec<u8>> = (0..7).map(|_| vec![0x55; 100]).collect();
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ts = i as i64 * 1024;
                test_packet(0, ts, ts, 1024, true, p)
            })
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_size: 300,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        let counts: Vec<usize> = frags
            .iter()
            .map(|f| f.trafs[0].sample_sizes.len())
            .collect();
        assert_eq!(
            counts,
            vec![3, 3, 1],
            "fragments may reach frag_size exactly"
        );
        let mdat_sizes: Vec<usize> = frags.iter().map(|f| f.mdat_size).collect();
        assert_eq!(mdat_sizes, vec![308, 308, 108]);
        let sequences: Vec<u32> = frags.iter().map(|f| f.sequence).collect();
        assert_eq!(sequences, vec![1, 2, 3]);
        let tfdts: Vec<Option<u64>> = frags.iter().map(|f| f.trafs[0].tfdt).collect();
        assert_eq!(tfdts, vec![Some(0), Some(3072), Some(6144)]);

        // Roundtrip: all samples, in order, with their timestamps.
        let (_, out) = demux_bytes(&data, "audio_frag_size");
        assert_eq!(out.len(), payloads.len());
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.dts, i as i64 * 1024);
            assert_eq!(pkt.pts, i as i64 * 1024);
            assert_eq!(pkt.data.data(), payloads[i].as_slice());
        }
    }

    /// A single sample larger than `frag_size` is never dropped: it becomes its
    /// own oversized fragment and the next packet starts a new one.
    #[test]
    fn test_fragmented_frag_size_oversized_sample() {
        let stream = Stream::new(0, test_aac_params());
        let payloads = [vec![0xAA; 500], vec![0xBB; 50]];
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ts = i as i64 * 1024;
                test_packet(0, ts, ts, 1024, true, p)
            })
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_size: 100,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        let counts: Vec<usize> = frags
            .iter()
            .map(|f| f.trafs[0].sample_sizes.len())
            .collect();
        assert_eq!(counts, vec![1, 1]);
        let mdat_sizes: Vec<usize> = frags.iter().map(|f| f.mdat_size).collect();
        assert_eq!(mdat_sizes, vec![508, 58]);

        let (_, out) = demux_bytes(&data, "audio_oversized");
        assert_eq!(out.len(), 2);
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.data.data(), payloads[i].as_slice());
        }
    }

    /// Several video fragments: sequence numbers increment, each mdat holds
    /// exactly its fragment payload, and each trun data offset points at the
    /// mdat payload (base_data_offset is the moof start).
    #[test]
    fn test_fragmented_video_multi_fragment_sequence() {
        let stream = Stream::new(0, test_h264_params());
        let payloads: Vec<Vec<u8>> = (0..8).map(|i| vec![0x30 + i as u8; 60 + i * 9]).collect();
        let keys = [0usize, 3, 6];
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, i as i64, i as i64, 1, keys.contains(&i), p))
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 3);
        let expected_counts = [3usize, 3, 2];
        let mut consumed = 0;
        for (i, frag) in frags.iter().enumerate() {
            assert_eq!(frag.sequence, i as u32 + 1);
            assert_eq!(frag.trafs.len(), 1);
            let traf = &frag.trafs[0];
            assert_eq!(traf.track_id, 1);
            let expected_sizes: Vec<u32> = payloads[consumed..consumed + expected_counts[i]]
                .iter()
                .map(|p| p.len() as u32)
                .collect();
            assert_eq!(traf.sample_sizes, expected_sizes);
            let payload: usize = expected_sizes.iter().map(|&s| s as usize).sum();
            assert_eq!(frag.mdat_size, 8 + payload);
            // The trun offset is relative to the tfhd base, which is the moof
            // start, and points just past the moof at the mdat payload.
            assert_eq!(traf.base_data_offset, Some(frag.moof_start as u64));
            assert_eq!(traf.data_offset, Some((frag.moof_size + 8) as i32));
            // Every fragment starts on a sync sample.
            assert_eq!(traf.sample_flags[0], 0x0200_0000, "fragment must start key");
            consumed += expected_counts[i];
        }
        assert_eq!(consumed, payloads.len());

        // Our demuxer: all samples, same order, same PTS/DTS and payloads.
        let (header, out) = demux_bytes(&data, "video_multi");
        assert_eq!(header.streams.len(), 1);
        assert!(header.duration > 0);
        assert_eq!(out.len(), payloads.len());
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.dts, i as i64);
            assert_eq!(pkt.pts, i as i64);
            assert_eq!(pkt.data.data(), payloads[i].as_slice());
            assert_eq!(pkt.flags.contains(PacketFlags::KEY), keys.contains(&i));
        }

        // FFmpeg's demuxer sees the same sample stream.
        if let Some(probed) = ffprobe_packets(&data, "video_multi") {
            assert_eq!(probed.len(), payloads.len());
            for (i, (_, pts, dts, size)) in probed.iter().enumerate() {
                assert_eq!(*dts, i as i64);
                assert_eq!(*pts, i as i64);
                assert_eq!(*size, payloads[i].len());
            }
        }
    }

    /// Cuts happen at video keyframes only: a keyframe in the middle of a GOP
    /// starts a fragment, and non-key packets never do, no matter their size.
    #[test]
    fn test_fragmented_keyframe_vs_mid_gop_boundary() {
        let stream = Stream::new(0, test_h264_params());
        // Keyframes at 0, 2 and 5: the cuts are at packets 2 and 5, not at a
        // fixed interval.
        let keys = [0usize, 2, 5];
        let payloads: Vec<Vec<u8>> = (0..7)
            .map(|i| {
                // Non-key packets are larger than key ones, to prove size does
                // not trigger a cut without frag_size.
                let len = if keys.contains(&i) { 40 } else { 400 + i };
                vec![0x60 + i as u8; len]
            })
            .collect();
        let packets: Vec<Packet> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| test_packet(0, i as i64, i as i64, 1, keys.contains(&i), p))
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        let counts: Vec<usize> = frags
            .iter()
            .map(|f| f.trafs[0].sample_sizes.len())
            .collect();
        assert_eq!(counts, vec![2, 3, 2]);
        for frag in &frags {
            assert_eq!(
                frag.trafs[0].sample_flags[0], 0x0200_0000,
                "every fragment starts with a sync sample"
            );
        }

        // The demuxer agrees on which samples are keyframes.
        let (_, out) = demux_bytes(&data, "video_keyframe_boundary");
        assert_eq!(out.len(), payloads.len());
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.flags.contains(PacketFlags::KEY), keys.contains(&i));
        }
    }

    /// PTS != DTS (B-frames): composition offsets land in the trun (version 1
    /// for negative ones) and the demuxer restores them. Repeated for
    /// `default_base_moof`, where tfhd carries no absolute base offset.
    #[test]
    fn test_fragmented_cts_and_default_base_moof_roundtrip() {
        let cts = [0i32, 2, -1, 1, 0, -2, 3, -1];
        let keys = [0usize, 4];
        // DTS is the running sum of the durations (the trun stores durations,
        // not explicit DTS), so the demuxed timeline must reproduce it.
        let durations: Vec<i64> = (0..cts.len()).map(|i| (i % 2) as i64 + 1).collect();
        let mut dts = Vec::new();
        let mut ts = 0i64;
        for &duration in &durations {
            dts.push(ts);
            ts += duration;
        }
        for default_base_moof in [false, true] {
            let stream = Stream::new(0, test_h264_params());
            let payloads: Vec<Vec<u8>> = (0..cts.len())
                .map(|i| vec![0x70 + i as u8; 50 + i * 5])
                .collect();
            let packets: Vec<Packet> = payloads
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    test_packet(
                        0,
                        dts[i],
                        dts[i] + cts[i] as i64,
                        durations[i],
                        keys.contains(&i),
                        p,
                    )
                })
                .collect();

            let data = mux_fragmented(
                &[stream],
                FragmentOptions {
                    frag_keyframe: true,
                    default_base_moof,
                    ..Default::default()
                },
                &packets,
            );

            let frags = fragmented_structure(&data);
            assert_eq!(frags.len(), 2);
            for (i, frag) in frags.iter().enumerate() {
                let traf = &frag.trafs[0];
                assert_eq!(traf.data_offset, Some((frag.moof_size + 8) as i32));
                if default_base_moof {
                    assert_eq!(traf.base_data_offset, None, "default-base-is-moof");
                } else {
                    assert_eq!(traf.base_data_offset, Some(frag.moof_start as u64));
                }
                if i == 0 {
                    assert_eq!(traf.tfdt, Some(0));
                }
            }
            // Negative composition offsets require trun version 1 and are
            // stored as two's complement.
            let traf = &frags[0].trafs[0];
            assert_eq!(traf.trun_version, Some(1));
            assert_eq!(traf.cts, cts[..4].to_vec());
            assert_eq!(traf.sample_durations, vec![1, 2, 1, 2]);

            // Roundtrip: DTS and PTS both survive.
            let (_, out) = demux_bytes(
                &data,
                if default_base_moof {
                    "video_cts_base_moof"
                } else {
                    "video_cts"
                },
            );
            assert_eq!(out.len(), cts.len());
            for (i, pkt) in out.iter().enumerate() {
                assert_eq!(pkt.dts, dts[i]);
                assert_eq!(pkt.pts, dts[i] + cts[i] as i64);
                assert_eq!(pkt.data.data(), payloads[i].as_slice());
            }
        }
    }

    /// Two tracks in one fragment: every moof carries one traf per track, the
    /// second trun data offset starts after the first track's payload, and the
    /// shared mdat holds all samples of the fragment.
    #[test]
    fn test_fragmented_audio_video_shared_fragments() {
        let video = Stream::new(0, test_h264_params());
        let audio = Stream::new(1, test_aac_params());

        let v_payloads: Vec<Vec<u8>> = (0..3).map(|i| vec![0x80 + i as u8; 70 + i * 11]).collect();
        let a_payloads: Vec<Vec<u8>> = (0..6).map(|i| vec![0x90 + i as u8; 30 + i * 3]).collect();

        // v0(key) a0 a1 v1 a2 a3 v4(key) a4 a5: the keyframe at v4 cuts a
        // fragment holding v0,v1,a0..a3.
        let packets = vec![
            test_packet(0, 0, 0, 1, true, &v_payloads[0]),
            test_packet(1, 0, 0, 1024, true, &a_payloads[0]),
            test_packet(1, 1024, 1024, 1024, true, &a_payloads[1]),
            test_packet(0, 1, 1, 1, false, &v_payloads[1]),
            test_packet(1, 2048, 2048, 1024, true, &a_payloads[2]),
            test_packet(1, 3072, 3072, 1024, true, &a_payloads[3]),
            test_packet(0, 2, 2, 1, true, &v_payloads[2]),
            test_packet(1, 4096, 4096, 1024, true, &a_payloads[4]),
            test_packet(1, 5120, 5120, 1024, true, &a_payloads[5]),
        ];

        let data = mux_fragmented(
            &[video, audio],
            FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            },
            &packets,
        );

        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 2);
        // Fragment 1: 2 video + 4 audio samples; fragment 2: 1 + 2.
        let expected = [(2usize, 4usize), (1, 2)];
        for (i, frag) in frags.iter().enumerate() {
            assert_eq!(frag.sequence, i as u32 + 1);
            assert_eq!(frag.trafs.len(), 2);
            assert_eq!(frag.trafs[0].track_id, 1);
            assert_eq!(frag.trafs[1].track_id, 2);
            assert_eq!(frag.trafs[0].sample_sizes.len(), expected[i].0);
            assert_eq!(frag.trafs[1].sample_sizes.len(), expected[i].1);
            let video_bytes: usize = frag.trafs[0].sample_sizes.iter().map(|&s| s as usize).sum();
            let audio_bytes: usize = frag.trafs[1].sample_sizes.iter().map(|&s| s as usize).sum();
            assert_eq!(frag.mdat_size, 8 + video_bytes + audio_bytes);
            // Track payloads are laid out in track order in the shared mdat.
            assert_eq!(frag.trafs[0].data_offset, Some((frag.moof_size + 8) as i32));
            assert_eq!(
                frag.trafs[1].data_offset,
                Some((frag.moof_size + 8 + video_bytes) as i32)
            );
        }

        // Roundtrip per stream: every sample in order with its timestamps.
        let (header, out) = demux_bytes(&data, "av_shared");
        assert_eq!(header.streams.len(), 2);
        let mut video_out = Vec::new();
        let mut audio_out = Vec::new();
        for pkt in &out {
            match pkt.stream_index {
                0 => video_out.push(pkt),
                1 => audio_out.push(pkt),
                _ => panic!("unexpected stream {}", pkt.stream_index),
            }
        }
        assert_eq!(video_out.len(), v_payloads.len());
        for (i, pkt) in video_out.iter().enumerate() {
            assert_eq!(pkt.dts, [0, 1, 2][i]);
            assert_eq!(pkt.data.data(), v_payloads[i].as_slice());
        }
        assert_eq!(audio_out.len(), a_payloads.len());
        for (i, pkt) in audio_out.iter().enumerate() {
            assert_eq!(pkt.dts, i as i64 * 1024);
            assert_eq!(pkt.data.data(), a_payloads[i].as_slice());
        }
    }

    /// Decode every `elst` of the initial moov, in trak order:
    /// `(version, [(segment duration, media time)])` per edited track.
    fn moov_elst_entries(data: &[u8]) -> Vec<(u8, Vec<(u64, i64)>)> {
        let mut out = Vec::new();
        let boxes = parse_top_level_boxes(data);
        let Some((_, moov_start, moov_size)) = boxes.iter().find(|(name, _, _)| name == "moov")
        else {
            return out;
        };
        for (trak, trak_start, trak_size) in child_boxes(data, *moov_start, *moov_size) {
            if &trak != b"trak" {
                continue;
            }
            for (edts, edts_start, edts_size) in child_boxes(data, trak_start, trak_size) {
                if &edts != b"edts" {
                    continue;
                }
                for (elst, elst_start, _) in child_boxes(data, edts_start, edts_size) {
                    if &elst != b"elst" {
                        continue;
                    }
                    let p = elst_start + 8;
                    let version = data[p];
                    let count = u32::from_be_bytes(data[p + 4..p + 8].try_into().unwrap());
                    let mut q = p + 8;
                    let mut entries = Vec::new();
                    for _ in 0..count {
                        let entry = if version == 1 {
                            let duration = u64::from_be_bytes(data[q..q + 8].try_into().unwrap());
                            let media_time =
                                i64::from_be_bytes(data[q + 8..q + 16].try_into().unwrap());
                            q += 16;
                            (duration, media_time)
                        } else {
                            let duration =
                                u32::from_be_bytes(data[q..q + 4].try_into().unwrap()) as u64;
                            let media_time =
                                i32::from_be_bytes(data[q + 4..q + 8].try_into().unwrap()) as i64;
                            q += 8;
                            (duration, media_time)
                        };
                        q += 4; // media rate
                        entries.push(entry);
                    }
                    out.push((version, entries));
                }
            }
        }
        out
    }

    /// Encoder priming on the first packet becomes the initial moov's
    /// open-ended edit, exactly like FFmpeg's `-movflags +delay_moov`, and
    /// both demuxers expose the priming (first pts -1024, AAC skip 1024).
    /// Fragment/sample counts are untouched.
    #[test]
    fn test_fragmented_edit_list_priming() {
        let stream = Stream::new(0, test_aac_params());
        let packets: Vec<Packet> = (0..5)
            .map(|i| {
                let mut pkt = test_packet(0, i * 1024, i * 1024, 1024, true, &[0x20 + i as u8; 80]);
                if i == 0 {
                    pkt.trim_start = 1024; // encoder priming
                }
                pkt
            })
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_every_frame: true,
                ..Default::default()
            },
            &packets,
        );

        // Layout is unchanged: ftyp, moov, then one moof+mdat per packet.
        let types: Vec<String> = parse_top_level_boxes(&data)
            .iter()
            .map(|(t, _, _)| t.clone())
            .collect();
        assert_eq!(types[0..3], ["ftyp", "moov", "moof"]);
        assert_eq!(types.len(), 2 + 5 * 2);

        // One edit, open ended, at the priming (track timescale).
        assert_eq!(moov_elst_entries(&data), vec![(0, vec![(0, 1024)])]);

        // Every fragment still carries exactly one sample.
        let frags = fragmented_structure(&data);
        assert_eq!(frags.len(), 5);
        for frag in &frags {
            let samples: usize = frag.trafs.iter().map(|t| t.sample_sizes.len()).sum();
            assert_eq!(samples, 1);
        }

        // Our demuxer resolves the same timeline FFmpeg does.
        let (header, demuxed) = demux_bytes(&data, "frag_elst_priming");
        assert_eq!(header.streams.len(), 1);
        assert_eq!(demuxed.len(), 5);
        assert_eq!((demuxed[0].pts, demuxed[0].dts), (-1024, -1024));
        assert_eq!(demuxed[0].trim_start, 1024);
        assert_eq!(demuxed[1].pts, 0);

        // And FFmpeg's demuxer sees the same first timestamp.
        if let Some(probe) = ffprobe_packets(&data, "frag_elst_priming") {
            assert_eq!(probe.len(), 5);
            assert_eq!((probe[0].1, probe[0].2), (-1024, -1024));
        }
    }

    /// A positive start offset becomes a leading empty edit plus the
    /// open-ended real edit; demuxing puts the delay back on the timestamps.
    #[test]
    fn test_fragmented_edit_list_start_delay() {
        let stream = Stream::new(0, test_aac_params());
        let packets: Vec<Packet> = (0..3)
            .map(|i| {
                let ts = 44_100 + i * 1024;
                test_packet(0, ts, ts, 1024, true, &[0x30 + i as u8; 80])
            })
            .collect();

        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_every_frame: true,
                ..Default::default()
            },
            &packets,
        );

        // 44100 in track timescale is 1000 in the 1000-unit movie timescale:
        // an empty edit of 1000, then the real edit at media time 0.
        assert_eq!(
            moov_elst_entries(&data),
            vec![(0, vec![(1000, -1), (0, 0)])]
        );

        let (_, demuxed) = demux_bytes(&data, "frag_elst_delay");
        assert_eq!(demuxed.len(), 3);
        assert_eq!(demuxed[0].pts, 44_100);

        if let Some(probe) = ffprobe_packets(&data, "frag_elst_delay") {
            assert_eq!(probe.len(), 3);
            assert_eq!(probe[0].1, 44_100);
        }
    }

    /// A fragmented file with no packets still gets its initial moov.
    #[test]
    fn test_fragmented_empty_file_writes_moov() {
        let stream = Stream::new(0, test_aac_params());
        let data = mux_fragmented(
            &[stream],
            FragmentOptions {
                frag_every_frame: true,
                ..Default::default()
            },
            &[],
        );
        let types: Vec<String> = parse_top_level_boxes(&data)
            .iter()
            .map(|(t, _, _)| t.clone())
            .collect();
        assert_eq!(types, ["ftyp", "moov"]);
        assert!(data.windows(4).any(|w| w == b"mvex"));
    }

    /// Non-seekable I/O for testing the seekable guard.
    struct NonSeekableIo(Vec<u8>);

    impl oxmpeg_format::io::IoContext for NonSeekableIo {
        fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
            Ok(0)
        }
        fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, _pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
            Err(Error::Other("not seekable".into()))
        }
        fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    /// Minimal avcC extradata for tests.
    fn test_avcc() -> Vec<u8> {
        vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00,
            0x02, 0x68, 0xCE,
        ]
    }

    #[test]
    fn test_reject_non_seekable() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let mut io = BufferedIo::new(Box::new(NonSeekableIo(Vec::new())));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        assert!(matches!(err, Error::Other(_)));
    }

    #[test]
    fn test_reject_unsupported_codec() {
        let mut params = CodecParameters::new(CodecId::Mp2, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_codec.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::PatchwelcomeNotImplemented);
    }

    #[test]
    fn test_reject_missing_extradata() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // No extradata
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_noextra.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::InvalidArgument);
    }

    #[test]
    fn test_reject_invalid_avcc() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // Annex B start code instead of avcC (version byte != 0x01)
        params.extradata = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42];
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_annexb.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::InvalidData);
    }

    #[test]
    fn test_96khz_audio() {
        let tmp_path = "/tmp/oxmpeg_test_96khz.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 96000;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        // Minimal AAC AudioSpecificConfig (2 bytes)
        params.extradata = vec![0x11, 0x90]; // AAC-LC 96kHz stereo
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        // Write a packet
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // If ffprobe is available, verify it can read the file
        let output = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json", tmp_path])
            .output();
        std::fs::remove_file(tmp_path).ok();

        if let Ok(result) = output {
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }

    #[test]
    fn test_audio_only_m4a() {
        let tmp_path = "/tmp/oxmpeg_test_m4a_brand.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10]; // AAC-LC 44100 stereo
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Verify M4A branding in the raw file
        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        let boxes = parse_top_level_boxes(&data);
        let (_, ftyp_start, ftyp_size) = &boxes[0];
        let ftyp_data = &data[*ftyp_start..*ftyp_start + *ftyp_size];
        assert_eq!(&ftyp_data[8..12], b"M4A "); // major brand
    }

    #[test]
    fn test_large_duration() {
        // Simulate a track with duration > u32::MAX to trigger version-1 boxes
        let track = TrackState {
            stream_index: 0,
            codec_id: CodecId::Aac,
            media_type: MediaType::Audio,
            timescale: 1000, // match movie_timescale so rescale is 1:1
            width: 0,
            height: 0,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_rate: 44100,
            channels: 2,
            bits_per_sample: 16,
            bit_rate: 128000,
            extradata: vec![0x12, 0x10],
            language: None,
            title: None,
            creation_time: 0,
            sample_count: 1,
            sample_sizes: vec![100],
            sample_durations: vec![1024],
            chunk_offsets: vec![100],
            sync_samples: vec![1],
            cts_offsets: vec![0],
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts: u32::MAX as u64 + 1000, // exceeds u32
            edit_trim_start: 0,
            edit_trim_end: 0,
            tx3g_config: None,
            tx3g_fonts: Vec::new(),
            tx3g_default_font_id: 1,
            tx3g_default_flags: 0,
            tx3g_default_fontsize: 0x12,
            tx3g_default_color: 0xFFFF_FFFF,
            tx3g_bg_color: 0,
            ass_styles: Vec::new(),
            subtitle_last_is_end: false,
            frag_samples: Vec::new(),
            frag_infos: Vec::new(),
            start_dts: None,
            chapter_track: false,
            tmcd: None,
            attached_pic: false,
            cover_image: None,
        };

        let moov = atoms::write_moov(&[track], 1000, &[], &Metadata::new(), false, false);

        // Parse moov → mvhd, check it uses version 1
        let inner = parse_top_level_boxes(&moov[8..]); // skip moov header
        // mvhd is first inner box
        let (ref mvhd_type, mvhd_start, mvhd_size) = inner[0];
        assert_eq!(mvhd_type, "mvhd");
        // version is the first byte after the box header (8 bytes)
        let mvhd_data = &moov[8 + mvhd_start..8 + mvhd_start + mvhd_size];
        let version = mvhd_data[8]; // offset 8 = after size(4) + type(4)
        assert_eq!(version, 1, "mvhd should use version 1 for large durations");

        // Also check trak → tkhd uses version 1
        let (ref trak_type, trak_start, trak_size) = inner[1];
        assert_eq!(trak_type, "trak");
        let trak_data = &moov[8 + trak_start + 8..8 + trak_start + trak_size];
        let trak_inner = parse_top_level_boxes(trak_data);
        let (ref tkhd_type, tkhd_start, _) = trak_inner[0];
        assert_eq!(tkhd_type, "tkhd");
        let tkhd_version = trak_data[tkhd_start + 8];
        assert_eq!(
            tkhd_version, 1,
            "tkhd should use version 1 for large durations"
        );
    }

    #[test]
    fn test_faststart_box_order() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_order.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..3 {
            let data = vec![0xABu8; 100 + i * 10];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Verify box order: ftyp, moov, mdat
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "moov", "mdat"]);

        // Verify mdat size: 100 + 110 + 120 = 330 payload + 16 extended header
        let (_, _, mdat_size) = &boxes[2];
        assert_eq!(*mdat_size, 330 + 16);
    }

    #[test]
    fn test_faststart_ffprobe() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_ffprobe.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..5 {
            let data = vec![0u8; 200];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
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

        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                tmp_path,
            ])
            .output();

        std::fs::remove_file(tmp_path).ok();

        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "ffprobe failed: {}", stderr);
            assert!(stdout.contains("\"codec_type\": \"video\""));
            assert!(stdout.contains("\"width\": 320"));
        }
    }

    #[test]
    fn test_faststart_data_integrity() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_integrity.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        // Write packets with known content patterns
        let expected_payloads: Vec<Vec<u8>> = (0..5)
            .map(|i| vec![(i as u8).wrapping_mul(0x37); 100 + i * 50])
            .collect();
        for (i, payload) in expected_payloads.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Find mdat box and extract payload
        let boxes = parse_top_level_boxes(&data);
        let (ref mdat_type, mdat_start, mdat_size) = boxes[2];
        assert_eq!(mdat_type, "mdat");

        // mdat payload starts after extended header (16 bytes)
        let mdat_payload = &data[mdat_start + 16..mdat_start + mdat_size];

        // Verify all packet payloads are intact and contiguous
        let mut offset = 0;
        for payload in &expected_payloads {
            assert_eq!(
                &mdat_payload[offset..offset + payload.len()],
                payload.as_slice(),
                "packet data corrupted after faststart relocation"
            );
            offset += payload.len();
        }
        assert_eq!(offset, mdat_payload.len());
    }

    /// Faststart relocation of an mdat larger than the 8 MiB move chunk:
    /// the backwards copy runs more than once and every byte must survive.
    #[test]
    fn test_faststart_multichunk_mdat_data_integrity() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_multichunk.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        // 5 MiB + 4 MiB: more than one 8 MiB shift chunk in total.
        let payload_sizes = [5 * 1024 * 1024usize, 4 * 1024 * 1024];
        let expected_payloads: Vec<Vec<u8>> = payload_sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| vec![(i as u8).wrapping_mul(0x5D).wrapping_add(1); size])
            .collect();
        for (i, payload) in expected_payloads.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "moov", "mdat"]);

        let (ref mdat_type, mdat_start, mdat_size) = boxes[2];
        assert_eq!(mdat_type, "mdat");
        let mdat_payload = &data[mdat_start + 16..mdat_start + mdat_size];

        let mut offset = 0;
        for payload in &expected_payloads {
            assert_eq!(
                &mdat_payload[offset..offset + payload.len()],
                payload.as_slice(),
                "packet data corrupted after multi-chunk faststart relocation"
            );
            offset += payload.len();
        }
        assert_eq!(offset, mdat_payload.len());
    }

    #[test]
    fn test_default_no_faststart() {
        let tmp_path = "/tmp/oxmpeg_test_default_no_faststart.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        // Default constructor — no faststart
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Verify standard order: ftyp, mdat, moov
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "mdat", "moov"]);
    }

    /// Minimal hvcC record (configurationVersion = 1, Main profile, level 30).
    /// Length satisfies the >= 23-byte hvcC detection threshold.
    fn test_hvcc() -> Vec<u8> {
        let mut v = vec![
            0x01, 0x01, 0x60, 0x00, 0x00, 0x00, // config version, profile
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // constraint flags
            0x1e, // level 30
            0xf0, 0x00, 0xfc, 0xfd, 0xf8, 0xf8, // reserved + chroma/bitdepth
            0x00, 0x00, 0x00, // avgFrameRate + frame rate flags
            0x01, // numOfArrays
        ];
        v.resize(32, 0);
        v
    }

    #[test]
    fn test_hevc_hvc1_roundtrip() {
        let tmp_path = "/tmp/oxmpeg_test_hevc_hvc1.mp4";
        let mut params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_hvcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[i as u8; 64]);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(
            data.windows(4).any(|w| w == b"hvc1"),
            "missing hvc1 sample entry"
        );
        assert!(data.windows(4).any(|w| w == b"hvcC"), "missing hvcC box");

        // Demux with oxmpeg's MP4 demuxer and verify codec/width/height.
        {
            let mut demuxer = crate::demuxer::Mp4Demuxer::new();
            let file_io = FileIo::open(tmp_path).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            let header = demuxer.read_header(&mut io).unwrap();
            assert_eq!(header.streams.len(), 1);
            assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Hevc);
            assert_eq!(header.streams[0].codec_params.width, 320);
            assert_eq!(header.streams[0].codec_params.height, 240);
            let mut count = 0;
            while demuxer.read_packet(&mut io).is_ok() {
                count += 1;
            }
            assert_eq!(count, 3);
        }
        std::fs::remove_file(tmp_path).ok();
    }

    #[test]
    fn test_chunking_and_ctts() {
        let tmp_path = "/tmp/oxmpeg_test_chunk_ctts.mp4";
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // IBBP pattern: dts monotonic, pts jumps around (B-frames => ctts).
        let pts_dts = [(0, 0), (2, 1), (3, 2), (1, 3), (4, 4)];
        for (pts, dts) in pts_dts {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0xABu8; 48]);
            pkt.stream_index = 0;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = 1;
            if pts == 0 || pts == 4 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(data.windows(4).any(|w| w == b"ctts"), "missing ctts box");
        assert!(data.windows(4).any(|w| w == b"stss"), "missing stss box");
        // All five 48-byte samples are contiguous -> one chunk of 5 samples.
        let stsc_pos = data.windows(4).position(|w| w == b"stsc").unwrap();
        // stsc box type at stsc_pos, then version/flags(4), entry_count(4),
        // first_chunk(4), samples_per_chunk(4).
        let samples_per_chunk =
            u32::from_be_bytes(data[stsc_pos + 16..stsc_pos + 20].try_into().unwrap());
        assert_eq!(
            samples_per_chunk, 5,
            "contiguous samples should form one chunk"
        );

        // Roundtrip all packets through the demuxer with correct PTS offsets.
        // The cslg shift (2, from the -2 ctts entry) moves the decode baseline
        // back by 2 and raises the composition offsets by the same amount, so
        // DTS is 2 lower than written while PTS is unchanged (FFmpeg's
        // dts_shift handling of negative ctts).
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        let expected: Vec<(i64, i64)> = pts_dts.iter().map(|&(pts, dts)| (pts, dts - 2)).collect();
        assert_eq!(out, expected);
        std::fs::remove_file(tmp_path).ok();
    }

    /// cslg summarizes the composition offsets of a B-frame track: the shift
    /// is the negated least offset, start/end bound the composition timeline,
    /// and the demuxer uses the shift as a DTS baseline. ffprobe must accept
    /// the file with the extra box.
    #[test]
    fn test_cslg_for_b_frames() {
        let tmp_path = "/tmp/oxmpeg_test_cslg.mp4";
        let stream = Stream::new(0, test_h264_params());
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // Decode order I B B P I with composition reordering.
        let pts_dts = [(0, 0), (2, 1), (3, 2), (1, 3), (4, 4)];
        for (i, &(pts, dts)) in pts_dts.iter().enumerate() {
            let pkt = test_packet(0, dts, pts, 1, i == 0, &[0xAB; 48]);
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let payload = find_box_payload(&data, b"cslg");
        assert_eq!(payload[0], 0, "short tracks use cslg version 0");
        let field = |i: usize| -> i64 {
            i32::from_be_bytes(payload[4 + 4 * i..8 + 4 * i].try_into().unwrap()).into()
        };
        let least = pts_dts.iter().map(|(p, d)| p - d).min().unwrap();
        let greatest = pts_dts.iter().map(|(p, d)| p - d).max().unwrap();
        assert_eq!(
            field(0),
            -least,
            "shift makes composition offsets non-negative"
        );
        assert_eq!(field(1), least, "least decode-to-display delta");
        assert_eq!(field(2), greatest, "greatest decode-to-display delta");
        assert_eq!(field(3), 0, "composition start");
        assert_eq!(field(4), 5, "composition end (last PTS + duration)");

        // Demuxer hint: DTS moves back by the shift, PTS is unchanged.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        let expected: Vec<(i64, i64)> = pts_dts.iter().map(|&(p, d)| (p, d + least)).collect();
        assert_eq!(out, expected);

        // Optional stbl box: ffprobe must simply skip it.
        let output = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json", tmp_path])
            .output();
        // ffprobe not available - skip silently.
        if let Ok(result) = output {
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "ffprobe failed: {stderr}");
        }
        std::fs::remove_file(tmp_path).ok();
    }

    /// ctts version selection, positive side: when every composition offset is
    /// non-negative the box is written as version 0 with uint32 offsets
    /// (mov_write_ctts_tag() without FF_MOV_FLAG_NEGATIVE_CTS_OFFSETS). The
    /// demuxer must recover the original PTS from it.
    #[test]
    fn test_ctts_version0_for_nonnegative_offsets() {
        let tmp_path = "/tmp/oxmpeg_test_ctts_v0.mp4";
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // PTS >= DTS everywhere: composition offsets 0, 1, 1, 1, 1.
        let pts_dts = [(0, 0), (2, 1), (3, 2), (4, 3), (5, 4)];
        for (pts, dts) in pts_dts {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0xABu8; 32]);
            pkt.stream_index = 0;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = 1;
            if pts == 0 || pts == 5 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let payload = find_box_payload(&data, b"ctts");
        assert_eq!(
            payload[0], 0,
            "non-negative offsets must use ctts version 0"
        );
        assert_eq!(&payload[1..4], &[0, 0, 0], "ctts flags");
        // Run-length encoded: one zero offset, then four offsets of one.
        assert_eq!(&payload[4..8], &2u32.to_be_bytes(), "entry count");
        assert_eq!(&payload[8..16], &[0, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(&payload[16..24], &[0, 0, 0, 4, 0, 0, 0, 1]);

        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        assert_eq!(out, pts_dts.to_vec());
        std::fs::remove_file(tmp_path).ok();
    }

    /// ctts version selection, negative side: B frames with PTS < DTS need
    /// version 1 (int32 offsets), the only representation a negative offset
    /// fits. The demuxer must read it back and preserve the reordered PTS.
    #[test]
    fn test_ctts_version1_for_negative_offsets() {
        let tmp_path = "/tmp/oxmpeg_test_ctts_v1.mp4";
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // IBBP pattern: composition offsets 0, 1, 1, -2, 0.
        let pts_dts = [(0, 0), (2, 1), (3, 2), (1, 3), (4, 4)];
        for (pts, dts) in pts_dts {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0xABu8; 32]);
            pkt.stream_index = 0;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = 1;
            if pts == 0 || pts == 4 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let payload = find_box_payload(&data, b"ctts");
        assert_eq!(payload[0], 1, "negative offsets must use ctts version 1");
        assert_eq!(&payload[4..8], &4u32.to_be_bytes(), "entry count");
        assert_eq!(&payload[8..16], &[0, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(&payload[16..24], &[0, 0, 0, 2, 0, 0, 0, 1]);
        // -2 as a two's complement int32.
        assert_eq!(&payload[24..32], &[0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFE]);
        assert_eq!(&payload[32..40], &[0, 0, 0, 1, 0, 0, 0, 0]);

        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        // The cslg-driven dts_shift moves the decode baseline back by the
        // composition-to-decode shift (2, from the -2 ctts entry), exactly
        // like FFmpeg's dts_shift for negative ctts; PTS is preserved.
        let shifted: Vec<(i64, i64)> = pts_dts.iter().map(|&(pts, dts)| (pts, dts - 2)).collect();
        assert_eq!(out, shifted);
        std::fs::remove_file(tmp_path).ok();
    }

    /// Locate a box by 4CC anywhere in `data`, returning its payload
    /// (after the 8-byte header). Panics when absent.
    fn find_box_payload<'a>(data: &'a [u8], box_type: &[u8; 4]) -> &'a [u8] {
        let pos = data
            .windows(4)
            .position(|w| w == box_type)
            .unwrap_or_else(|| panic!("missing {} box", String::from_utf8_lossy(box_type)));
        let size = u32::from_be_bytes(data[pos - 4..pos].try_into().unwrap()) as usize;
        &data[pos + 4..pos - 4 + size]
    }

    /// stss lists exactly the sync samples, 1-indexed in decode order, and is
    /// omitted when every sample is a sync sample: mov_write_stss_tag() is
    /// only called when `has_keyframes < entry`, because an absent stss means
    /// all samples are sync (ISO/IEC 14496-12 8.6.6).
    #[test]
    fn test_stss_sync_samples_and_omission() {
        // Mux `count` packets in decode order (I B B P I ...) with the given
        // 0-based keyframe positions and return the MP4 bytes.
        let mux = |path: &str, keys: &[usize], count: usize| -> Vec<u8> {
            let stream = Stream::new(0, test_h264_params());
            let mut muxer = Mp4Muxer::new();
            let file_io = FileIo::create(path).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            muxer.write_header(&mut io, &[stream]).unwrap();
            // Composition order 0 2 3 1 4 proves B-frame reordering without
            // changing which samples are keyframes.
            let pts_order = [0i64, 2, 3, 1, 4];
            for i in 0..count {
                let mut pkt = Packet::new();
                pkt.data = Buffer::from_slice(&[0xABu8; 16]);
                pkt.stream_index = 0;
                pkt.pts = pts_order.get(i).copied().unwrap_or(i as i64);
                pkt.dts = i as i64;
                pkt.duration = 1;
                if keys.contains(&i) {
                    pkt.flags = PacketFlags::KEY;
                }
                muxer.write_packet(&mut io, &pkt).unwrap();
            }
            muxer.write_trailer(&mut io).unwrap();
            drop(io);
            let data = std::fs::read(path).unwrap();
            std::fs::remove_file(path).ok();
            data
        };

        let entries = |data: &[u8]| -> Vec<u32> {
            let payload = find_box_payload(data, b"stss");
            assert_eq!(&payload[..4], &[0, 0, 0, 0], "stss version 0, flags 0");
            let count = u32::from_be_bytes(payload[4..8].try_into().unwrap()) as usize;
            let entries: Vec<u32> = payload[8..]
                .chunks_exact(4)
                .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(count, entries.len(), "stss entry_count");
            entries
        };

        // B-frame stream with keyframes at decode positions 1 and 5.
        let with_b = mux("/tmp/oxmpeg_test_stss_b.mp4", &[0, 4], 5);
        assert_eq!(entries(&with_b), vec![1, 5]);

        // All-key stream: no stss at all.
        let all_key = mux("/tmp/oxmpeg_test_stss_allkey.mp4", &[0, 1, 2, 3, 4], 5);
        assert!(
            !all_key.windows(4).any(|w| w == b"stss"),
            "all-key track must omit stss"
        );

        // Our demuxer turns stss back into packet KEY flags, and treats an
        // absent stss as "every sample is sync".
        let (_, b_packets) = demux_bytes(&with_b, "stss_b");
        assert_eq!(
            b_packets
                .iter()
                .map(|p| p.flags.contains(PacketFlags::KEY))
                .collect::<Vec<_>>(),
            vec![true, false, false, false, true]
        );
        let (_, all_packets) = demux_bytes(&all_key, "stss_allkey");
        assert!(
            all_packets
                .iter()
                .all(|p| p.flags.contains(PacketFlags::KEY))
        );

        // FFmpeg's demuxer reads the same stss: packet K flags match. (Frame
        // key_frame flags come from the decoder and need a decodable stream;
        // the packet flags are the direct stss mapping.) `noparse` disables the
        // H.264 parser so the flags come from stss alone and not from the
        // synthetic payloads.
        for (data, expected, name) in [
            (
                &with_b,
                vec![true, false, false, false, true],
                "oxmpeg_test_stss_probe_b.mp4",
            ),
            (
                &all_key,
                vec![true, true, true, true, true],
                "oxmpeg_test_stss_probe_allkey.mp4",
            ),
        ] {
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, data).unwrap();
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
                    path.to_str().unwrap(),
                ])
                .output();
            std::fs::remove_file(&path).ok();
            let Ok(result) = output else { continue }; // ffprobe not installed
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let flags: Vec<bool> = String::from_utf8_lossy(&result.stdout)
                .lines()
                .map(|line| line.starts_with('K'))
                .collect();
            assert_eq!(flags, expected, "ffprobe packet flags for {name}");
        }
    }

    /// sdtp carries FFmpeg's sample dependency types (mov_write_sdtp_tag):
    /// sync samples are independent, disposable packets (B frames) are
    /// marked as not depended on, and the box is omitted when nothing is
    /// disposable.
    #[test]
    fn test_sdtp_sample_dependencies() {
        let tmp_path = "/tmp/oxmpeg_test_sdtp.mp4";
        let stream = Stream::new(0, test_h264_params());
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        // Decode order I B B P I with composition reordering; the B frames
        // are flagged disposable like an encoder marks non-reference frames.
        let samples: [(i64, i64, bool, bool); 5] = [
            (0, 0, true, false),  // I
            (2, 1, false, true),  // B
            (3, 2, false, true),  // B
            (1, 3, false, false), // P
            (4, 4, true, false),  // I
        ];
        for (pts, dts, key, disposable) in samples {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0xABu8; 32]);
            pkt.stream_index = 0;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = 1;
            if key {
                pkt.flags |= PacketFlags::KEY;
            }
            if disposable {
                pkt.flags |= PacketFlags::DISPOSABLE;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let payload = find_box_payload(&data, b"sdtp");
        assert_eq!(&payload[..4], &[0, 0, 0, 0], "version 0, flags 0");
        // is_leading | depends_on | is_depended_on | redundancy:
        // I: depends_on=NO; B: depends_on=YES + is_depended_on=NO;
        // P: depends_on=YES.
        assert_eq!(&payload[4..], &[0x20, 0x18, 0x18, 0x10, 0x20]);

        // The demuxer turns the B entries back into DISPOSABLE packet flags.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut flags = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            flags.push((
                pkt.flags.contains(PacketFlags::KEY),
                pkt.flags.contains(PacketFlags::DISPOSABLE),
            ));
        }
        assert_eq!(
            flags,
            vec![
                (true, false),
                (false, true),
                (false, true),
                (false, false),
                (true, false)
            ]
        );

        // ffprobe accepts the file with the sdtp box present.
        let output = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json", tmp_path])
            .output();
        if let Ok(result) = output {
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        std::fs::remove_file(tmp_path).ok();
    }

    /// Without a disposable sample FFmpeg writes no sdtp, so the output must
    /// stay byte-identical to the pre-sdtp layout.
    #[test]
    fn test_sdtp_omitted_without_disposable_samples() {
        let mux = |path: &str| {
            let stream = Stream::new(0, test_h264_params());
            let mut muxer = Mp4Muxer::new();
            let file_io = FileIo::create(path).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            muxer.write_header(&mut io, &[stream]).unwrap();
            for i in 0..4 {
                let mut pkt = Packet::new();
                pkt.data = Buffer::from_slice(&[0xCDu8; 24]);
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
            let data = std::fs::read(path).unwrap();
            std::fs::remove_file(path).ok();
            data
        };

        let without_flags = mux("/tmp/oxmpeg_test_sdtp_absent_a.mp4");
        let without_disposable = mux("/tmp/oxmpeg_test_sdtp_absent_b.mp4");
        assert!(!without_flags.windows(4).any(|w| w == b"sdtp"));
        assert_eq!(
            without_flags, without_disposable,
            "no sdtp means no change to the muxed bytes"
        );
    }

    #[test]
    fn test_faststart_with_chapters() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_chapters.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut intro = Chapter::new(0, Rational::new(1, 1000), 0, 500);
        intro.set_title("Intro");
        let mut outro = Chapter::new(1, Rational::new(1, 1000), 500, 1000);
        outro.set_title("Outro");
        muxer.set_chapters(&[intro, outro]).unwrap();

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

        // moov moved in front of mdat and still carries the chapter list.
        let data = std::fs::read(tmp_path).unwrap();
        let top = parse_top_level_boxes(&data);
        let types: Vec<&str> = top.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(types, vec!["ftyp", "moov", "mdat"]);
        assert!(data.windows(4).any(|w| w == b"chpl"));
        // The chapter track is a QuickTime `text` sample entry whose btrt is
        // computed from the samples: 2 * 19 bytes * 8 * 1000 / 1000 = 304.
        assert!(data.windows(8).any(|w| w == b"\x00\x00\x00\x4ftext"));
        assert!(
            data.windows(20)
                .any(|w| w
                    == b"\x00\x00\x00\x14btrt\x00\x00\x00\x00\x00\x00\x01\x30\x00\x00\x01\x30")
        );
        // Samples are len16 + title + encd, the tx3g-style chapter payload.
        assert!(
            data.windows(19)
                .any(|w| w == b"\x00\x05Intro\x00\x00\x00\x0cencd\x00\x00\x01\x00")
        );

        // And the relocated file still demuxes the chapters.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        // The QuickTime chapter track carries start and end; its values win
        // over the Nero chpl list (movie timescale, like FFmpeg).
        assert_eq!(header.chapters.len(), 2);
        assert_eq!(header.chapters[0].time_base, Rational::new(1, 1000));
        assert_eq!(header.chapters[0].start, 0);
        assert_eq!(header.chapters[0].end, 500);
        assert_eq!(header.chapters[1].start, 500);
        assert_eq!(header.chapters[1].end, 1_000);
        assert_eq!(header.chapters[1].title(), Some("Outro"));

        std::fs::remove_file(tmp_path).ok();
    }

    #[test]
    fn test_audio_video_two_tracks() {
        let tmp_path = "/tmp/oxmpeg_test_av_tracks.mp4";
        let mut vparams = CodecParameters::new(CodecId::H264, MediaType::Video);
        vparams.width = 160;
        vparams.height = 120;
        vparams.time_base = Rational::new(1, 25);
        vparams.extradata = test_avcc();
        let mut aparams = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        aparams.sample_rate = 44100;
        aparams.channel_layout.nb_channels = 2;
        aparams.extradata = vec![0x12, 0x10];
        let streams = [Stream::new(0, vparams), Stream::new(1, aparams)];

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &streams).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        let mut apkt = Packet::new();
        apkt.data = Buffer::from_slice(&[0u8; 64]);
        apkt.stream_index = 1;
        apkt.pts = 0;
        apkt.dts = 0;
        apkt.duration = 1024;
        apkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &apkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let trak_count = data.windows(4).filter(|w| *w == b"trak").count();
        assert_eq!(trak_count, 2);
        assert!(data.windows(4).any(|w| w == b"mp4a"));
        assert!(data.windows(4).any(|w| w == b"avc1"));
        std::fs::remove_file(tmp_path).ok();
    }

    /// Locate the first `elst` entry in a muxed file and read the version-0
    /// fields: (segment duration, media time).
    fn find_elst(data: &[u8]) -> Option<(u32, i32)> {
        let pos = data.windows(4).position(|w| w == b"elst")?;
        assert_eq!(data[pos + 4], 0, "expected a version-0 elst");
        let entry_count = u32::from_be_bytes(data[pos + 8..pos + 12].try_into().unwrap());
        assert_eq!(entry_count, 1);
        let duration = u32::from_be_bytes(data[pos + 12..pos + 16].try_into().unwrap());
        let media_time = i32::from_be_bytes(data[pos + 16..pos + 20].try_into().unwrap());
        Some((duration, media_time))
    }

    /// Encoder priming/padding reported on packets must become an edit list
    /// that trims them, and reading the file back must restore the same trims.
    #[test]
    fn test_edit_list_written_for_priming() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_editlist.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 48000;
        params.channel_layout.nb_channels = 1;
        params.extradata = vec![0x11, 0x88]; // AAC-LC 48 kHz mono
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 64]);
            pkt.stream_index = 0;
            pkt.pts = i * 1024;
            pkt.dts = i * 1024;
            pkt.duration = 1024;
            pkt.flags = PacketFlags::KEY;
            if i == 0 {
                pkt.trim_start = 1024; // priming
            }
            if i == 2 {
                pkt.trim_end = 128; // padding
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");

        // 3072 coded samples - 1024 priming - 128 padding = 1920 kept, which
        // is 40 in the 1000-unit movie timescale (rounded up).
        let (duration, media_time) = find_elst(&data).expect("elst written");
        assert_eq!(duration, 40);
        assert_eq!(media_time, 1024);

        // Demuxing maps the edit list back onto the packets.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams[0].duration, 1920);
        let mut trims = Vec::new();
        let mut timeline = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            trims.push((pkt.trim_start, pkt.trim_end));
            timeline.push((pkt.pts, pkt.dts));
        }
        assert_eq!(trims, vec![(1024, 0), (0, 0), (0, 128)]);
        // The priming frame sits before the edit, so its PTS is negative:
        // the first kept sample starts at zero (FFmpeg's demuxer does the
        // same, see the ffprobe cross-check below).
        assert_eq!(timeline, vec![(-1024, -1024), (0, 0), (1024, 1024)]);

        // ffprobe on the same file must report the same timeline for the
        // first packet (pts,dts in media timescale).
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_entries",
                "packet=pts,dts",
                "-of",
                "csv=p=0",
                tmp_path,
            ])
            .output();
        std::fs::remove_file(tmp_path).ok();
        if let Ok(result) = output {
            assert!(result.status.success(), "ffprobe failed");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let first = stdout.lines().next().unwrap_or_default();
            // CSV also appends side data (skip_samples) after pts,dts.
            assert!(
                first.starts_with("-1024,-1024"),
                "ffprobe first packet timeline: {first}"
            );
        }
    }

    /// A B-frame stream whose first DTS is negative gets an edit list that
    /// removes the composition lead, and ffprobe/demux agree on the timeline.
    #[test]
    fn test_edit_list_written_for_negative_dts() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_negdts.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        // Decode order with B-frames: the first DTS is negative, so the
        // first presented PTS is 0. ctts offsets are all positive here.
        let pts_dts = [
            (0i64, -2i64),
            (3, -1),
            (1, 0),
            (2, 1),
            (6, 2),
            (4, 3),
            (5, 4),
        ];
        for (i, (pts, dts)) in pts_dts.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0x11u8; 40]);
            pkt.stream_index = 0;
            pkt.pts = *pts;
            pkt.dts = *dts;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        let (duration, media_time) = find_elst(&data).expect("elst written");
        // 7 samples at 25 Hz = 280 movie units, presentation starts at
        // media time 2 (the negative DTS lead).
        assert_eq!(duration, 280);
        assert_eq!(media_time, 2);

        // Demuxing restores the original (negative) DTS and PTS.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        assert_eq!(out, pts_dts.to_vec());

        // ffprobe must report a non-negative start time and the duration of
        // the edited presentation.
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=start_time,duration",
                "-of",
                "default=noprint_wrappers=1",
                tmp_path,
            ])
            .output();
        std::fs::remove_file(tmp_path).ok();
        if let Ok(result) = output {
            assert!(result.status.success(), "ffprobe failed");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let field = |name: &str| {
                stdout
                    .lines()
                    .find_map(|l| l.strip_prefix(&format!("{name}=")))
                    .unwrap_or_default()
                    .to_string()
            };
            assert_eq!(field("start_time"), "0.000000");
            assert_eq!(field("duration"), "0.280000");
        }
    }

    /// A track without priming/padding gets no edit list.
    #[test]
    fn test_video_only_has_no_edit_list() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_no_editlist.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 100]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            pkt.flags = PacketFlags::KEY;
            // Trims are an audio priming concept; a video track must ignore
            // them rather than grow a spurious edit list.
            pkt.trim_start = 1;
            pkt.trim_end = 1;
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(
            !data.windows(4).any(|w| w == b"edts"),
            "video track must not get an edit list"
        );
        std::fs::remove_file(tmp_path).ok();
    }

    /// Mux one video track with the given packet sizes using `options`.
    fn mux_sized_packets(path: &str, sizes: &[usize], options: Mp4MuxerOptions) {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(options);
        let file_io = FileIo::create(path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for (i, &size) in sizes.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&vec![i as u8; size]);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);
    }

    /// The sample-size box of a muxed file: (box type, field size in bits).
    fn sample_size_box(data: &[u8]) -> Option<(&'static str, u8)> {
        if let Some(pos) = data.windows(4).position(|w| w == b"stz2") {
            // size(4) type(4) version/flags(4) reserved(24) + field_size(8)
            Some(("stz2", data[pos + 11]))
        } else if data.windows(4).any(|w| w == b"stsz") {
            Some(("stsz", 32))
        } else {
            None
        }
    }

    /// The 4/8/16-bit field is picked from the largest sample size, and a
    /// size that needs 32 bits falls back to stsz. Every variant survives a
    /// mux -> demux roundtrip.
    #[test]
    fn test_stz2_field_size_selection() {
        let cases: [(&[usize], u8); 4] = [
            (&[5, 12, 7], 4),
            (&[64, 200, 100], 8),
            (&[300, 4000, 1], 16),
            (&[70000, 1, 2], 32),
        ];
        for (i, (sizes, expected_field)) in cases.iter().enumerate() {
            let path = format!("/tmp/oxmpeg_test_stz2_field_{i}.mp4");
            mux_sized_packets(
                &path,
                sizes,
                Mp4MuxerOptions {
                    compact_sample_sizes: true,
                    ..Default::default()
                },
            );

            let data = std::fs::read(&path).unwrap();
            let (box_type, field_size) = sample_size_box(&data).unwrap();
            if *expected_field == 32 {
                assert_eq!(box_type, "stsz", "case {i}: 32-bit sizes keep stsz");
            } else {
                assert_eq!(box_type, "stz2", "case {i}");
                assert_eq!(field_size, *expected_field, "case {i}: field size");
            }

            let mut demuxer = crate::demuxer::Mp4Demuxer::new();
            let file_io = FileIo::open(&path).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            demuxer.read_header(&mut io).unwrap();
            let mut got = Vec::new();
            while let Ok(pkt) = demuxer.read_packet(&mut io) {
                got.push(pkt.data.size());
            }
            assert_eq!(got.as_slice(), *sizes, "case {i}: demuxed sizes");
            std::fs::remove_file(&path).ok();
        }
    }

    /// Without the option (and with it explicitly off) the sample sizes stay
    /// in stsz, and both outputs are byte-identical.
    #[test]
    fn test_stz2_default_keeps_stsz() {
        let default_path = "/tmp/oxmpeg_test_stz2_default.mp4";
        let explicit_path = "/tmp/oxmpeg_test_stz2_explicit_off.mp4";
        let sizes = [64, 32, 100];
        mux_sized_packets(default_path, &sizes, Mp4MuxerOptions::default());
        mux_sized_packets(
            explicit_path,
            &sizes,
            Mp4MuxerOptions {
                compact_sample_sizes: false,
                ..Default::default()
            },
        );

        let default_data = std::fs::read(default_path).unwrap();
        let explicit_data = std::fs::read(explicit_path).unwrap();
        assert_eq!(default_data, explicit_data, "default output changed");
        assert_eq!(sample_size_box(&default_data), Some(("stsz", 32)));

        std::fs::remove_file(default_path).ok();
        std::fs::remove_file(explicit_path).ok();
    }

    /// ffprobe accepts the stz2 variant.
    #[test]
    fn test_stz2_ffprobe_validates() {
        let path = "/tmp/oxmpeg_test_stz2_ffprobe.mp4";
        mux_sized_packets(
            path,
            &[64, 200, 100],
            Mp4MuxerOptions {
                compact_sample_sizes: true,
                ..Default::default()
            },
        );

        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                path,
            ])
            .output();
        let data = std::fs::read(path).unwrap();
        std::fs::remove_file(path).ok();

        match output {
            Ok(result) => {
                assert!(
                    result.status.success(),
                    "ffprobe failed: {}",
                    String::from_utf8_lossy(&result.stderr)
                );
                let stdout = String::from_utf8_lossy(&result.stdout);
                assert!(stdout.contains("\"codec_type\": \"video\""));
            }
            Err(_) => {
                // ffprobe not available - skip silently
            }
        }
        assert_eq!(sample_size_box(&data), Some(("stz2", 8)));
    }

    /// Parse top-level MP4 boxes from raw data (handles extended size).
    fn parse_top_level_boxes(data: &[u8]) -> Vec<(String, usize, usize)> {
        let mut boxes = Vec::new();
        let mut offset = 0;
        while offset + 8 <= data.len() {
            let size32 = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
            let box_type = String::from_utf8_lossy(&data[offset + 4..offset + 8]).to_string();
            let size = if size32 == 1 {
                // Extended size: 8-byte largesize follows the type field
                if offset + 16 > data.len() {
                    break;
                }
                u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap()) as usize
            } else {
                size32 as usize
            };
            if size < 8 || offset + size > data.len() {
                break;
            }
            boxes.push((box_type, offset, size));
            offset += size;
        }
        boxes
    }

    #[test]
    fn decode_entities_keeps_text_after_last_entity() {
        assert_eq!(decode_entities("a &amp; b"), "a & b");
        assert_eq!(decode_entities("x &lt;y&gt; z"), "x <y> z");
        assert_eq!(decode_entities("&#65;tail"), "Atail");
        assert_eq!(decode_entities("trailing &"), "trailing &");
        assert_eq!(decode_entities("no entities"), "no entities");
    }

    #[test]
    fn strip_webvtt_header_keeps_bare_multiline_text() {
        // Empty header lines are the only Matroska framing we can detect.
        assert_eq!(strip_webvtt_header("\n\nHello"), "Hello");
        assert_eq!(strip_webvtt_header("\nHello"), "Hello");
        // A bare multiline cue must not lose lines.
        assert_eq!(
            strip_webvtt_header("First\nSecond\nThird"),
            "First\nSecond\nThird"
        );
        assert_eq!(
            strip_webvtt_header("\nalign:start\nHello"),
            "align:start\nHello"
        );
        assert_eq!(strip_webvtt_header("Hello"), "Hello");
        // A timing line still drops everything up to and including it.
        assert_eq!(
            strip_webvtt_header("00:00:01.000 --> 00:00:02.000\nHello"),
            "Hello"
        );
    }

    #[test]
    fn test_subtitle_gap_is_bounded() {
        let tmp_path = "/tmp/oxmpeg_test_subtitle_gap.mp4";
        let mut params = CodecParameters::new(CodecId::SubMovText, MediaType::Subtitle);
        params.time_base = Rational::new(1, 1000);
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer
            .write_header(&mut io, &[stream])
            .expect("write_header");

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(b"hi");
        pkt.stream_index = 0;
        pkt.pts = i64::MAX;
        pkt.dts = i64::MAX;
        pkt.duration = 1;
        // The gap would need ~2^31 empty samples; reject it instead of
        // writing them.
        assert!(matches!(
            muxer.write_packet(&mut io, &pkt),
            Err(Error::Other(_))
        ));

        std::fs::remove_file(tmp_path).ok();
    }

    /// The iTunes-style `udta/meta/ilst` output must not change when the
    /// mdta variant is added: the golden digest was produced by the code
    /// before mdta support.
    #[test]
    fn test_itunes_metadata_output_unchanged() {
        use md5::{Digest, Md5};

        let tmp_path = "/tmp/oxmpeg_test_mp4_itunes_metadata.mp4";
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10];
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        for (key, value) in [
            ("title", "T"),
            ("artist", "A"),
            ("album_artist", "AA"),
            ("composer", "C"),
            ("album", "Al"),
            ("date", "2026"),
            ("encoding_tool", "oxmpeg"),
            ("comment", "Cm"),
            ("genre", "G"),
            ("copyright", "(c)"),
            ("grouping", "Gr"),
            ("lyrics", "L"),
            ("description", "D"),
            ("synopsis", "S"),
            ("show", "Sh"),
            ("episode_id", "E1"),
            ("network", "N"),
            ("keywords", "K"),
            ("media_type", "9"),
            ("hd_video", "1"),
            ("gapless_playback", "1"),
            ("compilation", "1"),
            ("episode_sort", "4"),
            ("season_number", "2"),
            ("track", "3/11"),
            ("disc", "1/2"),
        ] {
            muxer.set_metadata(key, value).unwrap();
        }

        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3u8 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[i; 100]);
            pkt.stream_index = 0;
            pkt.pts = i as i64 * 1024;
            pkt.dts = i as i64 * 1024;
            pkt.duration = 1024;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();
        let digest = Md5::digest(&data);
        assert_eq!(format!("{digest:x}"), "7f4175b86d244899ea602c340e6cfa74");
    }

    /// Without metadata the muxed bytes must stay exactly what they were
    /// before metadata support: the golden digest is the pre-change output.
    #[test]
    fn test_no_metadata_output_is_byte_identical() {
        use md5::{Digest, Md5};

        let tmp_path = "/tmp/oxmpeg_test_mp4_no_metadata.mp4";
        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10];
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3u8 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[i; 100]);
            pkt.stream_index = 0;
            pkt.pts = i as i64 * 1024;
            pkt.dts = i as i64 * 1024;
            pkt.duration = 1024;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();
        let digest = Md5::digest(&data);
        assert_eq!(format!("{digest:x}"), "1fce9e67351a5e6ed53dcab2f73bad61");
    }

    fn find_box<'a>(data: &'a [u8], typ: &[u8; 4]) -> Option<&'a [u8]> {
        let mut i = 0usize;
        while i + 8 <= data.len() {
            if &data[i + 4..i + 8] == typ {
                let size = u32::from_be_bytes(data[i..i + 4].try_into().ok()?) as usize;
                if size >= 8 && i + size <= data.len() {
                    return Some(&data[i..i + size]);
                }
                if size == 1 && i + 16 <= data.len() {
                    let largesize =
                        u64::from_be_bytes(data[i + 8..i + 16].try_into().ok()?) as usize;
                    if largesize >= 16 && i + largesize <= data.len() {
                        return Some(&data[i..i + largesize]);
                    }
                }
            }
            i += 1;
        }
        None
    }

    #[test]
    fn test_creation_time_roundtrip_and_box_values() {
        let tmp_path = "/tmp/oxmpeg_test_creation_time_roundtrip.mp4";
        let creation = "2024-01-15T10:30:00Z";
        let expected_unix: i64 = 1_705_314_600;
        let expected_raw = crate::boxes::unix_seconds_to_creation_time(expected_unix).unwrap();

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10];
        params.time_base = Rational::new(1, 44100);
        let mut stream = Stream::new(0, params);
        stream.metadata.set("creation_time", creation);

        let mut muxer = Mp4Muxer::new();
        muxer.set_metadata("creation_time", creation).unwrap();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3i64 {
            let pkt = test_packet(0, i * 1024, i * 1024, 1024, i == 0, &[0xAA; 100]);
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Demux roundtrip: file-level and stream-level creation_time preserved.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(
            header.metadata.get("creation_time"),
            Some("2024-01-15T10:30:00.000000Z")
        );
        assert_eq!(
            header.streams[0].metadata.get("creation_time"),
            Some("2024-01-15T10:30:00.000000Z")
        );

        // Verify muxed bytes: mvhd/tkhd/mdhd carry the expected 1904-epoch value.
        let data = std::fs::read(tmp_path).unwrap();
        std::fs::remove_file(tmp_path).ok();
        let mvhd = find_box(&data, b"mvhd").expect("mvhd");
        let tkhd = find_box(&data, b"tkhd").expect("tkhd");
        let mdhd = find_box(&data, b"mdhd").expect("mdhd");
        // full box: size(4) type(4) ver(1) flags(3) then creation_time
        assert_eq!(mvhd[8], 0, "mvhd version");
        assert_eq!(
            u32::from_be_bytes(mvhd[12..16].try_into().unwrap()) as u64,
            expected_raw
        );
        assert_eq!(tkhd[8], 0, "tkhd version");
        assert_eq!(
            u32::from_be_bytes(tkhd[12..16].try_into().unwrap()) as u64,
            expected_raw
        );
        assert_eq!(mdhd[8], 0, "mdhd version");
        assert_eq!(
            u32::from_be_bytes(mdhd[12..16].try_into().unwrap()) as u64,
            expected_raw
        );
    }
    /// Mux 10 frames of H.264 at 25 fps with the given timecode metadata (if
    /// any) and return the output file bytes.
    fn mux_video_with_timecode(tmp_path: &str, timecode: Option<&str>) -> Vec<u8> {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 64;
        params.height = 64;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let mut stream = Stream::new(0, params);
        if let Some(timecode) = timecode {
            stream.metadata.set("timecode", timecode);
        }

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..10 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 20]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            pkt.flags = PacketFlags::KEY;
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);
        std::fs::read(tmp_path).unwrap()
    }

    /// A `timecode` metadata value becomes a QuickTime tmcd track, ffprobe
    /// reports it, and the demuxer turns it back into the same timecode.
    #[test]
    fn test_timecode_track_roundtrip() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_tmcd.mp4";
        let data = mux_video_with_timecode(tmp_path, Some("01:02:03:04"));

        assert!(
            data.windows(4).any(|w| w == b"tmcd"),
            "tmcd sample entry written"
        );
        assert!(
            data.windows(4).any(|w| w == b"tref"),
            "tmcd track reference written"
        );

        // ffprobe is optional (not installed in CI); check it when present.
        let probe = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_tag_string",
                "-of",
                "csv=p=0",
                tmp_path,
            ])
            .output();
        if let Ok(probe) = probe {
            assert!(
                probe.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let tags = String::from_utf8_lossy(&probe.stdout);
            assert!(
                tags.lines().any(|line| line.trim() == "tmcd"),
                "ffprobe should report the tmcd track, got: {tags}"
            );
        }

        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(
            header.streams[0].metadata.get("timecode"),
            Some("01:02:03:04")
        );

        std::fs::remove_file(tmp_path).ok();
    }

    /// Drop-frame timecodes keep their `;` separator through the roundtrip.
    #[test]
    fn test_timecode_dropframe_roundtrip() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_tmcd_df.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 64;
        params.height = 64;
        params.time_base = Rational::new(1, 30000);
        params.extradata = test_avcc();
        let mut stream = Stream::new(0, params);
        stream.metadata.set("timecode", "01:02:03;04");

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // 60 samples of 1001 ticks: exactly 30000/1001 fps.
        for i in 0..60 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 20]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1001;
            pkt.flags = PacketFlags::KEY;
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(
            header.streams[0].metadata.get("timecode"),
            Some("01:02:03;04")
        );

        std::fs::remove_file(tmp_path).ok();
    }

    /// Without timecode metadata the muxer adds no tmcd track, keeping the
    /// default output byte layout unchanged.
    #[test]
    fn test_no_timecode_track_without_metadata() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_no_tmcd.mp4";
        let data = mux_video_with_timecode(tmp_path, None);
        assert!(!data.windows(4).any(|w| w == b"tmcd"));
        assert!(!data.windows(4).any(|w| w == b"tref"));
        std::fs::remove_file(tmp_path).ok();
    }
}
