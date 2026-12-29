// MP4 box (atom) building utilities.
//
// All boxes are built in memory as Vec<u8>, then written to I/O in one shot.
// This is the standard approach for two-pass muxing where moov is written last.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::color_primaries::ColorPrimaries;
use oxmpeg_core::color_trc::ColorTransferCharacteristic;
use oxmpeg_core::frame::ColorSpace;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::Chapter;
use oxmpeg_format::hvcc;

use crate::boxes::{SDTP_DEPENDENCY_NO, SDTP_DEPENDENCY_UNKNOWN, SDTP_DEPENDENCY_YES};
use crate::metadata as tags;
use crate::muxer::{FragInfo, TmcdTrackInfo, TrackState};

// ---------------------------------------------------------------------------
// Core box primitives
// ---------------------------------------------------------------------------

/// Build a box: 4-byte size (big-endian) + 4-byte type + content.
fn mp4_box(box_type: &[u8; 4], content: &[u8]) -> Vec<u8> {
    let size = (8 + content.len()) as u32;
    let mut buf = Vec::with_capacity(size as usize);
    buf.extend_from_slice(&size.to_be_bytes());
    buf.extend_from_slice(box_type);
    buf.extend_from_slice(content);
    buf
}

/// Build a full box: size + type + version(1) + flags(3) + content.
fn full_box(box_type: &[u8; 4], version: u8, flags: u32, content: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + content.len());
    let version_flags = ((version as u32) << 24) | (flags & 0x00FF_FFFF);
    inner.extend_from_slice(&version_flags.to_be_bytes());
    inner.extend_from_slice(content);
    mp4_box(box_type, &inner)
}

// ---------------------------------------------------------------------------
// Identity matrix (used in mvhd and tkhd)
// ---------------------------------------------------------------------------

/// 3x3 identity matrix in 16.16 / 2.30 fixed-point, 36 bytes.
/// [ 0x00010000  0           0
///   0           0x00010000  0
///   0           0           0x40000000 ]
const IDENTITY_MATRIX: [u8; 36] = {
    let mut m = [0u8; 36];
    // a = 1.0 in 16.16
    m[0] = 0x00;
    m[1] = 0x01;
    m[2] = 0x00;
    m[3] = 0x00;
    // e = 1.0 in 16.16
    m[16] = 0x00;
    m[17] = 0x01;
    m[18] = 0x00;
    m[19] = 0x00;
    // i = 1.0 in 2.30
    m[32] = 0x40;
    m[33] = 0x00;
    m[34] = 0x00;
    m[35] = 0x00;
    m
};

// ---------------------------------------------------------------------------
// Top-level boxes
// ---------------------------------------------------------------------------

/// Build ftyp box. Audio-only files use M4A branding.
pub fn write_ftyp(has_video: bool, has_audio: bool) -> Vec<u8> {
    let mut content = Vec::with_capacity(24);
    // major_brand
    if has_audio && !has_video {
        content.extend_from_slice(b"M4A ");
    } else {
        content.extend_from_slice(b"isom");
    }
    // minor_version
    content.extend_from_slice(&0x200u32.to_be_bytes());
    // compatible_brands
    content.extend_from_slice(b"isom");
    content.extend_from_slice(b"iso2");
    if has_video {
        content.extend_from_slice(b"avc1");
    }
    if has_audio && !has_video {
        content.extend_from_slice(b"M4A ");
    }
    content.extend_from_slice(b"mp41");
    mp4_box(b"ftyp", &content)
}

/// Convert a duration from media timescale to movie timescale with rounding.
fn rescale_duration(duration_ts: u64, media_timescale: u32, movie_timescale: u32) -> u64 {
    if media_timescale == 0 {
        return 0;
    }
    let ts = media_timescale as u64;
    (duration_ts * movie_timescale as u64 + ts / 2) / ts
}

/// Convert a duration from media timescale to movie timescale, rounding up.
///
/// FFmpeg's movenc uses `av_rescale_rnd(..., AV_ROUND_UP)` for the edit list,
/// tkhd and mvhd durations; plain sample durations keep round-to-nearest.
fn rescale_duration_up(duration_ts: u64, media_timescale: u32, movie_timescale: u32) -> u64 {
    if media_timescale == 0 {
        return 0;
    }
    let ts = media_timescale as u64;
    (duration_ts * movie_timescale as u64).div_ceil(ts)
}

/// Convert a duration from media timescale to movie timescale, rounding down
/// (FFmpeg's `AV_ROUND_DOWN` for the fragmented edit-list delay).
fn rescale_duration_down(duration_ts: u64, media_timescale: u32, movie_timescale: u32) -> u64 {
    if media_timescale == 0 {
        return 0;
    }
    (duration_ts * movie_timescale as u64) / media_timescale as u64
}

/// Track duration in movie timescale. An edited track counts only the
/// presentation duration (FFmpeg's `calc_pts_duration()`), otherwise the
/// plain media duration is used.
pub(crate) fn track_movie_duration(track: &TrackState, movie_timescale: u32) -> u64 {
    if track.timescale == 0 || track.sample_count == 0 {
        return 0;
    }
    if track.has_edit_list() {
        rescale_duration_up(
            track.presentation_duration_ts(),
            track.timescale,
            movie_timescale,
        )
    } else {
        rescale_duration(track.duration_ts, track.timescale, movie_timescale)
    }
}

/// Build the complete moov box for all tracks (and chapters/metadata, if any).
///
/// `compact_sample_sizes` selects the compact `stz2` sample-size box for every
/// track whose sizes fit a 4/8/16-bit field; `false` always writes `stsz`.
/// `use_metadata_tags` writes metadata in the QuickTime `mdta` layout
/// (`-movflags +use_metadata_tags`) instead of the iTunes one.
pub fn write_moov(
    tracks: &[TrackState],
    movie_timescale: u32,
    chapters: &[Chapter],
    metadata: &Metadata,
    compact_sample_sizes: bool,
    use_metadata_tags: bool,
) -> Vec<u8> {
    write_moov_inner(
        tracks,
        movie_timescale,
        chapters,
        metadata,
        false,
        compact_sample_sizes,
        use_metadata_tags,
    )
}

/// Build the initial moov of a fragmented file: the regular moov plus an
/// `mvex` box declaring one `trex` per track (`mov_write_mvex_tag()` in
/// movenc.c). Sample tables are empty because the samples live in the
/// `moof`/`mdat` fragments written after the moov.
pub fn write_moov_fragmented(
    tracks: &[TrackState],
    movie_timescale: u32,
    chapters: &[Chapter],
    metadata: &Metadata,
    use_metadata_tags: bool,
) -> Vec<u8> {
    write_moov_inner(
        tracks,
        movie_timescale,
        chapters,
        metadata,
        true,
        false,
        use_metadata_tags,
    )
}

fn write_moov_inner(
    tracks: &[TrackState],
    movie_timescale: u32,
    chapters: &[Chapter],
    metadata: &Metadata,
    fragmented: bool,
    compact_sample_sizes: bool,
    use_metadata_tags: bool,
) -> Vec<u8> {
    // Compute movie duration (max of all track durations, scaled to movie timescale).
    // A fragmented moov precedes every sample (FFmpeg's empty moov): its
    // durations stay 0 and the fragments carry the real timing.
    let movie_duration: u64 = if fragmented {
        0
    } else {
        tracks
            .iter()
            .map(|t| track_movie_duration(t, movie_timescale))
            .max()
            .unwrap_or(0)
    };

    // Track IDs are assigned only to tracks that get a trak: a cover-art
    // track is written as a `covr` atom, not a track, and FFmpeg's
    // mov_setup_track_ids() skips tracks with no entries, so the IDs of the
    // real tracks stay contiguous (1..=n).
    let nb_written_tracks = tracks.iter().filter(|t| !t.attached_pic).count() as u32;
    let next_track_id = nb_written_tracks + 1;
    let creation_time = metadata
        .get("creation_time")
        .and_then(crate::boxes::parse_creation_time_unix)
        .and_then(crate::boxes::unix_seconds_to_creation_time)
        .unwrap_or(0);
    let mvhd = write_mvhd(
        movie_timescale,
        movie_duration,
        next_track_id,
        creation_time,
    );

    // Every regular track references the chapter track through `tref/chap`
    // (FFmpeg's mov_write_track_aux() -> mov_add_tref_id()).
    let chapter_track_id = tracks
        .iter()
        .filter(|t| !t.attached_pic)
        .position(|t| t.chapter_track)
        .map(|i| i as u32 + 1);

    let mut moov_content = Vec::new();
    moov_content.extend_from_slice(&mvhd);
    let mut track_id = 0u32;
    for (i, track) in tracks.iter().enumerate() {
        // Cover-art tracks have no samples and never get a trak; their image
        // goes into the `covr` atom of udta/meta/ilst instead
        // (mov_write_moov_tag skips tracks with no entries).
        if track.attached_pic {
            continue;
        }
        track_id += 1;
        let track_duration_movie = if fragmented {
            0
        } else {
            track_movie_duration(track, movie_timescale)
        };
        // The video track a tmcd track describes references it through
        // `tref/tmcd`.
        let tmcd_track_id = tracks
            .iter()
            .position(|t| {
                t.tmcd
                    .as_ref()
                    .is_some_and(|info| info.source_track_index == i)
            })
            .map(|j| j as u32 + 1);
        let trak = write_trak(
            track,
            track_id,
            track_duration_movie,
            movie_timescale,
            chapter_track_id,
            fragmented,
            compact_sample_sizes,
            tmcd_track_id,
        );
        moov_content.extend_from_slice(&trak);
    }

    // QuickTime requires the traks to precede mvex (mov_write_moov_tag).
    if fragmented {
        moov_content.extend_from_slice(&write_mvex(tracks));
    }

    // FFmpeg writes udta after every trak (mov_write_udta_tag in movenc.c).
    // It holds the iTunes metadata (meta/ilst, string tags and cover art) and
    // the Nero chapter list.
    let covers: Vec<(u32, &[u8])> = tracks
        .iter()
        .filter(|t| t.attached_pic)
        .filter_map(|t| {
            let data = t.cover_image.as_deref()?;
            cover_data_type(t.codec_id).map(|data_type| (data_type, data))
        })
        .collect();
    let udta = write_udta(chapters, metadata, use_metadata_tags, &covers);
    if !udta.is_empty() {
        moov_content.extend_from_slice(&udta);
    }

    mp4_box(b"moov", &moov_content)
}

/// iTunes `data` box type for a cover image codec, matching FFmpeg's
/// `codec_cover_image_tags[]`: 0xd JPEG, 0xe PNG, 0x1b BMP.
fn cover_data_type(codec_id: CodecId) -> Option<u32> {
    match codec_id {
        CodecId::Mjpeg => Some(0xd),
        CodecId::Png => Some(0xe),
        _ => None,
    }
}

/// Build a udta box holding the iTunes metadata (`meta/ilst`) and/or the Nero
/// chapter list (`chpl`), in movenc.c order. Returns an empty vector when
/// there is nothing to write, so files without metadata stay byte-identical.
fn write_udta(
    chapters: &[Chapter],
    metadata: &Metadata,
    use_metadata_tags: bool,
    covers: &[(u32, &[u8])],
) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_meta(metadata, use_metadata_tags, covers));
    if !chapters.is_empty() {
        content.extend_from_slice(&write_chpl(chapters));
    }
    if content.is_empty() {
        return Vec::new();
    }
    mp4_box(b"udta", &content)
}

/// Build the metadata box `meta`. With `use_metadata_tags` this is the
/// QuickTime layout of `mov_write_meta_tag()`: an `mdta` handler, a `keys`
/// table and an `ilst` indexed by number. Otherwise it is the iTunes layout
/// with a `mdir` handler and 4CC `ilst` tags, including a `covr` atom for
/// each cover image. Returns an empty vector when no tag maps to an atom.
fn write_meta(metadata: &Metadata, use_metadata_tags: bool, covers: &[(u32, &[u8])]) -> Vec<u8> {
    if use_metadata_tags {
        return write_meta_mdta(metadata);
    }

    let mut ilst = Vec::new();

    for &(atom, key) in tags::MUX_TEXT_TAGS {
        if let Some(value) = metadata.get(key) {
            ilst.extend_from_slice(&write_ilst_text(atom, value));
        }
    }
    for &(atom, key) in tags::MUX_INT8_TAGS {
        if let Some(value) = metadata.get(key) {
            ilst.extend_from_slice(&write_ilst_int(atom, atoi(value), 1));
        }
    }
    for &(atom, key) in tags::MUX_INT32_TAGS {
        if let Some(value) = metadata.get(key) {
            ilst.extend_from_slice(&write_ilst_int(atom, atoi(value), 4));
        }
    }
    if let Some(value) = metadata.get("track") {
        ilst.extend_from_slice(&write_ilst_trkn(b"trkn", value));
    }
    if let Some(value) = metadata.get("disc") {
        ilst.extend_from_slice(&write_ilst_trkn(b"disk", value));
    }
    // One `covr` atom holding a `data` box per cover image
    // (mov_write_ilst_tag() -> mov_write_covr()).
    if !covers.is_empty() {
        let mut covr_content = Vec::new();
        for (data_type, data) in covers {
            let mut data_content = Vec::with_capacity(8 + data.len());
            data_content.extend_from_slice(&data_type.to_be_bytes());
            data_content.extend_from_slice(&0u32.to_be_bytes()); // locale
            data_content.extend_from_slice(data);
            covr_content.extend_from_slice(&mp4_box(b"data", &data_content));
        }
        ilst.extend_from_slice(&mp4_box(b"covr", &covr_content));
    }

    if ilst.is_empty() {
        return Vec::new();
    }

    let mut content = Vec::with_capacity(4 + 33 + 8 + ilst.len());
    content.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    content.extend_from_slice(&write_itunes_hdlr());
    content.extend_from_slice(&mp4_box(b"ilst", &ilst));
    mp4_box(b"meta", &content)
}

/// Handler box of the iTunes metadata list (`mov_write_itunes_hdlr_tag()`).
fn write_itunes_hdlr() -> Vec<u8> {
    let mut c = Vec::with_capacity(25);
    c.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    c.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    c.extend_from_slice(b"mdir"); // handler_type
    c.extend_from_slice(b"appl"); // manufacturer
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(&0u32.to_be_bytes());
    c.push(0);
    mp4_box(b"hdlr", &c)
}

/// Build the QuickTime `mdta` metadata box (`mov_write_mdta_hdlr_tag()`,
/// `mov_write_mdta_keys_tag()` and `mov_write_mdta_ilst_tag()` in movenc.c):
/// every metadata entry becomes a key string and an `ilst` entry indexed by
/// its 1-based position, carrying the value as UTF-8. Returns an empty vector
/// when there is no metadata.
fn write_meta_mdta(metadata: &Metadata) -> Vec<u8> {
    if metadata.is_empty() {
        return Vec::new();
    }

    let mut keys = Vec::new();
    let mut ilst = Vec::new();
    let mut index = 1u32;
    for (key, value) in metadata.iter() {
        keys.extend_from_slice(&((key.len() + 8) as u32).to_be_bytes());
        keys.extend_from_slice(b"mdta");
        keys.extend_from_slice(key.as_bytes());
        ilst.extend_from_slice(&mp4_box(&index.to_be_bytes(), &data_utf8(value)));
        index += 1;
    }

    let mut keys_box = Vec::with_capacity(8 + keys.len());
    keys_box.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    keys_box.extend_from_slice(&(index - 1).to_be_bytes()); // entry count
    keys_box.extend_from_slice(&keys);

    let mut c = Vec::with_capacity(25);
    c.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    c.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    c.extend_from_slice(b"mdta"); // handler_type
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(&0u32.to_be_bytes());
    c.push(0);
    let hdlr = mp4_box(b"hdlr", &c);

    let mut content = Vec::with_capacity(4 + hdlr.len() + 8 + keys_box.len());
    content.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    content.extend_from_slice(&hdlr);
    content.extend_from_slice(&mp4_box(b"keys", &keys_box));
    content.extend_from_slice(&mp4_box(b"ilst", &ilst));
    mp4_box(b"meta", &content)
}

/// One `data` box holding a UTF-8 string (`mov_write_string_data_tag()` with
/// long_style = 1).
fn data_utf8(value: &str) -> Vec<u8> {
    let mut data = Vec::with_capacity(16 + value.len());
    data.extend_from_slice(&((16 + value.len()) as u32).to_be_bytes()); // data box size
    data.extend_from_slice(b"data");
    data.extend_from_slice(&1u32.to_be_bytes()); // type = UTF-8
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(value.as_bytes());
    data
}

/// One `ilst` text tag: outer atom, then a `data` box with a UTF-8 payload
/// (`mov_write_string_data_tag()` with long_style = 1).
fn write_ilst_text(atom: &[u8; 4], value: &str) -> Vec<u8> {
    if value.is_empty() {
        return Vec::new();
    }
    mp4_box(atom, &data_utf8(value))
}

/// One `ilst` integer tag with a 1- or 4-byte big-endian payload
/// (`mov_write_int8_metadata()`).
fn write_ilst_int(atom: &[u8; 4], value: i64, len: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(len);
    if len == 4 {
        payload.extend_from_slice(&(value as u32).to_be_bytes());
    } else {
        payload.push(value as u8);
    }
    let mut data = Vec::with_capacity(16 + payload.len());
    data.extend_from_slice(&((16 + payload.len()) as u32).to_be_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&21u32.to_be_bytes()); // type = BE signed integer
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(&payload);
    mp4_box(atom, &data)
}

/// `trkn`/`disk` tag: current number and total as u16 at offsets 2 and 4 of
/// an 8-byte payload (`mov_write_trkn_tag()`). Skipped when the number is 0.
fn write_ilst_trkn(atom: &[u8; 4], value: &str) -> Vec<u8> {
    let (current, total) = match value.split_once('/') {
        Some((current, total)) => (atoi(current), atoi(total)),
        None => (atoi(value), 0),
    };
    if current == 0 {
        return Vec::new();
    }
    let mut data = Vec::with_capacity(24);
    data.extend_from_slice(&24u32.to_be_bytes()); // data box size
    data.extend_from_slice(b"data");
    data.extend_from_slice(&0u32.to_be_bytes()); // type = binary
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(&0u16.to_be_bytes());
    data.extend_from_slice(&(current as u16).to_be_bytes());
    data.extend_from_slice(&(total as u16).to_be_bytes());
    data.extend_from_slice(&0u16.to_be_bytes());
    mp4_box(atom, &data)
}

/// C `atoi()`: optional sign and decimal digits after leading whitespace.
fn atoi(text: &str) -> i64 {
    let mut rest = text.trim_start();
    let mut sign = 1i64;
    if let Some(stripped) = rest.strip_prefix('-') {
        sign = -1;
        rest = stripped;
    } else if let Some(stripped) = rest.strip_prefix('+') {
        rest = stripped;
    }
    let mut value = 0i64;
    for c in rest.chars() {
        match c.to_digit(10) {
            Some(d) => value = value.saturating_mul(10).saturating_add(d as i64),
            None => break,
        }
    }
    sign * value
}

/// Build the Nero chapter list box (`mov_write_chpl_tag()` in movenc.c).
///
/// The box is a version-1 full box followed by an unknown 32-bit field, a
/// chapter count byte and per chapter: 8-byte start in 1/10_000_000 units,
/// 1-byte title length and the title bytes. There is no end time.
fn write_chpl(chapters: &[Chapter]) -> Vec<u8> {
    let nb_chapters = chapters.len().min(255);
    let mut entries = Vec::new();
    for chapter in &chapters[..nb_chapters] {
        let start = rescale_q(
            chapter.start,
            chapter.time_base,
            Rational::new(1, 10_000_000),
        );
        entries.extend_from_slice(&(start as u64).to_be_bytes());
        match chapter.title() {
            Some(title) => {
                let bytes = title.as_bytes();
                let mut len = bytes.len().min(255);
                // Never split a UTF-8 sequence: back off while the first
                // excluded byte is a continuation byte.
                while len > 252 && bytes.get(len).is_some_and(|b| b & 0xC0 == 0x80) {
                    len -= 1;
                }
                entries.push(len as u8);
                entries.extend_from_slice(&bytes[..len]);
            }
            None => entries.push(0),
        }
    }

    let mut content = Vec::with_capacity(5 + entries.len());
    content.extend_from_slice(&0u32.to_be_bytes()); // unknown
    content.push(nb_chapters as u8);
    content.extend_from_slice(&entries);
    full_box(b"chpl", 1, 0, &content)
}

// ---------------------------------------------------------------------------
// Movie-level boxes
// ---------------------------------------------------------------------------

fn write_mvhd(timescale: u32, duration: u64, next_track_id: u32, creation_time: u64) -> Vec<u8> {
    let version = if duration > u32::MAX as u64 || creation_time > u32::MAX as u64 {
        1
    } else {
        0
    };
    let mut c = Vec::with_capacity(108);
    if version == 1 {
        c.extend_from_slice(&creation_time.to_be_bytes()); // creation_time
        c.extend_from_slice(&0u64.to_be_bytes()); // modification_time
        c.extend_from_slice(&timescale.to_be_bytes());
        c.extend_from_slice(&duration.to_be_bytes());
    } else {
        c.extend_from_slice(&(creation_time as u32).to_be_bytes()); // creation_time
        c.extend_from_slice(&0u32.to_be_bytes()); // modification_time
        c.extend_from_slice(&timescale.to_be_bytes());
        c.extend_from_slice(&(duration as u32).to_be_bytes());
    }
    c.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    c.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    c.extend_from_slice(&[0u8; 10]); // reserved
    c.extend_from_slice(&IDENTITY_MATRIX);
    c.extend_from_slice(&[0u8; 24]); // pre_defined
    c.extend_from_slice(&next_track_id.to_be_bytes());
    full_box(b"mvhd", version, 0, &c)
}

// ---------------------------------------------------------------------------
// Track boxes
// ---------------------------------------------------------------------------

// Mirrors FFmpeg's mov_write_trak (movenc.c) parameter set: the cross-track
// ids and format flags are independent inputs from the caller, so bundling
// them would obscure the correspondence with the C source.
#[allow(clippy::too_many_arguments)]
fn write_trak(
    track: &TrackState,
    track_id: u32,
    duration_movie: u64,
    movie_timescale: u32,
    chapter_track_id: Option<u32>,
    fragmented: bool,
    compact_sample_sizes: bool,
    tmcd_track_id: Option<u32>,
) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_tkhd(track, track_id, duration_movie));
    // FFmpeg writes edts between tkhd and mdia. The chapter text track and
    // the timecode track get a full-span no-op edit list like any other
    // track in movenc. A fragmented moov is written before the first
    // fragment, so its edit list is only emitted when it says something
    // (priming or start delay).
    let needs_edts = if fragmented {
        track.fragmented_edit_needed()
    } else {
        track.has_edit_list() || track.chapter_track || track.tmcd.is_some()
    };
    if needs_edts {
        content.extend_from_slice(&write_edts(track, movie_timescale, fragmented));
    }
    // `tref` follows edts: regular tracks may point at the chapter and
    // timecode tracks, which themselves carry no reference.
    let chapter_ref = chapter_track_id.filter(|_| !track.chapter_track && track.tmcd.is_none());
    if chapter_ref.is_some() || tmcd_track_id.is_some() {
        content.extend_from_slice(&write_tref(chapter_ref, tmcd_track_id));
    }
    content.extend_from_slice(&write_mdia(
        track,
        movie_timescale,
        fragmented,
        compact_sample_sizes,
    ));
    // FFmpeg's mov_write_track_udta_tag(): the stream title goes into a
    // track-level `udta`/`name` atom (not the iTunes ilst).
    if let Some(title) = &track.title
        && !title.is_empty()
    {
        content.extend_from_slice(&mp4_box(b"udta", &mp4_box(b"name", title.as_bytes())));
    }
    mp4_box(b"trak", &content)
}

/// Build a `tref` box referencing the chapter track (`chap`) and/or the
/// timecode track (`tmcd`) that provide auxiliary data for this track.
fn write_tref(chapter_track_id: Option<u32>, tmcd_track_id: Option<u32>) -> Vec<u8> {
    let mut content = Vec::new();
    if let Some(id) = chapter_track_id {
        content.extend_from_slice(&mp4_box(b"chap", &id.to_be_bytes()));
    }
    if let Some(id) = tmcd_track_id {
        content.extend_from_slice(&mp4_box(b"tmcd", &id.to_be_bytes()));
    }
    mp4_box(b"tref", &content)
}

/// One `elst` entry: segment duration (movie timescale), media time (track
/// timescale, -1 = empty edit) and the media rate.
fn write_elst_entry(out: &mut Vec<u8>, version: u8, duration: u64, media_time: i64) {
    if version == 1 {
        out.extend_from_slice(&duration.to_be_bytes());
        out.extend_from_slice(&media_time.to_be_bytes());
    } else {
        out.extend_from_slice(&(duration as u32).to_be_bytes());
        out.extend_from_slice(&(media_time as i32).to_be_bytes());
    }
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // media rate = 1.0
}

/// Build an `edts` box with a single `elst` entry that trims the codec priming
/// from the start of the track (FFmpeg's `mov_write_edts_tag()`).
///
/// The entry duration is the presentation duration in movie timescale (rounded
/// up, like FFmpeg) and `media_time` is where presentation starts in media
/// timescale: the priming samples to skip, or the negative composition lead of
/// a B-frame stream.
///
/// `fragmented` selects the fragmented form: the initial moov is written
/// before the rest of the fragments, so the real edit's duration is 0 (open
/// ended) and a positive start delay becomes a leading empty edit.
pub fn write_edts(track: &TrackState, movie_timescale: u32, fragmented: bool) -> Vec<u8> {
    if fragmented {
        return write_fragmented_edts(track, movie_timescale);
    }
    let duration = rescale_duration_up(
        track.presentation_duration_ts(),
        track.timescale,
        movie_timescale,
    );
    let media_time = track.edit_media_time() as i64;
    // FFmpeg sizes the version from the entry duration; media_time only fits
    // the 32-bit form for realistically small priming values.
    let version: u8 = if duration < i32::MAX as u64 { 0 } else { 1 };

    let mut entry = Vec::with_capacity(if version == 1 { 20 } else { 12 });
    write_elst_entry(&mut entry, version, duration, media_time);

    let mut content = Vec::with_capacity(4 + entry.len());
    content.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    content.extend_from_slice(&entry);
    let elst = full_box(b"elst", version, 0, &content);
    mp4_box(b"edts", &elst)
}

/// Edit list of a track in a fragmented moov (`mov_write_edts_tag()` with
/// `FF_MOV_FLAG_FRAGMENT` set).
///
/// A positive start delay becomes an empty edit (`media_time` -1) and the
/// encoder priming is trimmed by the real edit's `media_time`, like FFmpeg.
/// The real edit's duration is 0: the remaining content comes from future
/// fragments, whose length is unknown when the moov is written.
fn write_fragmented_edts(track: &TrackState, movie_timescale: u32) -> Vec<u8> {
    let start_dts = track.start_dts.unwrap_or(0);
    // FFmpeg computes the delay from start_dts + start_cts; oxmpeg carries the
    // encoder delay in trim_start instead of a negative dts, so a positive
    // first dts is the delay and trim_start is the media time to trim.
    let delay = rescale_duration_down(start_dts.max(0) as u64, track.timescale, movie_timescale);
    let media_time = track.edit_trim_start as i64 + start_dts.saturating_neg().max(0);
    let entry_count = 1 + u32::from(delay > 0);

    let media_time_fits = i32::try_from(media_time).is_ok();
    let version: u8 = if delay < i32::MAX as u64 && media_time_fits {
        0
    } else {
        1
    };

    let entry_size = if version == 1 { 20 } else { 12 };
    let mut entries = Vec::with_capacity(entry_count as usize * entry_size);
    if delay > 0 {
        // Empty edit: delay the presentation, then trim the same amount from
        // the actual content (FFmpeg's mov_write_edts_tag()).
        write_elst_entry(&mut entries, version, delay, -1);
    }
    write_elst_entry(&mut entries, version, 0, media_time);

    let mut content = Vec::with_capacity(4 + entries.len());
    content.extend_from_slice(&entry_count.to_be_bytes());
    content.extend_from_slice(&entries);
    let elst = full_box(b"elst", version, 0, &content);
    mp4_box(b"edts", &elst)
}

fn write_tkhd(track: &TrackState, track_id: u32, duration_movie: u64) -> Vec<u8> {
    let creation_time = track.creation_time;
    let version = if duration_movie > u32::MAX as u64 || creation_time > u32::MAX as u64 {
        1
    } else {
        0
    };
    let mut c = Vec::with_capacity(92);
    if version == 1 {
        c.extend_from_slice(&creation_time.to_be_bytes()); // creation_time
        c.extend_from_slice(&0u64.to_be_bytes()); // modification_time
        c.extend_from_slice(&track_id.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes()); // reserved
        c.extend_from_slice(&duration_movie.to_be_bytes());
    } else {
        c.extend_from_slice(&(creation_time as u32).to_be_bytes()); // creation_time
        c.extend_from_slice(&0u32.to_be_bytes()); // modification_time
        c.extend_from_slice(&track_id.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes()); // reserved
        c.extend_from_slice(&(duration_movie as u32).to_be_bytes());
    }
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&0u16.to_be_bytes()); // layer
    c.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    // volume: 0x0100 for audio, 0 for video
    let volume: u16 = if track.media_type == MediaType::Audio {
        0x0100
    } else {
        0
    };
    c.extend_from_slice(&volume.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&IDENTITY_MATRIX);
    // width/height in 16.16 fixed-point
    let width_fp = track.width << 16;
    let height_fp = track.height << 16;
    c.extend_from_slice(&width_fp.to_be_bytes());
    c.extend_from_slice(&height_fp.to_be_bytes());
    // flags = track_enabled | track_in_movie. The timecode track is not
    // enabled, matching movenc's tkhd for tmcd tracks.
    let flags = if track.tmcd.is_some() { 0x02 } else { 0x03 };
    full_box(b"tkhd", version, flags, &c)
}

// ---------------------------------------------------------------------------
// Media boxes
// ---------------------------------------------------------------------------

fn write_mdia(
    track: &TrackState,
    _movie_timescale: u32,
    fragmented: bool,
    compact_sample_sizes: bool,
) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_mdhd(track, fragmented));
    content.extend_from_slice(&write_hdlr(track));
    content.extend_from_slice(&write_minf(track, compact_sample_sizes));
    mp4_box(b"mdia", &content)
}

fn write_mdhd(track: &TrackState, fragmented: bool) -> Vec<u8> {
    // An empty moov carries no sample duration.
    let duration = if fragmented { 0 } else { track.duration_ts };
    let creation_time = track.creation_time;
    let version = if duration > u32::MAX as u64 || creation_time > u32::MAX as u64 {
        1
    } else {
        0
    };
    let mut c = Vec::with_capacity(32);
    if version == 1 {
        c.extend_from_slice(&creation_time.to_be_bytes()); // creation_time
        c.extend_from_slice(&0u64.to_be_bytes()); // modification_time
        c.extend_from_slice(&track.timescale.to_be_bytes());
        c.extend_from_slice(&duration.to_be_bytes());
    } else {
        c.extend_from_slice(&(creation_time as u32).to_be_bytes()); // creation_time
        c.extend_from_slice(&0u32.to_be_bytes()); // modification_time
        c.extend_from_slice(&track.timescale.to_be_bytes());
        c.extend_from_slice(&(duration as u32).to_be_bytes());
    }
    // ISO 639-2/T language, 5 bits per letter (FFmpeg's movenc packs it with
    // ff_mov_iso639_to_lang(); absent or invalid codes fall back to "und" /
    // the unspecified value, exactly like mov_write_mdhd_tag()).
    let language = track
        .language
        .as_deref()
        .filter(|lang| !lang.is_empty())
        .map_or(0x55C4, |lang| mov_language_code(lang).unwrap_or(0x7FFF));
    c.extend_from_slice(&language.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    full_box(b"mdhd", version, 0, &c)
}

/// Pack a 3-letter ISO 639-2 code into the mdhd language field: 5-bit letters
/// offset from 0x60 (`ff_mov_iso639_to_lang()` in isom.c, MP4 mode).
fn mov_language_code(language: &str) -> Option<u16> {
    let bytes = language.as_bytes();
    let mut code = 0u16;
    for i in 0..3 {
        let letter = bytes.get(i).copied().unwrap_or(0).wrapping_sub(0x60);
        if letter > 0x1f {
            return None;
        }
        code = (code << 5) | u16::from(letter);
    }
    Some(code)
}

fn write_hdlr(track: &TrackState) -> Vec<u8> {
    // `mov_write_hdlr_tag()`: the timecode track has its own handler, while
    // the QuickTime chapter track is a `text` track labelled SubtitleHandler.
    let (handler_type, name) = if track.tmcd.is_some() {
        (b"tmcd", b"TimeCodeHandler\0" as &[u8])
    } else if track.chapter_track {
        (b"text", b"SubtitleHandler\0" as &[u8])
    } else {
        match track.media_type {
            MediaType::Video => (b"vide", b"VideoHandler\0" as &[u8]),
            MediaType::Audio => (b"soun", b"SoundHandler\0" as &[u8]),
            // FFmpeg's movenc writes `sbtl`/`SubtitleHandler` for tx3g tracks
            // (`mov_write_hdlr_tag()` in movenc.c).
            MediaType::Subtitle => (b"sbtl", b"SubtitleHandler\0" as &[u8]),
            _ => (b"data", b"DataHandler\0" as &[u8]),
        }
    };
    let mut c = Vec::with_capacity(24 + name.len());
    c.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    c.extend_from_slice(handler_type);
    c.extend_from_slice(&[0u8; 12]); // reserved
    c.extend_from_slice(name);
    full_box(b"hdlr", 0, 0, &c)
}

// ---------------------------------------------------------------------------
// Media information boxes
// ---------------------------------------------------------------------------

fn write_minf(track: &TrackState, compact_sample_sizes: bool) -> Vec<u8> {
    let mut content = Vec::new();
    if track.tmcd.is_some() {
        // MP4 mode writes a null media header for timecode tracks; the
        // gmhd/tcmi form is QuickTime-only (mov_write_minf_tag()).
        content.extend_from_slice(&write_nmhd());
    } else if track.chapter_track {
        content.extend_from_slice(&write_chapter_gmhd());
    } else {
        match track.media_type {
            MediaType::Video => content.extend_from_slice(&write_vmhd()),
            MediaType::Audio => content.extend_from_slice(&write_smhd()),
            MediaType::Subtitle => content.extend_from_slice(&write_nmhd()),
            _ => {}
        }
    }
    content.extend_from_slice(&write_dinf());
    content.extend_from_slice(&write_stbl(track, compact_sample_sizes));
    mp4_box(b"minf", &content)
}

/// Text media info box inside the chapter track's `gmhd`, verbatim from
/// FFmpeg's `mov_write_gmhd_tag()` output.
const CHAPTER_TEXT_MEDIA_INFO: [u8; 44] = [
    0x00, 0x00, 0x00, 0x2c, 0x74, 0x65, 0x78, 0x74, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
];

/// TextSampleEntry fields of the chapter track's `text` sample entry, from
/// the stub header in FFmpeg's `mov_create_chapter_track()`: display flags
/// through the `ftab` font table.
const CHAPTER_TEXT_CONFIG: [u8; 43] = [
    0x00, 0x00, 0x00, 0x01, // displayFlags
    0x00, 0x00, // horizontal + vertical justification
    0x00, 0x00, 0x00, 0x00, // bgColourRed/Green/Blue/Alpha
    // BoxRecord
    0x00, 0x00, 0x00, 0x00, // defTextBoxTop/Left
    0x00, 0x00, 0x00, 0x00, // defTextBoxBottom/Right
    // StyleRecord
    0x00, 0x00, 0x00, 0x00, // startChar + endChar
    0x00, 0x01, // fontID
    0x00, 0x00, // fontStyleFlags + fontSize
    0x00, 0x00, 0x00, 0x00, // fgColourRed/Green/Blue/Alpha
    // FontTableBox
    0x00, 0x00, 0x00, 0x0d, b'f', b't', b'a', b'b', 0x00, 0x01, // entry count
    0x00, 0x01, // font ID
    0x00, // font name length
];

/// `text` sample entry of the chapter track. The stub configuration comes
/// from FFmpeg's `mov_create_chapter_track()`, and the trailing `btrt` box is
/// computed from the chapter samples like `mov_write_btrt_tag()` (which is
/// enabled by default in MP4 mode).
fn write_chapter_text_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(8 + CHAPTER_TEXT_CONFIG.len() + 20);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data-reference index
    c.extend_from_slice(&CHAPTER_TEXT_CONFIG);

    // calculate_mpeg4_bit_rates(): the average bitrate of the samples,
    // reused as the maximum (the text track has no declared bit rate).
    let total_size: u64 = track.sample_sizes.iter().map(|&s| u64::from(s)).sum();
    let avg_bitrate = total_size
        .wrapping_mul(8)
        .wrapping_mul(u64::from(track.timescale))
        .checked_div(track.duration_ts)
        .unwrap_or(0);
    if avg_bitrate > 0 {
        let avg_bitrate = u32::try_from(avg_bitrate).unwrap_or(u32::MAX);
        let mut btrt = Vec::with_capacity(12);
        btrt.extend_from_slice(&0u32.to_be_bytes()); // buffer size
        btrt.extend_from_slice(&avg_bitrate.to_be_bytes()); // max bitrate
        btrt.extend_from_slice(&avg_bitrate.to_be_bytes()); // avg bitrate
        c.extend_from_slice(&mp4_box(b"btrt", &btrt));
    }

    mp4_box(b"text", &c)
}

/// `gmhd` of a QuickTime chapter text track (`mov_write_gmhd_tag()` in
/// movenc.c): generic media info plus text media info.
fn write_chapter_gmhd() -> Vec<u8> {
    let mut gmin = Vec::with_capacity(16);
    gmin.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    gmin.extend_from_slice(&0x0040u16.to_be_bytes()); // graphics mode
    gmin.extend_from_slice(&[0x80, 0x00, 0x80, 0x00, 0x80, 0x00]); // opcolor
    gmin.extend_from_slice(&0u16.to_be_bytes()); // balance
    gmin.extend_from_slice(&0u16.to_be_bytes()); // reserved

    let mut content = mp4_box(b"gmin", &gmin);
    // Text media info box, verbatim from FFmpeg's chapter track output.
    content.extend_from_slice(&CHAPTER_TEXT_MEDIA_INFO);
    mp4_box(b"gmhd", &content)
}

fn write_vmhd() -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.extend_from_slice(&0u16.to_be_bytes()); // graphicsmode
    c.extend_from_slice(&[0u8; 6]); // opcolor
    // flags = 1 per spec
    full_box(b"vmhd", 0, 1, &c)
}

/// Null media header, used for subtitle tracks (FFmpeg's
/// `mov_write_nmhd_tag()` writes an empty full box).
fn write_nmhd() -> Vec<u8> {
    full_box(b"nmhd", 0, 0, &[])
}

fn write_smhd() -> Vec<u8> {
    let mut c = Vec::with_capacity(4);
    c.extend_from_slice(&0u16.to_be_bytes()); // balance
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    full_box(b"smhd", 0, 0, &c)
}

fn write_dinf() -> Vec<u8> {
    // dref with one self-contained url entry
    let url_box = full_box(b"url ", 0, 0x01, &[]); // flag 1 = self-contained
    let mut dref_content = Vec::with_capacity(4 + url_box.len());
    dref_content.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    dref_content.extend_from_slice(&url_box);
    let dref = full_box(b"dref", 0, 0, &dref_content);
    mp4_box(b"dinf", &dref)
}

// ---------------------------------------------------------------------------
// Sample table boxes
// ---------------------------------------------------------------------------

fn write_stbl(track: &TrackState, compact_sample_sizes: bool) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_stsd(track));
    content.extend_from_slice(&write_stts(track));
    if track.has_cts {
        content.extend_from_slice(&write_ctts(track));
        if let Some(cslg) = write_cslg(track) {
            content.extend_from_slice(&cslg);
        }
    }
    content.extend_from_slice(&write_stsc(track));
    // Compact sizes only when requested and every size fits a stz2 field;
    // otherwise fall back to stsz so the default output stays unchanged.
    let sample_sizes = if compact_sample_sizes {
        write_stz2(track).unwrap_or_else(|| write_stsz(track))
    } else {
        write_stsz(track)
    };
    content.extend_from_slice(&sample_sizes);
    content.extend_from_slice(&write_chunk_offsets(track));
    if track.media_type == MediaType::Video && !track.sync_samples.is_empty() {
        // Only write stss if not all samples are sync (otherwise it's implied)
        if track.sync_samples.len() != track.sample_count as usize {
            content.extend_from_slice(&write_stss(track));
        }
    }
    if track.media_type == MediaType::Video
        && track.sample_count > 0
        && track.sample_disposable.iter().any(|&disposable| disposable)
    {
        content.extend_from_slice(&write_sdtp(track));
    }
    mp4_box(b"stbl", &content)
}

fn write_stsd(track: &TrackState) -> Vec<u8> {
    let entry = if let Some(info) = &track.tmcd {
        write_tmcd_entry(track, info)
    } else if track.chapter_track {
        write_chapter_text_entry(track)
    } else {
        match track.codec_id {
            CodecId::H264 => write_avc1_entry(track),
            CodecId::Hevc => write_hvc1_entry(track),
            CodecId::Av1 => write_av01_entry(track),
            CodecId::Prores => write_prores_entry(track),
            CodecId::Aac => write_mp4a_entry(track),
            CodecId::Opus => write_opus_entry(track),
            CodecId::SubMovText
            | CodecId::SubSrt
            | CodecId::SubWebvtt
            | CodecId::SubSsa
            | CodecId::SubText
            | CodecId::Vp9 => write_vp09_entry(track),
            CodecId::Flac => write_f_la_c_entry(track),
            _ => write_generic_audio_entry(track),
        }
    };
    let mut c = Vec::with_capacity(4 + entry.len());
    c.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    c.extend_from_slice(&entry);
    full_box(b"stsd", 0, 0, &c)
}

/// `tmcd` sample entry of a timecode track (`mov_write_tmcd_tag()` in
/// movenc.c): data-reference index, timecode flags, the track timescale, the
/// frame duration and the frame count.
fn write_tmcd_entry(track: &TrackState, info: &TmcdTrackInfo) -> Vec<u8> {
    let mut c = Vec::with_capacity(28);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u32.to_be_bytes()); // flags
    c.extend_from_slice(&info.flags.to_be_bytes()); // flags (timecode)
    c.extend_from_slice(&track.timescale.to_be_bytes()); // timescale
    c.extend_from_slice(&info.frame_duration.to_be_bytes()); // frame duration
    c.push(info.nb_frames); // number of frames
    c.push(0); // reserved
    c.extend_from_slice(&0u16.to_be_bytes()); // no source reference name
    mp4_box(b"tmcd", &c)
}

/// stts — decoding time-to-sample (run-length encoded durations).
fn write_stts(track: &TrackState) -> Vec<u8> {
    let entries = rle_encode(&track.sample_durations);
    let mut c = Vec::with_capacity(4 + entries.len() * 8);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(count, delta) in &entries {
        c.extend_from_slice(&count.to_be_bytes());
        c.extend_from_slice(&delta.to_be_bytes());
    }
    full_box(b"stts", 0, 0, &c)
}

/// ctts — composition time offsets (run-length encoded).
///
/// Like FFmpeg's `mov_write_ctts_tag()`: version 1 (signed offsets) is used
/// only when a negative composition offset needs it; otherwise version 0
/// stores the offsets as uint32 and is the more compatible form.
fn write_ctts(track: &TrackState) -> Vec<u8> {
    let entries = rle_encode_i32(&track.cts_offsets);
    // A negative offset only fits the signed version 1 representation.
    let version = u8::from(entries.iter().any(|&(_, offset)| offset < 0));
    let mut c = Vec::with_capacity(4 + entries.len() * 8);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(count, offset) in &entries {
        c.extend_from_slice(&count.to_be_bytes());
        // Version 0 reads the field as uint32 and version 1 as int32; the
        // two's complement bytes are identical either way.
        c.extend_from_slice(&offset.to_be_bytes());
    }
    full_box(b"ctts", version, 0, &c)
}

/// cslg - composition to decode timeline summary (ISO 14496-12 8.6.1.4).
///
/// Written only for tracks with out-of-order composition (B frames), i.e. a
/// non-zero `ctts` offset somewhere. The five signed fields summarize the
/// sample table:
/// - least/greatest decode-to-display delta: min/max `pts - dts`;
/// - compositionToDTSShift: `max(0, -least)`, the amount the decode baseline
///   is moved back so every composition offset becomes non-negative;
/// - composition start/end: bounds of the presented timeline (end includes the
///   duration of the last presented sample).
///
/// Version 0 carries 32-bit fields, version 1 64-bit fields when a value does
/// not fit.
fn write_cslg(track: &TrackState) -> Option<Vec<u8>> {
    if !track.has_cts || track.cts_offsets.is_empty() {
        return None;
    }

    let mut least = i64::MAX;
    let mut greatest = i64::MIN;
    let mut start = i64::MAX;
    let mut end = i64::MIN;
    let mut dts = 0i64;
    for (i, &cts_offset) in track.cts_offsets.iter().enumerate() {
        let cts = i64::from(cts_offset);
        least = least.min(cts);
        greatest = greatest.max(cts);
        let pts = dts + cts;
        start = start.min(pts);
        let duration = i64::from(track.sample_durations.get(i).copied().unwrap_or(0));
        end = end.max(pts + duration);
        dts += duration;
    }
    let shift = if least < 0 { -least } else { 0 };
    let cslg = crate::boxes::Cslg {
        composition_to_dts_shift: shift,
        least_decode_to_display_delta: least,
        greatest_decode_to_display_delta: greatest,
        composition_start_time: start,
        composition_end_time: end,
    };

    // Version 0 fields are 32-bit; fall back to version 1 for long tracks
    // whose absolute composition times overflow i32.
    let fields = cslg.fields();
    let fits_v0 = fields.iter().all(|&v| i32::try_from(v).is_ok());
    let version = if fits_v0 { 0 } else { 1 };
    let mut c = Vec::with_capacity(5 * if fits_v0 { 4 } else { 8 });
    for &v in &fields {
        if fits_v0 {
            c.extend_from_slice(&(v as i32).to_be_bytes());
        } else {
            c.extend_from_slice(&v.to_be_bytes());
        }
    }
    Some(full_box(b"cslg", version, 0, &c))
}

/// A chunk: contiguous samples sharing a single file offset, as produced by
/// FFmpeg's `build_chunks()` in `movenc.c`.
struct Chunk {
    offset: u64,
    samples: u32,
}

/// Group consecutive samples into chunks. FFmpeg merges samples into a chunk
/// while they are contiguous in the file, use the same sample description, and
/// the running chunk size stays below 1 MiB. We have a single sample
/// description, so the stsd index is always 1.
fn build_chunks(track: &TrackState) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < track.chunk_offsets.len() {
        let offset = track.chunk_offsets[i];
        let first_size = track.sample_sizes.get(i).copied().unwrap_or(0) as u64;
        let mut size = first_size;
        let mut samples = 1u32;

        while i + (samples as usize) < track.chunk_offsets.len() {
            let next_offset = track.chunk_offsets[i + (samples as usize)];
            let next_size = track
                .sample_sizes
                .get(i + (samples as usize))
                .copied()
                .unwrap_or(0) as u64;
            if next_offset == offset + size && size + next_size < (1 << 20) {
                size += next_size;
                samples += 1;
            } else {
                break;
            }
        }

        chunks.push(Chunk { offset, samples });
        i += samples as usize;
    }
    chunks
}

/// stsc — sample-to-chunk mapping. One entry per distinct samples-per-chunk
/// value, matching FFmpeg's `mov_write_stsc_tag()`.
fn write_stsc(track: &TrackState) -> Vec<u8> {
    let chunks = build_chunks(track);
    let mut entries: Vec<(u32, u32)> = Vec::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        if entries
            .last()
            .is_none_or(|&(_, samples)| samples != chunk.samples)
        {
            entries.push((idx as u32 + 1, chunk.samples));
        }
    }
    let mut c = Vec::with_capacity(4 + entries.len() * 12);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(first_chunk, samples_per_chunk) in &entries {
        c.extend_from_slice(&first_chunk.to_be_bytes());
        c.extend_from_slice(&samples_per_chunk.to_be_bytes());
        c.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
    }
    full_box(b"stsc", 0, 0, &c)
}

/// stsz — sample sizes.
fn write_stsz(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(8 + track.sample_sizes.len() * 4);
    c.extend_from_slice(&0u32.to_be_bytes()); // sample_size = 0 (variable)
    c.extend_from_slice(&track.sample_count.to_be_bytes());
    for &size in &track.sample_sizes {
        c.extend_from_slice(&size.to_be_bytes());
    }
    full_box(b"stsz", 0, 0, &c)
}

/// stz2 — compact sample sizes (ISO 14496-12 §8.7.3.2).
///
/// Picks the smallest field (4, 8 or 16 bits) that holds every sample size.
/// Returns None when a size needs 32 bits or the table is inconsistent, so the
/// caller falls back to stsz. 4-bit sizes pack two per byte, high nibble first,
/// with the final low nibble padded with 0.
fn write_stz2(track: &TrackState) -> Option<Vec<u8>> {
    if track.sample_sizes.is_empty() || track.sample_sizes.len() != track.sample_count as usize {
        return None;
    }
    let max = track.sample_sizes.iter().copied().max()?;
    let field_size: u8 = if max <= 0xF {
        4
    } else if max <= 0xFF {
        8
    } else if max <= 0xFFFF {
        16
    } else {
        return None;
    };

    let payload_len = match field_size {
        4 => track.sample_sizes.len().div_ceil(2),
        8 => track.sample_sizes.len(),
        _ => track.sample_sizes.len() * 2,
    };
    let mut c = Vec::with_capacity(8 + payload_len);
    // 24 bits reserved, then 8-bit field_size (all reserved bits are 0).
    c.extend_from_slice(&(field_size as u32).to_be_bytes());
    c.extend_from_slice(&track.sample_count.to_be_bytes());
    match field_size {
        4 => {
            for pair in track.sample_sizes.chunks(2) {
                let lo = pair.get(1).copied().unwrap_or(0);
                c.push(((pair[0] as u8) << 4) | lo as u8);
            }
        }
        8 => {
            for &size in &track.sample_sizes {
                c.push(size as u8);
            }
        }
        _ => {
            for &size in &track.sample_sizes {
                c.extend_from_slice(&(size as u16).to_be_bytes());
            }
        }
    }
    Some(full_box(b"stz2", 0, 0, &c))
}

/// stco or co64 — chunk offsets (one per chunk, after FFmpeg-style grouping).
fn write_chunk_offsets(track: &TrackState) -> Vec<u8> {
    let chunks = build_chunks(track);
    let needs_64bit = chunks.iter().any(|chunk| chunk.offset > u32::MAX as u64);
    if needs_64bit {
        let mut c = Vec::with_capacity(4 + chunks.len() * 8);
        c.extend_from_slice(&(chunks.len() as u32).to_be_bytes());
        for chunk in &chunks {
            c.extend_from_slice(&chunk.offset.to_be_bytes());
        }
        full_box(b"co64", 0, 0, &c)
    } else {
        let mut c = Vec::with_capacity(4 + chunks.len() * 4);
        c.extend_from_slice(&(chunks.len() as u32).to_be_bytes());
        for chunk in &chunks {
            c.extend_from_slice(&(chunk.offset as u32).to_be_bytes());
        }
        full_box(b"stco", 0, 0, &c)
    }
}

/// stss — sync sample table (keyframes).
fn write_stss(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(4 + track.sync_samples.len() * 4);
    c.extend_from_slice(&(track.sync_samples.len() as u32).to_be_bytes());
    for &sample_num in &track.sync_samples {
        c.extend_from_slice(&sample_num.to_be_bytes());
    }
    full_box(b"stss", 0, 0, &c)
}

/// sdtp — independent and disposable samples (ISO 14496-12 8.6.4).
///
/// Mirrors FFmpeg's `mov_write_sdtp_tag()`: a sync sample does not depend on
/// others (`MOV_SAMPLE_DEPENDENCY_NO`), every other sample does
/// (`MOV_SAMPLE_DEPENDENCY_YES`), and a disposable sample (a B frame, flagged
/// `AV_PKT_FLAG_DISPOSABLE` by the encoder) is not depended on by others.
/// is_leading and has_redundancy stay unknown, exactly like FFmpeg.
fn write_sdtp(track: &TrackState) -> Vec<u8> {
    let mut sync = track.sync_samples.iter().copied().peekable();
    let mut c = Vec::with_capacity(track.sample_disposable.len());
    for (i, &disposable) in track.sample_disposable.iter().enumerate() {
        let sample_num = i as u32 + 1;
        while sync.peek().is_some_and(|&s| s < sample_num) {
            sync.next();
        }
        let depends_on = if sync.peek() == Some(&sample_num) {
            SDTP_DEPENDENCY_NO
        } else {
            SDTP_DEPENDENCY_YES
        };
        let is_depended_on = if disposable {
            SDTP_DEPENDENCY_NO
        } else {
            SDTP_DEPENDENCY_UNKNOWN
        };
        c.push(
            (SDTP_DEPENDENCY_UNKNOWN << 6)
                | (depends_on << 4)
                | (is_depended_on << 2)
                | SDTP_DEPENDENCY_UNKNOWN,
        );
    }
    full_box(b"sdtp", 0, 0, &c)
}

// ---------------------------------------------------------------------------
// Sample description entries
// ---------------------------------------------------------------------------

/// tx3g sample entry for timed-text subtitles.
///
/// Mirrors FFmpeg's `mov_write_subtitle_tag()`: a reserved field and
/// data-reference index, then the mov_text configuration. When the track
/// carries a verbatim tx3g config (stream copy from an MP4) it is written
/// unchanged; otherwise the config is synthesized from the track defaults
/// the muxer derived from the stream extradata, in the layout of
/// `encode_sample_description()` in movtextenc.c: display flags,
/// justification (center-bottom), background color, an all-zero box
/// record, the default style record, and the `ftab` font table box.
fn write_tx3g_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(8 + 30 + 10 + 8);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index

    if let Some(config) = &track.tx3g_config {
        c.extend_from_slice(config);
        return mp4_box(b"tx3g", &c);
    }

    c.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
    c.extend_from_slice(&[0x01, 0xFF]); // horizontal center, vertical bottom
    c.extend_from_slice(&track.tx3g_bg_color.to_be_bytes());
    c.extend_from_slice(&[0u8; 8]); // BoxRecord: top, left, bottom, right
    // Default StyleRecord
    c.extend_from_slice(&0u16.to_be_bytes()); // startChar
    c.extend_from_slice(&0u16.to_be_bytes()); // endChar
    c.extend_from_slice(&track.tx3g_default_font_id.to_be_bytes());
    c.push(track.tx3g_default_flags);
    c.push(track.tx3g_default_fontsize);
    c.extend_from_slice(&track.tx3g_default_color.to_be_bytes());

    // FontTableBox
    let fonts: &[String] = if track.tx3g_fonts.is_empty() {
        &["Arial".to_string()]
    } else {
        &track.tx3g_fonts
    };
    let ftab_size = 10 + fonts.iter().map(|f| 3 + f.len()).sum::<usize>();
    c.extend_from_slice(&(ftab_size as u32).to_be_bytes());
    c.extend_from_slice(b"ftab");
    c.extend_from_slice(&(fonts.len() as u16).to_be_bytes());
    for (i, font) in fonts.iter().enumerate() {
        c.extend_from_slice(&((i + 1) as u16).to_be_bytes()); // font-ID
        c.push(font.len().min(255) as u8); // font-name-length
        c.extend_from_slice(&font.as_bytes()[..font.len().min(255)]);
    }

    mp4_box(b"tx3g", &c)
}

/// `colr` box with an `nclx` colour parameter type, mirroring
/// `mov_write_colr_tag()` in FFmpeg's movenc.c.
///
/// Written only when the stream carries a complete colour description
/// (primaries, transfer and matrix all specified), exactly like FFmpeg's
/// `has_color_info` check. The full-range flag is set for JPEG range.
fn write_colr(track: &TrackState) -> Option<Vec<u8>> {
    let has_color_info = track.color_primaries != ColorPrimaries::Unspecified
        && track.color_trc != ColorTransferCharacteristic::Unspecified
        && track.color_space != ColorSpace::Unspecified;
    if !has_color_info {
        return None;
    }
    let mut c = Vec::with_capacity(11);
    c.extend_from_slice(b"nclx");
    c.extend_from_slice(&track.color_primaries.code_point().to_be_bytes());
    c.extend_from_slice(&track.color_trc.code_point().to_be_bytes());
    c.extend_from_slice(&track.color_space.code_point().to_be_bytes());
    c.push(if track.color_range.is_full_range() {
        0x80
    } else {
        0
    });
    Some(mp4_box(b"colr", &c))
}

/// avc1 sample entry for H.264.
fn write_avc1_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(86 + track.extradata.len());
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&[0u8; 12]); // pre_defined
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horiz resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vert resolution 72 dpi
    c.extend_from_slice(&0u32.to_be_bytes()); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    c.extend_from_slice(&[0u8; 32]); // compressorname
    c.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    c.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1

    // avcC box (raw extradata is already in avcC format)
    if !track.extradata.is_empty() {
        c.extend_from_slice(&mp4_box(b"avcC", &track.extradata));
    }
    if let Some(colr) = write_colr(track) {
        c.extend_from_slice(&colr);
    }

    mp4_box(b"avc1", &c)
}

/// ProRes visual sample entry (Apple `apcn`, Standard profile). ProRes is
/// self-describing, so no configuration box is needed.
fn write_prores_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(86);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&[0u8; 12]); // pre_defined
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horiz resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vert resolution 72 dpi
    c.extend_from_slice(&0u32.to_be_bytes()); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    c.extend_from_slice(&[0u8; 32]); // compressorname
    c.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    c.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1
    if let Some(colr) = write_colr(track) {
        c.extend_from_slice(&colr);
    }
    mp4_box(b"apcn", &c)
}

/// hvc1 sample entry for HEVC.
fn write_hvc1_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(86 + track.extradata.len());
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&[0u8; 12]); // pre_defined
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horiz resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vert resolution 72 dpi
    c.extend_from_slice(&0u32.to_be_bytes()); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    c.extend_from_slice(&[0u8; 32]); // compressorname
    c.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    c.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1

    // hvcC box: extradata may already be hvcC, or Annex B VPS/SPS/PPS.
    if !track.extradata.is_empty()
        && let Ok(record) = hvcc::build_hvcc(&track.extradata, true)
    {
        c.extend_from_slice(&mp4_box(b"hvcC", &record));
    }
    if let Some(colr) = write_colr(track) {
        c.extend_from_slice(&colr);
    }

    mp4_box(b"hvc1", &c)
}

/// av01 sample entry for AV1.
fn write_av01_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(86 + 12 + track.extradata.len());
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&[0u8; 12]); // pre_defined
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horiz resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vert resolution 72 dpi
    c.extend_from_slice(&0u32.to_be_bytes()); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    c.extend_from_slice(&[0u8; 32]); // compressorname
    c.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    c.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1

    // av1C box: if extradata starts with the av1C marker byte (0x81),
    // it's a full AV1CodecConfigurationRecord (from rav1e's
    // container_sequence_header). Otherwise it's raw configOBUs
    // (from the demuxer, which strips the 4-byte header), and we
    // prepend default header bytes for 8-bit 420p Profile 0.
    if !track.extradata.is_empty() {
        let av1c_content = if track.extradata.len() >= 4 && track.extradata[0] == 0x81 {
            // Already a full AV1CodecConfigurationRecord
            track.extradata.clone()
        } else {
            // Raw configOBUs — prepend av1C header for 8-bit 420p Profile 0
            let mut buf = Vec::with_capacity(4 + track.extradata.len());
            buf.extend_from_slice(&[0x81, 0x04, 0x0C, 0x00]);
            buf.extend_from_slice(&track.extradata);
            buf
        };
        c.extend_from_slice(&mp4_box(b"av1C", &av1c_content));
    }
    if let Some(colr) = write_colr(track) {
        c.extend_from_slice(&colr);
    }

    mp4_box(b"av01", &c)
}

/// Opus sample entry (`Opus`) with a `dOps` OpusSpecificBox, per FFmpeg's
/// `mov_write_dops_tag()` in movenc.c.
///
/// The extradata is an Ogg OpusHead of at least 19 bytes: the `OpusHead`
/// magic, version, channel count, pre-skip, input sample rate, output gain
/// and mapping family, plus an optional channel mapping table. dOps stores
/// the same fields in big-endian order, followed by the channel mapping
/// table when the family is nonzero. It is written as a plain box whose
/// first payload byte is the version, so the demuxer's `parse_opus_entry`
/// reads it back directly.
fn write_opus_entry(track: &TrackState) -> Vec<u8> {
    let extradata = &track.extradata;
    // OpusHead layout:
    // [0..8]  = "OpusHead" magic
    // [8]     = version (1)
    // [9]     = channel count
    // [10..12]= pre-skip (LE u16, samples)
    // [12..16]= input sample rate (LE u32, Hz)
    // [16..18]= output gain (LE i16, dB * 256)
    // [18]    = mapping family
    // [19..]  = channel mapping table (2 + channels bytes when family != 0)
    let channels = extradata[9].max(1);
    let pre_skip = u16::from_le_bytes([extradata[10], extradata[11]]);
    let input_rate =
        u32::from_le_bytes([extradata[12], extradata[13], extradata[14], extradata[15]]);
    let output_gain = i16::from_le_bytes([extradata[16], extradata[17]]);
    let mapping_family = extradata[18];

    // Build the dOps payload. The oxmpeg demuxer's parse_opus_entry reads
    // version + channels as plain bytes, pre-skip/input-rate/gain as
    // little-endian (matching the Ogg OpusHead layout), then the mapping
    // family. FFmpeg's mov_write_dops_tag() stores these same fields
    // little-endian in a big-endian container; follow that so the demuxer
    // can reconstruct the OpusHead verbatim.
    let mut dops = Vec::with_capacity(11 + 2 + channels as usize);
    dops.push(0); // version
    dops.push(channels);
    dops.extend_from_slice(&pre_skip.to_le_bytes());
    dops.extend_from_slice(&input_rate.to_le_bytes());
    dops.extend_from_slice(&output_gain.to_le_bytes());
    dops.push(mapping_family);
    if mapping_family != 0 {
        let table_start = 19usize;
        let table_len = 2 + channels as usize;
        if extradata.len() >= table_start + table_len {
            dops.extend_from_slice(&extradata[table_start..table_start + table_len]);
        }
    }

    let mut c = Vec::with_capacity(28 + dops.len());
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&(channels as u16).to_be_bytes()); // channel count
    c.extend_from_slice(&16u16.to_be_bytes()); // sample_size = 16
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    // sample_rate in 16.16 fixed point (Opus is decoded at 48 kHz)
    c.extend_from_slice(&(track.sample_rate.min(65535) << 16).to_be_bytes());

    c.extend_from_slice(&mp4_box(b"dOps", &dops));

    mp4_box(b"Opus", &c)
}

fn write_vp09_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(86 + track.extradata.len());

    // Reserved 6 bytes
    c.extend_from_slice(&[0u8; 6]);
    // data_reference_index = 1
    c.extend_from_slice(&1u16.to_be_bytes());
    // pre_defined = 0
    c.extend_from_slice(&0u16.to_be_bytes());
    // reserved = 0
    c.extend_from_slice(&0u16.to_be_bytes());
    // pre_defined = 12 bytes of zeros
    c.extend_from_slice(&[0u8; 12]);
    // width and height
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    // horiz resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    // vert resolution 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    // reserved 4 bytes
    c.extend_from_slice(&0u32.to_be_bytes());
    // frame_count = 1
    c.extend_from_slice(&1u16.to_be_bytes());
    // compressor name = 32 bytes of zeros
    c.extend_from_slice(&[0u8; 32]);
    // depth = 24
    c.extend_from_slice(&0x0018u16.to_be_bytes());
    // pre_defined = -1 (i16)
    c.extend_from_slice(&(-1i16).to_be_bytes());

    // If we have extradata (VP9 sequence header), write vpcC box
    if !track.extradata.is_empty() {
        // For simplicity, we write the extradata directly as the vpcC payload.
        // In a full implementation, we would parse the VP9 sequence header
        // and fill a VPCC struct, but for now this placeholder should suffice.
        c.extend_from_slice(&mp4_box(b"vpcC", &track.extradata));
    }

    // Write the vp09 box
    mp4_box(b"vp09", &c)
}

fn write_f_la_c_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(36 + 64);

    // Reserved 6 bytes
    c.extend_from_slice(&[0u8; 6]);
    // data_reference_index = 1
    c.extend_from_slice(&1u16.to_be_bytes());
    // Reserved 8 bytes
    c.extend_from_slice(&[0u8; 8]);
    // Channel count
    c.extend_from_slice(&track.channels.to_be_bytes());
    // Sample size = 16 (FLAC typically 16-bit)
    c.extend_from_slice(&16u16.to_be_bytes());
    // Pre_defined = 0
    c.extend_from_slice(&0u16.to_be_bytes());
    // Reserved = 0
    c.extend_from_slice(&0u16.to_be_bytes());
    // Sample rate in 16.16 fixed point
    c.extend_from_slice(&(track.sample_rate.min(65535) << 16).to_be_bytes());

    // dfLa box (child) containing FLAC STREAMINFO extradata
    // dfLa box format:
    //   size (u32) = total size of box (including header)
    //   version (u8) = 0
    //   flags (u8) = 0
    //   length (u32) = length of STREAMINFO data (34 bytes)
    //   data (variable) = FLAC STREAMINFO block (34 bytes)
    let df_la_data = &track.extradata;
    let df_la_len = df_la_data.len(); // expected 34 for STREAMINFO
    let df_la_box_size = 10 + df_la_len; // 4 (size) + 1 (version) + 1 (flags) + 4 (length) + data

    // Write dfLa box header
    c.extend_from_slice(&df_la_box_size.to_be_bytes()); // size
    c.extend_from_slice(&[0u8]); // version
    c.extend_from_slice(&[0u8]); // flags
    c.extend_from_slice(&df_la_len.to_be_bytes()); // length
    c.extend_from_slice(df_la_data); // data (STREAMINFO)

    // Write the fLaC box
    mp4_box(b"fLaC", &c)
}

/// mp4a sample entry for AAC.
fn write_mp4a_entry(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(36 + 64);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&track.channels.to_be_bytes());
    c.extend_from_slice(&16u16.to_be_bytes()); // sample_size = 16
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    // sample_rate in 16.16 fixed point (cap at 65535 to avoid overflow)
    c.extend_from_slice(&(track.sample_rate.min(65535) << 16).to_be_bytes());

    // esds box
    c.extend_from_slice(&write_esds(track));

    mp4_box(b"mp4a", &c)
}

/// Generic audio sample entry (for PCM codecs in MP4 — twos/sowt/lpcm).
fn write_generic_audio_entry(track: &TrackState) -> Vec<u8> {
    // Use 'twos' for big-endian PCM, 'sowt' for little-endian, 'fl32'/'fl64' by bit depth
    let tag = match track.codec_id {
        CodecId::PcmS16be | CodecId::PcmS24be | CodecId::PcmS32be => b"twos",
        CodecId::PcmS16le | CodecId::PcmS24le | CodecId::PcmS32le => b"sowt",
        CodecId::PcmF32le | CodecId::PcmF32be => b"fl32",
        CodecId::PcmF64le | CodecId::PcmF64be => b"fl64",
        _ => b"twos", // fallback
    };

    let mut c = Vec::with_capacity(28);
    c.extend_from_slice(&[0u8; 6]); // reserved
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&track.channels.to_be_bytes());
    c.extend_from_slice(&track.bits_per_sample.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    // sample_rate in 16.16 fixed point (cap at 65535 to avoid overflow)
    c.extend_from_slice(&(track.sample_rate.min(65535) << 16).to_be_bytes());

    mp4_box(tag, &c)
}

// ---------------------------------------------------------------------------
// MPEG-4 descriptor helpers (for AAC esds)
// ---------------------------------------------------------------------------

/// Build an esds full box containing the ES_Descriptor for AAC.
fn write_esds(track: &TrackState) -> Vec<u8> {
    let es_descriptor = build_es_descriptor(track);
    full_box(b"esds", 0, 0, &es_descriptor)
}

/// Write a descriptor tag + 4-byte length prefix (matching FFmpeg's encoding).
fn write_descriptor(tag: u8, content: &[u8]) -> Vec<u8> {
    let len = content.len();
    let mut buf = Vec::with_capacity(5 + len);
    buf.push(tag);
    // 4-byte variable-length encoding (matches FFmpeg)
    buf.push(((len >> 21) & 0x7F) as u8 | 0x80);
    buf.push(((len >> 14) & 0x7F) as u8 | 0x80);
    buf.push(((len >> 7) & 0x7F) as u8 | 0x80);
    buf.push((len & 0x7F) as u8);
    buf.extend_from_slice(content);
    buf
}

fn build_es_descriptor(track: &TrackState) -> Vec<u8> {
    // DecoderSpecificInfo (tag 0x05) — AudioSpecificConfig
    let dec_specific = write_descriptor(0x05, &track.extradata);

    // DecoderConfigDescriptor (tag 0x04)
    let mut dec_config_content = Vec::with_capacity(13 + dec_specific.len());
    dec_config_content.push(0x40); // objectTypeIndication = Audio ISO/IEC 14496-3
    dec_config_content.push(0x15); // streamType = AudioStream(5) << 2 | upstream(0) << 1 | reserved(1)
    dec_config_content.extend_from_slice(&[0u8; 3]); // bufferSizeDB (24-bit)
    let max_bitrate = if track.bit_rate > 0 {
        track.bit_rate as u32
    } else {
        0
    };
    dec_config_content.extend_from_slice(&max_bitrate.to_be_bytes());
    dec_config_content.extend_from_slice(&max_bitrate.to_be_bytes()); // avg = max
    dec_config_content.extend_from_slice(&dec_specific);
    let dec_config = write_descriptor(0x04, &dec_config_content);

    // SLConfigDescriptor (tag 0x06)
    let sl_config = write_descriptor(0x06, &[0x02]); // predefined = 2

    // ES_Descriptor (tag 0x03)
    let mut es_content = Vec::with_capacity(3 + dec_config.len() + sl_config.len());
    es_content.extend_from_slice(&0u16.to_be_bytes()); // ES_ID
    es_content.push(0x00); // flags (no streamDependence, no URL, no OCRstream)
    es_content.extend_from_slice(&dec_config);
    es_content.extend_from_slice(&sl_config);
    write_descriptor(0x03, &es_content)
}

// ---------------------------------------------------------------------------
// Fragmented output (mvex/moof)
//
// Mirrors FFmpeg's mov_write_mvex_tag(), mov_write_moof_tag_internal(),
// mov_write_traf_tag(), mov_write_tfhd_tag(), mov_write_tfdt_tag() and
// mov_write_trun_tag() in movenc.c.
// ---------------------------------------------------------------------------

/// One buffered sample of a fragment (FFmpeg's `MOVIentry`).
pub struct FragSample {
    pub data: Vec<u8>,
    pub dts: i64,
    pub duration: u32,
    /// Composition offset (PTS - DTS).
    pub cts: i32,
    pub is_key: bool,
}

// tfhd flags (ISO 14496-12 8.8.7.1, MOV_TFHD_* in isom.h).
const TFHD_BASE_DATA_OFFSET: u32 = 0x000001;
const TFHD_DEFAULT_DURATION: u32 = 0x000008;
const TFHD_DEFAULT_SIZE: u32 = 0x000010;
const TFHD_DEFAULT_FLAGS: u32 = 0x000020;
const TFHD_DEFAULT_BASE_IS_MOOF: u32 = 0x020000;

// trun flags (ISO 14496-12 8.8.8.1, MOV_TRUN_* in isom.h).
const TRUN_DATA_OFFSET: u32 = 0x000001;
const TRUN_FIRST_SAMPLE_FLAGS: u32 = 0x000004;
const TRUN_SAMPLE_DURATION: u32 = 0x000100;
const TRUN_SAMPLE_SIZE: u32 = 0x000200;
const TRUN_SAMPLE_FLAGS: u32 = 0x000400;
const TRUN_SAMPLE_CTS: u32 = 0x000800;

// Sample flags (MOV_FRAG_SAMPLE_FLAG_* in isom.h).
const FRAG_SAMPLE_FLAG_IS_NON_SYNC: u32 = 0x0001_0000;
const FRAG_SAMPLE_FLAG_DEPENDS_YES: u32 = 0x0100_0000;
const FRAG_SAMPLE_FLAG_DEPENDS_NO: u32 = 0x0200_0000;

/// Sample flags for one sample (`get_sample_flags()` in movenc.c).
fn frag_sample_flags(is_key: bool) -> u32 {
    if is_key {
        FRAG_SAMPLE_FLAG_DEPENDS_NO
    } else {
        FRAG_SAMPLE_FLAG_DEPENDS_YES | FRAG_SAMPLE_FLAG_IS_NON_SYNC
    }
}

/// Track extends box (`mov_write_trex_tag()`).
fn write_trex(track_id: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(24);
    c.extend_from_slice(&track_id.to_be_bytes());
    c.extend_from_slice(&1u32.to_be_bytes()); // default sample description index
    c.extend_from_slice(&0u32.to_be_bytes()); // default sample duration
    c.extend_from_slice(&0u32.to_be_bytes()); // default sample size
    c.extend_from_slice(&0u32.to_be_bytes()); // default sample flags
    full_box(b"trex", 0, 0, &c)
}

/// Movie extends box (`mov_write_mvex_tag()`).
fn write_mvex(tracks: &[TrackState]) -> Vec<u8> {
    let mut c = Vec::new();
    for i in 0..tracks.len() {
        c.extend_from_slice(&write_trex(i as u32 + 1));
    }
    mp4_box(b"mvex", &c)
}

/// Movie fragment header (`mov_write_mfhd_tag()`).
fn write_mfhd(sequence_number: u32) -> Vec<u8> {
    full_box(b"mfhd", 0, 0, &sequence_number.to_be_bytes())
}

/// Most fragment references one `sidx` can hold: `reference_count` is a
/// 16-bit field (ISO 14496-12 8.16.3).
const MAX_SIDX_ENTRIES: usize = u16::MAX as usize;

/// Build the `sidx` segment index boxes for fragmented output
/// (`mov_write_sidx_tag()` in movenc.c).
///
/// One index is written per track that has fragments, each listing every
/// fragment of that track (version 1, 64-bit times). `header_pos` is the file
/// offset where the boxes will be written, just past the initial `moov`; the
/// caller shifts the fragments forward by the total index size afterwards, so
/// `first_offset` is computed against the final layout. A track with more
/// fragments than `reference_count` can hold gets several consecutive
/// indexes.
pub fn write_sidx_boxes(tracks: &[TrackState], header_pos: u64) -> Vec<Vec<u8>> {
    struct Chunk<'a> {
        track_id: u32,
        timescale: u32,
        infos: &'a [FragInfo],
    }

    let mut chunks = Vec::new();
    for (i, track) in tracks.iter().enumerate() {
        for infos in track.frag_infos.chunks(MAX_SIDX_ENTRIES) {
            chunks.push(Chunk {
                track_id: i as u32 + 1,
                timescale: track.timescale,
                infos,
            });
        }
    }

    // Box size: 12 (header, version/flags) + 4 reference_ID + 4 timescale
    // + 8 earliest_presentation_time + 8 first_offset + 2 reserved
    // + 2 reference_count, then 12 bytes per entry.
    let sizes: Vec<u64> = chunks
        .iter()
        .map(|c| 40 + 12 * c.infos.len() as u64)
        .collect();
    let total: u64 = sizes.iter().sum();

    let mut boxes = Vec::with_capacity(chunks.len());
    let mut pos = header_pos;
    for (chunk, &size) in chunks.iter().zip(&sizes) {
        // first_offset is the distance from the byte after this box to the
        // first referenced moof (ISO 14496-12 8.16.3). The fragments move
        // forward by `total` when the indexes are inserted.
        let first_moof = chunk.infos[0].moof_offset + total;
        let first_offset = first_moof.saturating_sub(pos + size);

        let mut c = Vec::with_capacity(28 + 12 * chunk.infos.len());
        c.extend_from_slice(&chunk.track_id.to_be_bytes());
        c.extend_from_slice(&chunk.timescale.to_be_bytes());
        c.extend_from_slice(&(chunk.infos[0].time.max(0) as u64).to_be_bytes());
        c.extend_from_slice(&first_offset.to_be_bytes());
        c.extend_from_slice(&0u16.to_be_bytes()); // reserved
        c.extend_from_slice(&(chunk.infos.len() as u16).to_be_bytes());
        for info in chunk.infos {
            // reference_type 0 (media) | referenced_size. The 31-bit mask
            // matches movenc.c, which truncates oversized fragments.
            c.extend_from_slice(&((info.size & 0x7FFF_FFFF) as u32).to_be_bytes());
            c.extend_from_slice(&(info.duration.min(u32::MAX as u64) as u32).to_be_bytes());
            // starts_with_SAP | SAP_type (0 = unknown) | SAP_delta_time.
            let sap = if info.starts_with_sap {
                0x8000_0000u32
            } else {
                0
            };
            c.extend_from_slice(&sap.to_be_bytes());
        }
        boxes.push(full_box(b"sidx", 1, 0, &c));
        pos += size;
    }
    boxes
}

/// Build one `moof` for the samples buffered in `tracks`.
///
/// `base_data_offset` is the file position of the moof start and `moof_size`
/// its final size. The caller measures the size with a first pass, exactly like
/// `mov_write_moof_tag()`: every `trun` data offset points past the moof at the
/// matching `mdat` payload, and the moof size is fixed-width so the second pass
/// is stable.
pub fn write_moof(
    sequence_number: u32,
    tracks: &[TrackState],
    base_data_offset: u64,
    default_base_moof: bool,
    moof_size: u64,
) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_mfhd(sequence_number));
    // Track payloads are laid out in track order inside the shared mdat.
    let mut data_offset = moof_size + 8; // past the moof and the mdat header
    for (i, track) in tracks.iter().enumerate() {
        if track.frag_samples.is_empty() {
            continue;
        }
        content.extend_from_slice(&write_traf(
            track,
            i as u32 + 1,
            base_data_offset,
            default_base_moof,
            data_offset,
        ));
        data_offset += track
            .frag_samples
            .iter()
            .map(|s| s.data.len() as u64)
            .sum::<u64>();
    }
    mp4_box(b"moof", &content)
}

/// Per-sample fields of a `trun`, resolved once so the `tfhd` writer knows
/// which defaults the run can never read.
struct TrunLayout {
    flags: u32,
    version: u8,
}

impl TrunLayout {
    /// Decide the `trun` flag word (`mov_write_trun_tag()` in movenc.c): a
    /// per-sample table is written only when some sample differs from the
    /// `tfhd` default, and a table that would only serve the first sample is
    /// replaced by `first_sample_flags`.
    fn new(
        samples: &[FragSample],
        default_duration: u32,
        default_size: u32,
        default_flags: u32,
    ) -> Self {
        let mut flags = TRUN_DATA_OFFSET;
        for (i, sample) in samples.iter().enumerate() {
            if sample.duration != default_duration {
                flags |= TRUN_SAMPLE_DURATION;
            }
            if sample.data.len() as u32 != default_size {
                flags |= TRUN_SAMPLE_SIZE;
            }
            if i > 0 && frag_sample_flags(sample.is_key) != default_flags {
                flags |= TRUN_SAMPLE_FLAGS;
            }
        }
        if flags & TRUN_SAMPLE_FLAGS == 0 && frag_sample_flags(samples[0].is_key) != default_flags {
            flags |= TRUN_FIRST_SAMPLE_FLAGS;
        }
        if samples.iter().any(|s| s.cts != 0) {
            flags |= TRUN_SAMPLE_CTS;
        }
        // Version 1 carries signed composition offsets (negative CTS).
        let version = if samples.iter().any(|s| s.cts < 0) {
            1
        } else {
            0
        };
        Self { flags, version }
    }

    /// `tfhd` default fields that still reach a sample. A default shadowed by
    /// a per-sample table is dead weight and is omitted: the trun value wins
    /// for every sample (ISO 14496-12 8.8.7.1 / 8.8.8.1). The first-sample
    /// flags entry does not shadow the default, because the remaining samples
    /// still fall back to it.
    fn needed_tfhd_defaults(&self) -> u32 {
        let mut flags = 0;
        if self.flags & TRUN_SAMPLE_DURATION == 0 {
            flags |= TFHD_DEFAULT_DURATION;
        }
        if self.flags & TRUN_SAMPLE_SIZE == 0 {
            flags |= TFHD_DEFAULT_SIZE;
        }
        if self.flags & TRUN_SAMPLE_FLAGS == 0 {
            flags |= TFHD_DEFAULT_FLAGS;
        }
        flags
    }
}

/// Track fragment (`mov_write_traf_tag()`).
fn write_traf(
    track: &TrackState,
    track_id: u32,
    base_data_offset: u64,
    default_base_moof: bool,
    data_offset: u64,
) -> Vec<u8> {
    let samples = &track.frag_samples;
    let default_duration = samples[0].duration;
    let default_size = samples[0].data.len() as u32;
    // Set the default flags from the second sample, if available; the first
    // sample can be signalled separately in the trun (mov_write_tfhd_tag).
    // A lone sample becomes its own default, so the trun needs neither a
    // per-sample flags table nor a first-sample entry for it.
    let default_flags = if samples.len() > 1 {
        frag_sample_flags(samples[1].is_key)
    } else {
        frag_sample_flags(samples[0].is_key)
    };
    let trun = TrunLayout::new(samples, default_duration, default_size, default_flags);

    let mut content = Vec::new();
    content.extend_from_slice(&write_tfhd(
        track_id,
        base_data_offset,
        default_base_moof,
        trun.needed_tfhd_defaults(),
        default_duration,
        default_size,
        default_flags,
    ));
    let start_dts = track.start_dts.unwrap_or(samples[0].dts);
    content.extend_from_slice(&write_tfdt(samples[0].dts - start_dts));
    content.extend_from_slice(&write_trun(samples, &trun, data_offset));
    mp4_box(b"traf", &content)
}

/// Track fragment header (`mov_write_tfhd_tag()`).
///
/// `default_fields` selects which of the three defaults go into the box;
/// values not selected are not written (the matching trun table carries them).
fn write_tfhd(
    track_id: u32,
    base_data_offset: u64,
    default_base_moof: bool,
    default_fields: u32,
    default_duration: u32,
    default_size: u32,
    default_flags: u32,
) -> Vec<u8> {
    let mut flags = default_fields;
    if default_base_moof {
        flags |= TFHD_DEFAULT_BASE_IS_MOOF;
    } else {
        flags |= TFHD_BASE_DATA_OFFSET;
    }
    let mut c = Vec::with_capacity(28);
    c.extend_from_slice(&track_id.to_be_bytes());
    if !default_base_moof {
        c.extend_from_slice(&base_data_offset.to_be_bytes());
    }
    if flags & TFHD_DEFAULT_DURATION != 0 {
        c.extend_from_slice(&default_duration.to_be_bytes());
    }
    if flags & TFHD_DEFAULT_SIZE != 0 {
        c.extend_from_slice(&default_size.to_be_bytes());
    }
    if flags & TFHD_DEFAULT_FLAGS != 0 {
        c.extend_from_slice(&default_flags.to_be_bytes());
    }
    full_box(b"tfhd", 0, flags, &c)
}

/// Track fragment decode time (`mov_write_tfdt_tag()`).
fn write_tfdt(base_media_decode_time: i64) -> Vec<u8> {
    let time = base_media_decode_time.max(0) as u64;
    full_box(b"tfdt", 1, 0, &time.to_be_bytes())
}

/// Track fragment run (`mov_write_trun_tag()`).
fn write_trun(samples: &[FragSample], layout: &TrunLayout, data_offset: u64) -> Vec<u8> {
    let flags = layout.flags;
    let mut c = Vec::new();
    c.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    c.extend_from_slice(&(data_offset as u32).to_be_bytes());
    if flags & TRUN_FIRST_SAMPLE_FLAGS != 0 {
        c.extend_from_slice(&frag_sample_flags(samples[0].is_key).to_be_bytes());
    }
    for sample in samples {
        if flags & TRUN_SAMPLE_DURATION != 0 {
            c.extend_from_slice(&sample.duration.to_be_bytes());
        }
        if flags & TRUN_SAMPLE_SIZE != 0 {
            c.extend_from_slice(&(sample.data.len() as u32).to_be_bytes());
        }
        if flags & TRUN_SAMPLE_FLAGS != 0 {
            c.extend_from_slice(&frag_sample_flags(sample.is_key).to_be_bytes());
        }
        if flags & TRUN_SAMPLE_CTS != 0 {
            c.extend_from_slice(&(sample.cts as u32).to_be_bytes());
        }
    }
    full_box(b"trun", layout.version, flags, &c)
}

/// Track fragment random access (`mov_write_tfra_tag()` in movenc.c).
///
/// Version 1 carries 64-bit times and offsets. `field_length` is zero, so the
/// traf, trun and sample numbers are one byte each; every fragment written by
/// this muxer has exactly one traf, one trun and starts at its first sample.
fn write_tfra(track_id: u32, infos: &[FragInfo]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + 19 * infos.len());
    c.extend_from_slice(&track_id.to_be_bytes());
    c.extend_from_slice(&0u32.to_be_bytes()); // traf/trun/sample num lengths
    c.extend_from_slice(&(infos.len() as u32).to_be_bytes());
    for info in infos {
        // Earliest presentation time of the fragment, the same value the
        // sidx carries; negative times were trimmed by an edit list.
        c.extend_from_slice(&(info.time.max(0) as u64).to_be_bytes());
        c.extend_from_slice(&info.moof_offset.to_be_bytes());
        c.push(1); // traf number
        c.push(1); // trun number
        c.push(1); // sample number
    }
    full_box(b"tfra", 1, 0, &c)
}

/// Movie fragment random access offset (`mov_write_mfro_tag()`).
fn write_mfro(mfra_size: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    c.extend_from_slice(&mfra_size.to_be_bytes());
    mp4_box(b"mfro", &c)
}

/// Build the `mfra` movie fragment random access box for fragmented output
/// (`mov_write_mfra_tag()` in movenc.c).
///
/// One `tfra` per track with fragments maps each fragment's earliest
/// presentation time to its `moof` offset, and `mfro` stores the total size of
/// the box so a reader can find it from the end of the file.
pub fn write_mfra(tracks: &[TrackState]) -> Vec<u8> {
    let mut content = Vec::new();
    for (i, track) in tracks.iter().enumerate() {
        if !track.frag_infos.is_empty() {
            content.extend_from_slice(&write_tfra(i as u32 + 1, &track.frag_infos));
        }
    }
    let mfra_size = (8 + content.len() + 16) as u32;
    content.extend_from_slice(&write_mfro(mfra_size));
    mp4_box(b"mfra", &content)
}

// ---------------------------------------------------------------------------
// Run-length encoding helpers
// ---------------------------------------------------------------------------

fn rle_encode(values: &[u32]) -> Vec<(u32, u32)> {
    let mut entries = Vec::new();
    if values.is_empty() {
        return entries;
    }
    let mut count = 1u32;
    let mut current = values[0];
    for &v in &values[1..] {
        if v == current {
            count += 1;
        } else {
            entries.push((count, current));
            current = v;
            count = 1;
        }
    }
    entries.push((count, current));
    entries
}

fn rle_encode_i32(values: &[i32]) -> Vec<(u32, i32)> {
    let mut entries = Vec::new();
    if values.is_empty() {
        return entries;
    }
    let mut count = 1u32;
    let mut current = values[0];
    for &v in &values[1..] {
        if v == current {
            count += 1;
        } else {
            entries.push((count, current));
            current = v;
            count = 1;
        }
    }
    entries.push((count, current));
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::frame::ColorRange;

    fn titled(id: i64, start: i64, title: &str) -> Chapter {
        let mut chapter = Chapter::new(id, Rational::new(1, 1000), start, start + 1000);
        chapter.set_title(title);
        chapter
    }

    /// Byte layout must match FFmpeg's mov_write_chpl_tag():
    /// version 1 full box, unknown u32, count u8, then start u64 + len u8 + title.
    #[test]
    fn chpl_matches_ffmpeg_layout() {
        let chpl = write_chpl(&[titled(0, 0, "Intro"), titled(1, 1_000, "Middle")]);
        assert_eq!(&chpl[4..8], b"chpl");
        assert_eq!(&chpl[8..12], &[0x01, 0, 0, 0]); // version 1, flags 0
        assert_eq!(&chpl[12..16], &[0, 0, 0, 0]); // unknown
        assert_eq!(chpl[16], 2); // chapter count

        // First chapter: 0 in 1/10_000_000 units, 5-byte title.
        assert_eq!(&chpl[17..25], &0u64.to_be_bytes());
        assert_eq!(chpl[25], 5);
        assert_eq!(&chpl[26..31], b"Intro");
        // Second chapter: 1s rescaled from 1/1000 to 1/10_000_000.
        assert_eq!(&chpl[31..39], &10_000_000u64.to_be_bytes());
        assert_eq!(chpl[39], 6);
        assert_eq!(&chpl[40..46], b"Middle");
        assert_eq!(chpl.len(), 46);
    }

    /// edts/elst bytes must match FFmpeg's mov_write_edts_tag() for the same
    /// edit. Reference bytes come from FFmpeg 6.1 encoding 1 s of 48 kHz AAC
    /// (`ffmpeg -f lavfi -i sine=sample_rate=48000:duration=1 -c:a aac ref.m4a`):
    /// 48 frames of 1024 samples (media duration 49152), 1024 priming samples
    /// and 128 padding samples trimmed, movie timescale 48000.
    #[test]
    fn edts_matches_ffmpeg_elst_layout() {
        let track = TrackState {
            stream_index: 0,
            codec_id: CodecId::Aac,
            media_type: MediaType::Audio,
            timescale: 48_000,
            width: 0,
            height: 0,
            color_range: oxmpeg_core::frame::ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_rate: 48_000,
            channels: 1,
            bits_per_sample: 16,
            bit_rate: 128_000,
            extradata: vec![0x11, 0x90],
            language: None,
            title: None,
            creation_time: 0,
            sample_count: 48,
            sample_sizes: vec![100; 48],
            sample_durations: vec![1024; 48],
            chunk_offsets: (0..48).map(|i| 100 + i * 100).collect(),
            sync_samples: vec![1],
            cts_offsets: vec![0; 48],
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts: 49_152,
            edit_trim_start: 1_024,
            edit_trim_end: 128,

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

        let edts = write_edts(&track, 48_000, false);
        #[rustfmt::skip]
        let expected: [u8; 36] = [
            0x00, 0x00, 0x00, 0x24, b'e', b'd', b't', b's',
            0x00, 0x00, 0x00, 0x1c, b'e', b'l', b's', b't',
            0x00, 0x00, 0x00, 0x00, // version 0, flags 0
            0x00, 0x00, 0x00, 0x01, // entry_count
            0x00, 0x00, 0xbb, 0x80, // segment duration 48000 (movie timescale)
            0x00, 0x00, 0x04, 0x00, // media time 1024 (track timescale)
            0x00, 0x01, 0x00, 0x00, // media rate 1.0
        ];
        assert_eq!(edts, expected);
    }

    /// Byte layout must match FFmpeg's mov_write_udta_tag(): udta > meta
    /// (version/flags 0) > hdlr (mdir/appl) > ilst > ©nam > data (UTF-8).
    #[test]
    fn itunes_ilst_matches_ffmpeg_layout() {
        let mut metadata = Metadata::new();
        metadata.set("title", "T");
        let udta = write_udta(&[], &metadata, false, &[]);

        assert_eq!(udta.len(), 86);
        assert_eq!(&udta[0..4], &86u32.to_be_bytes());
        assert_eq!(&udta[4..8], b"udta");
        assert_eq!(&udta[8..12], &78u32.to_be_bytes());
        assert_eq!(&udta[12..16], b"meta");
        assert_eq!(&udta[16..20], &[0u8; 4]); // version + flags
        assert_eq!(&udta[20..24], &33u32.to_be_bytes());
        assert_eq!(&udta[24..28], b"hdlr");
        assert_eq!(&udta[36..40], b"mdir");
        assert_eq!(&udta[40..44], b"appl");
        assert_eq!(udta[52], 0);
        assert_eq!(&udta[53..57], &33u32.to_be_bytes());
        assert_eq!(&udta[57..61], b"ilst");
        assert_eq!(&udta[61..65], &25u32.to_be_bytes());
        assert_eq!(&udta[65..69], b"\xa9nam");
        assert_eq!(&udta[69..73], &17u32.to_be_bytes());
        assert_eq!(&udta[73..77], b"data");
        assert_eq!(&udta[77..81], &1u32.to_be_bytes()); // type = UTF-8
        assert_eq!(&udta[81..85], &0u32.to_be_bytes()); // locale
        assert_eq!(udta[85], b'T');
    }

    /// Byte layout must match FFmpeg's mov_write_meta_tag() with
    /// use_metadata_tags: udta > meta (version/flags 0) > hdlr (mdta) >
    /// keys (one entry per metadata key) > ilst > index > data (UTF-8).
    #[test]
    fn mdta_meta_matches_ffmpeg_layout() {
        let mut metadata = Metadata::new();
        metadata.set("abc", "X");
        let udta = write_udta(&[], &metadata, true, &[]);

        assert_eq!(udta.len(), 113);
        assert_eq!(&udta[0..4], &113u32.to_be_bytes());
        assert_eq!(&udta[4..8], b"udta");
        assert_eq!(&udta[8..12], &105u32.to_be_bytes());
        assert_eq!(&udta[12..16], b"meta");
        assert_eq!(&udta[16..20], &[0u8; 4]); // version + flags
        // hdlr: 33 bytes, handler_type mdta, three zero fields and a NUL.
        assert_eq!(&udta[20..24], &33u32.to_be_bytes());
        assert_eq!(&udta[24..28], b"hdlr");
        assert_eq!(&udta[36..40], b"mdta");
        assert_eq!(&udta[40..52], &[0u8; 12]);
        assert_eq!(udta[52], 0);
        // keys: version/flags, entry count, then (size, 'mdta', key).
        assert_eq!(&udta[53..57], &27u32.to_be_bytes());
        assert_eq!(&udta[57..61], b"keys");
        assert_eq!(&udta[61..65], &0u32.to_be_bytes()); // version + flags
        assert_eq!(&udta[65..69], &1u32.to_be_bytes()); // entry count
        assert_eq!(&udta[69..73], &11u32.to_be_bytes()); // key size
        assert_eq!(&udta[73..77], b"mdta");
        assert_eq!(&udta[77..80], b"abc");
        // ilst: one entry indexed 1, holding a UTF-8 data box.
        assert_eq!(&udta[80..84], &33u32.to_be_bytes());
        assert_eq!(&udta[84..88], b"ilst");
        assert_eq!(&udta[88..92], &25u32.to_be_bytes());
        assert_eq!(&udta[92..96], &1u32.to_be_bytes()); // key index
        assert_eq!(&udta[96..100], &17u32.to_be_bytes());
        assert_eq!(&udta[100..104], b"data");
        assert_eq!(&udta[104..108], &1u32.to_be_bytes()); // type = UTF-8
        assert_eq!(&udta[108..112], &0u32.to_be_bytes()); // locale
        assert_eq!(udta[112], b'X');
    }

    /// No mappable metadata and no chapters must not add a udta box, so the
    /// output stays byte-identical to the pre-metadata muxer.
    #[test]
    fn no_metadata_writes_no_udta() {
        assert!(write_udta(&[], &Metadata::new(), false, &[]).is_empty());
        let mut metadata = Metadata::new();
        metadata.set("encoder", "x"); // demux-only key, not written back
        assert!(write_udta(&[], &metadata, false, &[]).is_empty());
    }

    /// The fragmented edit list mirrors FFmpeg's `mov_write_edts_tag()` with
    /// `FF_MOV_FLAG_FRAGMENT`: the real edit has duration 0, a positive start
    /// delay adds a leading empty edit (`media_time` -1).
    #[test]
    fn fragmented_edts_matches_ffmpeg_layout() {
        let mut track = TrackState {
            stream_index: 0,
            codec_id: CodecId::Aac,
            media_type: MediaType::Audio,
            timescale: 44_100,
            width: 0,
            height: 0,
            sample_rate: 44_100,
            channels: 1,
            bits_per_sample: 16,
            bit_rate: 128_000,
            extradata: vec![0x11, 0x90],
            language: None,
            title: None,
            creation_time: 0,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_count: 3,
            sample_sizes: vec![100; 3],
            sample_durations: vec![1024; 3],
            chunk_offsets: (0..3).map(|i| 100 + i * 100).collect(),
            sync_samples: vec![1],
            cts_offsets: vec![0; 3],
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts: 3_072,
            edit_trim_start: 1_024,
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
            start_dts: Some(0),
            chapter_track: false,
            tmcd: None,
            attached_pic: false,
            cover_image: None,
        };

        // Encoder priming, no start delay: one open-ended edit at media time
        // 1024 (the AAC priming), exactly what FFmpeg writes for
        // `-movflags +frag_keyframe+delay_moov`.
        #[rustfmt::skip]
        let expected_priming: [u8; 36] = [
            0x00, 0x00, 0x00, 0x24, b'e', b'd', b't', b's',
            0x00, 0x00, 0x00, 0x1c, b'e', b'l', b's', b't',
            0x00, 0x00, 0x00, 0x00, // version 0, flags 0
            0x00, 0x00, 0x00, 0x01, // entry_count
            0x00, 0x00, 0x00, 0x00, // segment duration 0 (open ended)
            0x00, 0x00, 0x04, 0x00, // media time 1024 (track timescale)
            0x00, 0x01, 0x00, 0x00, // media rate 1.0
        ];
        assert_eq!(write_edts(&track, 1_000, true), expected_priming);

        // Positive start delay: an empty edit of 1 s (1000 in movie
        // timescale) followed by the open-ended real edit.
        track.start_dts = Some(44_100);
        track.edit_trim_start = 0;
        #[rustfmt::skip]
        let expected_delay: [u8; 48] = [
            0x00, 0x00, 0x00, 0x30, b'e', b'd', b't', b's',
            0x00, 0x00, 0x00, 0x28, b'e', b'l', b's', b't',
            0x00, 0x00, 0x00, 0x00, // version 0, flags 0
            0x00, 0x00, 0x00, 0x02, // entry_count
            0x00, 0x00, 0x03, 0xe8, // empty edit duration 1000 (movie timescale)
            0xff, 0xff, 0xff, 0xff, // media time -1 (empty edit)
            0x00, 0x01, 0x00, 0x00, // media rate 1.0
            0x00, 0x00, 0x00, 0x00, // real edit duration 0 (open ended)
            0x00, 0x00, 0x00, 0x00, // media time 0
            0x00, 0x01, 0x00, 0x00, // media rate 1.0
        ];
        assert_eq!(write_edts(&track, 1_000, true), expected_delay);
    }

    #[test]
    fn chpl_truncates_titles_without_splitting_utf8() {
        let mut chapter = titled(0, 0, "");
        chapter.set_title("é".repeat(200)); // 400 bytes, 2 per char
        let chpl = write_chpl(&[chapter]);
        let len = chpl[25] as usize;
        assert!(len <= 255);
        let title = std::str::from_utf8(&chpl[26..26 + len]).expect("title must stay valid UTF-8");
        assert!(title.chars().all(|c| c == 'é'));
        assert!(title.chars().count() < 200);
    }

    #[test]
    fn chpl_caps_the_chapter_count_at_255() {
        let chapters: Vec<Chapter> = (0..300).map(|i| titled(i, i * 1000, "x")).collect();
        let chpl = write_chpl(&chapters);
        assert_eq!(chpl[16], 255);
    }

    /// Chapter text track with the sample table a muxed file would have.
    fn chapter_track_state(sample_sizes: Vec<u32>, duration_ts: u64) -> TrackState {
        TrackState {
            stream_index: usize::MAX,
            codec_id: CodecId::SubText,
            media_type: MediaType::Subtitle,
            timescale: 1_000,
            width: 0,
            height: 0,
            color_range: oxmpeg_core::frame::ColorRange::Unspecified,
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
            sample_count: sample_sizes.len() as u32,
            sample_sizes,
            sample_durations: Vec::new(),
            chunk_offsets: Vec::new(),
            sync_samples: Vec::new(),
            cts_offsets: Vec::new(),
            has_cts: false,
            sample_disposable: Vec::new(),
            duration_ts,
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

    /// The chapter track's `text` sample entry must match FFmpeg byte for byte.
    /// Reference: FFmpeg 9.1 remuxing an MP4 with two chapters (titles "Intro"
    /// and "Second part", spans 1.5 s and 2.5 s at timescale 1000) via
    /// `ffmpeg -i in.mkv -c copy out.mp4`. The trailing `btrt` box is computed
    /// from the samples: 44 bytes * 8 * 1000 / 4000 = 88.
    #[test]
    fn chapter_text_entry_matches_ffmpeg_layout() {
        let track = chapter_track_state(vec![19, 25], 4_000);
        let entry = write_chapter_text_entry(&track);
        #[rustfmt::skip]
        let expected: [u8; 79] = [
            0x00, 0x00, 0x00, 0x4f, b't', b'e', b'x', b't', 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x0d, b'f', b't', b'a', b'b', 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x14, b'b',
            b't', b'r', b't', 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x58,
        ];
        assert_eq!(entry, expected);
    }

    /// Like FFmpeg's mov_write_btrt_tag(), the box is skipped when there is
    /// nothing to compute a bitrate from.
    #[test]
    fn chapter_text_entry_skips_empty_btrt() {
        let entry = write_chapter_text_entry(&chapter_track_state(Vec::new(), 0));
        assert_eq!(entry.len(), 59);
        assert!(!entry.windows(4).any(|w| w == b"btrt"));
        assert_eq!(&entry[0..4], &59u32.to_be_bytes());
        assert_eq!(&entry[4..8], b"text");
    }

    /// `gmhd` of the chapter track must match FFmpeg's mov_write_gmhd_tag()
    /// output: `gmin` (24 bytes) plus the verbatim text media info (44 bytes).
    #[test]
    fn chapter_gmhd_matches_ffmpeg_layout() {
        let gmhd = write_chapter_gmhd();
        #[rustfmt::skip]
        let expected: [u8; 76] = [
            0x00, 0x00, 0x00, 0x4c, b'g', b'm', b'h', b'd', 0x00, 0x00, 0x00, 0x18, b'g', b'm', b'i', b'n',
            0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x2c, b't', b'e', b'x', b't', 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
        ];
        assert_eq!(gmhd, expected);
    }

    fn be_u32(bytes: &[u8], off: usize) -> u32 {
        u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap())
    }

    fn be_u64(bytes: &[u8], off: usize) -> u64 {
        u64::from_be_bytes(bytes[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn creation_time_over_u32_forces_version1_mvhd_tkhd_mdhd() {
        // 2100-01-01T00:00:00Z is well past 2040 and > u32::MAX in 1904-epoch seconds.
        let creation: u64 = crate::boxes::QUICKTIME_EPOCH_OFFSET + 4_102_444_800;
        assert!(creation > u32::MAX as u64);

        let mvhd = write_mvhd(1000, 5000, 2, creation);
        assert_eq!(&mvhd[4..8], b"mvhd");
        assert_eq!(mvhd[8], 1, "mvhd version must be 1");
        assert_eq!(be_u64(&mvhd, 12), creation);
        assert_eq!(be_u64(&mvhd, 20), 0, "modification_time");
        assert_eq!(be_u32(&mvhd, 28), 1000, "timescale");
        assert_eq!(be_u64(&mvhd, 32), 5000, "duration");

        let track = TrackState {
            stream_index: 0,
            codec_id: CodecId::Aac,
            media_type: MediaType::Audio,
            timescale: 48_000,
            width: 0,
            height: 0,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            bit_rate: 128_000,
            extradata: vec![0x11, 0x90],
            language: None,
            title: None,
            creation_time: creation,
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
            tmcd: None,
            attached_pic: false,
            cover_image: None,
        };

        let tkhd = write_tkhd(&track, 1, 5000);
        assert_eq!(&tkhd[4..8], b"tkhd");
        assert_eq!(tkhd[8], 1, "tkhd version must be 1");
        assert_eq!(be_u64(&tkhd, 12), creation);
        assert_eq!(be_u64(&tkhd, 20), 0, "modification_time");
        assert_eq!(be_u32(&tkhd, 28), 1, "track_id");
        assert_eq!(be_u64(&tkhd, 36), 5000, "duration");

        let mdhd = write_mdhd(&track, false);
        assert_eq!(&mdhd[4..8], b"mdhd");
        assert_eq!(mdhd[8], 1, "mdhd version must be 1");
        assert_eq!(be_u64(&mdhd, 12), creation);
        assert_eq!(be_u64(&mdhd, 20), 0, "modification_time");
        assert_eq!(be_u32(&mdhd, 28), 48_000, "timescale");
        assert_eq!(be_u64(&mdhd, 32), 0, "duration");

        // Control: a value that fits in u32 keeps version 0.
        let small = crate::boxes::QUICKTIME_EPOCH_OFFSET + 1_705_314_600;
        let mvhd0 = write_mvhd(1000, 5000, 2, small);
        assert_eq!(mvhd0[8], 0, "mvhd version must stay 0 for u32-sized time");
        assert_eq!(be_u32(&mvhd0, 12), small as u32);
    }
}
