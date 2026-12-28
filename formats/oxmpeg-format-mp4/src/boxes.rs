// MP4 box (atom) reading utilities.
//
// Read-side counterpart to atoms.rs (write-side). Parses box headers and
// leaf boxes from a BufferedIo source.
//
// Reference: ISO 14496-12 (ISOBMFF), ISO 14496-14 (MP4 file format).

use oxmpeg_core::error::{Error, Result};
use oxmpeg_format::io::BufferedIo;

// ---------------------------------------------------------------------------
// Box header
// ---------------------------------------------------------------------------

/// Parsed box header.
#[derive(Debug, Clone)]
pub struct BoxHeader {
    pub box_type: [u8; 4],
    /// Total box size including header. 0 means "extends to EOF".
    pub size: u64,
    /// Header size: 8 for normal boxes, 16 for extended-size boxes.
    pub header_size: u8,
}

impl BoxHeader {
    /// Payload size (total size minus header). Returns None for "extends to EOF" boxes.
    pub fn payload_size(&self) -> Option<u64> {
        if self.size == 0 {
            None
        } else {
            Some(self.size.saturating_sub(self.header_size as u64))
        }
    }
}

/// Read a box header from the current position.
pub fn read_box_header(io: &mut BufferedIo) -> Result<BoxHeader> {
    let size32 = io.read_u32be()?;
    let mut box_type = [0u8; 4];
    io.read_exact(&mut box_type)?;

    let (size, header_size) = if size32 == 1 {
        // Extended size: next 8 bytes are the real size.
        let size64 = io.read_u64be()?;
        (size64, 16u8)
    } else if size32 == 0 {
        // Box extends to end of file.
        (0u64, 8u8)
    } else {
        (size32 as u64, 8u8)
    };

    // A box size covers its own header. Anything smaller is malformed and
    // would underflow the payload/seek arithmetic (FFmpeg rejects it too in
    // ff_mov_read_box_header()).
    if size != 0 && size < u64::from(header_size) {
        return Err(Error::InvalidData);
    }

    Ok(BoxHeader {
        box_type,
        size,
        header_size,
    })
}

/// Read a full box header (version + flags) and return (version, flags).
pub fn read_full_box_header(io: &mut BufferedIo) -> Result<(u8, u32)> {
    let version_flags = io.read_u32be()?;
    let version = (version_flags >> 24) as u8;
    let flags = version_flags & 0x00FF_FFFF;
    Ok((version, flags))
}

// ---------------------------------------------------------------------------
// Movie header (mvhd)
// ---------------------------------------------------------------------------

pub struct Mvhd {
    pub timescale: u32,
    pub duration: u64,
    /// `creation_time` in seconds since the QuickTime epoch (1904-01-01).
    pub creation_time: u64,
}

pub fn parse_mvhd(io: &mut BufferedIo) -> Result<Mvhd> {
    let (version, _flags) = read_full_box_header(io)?;
    let creation_time = if version == 1 {
        io.read_u64be()? // creation_time
    } else {
        u64::from(io.read_u32be()?) // creation_time
    };
    io.skip(if version == 1 { 8 } else { 4 })?; // modification_time
    let timescale = io.read_u32be()?;
    let duration = if version == 1 {
        io.read_u64be()?
    } else {
        u64::from(io.read_u32be()?)
    };
    Ok(Mvhd {
        timescale,
        duration,
        creation_time,
    })
}

// ---------------------------------------------------------------------------
// Chapter list (chpl) - Nero chapters inside moov/udta
// ---------------------------------------------------------------------------

/// One chapter of a `chpl` box: start time in 1/10_000_000 units and title.
pub struct ChplChapter {
    pub start: u64,
    pub title: String,
}

/// Parse a Nero `chpl` box payload (`mov_read_chpl()` in FFmpeg's mov.c).
///
/// Layout of the payload: version+flags (full box), then - for version 1 -
/// an unknown 32-bit field, a chapter count byte, and per chapter an 8-byte
/// start time (in 1/10_000_000 units), a title length byte and the title.
pub fn parse_chpl(io: &mut BufferedIo, payload_size: u64) -> Result<Vec<ChplChapter>> {
    let start_pos = io.tell()?;
    let end_pos = start_pos + payload_size;

    let (version, _flags) = read_full_box_header(io)?;
    if version != 0 {
        io.skip(4)?; // unknown
    }
    let nb_chapters = io.read_u8()?;

    let mut chapters = Vec::with_capacity(nb_chapters as usize);
    for _ in 0..nb_chapters {
        // Per chapter: 8-byte start + 1-byte length (+ title).
        if io.tell()? + 9 > end_pos {
            break;
        }
        let start = io.read_u64be()?;
        let str_len = io.read_u8()? as usize;
        // Clip the title to the box so a corrupt length cannot eat the next box.
        let remaining = (end_pos - io.tell()?) as usize;
        let title_len = str_len.min(remaining);
        let title = io.read_bytes(title_len)?;
        let title = String::from_utf8_lossy(&title).into_owned();
        chapters.push(ChplChapter { start, title });
    }

    Ok(chapters)
}

// ---------------------------------------------------------------------------
// Track header (tkhd)
// ---------------------------------------------------------------------------

pub struct Tkhd {
    pub track_id: u32,
    pub _duration: u64,
    /// Width in 16.16 fixed-point (shifted right by 16 to get pixels).
    pub width: u32,
    /// Height in 16.16 fixed-point (shifted right by 16 to get pixels).
    pub height: u32,
}

pub fn parse_tkhd(io: &mut BufferedIo) -> Result<Tkhd> {
    let (version, _flags) = read_full_box_header(io)?;
    let (track_id, duration) = if version == 1 {
        io.skip(8)?; // creation_time
        io.skip(8)?; // modification_time
        let track_id = io.read_u32be()?;
        io.skip(4)?; // reserved
        let duration = io.read_u64be()?;
        (track_id, duration)
    } else {
        io.skip(4)?; // creation_time
        io.skip(4)?; // modification_time
        let track_id = io.read_u32be()?;
        io.skip(4)?; // reserved
        let duration = io.read_u32be()? as u64;
        (track_id, duration)
    };
    io.skip(8)?; // reserved
    io.skip(2)?; // layer
    io.skip(2)?; // alternate_group
    io.skip(2)?; // volume
    io.skip(2)?; // reserved
    io.skip(36)?; // matrix
    let width_fp = io.read_u32be()?;
    let height_fp = io.read_u32be()?;
    Ok(Tkhd {
        track_id,
        _duration: duration,
        width: width_fp >> 16,
        height: height_fp >> 16,
    })
}

// ---------------------------------------------------------------------------
// Media header (mdhd)
// ---------------------------------------------------------------------------

pub struct Mdhd {
    pub timescale: u32,
    pub duration: u64,
    /// Raw 15-bit ISO 639-2/T language field (0x55C4 is "und").
    pub language: u16,
    /// `creation_time` in seconds since the QuickTime epoch (1904-01-01).
    pub creation_time: u64,
}

pub fn parse_mdhd(io: &mut BufferedIo) -> Result<Mdhd> {
    let (version, _flags) = read_full_box_header(io)?;
    let creation_time = if version == 1 {
        io.read_u64be()? // creation_time
    } else {
        u64::from(io.read_u32be()?) // creation_time
    };
    io.skip(if version == 1 { 8 } else { 4 })?; // modification_time
    let timescale = io.read_u32be()?;
    let duration = if version == 1 {
        io.read_u64be()?
    } else {
        u64::from(io.read_u32be()?)
    };
    let language = io.read_u16be()?;
    io.skip(2)?; // pre_defined
    Ok(Mdhd {
        timescale,
        duration,
        language,
        creation_time,
    })
}

/// Seconds between the QuickTime epoch (1904-01-01) and the Unix epoch
/// (1970-01-01). mvhd/mdhd `creation_time` values count seconds from 1904.
pub const QUICKTIME_EPOCH_OFFSET: u64 = 2_082_844_800;

/// Convert a 1904-epoch `creation_time` value to seconds since the Unix
/// epoch. Returns `None` when the raw value is 0 (unset), matching FFmpeg,
/// which only emits the tag for a non-zero `creation_time`.
pub fn creation_time_to_unix_seconds(raw: u64) -> Option<i64> {
    if raw == 0 {
        return None;
    }
    (raw as i64).checked_sub(QUICKTIME_EPOCH_OFFSET as i64)
}

/// `ff_dict_set_timestamp()`: store a `%Y-%m-%dT%H:%M:%S.%06dZ` timestamp
/// from whole seconds since the Unix epoch.
pub fn format_creation_time(secs: i64) -> String {
    // Howard Hinnant's `civil_from_days`.
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let h = rem / 3600;
    let mi = (rem % 3600) / 60;
    let s = rem % 60;
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.000000Z")
}

/// Parse `creation_time` metadata into seconds since the Unix epoch.
/// Accepts ISO-8601 (`YYYY-MM-DDTHH:MM:SS[Z|+HH[:MM]]`) and a plain integer
/// Unix timestamp. Returns `None` when the value cannot be parsed.
pub fn parse_creation_time_unix(value: &str) -> Option<i64> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    // ISO-8601: starts with a 4-digit year and a '-' date separator.
    if value.len() >= 19 && value.as_bytes().get(4) == Some(&b'-') {
        return parse_iso8601_unix(value);
    }
    let secs: i64 = value.parse().ok()?;
    Some(secs)
}

/// Parse `YYYY-MM-DDTHH:MM:SS[.frac][Z|(+|-)HH[:MM[:SS]]]` to seconds since
/// the Unix epoch.
fn parse_iso8601_unix(value: &str) -> Option<i64> {
    let bytes = value.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    let year: i64 = value.get(0..4)?.parse().ok()?;
    if bytes.get(4) != Some(&b'-') {
        return None;
    }
    let month: i64 = value.get(5..7)?.parse().ok()?;
    if bytes.get(7) != Some(&b'-') {
        return None;
    }
    let day: i64 = value.get(8..10)?.parse().ok()?;
    let sep = *bytes.get(10)?;
    if sep != b'T' && sep != b't' && sep != b' ' {
        return None;
    }
    let hour: i64 = value.get(11..13)?.parse().ok()?;
    if bytes.get(13) != Some(&b':') {
        return None;
    }
    let minute: i64 = value.get(14..16)?.parse().ok()?;
    if bytes.get(16) != Some(&b':') {
        return None;
    }
    let second: i64 = value.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let mut pos = 19usize;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
    }

    let mut tz_offset_secs: i64 = 0;
    if let Some(&b) = bytes.get(pos) {
        match b {
            b'Z' | b'z' => {
                pos += 1;
            }
            b'+' | b'-' => {
                let sign: i64 = if b == b'-' { -1 } else { 1 };
                pos += 1;
                let (tz_h, tz_m, consumed) = parse_tz_hm(&value[pos..])?;
                tz_offset_secs = sign * (tz_h * 3600 + tz_m * 60);
                pos += consumed;
            }
            _ if b.is_ascii_whitespace() => {}
            _ => return None,
        }
    }
    if !value[pos..].trim().is_empty() {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let day_secs = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + minute * 60 + second)?;
    let utc_secs = day_secs.checked_sub(tz_offset_secs)?;
    Some(utc_secs)
}

fn parse_tz_hm(tz: &str) -> Option<(i64, i64, usize)> {
    let bytes = tz.as_bytes();
    let (h, m, consumed) = if bytes.len() >= 5 && bytes[2] == b':' {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        let m: i64 = tz.get(3..5)?.parse().ok()?;
        let consumed =
            if bytes.len() >= 8 && bytes[5] == b':' && bytes[6..8].iter().all(u8::is_ascii_digit) {
                8
            } else {
                5
            };
        (h, m, consumed)
    } else if bytes.len() >= 4 && bytes[0..4].iter().all(u8::is_ascii_digit) {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        let m: i64 = tz.get(2..4)?.parse().ok()?;
        (h, m, 4)
    } else if bytes.len() >= 2 && bytes[0..2].iter().all(u8::is_ascii_digit) {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        (h, 0, 2)
    } else {
        return None;
    };
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
        return None;
    }
    Some((h, m, consumed))
}

/// Howard Hinnant's `days_from_civil`.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Convert seconds since the Unix epoch to 1904-epoch seconds for the
/// mvhd/mdhd/tkhd `creation_time` field. Returns `None` for values before the
/// QuickTime epoch.
pub fn unix_seconds_to_creation_time(unix: i64) -> Option<u64> {
    unix.checked_add(QUICKTIME_EPOCH_OFFSET as i64)?
        .try_into()
        .ok()
}

/// Decode the mdhd 15-bit language field into a 3-letter ISO 639-2 code
/// (`ff_mov_lang_to_iso639()` in isom.c). Returns `None` for the unspecified
/// value and for legacy QuickTime language codes, which are not 5-bit packed.
pub fn mdhd_language(code: u16) -> Option<String> {
    if code < 0x400 || code == 0x7fff {
        return None;
    }
    let mut bytes = [0u8; 3];
    let mut code = code;
    for byte in bytes.iter_mut().rev() {
        *byte = 0x60 + (code & 0x1f) as u8;
        code >>= 5;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

// ---------------------------------------------------------------------------
// Handler reference (hdlr)
// ---------------------------------------------------------------------------

pub struct Hdlr {
    pub handler_type: [u8; 4],
}

pub fn parse_hdlr(io: &mut BufferedIo, payload_remaining: u64) -> Result<Hdlr> {
    let (_version, _flags) = read_full_box_header(io)?;
    io.skip(4)?; // pre_defined
    let mut handler_type = [0u8; 4];
    io.read_exact(&mut handler_type)?;
    // Skip the rest (reserved + name)
    let consumed = 4 + 4 + 4; // version_flags + pre_defined + handler_type
    if payload_remaining > consumed {
        io.skip(payload_remaining - consumed)?;
    }
    Ok(Hdlr { handler_type })
}

// ---------------------------------------------------------------------------
// Sample description (stsd) — avc1 + avcC, mp4a + esds
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct StsdEntry {
    pub fourcc: [u8; 4],
    /// For video: width, height
    pub width: u16,
    pub height: u16,
    /// For audio: channel_count, sample_rate (integer part)
    pub channel_count: u16,
    pub sample_rate: u32,
    /// Codec-specific extradata (avcC for H.264, AudioSpecificConfig for AAC)
    pub extradata: Vec<u8>,
    /// Colour information from a `colr` box in a visual sample entry.
    pub color: Option<ColorInfo>,
}

/// Colour information from a `colr` box (`mov_read_colr` in FFmpeg's mov.c).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColorInfo {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    /// `Some(full_range)` for the `nclx` type, `None` for `nclc`, which has
    /// no range byte.
    pub full_range: Option<bool>,
}

/// Parse the payload of a `colr` box.
///
/// `nclx`/`nclc` carry primaries, transfer, matrix and (for `nclx`) a byte
/// whose top bit is the full-range flag; `prof` carries an ICC profile,
/// which is not represented in stream parameters and is skipped.
fn parse_colr_box(io: &mut BufferedIo, payload: u64) -> Result<Option<ColorInfo>> {
    if payload < 4 {
        io.skip(payload)?;
        return Ok(None);
    }
    let mut color_type = [0u8; 4];
    io.read_exact(&mut color_type)?;
    let rest = payload - 4;
    match &color_type {
        b"nclx" if rest >= 7 => {
            let primaries = io.read_u16be()?;
            let transfer = io.read_u16be()?;
            let matrix = io.read_u16be()?;
            let full_range = io.read_u8()? >> 7 != 0;
            io.skip(rest - 7)?;
            Ok(Some(ColorInfo {
                primaries,
                transfer,
                matrix,
                full_range: Some(full_range),
            }))
        }
        b"nclc" if rest >= 6 => {
            let primaries = io.read_u16be()?;
            let transfer = io.read_u16be()?;
            let matrix = io.read_u16be()?;
            io.skip(rest - 6)?;
            Ok(Some(ColorInfo {
                primaries,
                transfer,
                matrix,
                full_range: None,
            }))
        }
        _ => {
            io.skip(rest)?;
            Ok(None)
        }
    }
}

/// Parse every entry of a Sample Description box.
///
/// All entries are kept: the sample-to-chunk table may switch the sample
/// description mid-stream, and FFmpeg stores one extradata blob per entry
/// (`MOVStreamContext::extradata` array) to signal such switches.
pub fn parse_stsd(io: &mut BufferedIo, _payload_size: u64) -> Result<Vec<StsdEntry>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()?;
    // FFmpeg rejects an empty table and caps the count at 1024.
    if entry_count == 0 || entry_count > 1024 {
        return Err(Error::InvalidData);
    }

    let mut entries = Vec::with_capacity(entry_count as usize);
    for _ in 0..entry_count {
        let entry_header = read_box_header(io)?;
        let fourcc = entry_header.box_type;
        let entry_payload = entry_header.payload_size().unwrap_or(0);
        let entry_start = io.tell()?;

        let entry = match &fourcc {
            b"avc1" | b"avc3" => parse_avc1_entry(io, fourcc, entry_payload)?,
            b"hev1" | b"hvc1" => parse_hev1_entry(io, fourcc, entry_payload)?,
            b"av01" => parse_av01_entry(io, fourcc, entry_payload)?,
            b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" => {
                parse_prores_entry(io, fourcc, entry_payload)?
            }
            b"mp4a" => parse_mp4a_entry(io, fourcc, entry_payload)?,
            b"opus" | b"Opus" => parse_opus_entry(io, fourcc, entry_payload)?,
            b"tx3g" | b"text" => parse_tx3g_entry(io, fourcc, entry_payload)?,
            b"tmcd" => parse_tmcd_entry(io, fourcc, entry_payload)?,
            _ => {
                // Unknown codec — skip the entry
                if entry_payload > 0 {
                    io.skip(entry_payload)?;
                }
                StsdEntry {
                    fourcc,
                    width: 0,
                    height: 0,
                    channel_count: 0,
                    sample_rate: 0,
                    extradata: Vec::new(),
                    color: None,
                }
            }
        };
        entries.push(entry);

        // The per-codec parser normally consumes the whole entry; make sure
        // the reader is positioned at the next entry regardless.
        let consumed = io.tell()? - entry_start;
        if consumed < entry_payload {
            io.skip(entry_payload - consumed)?;
        }
    }

    Ok(entries)
}

/// Parse a 3GPP timed-text (`tx3g`) or QuickTime `text` sample entry.
///
/// After the 6-byte reserved field and the data-reference index, the rest of
/// the entry is the timed-text configuration FFmpeg carries as extradata
/// (`mov_write_subtitle_tag()` writes the mov_text encoder's extradata
/// verbatim there): display flags, justification, background color, box
/// record, default style record and the `ftab` font table box. A trailing
/// `btrt` box written by FFmpeg stays part of the extradata, exactly as
/// FFmpeg's demuxer hands it to the decoder.
fn parse_tx3g_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    parse_data_entry(io, fourcc, payload_size)
}

/// Parse a QuickTime timecode (`tmcd`) sample entry.
///
/// After the reserved field and data-reference index, the entry holds the
/// timecode flags, timescale, frame duration and frame count. They are kept
/// as extradata, like FFmpeg's `mov_parse_stsd_data()`.
fn parse_tmcd_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    parse_data_entry(io, fourcc, payload_size)
}

/// Shared body of data sample entries: skip the 6-byte reserved field and
/// the data-reference index, keep everything after them as extradata.
fn parse_data_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    if payload_size < 8 {
        return Err(Error::InvalidData);
    }
    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    let rest = payload_size - 8;
    // `payload_size` comes from the entry header and is untrusted: bound the
    // extradata read by the bytes actually left in the input so a malformed
    // entry cannot trigger a huge allocation.
    let available = io.size().unwrap_or(u64::MAX).saturating_sub(io.tell()?);
    if rest > available {
        return Err(Error::InvalidData);
    }
    let rest = rest as usize;
    let extradata = if rest > 0 {
        io.read_bytes(rest)?
    } else {
        Vec::new()
    };
    Ok(StsdEntry {
        fourcc,
        width: 0,
        height: 0,
        channel_count: 0,
        sample_rate: 0,
        extradata,
        color: None,
    })
}

fn parse_avc1_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    let start_pos = io.tell()?;

    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    io.skip(12)?; // pre_defined
    let width = io.read_u16be()?;
    let height = io.read_u16be()?;
    io.skip(4)?; // horiz_resolution
    io.skip(4)?; // vert_resolution
    io.skip(4)?; // reserved
    io.skip(2)?; // frame_count
    io.skip(32)?; // compressorname
    io.skip(2)?; // depth
    io.skip(2)?; // pre_defined

    // Parse sub-boxes looking for avcC and colr
    let mut extradata = Vec::new();
    let mut color = None;
    let fixed_fields_size = 6 + 2 + 2 + 2 + 12 + 2 + 2 + 4 + 4 + 4 + 2 + 32 + 2 + 2;
    let remaining = payload_size.saturating_sub(fixed_fields_size);
    let end_pos = start_pos + payload_size;

    let mut consumed = 0u64;
    while consumed + 8 <= remaining {
        let current = io.tell()?;
        if current >= end_pos {
            break;
        }
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"avcC" {
            extradata = io.read_bytes(sub_payload as usize)?;
            consumed += sub.header_size as u64 + sub_payload;
        } else if &sub.box_type == b"colr" {
            if let Some(info) = parse_colr_box(io, sub_payload)? {
                color = Some(info);
            }
            consumed += sub.header_size as u64 + sub_payload;
        } else {
            if sub_payload > 0 {
                io.skip(sub_payload)?;
            }
            consumed += sub.header_size as u64 + sub_payload;
        }
    }

    // Skip any remaining bytes
    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(StsdEntry {
        fourcc,
        width,
        height,
        channel_count: 0,
        sample_rate: 0,
        extradata,
        color,
    })
}

/// Parse an HEVC sample entry (hev1/hvc1) — VisualSampleEntry + hvcC sub-box.
fn parse_hev1_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    let start_pos = io.tell()?;

    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    io.skip(12)?; // pre_defined
    let width = io.read_u16be()?;
    let height = io.read_u16be()?;
    io.skip(4)?; // horiz_resolution
    io.skip(4)?; // vert_resolution
    io.skip(4)?; // reserved
    io.skip(2)?; // frame_count
    io.skip(32)?; // compressorname
    io.skip(2)?; // depth
    io.skip(2)?; // pre_defined

    let fixed_fields_size = 6 + 2 + 2 + 2 + 12 + 2 + 2 + 4 + 4 + 4 + 2 + 32 + 2 + 2;
    let remaining = payload_size.saturating_sub(fixed_fields_size);
    let end_pos = start_pos + payload_size;

    let mut extradata = Vec::new();
    let mut color = None;
    let mut consumed = 0u64;
    while consumed + 8 <= remaining {
        let current = io.tell()?;
        if current >= end_pos {
            break;
        }
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"hvcC" {
            extradata = io.read_bytes(sub_payload as usize)?;
        } else if &sub.box_type == b"colr" {
            if let Some(info) = parse_colr_box(io, sub_payload)? {
                color = Some(info);
            }
        } else if sub_payload > 0 {
            io.skip(sub_payload)?;
        }
        consumed += sub.header_size as u64 + sub_payload;
    }

    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(StsdEntry {
        fourcc,
        width,
        height,
        channel_count: 0,
        sample_rate: 0,
        extradata,
        color,
    })
}

/// Parse an AV1 sample entry (av01) — VisualSampleEntry + av1C sub-box.
///
/// The av1C (AV1CodecConfigurationRecord) has a 4-byte header followed by
/// configOBUs (raw OBU data, typically a sequence header). We extract only
/// the configOBUs as extradata because rav1d expects raw OBU input.
fn parse_av01_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    let start_pos = io.tell()?;

    // VisualSampleEntry fields (identical layout to avc1)
    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    io.skip(12)?; // pre_defined
    let width = io.read_u16be()?;
    let height = io.read_u16be()?;
    io.skip(4)?; // horiz_resolution
    io.skip(4)?; // vert_resolution
    io.skip(4)?; // reserved
    io.skip(2)?; // frame_count
    io.skip(32)?; // compressorname
    io.skip(2)?; // depth
    io.skip(2)?; // pre_defined

    // Parse sub-boxes looking for av1C and colr
    let mut extradata = Vec::new();
    let mut color = None;
    let end_pos = start_pos + payload_size;

    loop {
        let current = io.tell()?;
        if current + 8 > end_pos {
            break;
        }
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"av1C" && sub_payload >= 4 {
            // Skip the 4-byte AV1CodecConfigurationRecord header
            // (marker, version, profile/level/flags) — only keep configOBUs.
            io.skip(4)?;
            let obu_len = sub_payload as usize - 4;
            if obu_len > 0 {
                extradata = io.read_bytes(obu_len)?;
            }
        } else if &sub.box_type == b"colr" {
            if let Some(info) = parse_colr_box(io, sub_payload)? {
                color = Some(info);
            }
        } else if sub_payload > 0 {
            io.skip(sub_payload)?;
        }
    }

    // Skip any remaining bytes
    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(StsdEntry {
        fourcc,
        width,
        height,
        channel_count: 0,
        sample_rate: 0,
        extradata,
        color,
    })
}

/// Parse a ProRes visual sample entry (apch/apcn/apcs/apco/ap4h/ap4x).
///
/// ProRes frames are self-describing: the profile and chroma layout travel in
/// the frame header, so the sample entry only contributes width and height.
/// Child boxes (`fiel`, `colr`, `pasp`, `wave`, ...) are skipped.
fn parse_prores_entry(
    io: &mut BufferedIo,
    fourcc: [u8; 4],
    payload_size: u64,
) -> Result<StsdEntry> {
    let start_pos = io.tell()?;

    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    io.skip(12)?; // pre_defined
    let width = io.read_u16be()?;
    let height = io.read_u16be()?;
    io.skip(4)?; // horiz_resolution
    io.skip(4)?; // vert_resolution
    io.skip(4)?; // reserved
    io.skip(2)?; // frame_count
    io.skip(32)?; // compressorname
    io.skip(2)?; // depth
    io.skip(2)?; // pre_defined

    // Scan sub-boxes for colr; everything else is irrelevant to the stream.
    let mut color = None;
    let end_pos = start_pos + payload_size;
    while io.tell()? + 8 <= end_pos {
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"colr" {
            if let Some(info) = parse_colr_box(io, sub_payload)? {
                color = Some(info);
            }
        } else if sub_payload > 0 {
            io.skip(sub_payload)?;
        }
    }
    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(StsdEntry {
        fourcc,
        width,
        height,
        channel_count: 0,
        sample_rate: 0,
        extradata: Vec::new(),
        color,
    })
}

fn parse_mp4a_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    let start_pos = io.tell()?;

    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(8)?; // reserved
    let channel_count = io.read_u16be()?;
    io.skip(2)?; // sample_size
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    let sample_rate_fp = io.read_u32be()?;
    let sample_rate = sample_rate_fp >> 16;

    // Parse sub-boxes looking for esds
    let mut extradata = Vec::new();
    let end_pos = start_pos + payload_size;

    loop {
        let current = io.tell()?;
        if current + 8 > end_pos {
            break;
        }
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"esds" {
            extradata = parse_esds_extradata(io, sub_payload)?;
        } else if sub_payload > 0 {
            io.skip(sub_payload)?;
        }
    }

    // Skip any remaining bytes
    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(StsdEntry {
        fourcc,
        width: 0,
        height: 0,
        channel_count,
        sample_rate,
        extradata,
        color: None,
    })
}

/// Parse an `opus` sample entry and build an RFC 7845 OpusHead from its dOps.
fn parse_opus_entry(io: &mut BufferedIo, fourcc: [u8; 4], payload_size: u64) -> Result<StsdEntry> {
    let start_pos = io.tell()?;
    io.skip(6)?; // reserved
    io.skip(2)?; // data_reference_index
    io.skip(8)?; // reserved
    let channel_count = io.read_u16be()?;
    io.skip(2)?; // sample_size
    io.skip(2)?; // pre_defined
    io.skip(2)?; // reserved
    io.skip(4)?; // sample_rate (Opus is always decoded at 48 kHz)

    let end_pos = start_pos + payload_size;
    let mut extradata = Vec::new();
    while io.tell()? + 8 <= end_pos {
        let sub = read_box_header(io)?;
        let sub_payload = sub.payload_size().unwrap_or(0);
        if &sub.box_type == b"dOps" && sub_payload >= 19 {
            let mut dops = vec![0u8; sub_payload as usize];
            io.read_exact(&mut dops)?;
            let channels = dops[1].max(1);
            let pre_skip = u16::from_le_bytes([dops[2], dops[3]]);
            let input_rate = u32::from_le_bytes([dops[4], dops[5], dops[6], dops[7]]);
            let gain = i16::from_le_bytes([dops[8], dops[9]]);
            let family = dops[10];
            extradata.extend_from_slice(b"OpusHead");
            extradata.push(1); // version
            extradata.push(channels);
            extradata.extend_from_slice(&pre_skip.to_le_bytes());
            extradata.extend_from_slice(&input_rate.to_le_bytes());
            extradata.extend_from_slice(&gain.to_le_bytes());
            extradata.push(family);
            if family != 0 && dops.len() > 11 {
                extradata.extend_from_slice(&dops[11..]);
            }
        } else if sub_payload > 0 {
            io.skip(sub_payload)?;
        }
    }
    let pos = io.tell()?;
    if pos < end_pos {
        io.skip(end_pos - pos)?;
    }

    Ok(StsdEntry {
        fourcc,
        width: 0,
        height: 0,
        channel_count,
        sample_rate: 48_000,
        extradata,
        color: None,
    })
}

/// Parse the esds box to extract the AudioSpecificConfig (DecoderSpecificInfo).
fn parse_esds_extradata(io: &mut BufferedIo, payload_size: u64) -> Result<Vec<u8>> {
    let start_pos = io.tell()?;
    let end_pos = start_pos + payload_size;

    let (_version, _flags) = read_full_box_header(io)?;

    // ES_Descriptor (tag 0x03)
    let tag = io.read_u8()?;
    if tag != 0x03 {
        let current = io.tell()?;
        io.skip(end_pos.saturating_sub(current))?;
        return Ok(Vec::new());
    }
    let _es_len = read_descriptor_length(io)?;
    io.skip(2)?; // ES_ID
    io.skip(1)?; // flags

    // DecoderConfigDescriptor (tag 0x04)
    let tag = io.read_u8()?;
    if tag != 0x04 {
        let current = io.tell()?;
        io.skip(end_pos.saturating_sub(current))?;
        return Ok(Vec::new());
    }
    let _dec_config_len = read_descriptor_length(io)?;
    io.skip(1)?; // objectTypeIndication
    io.skip(1)?; // streamType
    io.skip(3)?; // bufferSizeDB
    io.skip(4)?; // maxBitrate
    io.skip(4)?; // avgBitrate

    // DecoderSpecificInfo (tag 0x05) — this is the AudioSpecificConfig
    let current = io.tell()?;
    if current >= end_pos {
        return Ok(Vec::new());
    }
    let tag = io.read_u8()?;
    if tag != 0x05 {
        let current = io.tell()?;
        io.skip(end_pos.saturating_sub(current))?;
        return Ok(Vec::new());
    }
    let asc_len = read_descriptor_length(io)?;
    let extradata = io.read_bytes(asc_len as usize)?;

    // Skip remaining
    let actual_end = io.tell()?;
    if actual_end < end_pos {
        io.skip(end_pos - actual_end)?;
    }

    Ok(extradata)
}

/// Read MPEG-4 descriptor variable-length encoding.
/// Each byte contributes 7 bits; MSB=1 means more bytes follow.
fn read_descriptor_length(io: &mut BufferedIo) -> Result<u32> {
    let mut len = 0u32;
    for _ in 0..4 {
        let b = io.read_u8()?;
        len = (len << 7) | (b & 0x7F) as u32;
        if (b & 0x80) == 0 {
            break;
        }
    }
    Ok(len)
}

// ---------------------------------------------------------------------------
// Edit lists
// ---------------------------------------------------------------------------

/// One entry of an `elst` (edit list) box.
#[derive(Debug, Clone, Copy)]
pub struct ElstEntry {
    /// Segment duration in movie timescale units.
    pub duration: i64,
    /// Media time in track timescale units, or -1 for an empty edit.
    pub media_time: i64,
}

/// elst - edit list, as read by FFmpeg's mov_read_elst().
pub fn parse_elst(io: &mut BufferedIo, payload_size: u64) -> Result<Vec<ElstEntry>> {
    let (version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let entry_size = if version == 1 { 20 } else { 12 };
    // Tolerate a bogus entry_count, as FFmpeg does in non-strict mode: keep
    // only the entries that actually fit in the atom.
    let available = payload_size.saturating_sub(8) / entry_size;
    let entry_count = (entry_count as u64).min(available) as usize;
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let (duration, media_time) = if version == 1 {
            (io.read_u64be()? as i64, io.read_u64be()? as i64)
        } else {
            (io.read_u32be()? as i64, io.read_u32be()? as i32 as i64)
        };
        let _rate = io.read_u32be()?; // media rate, 16.16 fixed point
        entries.push(ElstEntry {
            duration,
            media_time,
        });
    }
    Ok(entries)
}

// ---------------------------------------------------------------------------
// Sample table boxes
// ---------------------------------------------------------------------------

/// stts — decoding time-to-sample: Vec<(sample_count, sample_delta)>
pub fn parse_stts(io: &mut BufferedIo) -> Result<Vec<(u32, u32)>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let count = io.read_u32be()?;
        let delta = io.read_u32be()?;
        entries.push((count, delta));
    }
    Ok(entries)
}

/// stsc — sample-to-chunk: Vec<(first_chunk, samples_per_chunk, sample_desc_index)>
pub fn parse_stsc(io: &mut BufferedIo) -> Result<Vec<(u32, u32, u32)>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let first_chunk = io.read_u32be()?;
        let samples_per_chunk = io.read_u32be()?;
        let desc_index = io.read_u32be()?;
        entries.push((first_chunk, samples_per_chunk, desc_index));
    }
    Ok(entries)
}

/// stsz — sample sizes. Returns (fixed_size, per_sample_sizes).
/// If fixed_size > 0, all samples have that size and per_sample_sizes is empty.
pub fn parse_stsz(io: &mut BufferedIo) -> Result<(u32, Vec<u32>)> {
    let (_version, _flags) = read_full_box_header(io)?;
    let sample_size = io.read_u32be()?;
    let sample_count = io.read_u32be()? as usize;
    if sample_size != 0 {
        // Fixed-size samples — no per-sample table
        return Ok((sample_size, Vec::new()));
    }
    let mut sizes = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        sizes.push(io.read_u32be()?);
    }
    Ok((0, sizes))
}

/// stz2 — compact sample sizes (ISO 14496-12 §8.7.3.2).
///
/// Same result shape as [`parse_stsz`]: stz2 has no fixed-size field, so the
/// first element is always 0 and the second holds one size per sample.
/// `field_size` is 4, 8 or 16 bits; 4-bit sizes are packed two per byte,
/// high nibble first, with the low nibble of the final byte padded with 0.
pub fn parse_stz2(io: &mut BufferedIo) -> Result<(u32, Vec<u32>)> {
    let (_version, _flags) = read_full_box_header(io)?;
    // 24 bits reserved, then 8-bit field_size.
    let field_size = io.read_u32be()? & 0xFF;
    let sample_count = io.read_u32be()? as usize;

    if field_size != 4 && field_size != 8 && field_size != 16 {
        return Err(Error::InvalidData);
    }

    let mut sizes = Vec::with_capacity(sample_count);
    match field_size {
        4 => {
            let mut i = 0;
            while i < sample_count {
                let byte = io.read_u8()?;
                sizes.push((byte >> 4) as u32);
                i += 1;
                if i < sample_count {
                    sizes.push((byte & 0x0F) as u32);
                    i += 1;
                }
            }
        }
        8 => {
            for _ in 0..sample_count {
                sizes.push(io.read_u8()? as u32);
            }
        }
        _ => {
            for _ in 0..sample_count {
                sizes.push(io.read_u16be()? as u32);
            }
        }
    }
    Ok((0, sizes))
}

/// stco — chunk offsets (32-bit).
pub fn parse_stco(io: &mut BufferedIo) -> Result<Vec<u64>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let mut offsets = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        offsets.push(io.read_u32be()? as u64);
    }
    Ok(offsets)
}

/// co64 — chunk offsets (64-bit).
pub fn parse_co64(io: &mut BufferedIo) -> Result<Vec<u64>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let mut offsets = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        offsets.push(io.read_u64be()?);
    }
    Ok(offsets)
}

/// stss — sync sample table (keyframe indices, 1-indexed).
pub fn parse_stss(io: &mut BufferedIo) -> Result<Vec<u32>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    // entry_count is untrusted: preallocating it would let a four-byte count
    // of 0xFFFFFFFF request a 16 GiB allocation before any entry is read.
    let mut indices = Vec::new();
    for _ in 0..entry_count {
        indices.push(io.read_u32be()?);
    }
    Ok(indices)
}

/// stps — partial sync sample table (open-GOP random access points that are
/// not fully intra, 1-indexed). Same layout as stss; read by FFmpeg's
/// `mov_read_stps()`.
pub fn parse_stps(io: &mut BufferedIo) -> Result<Vec<u32>> {
    let (_version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    // entry_count is untrusted: preallocating it would let a four-byte count
    // of 0xFFFFFFFF request a 16 GiB allocation before any entry is read.
    let mut indices = Vec::new();
    for _ in 0..entry_count {
        indices.push(io.read_u32be()?);
    }
    Ok(indices)
}

/// Sample dependency values for one `sdtp` entry (`MOV_SAMPLE_DEPENDENCY_*`
/// in FFmpeg's isom.h).
pub const SDTP_DEPENDENCY_UNKNOWN: u8 = 0;
pub const SDTP_DEPENDENCY_YES: u8 = 1;
pub const SDTP_DEPENDENCY_NO: u8 = 2;

/// sdtp — independent and disposable samples (ISO 14496-12 8.6.4).
///
/// One byte per sample with no entry count: the payload after the
/// version/flags header is the whole table. Each byte packs is_leading(2) |
/// sample_depends_on(2) | sample_is_depended_on(2) | sample_has_redundancy(2).
/// `entries` is the payload size minus the 4-byte full-box header.
pub fn parse_sdtp(io: &mut BufferedIo, entries: usize) -> Result<Vec<u8>> {
    let (_version, _flags) = read_full_box_header(io)?;
    io.read_bytes(entries)
}

/// ctts — composition time offsets: Vec<(sample_count, sample_offset)>.
/// Version 0: offsets are unsigned (stored as u32).
/// Version 1: offsets are signed (stored as i32).
pub fn parse_ctts(io: &mut BufferedIo) -> Result<Vec<(u32, i32)>> {
    let (version, _flags) = read_full_box_header(io)?;
    let entry_count = io.read_u32be()? as usize;
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let count = io.read_u32be()?;
        let offset = if version == 0 {
            // Version 0: unsigned offset
            io.read_u32be()? as i32
        } else {
            // Version 1: signed offset
            let raw = io.read_u32be()?;
            raw as i32
        };
        entries.push((count, offset));
    }
    Ok(entries)
}

/// cslg - composition to decode timeline summary (ISO 14496-12 8.6.1.4,
/// also documented by Apple as the "composition shift least greatest atom").
///
/// The box lets a reader derive the decode lead needed for out-of-order
/// presentation without expanding `ctts`. All fields are signed: real files
/// store a negative `leastDecodeToDisplayDelta` (e.g. -1001) and the matching
/// positive `compositionToDTSShift` (1001).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cslg {
    /// Shift added to composition offsets to get the decode baseline; equals
    /// `-least_decode_to_display_delta` when that is negative, else 0.
    pub composition_to_dts_shift: i64,
    /// Smallest composition offset (`pts - dts`) in the track.
    pub least_decode_to_display_delta: i64,
    /// Largest composition offset (`pts - dts`) in the track.
    pub greatest_decode_to_display_delta: i64,
    /// Earliest composition time of any sample.
    pub composition_start_time: i64,
    /// End of the last composition interval (composition time + duration).
    pub composition_end_time: i64,
}

impl Cslg {
    /// Fields in on-disk order.
    pub fn fields(&self) -> [i64; 5] {
        [
            self.composition_to_dts_shift,
            self.least_decode_to_display_delta,
            self.greatest_decode_to_display_delta,
            self.composition_start_time,
            self.composition_end_time,
        ]
    }

    /// Build from fields in on-disk order.
    pub fn from_fields(fields: [i64; 5]) -> Self {
        Self {
            composition_to_dts_shift: fields[0],
            least_decode_to_display_delta: fields[1],
            greatest_decode_to_display_delta: fields[2],
            composition_start_time: fields[3],
            composition_end_time: fields[4],
        }
    }
}

/// cslg: version 0 stores five signed 32-bit fields, version 1 five signed
/// 64-bit fields. Unknown versions are skipped (`Ok(None)`) so a future
/// variant does not make the whole file undemuxable.
pub fn parse_cslg(io: &mut BufferedIo, payload_size: u64) -> Result<Option<Cslg>> {
    let (version, _flags) = read_full_box_header(io)?;
    let mut fields = [0i64; 5];
    match version {
        0 => {
            for field in &mut fields {
                *field = i64::from(io.read_u32be()? as i32);
            }
        }
        1 => {
            for field in &mut fields {
                *field = io.read_u64be()? as i64;
            }
        }
        _ => {
            // Payload minus the version/flags word is unknown: skip it.
            let remaining = payload_size.saturating_sub(4);
            if remaining > 0 {
                io.skip(remaining)?;
            }
            return Ok(None);
        }
    }
    Ok(Some(Cslg::from_fields(fields)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::FileIo;

    #[test]
    fn read_box_header_rejects_undersized_box() {
        let path = std::env::temp_dir().join("oxmpeg_box_undersized.bin");
        // Size 4 does not even cover the 8-byte box header.
        std::fs::write(&path, [0u8, 0, 0, 4, b'f', b't', b'y', b'p']).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        assert!(matches!(read_box_header(&mut io), Err(Error::InvalidData)));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_stsd_keeps_every_entry() {
        // Full box header, entry_count 2, then two sample entries with an
        // unknown fourcc (skipped by payload size).
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version + flags
        payload.extend_from_slice(&2u32.to_be_bytes()); // entry_count
        for fourcc in [b"s263", b"mp4v"] {
            payload.extend_from_slice(&16u32.to_be_bytes()); // entry size
            payload.extend_from_slice(fourcc);
            payload.extend_from_slice(&[0u8; 8]); // entry payload
        }

        let path = std::env::temp_dir().join("oxmpeg_parse_stsd_multi.bin");
        std::fs::write(&path, &payload).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));

        let entries = parse_stsd(&mut io, payload.len() as u64).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(&entries[0].fourcc, b"s263");
        assert_eq!(&entries[1].fourcc, b"mp4v");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_stss_reads_entries_and_rejects_truncation() {
        // Full box header, entry_count 2, entries 1 and 4.
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version + flags
        payload.extend_from_slice(&2u32.to_be_bytes()); // entry_count
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&4u32.to_be_bytes());

        let path = std::env::temp_dir().join("oxmpeg_parse_stss.bin");
        std::fs::write(&path, &payload).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            assert_eq!(parse_stss(&mut io).unwrap(), vec![1, 4]);
        }

        // An untrusted entry count must not drive the allocation: only
        // entries that are actually present are read, and truncation errors.
        let mut hostile = 0u32.to_be_bytes().to_vec(); // version + flags
        hostile.extend_from_slice(&u32::MAX.to_be_bytes()); // entry_count
        hostile.extend_from_slice(&7u32.to_be_bytes()); // one entry
        std::fs::write(&path, &hostile).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        assert!(parse_stss(&mut io).is_err());
    }

    #[test]
    fn parse_stps_reads_entries_and_rejects_truncation() {
        // Full box header, entry_count 2, entries 5 and 8 (the values an
        // ffmpeg-made open-GOP .mov carries).
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version + flags
        payload.extend_from_slice(&2u32.to_be_bytes()); // entry_count
        payload.extend_from_slice(&5u32.to_be_bytes());
        payload.extend_from_slice(&8u32.to_be_bytes());

        let path = std::env::temp_dir().join("oxmpeg_parse_stps.bin");
        std::fs::write(&path, &payload).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            assert_eq!(parse_stps(&mut io).unwrap(), vec![5, 8]);
        }

        // An empty table is valid and yields no entries.
        let empty = [0u8; 8];
        std::fs::write(&path, empty).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            assert_eq!(parse_stps(&mut io).unwrap(), Vec::<u32>::new());
        }

        // An untrusted entry count must not drive the allocation: only
        // entries that are actually present are read, and truncation errors.
        let mut hostile = 0u32.to_be_bytes().to_vec(); // version + flags
        hostile.extend_from_slice(&u32::MAX.to_be_bytes()); // entry_count
        hostile.extend_from_slice(&7u32.to_be_bytes()); // one entry
        std::fs::write(&path, &hostile).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        assert!(parse_stps(&mut io).is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_cslg_versions() {
        let path = std::env::temp_dir().join("oxmpeg_parse_cslg.bin");

        // Version 0: five signed 32-bit fields, as produced by QuickTime
        // (values taken from a real B-frame file: shift = -least).
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version 0 + flags
        for v in [1001i32, -1001, 1001, 0, 2_798_888] {
            payload.extend_from_slice(&v.to_be_bytes());
        }
        std::fs::write(&path, &payload).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            let cslg = parse_cslg(&mut io, payload.len() as u64).unwrap().unwrap();
            assert_eq!(cslg.fields(), [1001, -1001, 1001, 0, 2_798_888]);
        }

        // Version 1: five signed 64-bit fields for values beyond i32.
        let wide = [i64::from(i32::MAX) + 1, -5, 7, 0, i64::from(u32::MAX) * 3];
        let mut payload = Vec::new();
        payload.extend_from_slice(&(1u32 << 24).to_be_bytes()); // version 1
        for v in wide {
            payload.extend_from_slice(&v.to_be_bytes());
        }
        std::fs::write(&path, &payload).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            let cslg = parse_cslg(&mut io, payload.len() as u64).unwrap().unwrap();
            assert_eq!(cslg.fields(), wide);
            assert_eq!(cslg.composition_to_dts_shift, i64::from(i32::MAX) + 1);
        }

        // An unknown version is skipped instead of failing the demuxer.
        let mut payload = vec![0u8; 12];
        payload[0] = 2;
        std::fs::write(&path, &payload).unwrap();
        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            assert_eq!(parse_cslg(&mut io, payload.len() as u64).unwrap(), None);
            assert_eq!(io.tell().unwrap(), payload.len() as u64);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_tx3g_entry_bounds_untrusted_payload_size() {
        let path = std::env::temp_dir().join("oxmpeg_parse_tx3g_bounds.bin");
        // 8 fixed header bytes followed by 4 bytes of extradata.
        std::fs::write(&path, [0u8; 12]).unwrap();

        {
            let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            // Shorter than the fixed header: must not skip past the entry.
            assert!(matches!(
                parse_tx3g_entry(&mut io, *b"tx3g", 4),
                Err(Error::InvalidData)
            ));
            // Entry claims more payload than the input holds: reject instead
            // of allocating based on the untrusted size.
            assert!(matches!(
                parse_tx3g_entry(&mut io, *b"tx3g", u64::MAX),
                Err(Error::InvalidData)
            ));
        }

        // A well-formed entry still reads its extradata.
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let entry = parse_tx3g_entry(&mut io, *b"tx3g", 12).unwrap();
        assert_eq!(entry.extradata, vec![0u8; 4]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn creation_time_helpers_roundtrip() {
        // 2024-01-15T10:30:00Z is 1705314600 seconds since Unix epoch.
        let unix: i64 = 1_705_314_600;
        let raw = unix_seconds_to_creation_time(unix).unwrap();
        assert_eq!(raw, QUICKTIME_EPOCH_OFFSET + unix as u64);
        assert_eq!(creation_time_to_unix_seconds(raw), Some(unix));
        assert_eq!(format_creation_time(unix), "2024-01-15T10:30:00.000000Z");
        assert_eq!(parse_creation_time_unix("2024-01-15T10:30:00Z"), Some(unix));
        assert_eq!(
            parse_creation_time_unix("2024-01-15T10:30:00.000000Z"),
            Some(unix)
        );
        assert_eq!(parse_creation_time_unix(&unix.to_string()), Some(unix));
    }

    #[test]
    fn creation_time_zero_is_unset() {
        assert_eq!(creation_time_to_unix_seconds(0), None);
        assert_eq!(parse_creation_time_unix(""), None);
        assert_eq!(parse_creation_time_unix("not-a-time"), None);
    }

    #[test]
    fn parse_mvhd_reads_creation_time() {
        // version 0 mvhd payload: fullbox header(4) + creation(4) + mod(4) + timescale(4) + duration(4)
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version+flags
        let creation: u32 = (QUICKTIME_EPOCH_OFFSET + 1_705_314_600) as u32;
        payload.extend_from_slice(&creation.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes()); // modification_time
        payload.extend_from_slice(&1000u32.to_be_bytes()); // timescale
        payload.extend_from_slice(&5000u32.to_be_bytes()); // duration
        let path = std::env::temp_dir().join("oxmpeg_parse_mvhd_creation.bin");
        std::fs::write(&path, &payload).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let mvhd = parse_mvhd(&mut io).unwrap();
        assert_eq!(mvhd.timescale, 1000);
        assert_eq!(mvhd.duration, 5000);
        assert_eq!(mvhd.creation_time, creation as u64);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_mdhd_reads_creation_time() {
        // version 0 mdhd payload: fullbox header(4) + creation(4) + mod(4) + timescale(4) + duration(4) + language(2) + pre_defined(2)
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // version+flags
        let creation: u32 = (QUICKTIME_EPOCH_OFFSET + 1_705_314_600) as u32;
        payload.extend_from_slice(&creation.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes()); // modification_time
        payload.extend_from_slice(&48000u32.to_be_bytes()); // timescale
        payload.extend_from_slice(&96000u32.to_be_bytes()); // duration
        payload.extend_from_slice(&0x55C4u16.to_be_bytes()); // language "und"
        payload.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
        let path = std::env::temp_dir().join("oxmpeg_parse_mdhd_creation.bin");
        std::fs::write(&path, &payload).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let mdhd = parse_mdhd(&mut io).unwrap();
        assert_eq!(mdhd.timescale, 48000);
        assert_eq!(mdhd.duration, 96000);
        assert_eq!(mdhd.language, 0x55C4);
        assert_eq!(mdhd.creation_time, creation as u64);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_mvhd_v1_reads_64bit_fields() {
        // version 1 mvhd payload: fullbox(4) + creation(8) + mod(8) + timescale(4) + duration(8)
        let mut payload = Vec::new();
        payload.extend_from_slice(&(1u32 << 24).to_be_bytes()); // version=1, flags=0
        let creation: u64 = QUICKTIME_EPOCH_OFFSET + 4_000_000_000; // > u32::MAX
        let modification: u64 = QUICKTIME_EPOCH_OFFSET + 4_000_000_100;
        let duration: u64 = (u32::MAX as u64) + 42;
        payload.extend_from_slice(&creation.to_be_bytes());
        payload.extend_from_slice(&modification.to_be_bytes());
        payload.extend_from_slice(&1000u32.to_be_bytes()); // timescale
        payload.extend_from_slice(&duration.to_be_bytes());
        let path = std::env::temp_dir().join("oxmpeg_parse_mvhd_v1_creation.bin");
        std::fs::write(&path, &payload).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let mvhd = parse_mvhd(&mut io).unwrap();
        assert_eq!(mvhd.timescale, 1000);
        assert_eq!(mvhd.duration, duration);
        assert_eq!(mvhd.creation_time, creation);
        assert_eq!(
            creation_time_to_unix_seconds(mvhd.creation_time),
            Some(4_000_000_000)
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_mdhd_v1_reads_64bit_fields() {
        // version 1 mdhd payload: fullbox(4) + creation(8) + mod(8) + timescale(4) + duration(8) + language(2) + pre_defined(2)
        let mut payload = Vec::new();
        payload.extend_from_slice(&(1u32 << 24).to_be_bytes()); // version=1, flags=0
        let creation: u64 = QUICKTIME_EPOCH_OFFSET + 4_000_000_000; // > u32::MAX
        let modification: u64 = QUICKTIME_EPOCH_OFFSET + 4_000_000_100;
        let duration: u64 = (u32::MAX as u64) + 77;
        payload.extend_from_slice(&creation.to_be_bytes());
        payload.extend_from_slice(&modification.to_be_bytes());
        payload.extend_from_slice(&48000u32.to_be_bytes()); // timescale
        payload.extend_from_slice(&duration.to_be_bytes());
        payload.extend_from_slice(&0x55C4u16.to_be_bytes()); // language "und"
        payload.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
        let path = std::env::temp_dir().join("oxmpeg_parse_mdhd_v1_creation.bin");
        std::fs::write(&path, &payload).unwrap();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let mdhd = parse_mdhd(&mut io).unwrap();
        assert_eq!(mdhd.timescale, 48000);
        assert_eq!(mdhd.duration, duration);
        assert_eq!(mdhd.language, 0x55C4);
        assert_eq!(mdhd.creation_time, creation);
        assert_eq!(
            creation_time_to_unix_seconds(mdhd.creation_time),
            Some(4_000_000_000)
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn creation_time_timezone_and_pre1970() {
        let unix: i64 = 1_705_314_600; // 2024-01-15T10:30:00Z
        // Positive and negative timezone offsets resolve to the same UTC instant.
        assert_eq!(
            parse_creation_time_unix("2024-01-15T11:30:00+01:00"),
            Some(unix)
        );
        assert_eq!(
            parse_creation_time_unix("2024-01-15T05:30:00-0500"),
            Some(unix)
        );
        // Fractional seconds are accepted and ignored (whole-second precision).
        assert_eq!(
            parse_creation_time_unix("2024-01-15T10:30:00.123456Z"),
            Some(unix)
        );

        // Pre-1970 Unix timestamp (before Unix epoch, after QuickTime epoch).
        let pre1970: i64 = -315_619_200; // 1960-01-01T00:00:00Z
        assert_eq!(format_creation_time(pre1970), "1960-01-01T00:00:00.000000Z");
        let raw = unix_seconds_to_creation_time(pre1970).unwrap();
        assert_eq!(raw, QUICKTIME_EPOCH_OFFSET - 315_619_200);
        assert_eq!(creation_time_to_unix_seconds(raw), Some(pre1970));
        assert_eq!(
            parse_creation_time_unix("1960-01-01T00:00:00Z"),
            Some(pre1970)
        );

        // Before the QuickTime epoch cannot be represented in mvhd/mdhd.
        assert_eq!(
            unix_seconds_to_creation_time(-(QUICKTIME_EPOCH_OFFSET as i64) - 1),
            None
        );
    }
}
