//! DVB Event Information Table (EIT) parsing, from ETSI EN 300 468 section
//! 7.1.4 (the events) and sections 6.2.4, 6.2.16 and 6.2.19 (the descriptors
//! used here).
//!
//! FFmpeg's `mpegts.c` only wraps EIT sections into EPG data packets
//! (`eit_cb()`), leaving event parsing to the application, so the field layout
//! here follows the DVB specification directly. Sections are reassembled and
//! CRC-checked by [`crate::section::SectionFilter`] before they reach
//! [`parse_eit_section`], exactly like PAT and PMT.

use std::collections::BTreeMap;

use oxmpeg_format::demuxer::ProgramEvent;

use crate::constants::{EIT_TID, OEITS_END_TID, descriptor};
use crate::getstr8;

/// Days between the Julian day 0 used by DVB (MJD 0 = 1858-11-17) and the
/// Unix epoch (MJD 40587 = 1970-01-01).
const MJD_UNIX_EPOCH: i64 = 40587;
/// Seconds in one day, the unit of the MJD part of a DVB time.
const SECONDS_PER_DAY: i64 = 86_400;

/// Decode one BCD byte (two decimal digits), rejecting nibbles above 9.
fn bcd(byte: u8) -> Option<u8> {
    let hi = byte >> 4;
    let lo = byte & 0x0f;
    (hi <= 9 && lo <= 9).then_some(hi * 10 + lo)
}

/// Decode the 5-byte DVB UTC time (16-bit MJD + BCD hour/minute/second) into
/// Unix epoch seconds.
///
/// All-ones means "undefined" and yields `None`, as do out-of-range BCD
/// digits or a short input.
pub fn parse_dvb_time(bytes: &[u8]) -> Option<i64> {
    let b: [u8; 5] = bytes.get(..5)?.try_into().ok()?;
    if b.iter().all(|&x| x == 0xff) {
        return None;
    }
    let mjd = i64::from(u16::from_be_bytes([b[0], b[1]]));
    let hour = bcd(b[2])?;
    let minute = bcd(b[3])?;
    let second = bcd(b[4])?;
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(
        (mjd - MJD_UNIX_EPOCH) * SECONDS_PER_DAY
            + i64::from(hour) * 3600
            + i64::from(minute) * 60
            + i64::from(second),
    )
}

/// Decode the 3-byte DVB duration (BCD hour/minute/second) into seconds.
///
/// All-ones means "undefined"; an undefined or malformed duration is reported
/// as `0`.
pub fn parse_dvb_duration(bytes: &[u8]) -> i64 {
    let Some(b) = bytes.get(..3) else {
        return 0;
    };
    if b.iter().all(|&x| x == 0xff) {
        return 0;
    }
    let (Some(hour), Some(minute), Some(second)) = (bcd(b[0]), bcd(b[1]), bcd(b[2])) else {
        return 0;
    };
    if minute > 59 || second > 59 {
        return 0;
    }
    i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second)
}

/// Parse the events of one complete EIT section (table id 0x4E..=0x6F:
/// present/following and schedule, for the actual or another transport
/// stream), including its trailing CRC.
///
/// The event loop starts after the 14-byte fixed header and stops before the
/// CRC. A malformed event ends the loop, matching the lenient field parsing of
/// FFmpeg's `sdt_cb()`.
pub fn parse_eit_section(section: &[u8]) -> Vec<ProgramEvent> {
    let mut events = Vec::new();
    if section.len() < 18 {
        return events;
    }
    let tid = section[0];
    if !(EIT_TID..=OEITS_END_TID).contains(&tid) {
        return events;
    }
    let service_id = u16::from_be_bytes([section[3], section[4]]);
    // Service id 0xFFFF marks a scrambled section; current_next = 0 is a
    // table for the future.
    if service_id == 0xffff || section[5] & 0x01 == 0 {
        return events;
    }
    let end = section.len() - 4;
    // Skip transport_stream_id, original_network_id, segment_last_section_number
    // and last_table_id.
    let mut p = 14;
    while p + 12 <= end {
        let event_id = u16::from_be_bytes([section[p], section[p + 1]]);
        let start_time = parse_dvb_time(&section[p + 2..p + 7]);
        let duration = parse_dvb_duration(&section[p + 7..p + 10]);
        let running_status = section[p + 10] >> 5;
        let desc_len = (usize::from(section[p + 10] & 0x0f) << 8) | usize::from(section[p + 11]);
        p += 12;
        let Some(desc_end) = p.checked_add(desc_len).filter(|&e| e <= end) else {
            break;
        };

        let mut event = ProgramEvent {
            service_id,
            event_id,
            start_time,
            duration,
            running_status,
            ..ProgramEvent::default()
        };
        // The extended event text may be split across descriptors carrying a
        // descriptor_number; keying by it keeps the parts in spec order.
        let mut extended: BTreeMap<u8, String> = BTreeMap::new();
        let mut dp = p;
        while dp + 2 <= desc_end {
            let tag = section[dp];
            let len = usize::from(section[dp + 1]);
            dp += 2;
            let Some(data_end) = dp.checked_add(len).filter(|&e| e <= desc_end) else {
                break;
            };
            match tag {
                descriptor::SHORT_EVENT => parse_short_event(section, dp, data_end, &mut event),
                descriptor::EXTENDED_EVENT => {
                    parse_extended_event(section, dp, data_end, &mut extended);
                }
                descriptor::CONTENT if event.content_genre.is_none() && len >= 2 => {
                    event.content_genre = Some(section[dp]);
                }
                _ => {}
            }
            dp = data_end;
        }
        if !extended.is_empty() {
            event.extended_description = Some(extended.into_values().collect());
        }
        events.push(event);
        p = desc_end;
    }
    events
}

/// `short_event_descriptor` (DVB tag 0x4D): language, event name and short
/// text, stored as the event's title and description.
fn parse_short_event(section: &[u8], start: usize, end: usize, event: &mut ProgramEvent) {
    let mut p = start + 3; // ISO_639_language_code
    event.title = getstr8(section, &mut p, end);
    event.description = getstr8(section, &mut p, end);
}

/// `extended_event_descriptor` (DVB tag 0x4E): numbered text parts around an
/// optional item list; only the text is kept.
fn parse_extended_event(
    section: &[u8],
    start: usize,
    end: usize,
    parts: &mut BTreeMap<u8, String>,
) {
    let Some(&number) = section.get(start) else {
        return;
    };
    let mut p = start + 1 + 3; // descriptor_number, ISO_639_language_code
    let Some(&items_len) = section.get(p) else {
        return;
    };
    p += 1 + usize::from(items_len);
    if let Some(text) = getstr8(section, &mut p, end) {
        parts.insert(number >> 4, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_mjd_bcd_to_epoch() {
        // MJD 40587 = 1970-01-01 00:00:00 UTC.
        assert_eq!(parse_dvb_time(&[0x9e, 0x8b, 0x00, 0x00, 0x00]), Some(0));
        // MJD 51544 = 2000-01-01, 12:34:56 UTC.
        assert_eq!(
            parse_dvb_time(&[0xc9, 0x58, 0x12, 0x34, 0x56]),
            Some(946_730_096)
        );
        // MJD 61396 = 2026-12-22, 20:15:00 UTC.
        assert_eq!(
            parse_dvb_time(&[0xef, 0xd4, 0x20, 0x15, 0x00]),
            Some(1_797_970_500)
        );
        // Undefined (all ones), invalid BCD and short input.
        assert_eq!(parse_dvb_time(&[0xff; 5]), None);
        assert_eq!(parse_dvb_time(&[0xef, 0xd4, 0x2a, 0x15, 0x00]), None);
        assert_eq!(parse_dvb_time(&[0xef, 0xd4]), None);
    }

    #[test]
    fn converts_bcd_duration() {
        assert_eq!(parse_dvb_duration(&[0x01, 0x00, 0x00]), 3600);
        assert_eq!(parse_dvb_duration(&[0x00, 0x30, 0x00]), 1800);
        assert_eq!(parse_dvb_duration(&[0xff, 0xff, 0xff]), 0);
        assert_eq!(parse_dvb_duration(&[0x00, 0x60, 0x00]), 0);
        assert_eq!(parse_dvb_duration(&[0x00]), 0);
    }
}
