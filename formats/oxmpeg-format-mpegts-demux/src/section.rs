//! MPEG-TS PSI section reassembly, ported from FFmpeg's `write_section_data()`,
//! `skip_identical()`, `parse_section_header()` and the CRC check in
//! `libavformat/mpegts.c`, plus multi-section table reassembly
//! (ISO/IEC 13818-1 2.4.4) that FFmpeg only tracks in its section header.

use crate::constants::{MAX_SECTION_SIZE, STUFFING_BYTE};
use tracing::trace;

/// The kind of PSI section carried by a PID, used to pick the callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Pat,
    Pmt,
    Sdt,
    Eit,
}

/// `MpegTSSectionFilter` in FFmpeg `mpegts.c` (the fields used here).
#[derive(Debug, Clone)]
pub struct SectionFilter {
    pub kind: SectionKind,
    buf: Vec<u8>,
    section_h_size: Option<usize>,
    end_of_section_reached: bool,
    last_ver: Option<u8>,
    last_crc: u32,
    check_crc: bool,
}

impl SectionFilter {
    pub fn new(kind: SectionKind, check_crc: bool) -> Self {
        Self {
            kind,
            buf: Vec::with_capacity(MAX_SECTION_SIZE),
            section_h_size: None,
            end_of_section_reached: false,
            last_ver: None,
            last_crc: 0,
            check_crc,
        }
    }

    /// `skip_identical()` in FFmpeg `mpegts.c`.
    pub fn skip_identical(&mut self, version: u8, crc: u32) -> bool {
        if self.last_ver == Some(version) && self.last_crc == crc {
            return true;
        }
        self.last_ver = Some(version);
        self.last_crc = crc;
        false
    }

    /// Forget the last seen version so the next table is parsed again.
    /// FFmpeg does this on every seek (`last_ver = -1`).
    pub fn reset(&mut self) {
        self.last_ver = None;
        self.last_crc = 0;
    }

    /// `write_section_data()` in FFmpeg `mpegts.c`. Returns every complete
    /// section found in the reassembled buffer.
    pub fn write_data(&mut self, data: &[u8], is_start: bool) -> Vec<Vec<u8>> {
        if is_start {
            self.buf.clear();
            self.buf.extend_from_slice(data);
            self.section_h_size = None;
            self.end_of_section_reached = false;
        } else {
            if self.end_of_section_reached {
                return Vec::new();
            }
            let len = (MAX_SECTION_SIZE - self.buf.len()).min(data.len());
            self.buf.extend_from_slice(&data[..len]);
        }

        let mut sections = Vec::new();
        let mut offset = 0usize;
        while self.buf.len() - offset > 0 && self.buf[offset] != STUFFING_BYTE {
            /* compute section length if possible */
            if self.section_h_size.is_none() && self.buf.len() - offset >= 3 {
                let len = ((self.buf[offset + 1] as usize & 0x0f) << 8
                    | self.buf[offset + 2] as usize)
                    + 3;
                if len > MAX_SECTION_SIZE {
                    return sections;
                }
                self.section_h_size = Some(len);
            }

            if let Some(len) = self.section_h_size {
                if self.buf.len() - offset >= len {
                    self.end_of_section_reached = true;
                    let section = self.buf[offset..offset + len].to_vec();
                    if !self.check_crc || crc_valid(&section) {
                        sections.push(section);
                    } else {
                        trace!(tid = section[0], "PSI section with invalid CRC dropped");
                    }
                    offset += len;
                    self.section_h_size = None;
                } else {
                    self.section_h_size = None;
                    self.end_of_section_reached = false;
                    break;
                }
            } else {
                break;
            }
        }
        sections
    }
}

/// The section header parsed by `parse_section_header()` in `mpegts.c`.
#[derive(Debug, Clone)]
pub struct SectionHeader {
    pub tid: u8,
    /// Table id extension: transport_stream_id for PAT, program_number for PMT.
    pub id: u16,
    pub version: u8,
    pub current_next: u8,
    pub sec_num: u8,
    pub last_sec_num: u8,
}

/// `parse_section_header()` in FFmpeg `mpegts.c`. `section` includes the
/// trailing CRC, which is excluded from the parse range (`p_end = end - 4`).
pub fn parse_section_header(section: &[u8]) -> Option<SectionHeader> {
    if section.len() < 12 {
        return None;
    }
    let end = section.len() - 4;
    let tid = *section.first()?;
    let id = u16::from_be_bytes([*section.get(3)?, *section.get(4)?]);
    let val = *section.get(5)?;
    let version = (val >> 1) & 0x1f;
    let current_next = val & 0x01;
    let sec_num = *section.get(6)?;
    let last_sec_num = *section.get(7)?;
    if 8 > end {
        return None;
    }
    Some(SectionHeader {
        tid,
        id,
        version,
        current_next,
        sec_num,
        last_sec_num,
    })
}

/// One table reassembled from all its PSI sections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    /// Every section of the table, in `section_number` order.
    pub sections: Vec<Vec<u8>>,
    /// Whether this table's `version_number` differs from the last one seen
    /// by the assembler, i.e. previously applied table data is now stale.
    pub version_changed: bool,
}

/// Reassembles a multi-section PSI table (ISO/IEC 13818-1 2.4.4).
///
/// Sections are keyed by table id extension and `version_number`: a section
/// announcing a different version starts a new table and drops any partially
/// received sections of the previous one. The table is returned once, in
/// section order, when every `section_number` from 0 through
/// `last_section_number` has arrived; retransmitted duplicates are ignored
/// until the version changes again.
#[derive(Debug, Default)]
pub struct TableAssembler {
    id: Option<u16>,
    version: Option<u8>,
    last_section_number: u8,
    sections: Vec<Option<Vec<u8>>>,
    complete: bool,
    /// Set when a version change discarded the table being assembled, and
    /// reported on the next completed table.
    pending_version_changed: bool,
}

impl TableAssembler {
    /// Feed one complete, CRC-checked section. Returns the table when this
    /// section completes it.
    pub fn push(&mut self, h: &SectionHeader, section: &[u8]) -> Option<Table> {
        if h.sec_num > h.last_sec_num {
            return None;
        }
        if self.id != Some(h.id)
            || self.version != Some(h.version)
            || self.last_section_number != h.last_sec_num
        {
            let version_changed = self.version.is_some() && self.version != Some(h.version);
            self.pending_version_changed |= version_changed;
            self.id = Some(h.id);
            self.version = Some(h.version);
            self.last_section_number = h.last_sec_num;
            self.sections = vec![None; h.last_sec_num as usize + 1];
            self.complete = false;
            if version_changed {
                trace!(
                    id = h.id,
                    version = h.version,
                    "PSI table version changed, reassembling"
                );
            }
        }
        if self.complete {
            return None;
        }
        let slot = &mut self.sections[h.sec_num as usize];
        if slot.as_deref() == Some(section) {
            return None;
        }
        *slot = Some(section.to_vec());
        if self.sections.iter().any(Option::is_none) {
            return None;
        }
        self.complete = true;
        let version_changed = std::mem::take(&mut self.pending_version_changed);
        Some(Table {
            sections: self.sections.iter().flatten().cloned().collect(),
            version_changed,
        })
    }

    /// Forget the partial table (e.g. after a seek).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// CRC-32/MPEG-2 (`AV_CRC_32_IEEE` in FFmpeg) update: polynomial 0x04C11DB7,
/// initial value 0xFFFFFFFF, no reflection, no final XOR.
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// CRC-32/MPEG-2 of `data`, as FFmpeg's `av_crc(av_crc_get_table(AV_CRC_32_IEEE), -1, ...)`.
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0xffff_ffff, data)
}

/// A section carrying its CRC in the last four bytes hashes to zero.
pub fn crc_valid(section: &[u8]) -> bool {
    section.len() >= 4 && crc32(section) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Append a CRC-32/MPEG-2 to a section body so `crc_valid()` succeeds.
    fn append_crc(body: &[u8]) -> Vec<u8> {
        let mut out = body.to_vec();
        out.extend_from_slice(&crc32(body).to_be_bytes());
        out
    }

    /// A minimal PAT section with the given version and section numbering,
    /// carrying `entries` as `(program_number, PMT PID)` pairs.
    fn pat_section(version: u8, sec_num: u8, last_sec_num: u8, entries: &[(u16, u16)]) -> Vec<u8> {
        let mut body = Vec::new();
        for &(sid, pid) in entries {
            body.extend_from_slice(&sid.to_be_bytes());
            body.extend_from_slice(&(0xe000 | pid).to_be_bytes());
        }
        let mut s = vec![
            0x00,
            0xb0 | (((5 + body.len() + 4) >> 8) as u8 & 0x0f),
            (5 + body.len() + 4) as u8,
            0x00,
            0x01,
            0xc1 | (version << 1),
            sec_num,
            last_sec_num,
        ];
        s.extend_from_slice(&body);
        append_crc(&s)
    }

    fn header(section: &[u8]) -> SectionHeader {
        parse_section_header(section).unwrap()
    }

    #[test]
    fn validates_section_crc() {
        let body = [
            0x00, 0xb0, 0x0d, 0x00, 0x01, 0xc1, 0x00, 0x00, 0x00, 0x01, 0xe0, 0x10,
        ];
        let section = append_crc(&body);
        assert!(crc_valid(&section));
        assert_eq!(crc32(&section), 0);
        let mut bad = section.clone();
        bad[3] ^= 0xff;
        assert!(!crc_valid(&bad));
        assert_ne!(crc32(&bad), 0);
        // A truncated section is never valid.
        assert!(!crc_valid(&section[..2]));
    }

    #[test]
    fn parses_section_header() {
        let section = pat_section(3, 1, 4, &[(1, 0x1000)]);
        let h = header(&section);
        assert_eq!(h.tid, 0x00);
        assert_eq!(h.id, 1);
        assert_eq!(h.version, 3);
        assert_eq!(h.current_next, 1);
        assert_eq!(h.sec_num, 1);
        assert_eq!(h.last_sec_num, 4);
    }

    #[test]
    fn reassembles_section_across_payloads() {
        let body = [
            0x00, 0xb0, 0x0d, 0x00, 0x01, 0xc1, 0x00, 0x00, 0x00, 0x01, 0xe0, 0x10,
        ];
        let section = append_crc(&body);
        let mut filter = SectionFilter::new(SectionKind::Pat, true);
        assert!(filter.write_data(&section[..8], true).is_empty());
        let out = filter.write_data(&section[8..], false);
        assert_eq!(out, vec![section]);
    }

    #[test]
    fn rejects_section_with_corrupted_crc() {
        let mut section = pat_section(0, 0, 0, &[(1, 0x1000)]);
        let last = section.len() - 1;
        section[last] ^= 0x55;
        let mut filter = SectionFilter::new(SectionKind::Pat, true);
        assert!(filter.write_data(&section, true).is_empty());
        // Without CRC checking the section is still handed out.
        let mut unchecked = SectionFilter::new(SectionKind::Pat, false);
        assert_eq!(unchecked.write_data(&section, true), vec![section]);
    }

    #[test]
    fn assembles_multi_section_table_in_order() {
        let s0 = pat_section(0, 0, 1, &[(1, 0x1000)]);
        let s1 = pat_section(0, 1, 1, &[(2, 0x1010)]);
        let mut assembler = TableAssembler::default();
        // Out-of-order arrival: the table is only complete after both.
        assert!(assembler.push(&header(&s1), &s1).is_none());
        let table = assembler.push(&header(&s0), &s0).unwrap();
        assert_eq!(table.sections, vec![s0.clone(), s1.clone()]);
        assert!(!table.version_changed);
        // Retransmissions of a complete table are ignored.
        assert!(assembler.push(&header(&s0), &s0).is_none());
        assert!(assembler.push(&header(&s1), &s1).is_none());
    }

    #[test]
    fn version_change_discards_partial_table() {
        let old0 = pat_section(0, 0, 1, &[(1, 0x1000)]);
        let new0 = pat_section(1, 0, 1, &[(2, 0x1020)]);
        let new1 = pat_section(1, 1, 1, &[(3, 0x1030)]);
        let mut assembler = TableAssembler::default();
        // Only half of version 0 arrives.
        assert!(assembler.push(&header(&old0), &old0).is_none());
        // Version 1 starts a fresh table: version 0's section 0 must not
        // count as version 1's, so nothing is complete yet.
        assert!(assembler.push(&header(&new0), &new0).is_none());
        let table = assembler.push(&header(&new1), &new1).unwrap();
        assert!(table.version_changed);
        assert_eq!(table.sections, vec![new0.clone(), new1.clone()]);
        // Retransmissions of the completed table are ignored.
        assert!(assembler.push(&header(&new0), &new0).is_none());
        assert!(assembler.push(&header(&new1), &new1).is_none());
    }

    #[test]
    fn reset_forgets_the_table() {
        let s0 = pat_section(7, 0, 0, &[(1, 0x1000)]);
        let mut assembler = TableAssembler::default();
        assert!(assembler.push(&header(&s0), &s0).is_some());
        assembler.reset();
        let table = assembler.push(&header(&s0), &s0).unwrap();
        assert!(!table.version_changed);
        assert_eq!(table.sections, vec![s0]);
    }
}
