//! TIFF 6.0 header and IFD parsing, shared by the decoder and the demuxer.
//!
//! Mirrors FFmpeg's `libavcodec/tiff_common.c` (`ff_tdecode_header`,
//! `ff_tread_tag`, `ff_tget*`) and the tag walk in `tiff.c`.

use oxmpeg_core::error::{Error, Result};

/// Build the crate's standard invalid-data error.
pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidData.with_context(format!("tiff: {}", msg.into()))
}

/// TIFF field types we read (FFmpeg `tiff_common.h`).
pub(crate) const TYPE_BYTE: u16 = 1;
pub(crate) const TYPE_SHORT: u16 = 3;
pub(crate) const TYPE_LONG: u16 = 4;
pub(crate) const TYPE_RATIONAL: u16 = 5;

/// Sizes of the TIFF field types indexed by type value
/// (FFmpeg `tiff_common.h:type_sizes`; STRING counts as 100 there).
const TYPE_SIZES: [usize; 14] = [0, 1, 100, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

/// Size in bytes of a field type, or `None` for unknown types.
pub(crate) fn type_size(field_type: u16) -> Option<usize> {
    TYPE_SIZES
        .get(usize::from(field_type))
        .copied()
        .filter(|&s| s > 0)
}

/// Tags whose value is an IFD offset and is therefore always stored out of
/// line (FFmpeg `tiff_common.h:ifd_tags`).
const IFD_TAGS: [u16; 3] = [0x8769, 0x8825, 0xA005];

/// One 12-byte IFD entry with its value location resolved.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Entry {
    pub tag: u16,
    pub field_type: u16,
    pub count: u32,
    /// Position in the file of the first value byte (inline or out of line,
    /// exactly like FFmpeg's `ff_tread_tag` seek).
    pub data_pos: usize,
}

/// One parsed image file directory.
#[derive(Debug)]
pub(crate) struct Ifd {
    pub entries: Vec<Entry>,
    /// Offset of the next IFD (0 terminates the chain).
    pub next: u32,
}

impl Ifd {
    pub fn entry(&self, tag: u16) -> Option<&Entry> {
        self.entries.iter().find(|e| e.tag == tag)
    }
}

/// Byte-level reader over a complete TIFF file with an endianness.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tiff<'a> {
    data: &'a [u8],
    pub le: bool,
}

impl<'a> Tiff<'a> {
    /// Parse the 8-byte header: `II`/`MM`, magic 42 and the first IFD offset.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 8 {
            return Err(invalid("file shorter than the TIFF header"));
        }
        let le = match &data[0..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(invalid("not a TIFF file (bad byte order mark)")),
        };
        let tiff = Self { data, le };
        if tiff.u16_at(2)? != 42 {
            return Err(invalid("bad TIFF magic (expected 42)"));
        }
        Ok(tiff)
    }

    /// Offset of the first IFD from the header.
    pub fn first_ifd(&self) -> Result<u32> {
        self.u32_at(4)
    }

    pub fn u16_at(&self, pos: usize) -> Result<u16> {
        let b = self
            .data
            .get(pos..pos + 2)
            .ok_or_else(|| invalid("read past end of file"))?;
        Ok(if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }

    pub fn u32_at(&self, pos: usize) -> Result<u32> {
        let b = self
            .data
            .get(pos..pos + 4)
            .ok_or_else(|| invalid("read past end of file"))?;
        Ok(if self.le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    /// Parse one IFD at `offset`. Entries whose field type is unknown are
    /// skipped, matching FFmpeg's `goto end` after a failed `ff_tread_tag`.
    pub fn read_ifd(&self, offset: u32) -> Result<Ifd> {
        let pos = offset as usize;
        let count = usize::from(self.u16_at(pos)?);
        let entries_end = pos
            .checked_add(2)
            .and_then(|p| p.checked_add(count * 12))
            .ok_or_else(|| invalid("IFD offset overflow"))?;
        if entries_end > self.data.len() {
            return Err(invalid("IFD extends past end of file"));
        }
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let epos = pos + 2 + i * 12;
            let tag = self.u16_at(epos)?;
            let field_type = self.u16_at(epos + 2)?;
            let n = self.u32_at(epos + 4)?;
            if field_type == 0 || usize::from(field_type) >= TYPE_SIZES.len() {
                continue;
            }
            let value_size = TYPE_SIZES[usize::from(field_type)];
            let is_ifd = IFD_TAGS.contains(&tag);
            let fits_inline = (n as usize).saturating_mul(value_size) <= 4;
            let data_pos = if is_ifd || !fits_inline {
                self.u32_at(epos + 8)? as usize
            } else {
                epos + 8
            };
            entries.push(Entry {
                tag,
                field_type,
                count: n,
                data_pos,
            });
        }
        let next = self.u32_at(entries_end)?;
        Ok(Ifd { entries, next })
    }

    /// Read the `index`-th value of an entry as an unsigned integer.
    /// BYTE, SHORT, LONG and their signed variants are supported.
    pub fn value(&self, e: &Entry, index: usize) -> Result<u32> {
        if index as u64 >= u64::from(e.count) {
            return Err(invalid("value index out of range"));
        }
        self.read_value(e.field_type, e.data_pos, index)
    }

    /// Read one value of `field_type` from `data_pos` (FFmpeg's
    /// `ff_tget` over a `GetByteContext` positioned at the value array).
    pub fn read_value(&self, field_type: u16, data_pos: usize, index: usize) -> Result<u32> {
        let size = type_size(field_type).ok_or_else(|| invalid("unsupported field type"))?;
        let pos = data_pos + index * size;
        match (field_type, size) {
            (TYPE_BYTE, 1) | (6, 1) | (7, 1) => Ok(u32::from(
                *self
                    .data
                    .get(pos)
                    .ok_or_else(|| invalid("value past end of file"))?,
            )),
            (TYPE_SHORT, 2) | (8, 2) => Ok(u32::from(self.u16_at(pos)?)),
            (TYPE_LONG, 4) | (9, 4) | (13, 4) => self.u32_at(pos),
            _ => Err(invalid("field type is not an integer")),
        }
    }

    /// Read the numerator/denominator of a RATIONAL or SRATIONAL entry.
    pub fn rational(&self, e: &Entry) -> Result<(u32, u32)> {
        if e.field_type != TYPE_RATIONAL && e.field_type != 10 {
            return Err(invalid("field type is not a rational"));
        }
        Ok((self.u32_at(e.data_pos)?, self.u32_at(e.data_pos + 4)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_byte_orders() {
        let mut le = vec![b'I', b'I', 42, 0];
        le.extend_from_slice(&8u32.to_le_bytes());
        let t = Tiff::parse(&le).unwrap();
        assert!(t.le);
        assert_eq!(t.first_ifd().unwrap(), 8);

        let mut be = vec![b'M', b'M', 0, 42];
        be.extend_from_slice(&8u32.to_be_bytes());
        let t = Tiff::parse(&be).unwrap();
        assert!(!t.le);
        assert_eq!(t.first_ifd().unwrap(), 8);
    }

    #[test]
    fn rejects_bad_magic_and_short_header() {
        assert!(Tiff::parse(b"").is_err());
        assert!(Tiff::parse(b"II*\0\x08\0\0").is_err());
        let mut bad = vec![b'I', b'I', 43, 0];
        bad.extend_from_slice(&8u32.to_le_bytes());
        assert!(Tiff::parse(&bad).is_err());
        let mut bad = vec![b'X', b'X', 42, 0];
        bad.extend_from_slice(&8u32.to_le_bytes());
        assert!(Tiff::parse(&bad).is_err());
    }
}
