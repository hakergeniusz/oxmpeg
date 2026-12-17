//! IFO palette extraction, ported from FFmpeg `parse_ifo_palette()`.
//!
//! A DVD `.IFO` file stores the 16-entry subtitle palette in the subpicture
//! palette of the program chain: the SPU PGC information table offset lives
//! at 0xCC, and 64 bytes of YCrCb+`0` quadruplets live at PGC + 0xA4.

use crate::colorspace::yuv_to_rgb_ccir;

/// Parse the 16-entry subtitle palette out of a `.IFO` file image.
///
/// Returns `None` when the data is not a `DVDVIDEO-VTS` IFO file or the
/// palette cannot be read (FFmpeg logs a warning and keeps the old palette).
pub fn parse_ifo_palette_bytes(data: &[u8]) -> Option<[u32; 16]> {
    if data.len() < 12 || &data[..12] != b"DVDVIDEO-VTS" {
        return None;
    }

    let read_u32 = |pos: u32| -> Option<u32> {
        let pos = pos as usize;
        let bytes = data.get(pos..pos.checked_add(4)?)?;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };

    // uint32_t arithmetic in C wraps; offsets past EOF simply fail to read.
    let sp_pgci = read_u32(0xCC)?;
    let pgci = sp_pgci.wrapping_mul(2048);
    let off_pgc = read_u32(pgci.wrapping_add(0x0C))?;
    let pgc = pgci.wrapping_add(off_pgc);
    let palette_at = pgc.wrapping_add(0xA4);
    let yuv = data.get(palette_at as usize..(palette_at as usize).checked_add(64)?)?;

    let mut palette = [0u32; 16];
    let mut at = 0usize;
    for entry in &mut palette {
        // Each entry is (skip, y, cr, cb).
        at += 1;
        let y = i32::from(yuv[at]);
        at += 1;
        let cr = i32::from(yuv[at]);
        at += 1;
        let cb = i32::from(yuv[at]);
        at += 1;
        let (r, g, b) = yuv_to_rgb_ccir(y, cb, cr);
        *entry = (u32::from(r) << 16) + (u32::from(g) << 8) + u32::from(b);
    }
    Some(palette)
}

/// Read and parse the palette from an IFO file on disk.
pub fn parse_ifo_palette(path: &std::path::Path) -> Option<[u32; 16]> {
    let data = std::fs::read(path).ok()?;
    parse_ifo_palette_bytes(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PGCI_SECTOR: u32 = 1;
    const PGC_OFFSET: u32 = 0x100;

    fn palette_offset() -> usize {
        (PGCI_SECTOR * 2048) as usize + PGC_OFFSET as usize + 0xA4
    }

    fn ifo_with_palette(entries: &[[u8; 4]; 16]) -> Vec<u8> {
        // SPU PGC info table at sector 1 (offset 2048), PGC at +0x100,
        // palette at PGC + 0xA4.
        let mut data = vec![0u8; palette_offset() + 64];
        data[..12].copy_from_slice(b"DVDVIDEO-VTS");
        data[0xCC..0xD0].copy_from_slice(&PGCI_SECTOR.to_be_bytes());
        let pgci = (PGCI_SECTOR * 2048) as usize;
        data[pgci + 0x0C..pgci + 0x10].copy_from_slice(&PGC_OFFSET.to_be_bytes());
        let palette = palette_offset();
        for (i, e) in entries.iter().enumerate() {
            data[palette + 4 * i..palette + 4 * i + 4].copy_from_slice(e);
        }
        data
    }

    #[test]
    fn parses_palette_from_ifo_layout() {
        let mut entries = [[0u8, 16, 128, 128]; 16];
        entries[1] = [0, 235, 128, 128];
        entries[2] = [0, 81, 240, 90];
        let data = ifo_with_palette(&entries);
        let palette = parse_ifo_palette_bytes(&data).unwrap();
        assert_eq!(palette[0], 0);
        assert_eq!(palette[1], 0x00ff_ffff);
        let (r, g, b) = yuv_to_rgb_ccir(81, 90, 240);
        assert_eq!(
            palette[2],
            (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
        );
    }

    #[test]
    fn rejects_non_ifo_and_truncated_data() {
        assert_eq!(parse_ifo_palette_bytes(b"not an ifo file"), None);
        let mut data = ifo_with_palette(&[[0, 16, 128, 128]; 16]);
        data.truncate(palette_offset() + 63);
        assert_eq!(parse_ifo_palette_bytes(&data), None);
    }

    #[test]
    fn out_of_range_offsets_yield_none() {
        let mut data = ifo_with_palette(&[[0, 16, 128, 128]; 16]);
        data[0xCC..0xD0].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(parse_ifo_palette_bytes(&data), None);
    }
}
