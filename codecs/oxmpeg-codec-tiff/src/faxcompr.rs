//! CCITT fax (Group 3/4 and RLE) decoding tables and VLC helpers.
//!
//! Tables transcribed from FFmpeg `libavcodec/faxcompr.c`
//! (`ccitt_syms`, `ccitt_codes_bits`, `ccitt_codes_lens`,
//! `ccitt_group3_2d_bits`, `ccitt_group3_2d_lens`); the VLC tables are
//! rebuilt as prefix lookups instead of FFmpeg's multi-level `VLCElem`
//! arrays.

/// Runs for the CCITT codes: terminal runs 0..=63 then make-up runs.
pub(crate) const CCITT_SYMS: [u16; 104] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 128, 192, 256, 320, 384, 448, 512,
    576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536, 1600,
    1664, 1728, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2304, 2368, 2432, 2496, 2560,
];

/// Code lengths for the white (0) and black (1) run codes.
pub(crate) const CCITT_CODES_LENS: [[u8; 104]; 2] = [
    [
        8, 6, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        8, 8, 8, 8, 5, 5, 6, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 6,
        9, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ],
    [
        10, 3, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 7, 8, 8, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 10, 12, 12, 12, 12, 12, 12, 13,
        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 11, 11, 11, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12,
    ],
];

/// Code values for the white (0) and black (1) run codes.
pub(crate) const CCITT_CODES_BITS: [[u16; 104]; 2] = [
    [
        0x35, 0x07, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x13, 0x14, 0x07, 0x08, 0x08, 0x03, 0x34,
        0x35, 0x2A, 0x2B, 0x27, 0x0C, 0x08, 0x17, 0x03, 0x04, 0x28, 0x2B, 0x13, 0x24, 0x18, 0x02,
        0x03, 0x1A, 0x1B, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D,
        0x04, 0x05, 0x0A, 0x0B, 0x52, 0x53, 0x54, 0x55, 0x24, 0x25, 0x58, 0x59, 0x5A, 0x5B, 0x4A,
        0x4B, 0x32, 0x33, 0x34, 0x1B, 0x12, 0x17, 0x37, 0x36, 0x37, 0x64, 0x65, 0x68, 0x67, 0xCC,
        0xCD, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xDB, 0x98, 0x99, 0x9A, 0x18,
        0x9B, 0x08, 0x0C, 0x0D, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x1C, 0x1D, 0x1E, 0x1F,
    ],
    [
        0x37, 0x02, 0x03, 0x02, 0x03, 0x03, 0x02, 0x03, 0x05, 0x04, 0x04, 0x05, 0x07, 0x04, 0x07,
        0x18, 0x17, 0x18, 0x08, 0x67, 0x68, 0x6C, 0x37, 0x28, 0x17, 0x18, 0xCA, 0xCB, 0xCC, 0xCD,
        0x68, 0x69, 0x6A, 0x6B, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0x6C, 0x6D, 0xDA, 0xDB, 0x54,
        0x55, 0x56, 0x57, 0x64, 0x65, 0x52, 0x53, 0x24, 0x37, 0x38, 0x27, 0x28, 0x58, 0x59, 0x2B,
        0x2C, 0x5A, 0x66, 0x67, 0x0F, 0xC8, 0xC9, 0x5B, 0x33, 0x34, 0x35, 0x6C, 0x6D, 0x4A, 0x4B,
        0x4C, 0x4D, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x52, 0x53, 0x54, 0x55, 0x5A, 0x5B, 0x64,
        0x65, 0x08, 0x0C, 0x0D, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x1C, 0x1D, 0x1E, 0x1F,
    ],
];

/// Code lengths for the Group 3 two-dimensional mode codes.
pub(crate) const CCITT_GROUP3_2D_LENS: [u8; 11] = [4, 3, 7, 6, 3, 1, 3, 6, 7, 7, 9];

/// Code values for the Group 3 two-dimensional mode codes.
pub(crate) const CCITT_GROUP3_2D_BITS: [u16; 11] = [1, 1, 2, 2, 2, 1, 3, 3, 3, 1, 1];

use std::collections::HashMap;
use std::sync::OnceLock;

use oxmpeg_core::error::Result;

use crate::ifd::invalid;

/// MSB-first bit reader over a byte slice (FFmpeg `GetBitContext`).
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bit(&self, pos: usize) -> u32 {
        self.data
            .get(pos / 8)
            .map(|b| u32::from((b >> (7 - pos % 8)) & 1))
            .unwrap_or(0)
    }

    /// Peek `n` bits; past the end reads zeros (FFmpeg's padded buffer).
    fn show(&self, n: usize) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            v = (v << 1) | self.bit(self.pos + i);
        }
        v
    }

    fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    fn get_bit(&mut self) -> u32 {
        let b = self.bit(self.pos);
        self.pos += 1;
        b
    }

    fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
}

/// Prefix code lookup built from FFmpeg's code/length arrays.
struct Vlc {
    map: HashMap<(u8, u16), u16>,
    max_len: u8,
}

impl Vlc {
    fn new(lens: &[u8], codes: &[u16], syms: &[u16]) -> Self {
        let mut map = HashMap::new();
        let mut max_len = 0;
        for i in 0..lens.len() {
            if lens[i] == 0 {
                continue;
            }
            map.insert((lens[i], codes[i]), syms[i]);
            max_len = max_len.max(lens[i]);
        }
        Self { map, max_len }
    }

    /// `get_vlc2`: read the next code, returning its symbol or -1.
    fn get(&self, r: &mut BitReader) -> i32 {
        for len in 1..=self.max_len {
            let code = r.show(len as usize) as u16;
            if let Some(&sym) = self.map.get(&(len, code)) {
                r.skip(len as usize);
                return i32::from(sym);
            }
        }
        -1
    }
}

fn run_vlcs() -> &'static [Vlc; 2] {
    static VLCS: OnceLock<[Vlc; 2]> = OnceLock::new();
    VLCS.get_or_init(|| {
        let syms = CCITT_SYMS;
        [0, 1].map(|t| Vlc::new(&CCITT_CODES_LENS[t], &CCITT_CODES_BITS[t], &syms))
    })
}

fn group3_2d_vlc() -> &'static Vlc {
    static VLC: OnceLock<Vlc> = OnceLock::new();
    VLC.get_or_init(|| {
        let syms: Vec<u16> = (0..11).collect();
        Vlc::new(&CCITT_GROUP3_2D_LENS, &CCITT_GROUP3_2D_BITS, &syms)
    })
}

/// FFmpeg `decode_uncompressed`: mixed-mode bit sequences inside G3/G4.
fn decode_uncompressed(
    r: &mut BitReader,
    pix_left: &mut u32,
    runs: &mut Vec<i32>,
    runend: usize,
    mode: &mut i32,
) -> Result<i32> {
    let mut eob = 0;
    let mut newmode = 0;
    let mut saved_run = 0i32;
    loop {
        let mut cw = 0i32;
        let mut codes = [0i32; 2];
        let mut cwi;
        loop {
            cwi = r.show(11) as i32;
            if cwi == 0 {
                return Err(invalid("invalid uncompressed codeword"));
            }
            cwi = 10 - (31 - cwi.leading_zeros() as i32);
            if (r.bits_left() as i32) < cwi + 1 {
                return Err(invalid("uncompressed code past end of data"));
            }
            r.skip((cwi + 1) as usize);
            if cwi > 5 {
                newmode = r.get_bit() as i32;
                eob = 1;
                cwi -= 6;
            }
            cw += cwi;
            if cwi != 5 {
                break;
            }
        }
        codes[0] = cw;
        codes[1] = 1 - eob;
        for (k, &code) in codes.iter().enumerate() {
            if code != 0 {
                if *mode == 1 - k as i32 {
                    runs.push(saved_run);
                    if runs.len() >= runend {
                        return Err(invalid("uncompressed run overrun"));
                    }
                    if *pix_left <= saved_run as u32 {
                        return Err(invalid("uncompressed run went out of bounds"));
                    }
                    *pix_left -= saved_run as u32;
                    saved_run = 0;
                    *mode = 1 - *mode;
                }
                saved_run += code;
            }
        }
        if eob != 0 {
            break;
        }
    }
    runs.push(saved_run);
    if runs.len() >= runend {
        return Err(invalid("uncompressed run overrun"));
    }
    if *pix_left <= saved_run as u32 {
        if *pix_left == saved_run as u32 {
            return Ok(1);
        }
        return Err(invalid("uncompressed run went out of bounds"));
    }
    *pix_left -= saved_run as u32;
    *mode = 1 - *mode;
    if newmode != *mode {
        runs.push(0);
        if runs.len() >= runend {
            return Err(invalid("uncompressed run overrun"));
        }
        *mode = newmode;
    }
    Ok(0)
}

/// FFmpeg `decode_group3_1d_line`: a run-length coded line.
fn decode_group3_1d_line(
    r: &mut BitReader,
    mut pix_left: u32,
    runs: &mut Vec<i32>,
    runend: usize,
) -> Result<()> {
    let mut mode = 0usize;
    let mut run = 0u32;
    loop {
        if r.bits_left() == 0 {
            return Err(invalid("fax line past end of data"));
        }
        let t = run_vlcs()[mode].get(r);
        run = run.wrapping_add(t as u32);
        if t < 64 {
            runs.push(run as i32);
            if runs.len() >= runend {
                return Err(invalid("fax run overrun"));
            }
            if pix_left <= run {
                if pix_left == run {
                    break;
                }
                return Err(invalid("fax run went out of bounds"));
            }
            pix_left -= run;
            run = 0;
            mode ^= 1;
        } else if t == -1 {
            if r.bits_left() > 12 && r.show(12) == 15 {
                r.skip(12);
                let mut m = mode as i32;
                let ret = decode_uncompressed(r, &mut pix_left, runs, runend, &mut m)?;
                mode = m as usize;
                if ret != 0 {
                    break;
                }
            } else {
                return Err(invalid("incorrect fax code"));
            }
        }
    }
    runs.push(0);
    Ok(())
}

/// FFmpeg `decode_group3_2d_line`: one line coded against the previous one.
fn decode_group3_2d_line(
    r: &mut BitReader,
    width: u32,
    runs: &mut Vec<i32>,
    runend: usize,
    reference: &[i32],
) -> Result<()> {
    let width = i64::from(width);
    let mut mode = 0i32;
    let mut saved_run = 0i64;
    let mut ref_idx = 1usize;
    let mut run_off = i64::from(reference[0]);
    let mut offs = 0i64;
    let get_ref = |idx: usize| i64::from(reference.get(idx).copied().unwrap_or(0));
    while offs < width {
        if r.bits_left() == 0 {
            return Err(invalid("fax line past end of data"));
        }
        let cmode = group3_2d_vlc().get(r);
        if cmode == -1 {
            return Err(invalid("incorrect fax mode code"));
        }
        if cmode == 0 {
            // pass mode
            if run_off < width {
                run_off += get_ref(ref_idx);
                ref_idx += 1;
            }
            let run = run_off - offs;
            offs = run_off;
            if run_off < width {
                run_off += get_ref(ref_idx);
                ref_idx += 1;
            }
            if offs > width {
                return Err(invalid("fax run went out of bounds"));
            }
            saved_run += run;
        } else if cmode == 1 {
            // horizontal mode
            for _ in 0..2 {
                let mut run = 0i64;
                loop {
                    if r.bits_left() == 0 {
                        return Err(invalid("fax line past end of data"));
                    }
                    let t = run_vlcs()[mode as usize].get(r);
                    if t == -1 {
                        return Err(invalid("incorrect fax code"));
                    }
                    run += i64::from(t);
                    if t < 64 {
                        break;
                    }
                }
                runs.push((run + saved_run) as i32);
                if runs.len() >= runend {
                    return Err(invalid("fax run overrun"));
                }
                saved_run = 0;
                offs += run;
                if offs > width || run > width {
                    return Err(invalid("fax run went out of bounds"));
                }
                mode = 1 - mode;
            }
        } else if cmode == 9 || cmode == 10 {
            if r.bits_left() < 3 {
                return Err(invalid("fax line past end of data"));
            }
            let xxx = r.show(3);
            r.skip(3);
            if cmode == 9 && xxx == 7 {
                if saved_run != 0 {
                    return Err(invalid("saved run on entering uncompressed mode"));
                }
                let mut pix_left = (width - offs) as u32;
                let ret = decode_uncompressed(r, &mut pix_left, runs, runend, &mut mode)?;
                offs = width - i64::from(pix_left);
                if ret != 0 {
                    break;
                }
            } else {
                return Err(
                    oxmpeg_core::error::Error::PatchwelcomeNotImplemented.with_context(format!(
                        "tiff: fax special mode {cmode} xxx={xxx} is not implemented"
                    )),
                );
            }
        } else {
            // vertical mode
            let run = run_off - offs + i64::from(cmode - 5);
            if ref_idx == 0 {
                return Err(invalid("fax reference index underflow"));
            }
            ref_idx -= 1;
            run_off -= get_ref(ref_idx);
            offs += run;
            if offs > width || run > width {
                return Err(invalid("fax run went out of bounds"));
            }
            runs.push((run + saved_run) as i32);
            if runs.len() >= runend {
                return Err(invalid("fax run overrun"));
            }
            saved_run = 0;
            mode = 1 - mode;
        }
        // sync line pointers
        while offs < width && run_off <= offs {
            run_off += get_ref(ref_idx);
            ref_idx += 1;
            run_off += get_ref(ref_idx);
            ref_idx += 1;
        }
    }
    runs.push(saved_run as i32);
    if saved_run != 0 {
        if runs.len() >= runend {
            return Err(invalid("fax run overrun"));
        }
        runs.push(0);
    }
    Ok(())
}

/// FFmpeg `put_line`: expand runs into a packed 1-bit row.
fn put_line(dst: &mut [u8], size: usize, width: usize, runs: &[i32]) -> Result<()> {
    let out = &mut dst[..size];
    out.fill(0);
    let mut bitpos = 0usize;
    let mut mode: i32 = !0;
    let mut pix_left = width as i64;
    let mut run_idx = 0usize;
    while pix_left > 0 {
        let mut run = i64::from(runs.get(run_idx).copied().unwrap_or(0));
        run_idx += 1;
        if run <= 0 {
            return Err(invalid("fax run made no progress"));
        }
        // C's `mode = ~mode` alternates -1 (all ones) and 0.
        mode = !mode;
        pix_left -= run;
        while run > 16 {
            put_bits(out, &mut bitpos, 16, mode as u32);
            run -= 16;
        }
        if run > 0 {
            put_bits(out, &mut bitpos, run as usize, mode as u32);
        }
    }
    Ok(())
}

/// MSB-first bit writer (FFmpeg `put_sbits`), ignoring writes past the end.
fn put_bits(out: &mut [u8], pos: &mut usize, n: usize, value: u32) {
    for i in (0..n).rev() {
        let bit = ((value >> i) & 1) as u8;
        if *pos / 8 < out.len() {
            out[*pos / 8] |= bit << (7 - *pos % 8);
        }
        *pos += 1;
    }
}

/// FFmpeg `find_group3_syncmarker`: scan for the 12-bit EOL marker.
fn find_group3_syncmarker(r: &mut BitReader, mut srcsize: usize) -> i32 {
    let mut state: u32 = u32::MAX;
    srcsize = srcsize.saturating_sub(r.pos);
    while srcsize > 0 {
        srcsize -= 1;
        state = state.wrapping_add(state).wrapping_add(r.get_bit());
        if state & 0xFFF == 1 {
            return 0;
        }
    }
    -1
}

/// Decode CCITT fax data into a 1-bit plane (FFmpeg `ff_ccitt_unpack`).
/// `compr` is the TIFF compression: 2 (RLE), 3 (Group 3) or 4 (Group 4).
pub(crate) fn ccitt_unpack(
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
    src: &[u8],
    compr: u32,
    opts: u32,
) -> Result<()> {
    const CCITT_RLE: u32 = 2;
    const G3: u32 = 3;
    const G4: u32 = 4;
    let runsize = width + 2;
    let mut runs: Vec<i32> = Vec::with_capacity(runsize);
    let mut reference = vec![0i32; runsize];
    reference[0] = width as i32;
    let mut r = BitReader::new(src);
    let has_eol = r.show(12) == 1 || r.show(16) == 1;
    for j in 0..height {
        runs.clear();
        let ret = if compr == G4 {
            decode_group3_2d_line(&mut r, width as u32, &mut runs, runsize, &reference)
        } else {
            let g3d1 = compr == G3 && opts & 1 == 0;
            if compr != CCITT_RLE && has_eol && find_group3_syncmarker(&mut r, src.len() * 8) < 0 {
                break;
            }
            let res = if compr == CCITT_RLE || g3d1 || r.get_bit() != 0 {
                decode_group3_1d_line(&mut r, width as u32, &mut runs, runsize)
            } else {
                decode_group3_2d_line(&mut r, width as u32, &mut runs, runsize, &reference)
            };
            if compr == CCITT_RLE {
                r.align();
            }
            res
        };
        match ret {
            Ok(()) => {
                put_line(&mut dst[j * stride..], stride, width, &runs)?;
                std::mem::swap(&mut runs, &mut reference);
            }
            Err(e) => {
                if compr == G4 {
                    return Err(e);
                }
                // FFmpeg keeps going with the reference line on error for G3/RLE.
                put_line(&mut dst[j * stride..], stride, width, &reference)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_line_rejects_zero_progress_run() {
        let mut dst = [0u8; 2];
        // A zero run leaves pix_left unchanged and would loop forever.
        let err = put_line(&mut dst, 2, 8, &[0]).unwrap_err();
        assert!(format!("{err}").contains("no progress"));
    }

    #[test]
    fn decode_group3_2d_line_rejects_ref_index_underflow() {
        let mut r = BitReader::new(&[0b0100_1000]);
        let mut runs = Vec::new();
        // Degenerate reference makes the first VL1 leave ref_idx at 0; the next
        // VL1 must not underflow it.
        let err = decode_group3_2d_line(&mut r, 16, &mut runs, 18, &[0, 0]).unwrap_err();
        assert!(format!("{err}").contains("underflow"));
    }
}
