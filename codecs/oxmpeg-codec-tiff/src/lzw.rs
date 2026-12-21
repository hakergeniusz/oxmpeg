//! TIFF variant of the LZW decoder, a direct port of FFmpeg
//! `libavcodec/lzw.c` in `FF_LZW_TIFF` mode (MSB-first codes, early code-size
//! change via `extra_slot = 1`).

const LZW_MAXBITS: u32 = 12;
const LZW_SIZTABLE: usize = 1 << LZW_MAXBITS;

const MASK: [u32; 17] = [
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F, 0x00FF, 0x01FF, 0x03FF, 0x07FF,
    0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF, 0xFFFF,
];

pub(crate) struct LzwDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    bbits: u32,
    bbuf: u32,
    cursize: u32,
    curmask: u32,
    codesize: u32,
    clear_code: u32,
    /// Becomes -1 after the end code, disabling further output (FFmpeg).
    end_code: i32,
    newcodes: u32,
    top_slot: u32,
    extra_slot: u32,
    slot: u32,
    fc: i32,
    oc: i32,
    sp: usize,
    stack: [u8; LZW_SIZTABLE],
    suffix: [u8; LZW_SIZTABLE],
    prefix: [u16; LZW_SIZTABLE],
}

impl<'a> LzwDecoder<'a> {
    /// `ff_lzw_decode_init(p, 8, src, size, FF_LZW_TIFF)`.
    pub fn new(data: &'a [u8]) -> Self {
        let codesize = 8;
        let cursize = codesize + 1;
        let clear_code = 1 << codesize;
        let mut dec = Self {
            data,
            pos: 0,
            bbits: 0,
            bbuf: 0,
            cursize,
            curmask: MASK[cursize as usize],
            codesize,
            clear_code,
            end_code: (clear_code + 1) as i32,
            newcodes: clear_code + 2,
            top_slot: 1 << cursize,
            extra_slot: 1,
            slot: clear_code + 2,
            fc: -1,
            oc: -1,
            sp: 0,
            stack: [0; LZW_SIZTABLE],
            suffix: [0; LZW_SIZTABLE],
            prefix: [0; LZW_SIZTABLE],
        };
        dec.slot = dec.newcodes;
        dec
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// One code, MSB-first (FFmpeg `lzw_get_code`, TIFF branch).
    fn get_code(&mut self) -> u32 {
        if self.bbits < self.cursize && self.bytes_left() == 0 {
            return self.end_code as u32;
        }
        while self.bbits < self.cursize {
            self.bbuf = (self.bbuf << 8) | u32::from(self.get_byte());
            self.bbits += 8;
        }
        let c = self.bbuf >> (self.bbits - self.cursize);
        self.bbits -= self.cursize;
        c & self.curmask
    }

    /// Decode up to `out.len()` bytes (`ff_lzw_decode`); returns how many
    /// bytes were produced.
    pub fn decode(&mut self, out: &mut [u8]) -> usize {
        if self.end_code < 0 || out.is_empty() {
            return 0;
        }
        let mut written = 0usize;
        let mut oc = self.oc;
        let mut fc = self.fc;
        let mut sp = self.sp;
        'outer: loop {
            // Output full: save state and return without latching the end
            // code (FFmpeg's `goto the_end`).
            if written == out.len() {
                self.sp = sp;
                self.oc = oc;
                self.fc = fc;
                return written;
            }
            while sp > 0 {
                sp -= 1;
                out[written] = self.stack[sp];
                written += 1;
                if written == out.len() {
                    self.sp = sp;
                    self.oc = oc;
                    self.fc = fc;
                    return written;
                }
            }
            let c = self.get_code();
            if c as i32 == self.end_code {
                break;
            } else if c == self.clear_code {
                self.cursize = self.codesize + 1;
                self.curmask = MASK[self.cursize as usize];
                self.slot = self.newcodes;
                self.top_slot = 1 << self.cursize;
                fc = -1;
                oc = -1;
            } else {
                let mut code = c;
                if code == self.slot && fc >= 0 {
                    if sp >= LZW_SIZTABLE {
                        break;
                    }
                    self.stack[sp] = fc as u8;
                    sp += 1;
                    code = oc as u32;
                } else if code >= self.slot {
                    break;
                }
                while code >= self.newcodes {
                    if sp >= LZW_SIZTABLE {
                        break 'outer;
                    }
                    self.stack[sp] = self.suffix[code as usize];
                    sp += 1;
                    code = u32::from(self.prefix[code as usize]);
                }
                if sp >= LZW_SIZTABLE {
                    break;
                }
                self.stack[sp] = code as u8;
                sp += 1;
                if self.slot < self.top_slot && oc >= 0 {
                    self.suffix[self.slot as usize] = code as u8;
                    self.prefix[self.slot as usize] = oc as u16;
                    self.slot += 1;
                }
                fc = code as i32;
                oc = c as i32;
                if self.slot >= self.top_slot - self.extra_slot && self.cursize < LZW_MAXBITS {
                    self.top_slot <<= 1;
                    self.cursize += 1;
                    self.curmask = MASK[self.cursize as usize];
                }
            }
        }
        self.end_code = -1;
        self.sp = sp;
        self.oc = oc;
        self.fc = fc;
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack 9-bit MSB-first codes, the TIFF LZW layout.
    fn pack(codes: &[u32]) -> Vec<u8> {
        let mut bits: u64 = 0;
        let mut nbits = 0u32;
        let mut out = Vec::new();
        for &c in codes {
            bits = (bits << 9) | u64::from(c);
            nbits += 9;
            while nbits >= 8 {
                out.push((bits >> (nbits - 8)) as u8);
                nbits -= 8;
            }
        }
        if nbits > 0 {
            out.push((bits << (8 - nbits)) as u8);
        }
        out
    }

    #[test]
    fn decodes_literal_and_dictionary_codes() {
        // clear, 'A', 'B', 258 ("AB"), end -> "ABAB"
        let data = pack(&[256, 65, 66, 258, 257]);
        let mut dec = LzwDecoder::new(&data);
        let mut out = [0u8; 4];
        assert_eq!(dec.decode(&mut out), 4);
        assert_eq!(&out, b"ABAB");
    }

    #[test]
    fn clear_code_resets_the_dictionary() {
        // clear, 'A', 'B', clear, 'C', end -> "AB" then "C"
        let data = pack(&[256, 65, 66, 256, 67, 257]);
        let mut dec = LzwDecoder::new(&data);
        let mut out = [0u8; 3];
        assert_eq!(dec.decode(&mut out), 3);
        assert_eq!(&out, b"ABC");
    }

    #[test]
    fn short_output_stops_at_end_code() {
        let data = pack(&[256, 65, 257]);
        let mut dec = LzwDecoder::new(&data);
        let mut out = [0u8; 8];
        assert_eq!(dec.decode(&mut out), 1);
        assert_eq!(out[0], b'A');
        // end_code is latched: further decodes produce nothing
        assert_eq!(dec.decode(&mut out), 0);
    }
}
