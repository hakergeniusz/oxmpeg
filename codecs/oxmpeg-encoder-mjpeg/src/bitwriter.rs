//! MSB-first bit writer for the entropy-coded segment.
//!
//! Bytes of `0xFF` are stuffed with a following `0x00`, as JPEG requires
//! inside entropy-coded data (so markers stay unambiguous). Final padding
//! uses 1-bits, matching JPEG practice.

/// Accumulating bit writer over a byte vector with 0xFF stuffing.
pub struct BitWriter {
    data: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    /// Write `len` low bits of `code`, most-significant bit first.
    /// `len` must be in 1..=32 (amplitudes and Huffman codes here are <= 16).
    pub fn write_bits(&mut self, code: u32, len: u8) {
        debug_assert!((1..=32).contains(&len));
        self.acc = (self.acc << len) | u64::from(code);
        self.nbits += u32::from(len);
        while self.nbits >= 8 {
            self.nbits -= 8;
            let byte = ((self.acc >> self.nbits) & 0xff) as u8;
            self.data.push(byte);
            if byte == 0xff {
                self.data.push(0x00);
            }
        }
        if self.nbits < 64 {
            self.acc &= (1u64 << self.nbits) - 1;
        }
    }

    /// Pad to a byte boundary with 1-bits and return the coded bytes.
    pub fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.write_bits((1u32 << pad) - 1, pad as u8);
        }
        self.data
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_msb_first() {
        let mut w = BitWriter::new();
        w.write_bits(0b101, 3);
        w.write_bits(0b11, 2);
        // 10111 then pad 111 -> 0xBF
        assert_eq!(w.finish(), vec![0xbf]);
    }

    #[test]
    fn stuffs_ff_bytes() {
        let mut w = BitWriter::new();
        w.write_bits(0xffff, 16);
        assert_eq!(w.finish(), vec![0xff, 0x00, 0xff, 0x00]);
    }

    #[test]
    fn empty_finish_is_empty() {
        assert!(BitWriter::new().finish().is_empty());
    }
}
