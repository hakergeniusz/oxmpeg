//! MSB-first bit writer, the inverse of [`crate::bitreader::BitReader`].
//!
//! Speex packs fields most-significant bit first, so the writer appends bits
//! from the top of each field, filling bytes from bit 7 down to bit 0.

pub struct BitWriter {
    data: Vec<u8>,
    /// Bit index of the next bit to write.
    pos: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
        }
    }

    /// `speex_bits_pack()`: write the `n` low bits of `value`, MSB first.
    pub fn write_bits(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.bit((value >> i) & 1);
        }
    }

    /// `speex_bits_pack(..., 1)`.
    pub fn write_bit(&mut self, value: u32) {
        self.bit(value & 1);
    }

    fn bit(&mut self, v: u32) {
        let byte = self.pos >> 3;
        if byte == self.data.len() {
            self.data.push(0);
        }
        if v != 0 {
            self.data[byte] |= 1 << (7 - (self.pos & 7));
        }
        self.pos += 1;
    }

    /// Number of bits written so far.
    pub fn len_bits(&self) -> usize {
        self.pos
    }

    /// `speex_bits_write()`: flush to whole bytes, zero-padding the last one.
    pub fn into_bytes(self) -> Vec<u8> {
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
    use crate::bitreader::BitReader;

    #[test]
    fn roundtrips_through_bitreader() {
        let mut w = BitWriter::new();
        w.write_bit(0);
        w.write_bits(5, 4);
        w.write_bits(0b1011, 4);
        w.write_bits(0x1ff, 9);
        w.write_bits(0, 7);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.get_bits1(), 0);
        assert_eq!(r.get_bits(4), 5);
        assert_eq!(r.get_bits(4), 0b1011);
        assert_eq!(r.get_bits(9), 0x1ff);
        assert_eq!(r.get_bits(7), 0);
    }

    #[test]
    fn pads_final_byte_with_zeros() {
        let mut w = BitWriter::new();
        w.write_bits(1, 1);
        assert_eq!(w.len_bits(), 1);
        assert_eq!(w.into_bytes(), vec![0x80]);
    }
}
