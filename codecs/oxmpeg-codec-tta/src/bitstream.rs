//! LSB-first bit reader matching FFmpeg's `BITSTREAM_READER_LE` GetBitContext
//! (`libavcodec/get_bits.h`). TTA's bitstream is written by `put_bits` in LE
//! mode: the first bit read is the least significant bit of the next byte.

/// Bit reader over a byte slice, consuming bits LSB-first.
pub struct BitReaderLe<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReaderLe<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// Number of unread bits (FFmpeg's `get_bits_left()`).
    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.bit_pos
    }

    /// Read one bit. The caller must ensure a bit is left.
    fn get_bit(&mut self) -> u32 {
        debug_assert!(self.bit_pos < self.data.len() * 8);
        let byte = self.data[self.bit_pos >> 3];
        let bit = (byte >> (self.bit_pos & 7)) & 1;
        self.bit_pos += 1;
        u32::from(bit)
    }

    /// Read `n` bits LSB-first (FFmpeg's `get_bits()` in LE mode). The caller
    /// must ensure `n` bits are left.
    pub fn get_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        debug_assert!(self.bits_left() >= n as usize);
        if n == 0 {
            return 0;
        }
        let byte = self.bit_pos >> 3;
        let shift = self.bit_pos & 7;
        let avail = (self.data.len() - byte).min(8);
        let mut word = 0u64;
        for (i, &b) in self.data[byte..byte + avail].iter().enumerate() {
            word |= u64::from(b) << (8 * i);
        }
        self.bit_pos += n as usize;
        ((word >> shift) as u32) & (u32::MAX >> (32 - n))
    }

    /// `get_unary(gb, stop, len)`: count bits different from `stop`, consuming
    /// them and the terminating `stop` bit, at most `len` bits in total.
    pub fn get_unary(&mut self, stop: u32, len: usize) -> u32 {
        let mut i = 0u32;
        while (i as usize) < len {
            if self.get_bit() == stop {
                break;
            }
            i += 1;
        }
        i
    }

    /// Discard bits up to the next byte boundary (`align_get_bits()`).
    pub fn align(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }

    /// Skip `n` bits.
    pub fn skip_bits(&mut self, n: usize) {
        debug_assert!(self.bits_left() >= n);
        self.bit_pos += n;
    }
}

#[cfg(test)]
mod tests {
    use super::BitReaderLe;

    #[test]
    fn reads_bits_lsb_first() {
        let mut gb = BitReaderLe::new(&[0b1011_0010]);
        assert_eq!(gb.bits_left(), 8);
        assert_eq!(gb.get_bits(1), 0);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.get_bits(1), 0);
        assert_eq!(gb.get_bits(1), 0);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.get_bits(1), 0);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.bits_left(), 0);
    }

    #[test]
    fn reads_across_byte_boundaries() {
        // 0xAB = 1010_1011, 0xCD = 1100_1101 (LSB first): the next 12 bits are
        // 0b1101_1010_1011 = 0xDAB.
        let mut gb = BitReaderLe::new(&[0xAB, 0xCD]);
        assert_eq!(gb.get_bits(12), 0xDAB);
        assert_eq!(gb.get_bits(4), 0xC);
    }

    #[test]
    fn unary_counts_bits_different_from_stop() {
        // 0b0000_0111 read LSB-first: 1, 1, 1, 0, ...
        let mut gb = BitReaderLe::new(&[0b0000_0111]);
        assert_eq!(gb.get_unary(0, gb.bits_left()), 3);
        // The terminating zero was consumed.
        assert_eq!(gb.bits_left(), 4);
    }

    #[test]
    fn unary_stops_at_len() {
        let mut gb = BitReaderLe::new(&[0xFF]);
        assert_eq!(gb.get_unary(0, 5), 5);
        assert_eq!(gb.bits_left(), 3);
    }
}
