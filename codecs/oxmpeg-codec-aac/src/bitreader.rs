//! MSB-first bit reader with FFmpeg `GetBitContext` semantics.
//!
//! Reads past the end of the buffer return zero bits, exactly like FFmpeg's
//! zero-padded input buffers, while `bits_left()` keeps counting down and can
//! go negative so callers can detect overreads the same way the C decoder
//! does.

/// MSB-first bit reader over a borrowed byte slice.
#[derive(Debug, Clone, Copy)]
pub struct BitReader<'a> {
    data: &'a [u8],
    index: usize,
}

impl<'a> BitReader<'a> {
    /// Create a reader positioned at the first bit of `data`.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, index: 0 }
    }

    /// Read one bit.
    #[inline]
    pub fn get_bit(&mut self) -> bool {
        let byte = self.data.get(self.index >> 3).copied().unwrap_or(0);
        let bit = (byte >> (7 - (self.index & 7))) & 1;
        self.index += 1;
        bit != 0
    }

    /// Read `n` bits (`n <= 32`), most significant bit first.
    #[inline]
    pub fn get_bits(&mut self, n: usize) -> u32 {
        debug_assert!(n <= 32);
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.get_bit());
        }
        value
    }

    /// Peek `n` bits without consuming them.
    #[inline]
    pub fn show_bits(&self, n: usize) -> u32 {
        debug_assert!(n <= 32);
        let mut value = 0u32;
        for i in 0..n {
            let index = self.index + i;
            let byte = self.data.get(index >> 3).copied().unwrap_or(0);
            let bit = (byte >> (7 - (index & 7))) & 1;
            value = (value << 1) | u32::from(bit);
        }
        value
    }

    /// Skip `n` bits.
    #[inline]
    pub fn skip_bits(&mut self, n: usize) {
        self.index += n;
    }

    /// Number of bits consumed so far (`get_bits_count`).
    #[inline]
    pub fn bits_count(&self) -> usize {
        self.index
    }

    /// Bits remaining; negative after an overread (`get_bits_left`).
    #[inline]
    pub fn bits_left(&self) -> isize {
        (self.data.len() * 8) as isize - self.index as isize
    }

    /// Skip to the next byte boundary (`align_get_bits`).
    #[inline]
    pub fn align(&mut self) {
        self.index = (self.index + 7) & !7;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_msb_first() {
        let data = [0b1011_0010, 0b0100_0000];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(3), 0b101);
        assert_eq!(br.get_bits(5), 0b10010);
        assert_eq!(br.get_bits(4), 0b0100);
    }

    #[test]
    fn overread_returns_zero_and_goes_negative() {
        let data = [0xff];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(8), 0xff);
        assert_eq!(br.bits_left(), 0);
        assert_eq!(br.get_bits(4), 0);
        assert_eq!(br.bits_left(), -4);
    }

    #[test]
    fn show_does_not_consume() {
        let data = [0b1000_0000];
        let mut br = BitReader::new(&data);
        assert_eq!(br.show_bits(1), 1);
        assert_eq!(br.get_bits(1), 1);
        assert_eq!(br.show_bits(1), 0);
    }

    #[test]
    fn align_rounds_up() {
        let data = [0u8; 4];
        let mut br = BitReader::new(&data);
        br.skip_bits(3);
        br.align();
        assert_eq!(br.bits_count(), 8);
    }
}
