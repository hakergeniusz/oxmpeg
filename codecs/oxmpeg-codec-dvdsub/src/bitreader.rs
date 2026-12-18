//! MSB-first bit reader with FFmpeg `GetBitContext` semantics.
//!
//! Reads past the end of the buffer return zero bits, exactly like FFmpeg's
//! zero-padded input buffers, while `bits_count()` keeps counting past the
//! end so callers can detect overreads the same way the C decoder does.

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
    pub fn get_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.get_bit());
        }
        value
    }

    /// Number of bits consumed so far (`get_bits_count`).
    #[inline]
    pub fn bits_count(&self) -> usize {
        self.index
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
    fn overread_returns_zero() {
        let data = [0xff];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(8), 0xff);
        assert_eq!(br.get_bits(4), 0);
        assert_eq!(br.bits_count(), 12);
    }

    #[test]
    fn align_rounds_up() {
        let data = [0u8; 4];
        let mut br = BitReader::new(&data);
        br.get_bits(3);
        br.align();
        assert_eq!(br.bits_count(), 8);
    }
}
