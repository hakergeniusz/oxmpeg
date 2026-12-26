// MSB-first bit reader matching the semantics of FFmpeg's GetBitContext.
// LGPL-2.1-or-later, same as FFmpeg.

/// Reads bits most-significant-bit first from a byte slice.
///
/// Bits past the end of the buffer read as zero, mirroring FFmpeg's padded
/// `GetBitContext`; callers that care check [`BitReader::bits_left`] like the
/// C code does.
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Absolute bit position from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Number of bits left before the end of the buffer.
    #[inline]
    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos.min(self.data.len() * 8)
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Read a single bit.
    #[inline]
    pub fn bit(&mut self) -> u32 {
        let byte = self.pos >> 3;
        let b = if byte < self.data.len() {
            let shift = 7 - (self.pos & 7);
            u32::from((self.data[byte] >> shift) & 1)
        } else {
            0
        };
        self.pos += 1;
        b
    }

    /// Read `n` bits (0..=32), MSB first.
    pub fn bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        v
    }

    /// Read `n` bits as a signed two's-complement value.
    pub fn sbits(&mut self, n: u32) -> i32 {
        let v = self.bits(n);
        let shift = 32 - n;
        ((v << shift) as i32) >> shift
    }

    /// Skip `n` bits.
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_msb_first() {
        let mut br = BitReader::new(&[0b1010_0110, 0b0000_1111]);
        assert_eq!(br.bits(3), 0b101);
        assert_eq!(br.bits(5), 0b0_0110);
        assert_eq!(br.bits(8), 0b0000_1111);
        assert_eq!(br.bits_left(), 0);
        // Past the end reads zeros, like FFmpeg's padded bit reader.
        assert_eq!(br.bits(4), 0);
    }

    #[test]
    fn signed_bits() {
        let mut br = BitReader::new(&[0b1110_0000]);
        assert_eq!(br.sbits(3), -1);
        assert_eq!(br.sbits(1), 0);
    }
}
