//! LSB-first bit reader matching FFmpeg's `get_bits.h` in
//! `BITSTREAM_READER_LE` mode, which is how `libavcodec/wavpack.c` reads its
//! entropy-coded data.

/// Reads bits starting from the least significant bit of each byte.
///
/// Like FFmpeg's bounded reader (`UNCHECKED_BITSTREAM_READER == 0`), reads
/// past the end return zero bits and the position stops advancing eight
/// bits past the end, so `bits_left()` bottoms out at -8.
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Index of the next bit to read.
    index: usize,
    /// Size of the input in bits.
    size_in_bits: usize,
}

impl<'a> BitReader<'a> {
    /// `init_get_bits8()`.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            size_in_bits: data.len() * 8,
        }
    }

    /// `get_bits_left()`: negative once the reader passed the end.
    pub fn bits_left(&self) -> i32 {
        self.size_in_bits as i32 - self.index as i32
    }

    /// `get_bits1()`.
    pub fn get_bits1(&mut self) -> u32 {
        let value = if self.index < self.size_in_bits {
            u32::from((self.data[self.index >> 3] >> (self.index & 7)) & 1)
        } else {
            0
        };
        if self.index < self.size_in_bits + 8 {
            self.index += 1;
        }
        value
    }

    /// `get_bits()`: `n` bits, the first bit read is the LSB of the result.
    pub fn get_bits(&mut self, n: u32) -> u32 {
        let mut value = 0u32;
        for i in 0..n {
            value |= self.get_bits1() << i;
        }
        value
    }

    /// `get_bits_long()`: identical to [`Self::get_bits`] for `n <= 32`.
    pub fn get_bits_long(&mut self, n: u32) -> u32 {
        self.get_bits(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lsb_first() {
        let mut gb = BitReader::new(&[0b0000_0101, 0b1111_0010]);
        assert_eq!(gb.get_bits(3), 0b101);
        assert_eq!(gb.get_bits(1), 0);
        assert_eq!(gb.get_bits(4), 0);
        assert_eq!(gb.get_bits(8), 0b1111_0010);
    }

    #[test]
    fn past_the_end_reads_zeros_and_clamps() {
        let mut gb = BitReader::new(&[0xFF]);
        assert_eq!(gb.get_bits(8), 0xFF);
        assert_eq!(gb.bits_left(), 0);
        assert_eq!(gb.get_bits(4), 0);
        assert_eq!(gb.bits_left(), -4);
        // FFmpeg's bounded reader clamps at size_in_bits + 8.
        assert_eq!(gb.get_bits(16), 0);
        assert_eq!(gb.bits_left(), -8);
    }
}
