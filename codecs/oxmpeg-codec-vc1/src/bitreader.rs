//! Big-endian bit reader, the equivalent of FFmpeg's `GetBitContext`
//! (`libavcodec/get_bits.h`). Only the operations used by the VC-1
//! sequence-header, entry-point and frame-header parsers in `vc1.c`
//! are provided.

use oxmpeg_core::{Error, Result};

/// MSB-first bounds-checked bit reader over a byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    pub fn size_in_bits(&self) -> usize {
        self.data.len() * 8
    }

    pub fn bit_position(&self) -> usize {
        self.bit_pos
    }

    /// Mirrors FFmpeg's `get_bits_left()` (may go negative on over-read;
    /// this reader errors on over-read instead of overrunning).
    pub fn bits_left(&self) -> isize {
        self.size_in_bits() as isize - self.bit_pos as isize
    }

    pub fn byte_position(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    /// FFmpeg `show_bits_long(gb, 32)` / `show_bits(gb, n)`: peek without advancing.
    pub fn show_bits(&self, n: usize) -> Result<u32> {
        if n > 32 {
            return Err(Error::InvalidData);
        }
        let mut v = 0u32;
        for i in 0..n {
            let p = self.bit_pos + i;
            if p >= self.size_in_bits() {
                // FFmpeg pads with zeroes past the end of the buffer.
                v <<= 1;
            } else {
                v = (v << 1) | u32::from((self.data[p / 8] >> (7 - (p % 8))) & 1);
            }
        }
        Ok(v)
    }

    pub fn read_bit(&mut self) -> Result<bool> {
        if self.bit_pos >= self.size_in_bits() {
            return Err(Error::InvalidData);
        }
        let p = self.bit_pos;
        self.bit_pos += 1;
        Ok(((self.data[p / 8] >> (7 - (p % 8))) & 1) != 0)
    }

    /// FFmpeg `get_bits1()`.
    pub fn read_flag(&mut self) -> Result<bool> {
        self.read_bit()
    }

    /// FFmpeg `get_bits(gb, n)`, `n <= 32`.
    pub fn read_bits(&mut self, n: usize) -> Result<u32> {
        if n > 32 || self.bit_pos + n > self.size_in_bits() {
            return Err(Error::InvalidData);
        }
        let mut v = 0u32;
        for _ in 0..n {
            let p = self.bit_pos;
            self.bit_pos += 1;
            v = (v << 1) | u32::from((self.data[p / 8] >> (7 - (p % 8))) & 1);
        }
        Ok(v)
    }

    /// FFmpeg `skip_bits()`: tolerant of over-reads (clamped), matching
    /// `skip_bits_long()` use for trailing reserved fields.
    pub fn skip_bits(&mut self, n: usize) {
        self.bit_pos = self.bit_pos.saturating_add(n).min(self.size_in_bits());
    }

    pub fn skip_flag(&mut self) {
        self.skip_bits(1);
    }

    /// FFmpeg `get_unary(gb, stop, len)` (`libavcodec/unary.h`): count of
    /// bits not equal to `stop`, capped at `len`. Returns that count.
    pub fn read_unary(&mut self, stop: bool, len: usize) -> Result<u32> {
        let mut i = 0u32;
        while (i as usize) < len && self.read_bit()? != stop {
            i += 1;
        }
        Ok(i)
    }

    /// FFmpeg `decode210()` (`libavcodec/get_bits.h`): `1 -> 0`,
    /// `01 -> 1`, `00 -> 2`.
    pub fn decode210(&mut self) -> Result<u32> {
        if self.read_bit()? {
            Ok(0)
        } else if self.read_bit()? {
            Ok(1)
        } else {
            Ok(2)
        }
    }

    /// FFmpeg `decode012()` (`libavcodec/get_bits.h`): truncated unary
    /// code for 0, 1, 2 - `0 -> 0`, `10 -> 1`, `11 -> 2`.
    pub fn decode012(&mut self) -> Result<u32> {
        if !self.read_bit()? {
            Ok(0)
        } else {
            Ok(u32::from(self.read_bit()?) + 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_msb_first() {
        let data = [0b1011_0010, 0xC0];
        let mut br = BitReader::new(&data);
        assert!(br.read_flag().unwrap());
        assert!(!br.read_flag().unwrap());
        assert_eq!(br.read_bits(2).unwrap(), 0b11);
        assert_eq!(br.read_bits(4).unwrap(), 0b0010);
        assert_eq!(br.bits_left(), 8);
    }

    #[test]
    fn unary_and_decode012() {
        // decode012: 0, 10, 11 ; get_unary(stop=0,len=4) on 1110 -> 3
        let data = [0b0101_1110];
        let mut br = BitReader::new(&data);
        assert_eq!(br.decode012().unwrap(), 0);
        assert_eq!(br.decode012().unwrap(), 1);
        assert_eq!(br.decode012().unwrap(), 2);
        assert_eq!(br.read_unary(false, 4).unwrap(), 2);
    }

    #[test]
    fn overread_errors() {
        let mut br = BitReader::new(&[0x80]);
        assert_eq!(br.read_bits(9), Err(Error::InvalidData));
    }
}
