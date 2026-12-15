//! Strict LSB-first bit reader (FFmpeg BITSTREAM_READER_LE).
//!
//! JPEG XL packs bits least-significant-bit first within each byte. Unlike
//! FFmpeg's GetBitContext (which reads zero padding past the end of the
//! buffer), this reader is strict: reading or skipping past the end of the
//! input returns JxlError::Truncated instead of inventing zero bits.
//! That is the behaviour a header parser wants - a truncated probe buffer
//! must be rejected, not silently parsed as if padded with zeros.

use crate::error::{JxlError, Result};

/// LSB-first bit reader over a byte slice.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Number of bits consumed from the start of `data`.
    bit_pos: u64,
}

impl<'a> BitReader<'a> {
    /// Create a reader positioned at the first bit of `data`.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// Create a reader already advanced by `bit_pos` bits.
    pub fn at(data: &'a [u8], bit_pos: u64) -> Self {
        Self { data, bit_pos }
    }

    /// Total number of bits in the input.
    pub fn total_bits(&self) -> u64 {
        (self.data.len() as u64).saturating_mul(8)
    }

    /// Number of unread bits (FFmpeg get_bits_left); never negative here
    /// because reads past the end fail instead of advancing.
    pub fn bits_left(&self) -> u64 {
        self.total_bits().saturating_sub(self.bit_pos)
    }

    /// Bits consumed so far (FFmpeg get_bits_count).
    pub fn bit_pos(&self) -> u64 {
        self.bit_pos
    }

    /// Read `n` (at most 32) bits, LSB first.
    pub fn get_bits(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Ok(0);
        }
        let end = self
            .bit_pos
            .checked_add(n as u64)
            .ok_or(JxlError::Truncated)?;
        if end > self.total_bits() {
            return Err(JxlError::Truncated);
        }
        let mut result: u32 = 0;
        let mut remaining = n;
        while remaining > 0 {
            let byte_index = (self.bit_pos >> 3) as usize;
            let bit_offset = (self.bit_pos & 7) as u32;
            let take = remaining.min(8 - bit_offset);
            let mask = ((1u32 << take) - 1) << bit_offset;
            let chunk = (self.data[byte_index] as u32 & mask) >> bit_offset;
            result |= chunk << (n - remaining);
            self.bit_pos += take as u64;
            remaining -= take;
        }
        Ok(result)
    }

    /// Read a single bit (FFmpeg get_bits1).
    pub fn get_bits1(&mut self) -> Result<u32> {
        self.get_bits(1)
    }

    /// Skip `n` bits (FFmpeg skip_bits_long), failing if past the end.
    pub fn skip_bits(&mut self, n: u64) -> Result<()> {
        let end = self.bit_pos.checked_add(n).ok_or(JxlError::Truncated)?;
        if end > self.total_bits() {
            return Err(JxlError::Truncated);
        }
        self.bit_pos = end;
        Ok(())
    }

    /// Peek `n` (at most 32) bits without consuming them, LSB first.
    /// Fails with Truncated past the end, like every other read here:
    /// the static VLC tables in the entropy layer look ahead up to 7 bits
    /// and must not invent padding bits.
    pub fn peek_bits(&self, n: u32) -> Result<u32> {
        let mut clone = self.clone();
        clone.get_bits(n)
    }

    /// Align to the next byte boundary (FFmpeg align_get_bits).
    pub fn align_to_byte(&mut self) {
        self.bit_pos = self.bit_pos.div_ceil(8) * 8;
    }
}

/// LSB-first bit writer for hand-built test streams (tests only).
#[cfg(test)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: u64,
}

#[cfg(test)]
impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    /// Write one stream bit.
    pub(crate) fn write_bit(&mut self, bit: u32) {
        let byte_index = (self.bit_pos >> 3) as usize;
        if byte_index == self.bytes.len() {
            self.bytes.push(0);
        }
        if bit & 1 != 0 {
            self.bytes[byte_index] |= 1u8 << (self.bit_pos & 7);
        }
        self.bit_pos += 1;
    }

    /// Write `n` bits of `value` LSB first (the order BitReader reads them).
    pub(crate) fn write_bits(&mut self, value: u32, n: u32) {
        for i in 0..n {
            self.write_bit((value >> i) & 1);
        }
    }

    /// Write a canonical Huffman code: the most significant bit of the
    /// `len`-bit code goes into the stream first.
    pub(crate) fn write_code(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.write_bit((code >> i) & 1);
        }
    }

    pub(crate) fn bit_pos(&self) -> u64 {
        self.bit_pos
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lsb_first() {
        // 0x0AFF little-endian signature: bits read LSB-first give 0x0AFF.
        let data = [0xff, 0x0a];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(16).unwrap(), 0x0aff);
        assert_eq!(br.bits_left(), 0);
    }

    #[test]
    fn reads_across_bytes() {
        let data = [0b1010_0011, 0b0000_0110];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(4).unwrap(), 0b0011);
        assert_eq!(br.get_bits(4).unwrap(), 0b1010);
        assert_eq!(br.get_bits(8).unwrap(), 0b0000_0110);
    }

    #[test]
    fn truncated_reads_fail() {
        let data = [0x00];
        let mut br = BitReader::new(&data);
        assert_eq!(br.get_bits(9), Err(JxlError::Truncated));
        assert_eq!(br.skip_bits(9), Err(JxlError::Truncated));
        assert_eq!(br.get_bits(8).unwrap(), 0);
    }
}
