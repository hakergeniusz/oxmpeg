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

    /// Read one IEEE 754 half-precision float (libjxl F16Coder::Read).
    pub fn get_f16(&mut self) -> Result<f32> {
        Ok(f16_to_f32(self.get_bits(16)? as u16))
    }
}

/// Convert an IEEE 754 half-precision bit pattern to f32. Exact for every
/// finite half value (all half values are representable in f32); infinities
/// and NaNs keep their class.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x3ff);
    let out = match exp {
        0 => {
            if frac == 0 {
                sign
            } else {
                // Subnormal half: value = frac * 2^-24. Scaling by a power
                // of two is exact in f32 for every 10-bit frac.
                let v = frac as f32 * 2f32.powi(-24);
                return if sign != 0 { -v } else { v };
            }
        }
        31 => sign | (0xff << 23) | (frac << 13),
        _ => sign | ((u32::from(exp) + 112) << 23) | (frac << 13),
    };
    f32::from_bits(out)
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
    fn f16_conversion_exact_values() {
        // 1.0, -2.0, 0.5, smallest subnormal 2^-24, zero, +inf, max finite.
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        // 0.104699568 (the default gab weight1 seed) round-trips via get_f16.
        let bytes = 0x3555u16.to_le_bytes();
        let mut br = BitReader::new(&bytes);
        let v = f16_to_f32(0x3555);
        assert!((v - 0.33325).abs() < 0.001, "{v}");
        assert_eq!(br.get_f16().unwrap(), v);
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
