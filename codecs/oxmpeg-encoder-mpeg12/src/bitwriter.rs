//! MSB-first bit writer for MPEG-1/2 video elementary streams.
//!
//! Mirrors FFmpeg's `PutBitContext` (libavcodec/put_bits.h): bits are
//! accumulated most-significant first and flushed a byte at a time, and
//! start codes are written after a byte alignment.

/// Big-endian bit accumulator writing into a byte buffer.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append the low `n` bits of `val`, most significant bit first.
    ///
    /// `n` must be in `0..=32`; `val` is masked to `n` bits exactly like
    /// FFmpeg's `put_bits` does.
    pub fn put_bits(&mut self, n: u32, val: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let masked = if n == 32 {
            u64::from(val)
        } else {
            u64::from(val) & ((1u64 << n) - 1)
        };
        self.acc = (self.acc << n) | masked;
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.buf.push((self.acc >> self.nbits) as u8);
        }
    }

    /// Append the low `n` bits of the two's-complement representation of
    /// `val` (FFmpeg `put_sbits`).
    pub fn put_sbits(&mut self, n: u32, val: i32) {
        self.put_bits(n, val as u32);
    }

    /// Append one byte.
    pub fn put_byte(&mut self, b: u8) {
        self.put_bits(8, u32::from(b));
    }

    /// Pad with zero bits up to the next byte boundary.
    pub fn align(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put_bits(pad, 0);
        }
    }

    /// Align and append a 32-bit start code.
    pub fn start_code(&mut self, code: u32) {
        self.align();
        self.buf.extend_from_slice(&code.to_be_bytes());
    }

    /// Number of bits written so far.
    pub fn bit_len(&self) -> usize {
        self.buf.len() * 8 + self.nbits as usize
    }

    /// Number of whole bytes written so far (FFmpeg `put_bytes_count(pb, 0)`).
    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }

    /// Align and return the payload.
    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msb_first_packing() {
        let mut w = BitWriter::new();
        w.put_bits(1, 1);
        w.put_bits(3, 0b010);
        w.put_bits(4, 0b1011);
        assert_eq!(w.finish(), vec![0b1010_1011]);
    }

    #[test]
    fn crosses_byte_boundary() {
        let mut w = BitWriter::new();
        w.put_bits(5, 0b10101);
        w.put_bits(8, 0xA5);
        // 10101 10100101 -> 1010 1101 0010 1(000)
        assert_eq!(w.finish(), vec![0xAD, 0x28]);
    }

    #[test]
    fn start_code_aligns() {
        let mut w = BitWriter::new();
        w.put_bits(3, 1);
        w.start_code(0x0000_01b3);
        assert_eq!(w.finish(), vec![0x20, 0x00, 0x00, 0x01, 0xb3]);
    }

    #[test]
    fn put_bits_masks_value() {
        let mut w = BitWriter::new();
        w.put_bits(3, 0xFFFF_FFFF);
        assert_eq!(w.finish(), vec![0b1110_0000]);
    }

    #[test]
    fn sbits_is_twos_complement() {
        let mut w = BitWriter::new();
        w.put_sbits(4, -3);
        assert_eq!(w.finish(), vec![0b1101_0000]);
    }

    #[test]
    fn bit_and_byte_len() {
        let mut w = BitWriter::new();
        w.put_bits(5, 3);
        assert_eq!(w.bit_len(), 5);
        assert_eq!(w.byte_len(), 0);
        w.put_bits(4, 3);
        assert_eq!(w.bit_len(), 9);
        assert_eq!(w.byte_len(), 1);
    }
}
