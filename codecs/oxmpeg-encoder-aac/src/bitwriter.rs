//! MSB-first bit writer, the inverse of the decoder's `BitReader`.
//!
//! Mirrors FFmpeg's `PutBitContext` (`libavcodec/put_bits.h`): bits are
//! accumulated into a cache and flushed most-significant-bit first.

/// MSB-first bit writer.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    /// Bits not yet flushed to `buf`, right-aligned.
    acc: u64,
    /// Number of valid bits in `acc`.
    nbits: u32,
}

impl BitWriter {
    /// Create an empty writer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a writer with room for `bytes` output bytes.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            acc: 0,
            nbits: 0,
        }
    }

    /// Write the `n` low bits of `value`, most significant bit first.
    ///
    /// `n` must be at most 32.
    pub fn put_bits(&mut self, n: u32, value: u32) {
        debug_assert!(n <= 32);
        debug_assert!(n == 32 || value >> n == 0, "value does not fit in {n} bits");
        self.acc = (self.acc << n) | (value as u64 & ((1u64 << n) - 1));
        self.nbits += n;
        while self.nbits >= 8 {
            self.buf.push((self.acc >> (self.nbits - 8)) as u8);
            self.nbits -= 8;
        }
    }

    /// Write the `n` low bits of a signed value (two's complement), matching
    /// FFmpeg's `put_sbits`.
    pub fn put_sbits(&mut self, n: u32, value: i32) {
        debug_assert!(n <= 32);
        self.put_bits(n, (value as u32) & (u32::MAX >> (32 - n)));
    }

    /// Number of bits written so far, excluding final padding.
    pub fn bit_count(&self) -> usize {
        self.buf.len() * 8 + self.nbits as usize
    }

    /// Pad with zero bits up to the next byte boundary.
    pub fn align(&mut self) {
        if !self.nbits.is_multiple_of(8) {
            let pad = 8 - self.nbits % 8;
            self.put_bits(pad, 0);
        }
    }

    /// Finish the stream, returning the written bytes (zero-padded to a byte
    /// boundary).
    pub fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc << (8 - self.nbits)) as u8);
            self.nbits = 0;
        }
        self.buf
    }

    /// Borrow the bytes written so far (the trailing partial byte is omitted).
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_msb_first() {
        let mut w = BitWriter::new();
        w.put_bits(1, 1);
        w.put_bits(3, 0b010);
        w.put_bits(4, 0b1011);
        w.put_bits(8, 0x5a);
        assert_eq!(w.bit_count(), 16);
        assert_eq!(w.finish(), vec![0b1010_1011, 0x5a]);
    }

    #[test]
    fn pads_to_byte_boundary() {
        let mut w = BitWriter::new();
        w.put_bits(3, 0b101);
        assert_eq!(w.bit_count(), 3);
        assert_eq!(w.finish(), vec![0b1010_0000]);
    }

    #[test]
    fn put_sbits_writes_twos_complement() {
        let mut w = BitWriter::new();
        w.put_sbits(5, -1);
        w.put_sbits(5, 3);
        assert_eq!(w.finish(), vec![0b1111_1000, 0b1100_0000]);
    }

    #[test]
    fn writes_32_bits_at_once() {
        let mut w = BitWriter::new();
        w.put_bits(3, 5);
        w.put_bits(32, 0xdead_beef);
        w.put_bits(5, 0x1f);
        let bytes = w.finish();
        // 101 | 0xdeadbeef | 11111, padded.
        let mut want = BitWriter::new();
        for (n, v) in [(3u32, 5u32), (32, 0xdead_beef), (5, 0x1f)] {
            want.put_bits(n, v);
        }
        assert_eq!(bytes, want.finish());
    }
}
