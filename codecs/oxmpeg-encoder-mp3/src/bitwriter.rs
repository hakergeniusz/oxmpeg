//! MSB-first bit writer matching FFmpeg's `PutBitContext` output.

/// Writes bits most-significant first into a byte buffer, like
/// `libavcodec/put_bits.h`.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    buf: Vec<u8>,
    /// Bits not yet flushed, right-aligned in the low bits.
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `n` bits of `value` (the low `n` bits), MSB first.
    #[inline]
    pub fn put_bits(&mut self, n: u32, value: u32) {
        debug_assert!(n > 0 && n < 32);
        self.bit_buf = (self.bit_buf << n) | (value as u64 & ((1u64 << n) - 1));
        self.bit_count += n;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            self.buf.push((self.bit_buf >> self.bit_count) as u8);
        }
    }

    /// Number of bits written so far.
    pub fn bit_count(&self) -> usize {
        self.buf.len() * 8 + self.bit_count as usize
    }

    /// Append every bit of another writer, preserving its bit order.
    pub fn append(&mut self, other: &BitWriter) {
        for &b in &other.buf {
            self.put_bits(8, b as u32);
        }
        if other.bit_count > 0 {
            self.put_bits(other.bit_count, other.bit_buf as u32);
        }
    }

    /// Pad the last byte with zero bits (`flush_put_bits`).
    pub fn align(&mut self) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.buf.push(((self.bit_buf << pad) & 0xff) as u8);
            self.bit_count = 0;
            self.bit_buf = 0;
        }
    }

    /// Finish the stream, zero-filling up to `size` bytes.
    pub fn finish(mut self, size: usize) -> Vec<u8> {
        self.align();
        debug_assert!(self.buf.len() <= size);
        self.buf.resize(size, 0);
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_msb_first() {
        let mut w = BitWriter::new();
        w.put_bits(12, 0xfff);
        w.put_bits(1, 1);
        w.put_bits(2, 2);
        w.put_bits(1, 1);
        w.put_bits(4, 9);
        let data = w.finish(3);
        // 1111 1111 1111 1 10 1 1001...
        assert_eq!(data[0], 0xff);
        assert_eq!(data[1], 0xfd);
        assert_eq!(data[2], 0b1001_0000);
    }

    #[test]
    fn appends_another_writer() {
        let mut a = BitWriter::new();
        a.put_bits(3, 0b101);
        a.put_bits(5, 0b01101);
        let mut b = BitWriter::new();
        b.put_bits(4, 0b1001);
        a.append(&b);
        let data = a.finish(2);
        // 101 01101 1001 -> 1010 1101 1001 0000
        assert_eq!(data, [0xad, 0x90]);
    }
}
