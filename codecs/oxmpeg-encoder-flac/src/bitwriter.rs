//! MSB-first bit writer, the inverse of the decoder crate's `BitReader`.
//!
//! FLAC is a big-endian bitstream format: bits are emitted most
//! significant bit first from each byte, mirroring FFmpeg's
//! `PutBitContext` (`libavcodec/put_bits.h`). Only the operations the
//! FLAC encoder needs are implemented: unsigned/signed fields up to
//! 33 bits (the 33 bps subframe path), zero runs for Rice unary codes,
//! and byte alignment before the CRC-8/CRC-16 boundary fields.

/// MSB-first bit writer over a growable byte buffer.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    /// Bits not yet flushed to `buf`, right-aligned.
    acc: u64,
    /// Number of valid bits in `acc` (always < 8 after each write).
    nbits: u32,
}

impl BitWriter {
    /// Create a writer with room for roughly `bytes` output bytes.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            acc: 0,
            nbits: 0,
        }
    }

    /// Write the `n` low bits of `value`, most significant bit first.
    /// `n` must be at most 33 (FLAC never writes wider fields).
    pub fn put_bits(&mut self, n: u32, value: u64) {
        debug_assert!(n <= 33);
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        self.acc = (self.acc << n) | (value & mask);
        self.nbits += n;
        while self.nbits >= 8 {
            self.buf.push((self.acc >> (self.nbits - 8)) as u8);
            self.nbits -= 8;
        }
        // Drop flushed bits so `acc` stays small.
        self.acc &= (1u64 << self.nbits) - 1;
    }

    /// Write `value` as an `n`-bit two's-complement field (FFmpeg
    /// `put_sbits`). `n` must be at most 33.
    pub fn put_sbits(&mut self, n: u32, value: i64) {
        debug_assert!(n <= 33);
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        self.put_bits(n, (value as u64) & mask);
    }

    /// Write `count` zero bits (Rice quotient unary prefix). Chunked at
    /// 31 bits like FFmpeg's `set_sr_golomb_flac`.
    pub fn put_zero_bits(&mut self, mut count: usize) {
        while count > 31 {
            self.put_bits(31, 0);
            count -= 31;
        }
        if count > 0 {
            self.put_bits(count as u32, 0);
        }
    }

    /// Pad with zero bits up to the next byte boundary.
    pub fn align(&mut self) {
        if self.nbits != 0 {
            let pad = 8 - self.nbits;
            self.put_bits(pad, 0);
        }
    }

    /// Bytes flushed so far (the trailing partial byte, if any, is not
    /// included; call `align` first when exact bytes are needed).
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Finish the stream, returning the written bytes zero-padded to a
    /// byte boundary.
    pub fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_msb_first() {
        let mut w = BitWriter::with_capacity(16);
        w.put_bits(4, 0b1011);
        w.put_bits(4, 0b0010);
        w.put_bits(8, 0xAB);
        assert_eq!(w.finish(), vec![0xB2, 0xAB]);
    }

    #[test]
    fn writes_signed_fields() {
        let mut w = BitWriter::with_capacity(16);
        w.put_sbits(5, -3); // 11101
        w.put_sbits(3, 2); // 010
        assert_eq!(w.finish(), vec![0b1110_1010]);
    }

    #[test]
    fn writes_33_bit_field() {
        let mut w = BitWriter::with_capacity(16);
        w.put_sbits(33, -1);
        w.align();
        let bytes = w.finish();
        assert_eq!(bytes.len(), 5);
        assert!(bytes[..4].iter().all(|&b| b == 0xFF));
    }

    #[test]
    fn zero_bit_run_and_empty_write() {
        let mut w = BitWriter::with_capacity(16);
        w.put_bits(0, 0xFFFF);
        w.put_zero_bits(40);
        w.put_bits(1, 1);
        let bytes = w.finish();
        assert_eq!(bytes.len(), 6);
        assert_eq!(bytes[5], 0x80);
    }
}
