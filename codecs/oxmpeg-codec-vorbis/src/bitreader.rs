//! LSB-first bit reader, equivalent to FFmpeg's `GetBitContext` with
//! `BITSTREAM_READER_LE` (Vorbis bitstreams are little-endian at the bit
//! level).

/// Reads bits least-significant-bit first from a byte slice.
///
/// Reads past the end of the buffer return zero bits, matching FFmpeg's
/// zero-padded `GetBitContext`; callers check [`BitReader::bits_left`] to
/// detect overreads.
pub struct BitReader<'a> {
    data: &'a [u8],
    bitpos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bitpos: 0 }
    }

    /// Up to 64 bits starting at the current position, zero-padded past the
    /// end of the buffer. Bits are in read order: bit 0 is the next bit.
    fn peek_u64(&self) -> u64 {
        let byte = self.bitpos / 8;
        let off = self.bitpos % 8;
        let mut v = 0u64;
        for i in 0..8 {
            if byte + i < self.data.len() {
                v |= (self.data[byte + i] as u64) << (8 * i);
            }
        }
        v >> off
    }

    /// Read `n` bits (0..=32) as an unsigned integer, LSB first.
    pub fn bits(&mut self, n: usize) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let v = (self.peek_u64() & ((1u64 << n) - 1)) as u32;
        self.bitpos += n;
        v
    }

    /// Read `n` bits (0..=64) as an unsigned integer, LSB first.
    pub fn bits_u64(&mut self, n: usize) -> u64 {
        debug_assert!(n <= 64);
        if n == 0 {
            return 0;
        }
        let v = if n == 64 {
            self.peek_u64()
        } else {
            self.peek_u64() & ((1u64 << n) - 1)
        };
        self.bitpos += n;
        v
    }

    /// Peek at the next `n` bits (0..=32) without consuming them.
    pub fn peek(&self, n: usize) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        (self.peek_u64() & ((1u64 << n) - 1)) as u32
    }

    /// Read a single bit as a boolean.
    pub fn bit(&mut self) -> bool {
        self.bits(1) != 0
    }

    pub fn skip(&mut self, n: usize) {
        self.bitpos += n;
    }

    /// Bits remaining; negative when the reader has overread the buffer.
    pub fn bits_left(&self) -> isize {
        self.data.len() as isize * 8 - self.bitpos as isize
    }
}
