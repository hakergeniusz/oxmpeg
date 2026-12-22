//! MSB-first bit reader mirroring FFmpeg's `GetBitContext` reads.
//!
//! Reads past the end of the buffer yield zero bits, like FFmpeg's
//! zero-padded input buffers, while `bits_left` reports a negative count.

pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bit index of the next bit to read.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `get_bits_left()`: may go negative after an over-read.
    pub fn bits_left(&self) -> isize {
        (self.data.len() * 8) as isize - self.pos as isize
    }

    fn bit(&mut self) -> u32 {
        let byte = self.pos >> 3;
        let shift = 7 - (self.pos & 7);
        let v = if byte < self.data.len() {
            u32::from((self.data[byte] >> shift) & 1)
        } else {
            0
        };
        self.pos += 1;
        v
    }

    /// `get_bits(n)` / `get_bitsz(n)`.
    pub fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        v
    }

    /// `get_bits1()`.
    pub fn get_bits1(&mut self) -> u32 {
        self.bit()
    }

    /// `show_bits(n)`: peek without consuming.
    pub fn show_bits(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let pos = self.pos + i as usize;
            let byte = pos >> 3;
            let shift = 7 - (pos & 7);
            let b = if byte < self.data.len() {
                u32::from((self.data[byte] >> shift) & 1)
            } else {
                0
            };
            v = (v << 1) | b;
        }
        v
    }

    /// `show_bits1()`.
    pub fn show_bits1(&self) -> u32 {
        self.show_bits(1)
    }

    /// `skip_bits_long(n)`.
    pub fn skip_bits(&mut self, n: usize) {
        self.pos += n;
    }
}
