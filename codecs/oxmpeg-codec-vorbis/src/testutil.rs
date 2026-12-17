//! Test helpers shared by the crate's unit tests.

/// LSB-first bit writer matching the Vorbis bitstream order.
pub struct BitWriter {
    bytes: Vec<u8>,
    nbits: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            nbits: 0,
        }
    }

    /// Append the low `n` bits of `value`, least significant bit first.
    pub fn put(&mut self, value: u32, n: usize) {
        for i in 0..n {
            let bit = ((value >> i) & 1) as u8;
            if self.nbits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            self.bytes[self.nbits / 8] |= bit << (self.nbits % 8);
            self.nbits += 1;
        }
    }

    pub fn data(&self) -> &[u8] {
        &self.bytes
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}
