// MSB-first bit writer for AV1 OBU payloads.
//
// AV1 syntax elements written with f(n) are packed most-significant bit
// first into bytes (AV1 specification 4.10.5, "Bitstream format"). This is
// the inverse of the bit reader used by the AV1 parser and by dav1d/rav1d.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// Growable MSB-first bit writer.
#[derive(Default)]
pub(crate) struct BitWriter {
    /// Completed bytes plus the byte currently being filled.
    bytes: Vec<u8>,
    /// Number of bits written; the next bit lands at `7 - len % 8`.
    len: usize,
}

impl BitWriter {
    /// An empty writer.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Append one bit.
    pub(crate) fn bit(&mut self, bit: bool) {
        if self.len.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if bit {
            let index = self.bytes.len() - 1;
            self.bytes[index] |= 1 << (7 - self.len % 8);
        }
        self.len += 1;
    }

    /// Append `n` bits of `value`, most significant bit first: the f(n) code
    /// of the AV1 specification.
    pub(crate) fn f(&mut self, n: u32, value: u32) {
        debug_assert!(n <= 32);
        debug_assert!(
            n == 32 || value >> n == 0,
            "value {value} does not fit {n} bits"
        );
        for i in (0..n).rev() {
            self.bit((value >> i) & 1 != 0);
        }
    }

    /// `byte_alignment()`: zero bits up to the next byte boundary.
    pub(crate) fn byte_align(&mut self) {
        while !self.len.is_multiple_of(8) {
            self.bit(false);
        }
    }

    /// `trailing_bits()`: a single one bit, then zeroes to the byte boundary.
    pub(crate) fn trailing_bits(&mut self) {
        self.bit(true);
        self.byte_align();
    }

    /// Number of bits written so far (test helper).
    #[cfg(test)]
    pub(crate) fn bit_len(&self) -> usize {
        self.len
    }

    /// Finish the current byte and return the payload.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        debug_assert!(self.len.is_multiple_of(8), "payload must be byte aligned");
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_bits_msb_first() {
        let mut w = BitWriter::new();
        w.f(3, 0b101);
        w.f(5, 0b10011);
        assert_eq!(w.bit_len(), 8);
        w.f(4, 0);
        w.trailing_bits();
        assert_eq!(w.into_bytes(), vec![0b1011_0011, 0b0000_1000]);
    }

    #[test]
    fn byte_align_pads_with_zeroes() {
        let mut w = BitWriter::new();
        w.bit(true);
        w.byte_align();
        assert_eq!(w.into_bytes(), vec![0x80]);
    }

    #[test]
    fn full_width_field() {
        let mut w = BitWriter::new();
        w.f(32, 0xdead_beef);
        assert_eq!(w.into_bytes(), vec![0xde, 0xad, 0xbe, 0xef]);
    }
}
