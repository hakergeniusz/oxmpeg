//! MSB-first bit writer for HEVC RBSP payloads.
//!
//! HEVC syntax elements are written most-significant-bit first (ITU-T H.265
//! 7.2). This writer keeps the partially filled byte so that syntax elements
//! of arbitrary bit length can be appended without intermediate buffers.

/// Writes bits most-significant-bit first into a byte buffer.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    data: Vec<u8>,
    /// Number of bits already used in the last byte of `data` (0..=7).
    /// Zero means the writer is byte aligned.
    used: u8,
}

impl BitWriter {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            data: Vec::with_capacity(bytes),
            used: 0,
        }
    }

    /// Append a single bit.
    pub fn put_bit(&mut self, bit: bool) {
        if self.used == 0 {
            self.data.push(0);
        }
        if bit {
            let last = self.data.len() - 1;
            self.data[last] |= 0x80 >> self.used;
        }
        self.used = (self.used + 1) & 7;
    }

    /// Append the `count` least significant bits of `value`, MSB first.
    pub fn put_bits(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        for i in (0..count).rev() {
            self.put_bit((value >> i) & 1 != 0);
        }
    }

    /// Append `count` bits of a 64-bit value, MSB first.
    fn put_bits64(&mut self, value: u64, count: u32) {
        debug_assert!(count <= 64);
        for i in (0..count).rev() {
            self.put_bit((value >> i) & 1 != 0);
        }
    }

    /// Append an unsigned Exp-Golomb code `ue(v)` (H.265 9.1).
    pub fn put_ue(&mut self, value: u32) {
        // ue(v) is the binary representation of value + 1 preceded by
        // (leading_zero_bits) zeros. The +1 is done in u64 so that
        // value == u32::MAX needs 33 significant bits.
        let code = u64::from(value) + 1;
        let len = 64 - code.leading_zeros();
        for _ in 0..len - 1 {
            self.put_bit(false);
        }
        self.put_bits64(code, len);
    }

    /// Append a signed Exp-Golomb code `se(v)` (H.265 9.1.1).
    pub fn put_se(&mut self, value: i32) {
        // se(v) maps to ue(k) with k = 2|v| - 1 for v > 0 and k = 2|v| for v <= 0.
        let k = if value > 0 {
            2 * i64::from(value) - 1
        } else {
            -2 * i64::from(value)
        };
        self.put_ue(k as u32);
    }

    /// Append every bit of `other` (used to splice a prebuilt slice header
    /// tail onto each slice segment's prefix).
    pub fn append(&mut self, other: &BitWriter) {
        for i in 0..other.bits_written() {
            self.put_bit(other.data[i >> 3] >> (7 - (i & 7)) & 1 != 0);
        }
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.used == 0
    }

    /// Number of bits written so far.
    pub fn bits_written(&self) -> usize {
        self.data.len() * 8 - usize::from((8 - self.used) & 7)
    }

    /// `pcm_alignment_zero_bit` (H.265 7.3.8.7): zero bits up to a byte boundary.
    pub fn byte_align_zero(&mut self) {
        while !self.is_byte_aligned() {
            self.put_bit(false);
        }
    }

    /// `rbsp_trailing_bits()` (H.265 7.3.2.11): a stop bit, then zero padding
    /// up to the next byte boundary.
    pub fn rbsp_trailing_bits(&mut self) {
        self.put_bit(true);
        self.byte_align_zero();
    }

    /// `byte_alignment()` (H.265 7.3.6.1): an alignment one bit, then zeros.
    pub fn byte_alignment(&mut self) {
        self.put_bit(true);
        self.byte_align_zero();
    }

    /// Consume the writer, returning the bytes. Panics if not byte aligned.
    pub fn into_bytes(self) -> Vec<u8> {
        assert!(self.used == 0, "BitWriter not byte aligned");
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue_golomb_codes() {
        // H.265 Table 9-2 (the same code as H.264 Table 9-1).
        for (value, expected) in [
            (0u32, "1"),
            (1, "010"),
            (2, "011"),
            (3, "00100"),
            (4, "00101"),
            (25, "000011010"),
        ] {
            let mut bw = BitWriter::default();
            bw.put_ue(value);
            bw.rbsp_trailing_bits();
            let bytes = bw.into_bytes();
            let bits: String = bytes
                .iter()
                .flat_map(|b| (0..8).map(move |i| if b & (0x80 >> i) != 0 { '1' } else { '0' }))
                .collect();
            assert!(
                bits.starts_with(expected),
                "ue({value}) = {bits}, want prefix {expected}"
            );
        }
    }

    #[test]
    fn se_golomb_codes() {
        // H.265 Table 9-3: se(0)=1, se(1)=010, se(-1)=011, se(2)=00100.
        for (value, expected) in [(0i32, "1"), (1, "010"), (-1, "011"), (2, "00100")] {
            let mut bw = BitWriter::default();
            bw.put_se(value);
            bw.rbsp_trailing_bits();
            let bytes = bw.into_bytes();
            let bits: String = bytes
                .iter()
                .flat_map(|b| (0..8).map(move |i| if b & (0x80 >> i) != 0 { '1' } else { '0' }))
                .collect();
            assert!(
                bits.starts_with(expected),
                "se({value}) = {bits}, want prefix {expected}"
            );
        }
    }

    #[test]
    fn trailing_bits_are_0x80_on_byte_boundary() {
        let mut bw = BitWriter::default();
        bw.put_bits(0xAB, 8);
        bw.rbsp_trailing_bits();
        assert_eq!(bw.into_bytes(), vec![0xAB, 0x80]);
    }

    #[test]
    fn byte_alignment_writes_one_then_zeros() {
        let mut bw = BitWriter::default();
        bw.put_bits(0b101, 3);
        bw.byte_alignment();
        assert_eq!(bw.into_bytes(), vec![0b1011_0000]);
    }

    #[test]
    fn append_splices_bit_sequences() {
        let mut a = BitWriter::default();
        a.put_bits(0b101, 3);
        let mut b = BitWriter::default();
        b.put_bits(0b1101, 4);
        b.put_bit(true);
        a.append(&b);
        a.rbsp_trailing_bits();
        assert_eq!(a.into_bytes(), vec![0b1011_1011, 0b1000_0000]);
    }

    #[test]
    fn bit_order_is_msb_first() {
        let mut bw = BitWriter::default();
        bw.put_bits(0b101, 3);
        bw.put_bits(0b11, 2);
        bw.rbsp_trailing_bits();
        assert_eq!(bw.into_bytes(), vec![0b1011_1100]);
    }
}
