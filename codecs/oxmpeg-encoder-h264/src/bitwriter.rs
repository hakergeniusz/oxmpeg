//! MSB-first bit writer for H.264 RBSP payloads.
//!
//! H.264 syntax elements are written most-significant-bit first (ITU-T H.264
//! 7.2). This writer keeps the partially filled byte so that syntax elements
//! of arbitrary bit length can be appended without intermediate buffers.

/// Bit length of the `ue(v)` code [`BitWriter::put_ue`] writes.
pub fn ue_len(value: u32) -> u32 {
    let code = u64::from(value) + 1;
    let len = 64 - code.leading_zeros();
    2 * len - 1
}

/// Bit length of the `se(v)` code [`BitWriter::put_se`] writes.
pub fn se_len(value: i32) -> u32 {
    let k = if value > 0 {
        2 * i64::from(value) - 1
    } else {
        -2 * i64::from(value)
    };
    ue_len(k as u32)
}

/// Saved writer state for [`BitWriter::rollback`].
#[derive(Debug, Clone, Copy)]
pub struct BitWriterCheckpoint {
    len: usize,
    used: u8,
    last_byte: u8,
}

/// Writes bits most-significant-bit first into a byte buffer.
#[derive(Debug, Default)]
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

    /// Append an unsigned Exp-Golomb code `ue(v)` (H.264 9.1).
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

    /// Append a signed Exp-Golomb code `se(v)` (H.264 9.1.1).
    pub fn put_se(&mut self, value: i32) {
        // se(v) maps to ue(k) with k = 2|v| - 1 for v > 0 and k = 2|v| for v <= 0.
        let k = if value > 0 {
            2 * i64::from(value) - 1
        } else {
            -2 * i64::from(value)
        };
        self.put_ue(k as u32);
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.used == 0
    }

    /// Number of bits written so far.
    pub fn bits_written(&self) -> usize {
        if self.used == 0 {
            self.data.len() * 8
        } else {
            (self.data.len() - 1) * 8 + self.used as usize
        }
    }

    /// Save the current position so the writer can be restored with
    /// [`Self::rollback`] (used to discard a trial macroblock encoding).
    pub fn checkpoint(&self) -> BitWriterCheckpoint {
        BitWriterCheckpoint {
            len: self.data.len(),
            used: self.used,
            last_byte: self.data.last().copied().unwrap_or(0),
        }
    }

    /// Restore a checkpoint taken by [`Self::checkpoint`], discarding every
    /// bit written since.
    pub fn rollback(&mut self, checkpoint: BitWriterCheckpoint) {
        self.data.truncate(checkpoint.len);
        if checkpoint.used != 0 {
            let last = self.data.len() - 1;
            self.data[last] = checkpoint.last_byte;
        }
        self.used = checkpoint.used;
    }

    /// `pcm_alignment_zero_bit` (H.264 7.3.4): zero bits up to a byte boundary.
    pub fn byte_align_zero(&mut self) {
        while !self.is_byte_aligned() {
            self.put_bit(false);
        }
    }

    /// `rbsp_trailing_bits()` (H.264 7.3.2.11): a stop bit, then zero padding
    /// up to the next byte boundary.
    pub fn rbsp_trailing_bits(&mut self) {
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
        // H.264 Table 9-1.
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
        // H.264 Table 9-3: se(0)=1, se(1)=010, se(-1)=011, se(2)=00100.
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
    fn large_ue_values_roundtrip_through_reader() {
        use oxmpeg_codec::bitstream::BitRead;
        for value in [0u32, 1, 25, 1024, 1_000_000, u32::MAX / 2] {
            let mut bw = BitWriter::default();
            bw.put_ue(value);
            bw.rbsp_trailing_bits();
            let mut bytes = bw.into_bytes();
            // The reader does 8-byte cache reads; pad like the decoder does.
            bytes.resize(bytes.len().max(8), 0);
            let mut br = oxmpeg_codec::bitstream::BitReadBE::new(&bytes);
            let decoded = oxmpeg_codec::bitstream::get_ue_golomb(&mut br)
                .unwrap_or_else(|e| panic!("ue({value}) failed: {e:?}"));
            assert_eq!(decoded, value);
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
    fn golomb_lengths_match_written_bits() {
        for value in [0u32, 1, 2, 3, 25, 1024, 1_000_000, u32::MAX / 2] {
            let mut bw = BitWriter::default();
            bw.put_ue(value);
            assert_eq!(bw.bits_written() as u32, ue_len(value), "ue({value})");
        }
        for value in [0i32, 1, -1, 2, -2, 100, -100, 32767, -32768] {
            let mut bw = BitWriter::default();
            bw.put_se(value);
            assert_eq!(bw.bits_written() as u32, se_len(value), "se({value})");
        }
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
