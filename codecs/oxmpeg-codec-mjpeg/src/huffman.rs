//! Canonical Huffman tables and the entropy bit reader for JPEG scans.
//!
//! Table construction follows FFmpeg's `ff_mjpeg_build_vlc`
//! (`libavcodec/mjpegdec_common.c`): the DHT segment carries the number
//! of codes of each length (1..=16) followed by the symbols in code
//! order, and codes are assigned canonically in increasing length.

use oxmpeg_core::error::Error;

/// Internal parse outcome: distinguishes "need more input" (a packet may
/// be a fragment of a frame) from corrupt data.
#[derive(Debug)]
pub(crate) enum PErr {
    Incomplete,
    Invalid,
}

impl From<PErr> for Error {
    fn from(_: PErr) -> Self {
        Error::InvalidData
    }
}

pub(crate) type PResult<T> = Result<T, PErr>;

/// A built canonical Huffman decoding table.
#[derive(Clone)]
pub(crate) struct HuffTable {
    mincode: [i32; 17],
    maxcode: [i32; 17],
    val_index: [i32; 17],
    symbols: Vec<u8>,
}

impl HuffTable {
    /// Build from DHT counts (`bits[0]` is the count for length 1) and the
    /// symbol list in code order. Mirrors the validation in FFmpeg's
    /// `ff_vlc_init_from_lengths` as applied to JPEG tables.
    pub(crate) fn build(bits: &[u8; 16], values: &[u8]) -> PResult<Self> {
        let total: usize = bits.iter().map(|&b| b as usize).sum();
        if total == 0 || total > 256 || total != values.len() {
            return Err(PErr::Invalid);
        }
        let mut table = Self {
            mincode: [0; 17],
            maxcode: [-1; 17],
            val_index: [0; 17],
            symbols: values.to_vec(),
        };
        let mut code: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=16usize {
            let count = bits[len - 1] as i32;
            if count > 0 {
                if code + count > (1i32 << len) {
                    return Err(PErr::Invalid);
                }
                table.mincode[len] = code;
                table.val_index[len] = index;
                code += count;
                table.maxcode[len] = code - 1;
                index += count;
            }
            code <<= 1;
        }
        Ok(table)
    }

    /// Decode one symbol, reading bits one at a time.
    pub(crate) fn decode(&self, reader: &mut EntropyReader<'_>) -> PResult<u8> {
        let mut code: i32 = 0;
        for len in 1..=16usize {
            code = (code << 1) | reader.get_bit()? as i32;
            if self.maxcode[len] >= 0 && code <= self.maxcode[len] {
                let idx = self.val_index[len] + (code - self.mincode[len]);
                return self.symbols.get(idx as usize).copied().ok_or(PErr::Invalid);
            }
        }
        Err(PErr::Invalid)
    }
}

/// MSB-first bit reader over entropy-coded scan data.
///
/// Handles JPEG byte stuffing (`FF 00` reads as the byte `FF`) and, at
/// restart intervals, explicit resynchronisation onto the next
/// `FF D0`..`FF D7` marker. Bytes are loaded into the accumulator only
/// when a bit is actually requested, so after a block finishes the
/// reader position is exact: unread bits can only be padding bits of
/// the last loaded byte.
pub(crate) struct EntropyReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    acc_cnt: u32,
}

impl<'a> EntropyReader<'a> {
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            acc: 0,
            acc_cnt: 0,
        }
    }

    /// Byte offset of the next byte not yet loaded into the accumulator.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    fn fill_byte(&mut self) -> PResult<()> {
        loop {
            let b = *self.data.get(self.pos).ok_or(PErr::Incomplete)?;
            if b != 0xFF {
                self.pos += 1;
                self.acc = (self.acc << 8) | b as u64;
                self.acc_cnt += 8;
                return Ok(());
            }
            match self.data.get(self.pos + 1) {
                None => return Err(PErr::Incomplete),
                Some(0x00) => {
                    self.pos += 2;
                    self.acc = (self.acc << 8) | 0xFF;
                    self.acc_cnt += 8;
                    return Ok(());
                }
                // Multiple 0xFF fill bytes before a marker: discard one
                // fill byte and retry, matching ff_mjpeg_unescape_sos.
                Some(0xFF) => self.pos += 1,
                // A real marker (restart or other): entropy data for this
                // segment has ended before the scan was fully decoded.
                Some(_) => return Err(PErr::Invalid),
            }
        }
    }

    pub(crate) fn get_bit(&mut self) -> PResult<u32> {
        if self.acc_cnt == 0 {
            self.fill_byte()?;
        }
        self.acc_cnt -= 1;
        Ok(((self.acc >> self.acc_cnt) & 1) as u32)
    }

    pub(crate) fn get_bits(&mut self, n: u32) -> PResult<u32> {
        let mut v: u32 = 0;
        for _ in 0..n {
            v = (v << 1) | self.get_bit()?;
        }
        Ok(v)
    }

    /// `get_xbits` equivalent from FFmpeg (`mjpeg_decode_dc`): read `size`
    /// bits and sign-extend the JPEG "receive and extend" difference.
    pub(crate) fn get_xbits(&mut self, size: u32) -> PResult<i32> {
        if size == 0 {
            return Ok(0);
        }
        let v = self.get_bits(size)? as i32;
        let threshold = 1i32 << (size - 1);
        if v < threshold {
            Ok(v - ((1i32 << size) - 1))
        } else {
            Ok(v)
        }
    }

    /// Discard padding bits up to the next byte boundary and consume a
    /// restart marker `FF Dx`. The marker number is not validated,
    /// matching FFmpeg's `ff_mjpeg_unescape_sos`, which stops at any
    /// restart marker without checking the sequence number.
    pub(crate) fn consume_restart_marker(&mut self) -> PResult<()> {
        self.acc = 0;
        self.acc_cnt = 0;
        // Skip any 0xFF fill bytes preceding the marker code.
        while self.data.get(self.pos) == Some(&0xFF) && self.data.get(self.pos + 1) == Some(&0xFF) {
            self.pos += 1;
        }
        match (self.data.get(self.pos), self.data.get(self.pos + 1)) {
            (Some(0xFF), Some(&code)) if (0xD0..=0xD7).contains(&code) => {
                self.pos += 2;
                Ok(())
            }
            (Some(0xFF), Some(_)) => Err(PErr::Invalid),
            _ if self.pos + 1 >= self.data.len() => Err(PErr::Incomplete),
            _ => Err(PErr::Invalid),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dc_luminance() -> HuffTable {
        HuffTable::build(
            &crate::tables::BITS_DC_LUMINANCE[1..].try_into().unwrap(),
            crate::tables::VAL_DC,
        )
        .unwrap()
    }

    #[test]
    fn dc_luminance_codes_are_canonical() {
        // Length counts are [0,0,1,5,1,1,1,1,1,1,0,...], so the canonical
        // codes are: len2 "00" -> 0, len3 "010".."110" -> 1..=5, etc.
        let table = dc_luminance();
        // Bits are MSB-first: 00, then padding ones.
        let mut r = EntropyReader::new(&[0b0011_1111], 0);
        assert_eq!(table.decode(&mut r).unwrap(), 0);
        let mut r = EntropyReader::new(&[0b0101_1111], 0);
        assert_eq!(table.decode(&mut r).unwrap(), 1);
        let mut r = EntropyReader::new(&[0b1101_1111], 0);
        assert_eq!(table.decode(&mut r).unwrap(), 5);
    }

    #[test]
    fn rejects_overfull_table() {
        // Two codes of length 1 plus three of length 2 overfill the space.
        let bits = [2u8, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(HuffTable::build(&bits, &[0, 1, 2, 3, 4]).is_err());
    }

    #[test]
    fn reader_unstuffs_ff_bytes() {
        let mut r = EntropyReader::new(&[0xFF, 0x00, 0x80], 0);
        assert_eq!(r.get_bits(8).unwrap(), 0xFF);
        assert_eq!(r.get_bits(1).unwrap(), 1);
    }

    #[test]
    fn xbits_sign_extension() {
        // size 3, bits 011 -> 3 - 7 = -4; bits 100 -> 4.
        let mut r = EntropyReader::new(&[0b0111_0000], 0);
        assert_eq!(r.get_xbits(3).unwrap(), -4);
        let mut r = EntropyReader::new(&[0b1000_0000], 0);
        assert_eq!(r.get_xbits(3).unwrap(), 4);
        let mut r = EntropyReader::new(&[0x00], 0);
        assert_eq!(r.get_xbits(0).unwrap(), 0);
    }

    #[test]
    fn restart_marker_consumption() {
        // FF 00 is data, then a padded byte, then FF D1.
        let mut r = EntropyReader::new(&[0xF0, 0xFF, 0xD1, 0x00], 0);
        assert_eq!(r.get_bits(4).unwrap(), 0xF);
        r.consume_restart_marker().unwrap();
        assert_eq!(r.pos(), 3);
    }
}
