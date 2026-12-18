//! GIF LZW compression (variable-length codes, clear/EOI codes).
//!
//! Decoder ported from FFmpeg `libavcodec/lzw.c` (`FF_LZW_GIF` mode):
//! codes are packed LSB-first into sub-blocks of at most 255 bytes, the
//! code size grows from `codesize + 1` to 12 bits as the dictionary
//! fills, and a clear code resets the dictionary.
//!
//! Encoder ported from FFmpeg `libavcodec/lzwenc.c` (`FF_LZW_GIF`
//! mode): a hash-table dictionary emits the longest matching code per
//! step, widens the code size one code later than the decoder consumes
//! it (the GIF-mode `+ 1` in `addCode`), and emits a clear code when
//! the table is nearly full. For a minimum code size of 8 the output
//! is byte-identical to FFmpeg's `ff_lzw_encode`.

/// Maximum LZW code size in bits (`LZW_MAXBITS` in FFmpeg).
const LZW_MAXBITS: u32 = 12;
/// Dictionary size (number of possible codes).
const LZW_SIZTABLE: usize = 1 << LZW_MAXBITS;

/// Bit reader over GIF sub-block framed data.
///
/// `data` starts at the first sub-block size byte (i.e. just after the
/// LZW minimum code size byte of the image data).
pub struct SubBlockReader<'a> {
    data: &'a [u8],
    /// Position of the next unconsumed byte.
    pos: usize,
    /// Bytes remaining in the current sub-block.
    bs: i32,
    /// Bit buffer (LSB-first) and number of valid bits.
    bbuf: u32,
    bbits: u32,
}

impl<'a> SubBlockReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bs: 0,
            bbuf: 0,
            bbits: 0,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.data.get(self.pos)?;
        self.pos += 1;
        Some(*b)
    }

    /// Number of bytes consumed from `data` so far, including any
    /// partially consumed sub-block up to the current position.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Read one `code_size`-bit code, or `None` at end of stream.
    /// Mirrors FFmpeg `lzw_get_code` in GIF mode, except that running
    /// out of input returns `None` instead of zero-padding (the caller
    /// treats that like the EOI code, as FFmpeg's `lzw_get_code` does
    /// when the stream is exhausted).
    pub fn get_code(&mut self, code_size: u32) -> Option<u32> {
        while self.bbits < code_size {
            if self.bs == 0 {
                self.bs = self.next_byte()? as i32;
                if self.bs == 0 {
                    // Block terminator where data was expected: the
                    // stream ended without an EOI code.
                    return None;
                }
            }
            let b = self.next_byte()?;
            self.bbuf |= (b as u32) << self.bbits;
            self.bbits += 8;
            self.bs -= 1;
        }
        let mask = if code_size >= 32 {
            u32::MAX
        } else {
            (1u32 << code_size) - 1
        };
        let code = self.bbuf & mask;
        self.bbuf >>= code_size;
        self.bbits -= code_size;
        Some(code)
    }

    /// Skip the remainder of the compressed stream (`ff_lzw_decode_tail`):
    /// discard the rest of the current sub-block, then whole sub-blocks
    /// until the zero-length terminator.
    pub fn skip_tail(&mut self) {
        if self.bs > 0 {
            let skip = (self.bs as usize).min(self.data.len().saturating_sub(self.pos));
            self.pos += skip;
            self.bs = 0;
        }
        loop {
            match self.next_byte() {
                Some(0) | None => break,
                Some(n) => {
                    let skip = (n as usize).min(self.data.len().saturating_sub(self.pos));
                    self.pos += skip;
                    if skip < n as usize {
                        break;
                    }
                }
            }
        }
    }
}

/// GIF LZW decoder state (FFmpeg `LZWState`, GIF mode only).
pub struct LzwGifDecoder<'a> {
    reader: SubBlockReader<'a>,
    codesize: u32,
    cursize: u32,
    clear_code: u32,
    end_code: u32,
    newcodes: u32,
    top_slot: u32,
    slot: u32,
    oc: i32,
    fc: i32,
    stack: Vec<u8>,
    suffix: [u8; LZW_SIZTABLE],
    prefix: [u16; LZW_SIZTABLE],
    ended: bool,
}

impl<'a> LzwGifDecoder<'a> {
    fn new(reader: SubBlockReader<'a>, codesize: u32) -> Self {
        let clear_code = 1u32 << codesize;
        Self {
            reader,
            codesize,
            cursize: codesize + 1,
            clear_code,
            end_code: clear_code + 1,
            newcodes: clear_code + 2,
            top_slot: 1u32 << (codesize + 1),
            slot: clear_code + 2,
            oc: -1,
            fc: -1,
            stack: Vec::new(),
            suffix: [0; LZW_SIZTABLE],
            prefix: [0; LZW_SIZTABLE],
            ended: false,
        }
    }

    fn reset(&mut self) {
        self.cursize = self.codesize + 1;
        self.slot = self.newcodes;
        self.top_slot = 1u32 << self.cursize;
        self.fc = -1;
        self.oc = -1;
    }

    /// Decode up to `len` bytes into `out`, appending to it. Returns
    /// the number of bytes produced by this call. Mirrors
    /// `ff_lzw_decode` call-by-call semantics used by
    /// `gif_read_image`: a malformed code ends the call with the
    /// partial output produced so far.
    fn decode(&mut self, out: &mut Vec<u8>, len: usize) -> usize {
        if self.ended {
            return 0;
        }
        let start = out.len();
        let target = start + len;
        loop {
            while !self.stack.is_empty() {
                let b = self.stack.pop().unwrap_or(0);
                out.push(b);
                if out.len() >= target {
                    return out.len() - start;
                }
            }
            let Some(c) = self.reader.get_code(self.cursize) else {
                self.ended = true;
                break;
            };
            if c == self.end_code {
                self.ended = true;
                break;
            } else if c == self.clear_code {
                self.reset();
            } else {
                let mut code = c as i32;
                if code as u32 == self.slot && self.fc >= 0 {
                    self.stack.push(self.fc as u8);
                    code = self.oc;
                } else if code as u32 >= self.slot {
                    // Invalid code: FFmpeg aborts this decode call.
                    self.ended = true;
                    break;
                }
                // Unwind the dictionary chain. Codes are always
                // smaller than `slot` here, and dictionary entries
                // point at strictly older codes, so this terminates;
                // the iteration cap is a belt-and-braces guard
                // against corrupt tables looping forever.
                let mut guard = 0u32;
                while (code as u32) >= self.newcodes {
                    guard += 1;
                    if guard > LZW_SIZTABLE as u32 {
                        self.ended = true;
                        break;
                    }
                    let idx = code as usize;
                    self.stack.push(self.suffix[idx]);
                    code = self.prefix[idx] as i32;
                }
                if self.ended {
                    break;
                }
                if !(0..=255).contains(&code) {
                    self.ended = true;
                    break;
                }
                self.stack.push(code as u8);
                if self.slot < self.top_slot && self.oc >= 0 {
                    let idx = self.slot as usize;
                    self.suffix[idx] = code as u8;
                    self.prefix[idx] = self.oc as u16;
                    self.slot += 1;
                }
                self.fc = code;
                self.oc = c as i32;
                if self.slot >= self.top_slot && self.cursize < LZW_MAXBITS {
                    self.top_slot <<= 1;
                    self.cursize += 1;
                }
            }
        }
        out.len() - start
    }
}

/// Decode a GIF LZW image-data payload.
///
/// `data` is everything after the image descriptor (and any local
/// color table): first byte is the minimum code size, followed by
/// sub-blocks. Decoding stops after `expected` bytes, at the EOI
/// code, or at the first malformed/truncated code - matching
/// FFmpeg's row-at-a-time use in `gif_read_image`, whose caller only
/// draws complete rows from the result.
///
/// Returns the decoded indices and the number of input bytes
/// consumed (see [`SubBlockReader::skip_tail`]), or `None` if the
/// minimum code size is invalid (`< 1` or `>= 12`, as in
/// `ff_lzw_decode_init`).
pub fn decode_gif_lzw(data: &[u8], expected: usize) -> Option<(Vec<u8>, usize)> {
    let (&codesize_byte, rest) = data.split_first()?;
    let codesize = codesize_byte as u32;
    if !(1..LZW_MAXBITS).contains(&codesize) {
        return None;
    }
    let mut dec = LzwGifDecoder::new(SubBlockReader::new(rest), codesize);
    let mut out: Vec<u8> = Vec::new();
    if expected > 0 {
        // Avoid preallocating attacker-sized buffers: cap growth to
        // what the input can plausibly produce is handled by the
        // caller, which bounds `expected` by the checked screen size.
        out.reserve(expected.min(1 << 20));
    }
    dec.decode(&mut out, expected);
    dec.reader.skip_tail();
    let consumed = 1 + dec.reader.pos();
    Some((out, consumed))
}

/// Hash table size (`LZW_HASH_SIZE` in FFmpeg `lzwenc.c`).
const LZW_HASH_SIZE: usize = 16411;
/// Hash shift (`LZW_HASH_SHIFT` in FFmpeg `lzwenc.c`).
const LZW_HASH_SHIFT: u32 = 6;
/// Hash entry for a base (single-character) code (`LZW_PREFIX_EMPTY`).
const LZW_PREFIX_EMPTY: i32 = -1;
/// Unused hash slot (`LZW_PREFIX_FREE`).
const LZW_PREFIX_FREE: i32 = -2;

/// One entry of the encoder hash table (FFmpeg `Code`).
#[derive(Clone, Copy, Default)]
struct LzwHashEntry {
    hash_prefix: i32,
    code: u32,
    suffix: u8,
}

/// Hash of a prefix code and the next character (FFmpeg `hash`).
fn lzw_hash(head: i32, add: u8) -> usize {
    let mut h = head.max(0) as usize ^ ((add as usize) << LZW_HASH_SHIFT);
    if h >= LZW_HASH_SIZE {
        h -= LZW_HASH_SIZE;
    }
    h
}

/// Probe step for open addressing (FFmpeg `hashOffset`).
fn lzw_hash_offset(head: usize) -> usize {
    if head != 0 { LZW_HASH_SIZE - head } else { 1 }
}

/// Next probe position (FFmpeg `hashNext`).
fn lzw_hash_next(head: usize, offset: usize) -> usize {
    if head >= offset {
        head - offset
    } else {
        head + LZW_HASH_SIZE - offset
    }
}

/// Dictionary LZW encoder state (FFmpeg `LZWEncodeState`, GIF mode).
struct LzwEncoder {
    codesize: u32,
    clear_code: u32,
    end_code: u32,
    tab: Vec<LzwHashEntry>,
    /// Number of codes in the dictionary, base entries included.
    tabsize: u32,
    /// Current code width in bits.
    bits: u32,
    /// One past the largest code (`1 << LZW_MAXBITS`).
    maxcode: u32,
    /// Last matched code, `LZW_PREFIX_EMPTY` before the first one.
    last_code: i32,
}

impl LzwEncoder {
    fn new(codesize: u32) -> Self {
        let clear_code = 1u32 << codesize;
        Self {
            codesize,
            clear_code,
            end_code: clear_code + 1,
            tab: vec![LzwHashEntry::default(); LZW_HASH_SIZE],
            tabsize: clear_code + 2,
            bits: codesize + 1,
            maxcode: 1u32 << LZW_MAXBITS,
            last_code: LZW_PREFIX_EMPTY,
        }
    }

    /// FFmpeg `clearTable`: emit the clear code, reset the hash table to
    /// the base entries and restart the dictionary.
    fn clear_table(&mut self, writer: &mut BitWriter, out: &mut Vec<u8>) {
        writer.write(self.clear_code, self.bits, out);
        self.bits = self.codesize + 1;
        for entry in &mut self.tab {
            entry.hash_prefix = LZW_PREFIX_FREE;
        }
        for i in 0..self.clear_code {
            let h = lzw_hash(0, i as u8);
            self.tab[h] = LzwHashEntry {
                hash_prefix: LZW_PREFIX_EMPTY,
                code: i,
                suffix: i as u8,
            };
        }
        self.tabsize = self.clear_code + 2;
    }

    /// FFmpeg `findCode`: hash slot of `(hash_prefix, c)`, either the
    /// matching entry or the free slot where it would be inserted.
    fn find_code(&self, c: u8, hash_prefix: i32) -> usize {
        let mut h = lzw_hash(hash_prefix, c);
        let offset = lzw_hash_offset(h);
        while self.tab[h].hash_prefix != LZW_PREFIX_FREE {
            if self.tab[h].suffix == c && self.tab[h].hash_prefix == hash_prefix {
                return h;
            }
            h = lzw_hash_next(h, offset);
        }
        h
    }

    /// FFmpeg `addCode`: insert a new dictionary code and widen the code
    /// size. GIF mode widens one code later than the decoder consumes it
    /// (`+ (mode == FF_LZW_GIF)`).
    fn add_code(&mut self, c: u8, hash_prefix: i32, hash_code: usize) {
        self.tab[hash_code] = LzwHashEntry {
            hash_prefix,
            code: self.tabsize,
            suffix: c,
        };
        self.tabsize += 1;
        // FFmpeg: `tabsize >= (1 << bits) + (mode == FF_LZW_GIF)`.
        if self.tabsize > 1 << self.bits {
            self.bits += 1;
        }
    }

    /// FFmpeg `ff_lzw_encode` for one run of input bytes.
    fn encode(&mut self, data: &[u8], writer: &mut BitWriter, out: &mut Vec<u8>) {
        if self.last_code == LZW_PREFIX_EMPTY {
            self.clear_table(writer, out);
        }
        for &c in data {
            let mut code = self.find_code(c, self.last_code);
            if self.tab[code].hash_prefix == LZW_PREFIX_FREE {
                writer.write(self.last_code as u32, self.bits, out);
                self.add_code(c, self.last_code, code);
                code = lzw_hash(0, c);
            }
            self.last_code = self.tab[code].code as i32;
            if self.tabsize >= self.maxcode - 1 {
                self.clear_table(writer, out);
            }
        }
    }

    /// FFmpeg `ff_lzw_encode_flush`: emit the pending code, the end code
    /// and the GIF padding bit.
    fn flush(&mut self, writer: &mut BitWriter, out: &mut Vec<u8>) {
        if self.last_code != LZW_PREFIX_EMPTY {
            writer.write(self.last_code as u32, self.bits, out);
        }
        writer.write(self.end_code, self.bits, out);
        writer.write(0, 1, out);
        self.last_code = LZW_PREFIX_EMPTY;
    }
}

/// Encode indices as a GIF LZW stream (minimum code size byte +
/// sub-blocks).
///
/// Port of FFmpeg's `ff_lzw_encode` dictionary compressor in GIF mode;
/// the minimum code size is clamped to at least 2 bits. For a minimum
/// code size of 8 the output is byte-identical to FFmpeg's GIF encoder
/// LZW payload.
pub fn encode_gif_lzw(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let codesize = (min_code_size as u32).max(2);
    debug_assert!(codesize < LZW_MAXBITS, "LZW minimum code size out of range");
    let clear_code = 1u32 << codesize;
    debug_assert!(
        indices.iter().all(|&i| (i as u32) < clear_code),
        "index exceeds LZW minimum code size"
    );
    let mut out: Vec<u8> = Vec::new();
    out.push(codesize as u8);
    let mut writer = BitWriter::default();
    let mut enc = LzwEncoder::new(codesize);
    enc.encode(indices, &mut writer, &mut out);
    enc.flush(&mut writer, &mut out);
    writer.finish(&mut out);
    out
}

/// LSB-first bit writer producing 255-byte sub-blocks.
#[derive(Default)]
struct BitWriter {
    buf: u32,
    bits: u32,
    block: Vec<u8>,
}

impl BitWriter {
    fn write(&mut self, code: u32, size: u32, out: &mut Vec<u8>) {
        self.buf |= code << self.bits;
        self.bits += size;
        while self.bits >= 8 {
            self.block.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            if self.block.len() == 255 {
                out.push(255);
                out.extend_from_slice(&self.block);
                self.block.clear();
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if self.bits > 0 {
            self.block.push((self.buf & 0xff) as u8);
            self.buf = 0;
            self.bits = 0;
        }
        if !self.block.is_empty() {
            out.push(self.block.len() as u8);
            out.extend_from_slice(&self.block);
            self.block.clear();
        }
        out.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The literal-only encoder this crate shipped before the
    /// dictionary port, kept as the size baseline.
    fn literal_encode(indices: &[u8], min_code_size: u8) -> Vec<u8> {
        let codesize = (min_code_size as u32).max(2);
        let clear_code = 1u32 << codesize;
        let end_code = clear_code + 1;
        let mut out = vec![codesize as u8];
        let mut writer = BitWriter::default();
        let mut cursize = codesize + 1;
        let mut top_slot = 1u32 << cursize;
        let mut slot = clear_code + 2;
        let mut have_prev = false;
        writer.write(clear_code, cursize, &mut out);
        for &idx in indices {
            writer.write(idx as u32, cursize, &mut out);
            if have_prev && slot < top_slot {
                slot += 1;
            }
            have_prev = true;
            if slot >= top_slot && cursize < LZW_MAXBITS {
                top_slot <<= 1;
                cursize += 1;
            }
        }
        writer.write(end_code, cursize, &mut out);
        writer.finish(&mut out);
        out
    }

    fn pseudo_random(len: usize) -> Vec<u8> {
        let mut seed = 0x2545_f491u32;
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn dictionary_round_trip() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let encoded = encode_gif_lzw(&data, 8);
        let (decoded, consumed) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
        assert_eq!(consumed, encoded.len());
    }

    #[test]
    fn dictionary_round_trip_small_codesize() {
        let data: Vec<u8> = vec![0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0];
        let encoded = encode_gif_lzw(&data, 2);
        let (decoded, consumed) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
        assert_eq!(consumed, encoded.len());
    }

    #[test]
    fn dictionary_compresses_better_than_literal_codes() {
        // 64x64 diagonal gradient with 8 values.
        let data: Vec<u8> = (0..64u32 * 64)
            .map(|i| ((i / 64 + i % 64) % 8) as u8)
            .collect();
        let before = literal_encode(&data, 8);
        let after = encode_gif_lzw(&data, 8);
        assert!(
            after.len() * 4 < before.len(),
            "expected a >=4x gain, literal={} dictionary={}",
            before.len(),
            after.len()
        );
        let (decoded, _) = decode_gif_lzw(&after, data.len()).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn dictionary_overflow_clear_round_trips() {
        // Far more than 4096 dictionary entries: the encoder emits
        // clear codes when the table fills and the decoder must
        // resynchronize after each one.
        let data = pseudo_random(200_000);
        let encoded = encode_gif_lzw(&data, 8);
        let (decoded, _) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn dictionary_overflow_clear_round_trips_small_codesize() {
        let data: Vec<u8> = pseudo_random(100_000).into_iter().map(|b| b % 4).collect();
        let encoded = encode_gif_lzw(&data, 2);
        let (decoded, _) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn matches_ffmpeg_reference_stream() {
        // 8x8 gradient, index (x*3 + y*5) % 8, encoded by FFmpeg's GIF
        // encoder (`libavcodec/lzwenc.c`, FF_LZW_GIF): minimum code
        // size 8, one 40-byte data sub-block, terminator.
        let data: Vec<u8> = (0..64u32)
            .map(|i| (((i % 8) * 3 + (i / 8) * 5) % 8) as u8)
            .collect();
        let expected = [
            0x08, 0x28, 0x00, 0x01, 0x0c, 0x30, 0x10, 0x80, 0xc0, 0x01, 0x01, 0x05, 0x0a, 0x08,
            0x24, 0x68, 0x50, 0x00, 0xc2, 0x85, 0x05, 0x0f, 0x1c, 0x54, 0x38, 0xb0, 0x60, 0x43,
            0x8a, 0x04, 0x23, 0x3e, 0x1c, 0xc8, 0x70, 0xa2, 0xc0, 0x8a, 0x17, 0x01, 0x04, 0x04,
            0x00,
        ];
        assert_eq!(encode_gif_lzw(&data, 8), expected);
    }

    #[test]
    fn empty_input_is_a_valid_stream() {
        let encoded = encode_gif_lzw(&[], 8);
        let (decoded, _) = decode_gif_lzw(&encoded, 0).unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn rejects_bad_code_size() {
        assert!(decode_gif_lzw(&[0, 1, 0], 4).is_none());
        assert!(decode_gif_lzw(&[12, 1, 0], 4).is_none());
        assert!(decode_gif_lzw(&[], 4).is_none());
    }

    #[test]
    fn truncated_stream_does_not_panic() {
        let data: Vec<u8> = (0..500u32).map(|i| (i % 256) as u8).collect();
        let mut encoded = encode_gif_lzw(&data, 8);
        encoded.truncate(10);
        let (decoded, _) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert!(decoded.len() < data.len());
        assert_eq!(&decoded[..], &data[..decoded.len()]);
    }

    #[test]
    fn mutated_stream_does_not_panic() {
        // Deterministic pseudo-random mutations of a valid stream.
        let data: Vec<u8> = (0..200u32).map(|i| ((i * 37) % 256) as u8).collect();
        let encoded = encode_gif_lzw(&data, 8);
        let mut seed: u32 = 0x1234_5678;
        for _ in 0..200 {
            let mut mutated = encoded.clone();
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let pos = (seed as usize) % mutated.len();
            mutated[pos] ^= (seed >> 8) as u8;
            if let Some((decoded, _)) = decode_gif_lzw(&mutated, data.len()) {
                assert!(decoded.len() <= data.len());
            }
        }
    }
}
