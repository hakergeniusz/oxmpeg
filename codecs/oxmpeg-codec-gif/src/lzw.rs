//! GIF LZW compression (variable-length codes, clear/EOI codes).
//!
//! Decoder ported from FFmpeg `libavcodec/lzw.c` (`FF_LZW_GIF` mode):
//! codes are packed LSB-first into sub-blocks of at most 255 bytes, the
//! code size grows from `codesize + 1` to 12 bits as the dictionary
//! fills, and a clear code resets the dictionary.
//!
//! The encoder is intentionally trivial (literal codes only, widening
//! the code size exactly as the decoder does): it always produces a
//! valid stream that the decoder above - and any conforming GIF
//! decoder - accepts, at the cost of output size.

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

/// Encode indices as a GIF LZW stream (minimum code size byte +
/// sub-blocks), literal codes only.
///
/// A clear code is emitted before the first code and whenever the
/// dictionary would need to grow beyond the initial code size, so
/// the code size stays constant at `min_code_size + 1` bits. This is
/// less compact than a full dictionary encoder (FFmpeg's
/// `ff_lzw_encode`) but always valid; it is what the GIF encoder in
/// this crate uses.
pub fn encode_gif_lzw(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let codesize = (min_code_size as u32).max(2);
    let clear_code = 1u32 << codesize;
    let end_code = clear_code + 1;
    let mut out: Vec<u8> = Vec::new();
    out.push(codesize as u8);

    let mut writer = BitWriter::default();
    // Mirror the decoder's dictionary accounting exactly (see
    // `LzwGifDecoder::decode`): `slot` starts at `clear_code + 2`,
    // the first literal after a clear code adds no entry, every
    // later literal adds one, and when `slot` reaches `top_slot`
    // the code size grows by one bit (up to 12). Literal codes are
    // always below `clear_code`, hence always below `slot`, so the
    // decoder's KwKwK / invalid-code paths never trigger.
    let mut cursize = codesize + 1;
    let mut top_slot = 1u32 << cursize;
    let mut slot = clear_code + 2;
    let mut have_prev = false;
    writer.write(clear_code, cursize, &mut out);
    for &idx in indices {
        debug_assert!(
            (idx as u32) < clear_code,
            "index exceeds LZW minimum code size"
        );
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

    #[test]
    fn literal_round_trip() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let encoded = encode_gif_lzw(&data, 8);
        let (decoded, consumed) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
        assert_eq!(consumed, encoded.len());
    }

    #[test]
    fn literal_round_trip_small_codesize() {
        let data: Vec<u8> = vec![0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0];
        let encoded = encode_gif_lzw(&data, 2);
        let (decoded, consumed) = decode_gif_lzw(&encoded, data.len()).unwrap();
        assert_eq!(decoded, data);
        assert_eq!(consumed, encoded.len());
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
