//! VP9 frame header writers (uncompressed and compressed).
//!
//! Field order is the inverse of `decode_frame_header` in
//! `oxmpeg-codec-vp9/src/header.rs`: every field written here is one the
//! decoder reads back. Fields the decoder derives instead of reading (frame
//! size when the render flag is clear, tile geometry below the minimum, ...)
//! are written in their canonical form.

use crate::bool_encoder::BoolEncoder;

/// Frame marker, 2 bits.
const FRAME_MARKER: u32 = 0b10;
/// Sync code after `frame_type`, 24 bits.
const SYNC_CODE: u32 = 0x49_83_42;
/// Profile 0: 8-bit 4:2:0 only.
const PROFILE: bool = false;
/// BT.601 colour space (Table 9 in the VP9 spec).
const COLOR_SPACE_BT601: u32 = 1;
/// MSB-first bit writer for the uncompressed header.
struct BitWriter {
    buffer: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buffer: Vec::new(),
            bit_pos: 0,
        }
    }

    fn put_bit(&mut self, bit: bool) {
        if self.bit_pos.is_multiple_of(8) {
            self.buffer.push(0);
        }
        if bit {
            let byte = self.buffer.len() - 1;
            self.buffer[byte] |= 0x80 >> (self.bit_pos % 8);
        }
        self.bit_pos += 1;
    }

    /// Write the `n` low bits of `value`, most significant first.
    fn put_bits(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.put_bit((value >> i) & 1 != 0);
        }
    }

    /// Pad to the next byte boundary and return the bytes.
    fn into_bytes(self) -> Vec<u8> {
        self.buffer
    }
}

/// Write the uncompressed header of a keyframe.
///
/// Mirrors the keyframe branch of `decode_frame_header` (`header.rs`),
/// including the tile-geometry bits it would read for this width.
pub(crate) fn write_uncompressed_header(
    width: u32,
    height: u32,
    compressed_header_size: u16,
    base_q_idx: u8,
    filter_level: u8,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put_bits(FRAME_MARKER, 2);
    // Profile: bit 0 then bit 1 (profile 3 has an extra reserved zero bit).
    w.put_bit(PROFILE);
    w.put_bit(PROFILE);
    w.put_bit(false); // show_existing_frame
    w.put_bit(false); // frame_type: KEY_FRAME
    w.put_bit(true); // show_frame
    w.put_bit(false); // error_resilient_mode
    w.put_bits(SYNC_CODE, 24);
    // Colour config (profile 0: 8-bit 4:2:0 implicit).
    w.put_bits(COLOR_SPACE_BT601, 3);
    w.put_bit(false); // color_range: studio swing
    w.put_bits(width - 1, 16);
    w.put_bits(height - 1, 16);
    w.put_bit(false); // render size flag: same as frame size
    w.put_bit(false); // refresh_frame_context
    w.put_bit(false); // frame_parallel_decoding_mode
    w.put_bits(0, 2); // frame_context_idx (ignored for keyframes)
    // Loop filter. Level 0 disables filtering; the level is chosen by the
    // encoder from the reconstructed frame (see tile::choose_filter_level).
    w.put_bits(u32::from(filter_level), 6); // filter_level
    w.put_bits(0, 3); // sharpness_level
    w.put_bit(false); // mode_ref_delta_enabled
    // Quantization. `base_q_idx` must be non-zero: index 0 with all deltas
    // zero selects lossless, whose compressed header omits the tx-mode bits.
    w.put_bits(u32::from(base_q_idx), 8);
    w.put_bit(false); // y_dc_delta_q present
    w.put_bit(false); // uv_dc_delta_q present
    w.put_bit(false); // uv_ac_delta_q present
    // Segmentation disabled.
    w.put_bit(false);
    // Tile info: sb_cols = ceil(width / 64). The decoder starts at zero tile
    // columns and only reads increments while more are allowed.
    let sb_cols = width.div_ceil(64) as usize;
    let mut tile_cols_log2 = 0u8;
    while sb_cols > (64usize << tile_cols_log2) {
        tile_cols_log2 += 1;
    }
    let mut max_log2 = 0u8;
    while (sb_cols >> max_log2) >= 4 {
        max_log2 += 1;
    }
    max_log2 = max_log2.saturating_sub(1);
    if max_log2 > tile_cols_log2 {
        // Keep a single tile column: the decoder reads one increment bit.
        w.put_bit(false);
    }
    w.put_bit(false); // tile_rows_log2 = 0 (decode012)
    // The size field starts at the current bit position; the decoder rounds
    // up to the next byte for the compressed header offset.
    w.put_bits(compressed_header_size as u32, 16);
    w.into_bytes()
}

/// Write the compressed header for a keyframe that selects 4x4 or 8x8
/// transforms per block.
///
/// Mirrors the compressed-header section of `decode_frame_header`: marker
/// bit, tx mode (two literal bits when not lossless, plus the select bit),
/// the tx probability update flags, one coefficient probability update flag
/// per tx size in the frame, and the three skip probability update flags.
/// `tx_select` false keeps ONLY_4X4. All updates are declined, so the
/// decoder keeps the default probabilities.
pub(crate) fn write_compressed_header(tx_select: bool) -> Vec<u8> {
    // `BoolEncoder::new` writes the priming bit, which is the compressed
    // header marker bit.
    let mut be = BoolEncoder::new();
    if tx_select {
        // tx_mode: two literal bits "11" then one more bit, 4 = SELECT.
        be.put_bit(true);
        be.put_bit(true);
        be.put_bit(true);
        // Tx probability updates (tx8p, tx16p, tx32p), all declined.
        for _ in 0..2 {
            be.put(false, 252);
        }
        for _ in 0..4 {
            be.put(false, 252);
        }
        for _ in 0..6 {
            be.put(false, 252);
        }
    } else {
        // tx_mode: two literal bits, 0 = ONLY_4X4.
        be.put_bit(false);
        be.put_bit(false);
    }
    // Coefficient probability update flags, one per tx size in use.
    for _ in 0..if tx_select { 4 } else { 1 } {
        be.put_bit(false);
    }
    // Skip probability updates.
    for _ in 0..3 {
        be.put(false, 252);
    }
    be.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncompressed_header_is_byte_aligned() {
        let bytes = write_uncompressed_header(320, 240, 4, 60, 0);
        // 96 header bits + the 16-bit compressed-header size = 14 bytes.
        assert_eq!(bytes.len(), 14);
        // Frame marker 0b10, profile 0, show_existing 0, keyframe 0, show 1,
        // error_resilient 0 packs into 0x82.
        assert_eq!(bytes[0], 0x82);
    }
}
