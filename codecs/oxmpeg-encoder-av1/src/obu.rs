// AV1 OBU framing and the headers M1 emits.
//
// The bit order and field order follow the AV1 specification's syntax
// structures (5.5 "Open bitstream unit syntax", 5.5.1 "Sequence header OBU",
// 5.5.2 "Frame header OBU"), which FFmpeg's cbs_av1 and dav1d/rav1d parse. M1
// always writes the "reduced still picture header" form: the smallest header
// that describes a single shown keyframe, with every header feature it does
// not use disabled and therefore inferred rather than coded.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::bit_writer::BitWriter;

/// Temporal delimiter OBU: starts a coded video sequence, empty payload.
pub(crate) const OBU_TEMPORAL_DELIMITER: u8 = 2;
/// Sequence header OBU.
pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;
/// Frame OBU: frame header, byte alignment and the tile group in one OBU.
pub(crate) const OBU_FRAME: u8 = 6;

/// Write `value` as an unsigned LEB128 (obu_size when `obu_has_size_field`).
pub(crate) fn write_leb128(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Append a low-overhead OBU: header byte, size field, payload.
///
/// `obu_forbidden_bit`, `obu_extension_flag` and `obu_reserved_1bit` are
/// zero; `obu_has_size_field` is one.
pub(crate) fn write_obu(out: &mut Vec<u8>, obu_type: u8, payload: &[u8]) {
    out.push((obu_type << 3) | 0b010);
    write_leb128(payload.len(), out);
    out.extend_from_slice(payload);
}

/// Number of bits needed for `value` in `f(n)` fields.
fn bit_length(value: u32) -> u32 {
    u32::BITS - value.leading_zeros()
}

/// dav1d's `tile_log2`: the smallest `k` with `size << k >= target`.
fn tile_log2(size: u32, target: u32) -> u32 {
    let mut k = 0;
    while (size << k) < target {
        k += 1;
    }
    k
}

/// Sequence header payload for a 8-bit 4:2:0 still picture.
///
/// Profile 0, one operating point, no timing or decoder model information,
/// no superres/CDEF/restoration, no filter-intra and no intra edge filter.
/// These choices are what make the M1 tile single-partition and DC-only; they
/// are legal (not merely tolerated) for any frame.
pub(crate) fn sequence_header(width: u32, height: u32) -> Vec<u8> {
    // A 1-pixel dimension still needs one bit (frame_width_bits_minus_1 is
    // zero for it).
    let width_bits = bit_length(width - 1).max(1);
    let height_bits = bit_length(height - 1).max(1);
    let mut w = BitWriter::new();
    w.f(3, 0); // seq_profile = 0 (8-bit 4:2:0)
    w.f(1, 1); // still_picture
    w.f(1, 1); // reduced_still_picture_header
    // Reduced form: timing_info_present_flag = 0,
    // decoder_model_info_present_flag = 0,
    // initial_display_delay_present_flag = 0,
    // operating_points_cnt_minus_1 = 0, operating_point_idc[0] = 0.
    w.f(5, 0); // seq_level_idx[0] = 0, level 2.0
    w.f(4, width_bits - 1); // frame_width_bits_minus_1
    w.f(4, height_bits - 1); // frame_height_bits_minus_1
    w.f(width_bits, width - 1); // max_frame_width_minus_1
    w.f(height_bits, height - 1); // max_frame_height_minus_1
    w.f(1, 0); // use_128x128_superblock = 0, 64x64 superblocks
    w.f(1, 0); // enable_filter_intra = 0
    w.f(1, 0); // enable_intra_edge_filter = 0
    // Reduced form: inter/intra compound, masked compound, warped
    // motion, dual filter, order hint, joint compound and ref frame
    // MVs are all inferred 0; seq_force_screen_content_tools and
    // seq_force_integer_mv are inferred SELECT.
    w.f(1, 0); // enable_superres = 0
    w.f(1, 0); // enable_cdef = 0
    w.f(1, 0); // enable_restoration = 0
    // color_config:
    w.f(1, 0); // high_bitdepth = 0 -> 8 bit
    w.f(1, 0); // mono_chrome = 0
    w.f(1, 0); // color_description_present_flag = 0
    w.f(1, 0); // color_range = 0 (MPEG range)
    // Profile 0 implies subsampling_x = subsampling_y = 1.
    w.f(2, 0); // chroma_sample_position = 0 (unknown)
    w.f(1, 0); // separate_uv_delta_q = 0
    w.f(1, 0); // film_grain_params_present = 0
    w.trailing_bits();
    w.into_bytes()
}

/// Frame header payload for a shown KEY_FRAME (reduced still picture form)
/// carrying residuals.
///
/// A non-zero `base_q_idx` makes the decoder read the delta-Q flag, the loop
/// filter parameters (all zero here), the transform mode selector (set to
/// `TX_MODE_SELECT` so the tile codes 16x16 luma transforms) and the reduced
/// transform set flag. CDF adaptation is disabled so the tile's symbol
/// probabilities stay at their defaults and the writer never has to track
/// adapted coefficient CDFs.
pub(crate) fn frame_header(width: u32, height: u32) -> Vec<u8> {
    // The dimensions only appear through the sequence header's maximums
    // because frame_size_override_flag is inferred 0 in the reduced form.
    debug_assert!(width > 0 && height > 0);
    let mut w = BitWriter::new();
    // show_existing_frame = 0, frame_type = KEY_FRAME, show_frame = 1,
    // showable_frame = 0 and error_resilient_mode = 1 are inferred.
    w.f(1, 1); // disable_cdf_update = 1
    w.f(1, 0); // allow_screen_content_tools = 0 (force_integer_mv inferred 0)
    w.f(1, 0); // render_and_frame_size_different = 0
    w.f(1, 1); // uniform_tile_spacing_flag = 1
    // tile_info(): one tile, but the syntax still writes one increment bit per
    // possible tile-column/tile-row log2 increment, all zero. The dimensions
    // are capped so that the minimum log2s stay zero (see
    // `tile::dimensions_supported`), which also keeps context_update_tile_id
    // and tile_size_bytes_minus_1 absent.
    let mi_cols = width.div_ceil(4);
    let mi_rows = height.div_ceil(4);
    let sb_cols = mi_cols.div_ceil(16);
    let sb_rows = mi_rows.div_ceil(16);
    let max_tile_width_sb = 4096 >> 6;
    let max_tile_area_sb = (4096 * 2304) >> (2 * 6);
    let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_cols = tile_log2(1, sb_cols.min(64));
    let max_log2_rows = tile_log2(1, sb_rows.min(64));
    let min_log2_tiles = tile_log2(max_tile_area_sb, sb_cols * sb_rows).max(min_log2_cols);
    debug_assert_eq!(min_log2_cols, 0, "single tile needs no forced columns");
    debug_assert_eq!(min_log2_tiles, 0, "single tile needs no forced rows");
    // The increment bits stop at the first zero: one zero bit per direction
    // whenever an increment is possible at all.
    if min_log2_cols < max_log2_cols {
        w.f(1, 0); // increment_tile_cols_log2 = 0
    }
    let min_log2_rows = min_log2_tiles.saturating_sub(min_log2_cols);
    if min_log2_rows < max_log2_rows {
        w.f(1, 0); // increment_tile_rows_log2 = 0
    }
    w.f(8, crate::tile::BASE_Q_IDX as u32);
    w.f(1, 0); // delta_q_y_dc: delta_coded = 0
    w.f(1, 0); // delta_q_u_dc: delta_coded = 0
    w.f(1, 0); // delta_q_u_ac: delta_coded = 0
    w.f(1, 0); // using_qmatrix = 0
    w.f(1, 0); // segmentation_enabled = 0
    w.f(1, 0); // delta_q_present = 0
    w.f(6, 0); // loop_filter_level[0] = 0
    w.f(6, 0); // loop_filter_level[1] = 0
    // Chroma loop filter levels are only coded when the luma levels are
    // non-zero.
    w.f(3, 0); // loop_filter_sharpness = 0
    w.f(1, 0); // loop_filter_delta_enabled = 0
    w.f(1, 1); // tx_mode_select = 1 -> TX_MODE_SELECT
    w.f(1, 0); // reduced_tx_set = 0
    w.byte_align();
    w.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MSB-first reader used to check the written headers field by field.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl BitReader<'_> {
        fn bit(&mut self) -> bool {
            let bit = self.data[self.pos / 8] >> (7 - self.pos % 8) & 1 != 0;
            self.pos += 1;
            bit
        }

        fn f(&mut self, n: u32) -> u32 {
            let mut v = 0;
            for _ in 0..n {
                v = v << 1 | self.bit() as u32;
            }
            v
        }
    }

    #[test]
    fn leb128_round_trips() {
        for (value, expected) in [
            (0usize, vec![0x00]),
            (1, vec![0x01]),
            (127, vec![0x7f]),
            (128, vec![0x80, 0x01]),
            (300, vec![0xac, 0x02]),
            (16384, vec![0x80, 0x80, 0x01]),
        ] {
            let mut out = Vec::new();
            write_leb128(value, &mut out);
            assert_eq!(out, expected, "leb128({value})");
        }
    }

    #[test]
    fn obu_framing() {
        let mut out = Vec::new();
        write_obu(&mut out, OBU_TEMPORAL_DELIMITER, &[]);
        assert_eq!(out, vec![0x12, 0x00]);
        let mut out = Vec::new();
        write_obu(&mut out, OBU_FRAME, &[0xaa; 200]);
        assert_eq!(&out[..3], &[0x32, 0xc8, 0x01]);
        assert_eq!(out.len(), 3 + 200);
    }

    #[test]
    fn sequence_header_fields() {
        let payload = sequence_header(64, 64);
        let mut r = BitReader {
            data: &payload,
            pos: 0,
        };
        assert_eq!(r.f(3), 0); // seq_profile
        assert_eq!(r.f(1), 1); // still_picture
        assert_eq!(r.f(1), 1); // reduced_still_picture_header
        assert_eq!(r.f(5), 0); // seq_level_idx[0]
        assert_eq!(r.f(4), 5); // frame_width_bits_minus_1
        assert_eq!(r.f(4), 5); // frame_height_bits_minus_1
        assert_eq!(r.f(6), 63); // max_frame_width_minus_1
        assert_eq!(r.f(6), 63); // max_frame_height_minus_1
        assert_eq!(r.f(1), 0); // use_128x128_superblock
        assert_eq!(r.f(1), 0); // enable_filter_intra
        assert_eq!(r.f(1), 0); // enable_intra_edge_filter
        assert_eq!(r.f(1), 0); // enable_superres
        assert_eq!(r.f(1), 0); // enable_cdef
        assert_eq!(r.f(1), 0); // enable_restoration
        assert_eq!(r.f(1), 0); // high_bitdepth
        assert_eq!(r.f(1), 0); // mono_chrome
        assert_eq!(r.f(1), 0); // color_description_present_flag
        assert_eq!(r.f(1), 0); // color_range
        assert_eq!(r.f(2), 0); // chroma_sample_position
        assert_eq!(r.f(1), 0); // separate_uv_delta_q
        assert_eq!(r.f(1), 0); // film_grain_params_present
        assert_eq!(r.f(1), 1); // trailing_one_bit
    }

    #[test]
    fn frame_header_fields() {
        let payload = frame_header(64, 64);
        let mut r = BitReader {
            data: &payload,
            pos: 0,
        };
        assert_eq!(r.f(1), 1); // disable_cdf_update
        assert_eq!(r.f(1), 0); // allow_screen_content_tools
        assert_eq!(r.f(1), 0); // render_and_frame_size_different
        assert_eq!(r.f(1), 1); // uniform_tile_spacing_flag
        assert_eq!(r.f(8), crate::tile::BASE_Q_IDX as u32); // base_q_idx
        assert_eq!(r.f(1), 0); // delta_q_y_dc.delta_coded
        assert_eq!(r.f(1), 0); // delta_q_u_dc.delta_coded
        assert_eq!(r.f(1), 0); // delta_q_u_ac.delta_coded
        assert_eq!(r.f(1), 0); // using_qmatrix
        assert_eq!(r.f(1), 0); // segmentation_enabled
        assert_eq!(r.f(1), 0); // delta_q_present
        assert_eq!(r.f(6), 0); // loop_filter_level[0]
        assert_eq!(r.f(6), 0); // loop_filter_level[1]
        assert_eq!(r.f(3), 0); // loop_filter_sharpness
        assert_eq!(r.f(1), 0); // loop_filter_delta_enabled
        assert_eq!(r.f(1), 1); // tx_mode_select
        assert_eq!(r.f(1), 0); // reduced_tx_set
    }

    /// A multi-superblock frame writes the (zero) tile log2 increment bits
    /// that a single-superblock frame does not have.
    #[test]
    fn frame_header_tile_increments() {
        // 128x96: 2x2 superblocks, so one possible column increment and one
        // possible row increment.
        let payload = frame_header(128, 96);
        let mut r = BitReader {
            data: &payload,
            pos: 0,
        };
        assert_eq!(r.f(1), 1); // disable_cdf_update
        assert_eq!(r.f(1), 0); // allow_screen_content_tools
        assert_eq!(r.f(1), 0); // render_and_frame_size_different
        assert_eq!(r.f(1), 1); // uniform_tile_spacing_flag
        assert_eq!(r.f(1), 0); // increment_tile_cols_log2
        assert_eq!(r.f(1), 0); // increment_tile_rows_log2
        assert_eq!(r.f(8), crate::tile::BASE_Q_IDX as u32); // base_q_idx
    }
}
