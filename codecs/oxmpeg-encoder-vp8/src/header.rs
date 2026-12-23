// VP8 keyframe header writer.
//
// The exact inverse of `oxmpeg_codec_vp8::header::decode_frame_header` for a
// keyframe with segmentation, loop-filter deltas and coefficient partitions
// all disabled, no probability updates, and a single coefficient partition.
// The frame-level loop filter level is written but no per-MB deltas.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_codec_vp8::data::{MV_UPDATE_PROB, TOKEN_UPDATE_PROBS};
use oxmpeg_codec_vp8::types::FrameType;

use crate::bool_encoder::BoolEncoder;

/// VP8 keyframe start code (`0x2a019d`, little endian on the wire).
pub(crate) const KEYFRAME_START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];

/// The 8-bit probability used for the `mb_skip_coeff` flag. The header
/// carries it explicitly, so the encoder and both decoders agree on it
/// (the decoder's built-in default is not part of the bitstream).
pub(crate) const SKIP_PROB: u8 = 128;

/// Interframe mode probabilities. The interframe header always carries the
/// intra / last / golden probabilities, so the encoder picks fixed values
/// and uses the same ones for its own mode decisions.
pub(crate) const INTRA_PROB: u8 = 128;
pub(crate) const LAST_PROB: u8 = 128;
pub(crate) const GOLDEN_PROB: u8 = 128;

/// Dimensions must fit the 14-bit keyframe header fields.
pub(crate) fn dimensions_supported(width: u32, height: u32) -> bool {
    width != 0 && height != 0 && width <= 0x3fff && height <= 0x3fff
}

/// Write the keyframe header bits into `c` up to (and including) the
/// `mb_skip_coeff` probability. Macroblock mode bits follow in the same
/// boolean-coded partition.
pub(crate) fn write_header(c: &mut BoolEncoder, qp: u8, filter_level: u8) {
    // colorspace (0 = unspecified/BT.470BG) and fullrange (0 = MPEG range).
    c.put_bit(false);
    c.put_bit(false);
    // segmentation_enabled = 0.
    c.put_bit(false);
    // filter_type (0 = normal), filter_level, sharpness = 0.
    c.put_bit(false);
    c.put_uint(filter_level.min(63) as u32, 6);
    c.put_uint(0, 3);
    // loop_filter_delta_enabled = 0.
    c.put_bit(false);
    // log2(num_coeff_partitions) = 0, i.e. one coefficient partition.
    c.put_uint(0, 2);
    // Quantiser indices: yac_qi plus five absent deltas.
    c.put_uint(qp.min(127) as u32, 7);
    for _ in 0..5 {
        c.put_sint(0, 4);
    }
    // refresh_entropy_probs: the (all-default) probabilities below stay valid
    // for future frames.
    c.put_bit(true);
    // Token probability update table: no updates (13.3 in the spec).
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for l in 0..11 {
                    c.put(false, TOKEN_UPDATE_PROBS[i][j][k][l]);
                }
            }
        }
    }
    // mb_skip_coeff_enabled plus its explicit probability.
    c.put_bit(true);
    c.put_uint(SKIP_PROB as u32, 8);
}

/// Write an interframe header into `c` up to (and including) the
/// `mb_skip_coeff` probability. `filter_level` sets the in-loop deblocking
/// filter level. `refresh_golden` / `refresh_altref` select whether GOLDEN /
/// ALTREF become this frame (otherwise the slot is kept), and `sign_bias`
/// carries the two sign-bias bits the MV predictor uses. LAST is always
/// refreshed with this frame, and every probability stays at its default.
pub(crate) fn write_inter_header(
    c: &mut BoolEncoder,
    qp: u8,
    filter_level: u8,
    refresh_golden: bool,
    refresh_altref: bool,
    sign_bias: [i8; 4],
) {
    // segmentation_enabled = 0.
    c.put_bit(false);
    // filter_type (0 = normal), filter_level, sharpness = 0.
    c.put_bit(false);
    c.put_uint(filter_level.min(63) as u32, 6);
    c.put_uint(0, 3);
    // loop_filter_delta_enabled = 0.
    c.put_bit(false);
    // log2(num_coeff_partitions) = 0, i.e. one coefficient partition.
    c.put_uint(0, 2);
    // Quantiser indices: yac_qi plus five absent deltas.
    c.put_uint(qp.min(127) as u32, 7);
    for _ in 0..5 {
        c.put_sint(0, 4);
    }
    // refresh_golden_frame / refresh_alternate_frame. A 0 flag is followed by
    // the 2-bit copy selector (0 = keep the buffer); a 1 flag refreshes the
    // slot with this frame and carries no selector. The two sign-bias bits
    // follow (GOLDEN then ALTREF); LAST's bias is implicitly 0.
    c.put_bit(refresh_golden);
    c.put_bit(refresh_altref);
    if !refresh_golden {
        c.put_uint(0, 2);
    }
    if !refresh_altref {
        c.put_uint(0, 2);
    }
    c.put_bit(sign_bias[FrameType::Golden.index()] != 0);
    c.put_bit(sign_bias[FrameType::AltRef.index()] != 0);
    // refresh_entropy_probs: the (all-default) probabilities below stay valid
    // for future frames.
    c.put_bit(true);
    // refresh_last: LAST becomes this frame.
    c.put_bit(true);
    // Token probability update table: no updates (13.3 in the spec).
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for l in 0..11 {
                    c.put(false, TOKEN_UPDATE_PROBS[i][j][k][l]);
                }
            }
        }
    }
    // mb_skip_coeff_enabled plus its explicit probability.
    c.put_bit(true);
    c.put_uint(SKIP_PROB as u32, 8);
    // Interframe mode probabilities: intra, last, golden.
    c.put_uint(INTRA_PROB as u32, 8);
    c.put_uint(LAST_PROB as u32, 8);
    c.put_uint(GOLDEN_PROB as u32, 8);
    // No 16x16 or chroma intra-prediction probability updates.
    c.put_bit(false);
    c.put_bit(false);
    // No MV probability updates.
    for i in 0..2 {
        for j in 0..19 {
            c.put(false, MV_UPDATE_PROB[i][j]);
        }
    }
}

/// Assemble a keyframe from its two boolean-coded partitions.
pub(crate) fn assemble_frame(
    width: u32,
    height: u32,
    header_partition: &[u8],
    coeff_partition: &[u8],
) -> Vec<u8> {
    debug_assert!(header_partition.len() < (1 << 19));
    let mut out = Vec::with_capacity(10 + header_partition.len() + coeff_partition.len());
    // Frame tag: keyframe (bit 0 clear), profile 0, show_frame (bit 4 set),
    // then the 19-bit size of the first partition.
    let tag = ((header_partition.len() as u32) << 5) | 0x10;
    out.extend_from_slice(&tag.to_le_bytes()[..3]);
    out.extend_from_slice(&KEYFRAME_START_CODE);
    // 14-bit width/height, top 2 bits are the scaling fields (zero here).
    out.extend_from_slice(&(width as u16).to_le_bytes());
    out.extend_from_slice(&(height as u16).to_le_bytes());
    out.extend_from_slice(header_partition);
    out.extend_from_slice(coeff_partition);
    out
}

/// Assemble an interframe from its two boolean-coded partitions. Interframes
/// have no start code and no dimensions; the decoder keeps them from the last
/// keyframe.
pub(crate) fn assemble_inter_frame(header_partition: &[u8], coeff_partition: &[u8]) -> Vec<u8> {
    debug_assert!(header_partition.len() < (1 << 19));
    let mut out = Vec::with_capacity(3 + header_partition.len() + coeff_partition.len());
    // Frame tag: interframe (bit 0 set), profile 0, show_frame (bit 4 set),
    // then the 19-bit size of the first partition.
    let tag = ((header_partition.len() as u32) << 5) | 0x10 | 0x1;
    out.extend_from_slice(&tag.to_le_bytes()[..3]);
    out.extend_from_slice(header_partition);
    out.extend_from_slice(coeff_partition);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp8::data::{MV_DEFAULT_PROB, PRED8X8C_PROB_INTER, PRED16X16_PROB_INTER};
    use oxmpeg_codec_vp8::header::{decode_frame_header, initial_probabilities};
    use oxmpeg_codec_vp8::types::{FRAME_NONE, LfDelta, Segmentation};

    #[test]
    fn header_parses_with_the_decoder() {
        for qp in [0u8, 1, 32, 100, 127] {
            let mut c = BoolEncoder::new();
            write_header(&mut c, qp, 0);
            let header = c.finish();
            let frame = assemble_frame(320, 192, &header, &[0u8; 8]);
            let parsed = decode_frame_header(
                &frame,
                &initial_probabilities(),
                &LfDelta::default(),
                &Segmentation::default(),
                0,
                0,
            )
            .expect("header parses");
            assert!(parsed.info.keyframe);
            assert_eq!(parsed.info.width, 320);
            assert_eq!(parsed.info.height, 192);
            assert_eq!(parsed.info.mb_width, 20);
            assert_eq!(parsed.info.mb_height, 12);
            assert!(!parsed.info.segmentation.enabled);
            assert_eq!(parsed.info.filter_level, 0);
            assert!(!parsed.info.lf_delta.enabled);
            assert!(parsed.info.mbskip_enabled);
            assert_eq!(parsed.info.probs.mbskip, SKIP_PROB);
            assert_eq!(parsed.info.num_coeff_partitions, 1);
            let got = parsed.info.qmat[0];
            let want = crate::quant::qmat_for(qp);
            assert_eq!(got.luma_qmul, want.luma_qmul);
            assert_eq!(got.luma_dc_qmul, want.luma_dc_qmul);
            assert_eq!(got.chroma_qmul, want.chroma_qmul);
        }
    }

    #[test]
    fn inter_header_parses_with_the_decoder() {
        for qp in [0u8, 32, 127] {
            for (refresh_golden, refresh_altref, sign_bias) in [
                (false, false, [0i8; 4]),
                (true, false, [0, 0, 1, 0]),
                (false, true, [0, 0, 0, 1]),
                (true, true, [0, 0, 1, 1]),
            ] {
                let mut c = BoolEncoder::new();
                write_inter_header(&mut c, qp, 0, refresh_golden, refresh_altref, sign_bias);
                let header = c.finish();
                let frame = assemble_inter_frame(&header, &[0u8; 8]);
                let parsed = decode_frame_header(
                    &frame,
                    &initial_probabilities(),
                    &LfDelta::default(),
                    &Segmentation::default(),
                    320,
                    192,
                )
                .expect("header parses");
                assert!(!parsed.info.keyframe);
                assert!(!parsed.info.invisible);
                // Interframes carry no dimensions: they come from the caller.
                assert_eq!((parsed.info.width, parsed.info.height), (320, 192));
                assert_eq!((parsed.info.mb_width, parsed.info.mb_height), (20, 12));
                assert!(!parsed.info.segmentation.enabled);
                assert_eq!(parsed.info.filter_level, 0);
                assert!(!parsed.info.lf_delta.enabled);
                assert!(parsed.info.mbskip_enabled);
                assert_eq!(parsed.info.probs.mbskip, SKIP_PROB);
                assert_eq!(parsed.info.probs.intra, INTRA_PROB);
                assert_eq!(parsed.info.probs.last, LAST_PROB);
                assert_eq!(parsed.info.probs.golden, GOLDEN_PROB);
                assert_eq!(parsed.info.probs.pred16x16, PRED16X16_PROB_INTER);
                assert_eq!(parsed.info.probs.pred8x8c, PRED8X8C_PROB_INTER);
                assert_eq!(parsed.info.probs.mvc, MV_DEFAULT_PROB);
                assert!(parsed.info.update_last);
                let want = |refresh: bool| {
                    if refresh {
                        FrameType::Current as i32
                    } else {
                        FRAME_NONE
                    }
                };
                assert_eq!(parsed.info.update_golden, want(refresh_golden));
                assert_eq!(parsed.info.update_altref, want(refresh_altref));
                assert_eq!(parsed.info.sign_bias, sign_bias);
                assert_eq!(parsed.info.num_coeff_partitions, 1);
                assert_eq!(
                    parsed.info.qmat[0].luma_qmul,
                    crate::quant::qmat_for(qp).luma_qmul
                );
            }
        }
    }

    #[test]
    fn filter_level_roundtrips() {
        for level in [0u8, 1, 32, 63] {
            let mut c = BoolEncoder::new();
            write_header(&mut c, 32, level);
            let frame = assemble_frame(64, 48, &c.finish(), &[0u8; 8]);
            let parsed = decode_frame_header(
                &frame,
                &initial_probabilities(),
                &LfDelta::default(),
                &Segmentation::default(),
                0,
                0,
            )
            .expect("header parses");
            assert_eq!(parsed.info.filter_level, level);
            assert!(!parsed.info.filter_simple);

            let mut c = BoolEncoder::new();
            write_inter_header(&mut c, 32, level, false, false, [0i8; 4]);
            let frame = assemble_inter_frame(&c.finish(), &[0u8; 8]);
            let parsed = decode_frame_header(
                &frame,
                &initial_probabilities(),
                &LfDelta::default(),
                &Segmentation::default(),
                64,
                48,
            )
            .expect("header parses");
            assert_eq!(parsed.info.filter_level, level);
            assert!(!parsed.info.filter_simple);
        }
    }
}
