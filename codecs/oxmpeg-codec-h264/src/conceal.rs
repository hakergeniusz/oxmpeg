#![allow(unsafe_code)] // reads joined reference pictures through SharedPicture::data()

//! Macroblock-level error concealment for damaged slices.
//!
//! Mirrors FFmpeg's default error-resilience behavior (`error_resilience.c` as
//! wired up by `h264dec.c` `decode_nal_units`): every macroblock that no slice
//! covered is reconstructed from a reference picture, and pictures without a
//! usable reference fall back to spatial (DC) prediction from already decoded
//! neighbors.
//!
//! FFmpeg fills missing MBs in `ff_er_frame_end()` by guessing a motion vector
//! per damaged MB and calling `h264_er_decode_mb()`, which simply runs the
//! normal inter reconstruction against `ref_list[0][0]`. Oxmpeg does the same
//! with a zero motion vector: the co-located MB of the first L0 reference is
//! copied. When no reference is available (e.g. a damaged IDR) FFmpeg switches
//! to intra concealment (`put_dc`); Oxmpeg fills the MB with the DC average of
//! its decoded top/left neighbors.
//!
//! The pass is controlled by the same option as FFmpeg: `error_concealment`
//! (default 3, `FF_EC_GUESS_MVS | FF_EC_DEBLOCK`).

use crate::deblock::MbDeblockInfo;
use crate::direct;
use crate::mb::FrameDecodeContext;
use crate::shared_picture::RefPic;
use crate::slice::SliceHeader;

/// FFmpeg `FF_EC_GUESS_MVS`: enable motion vector guessing during concealment.
pub const FF_EC_GUESS_MVS: i64 = 1;
/// FFmpeg `FF_EC_DEBLOCK`: enable the error-resilience block filter.
pub const FF_EC_DEBLOCK: i64 = 2;
/// FFmpeg default `error_concealment` (`options_table.h`: `.i64 = 3`).
pub const DEFAULT_ERROR_CONCEALMENT: i64 = FF_EC_GUESS_MVS | FF_EC_DEBLOCK;
/// FFmpeg `AV_EF_EXPLODE`: abort decoding on minor error detection
/// (`err_detect` flag 8).
pub const AV_EF_EXPLODE: i64 = 8;
/// Sentinelled `slice_table` entry for an MB no slice covered
/// (`FrameDecodeContext::new` initializes every entry to `u16::MAX`).
pub const UNDECODED_MB: u16 = u16::MAX;

/// Fill every MB that no slice decoded.
///
/// `ref_pic` is the first L0 reference of the picture (FFmpeg's
/// `ref_list[0][0]`, or L1 for a B picture without L0). `ref_identity` is that
/// reference's encoded deblock identity (`dpb_idx * 4 + parity`), if known.
/// FFmpeg skips error resilience for field pictures (`!FIELD_PICTURE(h)` in
/// `h264dec.c`), so this does too.
pub fn conceal_missing_mbs(
    fdc: &mut FrameDecodeContext,
    ref_pic: Option<&RefPic>,
    ref_identity: Option<i32>,
    hdr: &SliceHeader,
) {
    if hdr.field_pic_flag {
        return;
    }
    let total = (fdc.mb_width * fdc.mb_height) as usize;
    if total == 0 || fdc.slice_table.len() < total {
        return;
    }
    if !fdc.slice_table[..total].contains(&UNDECODED_MB) {
        return;
    }

    // A reference is usable when it is a full frame with the same geometry and
    // sample format (FFmpeg drops last_pic/next_pic on mismatch).
    let frame_ref = ref_pic.filter(|r| {
        if r.parity != 3 {
            return false;
        }
        // SAFETY: reference pictures are joined before this frame is
        // dispatched (`join_oldest_in_flight` for every reference frame), so
        // the whole picture is complete and all rows are published.
        let p = unsafe { r.data() };
        p.width == fdc.pic.width
            && p.height == fdc.pic.height
            && p.chroma_format_idc == fdc.pic.chroma_format_idc
            && p.bit_depth == fdc.pic.bit_depth
    });

    let qp = hdr.slice_qp as u8;
    let identity = ref_identity.unwrap_or_else(|| frame_ref.map_or(i32::MIN, |r| r.poc));

    for mb_idx in 0..total {
        if fdc.slice_table[mb_idx] != UNDECODED_MB {
            continue;
        }
        let mb_x = (mb_idx as u32) % fdc.mb_width;
        let mb_y = (mb_idx as u32) / fdc.mb_width;
        match frame_ref {
            Some(r) => copy_colocated_mb(fdc, r, mb_x, mb_y),
            None => fill_dc_mb(fdc, mb_x, mb_y),
        }
        mark_concealed_mb(fdc, mb_idx, mb_x, mb_y, qp, frame_ref.is_some(), identity);
    }
}

/// Copy the co-located MB (zero MV) from `r` into the current picture.
fn copy_colocated_mb(fdc: &mut FrameDecodeContext, r: &RefPic, mb_x: u32, mb_y: u32) {
    // SAFETY: see `conceal_missing_mbs`; the reference picture is complete.
    let src = unsafe { r.data() };
    let (cw, ch) = chroma_dims(fdc.pic.chroma_format_idc);
    let (x, y) = (mb_x as usize * 16, mb_y as usize * 16);
    let (cx, cy) = (mb_x as usize * cw, mb_y as usize * ch);
    let high_depth = !fdc.pic.y16.is_empty() && !src.y16.is_empty();

    {
        let dst = &mut *fdc.pic;
        copy_plane(&mut dst.y, dst.y_stride, &src.y, src.y_stride, x, y, 16, 16);
        if cw > 0 {
            copy_plane(
                &mut dst.u,
                dst.uv_stride,
                &src.u,
                src.uv_stride,
                cx,
                cy,
                cw,
                ch,
            );
            copy_plane(
                &mut dst.v,
                dst.uv_stride,
                &src.v,
                src.uv_stride,
                cx,
                cy,
                cw,
                ch,
            );
        }
        if high_depth {
            copy_plane16(
                &mut dst.y16,
                dst.y_stride,
                &src.y16,
                src.y_stride,
                x,
                y,
                16,
                16,
            );
            if cw > 0 {
                copy_plane16(
                    &mut dst.u16,
                    dst.uv_stride,
                    &src.u16,
                    src.uv_stride,
                    cx,
                    cy,
                    cw,
                    ch,
                );
                copy_plane16(
                    &mut dst.v16,
                    dst.uv_stride,
                    &src.v16,
                    src.uv_stride,
                    cx,
                    cy,
                    cw,
                    ch,
                );
            }
        }
    }
}

/// Spatial concealment: fill the MB with the DC average of its decoded top and
/// left neighbors (FFmpeg's `put_dc` after `guess_dc`), or a neutral value when
/// no neighbor is available.
fn fill_dc_mb(fdc: &mut FrameDecodeContext, mb_x: u32, mb_y: u32) {
    let mb_idx = (mb_y * fdc.mb_width + mb_x) as usize;
    let has_top = mb_y > 0 && fdc.slice_table[mb_idx - fdc.mb_width as usize] != UNDECODED_MB;
    let has_left = mb_x > 0 && fdc.slice_table[mb_idx - 1] != UNDECODED_MB;
    let (cw, ch) = chroma_dims(fdc.pic.chroma_format_idc);
    let (x, y) = (mb_x as usize * 16, mb_y as usize * 16);
    let (cx, cy) = (mb_x as usize * cw, mb_y as usize * ch);
    let high_depth = !fdc.pic.y16.is_empty();
    let neutral16 = 1u16 << (fdc.pic.bit_depth - 1);

    // Average per plane: (top edge row, left edge column).
    let mut avg = [[0u64; 3]; 3]; // [edge][plane], 0 = top, 1 = left
    let mut count = [[0u32; 3]; 3];
    let planes: [(usize, usize, usize, usize); 3] =
        [(x, y, 16, 16), (cx, cy, cw, ch), (cx, cy, cw, ch)];
    for (plane, &(px, py, pw, ph)) in planes.iter().enumerate() {
        if pw == 0 || ph == 0 {
            continue;
        }
        let (stride, data, data16): (usize, &[u8], &[u16]) = match plane {
            0 => (fdc.pic.y_stride, &fdc.pic.y, &fdc.pic.y16),
            1 => (fdc.pic.uv_stride, &fdc.pic.u, &fdc.pic.u16),
            _ => (fdc.pic.uv_stride, &fdc.pic.v, &fdc.pic.v16),
        };
        let use16 = high_depth && !data16.is_empty();
        if has_top {
            let off = (py - 1) * stride + px;
            for k in 0..pw {
                avg[0][plane] += u64::from(if use16 {
                    data16[off + k]
                } else {
                    u16::from(data[off + k])
                });
            }
            count[0][plane] += pw as u32;
        }
        if has_left {
            let off = py * stride + px - 1;
            for row in 0..ph {
                avg[1][plane] += u64::from(if use16 {
                    data16[off + row * stride]
                } else {
                    u16::from(data[off + row * stride])
                });
            }
            count[1][plane] += ph as u32;
        }
    }
    let dc8 = |plane: usize| -> u8 {
        let c = count[0][plane] + count[1][plane];
        if c == 0 {
            (u32::from(neutral16) >> (fdc.pic.bit_depth - 8)) as u8
        } else {
            ((avg[0][plane] + avg[1][plane]) / u64::from(c)) as u8
        }
    };
    let dc16 = |plane: usize| -> u16 {
        let c = count[0][plane] + count[1][plane];
        if c == 0 {
            neutral16
        } else {
            ((avg[0][plane] + avg[1][plane]) / u64::from(c)) as u16
        }
    };
    let (dy, du, dv) = (dc8(0), dc8(1), dc8(2));

    let dst = &mut *fdc.pic;
    fill_plane(&mut dst.y, dst.y_stride, x, y, 16, 16, dy);
    if cw > 0 {
        fill_plane(&mut dst.u, dst.uv_stride, cx, cy, cw, ch, du);
        fill_plane(&mut dst.v, dst.uv_stride, cx, cy, cw, ch, dv);
    }
    if high_depth {
        fill_plane16(&mut dst.y16, dst.y_stride, x, y, 16, 16, dc16(0));
        if cw > 0 {
            fill_plane16(&mut dst.u16, dst.uv_stride, cx, cy, cw, ch, dc16(1));
            fill_plane16(&mut dst.v16, dst.uv_stride, cx, cy, cw, ch, dc16(2));
        }
    }
}

/// Record a concealed MB in the per-picture state: deblock info, motion
/// context and slice table.
fn mark_concealed_mb(
    fdc: &mut FrameDecodeContext,
    mb_idx: usize,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    from_ref: bool,
    ref_identity: i32,
) {
    fdc.slice_table[mb_idx] = fdc.current_slice;
    fdc.mb_field_flag[mb_idx] = false;
    fdc.mb_kind[mb_idx] = if from_ref {
        direct::MBK_16X16
    } else {
        direct::MBK_INTRA
    };

    let ref_idx = if from_ref { 0 } else { -1 };
    for blk in 0..16 {
        fdc.mv_ctx
            .set_raw(mb_x, mb_y, blk, [0, 0], ref_idx, ref_idx);
        fdc.mv_ctx.set_l1_raw(mb_x, mb_y, blk, [0, 0], -1, -1);
    }

    let identity = if from_ref { ref_identity } else { i32::MIN };
    fdc.mb_info[mb_idx] = MbDeblockInfo {
        is_intra: !from_ref,
        qp,
        list_count: 1,
        non_zero_count: [0; 48],
        ref_poc: [identity; 16],
        mv: [[0; 2]; 16],
        ref_poc_l1: [i32::MIN; 16],
        mv_l1: [[0; 2]; 16],
        transform_8x8: false,
        cbp: 0,
        is_cabac: false,
        mb_field: false,
    };
}

/// Chroma MB dimensions for a chroma format: (width, height), (0, 0) for
/// monochrome.
fn chroma_dims(chroma_format_idc: u8) -> (usize, usize) {
    match chroma_format_idc {
        1 => (8, 8),
        2 => (8, 16),
        3 => (16, 16),
        _ => (0, 0),
    }
}

#[allow(clippy::too_many_arguments)] // plane geometry mirrors the C memcpy loop
fn copy_plane(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    for row in 0..h {
        let d = (y + row) * dst_stride + x;
        let s = (y + row) * src_stride + x;
        dst[d..d + w].copy_from_slice(&src[s..s + w]);
    }
}

#[allow(clippy::too_many_arguments)] // plane geometry mirrors the C memcpy loop
fn copy_plane16(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_stride: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    for row in 0..h {
        let d = (y + row) * dst_stride + x;
        let s = (y + row) * src_stride + x;
        dst[d..d + w].copy_from_slice(&src[s..s + w]);
    }
}

#[allow(clippy::too_many_arguments)] // plane geometry mirrors the C memset loop
fn fill_plane(dst: &mut [u8], stride: usize, x: usize, y: usize, w: usize, h: usize, value: u8) {
    for row in 0..h {
        let d = (y + row) * stride + x;
        dst[d..d + w].fill(value);
    }
}

#[allow(clippy::too_many_arguments)] // plane geometry mirrors the C memset loop
fn fill_plane16(
    dst: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    value: u16,
) {
    for row in 0..h {
        let d = (y + row) * stride + x;
        dst[d..d + w].fill(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pps::Pps;
    use crate::sps::Sps;

    fn test_fdc(mb_width: u32, mb_height: u32) -> FrameDecodeContext {
        let sps = Sps {
            mb_width,
            mb_height,
            chroma_format_idc: 1,
            ..Sps::default()
        };
        // Minimal PPS matching the test SPS (mirrors slice.rs test_parameter_sets).
        let pps = Pps {
            pps_id: 0,
            sps_id: 0,
            bit_depth_luma: 8,
            entropy_coding_mode_flag: false,
            bottom_field_pic_order_in_frame_present: false,
            num_slice_groups: 1,
            fmo: Default::default(),
            num_ref_idx_l0_default_active: 1,
            num_ref_idx_l1_default_active: 1,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp: 26,
            pic_init_qs: 26,
            chroma_qp_index_offset: [0, 0],
            chroma_qp_table: [crate::tables::CHROMA_QP_TABLE; 2].map(|row| {
                let mut table = [0u8; crate::tables::QP_MAX_NUM + 1];
                table[..row.len()].copy_from_slice(&row);
                table
            }),
            deblocking_filter_parameters_present: true,
            constrained_intra_pred: false,
            redundant_pic_cnt_present: false,
            transform_8x8_mode: false,
            scaling_matrix4: [[16; 16]; 6],
            scaling_matrix8: [[16; 64]; 6],
            scaling_matrix_present: false,
        };
        FrameDecodeContext::new(&sps, &pps, None)
    }

    fn test_hdr() -> SliceHeader {
        SliceHeader {
            field_pic_flag: false,
            slice_qp: 26,
            ..SliceHeader::default()
        }
    }

    #[test]
    fn no_missing_mbs_is_a_no_op() {
        let mut fdc = test_fdc(2, 2);
        for mb in fdc.slice_table.iter_mut() {
            *mb = 0;
        }
        let before = fdc.pic.y.clone();
        conceal_missing_mbs(&mut fdc, None, None, &test_hdr());
        assert_eq!(fdc.pic.y, before);
    }

    #[test]
    fn field_pictures_are_skipped() {
        let mut fdc = test_fdc(2, 2);
        let mut hdr = test_hdr();
        hdr.field_pic_flag = true;
        let before = fdc.pic.y.clone();
        conceal_missing_mbs(&mut fdc, None, None, &hdr);
        assert_eq!(fdc.pic.y, before);
        assert!(fdc.slice_table.iter().all(|&s| s == UNDECODED_MB));
    }

    #[test]
    fn dc_fill_uses_left_neighbor() {
        let mut fdc = test_fdc(2, 1);
        let stride = fdc.pic.y_stride;
        // MB 0 is decoded and filled with 100.
        fdc.slice_table[0] = 0;
        for row in 0..16 {
            for x in 0..16 {
                fdc.pic.y[row * stride + x] = 100;
            }
        }
        conceal_missing_mbs(&mut fdc, None, None, &test_hdr());
        assert_eq!(fdc.slice_table[1], fdc.current_slice);
        for row in 0..16 {
            for x in 16..32 {
                assert_eq!(fdc.pic.y[row * stride + x], 100);
            }
        }
        assert!(fdc.mb_info[1].is_intra);
    }

    #[test]
    fn dc_fill_without_neighbors_is_neutral() {
        let mut fdc = test_fdc(1, 1);
        conceal_missing_mbs(&mut fdc, None, None, &test_hdr());
        assert!(fdc.pic.y.iter().all(|&v| v == 128));
        assert!(fdc.pic.u.iter().all(|&v| v == 128));
    }

    #[test]
    fn missing_mb_is_copied_from_reference() {
        use crate::deblock::PictureBuffer;
        use crate::shared_picture::SharedPicture;

        let mut fdc = test_fdc(1, 1);
        let ref_pic = RefPic::frame(
            SharedPicture::new(PictureBuffer {
                y: vec![42u8; 16 * 16],
                u: vec![7u8; 8 * 8],
                v: vec![9u8; 8 * 8],
                y_stride: 16,
                uv_stride: 8,
                width: 16,
                height: 16,
                mb_width: 1,
                mb_height: 1,
                bit_depth: 8,
                chroma_format_idc: 1,
                ..PictureBuffer::empty()
            }),
            0,
            0,
        );

        conceal_missing_mbs(&mut fdc, Some(&ref_pic), Some(12), &test_hdr());

        assert!(fdc.pic.y.iter().all(|&v| v == 42));
        assert!(fdc.pic.u.iter().all(|&v| v == 7));
        assert!(fdc.pic.v.iter().all(|&v| v == 9));
        assert!(!fdc.mb_info[0].is_intra);
        assert_eq!(fdc.mb_info[0].ref_poc[0], 12);
        assert_eq!(fdc.mv_ctx.ref_idx[0], 0);
    }
}
