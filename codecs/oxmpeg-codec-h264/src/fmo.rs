// H.264 Flexible Macroblock Ordering (FMO).
//
// The slice group map assigns every macroblock of a picture to one slice
// group. Slices then contain only macroblocks of their own group, visited in
// raster scan order (H.264 8.2.2 "NextMbAddress").
//
// Reference: ITU-T H.264 8.2.2, JM reference decoder `fmo.c`
// (FmoGenerateMapUnitToSliceGroupMap / FmoGenerateMbToSliceGroupMap).

use crate::pps::{FmoParams, Pps};
use crate::sps::Sps;

/// PicSizeInMapUnits for the active SPS (H.264 7.4.2.1.1).
///
/// One map unit is one macroblock for frame-only streams, one macroblock pair
/// for MBAFF frames, and two frame rows for field-capable frame pictures.
pub fn pic_size_in_map_units(sps: &Sps) -> usize {
    let pic_height_in_map_units = if sps.frame_mbs_only_flag {
        sps.mb_height
    } else {
        sps.mb_height / 2
    };
    (sps.mb_width * pic_height_in_map_units) as usize
}

/// Number of bits per `slice_group_id` entry: Ceil(Log2(num_slice_groups)).
pub fn slice_group_id_bits(num_slice_groups_minus1: u32) -> usize {
    // Same as av_log2(2 * n + 1) in FFmpeg cbs_h264: Ceil(Log2(n + 1)).
    (32 - num_slice_groups_minus1.leading_zeros()) as usize
}

/// Build MbToSliceGroupMap for one picture (JM `FmoInit`).
///
/// Returns `None` when the PPS uses a single slice group.
/// `field_pic` selects the field-picture MB layout; `slice_group_change_cycle`
/// comes from the slice header and is only used by map types 3-5.
pub fn mb_slice_group_map(
    pps: &Pps,
    sps: &Sps,
    field_pic: bool,
    slice_group_change_cycle: u32,
) -> Option<Vec<u8>> {
    if pps.num_slice_groups <= 1 {
        return None;
    }
    let width = sps.mb_width as usize;
    let map_units = pic_size_in_map_units(sps);
    let height = map_units / width;
    let map = generate_map_unit_map(
        &pps.fmo,
        pps.num_slice_groups as usize,
        width,
        height,
        slice_group_change_cycle,
    );
    Some(expand_mb_map(
        &map,
        width,
        sps.mb_height as usize,
        sps.frame_mbs_only_flag,
        sps.mb_aff,
        field_pic,
    ))
}

/// Expand MapUnitToSliceGroupMap to MbToSliceGroupMap (JM
/// `FmoGenerateMbToSliceGroupMap`).
fn expand_mb_map(
    map: &[u8],
    width: usize,
    mb_height: usize,
    frame_mbs_only: bool,
    mb_aff: bool,
    field_pic: bool,
) -> Vec<u8> {
    let pic_size = if field_pic {
        width * (mb_height / 2)
    } else {
        width * mb_height
    };
    let mut mb_map = vec![0u8; pic_size];
    if frame_mbs_only || field_pic {
        mb_map.copy_from_slice(&map[..pic_size]);
    } else if mb_aff {
        for (i, v) in mb_map.iter_mut().enumerate() {
            *v = map[i / 2];
        }
    } else {
        for (i, v) in mb_map.iter_mut().enumerate() {
            *v = map[(i / (2 * width)) * width + (i % width)];
        }
    }
    mb_map
}

/// Next macroblock address in the same slice group (H.264 8.2.2
/// `NextMbAddress`), or the map length when the group is exhausted.
pub fn next_mb_in_slice_group(map: &[u8], mb_addr: u32) -> u32 {
    let group = map[mb_addr as usize];
    let mut addr = mb_addr as usize + 1;
    while addr < map.len() && map[addr] != group {
        addr += 1;
    }
    addr as u32
}

/// Generate MapUnitToSliceGroupMap (JM `FmoGenerateMapUnitToSliceGroupMap`).
fn generate_map_unit_map(
    fmo: &FmoParams,
    num_groups: usize,
    width: usize,
    height: usize,
    slice_group_change_cycle: u32,
) -> Vec<u8> {
    let map_units = width * height;
    let mut map = vec![0u8; map_units];
    match fmo.slice_group_map_type {
        0 => map_type0(fmo, num_groups, map_units, &mut map),
        1 => map_type1(num_groups, width, &mut map),
        2 => map_type2(fmo, num_groups, width, &mut map),
        3 => map_type3(
            fmo,
            width,
            height,
            map_units,
            slice_group_change_cycle,
            &mut map,
        ),
        4 => map_type45_raster(fmo, map_units, slice_group_change_cycle, &mut map),
        5 => map_type45_wipe(
            fmo,
            width,
            height,
            map_units,
            slice_group_change_cycle,
            &mut map,
        ),
        6 => {
            for (i, v) in map.iter_mut().enumerate() {
                *v = fmo.slice_group_id.get(i).copied().unwrap_or(0) as u8;
            }
        }
        _ => {}
    }
    map
}

/// Map type 0: interleaved runs of `run_length_minus1[iGroup] + 1` map units.
fn map_type0(fmo: &FmoParams, num_groups: usize, map_units: usize, map: &mut [u8]) {
    let mut i = 0usize;
    while i < map_units {
        for group in 0..num_groups {
            if i >= map_units {
                break;
            }
            let run = fmo.run_length_minus1[group] as usize + 1;
            let end = (i + run).min(map_units);
            for slot in &mut map[i..end] {
                *slot = group as u8;
            }
            i = end;
        }
    }
}

/// Map type 1: dispersed slice groups.
fn map_type1(num_groups: usize, width: usize, map: &mut [u8]) {
    for (i, slot) in map.iter_mut().enumerate() {
        *slot = (((i % width) + ((i / width) * num_groups) / 2) % num_groups) as u8;
    }
}

/// Map type 2: foreground rectangles with a left-over background group.
fn map_type2(fmo: &FmoParams, num_groups: usize, width: usize, map: &mut [u8]) {
    map.fill((num_groups - 1) as u8);
    for group in (0..num_groups - 1).rev() {
        let top_left = fmo.top_left[group] as usize;
        let bottom_right = fmo.bottom_right[group] as usize;
        for y in top_left / width..=bottom_right / width {
            for x in top_left % width..=bottom_right % width {
                map[y * width + x] = group as u8;
            }
        }
    }
}

/// Map type 3: box-out, a clockwise/counter-clockwise spiral from the centre.
fn map_type3(
    fmo: &FmoParams,
    width: usize,
    height: usize,
    map_units: usize,
    slice_group_change_cycle: u32,
    map: &mut [u8],
) {
    let dir = fmo.slice_group_change_direction_flag as i32;
    let rate = fmo.slice_group_change_rate_minus1 as usize + 1;
    let units_in_group0 = (rate * slice_group_change_cycle as usize).min(map_units);

    map.fill(2);
    let mut x = (width as i32 - dir) / 2;
    let mut y = (height as i32 - dir) / 2;
    let (mut left, mut top, mut right, mut bottom) = (x, y, x, y);
    let mut x_dir = dir - 1;
    let mut y_dir = dir;
    let mut k = 0usize;
    while k < map_units {
        let idx = y as usize * width + x as usize;
        if map[idx] == 2 {
            map[idx] = u8::from(k >= units_in_group0);
            k += 1;
        }
        if x_dir == -1 && x == left {
            left = (left - 1).max(0);
            x = left;
            x_dir = 0;
            y_dir = 2 * dir - 1;
        } else if x_dir == 1 && x == right {
            right = (right + 1).min(width as i32 - 1);
            x = right;
            x_dir = 0;
            y_dir = 1 - 2 * dir;
        } else if y_dir == -1 && y == top {
            top = (top - 1).max(0);
            y = top;
            x_dir = 1 - 2 * dir;
            y_dir = 0;
        } else if y_dir == 1 && y == bottom {
            bottom = (bottom + 1).min(height as i32 - 1);
            y = bottom;
            x_dir = 2 * dir - 1;
            y_dir = 0;
        } else {
            x += x_dir;
            y += y_dir;
        }
    }
}

/// Map type 4: raster scan with a changeable number of leading map units.
fn map_type45_raster(
    fmo: &FmoParams,
    map_units: usize,
    slice_group_change_cycle: u32,
    map: &mut [u8],
) {
    let (upper_left, lower_right) = upper_left_split(fmo, map_units, slice_group_change_cycle);
    for (i, slot) in map.iter_mut().enumerate() {
        *slot = if i < upper_left {
            lower_right
        } else {
            1 - lower_right
        };
    }
}

/// Map type 5: wipe, column by column.
fn map_type45_wipe(
    fmo: &FmoParams,
    width: usize,
    height: usize,
    map_units: usize,
    slice_group_change_cycle: u32,
    map: &mut [u8],
) {
    let (upper_left, lower_right) = upper_left_split(fmo, map_units, slice_group_change_cycle);
    let mut k = 0usize;
    for x in 0..width {
        for y in 0..height {
            map[y * width + x] = if k < upper_left {
                lower_right
            } else {
                1 - lower_right
            };
            k += 1;
        }
    }
}

/// Shared split for map types 4 and 5 (JM).
///
/// Returns (size of the upper-left group, id of the lower-right group).
fn upper_left_split(
    fmo: &FmoParams,
    map_units: usize,
    slice_group_change_cycle: u32,
) -> (usize, u8) {
    let dir = fmo.slice_group_change_direction_flag;
    let rate = fmo.slice_group_change_rate_minus1 as usize + 1;
    let units_in_group0 = (rate * slice_group_change_cycle as usize).min(map_units);
    let upper_left = if dir {
        map_units - units_in_group0
    } else {
        units_in_group0
    };
    (upper_left, u8::from(!dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(
        fmo: &FmoParams,
        num_groups: usize,
        width: usize,
        height: usize,
        cycle: u32,
    ) -> Vec<u8> {
        generate_map_unit_map(fmo, num_groups, width, height, cycle)
    }

    #[test]
    fn type0_interleaved_runs() {
        // Two groups, runs of 2 units each, over 4x2 units.
        let mut fmo = FmoParams::default();
        fmo.run_length_minus1[0] = 1;
        fmo.run_length_minus1[1] = 1;
        assert_eq!(build(&fmo, 2, 4, 2, 0), vec![0, 0, 1, 1, 0, 0, 1, 1]);
    }

    #[test]
    fn type0_run_past_end() {
        // A run longer than the picture fills to the end.
        let mut fmo = FmoParams::default();
        fmo.run_length_minus1[0] = 9;
        assert_eq!(build(&fmo, 2, 4, 2, 0), vec![0; 8]);
    }

    #[test]
    fn type1_dispersed() {
        let fmo = FmoParams {
            slice_group_map_type: 1,
            ..Default::default()
        };
        assert_eq!(build(&fmo, 2, 4, 2, 0), vec![0, 1, 0, 1, 1, 0, 1, 0]);
    }

    #[test]
    fn type2_foreground_rects() {
        let mut fmo = FmoParams {
            slice_group_map_type: 2,
            ..Default::default()
        };
        fmo.top_left[0] = 0;
        fmo.bottom_right[0] = 5; // rows 0-1, x 0-1
        fmo.top_left[1] = 10;
        fmo.bottom_right[1] = 15; // rows 2-3, x 2-3
        assert_eq!(
            build(&fmo, 3, 4, 4, 0),
            vec![0, 0, 2, 2, 0, 0, 2, 2, 2, 2, 1, 1, 2, 2, 1, 1]
        );
    }

    #[test]
    fn type4_raster_split() {
        let mut fmo = FmoParams {
            slice_group_map_type: 4,
            slice_group_change_rate_minus1: 3, // rate 4
            ..Default::default()
        };
        assert_eq!(build(&fmo, 2, 4, 2, 1), vec![1, 1, 1, 1, 0, 0, 0, 0]);
        fmo.slice_group_change_direction_flag = true;
        assert_eq!(build(&fmo, 2, 4, 2, 1), vec![0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn type5_wipe_column_major() {
        let fmo = FmoParams {
            slice_group_map_type: 5,
            slice_group_change_rate_minus1: 3, // rate 4
            ..Default::default()
        };
        // Column-major visit order: (0,0),(0,1),(1,0),(1,1),... first 4 are
        // group 1 for dir=0.
        assert_eq!(build(&fmo, 2, 4, 2, 1), vec![1, 1, 0, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn type3_box_out_properties() {
        let mut fmo = FmoParams {
            slice_group_map_type: 3,
            slice_group_change_rate_minus1: 2, // rate 3
            ..Default::default()
        };
        for cycle in 0..4 {
            let map = build(&fmo, 2, 5, 4, cycle);
            assert_eq!(map.len(), 20);
            assert!(map.iter().all(|&v| v <= 1));
            // Exactly min(rate * cycle, units) map units belong to group 0.
            let group0 = (3 * cycle as usize).min(20);
            assert_eq!(map.iter().filter(|&&v| v == 0).count(), group0);
        }
        fmo.slice_group_change_direction_flag = true;
        let map = build(&fmo, 2, 5, 4, 2);
        assert_eq!(map.iter().filter(|&&v| v == 0).count(), 6);
    }

    #[test]
    fn type6_explicit() {
        let fmo = FmoParams {
            slice_group_map_type: 6,
            slice_group_id: vec![1, 0, 1, 0, 0, 1, 0, 1],
            ..Default::default()
        };
        assert_eq!(build(&fmo, 2, 4, 2, 0), vec![1, 0, 1, 0, 0, 1, 0, 1]);
    }

    #[test]
    fn next_mb_skips_other_groups() {
        let map = [0u8, 0, 1, 1, 0, 0];
        assert_eq!(next_mb_in_slice_group(&map, 0), 1);
        assert_eq!(next_mb_in_slice_group(&map, 1), 4);
        assert_eq!(next_mb_in_slice_group(&map, 2), 3);
        assert_eq!(next_mb_in_slice_group(&map, 3), 6);
        assert_eq!(next_mb_in_slice_group(&map, 5), 6);
    }

    #[test]
    fn slice_group_id_bits_counts_groups() {
        assert_eq!(slice_group_id_bits(1), 1);
        assert_eq!(slice_group_id_bits(2), 2);
        assert_eq!(slice_group_id_bits(3), 2);
        assert_eq!(slice_group_id_bits(4), 3);
        assert_eq!(slice_group_id_bits(7), 3);
    }

    #[test]
    fn mb_map_expands_mbaff_pairs() {
        // 4x4 frame MBs, 2 map unit rows: each pair row shares a group.
        let map = [0u8, 0, 1, 1, 1, 1, 0, 0];
        let mb_map = expand_mb_map(&map, 4, 4, false, true, false);
        assert_eq!(mb_map, vec![0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn mb_map_expands_field_pairs() {
        // 4x4 frame MBs, non-MBAFF field-capable frame: frame rows 2r and
        // 2r+1 come from map unit row r.
        let map = [0u8, 0, 1, 1, 1, 1, 0, 0];
        let mb_map = expand_mb_map(&map, 4, 4, false, false, false);
        assert_eq!(mb_map, vec![0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0]);
    }
}
