//! Flexible Macroblock Ordering (FMO) slice-group map derivation.
//!
//! H.264 supports dividing a picture into up to eight slice groups with
//! interleaved, dispersed, rectangular, wipe, box-out or explicit maps.
//! The map decides both which macroblocks a slice covers and the order in
//! which they are decoded.
//!
//! Ported from the JM reference decoder `ldecod/src/fmo.c`
//! (`FmoGenerateMapUnitToSliceGroupMap`, `FmoGenerateMbToSliceGroupMap`,
//! `FmoGetNextMBNr`) which follows H.264 8.2.2.

use crate::pps::Pps;
use crate::sps::Sps;

/// Maximum number of slice groups (H.264 7.4.2.1.1: 1..=8).
pub const MAX_SLICE_GROUPS: usize = 8;

/// Derive the macroblock to slice group map (H.264 8.2.2) for one slice.
///
/// `slice_group_change_cycle` only matters for map types 3, 4 and 5.
/// Only frame pictures are supported; interlaced FMO stays rejected.
pub fn mb_to_slice_group_map(sps: &Sps, pps: &Pps, slice_group_change_cycle: u32) -> Vec<u8> {
    debug_assert!(sps.frame_mbs_only_flag);
    let pic_width = sps.mb_width as usize;
    let pic_height = sps.mb_height as usize;
    let pic_size = pic_width * pic_height;

    let map_units =
        generate_map_unit_to_slice_group_map(pps, pic_width, pic_height, slice_group_change_cycle);

    // Frame picture: MbToSliceGroupMap is a copy of MapUnitToSliceGroupMap.
    // (JM FmoGenerateMbToSliceGroupMap, first branch.)
    map_units[..pic_size].to_vec()
}

/// Returns the next macroblock address in the same slice group as `curr`,
/// or `None` when the group has no further MB at a higher address.
///
/// Mirrors JM `FmoGetNextMBNr`: the search never wraps around, so a slice
/// starting mid-group runs to the end of its group.
pub fn next_mb_in_slice_group(map: &[u8], curr: u32) -> Option<u32> {
    let group = map[curr as usize];
    let mut next = curr as usize + 1;
    while next < map.len() {
        if map[next] == group {
            return Some(next as u32);
        }
        next += 1;
    }
    None
}

/// H.264 8.2.2.1/8.2.2.2: MapUnitToSliceGroupMap generation.
fn generate_map_unit_to_slice_group_map(
    pps: &Pps,
    pic_width: usize,
    pic_height: usize,
    slice_group_change_cycle: u32,
) -> Vec<u8> {
    let pic_size = pic_width * pic_height;
    let mut map = vec![0u8; pic_size];
    let num_groups = pps.num_slice_groups as usize;
    if num_groups == 1 {
        return map;
    }

    match pps.slice_group_map_type {
        0 => {
            // Interleaved: cycle through the groups, each for run_length MBs.
            let mut i = 0;
            while i < pic_size {
                for group in 0..num_groups {
                    let run = pps.run_length_minus1[group] as usize + 1;
                    for j in 0..run {
                        if i + j < pic_size {
                            map[i + j] = group as u8;
                        }
                    }
                    i += run;
                    if i >= pic_size {
                        break;
                    }
                }
            }
        }
        1 => {
            // Dispersed.
            for (i, m) in map.iter_mut().enumerate() {
                *m =
                    ((i % pic_width) + ((i / pic_width) * num_groups) / 2) as u8 % num_groups as u8;
            }
        }
        2 => {
            // Foreground with left-over: paint rectangles back to front.
            for m in map.iter_mut() {
                *m = (num_groups - 1) as u8;
            }
            for group in (0..num_groups - 1).rev() {
                let y_top_left = pps.top_left[group] as usize / pic_width;
                let x_top_left = pps.top_left[group] as usize % pic_width;
                let y_bottom_right = pps.bottom_right[group] as usize / pic_width;
                let x_bottom_right = pps.bottom_right[group] as usize % pic_width;
                for y in y_top_left..=y_bottom_right {
                    for x in x_top_left..=x_bottom_right {
                        map[y * pic_width + x] = group as u8;
                    }
                }
            }
        }
        3 => {
            // Box-out: spiral walk from the centre.
            let map_units_in_group0 =
                ((pps.slice_group_change_rate * slice_group_change_cycle) as usize).min(pic_size);
            map.fill(2);
            let mut x = (pic_width as i32 - pps.slice_group_change_direction_flag as i32) / 2;
            let mut y = (pic_height as i32 - pps.slice_group_change_direction_flag as i32) / 2;
            let mut left_bound = x;
            let mut top_bound = y;
            let mut right_bound = x;
            let mut bottom_bound = y;
            let mut x_dir = pps.slice_group_change_direction_flag as i32 - 1;
            let mut y_dir = pps.slice_group_change_direction_flag as i32;
            let mut k = 0usize;
            while k < pic_size {
                let idx = y as usize * pic_width + x as usize;
                let vacant = map[idx] == 2;
                if vacant {
                    map[idx] = u8::from(k >= map_units_in_group0);
                }
                if x_dir == -1 && x == left_bound {
                    left_bound = (left_bound - 1).max(0);
                    x = left_bound;
                    x_dir = 0;
                    y_dir = 2 * pps.slice_group_change_direction_flag as i32 - 1;
                } else if x_dir == 1 && x == right_bound {
                    right_bound = (right_bound + 1).min(pic_width as i32 - 1);
                    x = right_bound;
                    x_dir = 0;
                    y_dir = 1 - 2 * pps.slice_group_change_direction_flag as i32;
                } else if y_dir == -1 && y == top_bound {
                    top_bound = (top_bound - 1).max(0);
                    y = top_bound;
                    x_dir = 1 - 2 * pps.slice_group_change_direction_flag as i32;
                    y_dir = 0;
                } else if y_dir == 1 && y == bottom_bound {
                    bottom_bound = (bottom_bound + 1).min(pic_height as i32 - 1);
                    y = bottom_bound;
                    x_dir = 2 * pps.slice_group_change_direction_flag as i32 - 1;
                    y_dir = 0;
                } else {
                    x += x_dir;
                    y += y_dir;
                }
                k += usize::from(vacant);
            }
        }
        4 => {
            // Raster scan: upper-left region vs the rest.
            let map_units_in_group0 =
                ((pps.slice_group_change_rate * slice_group_change_cycle) as usize).min(pic_size);
            let size_upper_left = if pps.slice_group_change_direction_flag {
                pic_size - map_units_in_group0
            } else {
                map_units_in_group0
            };
            for (i, m) in map.iter_mut().enumerate() {
                *m = if i < size_upper_left {
                    pps.slice_group_change_direction_flag as u8
                } else {
                    1 - pps.slice_group_change_direction_flag as u8
                };
            }
        }
        5 => {
            // Wipe: column-first version of type 4.
            let map_units_in_group0 =
                ((pps.slice_group_change_rate * slice_group_change_cycle) as usize).min(pic_size);
            let size_upper_left = if pps.slice_group_change_direction_flag {
                pic_size - map_units_in_group0
            } else {
                map_units_in_group0
            };
            let mut k = 0usize;
            for x in 0..pic_width {
                for y in 0..pic_height {
                    map[y * pic_width + x] = if k < size_upper_left {
                        pps.slice_group_change_direction_flag as u8
                    } else {
                        1 - pps.slice_group_change_direction_flag as u8
                    };
                    k += 1;
                }
            }
        }
        6 => {
            // Explicit map from the PPS.
            for (i, m) in map.iter_mut().enumerate() {
                *m = pps.slice_group_id.get(i).copied().unwrap_or(0);
            }
        }
        _ => {}
    }

    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pps_with(groups: u32, map_type: u32) -> Pps {
        let mut pps = crate::pps::test_pps();
        pps.num_slice_groups = groups;
        pps.slice_group_map_type = map_type;
        pps
    }

    fn sps_11x9() -> Sps {
        Sps {
            mb_width: 11,
            mb_height: 9,
            frame_mbs_only_flag: true,
            ..Sps::default()
        }
    }

    #[test]
    fn type0_interleaved_run_lengths() {
        // FM2_SVA_C: 3 groups, runs 25/21/11 over 99 MBs.
        let mut pps = pps_with(3, 0);
        pps.run_length_minus1 = [24, 20, 10, 0, 0, 0, 0, 0];
        let map = mb_to_slice_group_map(&sps_11x9(), &pps, 0);
        assert_eq!(map.len(), 99);
        assert_eq!(map[0], 0);
        assert_eq!(map[24], 0);
        assert_eq!(map[25], 1);
        assert_eq!(map[45], 1);
        assert_eq!(map[46], 2);
        assert_eq!(map[56], 2);
        assert_eq!(map[57], 0);
        assert_eq!(map[81], 0);
        assert_eq!(map[82], 1);
        assert_eq!(map[98], 1);
    }

    #[test]
    fn next_mb_follows_group_until_end() {
        let map = [0u8, 1, 0, 1, 0];
        assert_eq!(next_mb_in_slice_group(&map, 0), Some(2));
        assert_eq!(next_mb_in_slice_group(&map, 2), Some(4));
        assert_eq!(next_mb_in_slice_group(&map, 4), None);
        assert_eq!(next_mb_in_slice_group(&map, 1), Some(3));
        assert_eq!(next_mb_in_slice_group(&map, 3), None);
    }

    #[test]
    fn type2_rectangles_paint_in_reverse() {
        // 2 groups, group 0 covers the top-left 2x2, group 1 the rest.
        let mut pps = pps_with(2, 2);
        pps.top_left = [0, 0, 0, 0, 0, 0, 0, 0];
        pps.bottom_right = [1 + 11, 98, 0, 0, 0, 0, 0, 0];
        // group 0: MB 0..=12 (top-left rect); group 1: everything else first.
        let map = mb_to_slice_group_map(&sps_11x9(), &pps, 0);
        assert_eq!(map[0], 0);
        assert_eq!(map[12], 0);
        assert_eq!(map[13], 1);
        assert_eq!(map[98], 1);
    }

    #[test]
    fn type4_split_size_tracks_cycle() {
        let mut pps = pps_with(2, 4);
        pps.slice_group_change_rate = 9;
        pps.slice_group_change_direction_flag = false;
        let map0 = mb_to_slice_group_map(&sps_11x9(), &pps, 0);
        assert!(map0.iter().all(|&m| m == 1)); // cycle 0 -> zero MBs in group 0
        let map2 = mb_to_slice_group_map(&sps_11x9(), &pps, 2);
        assert_eq!(map2[..18].iter().filter(|&&m| m == 0).count(), 18);
        assert_eq!(map2[18], 1);
    }
}
