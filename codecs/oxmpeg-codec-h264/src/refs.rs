// H.264/AVC reference picture list construction and marking.
//
// For Baseline profile (no B-frames), only list 0 is used.
// Reference pictures are managed through sliding window or adaptive (MMCO)
// marking.
//
// Reference: ITU-T H.264 Sections 8.2.4 (list construction) and
// 8.2.5 (reference picture marking), FFmpeg libavcodec/h264_refs.c

use tracing::{debug, trace};

use crate::dpb::{Dpb, RefStatus};
use crate::slice::{MmcoOp, RefPicListModification, SliceHeader};

// ---------------------------------------------------------------------------
// Reference list construction
// ---------------------------------------------------------------------------

/// A single reference-list entry.
///
/// A complementary field pair appears twice in a field-mode ref list, so the
/// field parity must travel with the list index rather than being derivable
/// from the DPB slot alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefListEntry {
    pub dpb_idx: usize,
    /// 1 = top field, 2 = bottom field, 3 = full frame.
    pub parity: u8,
    /// `PicNum`/`LongTermPicNum` used for sorting and list modification.
    pub pic_num: i64,
}

impl RefListEntry {
    /// NULL sentinel used while a list is being reordered.
    pub const NULL: Self = Self {
        dpb_idx: usize::MAX,
        parity: 3,
        pic_num: 0,
    };

    #[inline]
    pub fn is_null(&self) -> bool {
        self.dpb_idx == usize::MAX
    }
}

/// Wrap a pic_num to the range (-MaxPicNum, CurrPicNum].
#[inline]
fn wrap_pic_num(pic_num: i64, curr_pic_num: i64, max_pic_num: i64) -> i64 {
    if pic_num > curr_pic_num {
        pic_num - max_pic_num
    } else {
        pic_num
    }
}

/// Split a (possibly field-doubled) PicNum into frame number and target
/// field structure, mirroring FFmpeg `pic_num_extract` (h264_refs.c:255).
///
/// For field pictures an odd PicNum names the field with the current
/// picture's parity and an even one names the opposite field.
fn pic_num_extract(pic_num: i64, structure: u8) -> (u32, u8) {
    if structure == 3 {
        (pic_num as u32, 3)
    } else {
        let target = if pic_num & 1 != 0 {
            structure
        } else {
            structure ^ 3
        };
        ((pic_num >> 1) as u32, target)
    }
}

/// Expand the DPB's short-term references into field entries.
///
/// Frame pictures (structure 3) only accept full-frame refs (`ref_mask == 3`).
/// Field pictures accept each reference field separately, emitting a current-
/// parity entry (odd `pic_num`) and/or an opposite-parity entry (even
/// `pic_num`), matching FFmpeg `build_def_list` / `split_field_copy`.
fn expand_short_term(
    dpb: &Dpb,
    structure: u8,
    curr_pic_num: i64,
    max_pic_num: i64,
) -> Vec<RefListEntry> {
    if structure == 3 {
        let mut out = Vec::new();
        for (idx, e) in dpb.entries.iter().enumerate() {
            let Some(e) = e else { continue };
            if e.status != RefStatus::ShortTerm {
                continue;
            }
            if e.ref_mask & 3 == 3 {
                out.push(RefListEntry {
                    dpb_idx: idx,
                    parity: 3,
                    pic_num: wrap_pic_num(e.frame_num as i64, curr_pic_num, max_pic_num),
                });
            }
        }
        return out;
    }

    // Field picture: reproduce FFmpeg build_def_list() (h264_refs.c:77). It
    // walks the short-term list most-recent-first and alternates one
    // current-parity match with one opposite-parity match:
    //   cur[0], opp[0], cur[1], opp[1], ...
    // The order defines what each ref_idx in the bitstream names, so the
    // expanded fields must NOT be sorted by PicNum afterwards.
    let mut pictures: Vec<(i64, usize)> = dpb
        .entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            let e = e.as_ref()?;
            if e.status != RefStatus::ShortTerm {
                return None;
            }
            Some((
                wrap_pic_num(2 * e.frame_num as i64, curr_pic_num, max_pic_num),
                idx,
            ))
        })
        .collect();
    // Most recent first, matching FFmpeg's short_ref order.
    pictures.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut cur = Vec::new();
    let mut opp = Vec::new();
    for (base, idx) in pictures {
        let Some(e) = dpb.get(idx) else { continue };
        if e.ref_mask & structure != 0 {
            cur.push(RefListEntry {
                dpb_idx: idx,
                parity: structure,
                pic_num: base + 1,
            });
        }
        if e.ref_mask & (structure ^ 3) != 0 {
            opp.push(RefListEntry {
                dpb_idx: idx,
                parity: structure ^ 3,
                pic_num: base,
            });
        }
    }
    let mut out = Vec::with_capacity(cur.len() + opp.len());
    for i in 0..cur.len().max(opp.len()) {
        if let Some(e) = cur.get(i) {
            out.push(*e);
        }
        if let Some(e) = opp.get(i) {
            out.push(*e);
        }
    }
    out
}

/// B-slice field reference lists, matching FFmpeg `h264_initialise_ref_list()`.
///
/// FFmpeg sorts the short-term *pictures* by POC (`add_sorted`), then lets
/// `build_def_list()` alternate a current-parity field copy with an
/// opposite-parity one per picture. Field POCs must not be sorted directly:
/// a complementary pair is one picture there, keyed by its frame POC.
fn expand_short_term_b_field(
    dpb: &Dpb,
    current_poc: i32,
    structure: u8,
    _max_pic_num: i64,
) -> (Vec<RefListEntry>, Vec<RefListEntry>) {
    let mut pics: Vec<(i32, i64, usize)> = dpb
        .entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            let e = e.as_ref()?;
            if e.status != RefStatus::ShortTerm {
                return None;
            }
            Some((e.poc, 2 * e.frame_num as i64, idx))
        })
        .collect();
    // FFmpeg short_ref order: most recent first. Stable POC sorts below keep
    // this order among equal POCs.
    pics.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));

    let mut before: Vec<(i32, i64, usize)> = pics
        .iter()
        .filter(|p| p.0 <= current_poc)
        .copied()
        .collect();
    before.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut after: Vec<(i32, i64, usize)> =
        pics.iter().filter(|p| p.0 > current_poc).copied().collect();
    after.sort_by_key(|a| a.0);

    let interleave = |order: &[(i32, i64, usize)]| -> Vec<RefListEntry> {
        let mut cur = Vec::new();
        let mut opp = Vec::new();
        for &(_, base, idx) in order {
            let Some(e) = dpb.get(idx) else { continue };
            if e.ref_mask & structure != 0 {
                cur.push(RefListEntry {
                    dpb_idx: idx,
                    parity: structure,
                    pic_num: base + 1,
                });
            }
            if e.ref_mask & (structure ^ 3) != 0 {
                opp.push(RefListEntry {
                    dpb_idx: idx,
                    parity: structure ^ 3,
                    pic_num: base,
                });
            }
        }
        let mut out = Vec::with_capacity(cur.len() + opp.len());
        for i in 0..cur.len().max(opp.len()) {
            if let Some(e) = cur.get(i) {
                out.push(*e);
            }
            if let Some(e) = opp.get(i) {
                out.push(*e);
            }
        }
        out
    };

    let list0_order: Vec<(i32, i64, usize)> = before.iter().chain(after.iter()).copied().collect();
    let list1_order: Vec<(i32, i64, usize)> = after.iter().chain(before.iter()).copied().collect();
    let l0 = interleave(&list0_order);
    let l1 = interleave(&list1_order);
    trace!(current_poc, structure, ?pics, ?before, ?after, l0 = ?l0.iter().map(|e| (e.dpb_idx, e.parity, e.pic_num)).collect::<Vec<_>>(), l1 = ?l1.iter().map(|e| (e.dpb_idx, e.parity, e.pic_num)).collect::<Vec<_>>(), "B field list built");
    (l0, l1)
}

/// Expand the DPB's long-term references into field entries.
fn expand_long_term(dpb: &Dpb, structure: u8) -> Vec<RefListEntry> {
    let mut out = Vec::new();
    let opposite = structure ^ 3;
    let mut entries: Vec<(u32, usize)> = dpb
        .entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            let e = e.as_ref()?;
            if e.status != RefStatus::LongTerm {
                return None;
            }
            Some((e.long_term_frame_idx, idx))
        })
        .collect();
    entries.sort_by_key(|&(lt, idx)| (lt, idx));
    if structure == 3 {
        for (_, idx) in entries {
            let Some(e) = dpb.get(idx) else { continue };
            if e.ref_mask & 3 == 3 {
                out.push(RefListEntry {
                    dpb_idx: idx,
                    parity: 3,
                    pic_num: e.long_term_frame_idx as i64,
                });
            }
        }
        return out;
    }
    // Field picture: same build_def_list() alternation as the short-term
    // list, over the long-term index order (FFmpeg h->long_ref[0..16]).
    let mut cur = Vec::new();
    let mut opp = Vec::new();
    for (lt, idx) in entries {
        let Some(e) = dpb.get(idx) else { continue };
        if e.ref_mask & structure != 0 {
            cur.push(RefListEntry {
                dpb_idx: idx,
                parity: structure,
                pic_num: 2 * lt as i64 + 1,
            });
        }
        if e.ref_mask & opposite != 0 {
            opp.push(RefListEntry {
                dpb_idx: idx,
                parity: opposite,
                pic_num: 2 * lt as i64,
            });
        }
    }
    for i in 0..cur.len().max(opp.len()) {
        if let Some(e) = cur.get(i) {
            out.push(*e);
        }
        if let Some(e) = opp.get(i) {
            out.push(*e);
        }
    }
    out
}

/// Effective POC of a reference entry (field POC for field refs).
fn entry_poc(dpb: &Dpb, entry: &RefListEntry) -> i32 {
    dpb.get(entry.dpb_idx).map_or(i32::MAX, |e| {
        if entry.parity == 3 {
            e.poc
        } else {
            e.field_poc[(entry.parity - 1) as usize]
        }
    })
}

/// Build reference list 0 for a P-slice.
///
/// Short-term references are sorted by `pic_num` descending (most recent
/// first), then long-term references by `long_term_pic_num` ascending.
/// For field pictures (`structure` 1 or 2) each reference field is a separate
/// entry and `pic_num` is doubled per H.264 8.2.4.1 / FFmpeg `h264_refs.c`.
///
/// Returns a Vec of DPB indices plus field parity.
pub fn build_ref_list_p(
    dpb: &Dpb,
    slice_hdr: &SliceHeader,
    current_frame_num: u32,
    max_frame_num: u32,
    structure: u8,
) -> Vec<RefListEntry> {
    let curr_pic_num = if structure == 3 {
        current_frame_num as i64
    } else {
        2 * current_frame_num as i64 + 1
    };
    let max_pic_num = if structure == 3 {
        max_frame_num as i64
    } else {
        2 * max_frame_num as i64
    };

    let mut short_term = expand_short_term(dpb, structure, curr_pic_num, max_pic_num);
    let mut long_term = expand_long_term(dpb, structure);
    // Field lists keep the build_def_list() alternation order from the
    // expanders; only frame lists are ordered by PicNum.
    if structure == 3 {
        short_term.sort_by_key(|e| std::cmp::Reverse(e.pic_num));
        long_term.sort_by_key(|e| e.pic_num);
    }

    let mut list: Vec<RefListEntry> = short_term.into_iter().chain(long_term).collect();
    trace!(
        structure,
        cur_fn = current_frame_num,
        kind = "P",
        list_idx = 0,
        stage = "initial",
        entries = %fmt_ref_list(dpb, &list),
        "H264 ref list"
    );

    // Pad BEFORE modification (matching FFmpeg h264_refs.c:181-182).
    let max_refs = slice_hdr.num_ref_idx_l0_active as usize;
    let available_len = list.len();
    if list.len() < max_refs {
        list.resize(max_refs, RefListEntry::NULL);
    }

    if !slice_hdr.ref_pic_list_modification_l0.is_empty() {
        apply_ref_pic_list_modification(
            &mut list,
            &slice_hdr.ref_pic_list_modification_l0,
            dpb,
            curr_pic_num,
            max_refs,
            max_pic_num,
            structure,
        );
    }

    list.truncate(max_refs);
    replace_null_entries(&mut list, available_len);
    trace!(
        structure,
        cur_fn = current_frame_num,
        list_idx = 0,
        entries = %fmt_ref_list(dpb, &list),
        "H264 ref list"
    );
    list
}

/// Build reference lists L0 and L1 for a B-slice.
///
/// `current_poc` is the field POC for field pictures (see
/// `H264Picture.field_poc[picture_structure == BOTTOM]` in FFmpeg).
pub fn build_ref_list_b(
    dpb: &Dpb,
    slice_hdr: &SliceHeader,
    current_poc: i32,
    max_frame_num: u32,
    structure: u8,
) -> (Vec<RefListEntry>, Vec<RefListEntry>) {
    let curr_pic_num = if structure == 3 {
        u32::MAX as i64
    } else {
        2 * u32::MAX as i64 + 1
    };
    let max_pic_num = if structure == 3 {
        max_frame_num as i64
    } else {
        2 * max_frame_num as i64
    };

    let mut long_term = expand_long_term(dpb, structure);
    if structure == 3 {
        long_term.sort_by_key(|e| e.pic_num);
    }

    let (short0, short1) = if structure == 3 {
        let mut entries = expand_short_term(dpb, structure, curr_pic_num, max_pic_num);
        // B-slices order by POC, not pic_num. Sorting by pic_num inside expand
        // is harmless here because we re-sort below.
        let mut st_before: Vec<RefListEntry> = Vec::new();
        let mut st_after: Vec<RefListEntry> = Vec::new();
        for e in entries.drain(..) {
            let poc = entry_poc(dpb, &e);
            if poc <= current_poc {
                st_before.push(e);
            } else {
                st_after.push(e);
            }
        }
        st_before.sort_by_key(|e| std::cmp::Reverse(entry_poc(dpb, e)));
        st_after.sort_by_key(|e| entry_poc(dpb, e));
        let l0: Vec<RefListEntry> = st_before
            .iter()
            .copied()
            .chain(st_after.iter().copied())
            .collect();
        let l1: Vec<RefListEntry> = st_after
            .iter()
            .copied()
            .chain(st_before.iter().copied())
            .collect();
        (l0, l1)
    } else {
        expand_short_term_b_field(dpb, current_poc, structure, max_pic_num)
    };

    let mut list0: Vec<RefListEntry> = short0
        .iter()
        .copied()
        .chain(long_term.iter().copied())
        .collect();
    let mut list1: Vec<RefListEntry> = short1
        .iter()
        .copied()
        .chain(long_term.iter().copied())
        .collect();

    // Avoid identical first entries in L0/L1.
    if list0.len() > 1 && list0 == list1 {
        list1.swap(0, 1);
    }

    trace!(
        structure,
        cur_fn = slice_hdr.frame_num,
        kind = "B",
        list_idx = 0,
        stage = "initial",
        entries = %fmt_ref_list(dpb, &list0),
        "H264 ref list"
    );
    trace!(
        structure,
        cur_fn = slice_hdr.frame_num,
        kind = "B",
        list_idx = 1,
        stage = "initial",
        entries = %fmt_ref_list(dpb, &list1),
        "H264 ref list"
    );

    let max_l0 = slice_hdr.num_ref_idx_l0_active as usize;
    let max_l1 = slice_hdr.num_ref_idx_l1_active as usize;
    let l0_avail = list0.len();
    let l1_avail = list1.len();
    if list0.len() < max_l0 {
        list0.resize(max_l0, RefListEntry::NULL);
    }
    if list1.len() < max_l1 {
        list1.resize(max_l1, RefListEntry::NULL);
    }

    let cur_l0_pic_num = if structure == 3 {
        slice_hdr.frame_num as i64
    } else {
        2 * slice_hdr.frame_num as i64 + 1
    };
    if !slice_hdr.ref_pic_list_modification_l0.is_empty() {
        apply_ref_pic_list_modification(
            &mut list0,
            &slice_hdr.ref_pic_list_modification_l0,
            dpb,
            cur_l0_pic_num,
            max_l0,
            max_pic_num,
            structure,
        );
    }
    if !slice_hdr.ref_pic_list_modification_l1.is_empty() {
        apply_ref_pic_list_modification(
            &mut list1,
            &slice_hdr.ref_pic_list_modification_l1,
            dpb,
            cur_l0_pic_num,
            max_l1,
            max_pic_num,
            structure,
        );
    }

    list0.truncate(max_l0);
    list1.truncate(max_l1);
    replace_null_entries(&mut list0, l0_avail);
    replace_null_entries(&mut list1, l1_avail);

    trace!(
        structure,
        cur_fn = slice_hdr.frame_num,
        list_idx = 0,
        entries = %fmt_ref_list(dpb, &list0),
        "H264 ref list"
    );
    trace!(
        structure,
        cur_fn = slice_hdr.frame_num,
        list_idx = 1,
        entries = %fmt_ref_list(dpb, &list1),
        "H264 ref list"
    );

    (list0, list1)
}

/// Replace NULL sentinel entries with the first valid reference.
fn replace_null_entries(list: &mut [RefListEntry], available_len: usize) {
    if available_len == 0 {
        return;
    }
    if let Some(default) = list.iter().find(|e| !e.is_null()).copied() {
        for e in list.iter_mut() {
            if e.is_null() {
                *e = default;
            }
        }
    }
}

/// Render a reference list for tracing, resolving entries against the DPB.
fn fmt_ref_list(dpb: &Dpb, list: &[RefListEntry]) -> String {
    let mut s = String::new();
    for (k, e) in list.iter().enumerate() {
        if e.is_null() {
            s.push_str(&format!("[{k}]NULL "));
            continue;
        }
        match dpb.get(e.dpb_idx) {
            Some(d) => {
                let st = match d.status {
                    RefStatus::ShortTerm => "ST".to_string(),
                    RefStatus::LongTerm => format!("LT{}", d.long_term_frame_idx),
                    RefStatus::Unused => "UN".to_string(),
                };
                s.push_str(&format!(
                    "[{k}]idx{} p{} id{} fn{} {} rm{} fp{},{} ",
                    e.dpb_idx,
                    e.parity,
                    e.pic_num,
                    d.frame_num,
                    st,
                    d.ref_mask,
                    d.field_poc[0],
                    d.field_poc[1]
                ));
            }
            None => s.push_str(&format!("[{k}]MISSING ")),
        }
    }
    s
}

/// Find a DPB reference matching a (possibly field-encoded) pic_num.
///
/// For field pictures, odd pic_nums denote the current parity and even
/// pic_nums the opposite field (FFmpeg `pic_num_extract`).
fn find_ref_entry(dpb: &Dpb, pic_num: i64, structure: u8, is_long: bool) -> Option<RefListEntry> {
    let (parity, decoded_num) = if structure == 3 {
        (3u8, pic_num)
    } else if pic_num & 1 != 0 {
        (structure, pic_num >> 1)
    } else {
        (structure ^ 3, pic_num >> 1)
    };

    for (idx, e) in dpb.entries.iter().enumerate() {
        let Some(e) = e else { continue };
        let expected_status = if is_long {
            RefStatus::LongTerm
        } else {
            RefStatus::ShortTerm
        };
        if e.status != expected_status {
            continue;
        }
        let num = if is_long {
            e.long_term_frame_idx as i64
        } else {
            e.frame_num as i64
        };
        let field_ok = if structure == 3 {
            e.ref_mask & 3 == 3
        } else {
            e.ref_mask & parity != 0
        };
        if num == decoded_num && field_ok {
            return Some(RefListEntry {
                dpb_idx: idx,
                parity,
                pic_num,
            });
        }
    }
    None
}

/// Apply ref_pic_list_modification() reordering commands to a reference list.
fn apply_ref_pic_list_modification(
    list: &mut [RefListEntry],
    mods: &[RefPicListModification],
    dpb: &Dpb,
    current_pic_num: i64,
    max_ref_count: usize,
    max_pic_num: i64,
    structure: u8,
) {
    let mask = max_pic_num - 1;
    let mut pred_pic_num = current_pic_num;
    trace!(
        ?mods,
        structure, current_pic_num, max_ref_count, "REFMOD start"
    );

    for (index, modification) in mods.iter().enumerate() {
        match modification.idc {
            0 | 1 => {
                let abs_diff = (modification.val + 1) as i64;
                pred_pic_num = if modification.idc == 0 {
                    pred_pic_num.wrapping_sub(abs_diff)
                } else {
                    pred_pic_num.wrapping_add(abs_diff)
                };
                pred_pic_num &= mask;
                if let Some(entry) = find_ref_entry(dpb, pred_pic_num, structure, false) {
                    reorder_list(list, entry, index, max_ref_count);
                }
                trace!(
                    index,
                    idc = modification.idc,
                    val = modification.val,
                    pred_pic_num,
                    "REFMOD step"
                );
            }
            2 => {
                if let Some(entry) = find_ref_entry(dpb, modification.val as i64, structure, true) {
                    reorder_list(list, entry, index, max_ref_count);
                }
            }
            _ => {}
        }
    }
}

/// Reorder a reference list by inserting `entry` at `target_pos`.
fn reorder_list(list: &mut [RefListEntry], entry: RefListEntry, target_pos: usize, max_len: usize) {
    let end = max_len.min(list.len());
    let found = list[target_pos..end]
        .iter()
        .position(|x| x.dpb_idx == entry.dpb_idx && x.parity == entry.parity)
        .map_or(end.saturating_sub(1), |p| p + target_pos);

    for i in (target_pos + 1..=found).rev() {
        list[i] = list[i - 1];
    }
    if target_pos < list.len() {
        list[target_pos] = entry;
    }
}

// ---------------------------------------------------------------------------
// Reference picture marking
// ---------------------------------------------------------------------------

/// Per-picture inputs to reference marking.
///
/// Bundled so `mark_reference` stays within clippy's argument limit.
pub struct MarkParams {
    /// IDR picture: clear the reference state instead of MMCO/sliding.
    pub is_idr: bool,
    /// FrameNum of the picture being marked.
    pub current_frame_num: u32,
    /// `1 << log2_max_frame_num`.
    pub max_frame_num: u32,
    /// SPS `max_num_ref_frames`.
    pub max_num_ref_frames: u32,
    /// DPB slot of the picture being marked.
    pub current_dpb_idx: Option<usize>,
    /// Second field of a PAFF pair: the pair is already referenced, so the
    /// sliding window is skipped (FFmpeg generate_sliding_window_mmcos).
    pub second_field: bool,
}

/// Apply reference picture marking.
///
/// For IDR: clear all references, mark current as short-term (or long-term
/// if `long_term_reference_flag` is set).
///
/// For non-IDR with adaptive marking: apply MMCO operations.
/// For non-IDR with sliding window: remove oldest short-term ref if DPB full.
///
/// Reference: FFmpeg `ff_h264_execute_ref_pic_marking`.
/// Returns `true` if MMCO-5 (Reset) was applied (caller must reset
/// `prev_frame_num_h264` to 0 and update POC state).
pub fn mark_reference(dpb: &mut Dpb, slice_hdr: &SliceHeader, params: MarkParams) -> bool {
    let MarkParams {
        is_idr,
        current_frame_num,
        max_frame_num,
        max_num_ref_frames,
        current_dpb_idx,
        second_field,
    } = params;
    let structure = if slice_hdr.field_pic_flag {
        if slice_hdr.bottom_field_flag { 2 } else { 1 }
    } else {
        3
    };
    trace!(
        is_idr,
        adaptive = slice_hdr.adaptive_ref_pic_marking,
        mmco = slice_hdr.mmco_ops.len(),
        current_frame_num,
        current_dpb_idx,
        structure,
        second_field,
        state = %fmt_dpb(dpb),
        "mark_reference"
    );
    if is_idr {
        // Clear all entries except the current one. The current entry
        // was just stored with RefStatus::Unused and needs to survive
        // the clear so it can be marked as a reference picture.
        for (i, entry) in dpb.entries.iter_mut().enumerate() {
            if Some(i) == current_dpb_idx {
                continue;
            }
            if let Some(e) = entry {
                if e.needs_output {
                    e.status = RefStatus::Unused;
                } else {
                    *entry = None;
                }
            }
        }
        if let Some(idx) = current_dpb_idx
            && let Some(entry) = dpb.get_mut(idx)
        {
            if slice_hdr.long_term_reference_flag {
                entry.status = RefStatus::LongTerm;
                entry.ref_mask = 3;
                entry.long_term_frame_idx = 0;
            } else {
                entry.status = RefStatus::ShortTerm;
                entry.ref_mask = 3;
            }
        }
        false
    } else if slice_hdr.adaptive_ref_pic_marking {
        let had_reset = slice_hdr
            .mmco_ops
            .iter()
            .any(|op| matches!(op, MmcoOp::Reset));
        apply_mmco(
            dpb,
            &slice_hdr.mmco_ops,
            current_frame_num,
            max_frame_num,
            current_dpb_idx,
            max_num_ref_frames,
            structure,
        );
        had_reset
    } else if !second_field {
        // FFmpeg generate_sliding_window_mmcos() skips the sliding window for
        // the second field of a reference field pair (h264_refs.c:591).
        sliding_window_mark(
            dpb,
            max_num_ref_frames,
            current_dpb_idx,
            current_frame_num,
            max_frame_num,
        );
        false
    } else {
        false
    }
}

/// Apply the reference marking of the first field of a PAFF pair.
///
/// Both fields of a pair are parsed before either is decoded, so the first
/// field's MMCO/sliding-window bookkeeping must run while the second field's
/// header is parsed to be visible to its reference-list construction. FFmpeg
/// marks at the end of every field picture (h264_refs.c
/// ff_h264_execute_ref_pic_marking); `first_field` is true there, so the
/// sliding window is not suppressed.
pub fn mark_first_field(
    dpb: &mut Dpb,
    slice_hdr: &SliceHeader,
    current_frame_num: u32,
    max_frame_num: u32,
    max_num_ref_frames: u32,
    current_dpb_idx: Option<usize>,
    structure: u8,
) {
    trace!(
        adaptive = slice_hdr.adaptive_ref_pic_marking,
        mmco = slice_hdr.mmco_ops.len(),
        current_frame_num,
        current_dpb_idx,
        state = %fmt_dpb(dpb),
        "mark_first_field"
    );
    if slice_hdr.adaptive_ref_pic_marking {
        apply_mmco(
            dpb,
            &slice_hdr.mmco_ops,
            current_frame_num,
            max_frame_num,
            current_dpb_idx,
            max_num_ref_frames,
            structure,
        );
    } else {
        sliding_window_first_field(
            dpb,
            max_num_ref_frames,
            current_dpb_idx,
            current_frame_num,
            max_frame_num,
        );
    }
}

/// Sliding window marking at the first field of a pair.
///
/// FFmpeg generates the sliding-window MMCOs before inserting the current
/// picture into `short_ref`, so the current entry is excluded from the count
/// and from the eviction candidates.
fn sliding_window_first_field(
    dpb: &mut Dpb,
    max_num_ref_frames: u32,
    current_dpb_idx: Option<usize>,
    current_frame_num: u32,
    max_frame_num: u32,
) {
    let is_current = |i: usize| Some(i) == current_dpb_idx;
    let num_st = dpb
        .entries
        .iter()
        .enumerate()
        .filter(|(i, e)| {
            !is_current(*i) && matches!(e, Some(entry) if entry.status == RefStatus::ShortTerm)
        })
        .count();
    let num_lt = dpb.num_long_term();

    if num_st > 0 && (num_st + num_lt) as u32 >= max_num_ref_frames.max(1) {
        let frame_num_wrap = |fn_: u32| -> i64 {
            if fn_ > current_frame_num {
                fn_ as i64 - max_frame_num as i64
            } else {
                fn_ as i64
            }
        };
        let mut oldest_idx: Option<usize> = None;
        let mut oldest_wrap = i64::MAX;
        for (i, entry) in dpb.entries.iter().enumerate() {
            if is_current(i) {
                continue;
            }
            if let Some(e) = entry
                && e.status == RefStatus::ShortTerm
            {
                let wrap = frame_num_wrap(e.frame_num);
                if wrap < oldest_wrap {
                    oldest_wrap = wrap;
                    oldest_idx = Some(i);
                }
            }
        }
        if let Some(idx) = oldest_idx {
            dpb.mark_unused(idx);
        }
    }
}

/// Sliding window reference picture marking.
///
/// Removes the short-term reference with the smallest FrameNumWrap value,
/// where FrameNumWrap handles wrap-around relative to current_frame_num.
pub(crate) fn sliding_window_mark(
    dpb: &mut Dpb,
    max_num_ref_frames: u32,
    current_dpb_idx: Option<usize>,
    current_frame_num: u32,
    max_frame_num: u32,
) {
    let num_st = dpb.num_short_term();
    let num_lt = dpb.num_long_term();

    trace!(
        current_frame_num,
        num_st,
        num_lt,
        max_num_ref_frames,
        current_dpb_idx,
        current_status = ?current_dpb_idx.and_then(|i| dpb.get(i)).map(|e| e.status),
        "sliding window mark"
    );

    // FFmpeg generate_sliding_window_mmcos() (h264_refs.c) runs before the
    // current picture is added to short_ref, and skips the second field of a
    // complementary pair:
    //   !(FIELD_PICTURE(h) && !h->first_field && h->cur_pic_ptr->reference)
    // A field pair shares one DPB entry here and is marked once, after both
    // fields, with the bottom field's start having already marked the entry
    // ShortTerm (top-only ref_mask). Excluding the current entry reproduces
    // both: the pair counts the same as FFmpeg's pre-insertion state, and the
    // complementary field never evicts twice.
    let current_is_st = current_dpb_idx
        .and_then(|idx| dpb.get(idx))
        .is_some_and(|e| e.status == RefStatus::ShortTerm);
    let num_st_others = num_st.saturating_sub(usize::from(current_is_st));

    if num_st_others > 0 && (num_st_others + num_lt) as u32 >= max_num_ref_frames.max(1) {
        // Find the short-term ref with smallest FrameNumWrap.
        // FrameNumWrap = frame_num - MaxFrameNum if frame_num > current_frame_num
        //              = frame_num               otherwise
        // This correctly handles wrap-around: after frame_num wraps from 15→0,
        // the old frame_num=15 has FrameNumWrap=15-16=-1 (smaller).
        let frame_num_wrap = |fn_: u32| -> i64 {
            if fn_ > current_frame_num {
                fn_ as i64 - max_frame_num as i64
            } else {
                fn_ as i64
            }
        };

        let mut oldest_idx: Option<usize> = None;
        let mut oldest_wrap = i64::MAX;
        for (i, entry) in dpb.entries.iter().enumerate() {
            if let Some(e) = entry
                && e.status == RefStatus::ShortTerm
            {
                let wrap = frame_num_wrap(e.frame_num);
                if wrap < oldest_wrap {
                    oldest_wrap = wrap;
                    oldest_idx = Some(i);
                }
            }
        }
        if let Some(idx) = oldest_idx {
            trace!(
                evicted_idx = idx,
                evicted_frame_num = dpb.get(idx).map(|e| e.frame_num),
                evicted_poc = dpb.get(idx).map(|e| e.poc),
                "sliding window evict"
            );
            dpb.mark_unused(idx);
        }
    }

    if let Some(idx) = current_dpb_idx
        && let Some(entry) = dpb.get_mut(idx)
        && entry.status == RefStatus::Unused
    {
        entry.status = RefStatus::ShortTerm;
        entry.ref_mask = 3;
    }
}

/// Sliding window marking for gap-fill frames.
///
/// Gap frames always use sliding window (never MMCO) and are always
/// marked as short-term references.
///
/// Reference: FFmpeg h264_slice.c:1527-1528 (`explicit_ref_marking = 0`).
pub fn sliding_window_mark_gap(
    dpb: &mut Dpb,
    max_num_ref_frames: u32,
    current_dpb_idx: usize,
    current_frame_num: u32,
    max_frame_num: u32,
) {
    sliding_window_mark(
        dpb,
        max_num_ref_frames,
        Some(current_dpb_idx),
        current_frame_num,
        max_frame_num,
    );
}

/// Render the DPB reference state for tracing.
fn fmt_dpb(dpb: &Dpb) -> String {
    let mut s = String::new();
    for (i, e) in dpb.entries.iter().enumerate() {
        if let Some(e) = e {
            let st = match e.status {
                RefStatus::ShortTerm => "ST".to_string(),
                RefStatus::LongTerm => format!("LT{}", e.long_term_frame_idx),
                RefStatus::Unused => "UN".to_string(),
            };
            s.push_str(&format!(
                "[{i}]fn{} {} rm{} poc{} fp{},{} ",
                e.frame_num, st, e.ref_mask, e.poc, e.field_poc[0], e.field_poc[1]
            ));
        }
    }
    s
}

/// Apply Memory Management Control Operations (MMCO).
///
/// `structure` is the current picture structure (1 = top field, 2 = bottom
/// field, 3 = frame). MMCO pic numbers are doubled for field pictures and
/// the parity selects which field of a reference picture an operation
/// targets (H.264 8.2.5.3, FFmpeg `pic_num_extract`).
fn apply_mmco(
    dpb: &mut Dpb,
    ops: &[MmcoOp],
    current_frame_num: u32,
    max_frame_num: u32,
    current_dpb_idx: Option<usize>,
    max_num_ref_frames: u32,
    structure: u8,
) {
    let mut current_marked = false;
    let curr_pic_num: i64 = if structure == 3 {
        current_frame_num as i64
    } else {
        2 * current_frame_num as i64 + 1
    };
    let max_pic_num: i64 = if structure == 3 {
        max_frame_num as i64
    } else {
        2 * max_frame_num as i64
    };
    trace!(
        current_frame_num,
        max_frame_num,
        current_dpb_idx,
        structure,
        ops = ?ops,
        state = %fmt_dpb(dpb),
        "MMCO apply"
    );

    // Pre-mark the current picture as ShortTerm before running MMCO ops.
    // FFmpeg does this in h264_refs.c by setting reference = PICT_FRAME
    // before calling execute_ref_pic_marking. This is needed because
    // MMCO op 3 (ShortTermToLongTerm) uses find_short_term to locate
    // the current pic by PicNum — it won't find it if still Unused.
    if let Some(idx) = current_dpb_idx
        && let Some(entry) = dpb.get_mut(idx)
        && entry.status == RefStatus::Unused
    {
        entry.status = RefStatus::ShortTerm;
        entry.ref_mask |= structure;
    }

    for op in ops {
        match op {
            MmcoOp::End => break,

            MmcoOp::ShortTermUnused {
                difference_of_pic_nums_minus1,
            } => {
                let pic_num = (curr_pic_num - (*difference_of_pic_nums_minus1 as i64 + 1))
                    & (max_pic_num - 1);
                let (target_fn, target_struct) = pic_num_extract(pic_num, structure);
                let found = dpb.find_short_term(target_fn);
                let mut removed = false;
                if let Some(idx) = found {
                    if let Some(entry) = dpb.get_mut(idx) {
                        entry.ref_mask &= !target_struct;
                        removed = entry.ref_mask == 0;
                    }
                    if removed {
                        dpb.mark_unused(idx);
                    }
                }
                debug!(
                    op = "SHORT_UNUSED",
                    pic_num,
                    target_fn,
                    target_struct,
                    found = found.is_some(),
                    removed,
                    "MMCO"
                );
            }

            MmcoOp::LongTermUnused { long_term_pic_num } => {
                // FFmpeg pic_num_extract(): LongTermPicNum is doubled for
                // field pictures, and the parity names the field.
                let (target_idx, target_struct) = if structure == 3 {
                    (*long_term_pic_num, 3u8)
                } else {
                    let s = if long_term_pic_num & 1 != 0 {
                        structure
                    } else {
                        structure ^ 3
                    };
                    (*long_term_pic_num >> 1, s)
                };
                let found = dpb.find_long_term(target_idx);
                let mut removed = false;
                if let Some(idx) = found {
                    if let Some(entry) = dpb.get_mut(idx) {
                        entry.ref_mask &= !target_struct;
                        removed = entry.ref_mask == 0;
                    }
                    if removed {
                        dpb.mark_unused(idx);
                    }
                }
                debug!(
                    op = "LT_UNUSED",
                    long_term_pic_num,
                    target_idx,
                    target_struct,
                    found = found.is_some(),
                    removed,
                    "MMCO"
                );
            }

            MmcoOp::ShortTermToLongTerm {
                difference_of_pic_nums_minus1,
                long_term_frame_idx,
            } => {
                let pic_num = (curr_pic_num - (*difference_of_pic_nums_minus1 as i64 + 1))
                    & (max_pic_num - 1);
                // FFmpeg moves the whole short-term picture (both fields)
                // regardless of the parity encoded in pic_num.
                let (target_fn, _) = pic_num_extract(pic_num, structure);
                let found = dpb.find_short_term(target_fn);
                if found.is_some() {
                    if let Some(old_lt) = dpb.find_long_term(*long_term_frame_idx) {
                        // remove_long(h, long_arg, 0) clears every field.
                        dpb.mark_unused(old_lt);
                    }
                    if let Some(idx) = found
                        && let Some(entry) = dpb.get_mut(idx)
                    {
                        entry.status = RefStatus::LongTerm;
                        entry.long_term_frame_idx = *long_term_frame_idx;
                    }
                }
                debug!(
                    op = "SHORT_TO_LONG",
                    pic_num,
                    target_fn,
                    long_term_frame_idx,
                    found = found.is_some(),
                    "MMCO"
                );
            }

            MmcoOp::MaxLongTermFrameIdx {
                max_long_term_frame_idx_plus1,
            } => {
                let max_idx = *max_long_term_frame_idx_plus1;
                let to_remove: Vec<usize> = (0..dpb.entries.len())
                    .filter(|&i| {
                        if let Some(entry) = dpb.get(i) {
                            entry.status == RefStatus::LongTerm
                                && (max_idx == 0 || entry.long_term_frame_idx >= max_idx)
                        } else {
                            false
                        }
                    })
                    .collect();
                let removed = to_remove.len();
                for i in to_remove {
                    dpb.mark_unused(i);
                }
                debug!(op = "MAX_LT_IDX", max_idx, removed, "MMCO");
            }

            MmcoOp::Reset => {
                debug!(op = "RESET", "MMCO");
                // Clear all entries except the current one
                for (i, entry) in dpb.entries.iter_mut().enumerate() {
                    if Some(i) == current_dpb_idx {
                        continue;
                    }
                    if let Some(e) = entry {
                        if e.needs_output {
                            e.status = RefStatus::Unused;
                        } else {
                            *entry = None;
                        }
                    }
                }
                current_marked = true;
                if let Some(idx) = current_dpb_idx
                    && let Some(entry) = dpb.get_mut(idx)
                {
                    entry.status = RefStatus::ShortTerm;
                    entry.ref_mask = 3;
                    entry.frame_num = 0;
                }
            }

            MmcoOp::CurrentToLongTerm {
                long_term_frame_idx,
            } => {
                // FFmpeg h264_refs.c MMCO_LONG:
                //   if (cur_pic_ptr->long_ref)
                //       for all j with long_ref[j] == cur: remove_long(j, 0);
                //   if (long_ref[long_arg] != cur) { remove_long(long_arg, 0); assign; }
                //   cur_pic_ptr->reference |= picture_structure;
                if let Some(idx) = current_dpb_idx
                    && let Some(entry) = dpb.get_mut(idx)
                    && entry.status == RefStatus::LongTerm
                {
                    // remove_long(j, 0) clears every field of the picture.
                    entry.ref_mask = 0;
                    entry.status = RefStatus::Unused;
                }
                if let Some(old_lt) = dpb.find_long_term(*long_term_frame_idx)
                    && Some(old_lt) != current_dpb_idx
                {
                    dpb.mark_unused(old_lt);
                }
                if let Some(idx) = current_dpb_idx
                    && let Some(entry) = dpb.get_mut(idx)
                {
                    entry.status = RefStatus::LongTerm;
                    entry.long_term_frame_idx = *long_term_frame_idx;
                    entry.ref_mask |= structure;
                }
                current_marked = true;
                debug!(op = "CUR_TO_LONG", long_term_frame_idx, "MMCO");
            }
        }
    }

    if !current_marked
        && let Some(idx) = current_dpb_idx
        && let Some(entry) = dpb.get_mut(idx)
        && entry.status == RefStatus::Unused
    {
        entry.status = RefStatus::ShortTerm;
        entry.ref_mask |= structure;
    }

    // Post-MMCO DPB overflow check (FFmpeg h264_refs.c:764-788).
    // If the DPB has more refs than max_num_ref_frames allows after MMCO,
    // forcibly evict to bring it back in bounds.
    let max_refs = max_num_ref_frames.max(1) as usize;
    while dpb.num_short_term() + dpb.num_long_term() > max_refs {
        if dpb.num_short_term() > 0 {
            // Remove oldest short-term ref (smallest FrameNumWrap).
            let frame_num_wrap = |fn_: u32| -> i64 {
                if fn_ > current_frame_num {
                    fn_ as i64 - max_frame_num as i64
                } else {
                    fn_ as i64
                }
            };
            let mut oldest_idx: Option<usize> = None;
            let mut oldest_wrap = i64::MAX;
            for (i, entry) in dpb.entries.iter().enumerate() {
                if let Some(e) = entry
                    && e.status == RefStatus::ShortTerm
                {
                    let wrap = frame_num_wrap(e.frame_num);
                    if wrap < oldest_wrap {
                        oldest_wrap = wrap;
                        oldest_idx = Some(i);
                    }
                }
            }
            if let Some(idx) = oldest_idx {
                dpb.mark_unused(idx);
            } else {
                break;
            }
        } else {
            // Only long-term refs remain — remove the first one found.
            let lt_idx = dpb
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.as_ref().is_some_and(|e| e.status == RefStatus::LongTerm))
                .map(|(i, _)| i);
            if let Some(idx) = lt_idx {
                dpb.mark_unused(idx);
            } else {
                break;
            }
        }
    }
    trace!(state = %fmt_dpb(dpb), "MMCO post state");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deblock::PictureBuffer;
    use crate::dpb::DpbEntry;
    use crate::shared_picture::SharedPicture;
    use crate::slice::SliceType;

    fn mark_params(
        current_frame_num: u32,
        max_frame_num: u32,
        max_num_ref_frames: u32,
        current_dpb_idx: Option<usize>,
    ) -> MarkParams {
        MarkParams {
            is_idr: false,
            current_frame_num,
            max_frame_num,
            max_num_ref_frames,
            current_dpb_idx,
            second_field: false,
        }
    }

    fn make_entry(frame_num: u32, poc: i32, status: RefStatus) -> DpbEntry {
        DpbEntry {
            pic: SharedPicture::new(PictureBuffer {
                y: vec![128; 16 * 16],
                u: vec![128; 8 * 8],
                v: vec![128; 8 * 8],
                y_stride: 16,
                uv_stride: 8,
                width: 16,
                height: 16,
                mb_width: 1,
                mb_height: 1,
                ..PictureBuffer::empty()
            }),
            poc,
            field_poc: [poc, poc],
            ref_mask: if status == RefStatus::Unused { 0 } else { 3 },
            frame_num,
            status,
            long_term_frame_idx: 0,
            mv_info: vec![[0i16; 2]; 16],
            ref_info: vec![-1i8; 16],
            mv_info_l1: vec![[0i16; 2]; 16],
            ref_info_l1: vec![-1i8; 16],
            mb_intra: vec![false; 1],
            mbaff: false,
            field_picture: false,
            mb_field: vec![false; 1],
            mb_kind: vec![0; 1],
            raw_l0: Vec::new(),
            raw_l1: Vec::new(),
            ref_enc_l0: Vec::new(),
            ref_enc_l1: Vec::new(),
            needs_output: false,
            ref_poc_l0: Vec::new(),
            ref_poc_l1: Vec::new(),
            ref_poc_field_l0: [Vec::new(), Vec::new()],
            ref_poc_field_l1: [Vec::new(), Vec::new()],
            ref_enc_field_l0: [Vec::new(), Vec::new()],
            ref_enc_field_l1: [Vec::new(), Vec::new()],
        }
    }

    fn default_slice_header() -> SliceHeader {
        SliceHeader {
            slice_type: SliceType::P,
            num_ref_idx_l0_active: 4,
            ..Default::default()
        }
    }

    #[test]
    fn test_build_ref_list_p_sorted_by_frame_num_desc() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(3, 6, RefStatus::ShortTerm));
        dpb.store(make_entry(7, 14, RefStatus::ShortTerm));
        dpb.store(make_entry(5, 10, RefStatus::ShortTerm));

        let hdr = default_slice_header();
        let list = build_ref_list_p(&dpb, &hdr, 8, 256, 3);

        // build_ref_list_p pads to num_ref_idx_l0_active (4 here), matching
        // FFmpeg fill_default_ref_list; missing slots are replaced with the
        // first valid reference (replace_null_entries).
        assert_eq!(list.len(), hdr.num_ref_idx_l0_active as usize);
        let frame_nums: Vec<u32> = list
            .iter()
            .map(|e| dpb.get(e.dpb_idx).unwrap().frame_num)
            .collect();
        assert_eq!(frame_nums, vec![7, 5, 3, 7]);
    }

    #[test]
    fn test_build_ref_list_p_long_term_appended() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(5, 10, RefStatus::ShortTerm));

        let mut lt_entry = make_entry(0, 0, RefStatus::LongTerm);
        lt_entry.long_term_frame_idx = 1;
        dpb.store(lt_entry);

        let hdr = default_slice_header();
        let list = build_ref_list_p(&dpb, &hdr, 8, 256, 3);

        // Padded to num_ref_idx_l0_active; short-term refs come first, then
        // long-term, then padding repeats the first valid reference.
        assert_eq!(list.len(), hdr.num_ref_idx_l0_active as usize);
        assert_eq!(
            dpb.get(list[0].dpb_idx).unwrap().status,
            RefStatus::ShortTerm
        );
        assert_eq!(
            dpb.get(list[1].dpb_idx).unwrap().status,
            RefStatus::LongTerm
        );
        // Padding slots are filled by replace_null_entries with the first valid ref.
        assert_eq!(list[2].dpb_idx, list[0].dpb_idx);
        assert_eq!(list[3].dpb_idx, list[0].dpb_idx);
    }

    #[test]
    fn test_build_ref_list_p_truncated_to_active_count() {
        let mut dpb = Dpb::new(8);
        for i in 0..6 {
            dpb.store(make_entry(i, i as i32 * 2, RefStatus::ShortTerm));
        }

        let mut hdr = default_slice_header();
        hdr.num_ref_idx_l0_active = 3;
        let list = build_ref_list_p(&dpb, &hdr, 10, 256, 3);

        assert_eq!(list.len(), 3);
    }

    #[test]
    fn test_build_ref_list_p_empty_dpb() {
        let dpb = Dpb::new(4);
        let hdr = default_slice_header();
        let list = build_ref_list_p(&dpb, &hdr, 0, 16, 3);

        // No available references: list is padded to num_ref_idx_l0_active but
        // replace_null_entries leaves NULL sentinels when available_len == 0.
        assert_eq!(list.len(), hdr.num_ref_idx_l0_active as usize);
        assert!(list.iter().all(|e| e.is_null()));
    }

    /// Test that frame_num wrap-around is handled correctly.
    ///
    /// Scenario: max_frame_num=16, CurrFrameNum=1 (frame 17 in decode order,
    /// which has H.264 frame_num=1 after wrap). The DPB contains:
    ///   - frame_num=0 (frame 16, just decoded before wrap — most recent)
    ///   - frame_num=15 (frame 15, older)
    ///   - frame_num=14 (frame 14, oldest)
    ///
    /// Without wrap-around, raw u32 sort gives [15, 14, 0] (wrong).
    /// With wrap-around: pic_num(0)=0, pic_num(15)=15-16=-1, pic_num(14)=-2
    /// → sorted desc: [0, -1, -2] → frame_nums [0, 15, 14] (correct).
    #[test]
    fn test_build_ref_list_p_frame_num_wraparound() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(0, 0, RefStatus::ShortTerm)); // most recent (after wrap)
        dpb.store(make_entry(15, 30, RefStatus::ShortTerm)); // one before wrap
        dpb.store(make_entry(14, 28, RefStatus::ShortTerm)); // two before wrap

        let hdr = default_slice_header();
        // CurrFrameNum=1 (wrapped), MaxFrameNum=16
        let list = build_ref_list_p(&dpb, &hdr, 1, 16, 3);

        // Padded to num_ref_idx_l0_active; ordering must still respect
        // frame_num wraparound (H.264 8.2.4.2.1 / FFmpeg h264_refs.c).
        assert_eq!(list.len(), hdr.num_ref_idx_l0_active as usize);
        let frame_nums: Vec<u32> = list
            .iter()
            .map(|e| dpb.get(e.dpb_idx).unwrap().frame_num)
            .collect();
        // frame_num=0 (pic_num=0) must be first (most recent), then 15, 14;
        // padding repeats the first valid reference.
        assert_eq!(frame_nums, vec![0, 15, 14, 0]);
    }

    #[test]
    fn test_sliding_window_removes_oldest() {
        let mut dpb = Dpb::new(8);
        dpb.store(make_entry(2, 4, RefStatus::ShortTerm)).unwrap();
        dpb.store(make_entry(5, 10, RefStatus::ShortTerm)).unwrap();
        dpb.store(make_entry(8, 16, RefStatus::ShortTerm)).unwrap();
        dpb.store(make_entry(10, 20, RefStatus::ShortTerm)).unwrap();

        let hdr = SliceHeader {
            adaptive_ref_pic_marking: false,
            ..Default::default()
        };

        let new_idx = dpb.store(make_entry(12, 24, RefStatus::Unused)).unwrap();
        mark_reference(&mut dpb, &hdr, mark_params(12, 256, 4, Some(new_idx)));

        assert!(dpb.find_short_term(2).is_none());
        assert!(dpb.find_short_term(12).is_some());
    }

    #[test]
    fn test_idr_marking() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(0, 0, RefStatus::ShortTerm));
        dpb.store(make_entry(1, 2, RefStatus::ShortTerm));

        // Current picture needs_output=true so it survives dpb.clear()
        let mut cur = make_entry(0, 0, RefStatus::Unused);
        cur.needs_output = true;
        let new_idx = dpb.store(cur).unwrap();

        let hdr = SliceHeader {
            long_term_reference_flag: false,
            ..Default::default()
        };

        mark_reference(
            &mut dpb,
            &hdr,
            MarkParams {
                is_idr: true,
                ..mark_params(0, 256, 4, Some(new_idx))
            },
        );

        assert_eq!(dpb.num_refs(), 1);
        assert!(dpb.find_short_term(0).is_some());
    }

    #[test]
    fn test_idr_long_term_flag() {
        let mut dpb = Dpb::new(4);
        // Current picture needs_output=true so it survives dpb.clear()
        let mut cur = make_entry(0, 0, RefStatus::Unused);
        cur.needs_output = true;
        let new_idx = dpb.store(cur).unwrap();

        let hdr = SliceHeader {
            long_term_reference_flag: true,
            ..Default::default()
        };

        mark_reference(
            &mut dpb,
            &hdr,
            MarkParams {
                is_idr: true,
                ..mark_params(0, 256, 4, Some(new_idx))
            },
        );

        let entry = dpb.get(new_idx).unwrap();
        assert_eq!(entry.status, RefStatus::LongTerm);
        assert_eq!(entry.long_term_frame_idx, 0);
    }

    #[test]
    fn test_mmco_short_term_unused() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(3, 6, RefStatus::ShortTerm));
        dpb.store(make_entry(5, 10, RefStatus::ShortTerm));

        let ops = vec![
            MmcoOp::ShortTermUnused {
                difference_of_pic_nums_minus1: 1, // pic_num = 7 - 2 = 5
            },
            MmcoOp::End,
        ];

        apply_mmco(&mut dpb, &ops, 7, 256, None, 16, 3);

        assert!(dpb.find_short_term(5).is_none());
        assert!(dpb.find_short_term(3).is_some());
    }

    #[test]
    fn test_mmco_current_to_long_term() {
        let mut dpb = Dpb::new(4);
        let idx = dpb.store(make_entry(5, 10, RefStatus::Unused)).unwrap();

        let ops = vec![
            MmcoOp::CurrentToLongTerm {
                long_term_frame_idx: 3,
            },
            MmcoOp::End,
        ];

        apply_mmco(&mut dpb, &ops, 5, 256, Some(idx), 16, 3);

        let entry = dpb.get(idx).unwrap();
        assert_eq!(entry.status, RefStatus::LongTerm);
        assert_eq!(entry.long_term_frame_idx, 3);
    }

    #[test]
    fn test_mmco_short_to_long_term() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(3, 6, RefStatus::ShortTerm));

        let ops = vec![
            MmcoOp::ShortTermToLongTerm {
                difference_of_pic_nums_minus1: 1,
                long_term_frame_idx: 2,
            },
            MmcoOp::End,
        ];

        apply_mmco(&mut dpb, &ops, 5, 256, None, 16, 3);

        assert!(dpb.find_short_term(3).is_none());
        let lt_idx = dpb.find_long_term(2).unwrap();
        assert_eq!(dpb.get(lt_idx).unwrap().frame_num, 3);
    }

    #[test]
    fn test_mmco_reset() {
        let mut dpb = Dpb::new(4);
        dpb.store(make_entry(1, 2, RefStatus::ShortTerm));
        dpb.store(make_entry(2, 4, RefStatus::ShortTerm));
        // Current picture needs_output=true so it survives dpb.clear()
        let mut cur = make_entry(3, 6, RefStatus::Unused);
        cur.needs_output = true;
        let cur_idx = dpb.store(cur).unwrap();

        let ops = vec![MmcoOp::Reset, MmcoOp::End];
        apply_mmco(&mut dpb, &ops, 3, 256, Some(cur_idx), 16, 3);

        assert!(dpb.find_short_term(1).is_none());
        assert!(dpb.find_short_term(2).is_none());
        let entry = dpb.get(cur_idx).unwrap();
        assert_eq!(entry.status, RefStatus::ShortTerm);
        assert_eq!(entry.frame_num, 0);
    }

    #[test]
    fn test_mmco_max_long_term_idx() {
        let mut dpb = Dpb::new(8);

        let mut e0 = make_entry(0, 0, RefStatus::LongTerm);
        e0.long_term_frame_idx = 0;
        dpb.store(e0);

        let mut e1 = make_entry(1, 2, RefStatus::LongTerm);
        e1.long_term_frame_idx = 1;
        dpb.store(e1);

        let mut e2 = make_entry(2, 4, RefStatus::LongTerm);
        e2.long_term_frame_idx = 3;
        dpb.store(e2);

        let ops = vec![
            MmcoOp::MaxLongTermFrameIdx {
                max_long_term_frame_idx_plus1: 2,
            },
            MmcoOp::End,
        ];

        apply_mmco(&mut dpb, &ops, 5, 256, None, 16, 3);

        assert!(dpb.find_long_term(0).is_some());
        assert!(dpb.find_long_term(1).is_some());
        assert!(dpb.find_long_term(3).is_none());
    }

    #[test]
    fn test_mmco_max_long_term_idx_zero_removes_all() {
        let mut dpb = Dpb::new(4);

        let mut e0 = make_entry(0, 0, RefStatus::LongTerm);
        e0.long_term_frame_idx = 0;
        dpb.store(e0);

        let ops = vec![
            MmcoOp::MaxLongTermFrameIdx {
                max_long_term_frame_idx_plus1: 0,
            },
            MmcoOp::End,
        ];

        apply_mmco(&mut dpb, &ops, 5, 256, None, 16, 3);

        assert_eq!(dpb.num_long_term(), 0);
    }

    // --- Field-aware reference list tests (PAFF infrastructure) ---

    #[test]
    fn test_field_ref_list_interleaves_top_and_bottom() {
        let mut dpb = Dpb::new(4);
        let mut e = make_entry(5, 10, RefStatus::ShortTerm);
        e.field_poc = [10, 11];
        e.ref_mask = 3; // completed frame pair
        dpb.store(e);

        let mut hdr = default_slice_header();
        hdr.num_ref_idx_l0_active = 2;
        // Current top field (structure 1) of frame_num 6.
        let list = build_ref_list_p(&dpb, &hdr, 6, 16, 1);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].parity, 1); // current parity (odd pic_num)
        assert_eq!(list[0].pic_num, 11);
        assert_eq!(list[1].parity, 2); // opposite field (even pic_num)
        assert_eq!(list[1].pic_num, 10);

        // Current bottom field (structure 2).
        let list = build_ref_list_p(&dpb, &hdr, 6, 16, 2);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].parity, 2);
        assert_eq!(list[0].pic_num, 11);
        assert_eq!(list[1].parity, 1);
        assert_eq!(list[1].pic_num, 10);
    }

    #[test]
    fn test_field_ref_list_top_only_reference() {
        let mut dpb = Dpb::new(4);
        let mut e = make_entry(5, 10, RefStatus::ShortTerm);
        e.field_poc = [10, i32::MAX];
        e.ref_mask = 1; // only the top field is a reference
        dpb.store(e);

        let mut hdr = default_slice_header();
        hdr.num_ref_idx_l0_active = 1;
        // Bottom field: only the top field of the pair is usable.
        let list = build_ref_list_p(&dpb, &hdr, 6, 16, 2);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].parity, 1);
        assert_eq!(list[0].pic_num, 10); // even => opposite field
    }

    #[test]
    fn test_field_ref_list_matches_build_def_list_interleave() {
        // FFmpeg h264_refs.c build_def_list() walks the short-term list most
        // recent first and alternates current-parity / opposite-parity copies.
        // With a completed previous pair and the current picture's top field
        // already decoded, the bottom-field list must start with the previous
        // picture's bottom field, not the current picture's top field.
        let mut dpb = Dpb::new(4);
        let mut prev = make_entry(5, 10, RefStatus::ShortTerm);
        prev.field_poc = [10, 11];
        prev.ref_mask = 3;
        dpb.store(prev);
        let mut cur = make_entry(6, 12, RefStatus::ShortTerm);
        cur.field_poc = [12, i32::MAX];
        cur.ref_mask = 1; // top field decoded, bottom not yet
        dpb.store(cur);

        let mut hdr = default_slice_header();
        hdr.num_ref_idx_l0_active = 3;
        let list = build_ref_list_p(&dpb, &hdr, 6, 16, 2);

        let got: Vec<(u8, i64)> = list.iter().map(|e| (e.parity, e.pic_num)).collect();
        assert_eq!(got, vec![(2, 11), (1, 12), (1, 10)]);
    }

    #[test]
    fn test_frame_ref_list_requires_both_fields() {
        let mut dpb = Dpb::new(4);
        let mut e = make_entry(5, 10, RefStatus::ShortTerm);
        e.ref_mask = 1; // single field only
        dpb.store(e);

        let hdr = default_slice_header();
        let list = build_ref_list_p(&dpb, &hdr, 6, 16, 3);
        assert!(list.iter().all(RefListEntry::is_null));
    }
}
