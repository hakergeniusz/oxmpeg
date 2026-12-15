//! Per-image optimal Huffman table construction for the MJPEG encoder.
//!
//! Given the symbol frequencies counted over one frame's quantised
//! coefficients, code lengths are computed with the package-merge
//! algorithm at the JPEG maximum code length of 16 bits. Package-merge
//! gives the minimum-cost length-limited prefix code (Larmore and
//! Przytycka's algorithm; the lengths are optimal for the given
//! frequencies under the length limit, which a plain Huffman tree cannot
//! guarantee once depths exceed the limit). Validation during
//! development compared the lengths against brute-force enumeration for
//! small limits and against unbounded Huffman cost where the limit does
//! not bind.
//!
//! Two JPEG-specific constraints shape the construction:
//!
//! - No codeword may consist entirely of 1 bits (JPEG Annex C). A dummy
//!   symbol of frequency 1 joins the optimisation and is dropped
//!   afterwards, leaving an incomplete code (Kraft sum < 1) whose
//!   canonical codewords cannot be all-ones; the builder verifies this
//!   explicitly and falls back to the standard table if it ever failed.
//! - Each DHT table as emitted must be a valid canonical table: counts
//!   per length followed by the symbols grouped by increasing length.
//!
//! The builder compares the exact emitted size of the optimised table
//! (scan bits for the counted symbols plus the DHT bytes) against the
//! standard Annex K table and picks the smaller one, so optimisation
//! never makes a table larger than the standard-table baseline.

use crate::tables::HuffTable;

/// Maximum Huffman code length in baseline JPEG.
pub const MAX_CODE_LENGTH: usize = 16;

/// One Huffman table ready for DHT serialisation and entropy coding:
/// length counts, symbols in canonical-code order, and the built codes.
#[derive(Debug, Clone)]
pub struct BuiltTable {
    /// Code-length counts, index 0 unused (same layout as the `BITS_*`
    /// constants in [`crate::tables`]).
    pub bits: [u8; 17],
    /// Symbols grouped by increasing code length (canonical order).
    pub vals: Vec<u8>,
    /// Canonical codes built from `bits`/`vals`.
    pub table: HuffTable,
}

impl BuiltTable {
    /// The standard Annex K table for a bits/vals pair.
    pub fn standard(bits: &[u8; 17], vals: &[u8]) -> Self {
        Self {
            bits: *bits,
            vals: vals.to_vec(),
            table: HuffTable::new(bits, vals),
        }
    }

    /// Exact size in bits of emitting this table for the counted
    /// symbols: scan code bits (Huffman codes only; amplitude bits are
    /// identical under every table) plus the DHT serialisation
    /// (1 identifier byte, 16 count bytes, one byte per symbol).
    pub fn total_bits(&self, freq: &[u64; 256]) -> u64 {
        let scan: u64 = freq
            .iter()
            .enumerate()
            .map(|(sym, &f)| f * u64::from(self.table.sizes[sym]))
            .sum();
        scan + 8 * (17 + self.vals.len() as u64)
    }

    /// Whether this table is a valid JPEG Huffman table for `freq`:
    /// every counted symbol has a code of length 1..=16, the Kraft sum
    /// fits (checked in integers scaled by 2^16), and no codeword is
    /// all 1 bits.
    fn is_valid_for(&self, freq: &[u64; 256]) -> bool {
        let mut kraft: u32 = 0;
        for (len, &count) in self.bits.iter().enumerate().skip(1) {
            if len > MAX_CODE_LENGTH {
                return false;
            }
            kraft += u32::from(count) << (MAX_CODE_LENGTH - len);
        }
        if kraft > (1u32 << MAX_CODE_LENGTH) {
            return false;
        }
        for sym in 0..256usize {
            if freq[sym] == 0 {
                continue;
            }
            let len = self.table.sizes[sym];
            if len == 0 || usize::from(len) > MAX_CODE_LENGTH {
                return false;
            }
            let all_ones: u32 = (1u32 << len) - 1;
            if u32::from(self.table.codes[sym]) == all_ones {
                return false;
            }
        }
        true
    }

    /// Build from explicit code lengths parallel to `symbols`.
    /// Returns `None` on any length outside 1..=16 (package-merge
    /// should never produce those; the caller falls back).
    fn from_lengths(symbols: &[u8], lengths: &[u16]) -> Option<Self> {
        debug_assert_eq!(symbols.len(), lengths.len());
        let mut bits = [0u8; 17];
        for &len in lengths {
            if len == 0 || len as usize > MAX_CODE_LENGTH {
                return None;
            }
            bits[len as usize] += 1;
        }
        // Canonical order: increasing length, then increasing symbol,
        // for deterministic output.
        let mut order: Vec<usize> = (0..symbols.len()).collect();
        order.sort_by_key(|&i| (lengths[i], symbols[i]));
        let vals: Vec<u8> = order.iter().map(|&i| symbols[i]).collect();
        Some(Self {
            bits,
            vals: vals.clone(),
            table: HuffTable::new(&bits, &vals),
        })
    }
}

/// One package-merge item: a leaf symbol or a package of items, with
/// the multiset of symbol indices it contains (with multiplicity).
#[derive(Debug, Clone)]
struct Item {
    weight: u64,
    symbols: Vec<u16>,
}

/// Package-merge code lengths (at most [`MAX_CODE_LENGTH`]) for the
/// given positive weights: the minimum-cost length-limited lengths.
///
/// `weights` includes the caller's dummy symbol as its last element.
/// Lists are kept sorted by weight; at each of the `MAX_CODE_LENGTH - 1`
/// levels the current list is paired up into packages (equal-weight
/// ties merge leaves before packages) and merged back with the leaves.
/// The code length of a symbol is its occurrence count among the
/// smallest `2n - 2` items of the final list. (Levels are counted from
/// the leaf list, hence `MAX_CODE_LENGTH - 1` packaging rounds produce
/// lengths bounded by `MAX_CODE_LENGTH`.)
fn package_merge_lengths(weights: &[u64]) -> Vec<u16> {
    let n = weights.len();
    debug_assert!(n >= 2, "package-merge needs at least one symbol + dummy");
    let mut leaves: Vec<Item> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| Item {
            weight: w,
            symbols: vec![i as u16],
        })
        .collect();
    leaves.sort_by(|a, b| {
        a.weight
            .cmp(&b.weight)
            .then_with(|| a.symbols[0].cmp(&b.symbols[0]))
    });
    let mut cur: Vec<Item> = leaves.clone();
    for _ in 0..(MAX_CODE_LENGTH - 1) {
        let mut pkgs: Vec<Item> = Vec::with_capacity(cur.len() / 2);
        for pair in cur.chunks(2) {
            if let [a, b] = pair {
                let mut symbols = Vec::with_capacity(a.symbols.len() + b.symbols.len());
                symbols.extend_from_slice(&a.symbols);
                symbols.extend_from_slice(&b.symbols);
                pkgs.push(Item {
                    weight: a.weight + b.weight,
                    symbols,
                });
            }
        }
        // Merge the two weight-sorted lists, leaves first on ties.
        let mut merged: Vec<Item> = Vec::with_capacity(leaves.len() + pkgs.len());
        let mut li = 0usize;
        let mut pkgs_iter = pkgs.into_iter().peekable();
        while li < leaves.len() {
            match pkgs_iter.peek() {
                Some(pkg) if pkg.weight < leaves[li].weight => {
                    merged.push(pkgs_iter.next().expect("peeked"));
                }
                _ => {
                    merged.push(leaves[li].clone());
                    li += 1;
                }
            }
        }
        merged.extend(pkgs_iter);
        cur = merged;
    }
    let mut lengths = vec![0u16; n];
    for item in cur.iter().take(2 * n - 2) {
        for &sym in &item.symbols {
            lengths[sym as usize] += 1;
        }
    }
    lengths
}

/// Build the better of the per-image optimised table and the standard
/// table for one symbol class (DC luma, AC chroma, ...).
///
/// `freq` holds the counted frequencies indexed by symbol, `universe`
/// the symbols that may ever be emitted for this class. The optimised
/// candidate is built by package-merge over the used symbols plus a
/// frequency-1 dummy (dropped afterwards so no all-ones codeword can
/// appear); if the candidate is invalid or not smaller than the
/// standard table (scan bits + DHT bytes), the standard table wins.
pub fn build_optimal_table(
    freq: &[u64; 256],
    universe: &[u8],
    std_bits: &[u8; 17],
    std_vals: &[u8],
) -> BuiltTable {
    let standard = BuiltTable::standard(std_bits, std_vals);
    let used: Vec<(u8, u64)> = universe
        .iter()
        .map(|&sym| (sym, freq[sym as usize]))
        .filter(|&(_, f)| f > 0)
        .collect();
    if used.is_empty() {
        return standard;
    }
    let symbols: Vec<u8> = used.iter().map(|&(sym, _)| sym).collect();
    let mut weights: Vec<u64> = used.iter().map(|&(_, f)| f).collect();
    weights.push(1); // dummy symbol, dropped below
    let mut lengths = package_merge_lengths(&weights);
    let dummy_len = lengths.pop().expect("dummy length present");
    debug_assert!(
        lengths
            .iter()
            .all(|&l| (1..=MAX_CODE_LENGTH as u16).contains(&l))
    );
    // If the dummy did not receive a longest code, swap its length with
    // an equally-frequent used symbol that did (cost-neutral: both
    // frequencies are 1), so the dropped dummy was the canonical last
    // codeword. When no such symbol exists the remaining lengths are
    // still valid - validity is checked in full below.
    if let Some(&max_real_len) = lengths.iter().max()
        && dummy_len < max_real_len
    {
        for (i, &(_, f)) in used.iter().enumerate() {
            if f == 1 && lengths[i] == max_real_len {
                lengths[i] = dummy_len;
                break;
            }
        }
    }
    let candidate = BuiltTable::from_lengths(&symbols, &lengths);
    match candidate {
        Some(table)
            if table.is_valid_for(freq) && table.total_bits(freq) <= standard.total_bits(freq) =>
        {
            table
        }
        _ => standard,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{BITS_AC_LUMINANCE, BITS_DC_LUMINANCE, VAL_AC_LUMINANCE, VAL_DC};

    /// Deterministic xorshift64* PRNG for reproducible random tests.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn ac_universe() -> Vec<u8> {
        let mut v = vec![0x00u8, 0xf0];
        for run in 0..16u8 {
            for size in 1..=10u8 {
                v.push((run << 4) | size);
            }
        }
        v.sort_unstable();
        v
    }

    /// Decoder-side validation of a DHT-ready table, written directly
    /// against the serialised bits/vals (mirrors the checks a JPEG
    /// decoder performs when building its decoding table).
    fn assert_decoder_accepts(table: &BuiltTable, freq: &[u64; 256]) {
        // Serialise like DHT and parse back.
        let mut payload = vec![0u8];
        payload.extend_from_slice(&table.bits[1..]);
        payload.extend_from_slice(&table.vals);
        let counts = &payload[1..17];
        let syms = &payload[17..];
        assert_eq!(
            counts.iter().map(|&b| b as usize).sum::<usize>(),
            syms.len()
        );
        // Canonical rebuild with the overfull check a decoder applies.
        let mut code: i32 = 0;
        let mut idx = 0usize;
        let mut rebuilt = HuffTable {
            sizes: [0; 256],
            codes: [0; 256],
        };
        for (len, &count) in counts.iter().enumerate() {
            let len = len + 1;
            if count == 0 {
                code <<= 1;
                continue;
            }
            assert!(
                code + i32::from(count) <= (1i32 << len),
                "overfull at length {len}"
            );
            for _ in 0..count {
                let sym = syms[idx] as usize;
                rebuilt.sizes[sym] = len as u8;
                rebuilt.codes[sym] = code as u16;
                idx += 1;
                code += 1;
            }
            code <<= 1;
        }
        assert_eq!(rebuilt.sizes, table.table.sizes);
        assert_eq!(rebuilt.codes, table.table.codes);
        // Every counted symbol is coded, length-limited, no all-ones.
        let mut kraft: u32 = 0;
        for (sym, &f) in freq.iter().enumerate() {
            let len = table.table.sizes[sym];
            if f > 0 {
                assert!((1..=16).contains(&len), "symbol {sym:#x} length {len}");
                assert_ne!(
                    u32::from(table.table.codes[sym]),
                    (1u32 << len) - 1,
                    "all-ones code for {sym:#x}"
                );
            }
            if len > 0 {
                kraft += 1u32 << (16 - len);
            }
        }
        assert!(kraft <= 1u32 << 16, "kraft scaled {kraft}");
        // Prefix property over the emitted symbols.
        let emitted: Vec<u8> = syms.to_vec();
        for (i, &a) in emitted.iter().enumerate() {
            for &b in &emitted[i + 1..] {
                let (la, lb) = (
                    table.table.sizes[a as usize] as u32,
                    table.table.sizes[b as usize] as u32,
                );
                let (ca, cb) = (
                    table.table.codes[a as usize] as u32,
                    table.table.codes[b as usize] as u32,
                );
                if la <= lb {
                    assert_ne!(ca, cb >> (lb - la), "prefix clash {a:#x}/{b:#x}");
                } else {
                    assert_ne!(cb, ca >> (la - lb), "prefix clash {a:#x}/{b:#x}");
                }
            }
        }
    }

    /// Naive O(n^2) unbounded Huffman cost (merge two smallest).
    fn huffman_cost(weights: &[u64]) -> u64 {
        let mut w: Vec<u64> = weights.to_vec();
        let mut total = 0u64;
        while w.len() > 1 {
            w.sort_unstable();
            let a = w.remove(0);
            let b = w.remove(0);
            total += a + b;
            w.push(a + b);
        }
        total
    }

    #[test]
    fn package_merge_matches_huffman_when_unlimited() {
        let mut rng = Rng(0x853c_49e6_748f_ea9b);
        for _ in 0..200 {
            let n = 2 + rng.below(20) as usize;
            let weights: Vec<u64> = (0..n).map(|_| 1 + rng.below(100_000)).collect();
            let mut with_dummy = weights.clone();
            with_dummy.push(1);
            let lengths = package_merge_lengths(&with_dummy);
            assert!(lengths.iter().all(|&l| (1..=16).contains(&l)));
            let kraft: u32 = lengths.iter().map(|&l| 1u32 << (16 - l)).sum();
            assert!(kraft <= 1u32 << 16);
            let pm_cost: u64 = with_dummy
                .iter()
                .zip(&lengths)
                .map(|(&w, &l)| w * u64::from(l))
                .sum();
            // Package-merge is optimal length-limited; unbounded
            // Huffman is a lower bound and is achievable here because
            // depths stay well below 16 for these weights/sizes.
            assert_eq!(pm_cost, huffman_cost(&with_dummy));
        }
    }

    #[test]
    fn package_merge_limits_skewed_depths() {
        // Exponential weights: unconstrained Huffman depth is 19.
        let weights: Vec<u64> = (0..20).map(|i| 1u64 << i).chain([1]).collect();
        let lengths = package_merge_lengths(&weights);
        assert!(lengths.iter().all(|&l| (1..=16).contains(&l)));
        let kraft: u32 = lengths.iter().map(|&l| 1u32 << (16 - l)).sum();
        assert_eq!(kraft, 1u32 << 16);
    }

    #[test]
    fn built_tables_are_valid_on_random_frequencies() {
        let ac = ac_universe();
        let mut rng = Rng(0x1234_5678_9abc_def0);
        for trial in 0..300 {
            let mut freq = [0u64; 256];
            match trial % 3 {
                // Sparse: a handful of AC symbols.
                0 => {
                    for _ in 0..(1 + rng.below(8)) {
                        let s = ac[rng.below(ac.len() as u64) as usize];
                        freq[s as usize] += 1 + rng.below(10_000);
                    }
                    let table =
                        build_optimal_table(&freq, &ac, &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
                    assert_decoder_accepts(&table, &freq);
                    let std = BuiltTable::standard(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
                    assert!(table.total_bits(&freq) <= std.total_bits(&freq));
                }
                // Dense DC-like: all categories.
                1 => {
                    for &s in &VAL_DC {
                        freq[s as usize] = 1 + rng.below(100_000);
                    }
                    let table = build_optimal_table(&freq, &VAL_DC, &BITS_DC_LUMINANCE, &VAL_DC);
                    assert_decoder_accepts(&table, &freq);
                    let std = BuiltTable::standard(&BITS_DC_LUMINANCE, &VAL_DC);
                    assert!(table.total_bits(&freq) <= std.total_bits(&freq));
                }
                // Skewed: geometric frequencies over the AC universe.
                _ => {
                    for &s in &ac {
                        let r = rng.below(64);
                        freq[s as usize] = 1u64 << (r % 20);
                    }
                    let table =
                        build_optimal_table(&freq, &ac, &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
                    assert_decoder_accepts(&table, &freq);
                    let std = BuiltTable::standard(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
                    assert!(table.total_bits(&freq) <= std.total_bits(&freq));
                }
            }
        }
    }

    #[test]
    fn single_symbol_table_is_one_zero_bit() {
        let mut freq = [0u64; 256];
        freq[0x00] = 4096;
        let table =
            build_optimal_table(&freq, &ac_universe(), &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        assert_eq!(table.table.sizes[0x00], 1);
        assert_eq!(table.table.codes[0x00], 0);
        assert_eq!(table.vals, vec![0x00]);
        assert_decoder_accepts(&table, &freq);
    }

    #[test]
    fn uniform_ac_frequencies_are_valid() {
        let ac = ac_universe();
        let mut freq = [0u64; 256];
        for &s in &ac {
            freq[s as usize] = 1;
        }
        let table = build_optimal_table(&freq, &ac, &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        assert_decoder_accepts(&table, &freq);
    }

    #[test]
    fn empty_frequencies_fall_back_to_standard() {
        let freq = [0u64; 256];
        let table =
            build_optimal_table(&freq, &ac_universe(), &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        assert_eq!(table.table.sizes, HuffTable::ac_luminance().sizes);
        assert_eq!(table.vals.as_slice(), VAL_AC_LUMINANCE);
    }

    #[test]
    fn skewed_frequencies_get_shorter_codes_than_standard() {
        // EOB-dominated AC stream, like a flat-ish photo frame.
        let mut freq = [0u64; 256];
        freq[0x00] = 900_000;
        freq[0x01] = 50_000;
        freq[0x11] = 20_000;
        freq[0xf0] = 5_000;
        freq[0x21] = 3_000;
        let table =
            build_optimal_table(&freq, &ac_universe(), &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        let std = BuiltTable::standard(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        assert!(table.total_bits(&freq) < std.total_bits(&freq));
        assert_decoder_accepts(&table, &freq);
        // The dominant symbol must have received a shortest code.
        for &sym in &[0x01u8, 0x11, 0xf0, 0x21] {
            assert!(table.table.sizes[0x00] <= table.table.sizes[sym as usize]);
        }
    }
}
