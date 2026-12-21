// Lossless WebP (VP8L) still-image encoder.
//!
//! Inverse of `vp8l.rs` (which translates FFmpeg's VP8L decoder in
//! libavcodec/webp.c). FFmpeg has no native VP8L encoder - its WebP
//! encoder is the libwebp wrapper in libwebpenc.c - so this encoder is
//! written directly from the bitstream format the decoder (and libwebp)
//! reads: signature and dimensions, optional VP8L transforms and the
//! colour cache, no meta-Huffman groups, and one Huffman group per
//! entropy-coded image whose five canonical codes (green/length, red,
//! blue, alpha, distance) are built from the actual symbol frequencies
//! with a length limit of 15 (code-length codes use the same
//! construction limited to 7, the 3-bit field width).
//! Pixels are tokenised literally, as greedy backward-reference
//! matches (latest previous occurrence of the same packed ARGB pixel,
//! length 3..=4096), or as colour-cache hits, so runs and repeated
//! patterns compress while decoding stays bit-exact.
//!
//! Transforms are emitted in stream order colour-indexing,
//! subtract-green, colour, predictor (the decoder inverts them in
//! reverse, so the predictor residual is the entropy-coded image).
//! Several candidate configurations are encoded in full and the
//! smallest bitstream wins, so a transform is only used when it
//! actually pays for its sub-image and signalling overhead on the
//! image at hand. Lossy WebP is a `VP8 ` RIFF chunk holding a VP8
//! keyframe: the frame is converted to YUV 4:2:0 and coded by
//! oxmpeg-encoder-vp8. Alpha in lossy mode needs an `ALPH` chunk, which
//! is not implemented yet, so non-opaque input is rejected there while
//! lossless keeps carrying alpha.
//! LGPL-2.1-or-later, same as FFmpeg.

use std::collections::{HashMap, VecDeque};

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::options::CodecOptions;
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use vp8_native::Vp8Encoder;

use crate::vp8l::LZ77_DISTANCE_OFFSETS;

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const MAX_MATCH: usize = 4096;
const MIN_MATCH: usize = 3;
/// How many earlier occurrences of the same pixel the matcher inspects
/// per position. libwebp bounds its hash-chain search the same way:
/// the newest occurrence is often a short match while an older one
/// starts a long repeated run.
const MAX_CHAIN: usize = 128;
/// Stop walking the chain once a match this long is found: searching
/// further costs more than the match can save.
const GOOD_MATCH: usize = 256;
/// Largest linear pixel distance a VP8L distance code can express:
/// the distance value is capped at 2^20 (prefix 39) and long distances
/// store `distance + 120`.
const MAX_DISTANCE: u32 = (1 << 20) - 120;
/// Colour-cache hash multiplier, verbatim from the decoder
/// (`CACHE_INDEX_MULTIPLIER` in vp8l.rs / FFmpeg's webp.c).
const CACHE_INDEX_MULTIPLIER: u32 = 0x1E35_A7BD;
/// VP8 quantiser index used when lossy mode is selected without an
/// explicit `qp` or `quality` option.
const DEFAULT_VP8_QP: u8 = 32;

fn cache_index(colour: u32, bits: u32) -> usize {
    (CACHE_INDEX_MULTIPLIER.wrapping_mul(colour) >> (32 - bits)) as usize
}
/// Supported input pixel formats, all converted to packed ARGB here.
pub(crate) const SUPPORTED_PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::Argb,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Abgr,
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Gray8,
];

// ---------------------------------------------------------------------------
// Bit writer (LSB-first fields, MSB-first Huffman codes)
// ---------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u32,
    bit_cnt: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    /// Write `count` bits of `value`, least-significant bit first, as
    /// the VP8L reader (`get_bits`) consumes them.
    fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        let masked = value & ((1u32 << count) - 1);
        self.bit_buf |= masked << self.bit_cnt;
        self.bit_cnt += count;
        while self.bit_cnt >= 8 {
            self.out.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    /// Write a canonical Huffman code most-significant bit first, the
    /// order the VP8L reader accumulates code bits in.
    fn write_code(&mut self, code: u32, len: u8) {
        if len == 0 {
            return;
        }
        let mut reversed = 0u32;
        for i in 0..len {
            reversed = (reversed << 1) | ((code >> i) & 1);
        }
        self.write_bits(reversed, u32::from(len));
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_cnt > 0 {
            self.out.push(self.bit_buf as u8);
        }
        self.out
    }
}

// ---------------------------------------------------------------------------
// Length-limited canonical Huffman codes (package-merge)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PmItem {
    weight: u64,
    counts: Vec<u32>,
}

/// Code lengths of at most `max_len` minimising the weighted path
/// length for `freqs` (package-merge; verified by Kraft equality with
/// a balanced-rank fallback for defensive completeness).
fn limited_code_lengths(freqs: &[u64], max_len: u8) -> Vec<u8> {
    let mut out = vec![0u8; freqs.len()];
    let mut sorted: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] > 0).collect();
    match sorted.len() {
        0 => return out,
        1 => {
            out[sorted[0]] = 1;
            return out;
        }
        2 => {
            out[sorted[0]] = 1;
            out[sorted[1]] = 1;
            return out;
        }
        _ => {}
    }
    sorted.sort_by_key(|&s| (freqs[s], s));
    let n = sorted.len();

    let leaves: Vec<PmItem> = sorted
        .iter()
        .enumerate()
        .map(|(pos, &sym)| {
            let mut counts = vec![0u32; n];
            counts[pos] = 1;
            PmItem {
                weight: freqs[sym],
                counts,
            }
        })
        .collect();

    let mut q: Vec<PmItem> = leaves.clone();
    for _ in 0..u32::from(max_len - 1) {
        let mut packages: Vec<PmItem> = Vec::with_capacity(q.len() / 2);
        let mut i = 0;
        while i + 1 < q.len() {
            let mut counts = Vec::with_capacity(n);
            for k in 0..n {
                counts.push(q[i].counts[k] + q[i + 1].counts[k]);
            }
            packages.push(PmItem {
                weight: q[i].weight.saturating_add(q[i + 1].weight),
                counts,
            });
            i += 2;
        }
        // Merge leaves and packages, both weight-sorted; leaves win ties.
        let mut merged: Vec<PmItem> = Vec::with_capacity(leaves.len() + packages.len());
        let (mut li, mut pi) = (0usize, 0usize);
        while li < leaves.len() || pi < packages.len() {
            if pi == packages.len()
                || (li < leaves.len() && leaves[li].weight <= packages[pi].weight)
            {
                merged.push(leaves[li].clone());
                li += 1;
            } else {
                merged.push(packages[pi].clone());
                pi += 1;
            }
        }
        q = merged;
    }

    let mut totals = vec![0u32; n];
    for item in q.iter().take(2 * n - 2) {
        for (k, &c) in item.counts.iter().enumerate() {
            totals[k] += c;
        }
    }
    for (pos, &sym) in sorted.iter().enumerate() {
        let len = totals[pos];
        if len == 0 || len > u32::from(max_len) {
            return balanced_code_lengths(freqs);
        }
        out[sym] = len as u8;
    }
    if !lengths_valid(&out, freqs, max_len) {
        return balanced_code_lengths(freqs);
    }
    out
}

fn lengths_valid(lengths: &[u8], freqs: &[u64], max_len: u8) -> bool {
    let mut kraft: u64 = 0;
    let mut seen = 0usize;
    for (i, &f) in freqs.iter().enumerate() {
        if f > 0 {
            seen += 1;
            let len = lengths[i];
            if len == 0 || len > max_len {
                return false;
            }
            kraft += 1u64 << (max_len - len);
        } else if lengths[i] != 0 {
            return false;
        }
    }
    seen <= 1 || kraft == (1u64 << max_len)
}

/// Complete code with near-equal lengths (shortest lengths to the most
/// frequent symbols). Fallback only.
fn balanced_code_lengths(freqs: &[u64]) -> Vec<u8> {
    let mut out = vec![0u8; freqs.len()];
    let mut order: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] > 0).collect();
    // Most frequent first, symbol order for ties.
    order.sort_by(|&a, &b| freqs[b].cmp(&freqs[a]).then(a.cmp(&b)));
    if order.is_empty() {
        return out;
    }
    if order.len() == 1 {
        out[order[0]] = 1;
        return out;
    }
    let mut multiset: Vec<u8> = vec![1, 1];
    while multiset.len() < order.len() {
        let mut min_idx = 0;
        for i in 1..multiset.len() {
            if multiset[i] < multiset[min_idx] {
                min_idx = i;
            }
        }
        let grown = multiset[min_idx] + 1;
        multiset[min_idx] = grown;
        multiset.push(grown);
    }
    multiset.sort_unstable();
    for (sym, len) in order.iter().zip(multiset.iter()) {
        out[*sym] = *len;
    }
    out
}

struct HuffmanTable {
    codes: Vec<u32>,
    lens: Vec<u8>,
    zero_bits: bool,
}

fn canonical_table(lengths: &[u8]) -> HuffmanTable {
    let nb_codes = lengths.iter().filter(|&&l| l > 0).count();
    let mut codes = vec![0u32; lengths.len()];
    if nb_codes == 1 {
        // Mirrors the decoder's one-symbol special case: no bits read.
        return HuffmanTable {
            codes,
            lens: lengths.to_vec(),
            zero_bits: true,
        };
    }
    let max_len = lengths.iter().copied().max().unwrap_or(0);
    let mut code: u32 = 0;
    for len in 1..=max_len {
        for (sym, &l) in lengths.iter().enumerate() {
            if l == len {
                codes[sym] = code;
                code += 1;
            }
        }
        code <<= 1;
    }
    HuffmanTable {
        codes,
        lens: lengths.to_vec(),
        zero_bits: false,
    }
}

impl HuffmanTable {
    fn emit(&self, w: &mut BitWriter, symbol: usize) {
        if !self.zero_bits {
            w.write_code(self.codes[symbol], self.lens[symbol]);
        }
    }
}

// ---------------------------------------------------------------------------
// Code-length tokens (symbols 0..=18 plus repeat extra bits)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ClToken {
    sym: u16,
    extra: u32,
    extra_bits: u32,
}

fn cl_tokens(lengths: &[u8]) -> Vec<ClToken> {
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < lengths.len() {
        let value = lengths[i];
        let mut run = 1usize;
        while i + run < lengths.len() && lengths[i + run] == value {
            run += 1;
        }
        if value == 0 {
            let mut rem = run as u32;
            while rem >= 11 {
                let mut chunk = rem.min(138);
                let after = rem - chunk;
                if after == 1 || after == 2 {
                    chunk -= 3 - after;
                }
                tokens.push(ClToken {
                    sym: 18,
                    extra: chunk - 11,
                    extra_bits: 7,
                });
                rem -= chunk;
            }
            if rem >= 3 {
                tokens.push(ClToken {
                    sym: 17,
                    extra: rem - 3,
                    extra_bits: 3,
                });
            } else {
                for _ in 0..rem {
                    tokens.push(ClToken {
                        sym: 0,
                        extra: 0,
                        extra_bits: 0,
                    });
                }
            }
        } else {
            tokens.push(ClToken {
                sym: u16::from(value),
                extra: 0,
                extra_bits: 0,
            });
            let mut rem = (run - 1) as u32;
            while rem >= 3 {
                let mut chunk = rem.min(6);
                let after = rem - chunk;
                if after == 1 || after == 2 {
                    if chunk > 3 {
                        chunk -= 3 - after;
                    } else {
                        break;
                    }
                }
                tokens.push(ClToken {
                    sym: 16,
                    extra: chunk - 3,
                    extra_bits: 2,
                });
                rem -= chunk;
            }
            for _ in 0..rem {
                tokens.push(ClToken {
                    sym: u16::from(value),
                    extra: 0,
                    extra_bits: 0,
                });
            }
        }
        i += run;
    }
    tokens
}

// ---------------------------------------------------------------------------
// Huffman group headers
// ---------------------------------------------------------------------------

enum GroupEncoder {
    Simple1,
    Simple2([u16; 2]),
    Normal(HuffmanTable),
}

impl GroupEncoder {
    fn emit(&self, w: &mut BitWriter, symbol: usize) {
        match self {
            GroupEncoder::Simple1 => {}
            GroupEncoder::Simple2(symbols) => {
                let bit = u32::from(u16::try_from(symbol).unwrap_or(0) == symbols[1]);
                w.write_bits(bit, 1);
            }
            GroupEncoder::Normal(table) => table.emit(w, symbol),
        }
    }
}

fn write_simple_first(w: &mut BitWriter, symbol: u32) {
    if symbol <= 1 {
        w.write_bits(0, 1);
        w.write_bits(symbol, 1);
    } else {
        w.write_bits(1, 1);
        w.write_bits(symbol, 8);
    }
}

fn write_group_header(w: &mut BitWriter, freqs: &[u64]) -> GroupEncoder {
    let active: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] > 0).collect();
    if active.is_empty() {
        // Unused group (distance with no matches): one-symbol code.
        w.write_bits(1, 1);
        w.write_bits(0, 1);
        write_simple_first(w, 0);
        return GroupEncoder::Simple1;
    }
    if active.len() == 1 && active[0] <= 255 {
        w.write_bits(1, 1);
        w.write_bits(0, 1);
        write_simple_first(w, active[0] as u32);
        return GroupEncoder::Simple1;
    }
    if active.len() == 2 && active.iter().all(|&s| s <= 255) {
        w.write_bits(1, 1);
        w.write_bits(1, 1);
        write_simple_first(w, active[0] as u32);
        w.write_bits(active[1] as u32, 8);
        return GroupEncoder::Simple2([active[0] as u16, active[1] as u16]);
    }

    let lengths = limited_code_lengths(freqs, 15);
    let tokens = cl_tokens(&lengths);
    let mut cl_freq = [0u64; 19];
    for token in &tokens {
        cl_freq[usize::from(token.sym)] += 1;
    }
    let cl_lengths = limited_code_lengths(&cl_freq, 7);
    let cl_table = canonical_table(&cl_lengths);

    w.write_bits(0, 1);
    let mut num_codes = 4usize;
    for (pos, &slot) in CODE_LENGTH_ORDER.iter().enumerate() {
        if cl_lengths[slot] > 0 {
            num_codes = num_codes.max(pos + 1);
        }
    }
    w.write_bits((num_codes - 4) as u32, 4);
    for &slot in CODE_LENGTH_ORDER.iter().take(num_codes) {
        w.write_bits(u32::from(cl_lengths[slot]), 3);
    }
    w.write_bits(0, 1);
    for token in &tokens {
        cl_table.emit(w, usize::from(token.sym));
        if token.extra_bits > 0 {
            w.write_bits(token.extra, token.extra_bits);
        }
    }
    GroupEncoder::Normal(canonical_table(&lengths))
}

// ---------------------------------------------------------------------------
// Length / distance prefix codes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefixCode {
    code: u32,
    extra: u32,
    extra_bits: u32,
}

/// Inverse of the decoder's prefix ranges: values 1..=4 have no extra
/// bits, larger values use widening extra-bit fields.
fn encode_prefix(value: u32) -> Option<PrefixCode> {
    if value == 0 {
        return None;
    }
    if value <= 4 {
        return Some(PrefixCode {
            code: value - 1,
            extra: 0,
            extra_bits: 0,
        });
    }
    for prefix in 4..40 {
        let extra_bits = (prefix - 2) >> 1;
        let offset = (2 + (prefix & 1)) << extra_bits;
        let end = offset + (1 << extra_bits);
        if value <= end {
            return Some(PrefixCode {
                code: prefix,
                extra: value - offset - 1,
                extra_bits,
            });
        }
    }
    None
}

/// Short-distance table value (`index + 1`) giving linear distance
/// `dist` at this width, first entry wins.
fn short_distance_map(width: u32) -> [Option<u32>; 121] {
    let mut map = [None; 121];
    for (idx, &(xi, yi)) in LZ77_DISTANCE_OFFSETS.iter().enumerate() {
        let linear = xi + yi * i32::try_from(width).unwrap_or(i32::MAX);
        if linear >= 1 && (linear as usize) < map.len() && map[linear as usize].is_none() {
            map[linear as usize] = Some(idx as u32 + 1);
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Pixel tokenisation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum PixelToken {
    Literal(u32),
    Match {
        len_prefix: PrefixCode,
        dist_prefix: PrefixCode,
    },
    /// Colour-cache hit: green-alphabet symbol `280 + slot`.
    Cache(u32),
}

fn pixel_key(argb: &[u8], idx: usize) -> u32 {
    let b = &argb[idx * 4..idx * 4 + 4];
    (u32::from(b[0]) << 24) | (u32::from(b[1]) << 16) | (u32::from(b[2]) << 8) | u32::from(b[3])
}

/// Per-symbol bit costs (Huffman code lengths from a first parsing
/// pass) used by the cost-aware second pass.
struct TokenCosts {
    green: Vec<u8>,
    red: Vec<u8>,
    blue: Vec<u8>,
    alpha: Vec<u8>,
    dist: Vec<u8>,
}

impl TokenCosts {
    /// Code length of `sym`, or the length limit for a symbol the first
    /// pass never used (it can still appear in the second pass).
    fn bits(lengths: &[u8], sym: usize) -> u64 {
        match lengths.get(sym) {
            Some(&len) if len > 0 => u64::from(len),
            _ => 15,
        }
    }
}

/// Symbol frequencies of a token stream, in the five VP8L alphabets.
fn token_frequencies(tokens: &[PixelToken], argb: &[u8], cache_size: usize) -> [Vec<u64>; 5] {
    let mut freq_g = vec![0u64; 280 + cache_size];
    let mut freq_r = vec![0u64; 256];
    let mut freq_b = vec![0u64; 256];
    let mut freq_a = vec![0u64; 256];
    let mut freq_d = vec![0u64; 40];
    for token in tokens {
        match *token {
            PixelToken::Literal(idx) => {
                let i = idx as usize * 4;
                freq_g[usize::from(argb[i + 2])] += 1;
                freq_r[usize::from(argb[i + 1])] += 1;
                freq_b[usize::from(argb[i + 3])] += 1;
                freq_a[usize::from(argb[i])] += 1;
            }
            PixelToken::Match {
                len_prefix,
                dist_prefix,
            } => {
                freq_g[256 + len_prefix.code as usize] += 1;
                freq_d[dist_prefix.code as usize] += 1;
            }
            PixelToken::Cache(slot) => {
                freq_g[280 + slot as usize] += 1;
            }
        }
    }
    [freq_g, freq_r, freq_b, freq_a, freq_d]
}

fn costs_from_frequencies(freqs: &[Vec<u64>; 5]) -> TokenCosts {
    let lengths = |f: &[u64]| limited_code_lengths(f, 15);
    TokenCosts {
        green: lengths(&freqs[0]),
        red: lengths(&freqs[1]),
        blue: lengths(&freqs[2]),
        alpha: lengths(&freqs[3]),
        dist: lengths(&freqs[4]),
    }
}

/// Colour-cache slot and hit flag for every pixel. The decoder's cache
/// contents do not depend on the parse: inserting a pixel and hitting
/// on it leave the same value in the slot, so one forward pass over
/// every pixel reproduces the decoder state exactly.
fn cache_states(argb: &[u8], cache_bits: u32) -> (Vec<bool>, Vec<u32>) {
    let npix = argb.len() / 4;
    let mut hits = vec![false; npix];
    let mut slots = vec![0u32; npix];
    if cache_bits == 0 {
        return (hits, slots);
    }
    let mut cache = vec![0u32; 1usize << cache_bits];
    for j in 0..npix {
        let key = pixel_key(argb, j);
        let idx = cache_index(key, cache_bits);
        slots[j] = idx as u32;
        hits[j] = cache[idx] == key;
        cache[idx] = key;
    }
    (hits, slots)
}

/// One parse of the pixel stream. `costs` selects the cost-aware
/// decision: a match is kept only when its bit cost beats coding the
/// covered pixels as literals or cache hits. Without it the longest
/// match wins.
fn tokenize_pass(
    argb: &[u8],
    width: u32,
    hits: &[bool],
    slots: &[u32],
    costs: Option<&TokenCosts>,
    max_chain: usize,
) -> Vec<PixelToken> {
    let npix = argb.len() / 4;
    let short_map = short_distance_map(width);
    // Hash chain over pixel values, like libwebp's backward references:
    // `head` holds the most recent position of a value and `prev[p]` the
    // previous occurrence of the same value, so the matcher can inspect
    // older occurrences than just the newest one. Every position is
    // linked in order, so the chain does not depend on the parse.
    let mut head: HashMap<u32, u32> = HashMap::new();
    let mut prev: Vec<u32> = vec![u32::MAX; npix];
    // Prefix sums of the literal/cache-hit cost of each pixel, so the
    // alternative cost of a match span is O(1).
    let cover_prefix: Vec<u64> = match costs {
        Some(c) => {
            let mut pref = Vec::with_capacity(npix + 1);
            let mut acc = 0u64;
            for j in 0..npix {
                let i = j * 4;
                acc += if hits[j] {
                    TokenCosts::bits(&c.green, 280 + slots[j] as usize)
                } else {
                    TokenCosts::bits(&c.green, usize::from(argb[i + 2]))
                        + TokenCosts::bits(&c.red, usize::from(argb[i + 1]))
                        + TokenCosts::bits(&c.blue, usize::from(argb[i + 3]))
                        + TokenCosts::bits(&c.alpha, usize::from(argb[i]))
                };
                pref.push(acc);
            }
            pref.push(acc);
            pref
        }
        None => Vec::new(),
    };
    let mut tokens: Vec<PixelToken> = Vec::new();
    let mut pos = 0usize;
    while pos < npix {
        let key = pixel_key(argb, pos);
        // Link this position into the chain before searching it.
        prev[pos] = head.insert(key, pos as u32).unwrap_or(u32::MAX);
        let max_len = MAX_MATCH.min(npix - pos);
        let mut best_len = 0usize;
        let mut best_dist = 0u32;
        let mut best_gain = 0i64;
        let mut cand = prev[pos];
        let mut tried = 0usize;
        while cand != u32::MAX && tried < max_chain {
            let cand_pos = cand as usize;
            let dist = pos - cand_pos;
            if dist > MAX_DISTANCE as usize {
                break;
            }
            let mut len = 0usize;
            while len < max_len && pixel_key(argb, cand_pos + len) == pixel_key(argb, pos + len) {
                len += 1;
            }
            if len >= MIN_MATCH {
                if let Some(c) = costs {
                    let len_prefix = encode_prefix(len as u32).expect("match length fits prefix");
                    let dist_value = short_map
                        .get(dist)
                        .copied()
                        .flatten()
                        .unwrap_or(dist as u32 + 120);
                    let dist_prefix = encode_prefix(dist_value).expect("distance fits prefix");
                    let match_cost = TokenCosts::bits(&c.green, 256 + len_prefix.code as usize)
                        + u64::from(len_prefix.extra_bits)
                        + TokenCosts::bits(&c.dist, dist_prefix.code as usize)
                        + u64::from(dist_prefix.extra_bits);
                    let gain =
                        (cover_prefix[pos + len] - cover_prefix[pos]) as i64 - match_cost as i64;
                    if gain > best_gain {
                        best_gain = gain;
                        best_len = len;
                        best_dist = dist as u32;
                        if len == max_len || len >= GOOD_MATCH {
                            break;
                        }
                    }
                } else if len > best_len {
                    best_len = len;
                    best_dist = dist as u32;
                    if len == max_len || len >= GOOD_MATCH {
                        break;
                    }
                }
            }
            cand = prev[cand_pos];
            tried += 1;
        }

        if best_len >= MIN_MATCH && (costs.is_none() || best_gain > 0) {
            let len_prefix = encode_prefix(best_len as u32).expect("match length fits prefix");
            let dist_value = short_map
                .get(best_dist as usize)
                .copied()
                .flatten()
                .unwrap_or(best_dist + 120);
            let dist_prefix = encode_prefix(dist_value).expect("distance fits prefix");
            tokens.push(PixelToken::Match {
                len_prefix,
                dist_prefix,
            });
            for j in pos + 1..pos + best_len {
                let k = pixel_key(argb, j);
                prev[j] = head.insert(k, j as u32).unwrap_or(u32::MAX);
            }
            pos += best_len;
        } else if hits[pos] {
            tokens.push(PixelToken::Cache(slots[pos]));
            pos += 1;
        } else {
            tokens.push(PixelToken::Literal(pos as u32));
            pos += 1;
        }
    }
    tokens
}

/// Estimated bit cost of a token stream: Huffman code lengths of its own
/// symbol frequencies plus the length/distance extra bits.
fn estimate_bits(tokens: &[PixelToken], argb: &[u8], cache_size: usize) -> u64 {
    let freqs = token_frequencies(tokens, argb, cache_size);
    let costs = costs_from_frequencies(&freqs);
    let mut bits = 0u64;
    for token in tokens {
        match *token {
            PixelToken::Literal(idx) => {
                let i = idx as usize * 4;
                bits += TokenCosts::bits(&costs.green, usize::from(argb[i + 2]))
                    + TokenCosts::bits(&costs.red, usize::from(argb[i + 1]))
                    + TokenCosts::bits(&costs.blue, usize::from(argb[i + 3]))
                    + TokenCosts::bits(&costs.alpha, usize::from(argb[i]));
            }
            PixelToken::Match {
                len_prefix,
                dist_prefix,
            } => {
                bits += TokenCosts::bits(&costs.green, 256 + len_prefix.code as usize)
                    + u64::from(len_prefix.extra_bits)
                    + TokenCosts::bits(&costs.dist, dist_prefix.code as usize)
                    + u64::from(dist_prefix.extra_bits);
            }
            PixelToken::Cache(slot) => {
                bits += TokenCosts::bits(&costs.green, 280 + slot as usize);
            }
        }
    }
    bits
}

fn tokenize_pixels(argb: &[u8], width: u32, cache_bits: u32) -> Vec<PixelToken> {
    let (hits, slots) = cache_states(argb, cache_bits);
    let single = tokenize_pass(argb, width, &hits, &slots, None, 1);
    if argb.len() / 4 < 64 {
        return single;
    }
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    // Cost-aware parse seeded by the newest-occurrence parse: the chain
    // alone can pick expensive long-distance matches, so the second pass
    // scores every candidate against the literal/cache alternative.
    let costs = costs_from_frequencies(&token_frequencies(&single, argb, cache_size));
    let costed = tokenize_pass(argb, width, &hits, &slots, Some(&costs), MAX_CHAIN);
    // Neither parse wins everywhere (the chain hurts on noisy
    // low-repetition images), so keep whichever stream is estimated
    // cheaper.
    if estimate_bits(&costed, argb, cache_size) < estimate_bits(&single, argb, cache_size) {
        costed
    } else {
        single
    }
}

// ---------------------------------------------------------------------------
// VP8L bitstream
// ---------------------------------------------------------------------------

/// Write one entropy-coded image (primary or a transform sub-image):
/// optional colour cache (bits 0 = off), for the primary image the
/// meta-Huffman bit (always 0 - single group), five Huffman group
/// headers, then the pixel tokens. `argb` is tightly packed at
/// `loop_width` * `height` pixels.
fn write_entropy_image(
    w: &mut BitWriter,
    argb: &[u8],
    loop_width: u32,
    _height: u32,
    cache_bits: u32,
    is_primary: bool,
) {
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let tokens = tokenize_pixels(argb, loop_width, cache_bits);
    let (mut freq_g, mut freq_r, mut freq_b, mut freq_a, mut freq_d) = (
        vec![0u64; 280 + cache_size],
        vec![0u64; 256],
        vec![0u64; 256],
        vec![0u64; 256],
        vec![0u64; 40],
    );
    for token in &tokens {
        match *token {
            PixelToken::Literal(idx) => {
                let i = idx as usize * 4;
                freq_g[usize::from(argb[i + 2])] += 1;
                freq_r[usize::from(argb[i + 1])] += 1;
                freq_b[usize::from(argb[i + 3])] += 1;
                freq_a[usize::from(argb[i])] += 1;
            }
            PixelToken::Match {
                len_prefix,
                dist_prefix,
            } => {
                freq_g[256 + len_prefix.code as usize] += 1;
                freq_d[dist_prefix.code as usize] += 1;
            }
            PixelToken::Cache(slot) => {
                freq_g[280 + slot as usize] += 1;
            }
        }
    }

    if cache_bits > 0 {
        w.write_bits(1, 1);
        w.write_bits(cache_bits, 4);
    } else {
        w.write_bits(0, 1);
    }
    if is_primary {
        w.write_bits(0, 1);
    }
    let enc_g = write_group_header(w, &freq_g);
    let enc_r = write_group_header(w, &freq_r);
    let enc_b = write_group_header(w, &freq_b);
    let enc_a = write_group_header(w, &freq_a);
    let enc_d = write_group_header(w, &freq_d);

    for token in &tokens {
        match *token {
            PixelToken::Literal(idx) => {
                let i = idx as usize * 4;
                enc_g.emit(w, usize::from(argb[i + 2]));
                enc_r.emit(w, usize::from(argb[i + 1]));
                enc_b.emit(w, usize::from(argb[i + 3]));
                enc_a.emit(w, usize::from(argb[i]));
            }
            PixelToken::Match {
                len_prefix,
                dist_prefix,
            } => {
                enc_g.emit(w, 256 + len_prefix.code as usize);
                w.write_bits(len_prefix.extra, len_prefix.extra_bits);
                enc_d.emit(w, dist_prefix.code as usize);
                w.write_bits(dist_prefix.extra, dist_prefix.extra_bits);
            }
            PixelToken::Cache(slot) => {
                enc_g.emit(w, 280 + slot as usize);
            }
        }
    }
}

fn pixels_to_bytes(pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for p in pixels {
        out.extend_from_slice(p);
    }
    out
}

fn signed_byte(v: u8) -> i32 {
    i32::from(v as i8)
}

fn colour_delta(coeff: u8, value: u8) -> i32 {
    (signed_byte(coeff) * signed_byte(value)) >> 5
}

/// Forward subtract-green: R -= G, B -= G (wrapping).
fn subtract_green_forward(pixels: &mut [[u8; 4]]) {
    for p in pixels.iter_mut() {
        p[1] = p[1].wrapping_sub(p[2]);
        p[3] = p[3].wrapping_sub(p[2]);
    }
}

/// Forward colour-indexing. Returns the packed pixels, the packed
/// width and the delta-coded palette sub-image (tightly packed bytes
/// at palette size * 1). Packed pixels follow the spec: alpha 255,
/// red and blue 0, green holding up to 8 indices in its low bits.
/// (packed pixels, packed width, delta-coded palette).
type IndexingResult = (Vec<[u8; 4]>, usize, Vec<[u8; 4]>);

fn colour_indexing_forward(
    pixels: &[[u8; 4]],
    width: usize,
    height: usize,
) -> Option<IndexingResult> {
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut index_of: HashMap<[u8; 4], u16> = HashMap::new();
    for p in pixels {
        if !index_of.contains_key(p) {
            if palette.len() >= 256 {
                return None;
            }
            index_of.insert(*p, palette.len() as u16);
            palette.push(*p);
        }
    }
    let index_size = palette.len();
    let width_bits: usize = if index_size <= 2 {
        3
    } else if index_size <= 4 {
        2
    } else if index_size <= 16 {
        1
    } else {
        0
    };
    let (packed_width, packed) = if width_bits == 0 {
        let packed: Vec<[u8; 4]> = pixels
            .iter()
            .map(|p| [255, 0, index_of[p] as u8, 0])
            .collect();
        (width, packed)
    } else {
        let per_pixel = 1usize << width_bits;
        let pixel_bits = 8u32 >> width_bits;
        let packed_width = width.div_ceil(per_pixel);
        let mut packed = vec![[255u8, 0, 0, 0]; packed_width * height];
        for y in 0..height {
            for x in 0..packed_width {
                let mut green: u8 = 0;
                for k in 0..per_pixel {
                    let sx = x * per_pixel + k;
                    if sx >= width {
                        break;
                    }
                    let idx = index_of[&pixels[y * width + sx]];
                    green |= (idx as u8) << (k as u8 * pixel_bits as u8);
                }
                packed[y * packed_width + x][2] = green;
            }
        }
        (packed_width, packed)
    };
    let mut delta_palette = palette.clone();
    for i in 1..delta_palette.len() {
        let prev = palette[i - 1];
        for c in 0..4 {
            delta_palette[i][c] = palette[i][c].wrapping_sub(prev[c]);
        }
    }
    Some((packed, packed_width, delta_palette))
}

/// Pick the colour coefficient (as a signed byte) minimising the
/// summed absolute signed residual via coarse-to-fine search.
fn best_colour_coeff<F: Fn(i32) -> i64>(cost: F) -> i8 {
    let mut best: i32 = 0;
    let mut best_cost = i64::MAX;
    let mut cand: i32 = -128;
    while cand <= 127 {
        let c = cost(cand);
        if c < best_cost {
            best_cost = c;
            best = cand;
        }
        cand += 16;
    }
    let lo = (best - 15).max(-128);
    let hi = (best + 15).min(127);
    for cand in lo..=hi {
        let c = cost(cand);
        if c < best_cost {
            best_cost = c;
            best = cand;
        }
    }
    best as i8
}

/// Forward colour (cross-colour) transform. Returns the colour
/// sub-image pixels `[255, red_to_blue, green_to_blue, green_to_red]`
/// per tile, matching the decoder's use of cp[1], cp[2], cp[3].
fn colour_transform_forward(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    tile_bits: u8,
) -> Vec<[u8; 4]> {
    let block = 1usize << tile_bits;
    let bw = width.div_ceil(block);
    let bh = height.div_ceil(block);
    let mut image = vec![[0u8; 4]; bw * bh];
    for ty in 0..bh {
        for tx in 0..bw {
            let x0 = tx * block;
            let y0 = ty * block;
            let x1 = (x0 + block).min(width);
            let y1 = (y0 + block).min(height);
            let npix_tile = (x1 - x0) * (y1 - y0);
            let step = if npix_tile > 4096 {
                npix_tile.div_ceil(4096)
            } else {
                1
            };
            let src: &[[u8; 4]] = pixels;
            let sample: Vec<[u8; 4]> = (y0..y1)
                .flat_map(|y| (x0..x1).map(move |x| src[y * width + x]))
                .step_by(step)
                .collect();
            let sad_r = |coeff: i32| -> i64 {
                sample
                    .iter()
                    .map(|p| {
                        let r = p[1].wrapping_sub(colour_delta(coeff as u8, p[2]) as u8);
                        i64::from(signed_byte(r).abs())
                    })
                    .sum()
            };
            let g2r = best_colour_coeff(sad_r);
            let sad_b = |g2b: i32, r2b: i32| -> i64 {
                sample
                    .iter()
                    .map(|p| {
                        let b = p[3]
                            .wrapping_sub(colour_delta(g2b as u8, p[2]) as u8)
                            .wrapping_sub(colour_delta(r2b as u8, p[1]) as u8);
                        i64::from(signed_byte(b).abs())
                    })
                    .sum()
            };
            // Fit red-to-blue first (the decoder applies it to the
            // reconstructed red), then green-to-blue, then iterate
            // once: fitting green first can strand the search far
            // from a strong red-to-blue correlation.
            let mut r2b = best_colour_coeff(|c| sad_b(0, c));
            let mut g2b = best_colour_coeff(|c| sad_b(c, i32::from(r2b)));
            r2b = best_colour_coeff(|c| sad_b(i32::from(g2b), c));
            g2b = best_colour_coeff(|c| sad_b(c, i32::from(r2b)));
            image[ty * bw + tx] = [255, r2b as u8, g2b as u8, g2r as u8];
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = &mut pixels[y * width + x];
                    let (r_orig, g, b) = (p[1], p[2], p[3]);
                    p[1] = r_orig.wrapping_sub(colour_delta(g2r as u8, g) as u8);
                    p[3] = b
                        .wrapping_sub(colour_delta(g2b as u8, g) as u8)
                        .wrapping_sub(colour_delta(r2b as u8, r_orig) as u8);
                }
            }
        }
    }
    image
}

/// Predictor value for a mode, mirroring `inverse_predict` in
/// vp8l.rs exactly (including clamping in modes 12 and 13).
fn predictor_value(mode: u8, p_l: [u8; 4], p_tl: [u8; 4], p_t: [u8; 4], p_tr: [u8; 4]) -> [u8; 4] {
    let avg = |a: u8, b: u8| -> i32 { (i32::from(a) + i32::from(b)) >> 1 };
    let mut out = [0u8; 4];
    match mode {
        0 => return [0xFF, 0, 0, 0],
        1 => return p_l,
        2 => return p_t,
        3 => return p_tr,
        4 => return p_tl,
        5..=10 => {
            for c in 0..4 {
                let v = match mode {
                    5 => (i32::from(p_t[c]) + avg(p_l[c], p_tr[c])) >> 1,
                    6 => avg(p_l[c], p_tl[c]),
                    7 => avg(p_l[c], p_t[c]),
                    8 => avg(p_tl[c], p_t[c]),
                    9 => avg(p_t[c], p_tr[c]),
                    _ => (avg(p_l[c], p_tl[c]) + avg(p_t[c], p_tr[c])) >> 1,
                };
                out[c] = v as u8;
            }
        }
        11 => {
            let diff: i32 = (0..4)
                .map(|c| {
                    let l = i32::from(p_l[c]);
                    let tl = i32::from(p_tl[c]);
                    let t = i32::from(p_t[c]);
                    (l - tl).abs() - (t - tl).abs()
                })
                .sum();
            return if diff <= 0 { p_t } else { p_l };
        }
        12 => {
            for c in 0..4 {
                let v = i32::from(p_l[c]) + i32::from(p_t[c]) - i32::from(p_tl[c]);
                out[c] = v.clamp(0, 255) as u8;
            }
        }
        13 => {
            for c in 0..4 {
                let d = (i32::from(p_l[c]) + i32::from(p_t[c])) >> 1;
                let v = d + (d - i32::from(p_tl[c])) / 2;
                out[c] = v.clamp(0, 255) as u8;
            }
        }
        _ => return [0; 4],
    }
    out
}

/// Forward predictor transform: residuals against predictions from
/// the already-known (stage-input) neighbours. Returns the predictor
/// sub-image pixels `[255, 0, mode, 0]` per tile.
fn predictor_transform_forward(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    tile_bits: u8,
) -> Vec<[u8; 4]> {
    let block = 1usize << tile_bits;
    let bw = width.div_ceil(block);
    let bh = height.div_ceil(block);
    let src: Vec<[u8; 4]> = pixels.to_vec();
    let neighbours = |x: usize, y: usize| -> ([u8; 4], [u8; 4], [u8; 4], [u8; 4]) {
        let p_l = if x > 0 {
            src[y * width + x - 1]
        } else {
            [0; 4]
        };
        let p_tl = if x > 0 && y > 0 {
            src[(y - 1) * width + x - 1]
        } else {
            [0; 4]
        };
        let p_t = if y > 0 {
            src[(y - 1) * width + x]
        } else {
            [0; 4]
        };
        let p_tr = if x == width - 1 {
            src[y * width]
        } else if y > 0 {
            src[(y - 1) * width + x + 1]
        } else {
            [0; 4]
        };
        (p_l, p_tl, p_t, p_tr)
    };
    let forced_mode = |x: usize, y: usize| -> u8 {
        if x == 0 {
            if y == 0 { 0 } else { 2 }
        } else if y == 0 {
            1
        } else {
            0 // unused marker: use the tile mode
        }
    };
    let mut image = vec![[0u8; 4]; bw * bh];
    for ty in 0..bh {
        for tx in 0..bw {
            let x0 = tx * block;
            let y0 = ty * block;
            let x1 = (x0 + block).min(width);
            let y1 = (y0 + block).min(height);
            let npix_tile = (x1 - x0) * (y1 - y0);
            let step = if npix_tile > 8192 {
                npix_tile.div_ceil(8192)
            } else {
                1
            };
            let mut best_mode: u8 = 0;
            let mut best_cost = i64::MAX;
            for mode in 0..=13u8 {
                let mut cost: i64 = 0;
                let mut seen = 0usize;
                for y in y0..y1 {
                    for x in x0..x1 {
                        seen += 1;
                        if !seen.is_multiple_of(step) && step > 1 {
                            continue;
                        }
                        let m = if x == 0 || y == 0 {
                            forced_mode(x, y)
                        } else {
                            mode
                        };
                        let (p_l, p_tl, p_t, p_tr) = neighbours(x, y);
                        let pred = predictor_value(m, p_l, p_tl, p_t, p_tr);
                        let orig = src[y * width + x];
                        for c in 0..4 {
                            cost += i64::from(signed_byte(orig[c].wrapping_sub(pred[c])).abs());
                        }
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = mode;
                }
            }
            image[ty * bw + tx] = [255, 0, best_mode, 0];
            for y in y0..y1 {
                for x in x0..x1 {
                    let m = if x == 0 || y == 0 {
                        forced_mode(x, y)
                    } else {
                        best_mode
                    };
                    let (p_l, p_tl, p_t, p_tr) = neighbours(x, y);
                    let pred = predictor_value(m, p_l, p_tl, p_t, p_tr);
                    let orig = src[y * width + x];
                    let px = &mut pixels[y * width + x];
                    for c in 0..4 {
                        px[c] = orig[c].wrapping_sub(pred[c]);
                    }
                }
            }
        }
    }
    image
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct EncodeConfig {
    indexing: bool,
    subtract_green: bool,
    colour_bits: Option<u8>,
    predictor_bits: Option<u8>,
    cache_bits: u32,
}

impl EncodeConfig {
    const BASE: Self = EncodeConfig {
        indexing: false,
        subtract_green: false,
        colour_bits: None,
        predictor_bits: None,
        cache_bits: 0,
    };
}

/// Encode with one explicit transform configuration. Forward order
/// is the stream order: indexing, subtract-green, colour, predictor.
fn encode_with_config(argb: &[u8], width: u32, height: u32, cfg: EncodeConfig) -> Result<Vec<u8>> {
    let (w_us, h_us) = (width as usize, height as usize);
    let mut pixels: Vec<[u8; 4]> = argb
        .chunks_exact(4)
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect();
    let mut cur_width = w_us;
    let mut palette_delta: Option<Vec<[u8; 4]>> = None;
    if cfg.indexing {
        let (packed, packed_width, delta) =
            colour_indexing_forward(&pixels, w_us, h_us).ok_or(Error::InvalidArgument)?;
        pixels = packed;
        cur_width = packed_width;
        palette_delta = Some(delta);
    }
    if cfg.subtract_green {
        subtract_green_forward(&mut pixels);
    }
    let colour_image = cfg.colour_bits.map(|bits| {
        let img = colour_transform_forward(&mut pixels, cur_width, h_us, bits);
        (bits, img)
    });
    let predictor_image = cfg.predictor_bits.map(|bits| {
        let img = predictor_transform_forward(&mut pixels, cur_width, h_us, bits);
        (bits, img)
    });

    let has_alpha = argb.chunks_exact(4).any(|p| p[0] != 255);
    let mut w = BitWriter::new();
    w.write_bits(0x2f, 8);
    w.write_bits(width - 1, 14);
    w.write_bits(height - 1, 14);
    w.write_bits(u32::from(has_alpha), 1);
    w.write_bits(0, 3);
    if let Some(delta) = &palette_delta {
        w.write_bits(1, 1);
        w.write_bits(3, 2);
        w.write_bits((delta.len() - 1) as u32, 8);
        let bytes = pixels_to_bytes(delta);
        write_entropy_image(&mut w, &bytes, delta.len() as u32, 1, 0, false);
    }
    if cfg.subtract_green {
        w.write_bits(1, 1);
        w.write_bits(2, 2);
    }
    if let Some((bits, img)) = &colour_image {
        let block = 1usize << bits;
        let bw = (cur_width.div_ceil(block)) as u32;
        let bh = (h_us.div_ceil(block)) as u32;
        w.write_bits(1, 1);
        w.write_bits(1, 2);
        w.write_bits(u32::from(bits - 2), 3);
        let bytes = pixels_to_bytes(img);
        write_entropy_image(&mut w, &bytes, bw, bh, 0, false);
    }
    if let Some((bits, img)) = &predictor_image {
        let block = 1usize << bits;
        let bw = (cur_width.div_ceil(block)) as u32;
        let bh = (h_us.div_ceil(block)) as u32;
        w.write_bits(1, 1);
        w.write_bits(0, 2);
        w.write_bits(u32::from(bits - 2), 3);
        let bytes = pixels_to_bytes(img);
        write_entropy_image(&mut w, &bytes, bw, bh, 0, false);
    }
    w.write_bits(0, 1);

    let primary = pixels_to_bytes(&pixels);
    write_entropy_image(
        &mut w,
        &primary,
        cur_width as u32,
        height,
        cfg.cache_bits,
        true,
    );
    Ok(w.finish())
}

/// Distinct tile-size bit widths worth trying for a `w` x `h` loop
/// image: the preferred set plus a one-tile size, deduplicated by
/// the resulting tile grid.
fn tile_bits_candidates(w: usize, h: usize, preferred: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let one_tile = (2..=9u8).find(|&b| (1usize << b) >= w.max(h)).unwrap_or(9);
    let mut all: Vec<u8> = preferred.to_vec();
    all.push(one_tile);
    for b in all {
        let block = 1usize << b;
        let grid = (w.div_ceil(block), h.div_ceil(block));
        let dup = out.iter().any(|&o| {
            let ob = 1usize << o;
            (w.div_ceil(ob), h.div_ceil(ob)) == grid
        });
        if !dup {
            out.push(b);
        }
    }
    out
}

/// Encode `argb` with every candidate configuration and keep the
/// smallest result. Combos of indexing with packed pixels
/// (16 or fewer palette entries, so the loop width shrinks) are
/// not combined with the predictor or colour transforms: the
/// decoder's top-right neighbour then reads past the packed row,
/// which libwebp-conformant files must not rely on.
fn encode_best(argb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w_us, h_us) = (width as usize, height as usize);
    let npix = w_us * h_us;
    let large = npix > 262_144;
    let mut best: Option<Vec<u8>> = None;
    let consider = |cfg: EncodeConfig, best: &mut Option<Vec<u8>>| {
        if let Ok(encoded) = encode_with_config(argb, width, height, cfg)
            && best.as_ref().is_none_or(|b| encoded.len() < b.len())
        {
            *best = Some(encoded);
        }
    };
    let mut best_cfg = EncodeConfig::BASE;
    let try_cfg = |cfg: EncodeConfig, best: &mut Option<Vec<u8>>, best_cfg: &mut EncodeConfig| {
        let before = best.as_ref().map(|b: &Vec<u8>| b.len());
        consider(cfg, best);
        if best.as_ref().map(|b| b.len()) != before {
            *best_cfg = cfg;
        }
    };

    try_cfg(EncodeConfig::BASE, &mut best, &mut best_cfg);

    // Colour-indexing candidate (only when the palette fits).
    let indexing = colour_indexing_forward(
        &argb
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect::<Vec<_>>(),
        w_us,
        h_us,
    );
    let index_size = indexing.as_ref().map(|(_, _, d)| d.len());
    if indexing.is_some() {
        try_cfg(
            EncodeConfig {
                indexing: true,
                ..EncodeConfig::BASE
            },
            &mut best,
            &mut best_cfg,
        );
    }

    let pred_tiles = tile_bits_candidates(w_us, h_us, if large { &[4] } else { &[2, 4] });
    let colour_tiles = tile_bits_candidates(w_us, h_us, if large { &[4] } else { &[3, 4] });
    let subgreen_cfg = EncodeConfig {
        subtract_green: true,
        ..EncodeConfig::BASE
    };
    try_cfg(subgreen_cfg, &mut best, &mut best_cfg);
    let mut best_colour_bits: Option<u8> = None;
    let mut best_colour_len = usize::MAX;
    for &bits in &colour_tiles {
        let cfg = EncodeConfig {
            colour_bits: Some(bits),
            ..EncodeConfig::BASE
        };
        if let Ok(enc) = encode_with_config(argb, width, height, cfg) {
            if enc.len() < best_colour_len {
                best_colour_len = enc.len();
                best_colour_bits = Some(bits);
            }
            if best.as_ref().is_none_or(|b| enc.len() < b.len()) {
                best_cfg = cfg;
                best = Some(enc);
            }
        }
    }
    for &bits in &pred_tiles {
        try_cfg(
            EncodeConfig {
                predictor_bits: Some(bits),
                ..EncodeConfig::BASE
            },
            &mut best,
            &mut best_cfg,
        );
    }
    // Combinations of the cheap transforms with the predictor.
    for &bits in &pred_tiles {
        try_cfg(
            EncodeConfig {
                subtract_green: true,
                predictor_bits: Some(bits),
                ..EncodeConfig::BASE
            },
            &mut best,
            &mut best_cfg,
        );
    }
    if let Some(cbits) = best_colour_bits {
        try_cfg(
            EncodeConfig {
                subtract_green: true,
                colour_bits: Some(cbits),
                ..EncodeConfig::BASE
            },
            &mut best,
            &mut best_cfg,
        );
        for &bits in &pred_tiles {
            try_cfg(
                EncodeConfig {
                    colour_bits: Some(cbits),
                    predictor_bits: Some(bits),
                    ..EncodeConfig::BASE
                },
                &mut best,
                &mut best_cfg,
            );
            try_cfg(
                EncodeConfig {
                    subtract_green: true,
                    colour_bits: Some(cbits),
                    predictor_bits: Some(bits),
                    ..EncodeConfig::BASE
                },
                &mut best,
                &mut best_cfg,
            );
        }
    }
    // Indexing with a full-width loop (>16 entries) may still gain
    // from a predictor over the index image.
    if index_size.is_some_and(|n| n > 16) {
        for &bits in &pred_tiles {
            try_cfg(
                EncodeConfig {
                    indexing: true,
                    predictor_bits: Some(bits),
                    ..EncodeConfig::BASE
                },
                &mut best,
                &mut best_cfg,
            );
        }
    }
    // Colour cache on top of whatever won so far, and on the plain
    // configuration (the cache works on different pixel values
    // before transforms, so it can win there even when a transform
    // won without it).
    if npix >= 64 {
        let bases = [best_cfg, EncodeConfig::BASE];
        for base in bases {
            for &cache_bits in &[4u32, 6, 8, 10] {
                if large && cache_bits != 8 {
                    continue;
                }
                try_cfg(
                    EncodeConfig { cache_bits, ..base },
                    &mut best,
                    &mut best_cfg,
                );
            }
        }
    }
    best.unwrap_or_default()
}

/// Encode packed ARGB pixels (A, R, G, B per pixel) as a `VP8L` chunk
/// payload, signature byte included.
pub fn encode_lossless(argb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(
            Error::InvalidArgument.with_context("webp: VP8L dimensions must be in 1..=16384")
        );
    }
    let npix = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::InvalidArgument)?;
    if argb.len() != npix.checked_mul(4).ok_or(Error::InvalidArgument)? {
        return Err(
            Error::InvalidArgument.with_context("webp: ARGB buffer size does not match dimensions")
        );
    }
    Ok(encode_best(argb, width, height))
}

/// Wrap a VP8L chunk payload in a complete RIFF/WEBP file.
pub fn wrap_webp_lossless(vp8l_payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(vp8l_payload.len() + 8);
    chunk.extend_from_slice(b"VP8L");
    chunk.extend_from_slice(&(vp8l_payload.len() as u32).to_le_bytes());
    chunk.extend_from_slice(vp8l_payload);
    if vp8l_payload.len() % 2 == 1 {
        chunk.push(0);
    }
    let mut out = Vec::with_capacity(chunk.len() + 12);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((chunk.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&chunk);
    out
}

// ---------------------------------------------------------------------------
// Frame conversion and the Encoder trait
// ---------------------------------------------------------------------------

fn bytes_per_pixel(format: PixelFormat) -> Result<usize> {
    match format {
        PixelFormat::Argb | PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Abgr => Ok(4),
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => Ok(3),
        PixelFormat::Gray8 => Ok(1),
        _ => Err(Error::InvalidArgument.with_context("webp: unsupported pixel format")),
    }
}

fn frame_to_argb(frame: &Frame) -> Result<(Vec<u8>, u32, u32)> {
    let video = frame.video().ok_or(Error::InvalidArgument)?;
    let (width, height, format) = (video.width, video.height, video.format);
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument);
    }
    let bpp = bytes_per_pixel(format)?;
    let plane = video.planes.first().ok_or(Error::InvalidArgument)?;
    let data = plane.buffer.data();
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or(Error::InvalidArgument)?;
    if plane.linesize < row_bytes || plane.offset > data.len() {
        return Err(Error::InvalidArgument);
    }
    let needed = plane
        .offset
        .checked_add(
            (height as usize - 1)
                .checked_mul(plane.linesize)
                .ok_or(Error::InvalidArgument)?,
        )
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or(Error::InvalidArgument)?;
    if needed > data.len() {
        return Err(Error::InvalidArgument);
    }
    let npix = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::InvalidArgument)?;
    let mut argb: Vec<u8> = Vec::with_capacity(npix * 4);
    for y in 0..height as usize {
        let row_start = plane.offset + y * plane.linesize;
        let row = &data[row_start..row_start + row_bytes];
        for px in row.chunks_exact(bpp) {
            let pixel: [u8; 4] = match format {
                PixelFormat::Argb => [px[0], px[1], px[2], px[3]],
                PixelFormat::Rgba => [px[3], px[0], px[1], px[2]],
                PixelFormat::Bgra => [px[3], px[2], px[1], px[0]],
                PixelFormat::Abgr => [px[0], px[3], px[2], px[1]],
                PixelFormat::Rgb24 => [255, px[0], px[1], px[2]],
                PixelFormat::Bgr24 => [255, px[2], px[1], px[0]],
                PixelFormat::Gray8 => [255, px[0], px[0], px[0]],
                _ => return Err(Error::InvalidArgument),
            };
            argb.extend_from_slice(&pixel);
        }
    }
    Ok((argb, width, height))
}

/// BT.601 limited-range RGB to YUV, the fixed-point matrix the WebP
/// decoder's animation helpers use (`argb_to_yuva` in anim.rs).
fn rgb_to_yuv(r: i32, g: i32, b: i32) -> (u8, u8, u8) {
    let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (
        y.clamp(0, 255) as u8,
        u.clamp(0, 255) as u8,
        v.clamp(0, 255) as u8,
    )
}

/// Convert packed ARGB pixels (A, R, G, B) to a YUV 4:2:0 frame for the
/// VP8 encoder. Chroma is the average of each 2x2 RGB block (edge
/// pixels repeated for odd sizes). VP8 has no alpha channel, so anything
/// but fully opaque input is refused: carrying alpha would need an
/// `ALPH` chunk.
fn argb_to_yuv420p(argb: &[u8], width: u32, height: u32) -> Result<Frame> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument);
    }
    let (w, h) = (width as usize, height as usize);
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Error::InvalidArgument)?;
    if argb.len() != expected {
        return Err(
            Error::InvalidArgument.with_context("webp: ARGB buffer size does not match dimensions")
        );
    }
    if argb.chunks_exact(4).any(|px| px[0] != 255) {
        return Err(Error::InvalidArgument.with_context(
            "webp: lossy encoding does not support alpha yet (ALPH chunk not implemented); use lossless",
        ));
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut y_plane = vec![0u8; w * h];
    let mut u_plane = vec![0u8; cw * ch];
    let mut v_plane = vec![0u8; cw * ch];
    for yy in 0..h {
        for xx in 0..w {
            let at = (yy * w + xx) * 4;
            let (y, _, _) = rgb_to_yuv(
                i32::from(argb[at + 1]),
                i32::from(argb[at + 2]),
                i32::from(argb[at + 3]),
            );
            y_plane[yy * w + xx] = y;
        }
    }
    for cy in 0..ch {
        for cx in 0..cw {
            let (mut r, mut g, mut b, mut n) = (0u32, 0u32, 0u32, 0u32);
            for dy in 0..2 {
                for dx in 0..2 {
                    let x = (cx * 2 + dx).min(w - 1);
                    let y = (cy * 2 + dy).min(h - 1);
                    let at = (y * w + x) * 4;
                    r += u32::from(argb[at + 1]);
                    g += u32::from(argb[at + 2]);
                    b += u32::from(argb[at + 3]);
                    n += 1;
                }
            }
            let (_, u, v) = rgb_to_yuv((r / n) as i32, (g / n) as i32, (b / n) as i32);
            u_plane[cy * cw + cx] = u;
            v_plane[cy * cw + cx] = v;
        }
    }
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    if let FrameData::Video(video) = &mut frame.data {
        for (data, linesize) in [(y_plane, w), (u_plane, cw), (v_plane, cw)] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize,
            });
        }
    }
    Ok(frame)
}

/// Convert any supported input frame to YUV 4:2:0, passing YUV 4:2:0
/// through unchanged.
fn frame_to_yuv420p(frame: &Frame) -> Result<Frame> {
    let video = frame.video().ok_or(Error::InvalidArgument)?;
    if video.format == PixelFormat::Yuv420p {
        return Ok(frame.clone());
    }
    let (argb, width, height) = frame_to_argb(frame)?;
    let mut out = argb_to_yuv420p(&argb, width, height)?;
    out.pts = frame.pts;
    out.pkt_dts = frame.pkt_dts;
    out.best_effort_timestamp = frame.best_effort_timestamp;
    out.duration = frame.duration;
    out.time_base = frame.time_base;
    Ok(out)
}

/// Wrap a VP8 keyframe payload in a `VP8 ` RIFF chunk (fourcc, size,
/// payload, even-size pad). The WebP muxer copies framed chunks through
/// unchanged.
fn wrap_vp8_chunk(payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(payload.len() + 9);
    chunk.extend_from_slice(b"VP8 ");
    chunk.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    chunk.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        chunk.push(0);
    }
    chunk
}

/// Parse a boolean codec option, rejecting values the FFmpeg parser
/// would not accept.
fn option_bool(options: &CodecOptions, key: &str) -> Result<Option<bool>> {
    match options.get(key) {
        None => Ok(None),
        Some(raw) => match raw.trim() {
            "1" | "true" | "yes" => Ok(Some(true)),
            "0" | "false" | "no" => Ok(Some(false)),
            _ => Err(Error::InvalidArgument.with_context(format!(
                "webp: invalid {key} value '{raw}' (expected 0 or 1)"
            ))),
        },
    }
}

/// Resolve the requested quality (0..=100) from `quality`, then the
/// FFmpeg-style qscale keys. `None` means no quality was requested.
fn quality_option(options: &CodecOptions) -> Result<Option<u8>> {
    let raw = match options.get("quality") {
        Some(raw) => raw,
        None => match options.get("q:v").or_else(|| options.get("qscale")) {
            Some(raw) => raw,
            None => return Ok(None),
        },
    };
    let value: f64 = raw.trim().parse().map_err(|_| {
        Error::InvalidArgument.with_context(format!("webp: invalid quality '{raw}'"))
    })?;
    if !(0.0..=100.0).contains(&value) {
        return Err(Error::InvalidArgument
            .with_context(format!("webp: quality {value} is outside 0..=100")));
    }
    Ok(Some(value.round() as u8))
}

/// VP8 quantiser from an explicit `qp` option, or the default.
fn resolve_qp(options: &CodecOptions) -> Result<u8> {
    let Some(raw) = options.get("qp") else {
        return Ok(DEFAULT_VP8_QP);
    };
    let qp: i64 = raw
        .trim()
        .parse()
        .map_err(|_| Error::InvalidArgument.with_context(format!("webp: invalid qp '{raw}'")))?;
    u8::try_from(qp).ok().filter(|&q| q <= 127).ok_or_else(|| {
        Error::InvalidArgument.with_context(format!("webp: qp {qp} is outside 0..=127"))
    })
}

/// Resolve the coding mode and VP8 quantiser from builder options.
///
/// Lossless stays the default. An explicit `lossless` option wins;
/// otherwise a quality below 100 selects lossy (100 maps to lossless,
/// as WebP's lossless mode is the only way to hit the top of the scale).
/// Quality is mapped linearly onto the VP8 quantiser: 99 -> 1, 0 -> 127.
fn resolve_mode(options: &CodecOptions) -> Result<(bool, u8)> {
    if let Some(lossless) = option_bool(options, "lossless")? {
        return if lossless {
            Ok((false, DEFAULT_VP8_QP))
        } else {
            Ok((true, resolve_qp(options)?))
        };
    }
    if let Some(quality) = quality_option(options)? {
        if quality >= 100 {
            return Ok((false, DEFAULT_VP8_QP));
        }
        let qp = ((100 - u32::from(quality)) * 127 / 100) as u8;
        return Ok((true, qp));
    }
    // A bare qp/crf still asks for the lossy quantiser it names.
    if options.get("qp").is_some() || options.get("crf").is_some() {
        return Ok((true, resolve_qp(options)?));
    }
    Ok((false, DEFAULT_VP8_QP))
}

/// Native WebP still-image encoder (lossless VP8L and lossy VP8).
pub struct WebpEncoder {
    width: u32,
    height: u32,
    pending: VecDeque<Frame>,
    draining: bool,
    /// Lossy mode: the VP8 encoder doing the actual coding, `None` for
    /// the default lossless path.
    vp8: Option<Vp8Encoder>,
}

impl WebpEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        let (lossy, qp) = resolve_mode(&builder.options)?;
        let format_ok = builder.pixel_format == PixelFormat::None
            || SUPPORTED_PIXEL_FORMATS.contains(&builder.pixel_format)
            || (lossy && builder.pixel_format == PixelFormat::Yuv420p);
        if !format_ok {
            return Err(Error::InvalidArgument);
        }
        let vp8 = if lossy {
            let mut vp8_builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
            vp8_builder.width = builder.width;
            vp8_builder.height = builder.height;
            vp8_builder.pixel_format = PixelFormat::Yuv420p;
            vp8_builder.options.set("qp", qp.to_string());
            Some(Vp8Encoder::new(&vp8_builder)?)
        } else {
            None
        };
        Ok(Self {
            width: builder.width,
            height: builder.height,
            pending: VecDeque::new(),
            draining: false,
            vp8,
        })
    }

    fn check_frame(&self, frame: &Frame) -> Result<()> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        if !(self.vp8.is_some() && video.format == PixelFormat::Yuv420p) {
            bytes_per_pixel(video.format)?;
        }
        if video.width == 0 || video.height == 0 {
            return Err(Error::InvalidArgument);
        }
        if self.width != 0 && self.width != video.width {
            return Err(Error::InvalidArgument);
        }
        if self.height != 0 && self.height != video.height {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        if let Some(vp8) = self.vp8.as_mut() {
            let yuv = frame_to_yuv420p(frame)?;
            vp8.send_frame(Some(&yuv))?;
            let packet = vp8.receive_packet()?;
            return Ok(wrap_vp8_chunk(packet.data.data()));
        }
        let (argb, width, height) = frame_to_argb(frame)?;
        encode_lossless(&argb, width, height)
    }
}

impl Encoder for WebpEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                self.check_frame(frame)?;
                self.pending.push_back(frame.clone());
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        let Some(frame) = self.pending.pop_front() else {
            return if self.draining {
                Err(Error::Eof)
            } else {
                Err(Error::Again)
            };
        };
        let data = self.encode_frame(&frame)?;
        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

struct WebpEncoderFactory;

impl EncoderFactory for WebpEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Webp,
            name: "webp",
            long_name: "WebP image encoder (lossless VP8L and lossy VP8, native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY
                .union(CodecProperties::LOSSY)
                .union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[],
            supported_pixel_formats: SUPPORTED_PIXEL_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(WebpEncoder::new(&builder)?))
    }
}

inventory::submit!(&WebpEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;

    fn roundtrip(argb: &[u8], width: u32, height: u32) {
        let encoded = encode_lossless(argb, width, height).unwrap();
        let decoded = crate::vp8l::decode_lossless(&encoded).unwrap();
        assert_eq!((decoded.width, decoded.height), (width, height));
        assert_eq!(decoded.argb, argb);
        let file = wrap_webp_lossless(&encoded);
        let parsed = crate::container::parse(&file).unwrap();
        assert_eq!(parsed.vp8l, Some(&encoded[..]));
    }

    fn pseudo_random_pixels(w: u32, h: u32, alpha_varied: bool) -> Vec<u8> {
        let mut state: u32 = 0x1234_5678;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut out = Vec::new();
        for _ in 0..w * h {
            let v = next();
            let a = if alpha_varied { (v >> 24) as u8 } else { 255 };
            out.extend_from_slice(&[a, (v >> 16) as u8, (v >> 8) as u8, v as u8]);
        }
        out
    }

    #[test]
    fn roundtrips_1x1_and_odd_sizes() {
        roundtrip(&[255, 10, 20, 30], 1, 1);
        roundtrip(&[128, 10, 20, 30], 1, 1);
        roundtrip(&[0, 0, 0, 0], 1, 1);
        let mut odd = Vec::new();
        for y in 0..7u32 {
            for x in 0..13u32 {
                odd.extend_from_slice(&[
                    (x * 37 + y * 11) as u8,
                    (x * 19) as u8,
                    (y * 29 + x) as u8,
                    (255 - x * 13 - y * 7) as u8,
                ]);
            }
        }
        roundtrip(&odd, 13, 7);
    }

    #[test]
    fn roundtrips_solid_gradient_pattern_and_noise() {
        let mut solid = Vec::new();
        for _ in 0..64 * 64 {
            solid.extend_from_slice(&[200, 30, 90, 140]);
        }
        roundtrip(&solid, 64, 64);

        let mut gradient = Vec::new();
        for y in 0..48u32 {
            for x in 0..64u32 {
                gradient.extend_from_slice(&[
                    255,
                    (x * 4) as u8,
                    (y * 5) as u8,
                    ((x + y) * 2) as u8,
                ]);
            }
        }
        roundtrip(&gradient, 64, 48);

        let mut checker = Vec::new();
        for y in 0..31u32 {
            for x in 0..33u32 {
                let v = if (x + y) % 2 == 0 { 10 } else { 240 };
                checker.extend_from_slice(&[255 - v, v, 255 - v, v]);
            }
        }
        roundtrip(&checker, 33, 31);

        roundtrip(&pseudo_random_pixels(63, 41, false), 63, 41);
        roundtrip(&pseudo_random_pixels(32, 32, true), 32, 32);

        let mut gray = Vec::new();
        for i in 0..100u32 {
            let g = (i * 255 / 99) as u8;
            gray.extend_from_slice(&[255, g, g, g]);
        }
        roundtrip(&gray, 100, 1);
    }

    #[test]
    fn prefix_codes_invert_decoder_formula() {
        let decode = |prefix: u32, extra: u32| -> u32 {
            if prefix < 4 {
                prefix + 1
            } else {
                let extra_bits = (prefix - 2) >> 1;
                let offset = (2 + (prefix & 1)) << extra_bits;
                offset + extra + 1
            }
        };
        for value in 1..=4096u32 {
            let p = encode_prefix(value).unwrap();
            assert_eq!(decode(p.code, p.extra), value);
        }
        for value in [1u32, 4, 5, 120, 121, 1000, 100_000, 1_048_576] {
            let p = encode_prefix(value).unwrap();
            assert_eq!(decode(p.code, p.extra), value);
        }
        assert!(encode_prefix(0).is_none());
        assert!(encode_prefix(1_048_577).is_none());
    }

    #[test]
    fn limited_lengths_satisfy_kraft() {
        let mut fib = vec![0u64; 32];
        let (mut a, mut b) = (1u64, 1u64);
        for slot in fib.iter_mut().take(20) {
            *slot = a;
            let nxt = a + b;
            a = b;
            b = nxt;
        }
        let lengths = limited_code_lengths(&fib, 15);
        assert!(lengths_valid(&lengths, &fib, 15), "{lengths:?}");
        let cl = limited_code_lengths(&fib[..19], 7);
        assert!(lengths_valid(&cl, &fib[..19], 7), "{cl:?}");
        let freqs: Vec<u64> = (0..256u64).map(|i| i * i % 97 + 1).collect();
        let lengths = limited_code_lengths(&freqs, 15);
        assert!(lengths_valid(&lengths, &freqs, 15));
    }

    #[test]
    fn encoder_trait_converts_formats() {
        use oxmpeg_core::frame::FrameData as FD;
        let cases: Vec<(PixelFormat, Vec<u8>, Vec<u8>)> = vec![
            (
                PixelFormat::Rgba,
                vec![10, 20, 30, 40, 50, 60, 70, 80],
                vec![40, 10, 20, 30, 80, 50, 60, 70],
            ),
            (
                PixelFormat::Rgb24,
                vec![10, 20, 30, 50, 60, 70],
                vec![255, 10, 20, 30, 255, 50, 60, 70],
            ),
            (
                PixelFormat::Gray8,
                vec![9, 200],
                vec![255, 9, 9, 9, 255, 200, 200, 200],
            ),
            (
                PixelFormat::Bgra,
                vec![30, 20, 10, 40, 70, 60, 50, 80],
                vec![40, 10, 20, 30, 80, 50, 60, 70],
            ),
        ];
        for (format, src, expected_argb) in cases {
            let (w, h) = (2u32, 1u32);
            let mut frame = Frame::new_video(w, h, format);
            let linesize = src.len();
            if let FD::Video(video) = &mut frame.data {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(&src),
                    offset: 0,
                    linesize,
                });
            }
            let mut builder = EncoderBuilder::new(CodecId::Webp, MediaType::Video);
            builder.width = w;
            builder.height = h;
            builder.pixel_format = format;
            let mut enc = WebpEncoder::new(&builder).unwrap();
            enc.send_frame(Some(&frame)).unwrap();
            let packet = enc.receive_packet().unwrap();
            let decoded = crate::vp8l::decode_lossless(packet.data.data()).unwrap();
            assert_eq!(decoded.argb, expected_argb, "format {format:?}");
        }
    }

    #[test]
    fn transform_configs_roundtrip_exactly() {
        // One image exercising every transform: smooth gradients
        // with a few repeated colours and varying alpha.
        let mut argb = Vec::new();
        for y in 0..31u32 {
            for x in 0..33u32 {
                argb.extend_from_slice(&[
                    (x * 8 + y) as u8,
                    (x * 3 + y * 2) as u8,
                    (y * 7) as u8,
                    ((x + y) * 3) as u8,
                ]);
            }
        }
        let configs = [
            EncodeConfig {
                indexing: true,
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                subtract_green: true,
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                colour_bits: Some(4),
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                colour_bits: Some(9),
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                predictor_bits: Some(2),
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                predictor_bits: Some(9),
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                subtract_green: true,
                colour_bits: Some(9),
                predictor_bits: Some(9),
                ..EncodeConfig::BASE
            },
            EncodeConfig {
                cache_bits: 8,
                ..EncodeConfig::BASE
            },
        ];
        for cfg in configs {
            if let Ok(encoded) = encode_with_config(&argb, 33, 31, cfg) {
                let decoded = crate::vp8l::decode_lossless(&encoded).unwrap();
                assert_eq!(decoded.argb, argb, "config {cfg:?}");
            }
        }
        // Packed-palette path (2 colours) and unpadded palette path.
        let mut checker = Vec::new();
        for y in 0..17u32 {
            for x in 0..19u32 {
                let v = if (x + y) % 2 == 0 { 10u8 } else { 240u8 };
                checker.extend_from_slice(&[255 - v, v, 255 - v, v]);
            }
        }
        let encoded = encode_with_config(
            &checker,
            19,
            17,
            EncodeConfig {
                indexing: true,
                ..EncodeConfig::BASE
            },
        )
        .unwrap();
        assert_eq!(
            crate::vp8l::decode_lossless(&encoded).unwrap().argb,
            checker
        );

        // Unpacked palette path (32 entries, loop width unchanged).
        let mut pal = Vec::new();
        for y in 0..20u32 {
            for x in 0..25u32 {
                let idx = ((x + y * 3) % 32) as u8;
                pal.extend_from_slice(&[255, idx * 8, idx * 4, 200 - idx * 5]);
            }
        }
        let encoded = encode_with_config(
            &pal,
            25,
            20,
            EncodeConfig {
                indexing: true,
                ..EncodeConfig::BASE
            },
        )
        .unwrap();
        assert_eq!(crate::vp8l::decode_lossless(&encoded).unwrap().argb, pal);
        let encoded = encode_with_config(
            &pal,
            25,
            20,
            EncodeConfig {
                indexing: true,
                predictor_bits: Some(9),
                ..EncodeConfig::BASE
            },
        )
        .unwrap();
        assert_eq!(crate::vp8l::decode_lossless(&encoded).unwrap().argb, pal);

        // Full 256-entry palette boundary.
        let mut full = Vec::new();
        for i in 0..256u32 {
            full.extend_from_slice(&[255, i as u8, (i * 3) as u8, 255 - i as u8]);
        }
        let encoded = encode_with_config(
            &full,
            16,
            16,
            EncodeConfig {
                indexing: true,
                ..EncodeConfig::BASE
            },
        )
        .unwrap();
        assert_eq!(crate::vp8l::decode_lossless(&encoded).unwrap().argb, full);
    }

    #[test]
    fn transforms_shrink_gradient_and_palette() {
        let mut gradient = Vec::new();
        for y in 0..48u32 {
            for x in 0..64u32 {
                gradient.extend_from_slice(&[
                    255,
                    (x * 4) as u8,
                    (y * 5) as u8,
                    ((x + y) * 2) as u8,
                ]);
            }
        }
        let base = encode_with_config(&gradient, 64, 48, EncodeConfig::BASE).unwrap();
        let best = encode_lossless(&gradient, 64, 48).unwrap();
        assert!(
            best.len() < 200,
            "predictor should crush a smooth gradient: {} vs base {}",
            best.len(),
            base.len()
        );
        assert_eq!(crate::vp8l::decode_lossless(&best).unwrap().argb, gradient);

        // Independent channels predicted from each other: the colour
        // transform alone must beat the untransformed stream.
        let mut corr = Vec::new();
        let mut st: u32 = 0x4444_5555;
        for _ in 0..48 * 48 {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            let r = (st >> 16) as u8;
            let g = (st >> 8) as u8;
            let b = r.wrapping_add(((st >> 24) & 7) as u8).wrapping_sub(3);
            corr.extend_from_slice(&[255, r, g, b]);
        }
        let colour_best = encode_lossless(&corr, 48, 48).unwrap();
        let corr_base = encode_with_config(&corr, 48, 48, EncodeConfig::BASE).unwrap();
        assert!(
            colour_best.len() + 500 < corr_base.len(),
            "colour decorrelation should pay: {} vs base {}",
            colour_best.len(),
            corr_base.len()
        );
        assert_eq!(
            crate::vp8l::decode_lossless(&colour_best).unwrap().argb,
            corr
        );
    }

    /// Length encoded by a length prefix token, mirroring the decoder.
    fn match_len(p: &PrefixCode) -> usize {
        if p.code < 4 {
            p.code as usize + 1
        } else {
            let off = (2 + (p.code & 1)) << p.extra_bits;
            (off + p.extra + 1) as usize
        }
    }

    /// The hash chain must reach an older occurrence when the newest
    /// occurrence of a pixel only matches briefly.
    #[test]
    fn chain_finds_older_longer_occurrences() {
        let w = 64usize;
        let block: Vec<[u8; 4]> = (0..w)
            .map(|i| [255, (i * 37) as u8, (i * 91) as u8, (i * 53) as u8])
            .collect();
        let mut argb = Vec::new();
        for px in &block {
            argb.extend_from_slice(px);
        }
        // A short block that starts with block[0] but diverges at once:
        // the newest occurrence of block[0] matches only one pixel.
        argb.extend_from_slice(&block[0]);
        argb.extend_from_slice(&[255, 1, 2, 3]);
        argb.extend_from_slice(&[255, 4, 5, 6]);
        for px in &block {
            argb.extend_from_slice(px);
        }
        let (hits, slots) = cache_states(&argb, 0);
        let longest = |tokens: &[PixelToken]| -> usize {
            tokens
                .iter()
                .map(|t| match t {
                    PixelToken::Match { len_prefix, .. } => match_len(len_prefix),
                    _ => 0,
                })
                .max()
                .unwrap_or(0)
        };
        let single = tokenize_pass(&argb, w as u32, &hits, &slots, None, 1);
        let chained = tokenize_pass(&argb, w as u32, &hits, &slots, None, MAX_CHAIN);
        assert_eq!(longest(&single), w - 1, "newest-only should only reach 63");
        assert_eq!(longest(&chained), w, "chain should reach the full block");
        roundtrip(&argb, (argb.len() / 4) as u32, 1);
    }

    // ------------------------------------------------------------------
    // Lossy (VP8) path
    // ------------------------------------------------------------------

    use oxmpeg_codec::decoder::{CodecParameters, Decoder as _};
    use oxmpeg_codec_vp8::decoder::Vp8Decoder;

    /// A smooth ARGB gradient with a uniform alpha value.
    fn gradient_frame(w: u32, h: u32, alpha: u8) -> Frame {
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[
                    alpha,
                    (x * 255 / (w.max(1) - 1).max(1)) as u8,
                    (y * 255 / (h.max(1) - 1).max(1)) as u8,
                    ((x + y) * 127 / (w + h).max(1)) as u8,
                ]);
            }
        }
        let mut frame = Frame::new_video(w, h, PixelFormat::Argb);
        if let FrameData::Video(video) = &mut frame.data {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: w as usize * 4,
            });
        }
        frame
    }

    /// Encode one frame with the given codec options and return the packet.
    fn encode_webp(frame: &Frame, opts: &[(&str, &str)]) -> Result<Vec<u8>> {
        let mut builder = EncoderBuilder::new(CodecId::Webp, MediaType::Video);
        builder.pixel_format = frame.video().unwrap().format;
        for (key, value) in opts {
            builder.options.set(*key, *value);
        }
        let mut enc = WebpEncoder::new(&builder)?;
        enc.send_frame(Some(frame))?;
        enc.send_frame(None)?;
        Ok(enc.receive_packet()?.data.data().to_vec())
    }

    /// Wrap already-framed inner chunks in a RIFF/WEBP file.
    fn wrap_test_webp(inner: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(inner.len() + 12);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((inner.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(inner);
        out
    }

    fn plane_sample(frame: &Frame, index: usize, x: usize, y: usize) -> u8 {
        let video = frame.video().unwrap();
        let plane = &video.planes[index];
        plane.buffer.data()[plane.offset + y * plane.linesize + x]
    }

    fn decode_vp8(payload: &[u8]) -> Frame {
        let mut dec =
            Vp8Decoder::new(CodecParameters::new(CodecId::Vp8, MediaType::Video)).unwrap();
        let mut packet = Packet::from_slice(payload);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        dec.receive_frame().unwrap()
    }

    fn decode_webp_file(file: &[u8]) -> Frame {
        let mut dec =
            crate::decoder::WebpDecoder::new(CodecParameters::new(CodecId::Webp, MediaType::Video))
                .unwrap();
        let mut packet = Packet::from_slice(file);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        dec.receive_frame().unwrap()
    }

    /// Split a framed `VP8 ` chunk into its keyframe payload.
    fn vp8_payload(chunk: &[u8]) -> &[u8] {
        assert_eq!(&chunk[0..4], b"VP8 ", "expected a VP8 chunk");
        let size = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
        assert_eq!(chunk.len(), 8 + size + (size & 1), "chunk size and pad");
        &chunk[8..8 + size]
    }

    #[test]
    fn lossy_webp_decodes_bit_exactly_through_webp_and_vp8() {
        let frame = gradient_frame(64, 48, 255);
        let chunk = encode_webp(&frame, &[("lossless", "0")]).unwrap();
        let payload = vp8_payload(&chunk);
        assert_eq!(payload[0] & 1, 0, "WebP VP8 chunks must be keyframes");

        let file = wrap_test_webp(&chunk);
        let parsed = crate::container::parse(&file).unwrap();
        assert_eq!(parsed.vp8, Some(payload));
        assert!(parsed.vp8l.is_none());

        let webp_frame = decode_webp_file(&file);
        let vp8_frame = decode_vp8(payload);
        assert_eq!(webp_frame.video().unwrap().format, PixelFormat::Yuv420p);
        assert_eq!(vp8_frame.video().unwrap().format, PixelFormat::Yuv420p);
        assert_eq!(
            (
                webp_frame.video().unwrap().width,
                webp_frame.video().unwrap().height
            ),
            (64, 48)
        );
        let (w, h) = (64usize, 48usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        for (index, pw, ph) in [(0usize, w, h), (1, cw, ch), (2, cw, ch)] {
            for y in 0..ph {
                for x in 0..pw {
                    assert_eq!(
                        plane_sample(&webp_frame, index, x, y),
                        plane_sample(&vp8_frame, index, x, y),
                        "plane {index} differs at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn lossy_accepts_yuv420p_input_directly() {
        let argb = gradient_frame(33, 17, 255);
        let yuv = frame_to_yuv420p(&argb).unwrap();
        let chunk = encode_webp(&yuv, &[("lossless", "0")]).unwrap();
        let payload = vp8_payload(&chunk);
        let decoded = decode_vp8(payload);
        assert_eq!(
            (
                decoded.video().unwrap().width,
                decoded.video().unwrap().height
            ),
            (33, 17)
        );
    }

    #[test]
    fn option_precedence_selects_lossless_or_lossy() {
        let frame = gradient_frame(32, 24, 255);
        // Default and quality 100 stay lossless: raw VP8L payload.
        for opts in [
            &[][..],
            &[("quality", "100")][..],
            &[("lossless", "1"), ("quality", "10")][..],
        ] {
            let packet = encode_webp(&frame, opts).unwrap();
            assert_eq!(packet[0], 0x2f, "expected a VP8L payload for {opts:?}");
        }
        // An explicit lossy request, a low quality or a bare qp pick VP8.
        for opts in [
            &[("lossless", "0")][..],
            &[("quality", "80")][..],
            &[("q:v", "75")][..],
            &[("qp", "20")][..],
        ] {
            let packet = encode_webp(&frame, opts).unwrap();
            assert_eq!(&packet[0..4], b"VP8 ", "expected a VP8 chunk for {opts:?}");
        }
    }

    #[test]
    fn lower_quality_is_smaller() {
        let frame = gradient_frame(64, 48, 255);
        let best = encode_webp(&frame, &[("quality", "99")]).unwrap();
        let worst = encode_webp(&frame, &[("quality", "0")]).unwrap();
        assert!(
            worst.len() < best.len(),
            "quality 0 ({} bytes) should be smaller than quality 99 ({} bytes)",
            worst.len(),
            best.len()
        );
    }

    #[test]
    fn lossy_rejects_alpha_and_bad_options() {
        let err = encode_webp(&gradient_frame(16, 16, 128), &[("lossless", "0")]).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("ALPH"),
            "alpha error should name the ALPH chunk: {msg}"
        );

        let frame = gradient_frame(16, 16, 255);
        for opts in [
            &[("lossless", "maybe")][..],
            &[("quality", "101")][..],
            &[("qp", "128")][..],
        ] {
            assert!(
                encode_webp(&frame, opts).is_err(),
                "{opts:?} should be rejected"
            );
        }
    }

    #[test]
    fn default_lossless_packet_is_unchanged() {
        let frame = gradient_frame(40, 30, 255);
        let packet = encode_webp(&frame, &[]).unwrap();
        let (argb, width, height) = frame_to_argb(&frame).unwrap();
        assert_eq!(packet, encode_lossless(&argb, width, height).unwrap());
        let file = wrap_webp_lossless(&packet);
        assert_eq!(
            crate::container::parse(&file).unwrap().vp8l,
            Some(&packet[..])
        );
    }
}
