//! JPEG XL entropy decoding foundation (M2a).
//!
//! Port of the entropy machinery in FFmpeg's libavcodec/jpegxl_parser.c:
//! distribution bundles (hybrid-Uint configs, cluster maps, prefix-code and
//! ANS histograms), the interleaved rANS symbol decoder, the LZ77 window and
//! the ICC / TOC-permutation contexts. FFmpeg carries this code only to skip
//! entropy-coded ICC profiles and permuted TOCs; oxmpeg uses it as the
//! foundation for the pixel payload in later milestones.

use crate::bitstream::BitReader;
use crate::error::{JxlError, Result};
use crate::header::{jxl_u32, jxl_u64};
use crate::vlc::{DIST_PREFIX_TABLE, LEVEL0_TABLE, PrefixCode, read_raw_table};

/// Maximum prefix-code alphabet size (FFmpeg MAX_PREFIX_ALPHABET_SIZE).
const MAX_PREFIX_ALPHABET_SIZE: u32 = 1 << 15;

/// ANS precision: every distribution sums to 1 << 12.
const ANS_TOTAL: u32 = 1 << 12;

/// log2(x) + (x != 0), FFmpeg's clog1p. Zero for x == 0.
pub fn clog1p(x: u32) -> u32 {
    if x == 0 { 0 } else { x.ilog2() + 1 }
}

/// Read a variable-length 8-bit integer (FFmpeg jxl_u8), used by the ANS
/// distribution builder.
fn jxl_u8(br: &mut BitReader<'_>) -> Result<u8> {
    if br.get_bits1()? == 0 {
        return Ok(0);
    }
    let n = br.get_bits(3)?;
    Ok((br.get_bits(n)? | (1 << n)) as u8)
}

/// Hybrid integer configuration (FFmpeg JXLHybridUintConf): how a token is
/// split into an implicit MSB, raw bits and an implicit LSB part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HybridUintConf {
    /// Number of low token bits that are passed through unchanged.
    pub split_exponent: u32,
    /// Bits of the token that form the high part of the value.
    pub msb_in_token: u32,
    /// Bits of the token that form the low part of the value.
    pub lsb_in_token: u32,
}

impl HybridUintConf {
    /// Read a hybrid integer configuration for an alphabet of
    /// `log_alphabet_size` bits (FFmpeg read_hybrid_uint_conf).
    pub fn read(br: &mut BitReader<'_>, log_alphabet_size: u32) -> Result<Self> {
        let split_exponent = br.get_bits(clog1p(log_alphabet_size))?;
        if split_exponent == log_alphabet_size {
            return Ok(Self {
                split_exponent,
                msb_in_token: 0,
                lsb_in_token: 0,
            });
        }
        let msb_in_token = br.get_bits(clog1p(split_exponent))?;
        if msb_in_token > split_exponent {
            return Err(JxlError::InvalidData("hybrid uint msb exceeds split"));
        }
        let lsb_in_token = br.get_bits(clog1p(split_exponent - msb_in_token))?;
        if msb_in_token + lsb_in_token > split_exponent {
            return Err(JxlError::InvalidData("hybrid uint lsb exceeds split"));
        }
        Ok(Self {
            split_exponent,
            msb_in_token,
            lsb_in_token,
        })
    }

    /// Expand a token into a hybrid integer, reading the raw middle bits
    /// (FFmpeg read_hybrid_uint).
    pub fn read_value(&self, br: &mut BitReader<'_>, token: u32) -> Result<u32> {
        let split = 1u32 << self.split_exponent;
        if token < split {
            return Ok(token);
        }
        let n = self.split_exponent - self.lsb_in_token - self.msb_in_token
            + ((token - split) >> (self.msb_in_token + self.lsb_in_token));
        if n >= 32 {
            return Err(JxlError::InvalidData("hybrid uint too large"));
        }
        let low = token & ((1 << self.lsb_in_token) - 1);
        let mut high = token >> self.lsb_in_token;
        high &= (1 << self.msb_in_token) - 1;
        high |= 1 << self.msb_in_token;
        let bits = br.get_bits(n)?;
        Ok((((high << n) | bits) << self.lsb_in_token) | low)
    }
}

/// One symbol distribution of a bundle: either a prefix code (vlc) or an ANS
/// frequency table with its alias map.
#[derive(Debug, Clone)]
pub struct SymbolDistribution {
    /// Hybrid integer configuration of this distribution.
    pub config: HybridUintConf,
    /// 12 - bundle log alphabet size; index = state low 12 bits >> this.
    pub log_bucket_size: u32,
    /// Actual alphabet size (may be smaller than the table).
    pub alphabet_size: u32,
    /// ceil(log2(alphabet_size)) for prefix codes.
    pub log_alphabet_size: u32,
    /// Prefix code when the bundle uses prefix codes.
    pub vlc: Option<PrefixCode>,
    /// Symbol returned by a zero-bit prefix code.
    pub default_symbol: u32,
    /// ANS frequencies (sum 1 << 12 for valid tables).
    pub freq: [u32; 258],
    /// Alias cutoffs per table slot.
    pub cutoffs: [u16; 258],
    /// Alias symbols per table slot.
    pub symbols: [u16; 258],
    /// Alias offsets per table slot.
    pub offsets: [u16; 258],
    /// Position of the unique symbol for single-symbol distributions.
    pub uniq_pos: i32,
}

impl Default for SymbolDistribution {
    fn default() -> Self {
        Self {
            config: HybridUintConf::default(),
            log_bucket_size: 0,
            alphabet_size: 0,
            log_alphabet_size: 0,
            vlc: None,
            default_symbol: 0,
            freq: [0; 258],
            cutoffs: [0; 258],
            symbols: [0; 258],
            offsets: [0; 258],
            uniq_pos: -1,
        }
    }
}

/// Read one symbol from a histogram in the "simple/flat/complex" coding of
/// the JPEG XL spec (FFmpeg populate_distribution).
fn populate_distribution(
    br: &mut BitReader<'_>,
    dist: &mut SymbolDistribution,
    log_alphabet_size: u32,
) -> Result<()> {
    let table_size = 1u32 << log_alphabet_size;
    let mut logcounts = [0u8; 258];
    let mut same = [0u8; 258];
    dist.uniq_pos = -1;

    if br.get_bits1()? != 0 {
        // Simple code: one or two symbols with explicit frequencies.
        if br.get_bits1()? != 0 {
            let v1 = jxl_u8(br)? as u32;
            let v2 = jxl_u8(br)? as u32;
            if v1 == v2 {
                return Err(JxlError::InvalidData("simple distribution repeats symbol"));
            }
            dist.freq[v1 as usize] = br.get_bits(12)?;
            dist.freq[v2 as usize] = ANS_TOTAL - dist.freq[v1 as usize];
            if dist.freq[v1 as usize] == 0 {
                dist.uniq_pos = v2 as i32;
            }
            dist.alphabet_size = 1 + v1.max(v2);
        } else {
            let x = jxl_u8(br)? as u32;
            dist.freq[x as usize] = ANS_TOTAL;
            dist.uniq_pos = x as i32;
            dist.alphabet_size = 1 + x;
        }
        if dist.alphabet_size > table_size {
            return Err(JxlError::InvalidData("distribution alphabet too large"));
        }
        return Ok(());
    }

    if br.get_bits1()? != 0 {
        // Flat code: all symbols equally likely, first ones get the remainder.
        dist.alphabet_size = jxl_u8(br)? as u32 + 1;
        if dist.alphabet_size > table_size {
            return Err(JxlError::InvalidData("distribution alphabet too large"));
        }
        let base = ANS_TOTAL / dist.alphabet_size;
        for freq in dist.freq.iter_mut().take(dist.alphabet_size as usize) {
            *freq = base;
        }
        for freq in dist
            .freq
            .iter_mut()
            .take((ANS_TOTAL % dist.alphabet_size) as usize)
        {
            *freq += 1;
        }
        return Ok(());
    }

    // Complex histogram: log-counts with run-length coding, one omitted entry.
    let mut len = 0u32;
    while len < 3 {
        if br.get_bits1()? == 0 {
            break;
        }
        len += 1;
    }
    let shift = (br.get_bits(len)? | (1 << len)) - 1;
    if shift > 13 {
        return Err(JxlError::InvalidData("distribution log shift too large"));
    }

    dist.alphabet_size = jxl_u8(br)? as u32 + 3;
    if dist.alphabet_size > table_size {
        return Err(JxlError::InvalidData("distribution alphabet too large"));
    }

    let mut omit_log: i32 = -1;
    let mut omit_pos: i32 = -1;
    let mut i: i32 = 0;
    while i < dist.alphabet_size as i32 {
        let logcount = read_raw_table(br, &DIST_PREFIX_TABLE, 7)? as u8;
        logcounts[i as usize] = logcount;
        if logcount == 13 {
            let rle = jxl_u8(br)? as i32;
            same[i as usize] = (rle as u8).wrapping_add(5);
            i += rle + 3;
        } else if i32::from(logcount) > omit_log {
            omit_log = i32::from(logcount);
            omit_pos = i;
        }
        i += 1;
    }
    if omit_pos < 0
        || (omit_pos + 1 < dist.alphabet_size as i32 && logcounts[(omit_pos + 1) as usize] == 13)
    {
        return Err(JxlError::InvalidData("invalid distribution log-counts"));
    }

    let mut prev = 0u32;
    let mut num_same = 0u32;
    let mut total_count = 0u32;
    for i in 0..dist.alphabet_size as usize {
        if same[i] != 0 {
            num_same = u32::from(same[i]) - 1;
            prev = if i > 0 { dist.freq[i - 1] } else { 0 };
        }
        if num_same != 0 {
            dist.freq[i] = prev;
            num_same -= 1;
        } else {
            if i as i32 == omit_pos || logcounts[i] == 0 {
                continue;
            }
            if logcounts[i] == 1 {
                dist.freq[i] = 1;
            } else {
                let lc = i32::from(logcounts[i]);
                let bitcount = (shift as i32 - ((12 - lc + 1) >> 1)).clamp(0, lc - 1) as u32;
                dist.freq[i] =
                    (1u32 << (lc - 1)) + (br.get_bits(bitcount)? << (lc - 1 - bitcount as i32));
            }
        }
        total_count = total_count.wrapping_add(dist.freq[i]);
    }
    dist.freq[omit_pos as usize] = ANS_TOTAL.wrapping_sub(total_count);
    Ok(())
}

/// Build the alias map that turns a 12-bit ANS index into (symbol, offset)
/// pairs (FFmpeg gen_alias_map).
fn gen_alias_map(dist: &mut SymbolDistribution, log_alphabet_size: u32) -> Result<()> {
    dist.log_bucket_size = 12 - log_alphabet_size;
    let bucket_size = 1u32 << dist.log_bucket_size;
    let table_size = 1u32 << log_alphabet_size;
    let mut overfull: Vec<u16> = Vec::new();
    let mut underfull: Vec<u16> = Vec::new();

    if dist.uniq_pos >= 0 {
        for i in 0..table_size as usize {
            dist.symbols[i] = dist.uniq_pos as u16;
            dist.offsets[i] = (bucket_size as usize * i) as u16;
            dist.cutoffs[i] = 0;
        }
        return Ok(());
    }

    for i in 0..dist.alphabet_size as usize {
        dist.cutoffs[i] = dist.freq[i] as u16;
        dist.symbols[i] = i as u16;
        if u32::from(dist.cutoffs[i]) > bucket_size {
            overfull.push(i as u16);
        } else if u32::from(dist.cutoffs[i]) < bucket_size {
            underfull.push(i as u16);
        }
    }
    for i in dist.alphabet_size as usize..table_size as usize {
        dist.cutoffs[i] = 0;
        underfull.push(i as u16);
    }

    while let Some(o) = overfull.pop() {
        let u = underfull
            .pop()
            .ok_or(JxlError::InvalidData("alias map without underfull slot"))?;
        let by = bucket_size - u32::from(dist.cutoffs[u as usize]);
        dist.cutoffs[o as usize] = dist.cutoffs[o as usize].wrapping_sub(by as u16);
        dist.symbols[u as usize] = o;
        dist.offsets[u as usize] = dist.cutoffs[o as usize];
        if u32::from(dist.cutoffs[o as usize]) < bucket_size {
            underfull.push(o);
        } else if u32::from(dist.cutoffs[o as usize]) > bucket_size {
            overfull.push(o);
        }
    }

    for i in 0..table_size as usize {
        if u32::from(dist.cutoffs[i]) == bucket_size {
            dist.symbols[i] = i as u16;
            dist.offsets[i] = 0;
            dist.cutoffs[i] = 0;
        } else {
            dist.offsets[i] = dist.offsets[i].wrapping_sub(dist.cutoffs[i]);
        }
    }
    Ok(())
}

/// One entropy-coding bundle: LZ77 parameters, cluster map and distributions
/// (FFmpeg JXLDistributionBundle).
#[derive(Debug, Clone, Default)]
pub struct DistributionBundle {
    /// LZ77 back-references are enabled for this bundle.
    pub lz77_enabled: bool,
    /// Smallest token that starts an LZ77 length/distance pair.
    pub lz77_min_symbol: u32,
    /// Minimum copy length added to the decoded length.
    pub lz77_min_length: u32,
    /// Hybrid integer config for LZ77 copy lengths.
    pub lz_len_conf: HybridUintConf,
    /// Cluster index per context (length num_dist, including the LZ77
    /// length context when LZ77 is enabled).
    pub cluster_map: Vec<u8>,
    /// Number of contexts.
    pub num_dist: u32,
    /// One distribution per cluster.
    pub dists: Vec<SymbolDistribution>,
    /// Number of clusters in use.
    pub num_clusters: u32,
    /// Prefix codes instead of ANS.
    pub use_prefix_code: bool,
    /// Bundle log alphabet size (15 for prefix codes, 5..8 for ANS).
    pub log_alphabet_size: u32,
}

/// Mutable decoder state: the ANS state, the LZ77 window and copy
/// bookkeeping (the non-bundle half of FFmpeg's JXLEntropyDecoder).
#[derive(Debug, Clone)]
pub struct EntropyState {
    /// 32-bit ANS state, or -1 before the first symbol.
    state: i64,
    /// Remaining symbols to copy from the LZ77 window.
    num_to_copy: u32,
    /// Read position in the LZ77 window.
    copy_pos: u32,
    /// Total symbols written to the LZ77 window.
    num_decoded: u32,
    /// 1 << 20 symbol LZ77 window, allocated on first LZ77 bundle.
    window: Option<Vec<u32>>,
    /// Width multiplier for the special (WebP-style) LZ77 distances.
    /// Zero disables special distances: the distance is the expanded
    /// token plus one. This is the ICC / TOC / MA-tree case in FFmpeg's
    /// parser; modular channel streams pass the maximum channel width
    /// of the stream instead (libjxl's ANS reader).
    distance_multiplier: u32,
}

impl Default for EntropyState {
    fn default() -> Self {
        Self {
            state: -1,
            num_to_copy: 0,
            copy_pos: 0,
            num_decoded: 0,
            window: None,
            distance_multiplier: 0,
        }
    }
}

impl EntropyState {
    /// Fresh state (FFmpeg memset + state = -1).
    pub fn new() -> Self {
        Self::default()
    }

    /// LZ77 window contents written so far, for tests.
    #[cfg(test)]
    fn window_ref(&self) -> Option<&[u32]> {
        self.window.as_deref()
    }
}

/// Entropy decoder: a distribution bundle plus its decoder state.
#[derive(Debug, Clone)]
pub struct EntropyDecoder {
    state: EntropyState,
    bundle: DistributionBundle,
}

impl EntropyDecoder {
    /// Read a distribution bundle with `num_dist` contexts and initialize
    /// the decoder (FFmpeg entropy_decoder_init).
    pub fn init(br: &mut BitReader<'_>, num_dist: u32) -> Result<Self> {
        let mut state = EntropyState::new();
        let bundle = read_distribution_bundle(br, &mut state, num_dist, false)?;
        Ok(Self { state, bundle })
    }

    /// Decode one symbol for `context` (FFmpeg entropy_decoder_read_symbol).
    pub fn read_symbol(&mut self, br: &mut BitReader<'_>, context: u32) -> Result<u32> {
        decode_hybrid_varlen_uint(br, &mut self.state, &self.bundle, context)
    }

    /// Decode one symbol from an explicit distribution cluster, bypassing
    /// the context->cluster map. libjxl's AC decoder pads its context map
    /// with zeroes past the coded contexts, so out-of-range contexts read
    /// cluster 0; the VarDCT AC decoder uses this for that case.
    pub fn read_symbol_cluster(&mut self, br: &mut BitReader<'_>, cluster: u32) -> Result<u32> {
        if cluster as usize >= self.bundle.dists.len() {
            return Err(JxlError::InvalidData("entropy cluster out of range"));
        }
        decode_hybrid_varlen_clustered(br, &mut self.state, &self.bundle, cluster)
    }

    /// Bundle read from the stream, for tests and diagnostics.
    pub fn bundle(&self) -> &DistributionBundle {
        &self.bundle
    }

    /// Set the LZ77 special-distance multiplier for the stream about to
    /// be decoded with this decoder (see `EntropyState`).
    pub fn set_distance_multiplier(&mut self, multiplier: u32) {
        self.state.distance_multiplier = multiplier;
    }

    /// A decoder sharing this decoder's bundle tables but with fresh
    /// ANS/LZ77 state, for another group stream that reuses the same
    /// histograms (the global MA tree case).
    pub fn fresh_for_stream(&self, distance_multiplier: u32) -> Self {
        let mut state = EntropyState::new();
        state.distance_multiplier = distance_multiplier;
        if self.bundle.lz77_enabled {
            state.window = Some(vec![0; 1 << 20]);
        }
        Self {
            state,
            bundle: self.bundle.clone(),
        }
    }

    /// Current raw ANS state (-1 before the first ANS symbol), for
    /// diagnostics and tests.
    pub fn ans_state(&self) -> i64 {
        self.state.state
    }

    /// True when the bundle uses prefix codes instead of ANS.
    pub fn uses_prefix_code(&self) -> bool {
        self.bundle.use_prefix_code
    }

    /// libjxl's CheckANSFinalState: prefix-code bundles pass trivially;
    /// ANS bundles must end in the signature state (ANS_SIGNATURE = 0x13
    /// shifted into the top half), which the encoder flushes as a checksum
    /// over the whole symbol stream.
    pub fn check_ans_final_state(&self) -> bool {
        if self.bundle.use_prefix_code {
            return true;
        }
        self.state.state == (0x13i64 << 16)
    }
}

/// Read a prefix-code symbol from a distribution.
fn read_prefix_symbol(br: &mut BitReader<'_>, dist: &SymbolDistribution) -> Result<u32> {
    match &dist.vlc {
        Some(vlc) => Ok(vlc.read(br)? as u32),
        None => Ok(dist.default_symbol),
    }
}

/// Decode one symbol from an ANS distribution, refilling 16 bits when the
/// state drops below 1 << 16 (FFmpeg read_ans_symbol).
fn read_ans_symbol(
    br: &mut BitReader<'_>,
    state: &mut EntropyState,
    dist: &SymbolDistribution,
) -> Result<u32> {
    if state.state < 0 {
        state.state = br.get_bits(32)? as i64;
    }
    let index = (state.state as u32) & 0xFFF;
    let i = (index >> dist.log_bucket_size) as usize;
    let pos = index & ((1 << dist.log_bucket_size) - 1);
    let cutoff = u32::from(dist.cutoffs[i]);
    let (symbol, offset) = if pos >= cutoff {
        (u32::from(dist.symbols[i]), u32::from(dist.offsets[i]) + pos)
    } else {
        (i as u32, pos)
    };
    state.state = i64::from(dist.freq[symbol as usize]) * (state.state >> 12) + i64::from(offset);
    if state.state < (1 << 16) {
        state.state = (state.state << 16) | i64::from(br.get_bits(16)?);
    }
    state.state &= 0xFFFF_FFFF;
    Ok(symbol)
}

/// Special LZ77 distances (WebP lossless table, as used by libjxl's ANS
/// reader when a distance multiplier is supplied): distance code `i`
/// means `SPECIAL_DISTANCES[i][0] + multiplier * SPECIAL_DISTANCES[i][1]`,
/// clamped below at 1.
const SPECIAL_DISTANCES: [(i32, i32); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// Map an expanded LZ77 distance code through the special-distance table
/// when a multiplier is in effect (libjxl ReadHybridUintClustered).
fn lz77_distance(code: u32, multiplier: u32) -> u32 {
    if multiplier == 0 {
        return code.wrapping_add(1);
    }
    let n = SPECIAL_DISTANCES.len() as u32;
    if code < n {
        let (a, b) = SPECIAL_DISTANCES[code as usize];
        let dist = a + multiplier as i32 * b;
        if dist > 1 { dist as u32 } else { 1 }
    } else {
        code + 1 - n
    }
}

/// Decode a hybrid integer through a bundle, expanding LZ77
/// back-references (FFmpeg decode_hybrid_varlen_uint).
fn decode_hybrid_varlen_uint(
    br: &mut BitReader<'_>,
    state: &mut EntropyState,
    bundle: &DistributionBundle,
    context: u32,
) -> Result<u32> {
    if state.num_to_copy > 0 {
        let window = state
            .window
            .as_mut()
            .ok_or(JxlError::InvalidData("LZ77 copy without window"))?;
        let value = window[(state.copy_pos as usize) & 0xFFFFF];
        state.copy_pos = state.copy_pos.wrapping_add(1);
        state.num_to_copy -= 1;
        window[(state.num_decoded as usize) & 0xFFFFF] = value;
        state.num_decoded = state.num_decoded.wrapping_add(1);
        return Ok(value);
    }

    if context >= bundle.num_dist {
        return Err(JxlError::InvalidData("entropy context out of range"));
    }
    let cluster = bundle.cluster_map[context as usize];
    if u32::from(cluster) >= bundle.num_clusters {
        return Err(JxlError::InvalidData("entropy cluster out of range"));
    }
    decode_hybrid_varlen_clustered(br, state, bundle, u32::from(cluster))
}

/// Decode a hybrid integer from an explicit cluster (see
/// `EntropyDecoder::read_symbol_cluster`).
fn decode_hybrid_varlen_clustered(
    br: &mut BitReader<'_>,
    state: &mut EntropyState,
    bundle: &DistributionBundle,
    cluster: u32,
) -> Result<u32> {
    if state.num_to_copy > 0 {
        let window = state
            .window
            .as_mut()
            .ok_or(JxlError::InvalidData("LZ77 copy without window"))?;
        let value = window[(state.copy_pos as usize) & 0xFFFFF];
        state.copy_pos = state.copy_pos.wrapping_add(1);
        state.num_to_copy -= 1;
        window[(state.num_decoded as usize) & 0xFFFFF] = value;
        state.num_decoded = state.num_decoded.wrapping_add(1);
        return Ok(value);
    }

    let dist = &bundle.dists[cluster as usize];
    let mut token = if bundle.use_prefix_code {
        read_prefix_symbol(br, dist)?
    } else {
        read_ans_symbol(br, state, dist)?
    };

    if bundle.lz77_enabled && token >= bundle.lz77_min_symbol {
        let lz77_cluster = bundle.cluster_map[bundle.num_dist as usize - 1];
        let lz77_dist = &bundle.dists[lz77_cluster as usize];
        if state.num_decoded == 0 {
            return Err(JxlError::InvalidData("LZ77 reference before first symbol"));
        }
        state.num_to_copy = bundle
            .lz_len_conf
            .read_value(br, token - bundle.lz77_min_symbol)?;
        state.num_to_copy = state.num_to_copy.wrapping_add(bundle.lz77_min_length);
        token = if bundle.use_prefix_code {
            read_prefix_symbol(br, lz77_dist)?
        } else {
            read_ans_symbol(br, state, lz77_dist)?
        };
        let code = lz77_dist.config.read_value(br, token)?;
        let mut distance = lz77_distance(code, state.distance_multiplier);
        distance = distance.min(state.num_decoded).min(1 << 20);
        state.copy_pos = state.num_decoded - distance;
        return decode_hybrid_varlen_clustered(br, state, bundle, cluster);
    }

    let value = dist.config.read_value(br, token)?;
    if bundle.lz77_enabled {
        let window = state
            .window
            .as_mut()
            .ok_or(JxlError::InvalidData("LZ77 write without window"))?;
        window[(state.num_decoded as usize) & 0xFFFFF] = value;
        state.num_decoded = state.num_decoded.wrapping_add(1);
    }
    Ok(value)
}

/// Read the cluster map of a bundle (FFmpeg read_dist_clustering).
fn read_dist_clustering(
    br: &mut BitReader<'_>,
    state: &mut EntropyState,
    bundle: &mut DistributionBundle,
) -> Result<()> {
    bundle.cluster_map = vec![0u8; bundle.num_dist as usize];

    if bundle.num_dist == 1 {
        bundle.num_clusters = 1;
        return Ok(());
    }

    if br.get_bits1()? != 0 {
        // Simple clustering: every context gets a fixed-width index.
        let nbits = br.get_bits(2)?;
        for i in 0..bundle.num_dist as usize {
            bundle.cluster_map[i] = br.get_bits(nbits)? as u8;
        }
    } else {
        // Complex clustering: the map itself is entropy-coded by a nested
        // one-context bundle, optionally followed by a move-to-front pass.
        let use_mtf = br.get_bits1()? != 0;
        let nested = read_distribution_bundle(br, state, 1, bundle.num_dist <= 2)?;
        for i in 0..bundle.num_dist as usize {
            let clust = decode_hybrid_varlen_uint(br, state, &nested, 0)?;
            bundle.cluster_map[i] = clust as u8;
        }
        state.state = -1;
        state.num_to_copy = 0;
        state.num_decoded = 0;
        if use_mtf {
            let mut mtf = [0u8; 256];
            for (i, v) in mtf.iter_mut().enumerate() {
                *v = i as u8;
            }
            for i in 0..bundle.num_dist as usize {
                let index = bundle.cluster_map[i] as usize;
                bundle.cluster_map[i] = mtf[index];
                if index != 0 {
                    let value = mtf[index];
                    for j in (1..=index).rev() {
                        mtf[j] = mtf[j - 1];
                    }
                    mtf[0] = value;
                }
            }
        }
    }

    for i in 0..bundle.num_dist as usize {
        if u32::from(bundle.cluster_map[i]) >= bundle.num_clusters {
            bundle.num_clusters = u32::from(bundle.cluster_map[i]) + 1;
        }
    }
    if bundle.num_clusters > bundle.num_dist {
        return Err(JxlError::InvalidData("more clusters than contexts"));
    }
    Ok(())
}

/// Read a complete distribution bundle (FFmpeg read_distribution_bundle).
fn read_distribution_bundle(
    br: &mut BitReader<'_>,
    state: &mut EntropyState,
    num_dist: u32,
    disallow_lz77: bool,
) -> Result<DistributionBundle> {
    if num_dist == 0 {
        return Err(JxlError::InvalidData("entropy bundle without contexts"));
    }
    let mut bundle = DistributionBundle {
        num_dist,
        ..DistributionBundle::default()
    };

    bundle.lz77_enabled = br.get_bits1()? != 0;
    if bundle.lz77_enabled {
        if disallow_lz77 {
            return Err(JxlError::InvalidData("LZ77 not allowed in nested bundle"));
        }
        bundle.lz77_min_symbol = jxl_u32(br, [224, 512, 4096, 8], [0, 0, 0, 15])?;
        bundle.lz77_min_length = jxl_u32(br, [3, 4, 5, 9], [0, 0, 2, 8])?;
        // The LZ77 length distribution is an extra context at the end.
        bundle.num_dist += 1;
        bundle.lz_len_conf = HybridUintConf::read(br, 8)?;
    }
    if bundle.lz77_enabled && state.window.is_none() {
        state.window = Some(vec![0u32; 1 << 20]);
    }

    read_dist_clustering(br, state, &mut bundle)?;

    bundle.use_prefix_code = br.get_bits1()? != 0;
    bundle.log_alphabet_size = if bundle.use_prefix_code {
        15
    } else {
        5 + br.get_bits(2)?
    };

    bundle.dists = vec![SymbolDistribution::default(); bundle.num_clusters as usize];
    for dist in &mut bundle.dists {
        dist.config = HybridUintConf::read(br, bundle.log_alphabet_size)?;
    }

    if bundle.use_prefix_code {
        for dist in &mut bundle.dists {
            if br.get_bits1()? != 0 {
                let n = br.get_bits(4)?;
                dist.alphabet_size = 1 + (1 << n) + br.get_bits(n)?;
                if dist.alphabet_size > MAX_PREFIX_ALPHABET_SIZE {
                    return Err(JxlError::InvalidData("prefix alphabet too large"));
                }
            } else {
                dist.alphabet_size = 1;
            }
            dist.log_alphabet_size = clog1p(dist.alphabet_size - 1);
        }
        for dist in &mut bundle.dists {
            read_vlc_prefix(br, dist)?;
        }
    } else {
        for dist in &mut bundle.dists {
            populate_distribution(br, dist, bundle.log_alphabet_size)?;
        }
        for dist in &mut bundle.dists {
            gen_alias_map(dist, bundle.log_alphabet_size)?;
        }
    }

    Ok(bundle)
}

/// Read a simple prefix code with 1..4 symbols (FFmpeg read_simple_vlc_prefix).
fn read_simple_vlc_prefix(br: &mut BitReader<'_>, dist: &mut SymbolDistribution) -> Result<()> {
    let nsym = 1 + br.get_bits(2)? as usize;
    let mut symbols = [0i16; 4];
    for symbol in symbols.iter_mut().take(nsym) {
        *symbol = br.get_bits(dist.log_alphabet_size)? as i16;
    }
    let tree_select = nsym == 4 && br.get_bits1()? != 0;
    let mut lens = [0u8; 4];
    match nsym {
        1 => {
            dist.vlc = None;
            dist.default_symbol = symbols[0] as u32;
            return Ok(());
        }
        2 => {
            lens[0] = 1;
            lens[1] = 1;
            if symbols[1] < symbols[0] {
                symbols.swap(0, 1);
            }
        }
        3 => {
            lens[0] = 1;
            lens[1] = 2;
            lens[2] = 2;
            if symbols[2] < symbols[1] {
                symbols.swap(1, 2);
            }
        }
        4 => {
            if tree_select {
                lens[0] = 1;
                lens[1] = 2;
                lens[2] = 3;
                lens[3] = 3;
                if symbols[3] < symbols[2] {
                    symbols.swap(2, 3);
                }
            } else {
                lens = [2, 2, 2, 2];
                loop {
                    if symbols[1] < symbols[0] {
                        symbols.swap(0, 1);
                    }
                    if symbols[3] < symbols[2] {
                        symbols.swap(2, 3);
                    }
                    if symbols[1] <= symbols[2] {
                        break;
                    }
                    symbols.swap(1, 2);
                }
            }
        }
        _ => unreachable!(),
    }
    let syms: Vec<u16> = symbols[..nsym].iter().map(|&s| s as u16).collect();
    dist.vlc = Some(PrefixCode::from_lengths(&lens[..nsym], &syms)?);
    Ok(())
}

/// Map used when reading the code-length code lengths of a complex prefix
/// code (FFmpeg prefix_codelen_map).
const PREFIX_CODELEN_MAP: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Read a two-level prefix code for one distribution (FFmpeg read_vlc_prefix).
fn read_vlc_prefix(br: &mut BitReader<'_>, dist: &mut SymbolDistribution) -> Result<()> {
    if dist.alphabet_size == 1 {
        dist.vlc = None;
        dist.default_symbol = 0;
        return Ok(());
    }

    let hskip = br.get_bits(2)?;
    if hskip == 1 {
        return read_simple_vlc_prefix(br, dist);
    }

    // Level 1: code lengths of the level-1 code, read with the fixed
    // code-length code.
    let mut level1_lens = [0u8; 18];
    let mut level1_codecounts = [0u32; 19];
    level1_codecounts[0] = hskip;
    let mut total_code: i32 = 0;
    let mut num_codes: i32 = 0;
    let mut i: i32 = hskip as i32;
    while i < 18 {
        let len = read_raw_table(br, &LEVEL0_TABLE, 4)? as u8;
        level1_lens[PREFIX_CODELEN_MAP[i as usize]] = len;
        level1_codecounts[len as usize] += 1;
        if len != 0 {
            total_code += 32 >> len;
            num_codes += 1;
        }
        if total_code >= 32 {
            level1_codecounts[0] += (18 - i - 1) as u32;
            break;
        }
        i += 1;
    }
    if (total_code != 32 && num_codes >= 2) || num_codes < 1 {
        return Err(JxlError::InvalidData("invalid level-1 prefix code"));
    }

    for i in 1..19 {
        level1_codecounts[i] += level1_codecounts[i - 1];
    }
    let mut level1_lens_s = [0u8; 18];
    let mut level1_syms = [0u16; 18];
    for i in (0..18).rev() {
        let len = level1_lens[i];
        level1_codecounts[len as usize] -= 1;
        let idx = level1_codecounts[len as usize] as usize;
        level1_lens_s[idx] = len;
        level1_syms[idx] = i as u16;
    }
    let level1_vlc = PrefixCode::from_lengths(&level1_lens_s, &level1_syms)?;

    // Level 2: code lengths of the distribution's own code, with repeat
    // codes 16 (repeat previous) and 17 (repeat zero).
    let alphabet_size = dist.alphabet_size as usize;
    let mut level2_lens = vec![0u8; alphabet_size];
    // Indexed by code length (0..=15) while reading, then cumulatively by
    // symbol: size like FFmpeg's max(alphabet_size, longest code) + 1.
    let mut level2_codecounts = vec![0u32; alphabet_size.max(16) + 1];
    let mut repeat_count_prev: i32 = 0;
    let mut repeat_count_zero: i32 = 0;
    let mut prev: i32 = 8;
    total_code = 0;
    let mut i: i32 = 0;
    while i < alphabet_size as i32 {
        let len = level1_vlc.read(br)? as i32;
        if len == 16 {
            let mut extra = 3 + br.get_bits(2)? as i32;
            if repeat_count_prev > 0 {
                extra += 4 * (repeat_count_prev - 2) - repeat_count_prev;
            }
            if extra < 0 {
                return Err(JxlError::InvalidData("invalid repeat count"));
            }
            extra = extra.min(alphabet_size as i32 - i);
            for j in 0..extra {
                level2_lens[(i + j) as usize] = prev as u8;
            }
            total_code += (32768 >> prev) * extra;
            i += extra - 1;
            repeat_count_prev += extra;
            repeat_count_zero = 0;
            level2_codecounts[prev as usize] += extra as u32;
        } else if len == 17 {
            let mut extra = 3 + br.get_bits(3)? as i32;
            if repeat_count_zero > 0 {
                extra += 8 * (repeat_count_zero - 2) - repeat_count_zero;
            }
            if extra < 0 {
                return Err(JxlError::InvalidData("invalid repeat count"));
            }
            extra = extra.min(alphabet_size as i32 - i);
            i += extra - 1;
            repeat_count_prev = 0;
            repeat_count_zero += extra;
            level2_codecounts[0] += extra as u32;
        } else {
            level2_lens[i as usize] = len as u8;
            repeat_count_prev = 0;
            repeat_count_zero = 0;
            if len != 0 {
                total_code += 32768 >> len;
                prev = len;
            }
            level2_codecounts[len as usize] += 1;
        }
        if total_code >= 32768 {
            level2_codecounts[0] += alphabet_size as u32 - i as u32 - 1;
            break;
        }
        i += 1;
    }
    if total_code != 32768 && level2_codecounts[0] < alphabet_size as u32 - 1 {
        return Err(JxlError::InvalidData("invalid level-2 prefix code"));
    }

    for i in 1..=alphabet_size {
        level2_codecounts[i] += level2_codecounts[i - 1];
    }
    let mut level2_lens_s = vec![0u8; alphabet_size];
    let mut level2_syms = vec![0u16; alphabet_size];
    for i in (0..alphabet_size).rev() {
        let len = level2_lens[i];
        level2_codecounts[len as usize] -= 1;
        let idx = level2_codecounts[len as usize] as usize;
        level2_lens_s[idx] = len;
        level2_syms[idx] = i as u16;
    }
    dist.vlc = Some(PrefixCode::from_lengths(&level2_lens_s, &level2_syms)?);
    Ok(())
}

/// ICC entropy context from the decoded position and the last two bytes
/// (FFmpeg icc_context).
pub fn icc_context(i: u64, b1: u32, b2: u32) -> u32 {
    if i <= 128 {
        return 0;
    }
    let lower = b'a' as u32..=b'z' as u32;
    let upper = b'A' as u32..=b'Z' as u32;
    let digit = b'0' as u32..=b'9' as u32;
    let p1 = if lower.contains(&b1) || upper.contains(&b1) {
        0
    } else if digit.contains(&b1) || b1 == b'.' as u32 || b1 == b',' as u32 {
        1
    } else if b1 <= 1 {
        b1 + 2
    } else if (2..16).contains(&b1) {
        4
    } else if (241..255).contains(&b1) {
        5
    } else if b1 == 255 {
        6
    } else {
        7
    };
    let p2 = if lower.contains(&b2) || upper.contains(&b2) {
        0
    } else if digit.contains(&b2) || b2 == b'.' as u32 || b2 == b',' as u32 {
        1
    } else if b2 < 16 {
        2
    } else if b2 > 240 {
        3
    } else {
        4
    };
    1 + p1 + p2 * 8
}

/// TOC permutation context (FFmpeg toc_context).
pub fn toc_context(x: u32) -> u32 {
    clog1p(x).min(7)
}

/// Information about an embedded ICC profile skipped after the image header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IccInfo {
    /// Number of entropy-coded bytes (the enc_size field).
    pub enc_size: u64,
    /// ICC profile size reconstructed from the payload's varlen prefix.
    pub output_size: u64,
}

/// Skip the entropy-coded ICC profile between the image header and the first
/// frame (FFmpeg skip_icc_profile), returning its sizes.
pub fn skip_icc_profile(br: &mut BitReader<'_>) -> Result<IccInfo> {
    let enc_size = jxl_u64(br)?;
    if enc_size == 0 || enc_size > (1 << 22) {
        return Err(JxlError::InvalidData("ICC profile size out of range"));
    }

    let mut dec = EntropyDecoder::init(br, 41)?;

    let mut last = 0u32;
    let mut last2 = 0u32;
    let mut output_size: u64 = 0;
    let mut out_size_shift: i32 = 0;
    for read in 0..enc_size {
        let byte = dec.read_symbol(br, icc_context(read, last, last2))?;
        if byte > 255 {
            return Err(JxlError::InvalidData("ICC byte out of range"));
        }
        last2 = last;
        last = byte;
        if out_size_shift < 63 {
            output_size += u64::from(byte & 0x7F) << out_size_shift;
            if byte & 0x80 == 0 {
                out_size_shift = 63;
            } else {
                out_size_shift += 7;
                if out_size_shift > 56 {
                    return Err(JxlError::InvalidData("ICC size prefix too long"));
                }
            }
        } else if output_size < 132 {
            return Err(JxlError::InvalidData("ICC profile too small"));
        }
    }
    Ok(IccInfo {
        enc_size,
        output_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::BitWriter;

    fn reader(bytes: &[u8]) -> BitReader<'_> {
        BitReader::new(bytes)
    }

    /// Encode a value the way jxl_u8 expects.
    fn write_jxl_u8(w: &mut BitWriter, value: u8) {
        if value == 0 {
            w.write_bit(0);
            return;
        }
        let n = 31 - (value as u32).leading_zeros();
        w.write_bit(1);
        w.write_bits(n, 3);
        w.write_bits((value as u32) - (1 << n), n);
    }

    #[test]
    fn clog1p_matches_ffmpeg() {
        for (x, want) in [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 3),
            (7, 3),
            (8, 4),
            (15, 4),
            (16, 5),
            (41, 6),
            (255, 8),
        ] {
            assert_eq!(clog1p(x), want, "clog1p({x})");
        }
    }

    #[test]
    fn jxl_u8_roundtrip() {
        for value in [0u8, 1, 2, 5, 127, 255] {
            let mut w = BitWriter::new();
            write_jxl_u8(&mut w, value);
            let bytes = w.into_bytes();
            let mut br = reader(&bytes);
            assert_eq!(jxl_u8(&mut br).unwrap(), value);
        }
    }

    #[test]
    fn hybrid_conf_and_value() {
        // log_alphabet_size 5 -> split exponent in 3 bits: 3.
        // msb in ceil(log2(3)) = 2 bits: 1. lsb in 2 bits: 1.
        let mut w = BitWriter::new();
        w.write_bits(3, 3);
        w.write_bits(1, 2);
        w.write_bits(1, 2);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let conf = HybridUintConf::read(&mut br, 5).unwrap();
        assert_eq!(
            conf,
            HybridUintConf {
                split_exponent: 3,
                msb_in_token: 1,
                lsb_in_token: 1
            }
        );

        // Tokens below the split are passed through.
        let mut br = reader(&[]);
        assert_eq!(conf.read_value(&mut br, 5).unwrap(), 5);

        // Token 9 = split + 1: n = 3-1-1 + (1 >> 2) = 1.
        // high = ((9 >> 1) & 1) | 2 = 2; value = ((2 << 1 | bit) << 1) | 1.
        for (bit, want) in [(0u32, 9u32), (1, 11)] {
            let mut w = BitWriter::new();
            w.write_bit(bit);
            let bytes = w.into_bytes();
            let mut br = reader(&bytes);
            assert_eq!(conf.read_value(&mut br, 9).unwrap(), want);
        }

        // Token 2 (split == token) with a full extra bit: n = 1 + (0 >> 2).
        let mut w = BitWriter::new();
        w.write_bit(1);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert_eq!(conf.read_value(&mut br, 8).unwrap(), 0b1010);
    }

    #[test]
    fn hybrid_conf_full_split_reads_nothing_more() {
        // split_exponent == log_alphabet_size: no msb/lsb fields follow.
        let mut w = BitWriter::new();
        w.write_bits(5, 3);
        w.write_bit(1); // must remain unread
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let conf = HybridUintConf::read(&mut br, 5).unwrap();
        assert_eq!(conf.split_exponent, 5);
        assert_eq!(conf.msb_in_token, 0);
        assert_eq!(conf.lsb_in_token, 0);
        assert_eq!(br.bit_pos(), 3);
    }

    #[test]
    fn hybrid_conf_rejects_bad_fields() {
        // msb_in_token (3) > split_exponent (2).
        let mut w = BitWriter::new();
        w.write_bits(2, 3);
        w.write_bits(3, 2);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert!(HybridUintConf::read(&mut br, 5).is_err());
    }

    #[test]
    fn hybrid_value_rejects_large_n() {
        let conf = HybridUintConf {
            split_exponent: 1,
            msb_in_token: 0,
            lsb_in_token: 0,
        };
        let mut br = reader(&[]);
        assert!(conf.read_value(&mut br, 40).is_err());
    }

    #[test]
    fn populate_simple_two_symbols() {
        let mut w = BitWriter::new();
        w.write_bit(1); // simple
        w.write_bit(1); // two symbols
        write_jxl_u8(&mut w, 0);
        write_jxl_u8(&mut w, 3);
        w.write_bits(1024, 12);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dist = SymbolDistribution::default();
        populate_distribution(&mut br, &mut dist, 5).unwrap();
        assert_eq!(dist.alphabet_size, 4);
        assert_eq!(dist.freq[0], 1024);
        assert_eq!(dist.freq[3], 4096 - 1024);
        assert_eq!(dist.uniq_pos, -1);
    }

    #[test]
    fn populate_simple_single_symbol() {
        let mut w = BitWriter::new();
        w.write_bit(1);
        w.write_bit(0); // one symbol
        write_jxl_u8(&mut w, 2);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dist = SymbolDistribution::default();
        populate_distribution(&mut br, &mut dist, 5).unwrap();
        assert_eq!(dist.alphabet_size, 3);
        assert_eq!(dist.freq[2], 4096);
        assert_eq!(dist.uniq_pos, 2);
    }

    #[test]
    fn populate_flat() {
        let mut w = BitWriter::new();
        w.write_bit(0); // not simple
        w.write_bit(1); // flat
        write_jxl_u8(&mut w, 4); // alphabet size 5
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dist = SymbolDistribution::default();
        populate_distribution(&mut br, &mut dist, 5).unwrap();
        assert_eq!(dist.alphabet_size, 5);
        assert_eq!(&dist.freq[..5], &[820, 819, 819, 819, 819]);
        assert_eq!(dist.uniq_pos, -1);
    }

    #[test]
    fn populate_complex_hand_vector() {
        // logcounts [2, 0, 2, 1] with shift 0: symbol 0 is omitted and gets
        // 4096 - (2 + 1) = 4093.
        let mut w = BitWriter::new();
        w.write_bit(0); // not simple
        w.write_bit(0); // not flat
        w.write_bit(0); // len 0 -> shift 0
        write_jxl_u8(&mut w, 1); // alphabet size 4
        w.write_code(15, 4); // logcount 2
        w.write_code(17, 5); // logcount 0
        w.write_code(15, 4); // logcount 2
        w.write_code(13, 4); // logcount 1
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dist = SymbolDistribution::default();
        populate_distribution(&mut br, &mut dist, 5).unwrap();
        assert_eq!(dist.alphabet_size, 4);
        assert_eq!(&dist.freq[..4], &[4093, 0, 2, 1]);
    }

    #[test]
    fn populate_rejects_duplicate_simple_symbol() {
        let mut w = BitWriter::new();
        w.write_bit(1);
        w.write_bit(1);
        write_jxl_u8(&mut w, 2);
        write_jxl_u8(&mut w, 2);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dist = SymbolDistribution::default();
        assert!(populate_distribution(&mut br, &mut dist, 5).is_err());
    }

    #[test]
    fn alias_map_hand_vector() {
        // freq 4093/0/2/1 over a 32-slot table with 128-wide buckets.
        let mut dist = SymbolDistribution {
            alphabet_size: 4,
            freq: [0; 258],
            ..SymbolDistribution::default()
        };
        dist.freq[0] = 4093;
        dist.freq[2] = 2;
        dist.freq[3] = 1;
        gen_alias_map(&mut dist, 5).unwrap();
        assert_eq!(dist.log_bucket_size, 7);
        // Symbol 0 is overfull: slots 1..=31 get aliased to it.
        assert_eq!(dist.symbols[31], 0);
        assert_eq!(dist.offsets[31], 3965);
        // The underfull slots with nonzero frequency tune the last steps:
        // slot 0 ends up exactly full (cutoff 128 -> reset to the identity),
        // while slots 2 and 3 are aliased with their remainder trimmed.
        assert_eq!(dist.cutoffs[0], 0);
        assert_eq!(dist.offsets[0], 0);
        assert_eq!(dist.symbols[2], 0);
        assert_eq!(dist.cutoffs[2], 2);
        assert_eq!(dist.offsets[2], 254);
        assert_eq!(dist.symbols[3], 0);
        assert_eq!(dist.cutoffs[3], 1);
        assert_eq!(dist.offsets[3], 381);
    }

    #[test]
    fn alias_map_covers_every_offset_once() {
        // For every table slot and bucket position, the pair (symbol, offset)
        // must enumerate each symbol's offsets exactly 0..freq-1.
        let mut dist = SymbolDistribution {
            alphabet_size: 3,
            freq: [0; 258],
            ..SymbolDistribution::default()
        };
        dist.freq[0] = 1000;
        dist.freq[1] = 2000;
        dist.freq[2] = 1096;
        gen_alias_map(&mut dist, 5).unwrap();
        let bucket_size = 1u32 << dist.log_bucket_size;
        let table_size = 1u32 << 5;
        let mut seen = [vec![false; 4096], vec![false; 4096], vec![false; 4096]];
        for i in 0..table_size as usize {
            for pos in 0..bucket_size {
                let cutoff = u32::from(dist.cutoffs[i]);
                let (symbol, offset) = if pos >= cutoff {
                    (u32::from(dist.symbols[i]), u32::from(dist.offsets[i]) + pos)
                } else {
                    (i as u32, pos)
                };
                let slot = &mut seen[symbol as usize][offset as usize];
                assert!(!*slot, "offset {offset} of symbol {symbol} covered twice");
                *slot = true;
            }
        }
        for symbol in 0..3usize {
            assert!(
                seen[symbol][..dist.freq[symbol] as usize]
                    .iter()
                    .all(|&s| s)
            );
        }
    }

    #[test]
    fn ans_decodes_unique_symbol_and_refills() {
        let mut dist = SymbolDistribution {
            alphabet_size: 4,
            uniq_pos: 3,
            freq: [0; 258],
            ..SymbolDistribution::default()
        };
        dist.freq[3] = 4096;
        gen_alias_map(&mut dist, 5).unwrap();

        let mut w = BitWriter::new();
        w.write_bits(0x0000_0123, 32);
        w.write_bits(0xABCD, 16);
        w.write_bits(0x1234, 16);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut state = EntropyState::new();
        assert_eq!(read_ans_symbol(&mut br, &mut state, &dist).unwrap(), 3);
        // (0x123 << 16) | 0xABCD: refilled because the state was below 2^16.
        assert_eq!(state.state, 0x0123_ABCD);
        assert_eq!(read_ans_symbol(&mut br, &mut state, &dist).unwrap(), 3);
        assert_eq!(state.state, 0x0123_ABCD);
        assert_eq!(br.bit_pos(), 48);
    }

    #[test]
    fn prefix_bundle_end_to_end() {
        // One cluster, one-symbol prefix code, all contexts map to it.
        let mut w = BitWriter::new();
        w.write_bit(0); // no lz77
        w.write_bit(1); // simple clustering
        w.write_bits(0, 2); // 0-bit cluster indices
        w.write_bit(1); // prefix codes
        // log alphabet size 15 (implicit)
        w.write_bits(15, 4); // split exponent == 15 -> msb/lsb 0
        w.write_bit(0); // alphabet size 1
        let end = w.bit_pos();
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dec = EntropyDecoder::init(&mut br, 3).unwrap();
        assert_eq!(dec.bundle().num_clusters, 1);
        for ctx in 0..3 {
            assert_eq!(dec.read_symbol(&mut br, ctx).unwrap(), 0);
        }
        assert_eq!(br.bit_pos(), end);
    }

    #[test]
    fn complex_clustering_with_nested_bundle() {
        // Outer bundle with 2 contexts; the cluster map is entropy-coded by a
        // nested single-context bundle, then passed through MTF.
        let mut w = BitWriter::new();
        w.write_bit(0); // outer: no lz77
        w.write_bit(0); // complex clustering
        w.write_bit(1); // use MTF
        // Nested bundle, num_dist == 1.
        w.write_bit(0); // no lz77
        w.write_bit(1); // prefix codes
        w.write_bits(15, 4); // split 15
        w.write_bit(0); // alphabet size 1 -> default symbol 0
        // Two cluster ids, both 0 (no bits consumed by the nested code).
        // Outer bundle continues.
        w.write_bit(1); // prefix codes
        w.write_bits(15, 4); // split 15
        w.write_bit(0); // alphabet size 1
        let end = w.bit_pos();
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let mut dec = EntropyDecoder::init(&mut br, 2).unwrap();
        assert_eq!(dec.bundle().cluster_map, vec![0, 0]);
        assert_eq!(dec.bundle().num_clusters, 1);
        assert_eq!(dec.read_symbol(&mut br, 1).unwrap(), 0);
        assert_eq!(br.bit_pos(), end);
    }

    #[test]
    fn simple_clustering_indices() {
        let mut w = BitWriter::new();
        w.write_bit(0); // no lz77
        w.write_bit(1); // simple clustering
        w.write_bits(1, 2); // 1-bit indices
        for id in [0u32, 1, 1, 0] {
            w.write_bits(id, 1);
        }
        w.write_bit(1); // prefix codes
        for _ in 0..2 {
            w.write_bits(15, 4); // hybrid config per cluster
        }
        for _ in 0..2 {
            w.write_bit(0); // alphabet size 1 per cluster
        }
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        let dec = EntropyDecoder::init(&mut br, 4).unwrap();
        assert_eq!(dec.bundle().cluster_map, vec![0, 1, 1, 0]);
        assert_eq!(dec.bundle().num_clusters, 2);
    }

    #[test]
    fn vlc_prefix_simple_levels() {
        // alphabet size 2; level-1 code has one 1-bit code for symbol 1.
        let mut dist = SymbolDistribution {
            alphabet_size: 2,
            log_alphabet_size: 1,
            ..SymbolDistribution::default()
        };
        let mut w = BitWriter::new();
        w.write_bits(0, 2); // hskip 0
        w.write_code(14, 4); // level0 symbol 1 -> level1_lens[map[0] = 1] = 1
        for _ in 0..17 {
            w.write_code(0, 2); // level0 symbol 0
        }
        w.write_bit(0); // level2 len for i=0: level1 code 0 -> symbol 1 -> len 1
        w.write_bit(0); // level2 len for i=1
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        read_vlc_prefix(&mut br, &mut dist).unwrap();
        let vlc = dist.vlc.as_ref().unwrap();
        assert_eq!(vlc.table_bits(), 1);
        let mut w = BitWriter::new();
        w.write_bit(0);
        w.write_bit(1);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert_eq!(vlc.read(&mut br).unwrap(), 0);
        assert_eq!(vlc.read(&mut br).unwrap(), 1);
    }

    #[test]
    fn vlc_prefix_repeat_codes() {
        // alphabet size 4; level-1 has 1-bit codes for symbol 2 (len) and
        // symbol 16 (repeat previous). Level-2: one len-2 code then a repeat
        // of three, which completes the tree exactly.
        let mut dist = SymbolDistribution {
            alphabet_size: 4,
            log_alphabet_size: 2,
            ..SymbolDistribution::default()
        };
        let mut w = BitWriter::new();
        w.write_bits(0, 2); // hskip 0
        w.write_code(0, 2); // i=0: level0 sym 0
        w.write_code(14, 4); // i=1: level0 sym 1 -> level1_lens[2] = 1
        for _ in 0..6 {
            w.write_code(0, 2); // i=2..7
        }
        w.write_code(14, 4); // i=8: level0 sym 1 -> level1_lens[16] = 1, total 32
        w.write_bit(0); // level2: level1 code 0 -> len 2
        w.write_bit(1); // level2: level1 code 1 -> repeat 16
        w.write_bits(0, 2); // repeat extra = 3
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        read_vlc_prefix(&mut br, &mut dist).unwrap();
        let vlc = dist.vlc.as_ref().unwrap();
        let mut w = BitWriter::new();
        for code in [0b00u32, 0b01, 0b10, 0b11] {
            w.write_code(code, 2);
        }
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        for want in 0..4u16 {
            assert_eq!(vlc.read(&mut br).unwrap(), want);
        }
    }

    #[test]
    fn vlc_prefix_repeat_at_start_is_rejected_not_oob() {
        // Level-2 stream begins with repeat code 16 (prev is still 8, which
        // is beyond a small alphabet): the code-count array must be sized
        // by the longest code, not by the alphabet, and the stream rejected.
        let mut dist = SymbolDistribution {
            alphabet_size: 2,
            log_alphabet_size: 1,
            ..SymbolDistribution::default()
        };
        let mut w = BitWriter::new();
        w.write_bits(0, 2); // hskip 0
        for i in 0..18 {
            if i == 8 {
                w.write_code(14, 4); // level0 sym 1 -> level1_lens[16] = 1
            } else {
                w.write_code(0, 2);
            }
        }
        w.write_bit(0); // level1 code 0 -> repeat 16
        w.write_bits(0, 2); // repeat extra = 3
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert!(read_vlc_prefix(&mut br, &mut dist).is_err());
    }

    #[test]
    fn lz77_copy_from_window() {
        // Two symbols already decoded; a copy of two starts at position 0.
        let mut state = EntropyState {
            window: Some(vec![0u32; 1 << 20]),
            num_to_copy: 2,
            copy_pos: 0,
            num_decoded: 2,
            ..EntropyState::default()
        };
        let window = state.window.as_mut().unwrap();
        window[0] = 7;
        window[1] = 8;
        let bundle = DistributionBundle::default();
        let mut br = reader(&[]);
        assert_eq!(
            decode_hybrid_varlen_uint(&mut br, &mut state, &bundle, 0).unwrap(),
            7
        );
        assert_eq!(
            decode_hybrid_varlen_uint(&mut br, &mut state, &bundle, 0).unwrap(),
            8
        );
        assert_eq!(state.num_to_copy, 0);
        let window = state.window_ref().unwrap();
        assert_eq!(&window[2..4], &[7, 8]);
    }

    #[test]
    fn icc_context_matches_ffmpeg() {
        assert_eq!(icc_context(0, 0, 0), 0);
        assert_eq!(icc_context(128, 0, 0), 0);
        assert_eq!(icc_context(129, b'a' as u32, b'0' as u32), 9);
        assert_eq!(icc_context(129, 0, 0), 19);
        assert_eq!(icc_context(129, 255, 255), 31);
        assert_eq!(icc_context(129, 2, 16), 37);
        assert_eq!(icc_context(129, b',' as u32, b'z' as u32), 2);
    }

    #[test]
    fn toc_context_matches_ffmpeg() {
        for (x, want) in [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 3),
            (7, 3),
            (8, 4),
            (255, 7),
        ] {
            assert_eq!(toc_context(x), want, "toc_context({x})");
        }
    }
}
