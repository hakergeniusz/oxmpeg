// Lossless WebP (VP8L) still-image encoder.
//!
//! Inverse of `vp8l.rs` (which translates FFmpeg's VP8L decoder in
//! libavcodec/webp.c). FFmpeg has no native VP8L encoder - its WebP
//! encoder is the libwebp wrapper in libwebpenc.c - so this encoder is
//! written directly from the bitstream format the decoder (and libwebp)
//! reads: signature and dimensions, no transforms, no colour cache, no
//! meta-Huffman groups, and one Huffman group whose five canonical
//! codes (green/length, red, blue, alpha, distance) are built from the
//! actual symbol frequencies with a length limit of 15 (code-length
//! codes use the same construction limited to 7, the 3-bit field width).
//! Pixels are tokenised literally or as greedy backward-reference
//! matches (latest previous occurrence of the same packed ARGB pixel,
//! length 3..=4096), so runs and repeated patterns compress while
//! decoding stays bit-exact. Lossy WebP would need a VP8 *encoder*;
//! oxmpeg-codec-vp8 is a decoder and oxmpeg-encoder-vp9 writes VP9, so
//! lossy encoding is out of scope here and `-lossless 0` is rejected.
//! LGPL-2.1-or-later, same as FFmpeg.

use std::collections::{HashMap, VecDeque};

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::vp8l::LZ77_DISTANCE_OFFSETS;

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const MAX_MATCH: usize = 4096;
const MIN_MATCH: usize = 3;
/// Largest linear pixel distance a VP8L distance code can express:
/// the distance value is capped at 2^20 (prefix 39) and long distances
/// store `distance + 120`.
const MAX_DISTANCE: u32 = (1 << 20) - 120;
/// Supported input pixel formats, all converted to packed ARGB here.
const SUPPORTED_PIXEL_FORMATS: &[PixelFormat] = &[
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
}

fn pixel_key(argb: &[u8], idx: usize) -> u32 {
    let b = &argb[idx * 4..idx * 4 + 4];
    (u32::from(b[0]) << 24) | (u32::from(b[1]) << 16) | (u32::from(b[2]) << 8) | u32::from(b[3])
}

fn tokenize_pixels(argb: &[u8], width: u32) -> Vec<PixelToken> {
    let npix = argb.len() / 4;
    let short_map = short_distance_map(width);
    let mut last_seen: HashMap<u32, u32> = HashMap::new();
    let mut tokens: Vec<PixelToken> = Vec::new();
    let mut pos = 0usize;
    while pos < npix {
        let key = pixel_key(argb, pos);
        let mut found: Option<(usize, u32)> = None;
        if let Some(&cand_u) = last_seen.get(&key) {
            let cand = usize::try_from(cand_u).unwrap_or(usize::MAX);
            if cand < pos {
                let dist = u32::try_from(pos - cand).unwrap_or(u32::MAX);
                if dist <= MAX_DISTANCE {
                    let max_len = MAX_MATCH.min(npix - pos);
                    let mut len = 0usize;
                    while len < max_len && pixel_key(argb, cand + len) == pixel_key(argb, pos + len)
                    {
                        len += 1;
                    }
                    if len >= MIN_MATCH {
                        found = Some((len, dist));
                    }
                }
            }
        }
        if let Some((len, dist)) = found {
            let len_prefix = encode_prefix(len as u32).expect("match length fits prefix");
            let dist_value = short_map
                .get(dist as usize)
                .copied()
                .flatten()
                .unwrap_or(dist + 120);
            let dist_prefix = encode_prefix(dist_value).expect("distance fits prefix");
            tokens.push(PixelToken::Match {
                len_prefix,
                dist_prefix,
            });
            for j in pos..pos + len {
                last_seen.insert(pixel_key(argb, j), j as u32);
            }
            pos += len;
        } else {
            tokens.push(PixelToken::Literal(pos as u32));
            last_seen.insert(key, pos as u32);
            pos += 1;
        }
    }
    tokens
}

// ---------------------------------------------------------------------------
// VP8L bitstream
// ---------------------------------------------------------------------------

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
    let has_alpha = argb.chunks_exact(4).any(|p| p[0] != 255);

    let tokens = tokenize_pixels(argb, width);
    let (mut freq_g, mut freq_r, mut freq_b, mut freq_a, mut freq_d) = (
        vec![0u64; 280],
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
        }
    }

    let mut w = BitWriter::new();
    w.write_bits(0x2f, 8);
    w.write_bits(width - 1, 14);
    w.write_bits(height - 1, 14);
    w.write_bits(u32::from(has_alpha), 1);
    w.write_bits(0, 3);
    w.write_bits(0, 1);
    w.write_bits(0, 1);
    w.write_bits(0, 1);
    let enc_g = write_group_header(&mut w, &freq_g);
    let enc_r = write_group_header(&mut w, &freq_r);
    let enc_b = write_group_header(&mut w, &freq_b);
    let enc_a = write_group_header(&mut w, &freq_a);
    let enc_d = write_group_header(&mut w, &freq_d);

    for token in &tokens {
        match *token {
            PixelToken::Literal(idx) => {
                let i = idx as usize * 4;
                enc_g.emit(&mut w, usize::from(argb[i + 2]));
                enc_r.emit(&mut w, usize::from(argb[i + 1]));
                enc_b.emit(&mut w, usize::from(argb[i + 3]));
                enc_a.emit(&mut w, usize::from(argb[i]));
            }
            PixelToken::Match {
                len_prefix,
                dist_prefix,
            } => {
                enc_g.emit(&mut w, 256 + len_prefix.code as usize);
                w.write_bits(len_prefix.extra, len_prefix.extra_bits);
                enc_d.emit(&mut w, dist_prefix.code as usize);
                w.write_bits(dist_prefix.extra, dist_prefix.extra_bits);
            }
        }
    }
    Ok(w.finish())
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

/// Native lossless WebP still-image encoder.
pub struct WebpEncoder {
    width: u32,
    height: u32,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl WebpEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if builder.pixel_format != PixelFormat::None
            && !SUPPORTED_PIXEL_FORMATS.contains(&builder.pixel_format)
        {
            return Err(Error::InvalidArgument);
        }
        if let Some(lossless) = builder.options.get_bool("lossless")
            && !lossless
        {
            return Err(Error::InvalidArgument.with_context(
                "webp: lossy encoding needs a VP8 encoder, which does not exist in-tree",
            ));
        }
        Ok(Self {
            width: builder.width,
            height: builder.height,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    fn check_frame(&self, frame: &Frame) -> Result<()> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        bytes_per_pixel(video.format)?;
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

    fn encode_frame(&self, frame: &Frame) -> Result<Vec<u8>> {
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
            long_name: "WebP image encoder (lossless VP8L, native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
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
}
