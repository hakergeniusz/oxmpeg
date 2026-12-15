// VP8L lossless WebP decoding.
//
// Translated from the lossless half of FFmpeg's libavcodec/webp.c:
// canonical Huffman codes (simple and normal forms, code-length
// meta-code, repeats), meta-Huffman entropy images, LZ77 backward
// references with the short-distance table, the colour cache, and the
// inverse transforms (predictor, colour, subtract-green, colour
// indexing with pixel packing). Pixel storage is ARGB bytes
// (A, R, G, B per pixel), matching AV_PIX_FMT_ARGB memory layout.
// LGPL-2.1-or-later, same as FFmpeg.

use std::collections::HashMap;

use oxmpeg_core::error::{Error, Result};

const CACHE_INDEX_MULTIPLIER: u32 = 0x1E35_A7BD;
const ALPHABET_SIZES: [usize; 5] = [256 + 24, 256, 256, 256, 40];
const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const MAX_CODE_LENGTH: usize = 15;
pub(crate) const NUM_SHORT_DISTANCES: i32 = 120;

// Verbatim from FFmpeg's lz77_distance_offsets table in webp.c.
pub(crate) const LZ77_DISTANCE_OFFSETS: [(i32, i32); NUM_SHORT_DISTANCES as usize] = [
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

/// Least-significant-bit-first bit reader, as in FFmpeg's
/// `BITSTREAM_READER_LE` GetBitContext.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn get_bits(&mut self, count: u32) -> Result<u32> {
        debug_assert!(count <= 24);
        while self.bit_cnt < count {
            let byte = *self.data.get(self.byte_pos).ok_or(Error::InvalidData)?;
            self.byte_pos += 1;
            self.bit_buf |= u32::from(byte) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        let value = if count == 0 {
            0
        } else {
            self.bit_buf & ((1u32 << count) - 1)
        };
        self.bit_buf >>= count;
        self.bit_cnt -= count;
        Ok(value)
    }

    fn get_bits1(&mut self) -> Result<u32> {
        self.get_bits(1)
    }
}

enum HuffReader {
    Simple(Vec<u16>),
    Table {
        max_len: u8,
        map: HashMap<(u8, u32), u16>,
    },
}

impl HuffReader {
    fn symbol(&self, br: &mut BitReader<'_>) -> Result<u16> {
        match self {
            HuffReader::Simple(symbols) => {
                if symbols.len() == 1 {
                    Ok(symbols[0])
                } else {
                    Ok(symbols[br.get_bits1()? as usize])
                }
            }
            HuffReader::Table { max_len, map } => {
                let mut code: u32 = 0;
                for len in 1..=*max_len {
                    code = (code << 1) | br.get_bits1()?;
                    if let Some(sym) = map.get(&(len, code)) {
                        return Ok(*sym);
                    }
                }
                Err(Error::InvalidData)
            }
        }
    }

    /// Build a canonical Huffman reader from per-symbol code lengths,
    /// mirroring `huff_reader_build_canonical` including its
    /// one-symbol special case.
    fn build(code_lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u32; MAX_CODE_LENGTH + 1];
        for &len in code_lengths {
            if usize::from(len) > MAX_CODE_LENGTH {
                return Err(Error::InvalidData);
            }
            if len != 0 {
                counts[len as usize] += 1;
            }
        }
        let nb_codes: u32 = counts.iter().sum();
        if nb_codes == 0 {
            return Err(Error::InvalidData);
        }
        if nb_codes == 1 {
            let sym = code_lengths
                .iter()
                .position(|&len| len != 0)
                .ok_or(Error::InvalidData)? as u16;
            return Ok(HuffReader::Simple(vec![sym]));
        }
        let mut map = HashMap::with_capacity(nb_codes as usize);
        let mut code: u32 = 0;
        for len in 1..=MAX_CODE_LENGTH {
            for (sym, &sym_len) in code_lengths.iter().enumerate() {
                if sym_len != len as u8 {
                    continue;
                }
                if code >= (1u32 << len) {
                    return Err(Error::InvalidData);
                }
                map.insert((len as u8, code), sym as u16);
                code += 1;
            }
            code <<= 1;
        }
        Ok(HuffReader::Table {
            max_len: MAX_CODE_LENGTH as u8,
            map,
        })
    }
}

fn read_huffman_code_simple(br: &mut BitReader<'_>) -> Result<HuffReader> {
    let nb_symbols = br.get_bits1()? + 1;
    let first = if br.get_bits1()? != 0 {
        br.get_bits(8)? as u16
    } else {
        br.get_bits1()? as u16
    };
    let mut symbols = vec![first];
    if nb_symbols == 2 {
        symbols.push(br.get_bits(8)? as u16);
    }
    Ok(HuffReader::Simple(symbols))
}

fn read_huffman_code_normal(br: &mut BitReader<'_>, alphabet_size: usize) -> Result<HuffReader> {
    let num_codes = 4 + br.get_bits(4)? as usize;
    let mut code_length_lengths = [0u8; 19];
    for slot in CODE_LENGTH_ORDER.iter().take(num_codes) {
        code_length_lengths[*slot] = br.get_bits(3)? as u8;
    }
    let max_symbol = if br.get_bits1()? != 0 {
        let bits = 2 + 2 * br.get_bits(3)?;
        let max_symbol = 2 + br.get_bits(bits)? as usize;
        if max_symbol > alphabet_size {
            return Err(Error::InvalidData.with_context("vp8l: Huffman max symbol too large"));
        }
        max_symbol
    } else {
        alphabet_size
    };

    let code_len_reader = HuffReader::build(&code_length_lengths)?;
    let mut code_lengths = vec![0u8; alphabet_size];
    let mut prev_code_len: u8 = 8;
    let mut symbol = 0usize;
    let mut remaining = max_symbol;
    while symbol < alphabet_size {
        if remaining == 0 {
            break;
        }
        remaining -= 1;
        let code_len = u32::from(code_len_reader.symbol(br)?);
        if code_len < 16 {
            code_lengths[symbol] = code_len as u8;
            symbol += 1;
            if code_len != 0 {
                prev_code_len = code_len as u8;
            }
        } else {
            let (repeat, length) = match code_len {
                16 => (3 + br.get_bits(2)? as usize, prev_code_len),
                17 => (3 + br.get_bits(3)? as usize, 0),
                18 => (11 + br.get_bits(7)? as usize, 0),
                _ => return Err(Error::InvalidData),
            };
            if symbol + repeat > alphabet_size {
                return Err(Error::InvalidData);
            }
            for _ in 0..repeat {
                code_lengths[symbol] = length;
                symbol += 1;
            }
        }
    }
    HuffReader::build(&code_lengths[..symbol])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Primary,
    Entropy,
    Predictor,
    ColorTransform,
    ColorIndexing,
}

/// One entropy-coded sub-image, pixels stored as (A, R, G, B) quads.
struct SubImage {
    pixels: Vec<[u8; 4]>,
    width: usize,
    size_reduction: usize,
}

fn pack_pixel(p: [u8; 4]) -> u32 {
    // AV_RB32 of the ARGB memory layout.
    u32::from(p[0]) << 24 | u32::from(p[1]) << 16 | u32::from(p[2]) << 8 | u32::from(p[3])
}

fn unpack_pixel(v: u32) -> [u8; 4] {
    [(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
}

/// Decode one entropy-coded image, following FFmpeg's
/// `decode_entropy_coded_image`. For the primary image the pixel loop
/// runs over `reduced_width` columns; other roles use their own width.
fn decode_entropy_coded_image(
    br: &mut BitReader<'_>,
    role: Role,
    width: usize,
    height: usize,
    reduced_width: usize,
) -> Result<SubImage> {
    let count = oxmpeg_limits::checked_dims(width, height, 4, 1)
        .map_err(|_| Error::InvalidData.with_context("vp8l: image size out of range"))?;
    let npixels = count / 4;
    let mut pixels = vec![[0u8; 4]; npixels];

    let mut color_cache: Vec<u32> = Vec::new();
    let mut color_cache_bits: u32 = 0;
    if br.get_bits1()? != 0 {
        color_cache_bits = br.get_bits(4)?;
        if !(1..=11).contains(&color_cache_bits) {
            return Err(Error::InvalidData.with_context("vp8l: invalid colour cache bits"));
        }
        color_cache = vec![0u32; 1usize << color_cache_bits];
    }

    let mut entropy_image: Option<SubImage> = None;
    let mut nb_groups = 1usize;
    if role == Role::Primary && br.get_bits1()? != 0 {
        let (block_bits, blocks_w, blocks_h) = parse_block_size(br, reduced_width, height)?;
        let mut img = decode_entropy_coded_image(br, Role::Entropy, blocks_w, blocks_h, blocks_w)?;
        let mut max_group = 0u32;
        for p in &img.pixels {
            let group = (u32::from(p[1]) << 8) | u32::from(p[2]);
            max_group = max_group.max(group);
        }
        img.size_reduction = block_bits;
        nb_groups = max_group as usize + 1;
        entropy_image = Some(img);
    }

    let mut groups: Vec<HuffReader> = Vec::with_capacity(nb_groups * 5);
    for _ in 0..nb_groups {
        for j in 0..5 {
            let mut alphabet_size = ALPHABET_SIZES[j];
            if j == 0 && color_cache_bits > 0 {
                alphabet_size += 1usize << color_cache_bits;
            }
            let reader = if br.get_bits1()? != 0 {
                read_huffman_code_simple(br)?
            } else {
                read_huffman_code_normal(br, alphabet_size)?
            };
            groups.push(reader);
        }
    }

    let loop_width = if role == Role::Primary {
        reduced_width
    } else {
        width
    };
    if loop_width == 0 || height == 0 {
        return Err(Error::InvalidData);
    }

    let mut x = 0usize;
    let mut y = 0usize;
    while y < height {
        let group = match &entropy_image {
            Some(img) if img.size_reduction > 0 => {
                let gx = x >> img.size_reduction;
                let gy = y >> img.size_reduction;
                let p = img.pixels[gy * img.width + gx];
                ((u32::from(p[1]) << 8) | u32::from(p[2])) as usize
            }
            _ => 0,
        };
        if group >= nb_groups {
            return Err(Error::InvalidData.with_context("vp8l: Huffman group out of range"));
        }
        let hg = &groups[group * 5..group * 5 + 5];
        let v = hg[0].symbol(br)?;
        if v < 256 {
            // FFmpeg reads green (already read as `v`), then red, blue,
            // alpha - the order matters when readers consume bits.
            let red = hg[1].symbol(br)? as u8;
            let blue = hg[2].symbol(br)? as u8;
            let alpha = hg[3].symbol(br)? as u8;
            let pixel = [alpha, red, v as u8, blue];
            pixels[y * width + x] = pixel;
            if color_cache_bits > 0 {
                cache_put(&mut color_cache, color_cache_bits, pack_pixel(pixel));
            }
            x += 1;
            if x == loop_width {
                x = 0;
                y += 1;
            }
        } else if v < 256 + 24 {
            let prefix_code = i32::from(v) - 256;
            let length = if prefix_code < 4 {
                prefix_code + 1
            } else {
                let extra_bits = (prefix_code - 2) >> 1;
                let offset = (2 + (prefix_code & 1)) << extra_bits;
                offset + br.get_bits(extra_bits as u32)? as i32 + 1
            };
            let dist_prefix = hg[4].symbol(br)?;
            if dist_prefix > 39 {
                return Err(Error::InvalidData.with_context("vp8l: distance prefix too large"));
            }
            let prefix_code = i32::from(dist_prefix);
            let mut distance = if prefix_code < 4 {
                prefix_code + 1
            } else {
                let extra_bits = (prefix_code - 2) >> 1;
                let offset = (2 + (prefix_code & 1)) << extra_bits;
                offset + br.get_bits(extra_bits as u32)? as i32 + 1
            };

            let loop_w = loop_width as i32;
            if distance <= NUM_SHORT_DISTANCES {
                let (xi, yi) = LZ77_DISTANCE_OFFSETS[(distance - 1) as usize];
                distance = (xi + yi * loop_w).max(1);
            } else {
                distance -= NUM_SHORT_DISTANCES;
            }
            let (mut ref_x, mut ref_y) = (x as i32, y as i32);
            if distance <= x as i32 {
                ref_x -= distance;
                distance = 0;
            } else {
                ref_x = 0;
                distance -= x as i32;
            }
            while distance >= loop_w {
                ref_y -= 1;
                distance -= loop_w;
            }
            if distance > 0 {
                ref_x = loop_w - distance;
                ref_y -= 1;
            }
            ref_x = ref_x.max(0);
            ref_y = ref_y.max(0);
            if ref_y as usize == y && ref_x as usize >= x {
                return Err(Error::InvalidData.with_context("vp8l: LZ77 reference not behind"));
            }
            let (mut rx, mut ry) = (ref_x as usize, ref_y as usize);
            for _ in 0..length.max(0) {
                let src = pixels.get(ry * width + rx).copied().unwrap_or([0; 4]);
                pixels[y * width + x] = src;
                if color_cache_bits > 0 {
                    cache_put(&mut color_cache, color_cache_bits, pack_pixel(src));
                }
                x += 1;
                rx += 1;
                if x == loop_width {
                    x = 0;
                    y += 1;
                }
                if rx == loop_width {
                    rx = 0;
                    ry += 1;
                }
                if y == height || ry == height {
                    break;
                }
            }
        } else {
            let cache_idx = (v - (256 + 24)) as usize;
            if color_cache_bits == 0 || cache_idx >= color_cache.len() {
                return Err(
                    Error::InvalidData.with_context("vp8l: colour cache index out of range")
                );
            }
            pixels[y * width + x] = unpack_pixel(color_cache[cache_idx]);
            x += 1;
            if x == loop_width {
                x = 0;
                y += 1;
            }
        }
    }

    let meta_reduction = entropy_image.map_or(0, |img| img.size_reduction);
    Ok(SubImage {
        pixels,
        width,
        size_reduction: meta_reduction,
    })
}

fn cache_put(cache: &mut [u32], bits: u32, colour: u32) {
    let idx = (CACHE_INDEX_MULTIPLIER.wrapping_mul(colour) >> (32 - bits)) as usize;
    if idx < cache.len() {
        cache[idx] = colour;
    }
}

fn parse_block_size(br: &mut BitReader<'_>, w: usize, h: usize) -> Result<(usize, usize, usize)> {
    let block_bits = br.get_bits(3)? as usize + 2;
    let block = 1usize << block_bits;
    let blocks_w = w.div_ceil(block);
    let blocks_h = h.div_ceil(block);
    Ok((block_bits, blocks_w, blocks_h))
}

/// Inverse spatial predictors, one per FFmpeg `inv_predict_*` function.
/// Neighbour arithmetic follows the C source exactly, including its
/// operator precedence (`+` binds tighter than `>>`) and uint8 wrap.
fn inverse_predict(
    mode: u8,
    p_l: [u8; 4],
    p_tl: [u8; 4],
    p_t: [u8; 4],
    p_tr: [u8; 4],
) -> Result<[u8; 4]> {
    let avg = |a: u8, b: u8| -> i32 { (i32::from(a) + i32::from(b)) >> 1 };
    let mut out = [0u8; 4];
    match mode {
        0 => return Ok([0xFF, 0, 0, 0]),
        1 => out = p_l,
        2 => out = p_t,
        3 => out = p_tr,
        4 => out = p_tl,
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
            out = if diff <= 0 { p_t } else { p_l };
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
        _ => return Err(Error::InvalidData.with_context("vp8l: invalid predictor mode")),
    }
    Ok(out)
}

fn apply_predictor_transform(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    reduced_width: usize,
    predictor: &SubImage,
) -> Result<()> {
    for y in 0..height {
        for x in 0..reduced_width {
            let tx = x >> predictor.size_reduction;
            let ty = y >> predictor.size_reduction;
            let mut mode = predictor
                .pixels
                .get(ty * predictor.width + tx)
                .map_or(0, |p| p[2]);
            if x == 0 {
                mode = if y == 0 { 0 } else { 2 };
            } else if y == 0 {
                mode = 1;
            }
            if mode > 13 {
                return Err(Error::InvalidData.with_context("vp8l: invalid predictor mode"));
            }
            let get = |xx: usize, yy: usize| pixels[yy * width + xx];
            let p_l = if x > 0 { get(x - 1, y) } else { [0; 4] };
            let p_tl = if x > 0 && y > 0 {
                get(x - 1, y - 1)
            } else {
                [0; 4]
            };
            let p_t = if y > 0 { get(x, y - 1) } else { [0; 4] };
            let p_tr = if x == width - 1 {
                get(0, y)
            } else if y > 0 {
                get(x + 1, y - 1)
            } else {
                [0; 4]
            };
            let pred = inverse_predict(mode, p_l, p_tl, p_t, p_tr)?;
            let idx = y * width + x;
            for c in 0..4 {
                pixels[idx][c] = pixels[idx][c].wrapping_add(pred[c]);
            }
        }
    }
    Ok(())
}

fn signed_byte(v: u8) -> i32 {
    i32::from(v as i8)
}

fn colour_delta(colour_pred: u8, colour: u8) -> i32 {
    (signed_byte(colour_pred) * signed_byte(colour)) >> 5
}

fn apply_colour_transform(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    reduced_width: usize,
    colour_img: &SubImage,
) {
    for y in 0..height {
        for x in 0..reduced_width {
            let cx = x >> colour_img.size_reduction;
            let cy = y >> colour_img.size_reduction;
            let cp = colour_img.pixels[cy * colour_img.width + cx];
            let idx = y * width + x;
            let p = &mut pixels[idx];
            p[1] = p[1].wrapping_add(colour_delta(cp[3], p[2]) as u8);
            let delta = colour_delta(cp[2], p[2]) + colour_delta(cp[1], p[1]);
            p[3] = p[3].wrapping_add(delta as u8);
        }
    }
}

fn apply_subtract_green_transform(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    reduced_width: usize,
) {
    for y in 0..height {
        for x in 0..reduced_width {
            let p = &mut pixels[y * width + x];
            p[1] = p[1].wrapping_add(p[2]);
            p[3] = p[3].wrapping_add(p[2]);
        }
    }
}

fn apply_colour_indexing_transform(
    pixels: &mut [[u8; 4]],
    width: usize,
    height: usize,
    palette: &SubImage,
    reduced_width: &mut usize,
) -> Result<()> {
    if palette.size_reduction > 0 {
        let pixel_bits = 8u32 >> palette.size_reduction;
        let shift = palette.size_reduction;
        for y in 0..height {
            let mut line = Vec::with_capacity(width * 4);
            for p in &pixels[y * width..(y + 1) * width] {
                line.extend_from_slice(p);
            }
            let mut br = BitReader::new(&line);
            br.get_bits(16)?;
            let mut i = 0usize;
            for x in 0..width {
                let value = br.get_bits(pixel_bits)?;
                pixels[y * width + x][2] = value as u8;
                i += 1;
                if i == (1usize << shift) {
                    br.get_bits(24)?;
                    i = 0;
                }
            }
        }
    }
    for p in pixels.iter_mut() {
        let index = p[2] as usize;
        *p = palette.pixels.get(index).copied().unwrap_or([0, 0, 0, 0]);
    }
    *reduced_width = width;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Transform {
    Predictor,
    Colour,
    SubtractGreen,
    ColourIndexing,
}

/// Shared body of `vp8_lossless_decode_frame`: optionally the VP8L
/// signature/dimension header (absent for ALPH chunks), then transforms
/// followed by the primary entropy-coded image and inverse transforms
/// in reverse order.
fn decode_vp8l_body(
    br: &mut BitReader<'_>,
    is_alpha_chunk: bool,
    canvas_width: usize,
    canvas_height: usize,
) -> Result<(usize, usize, bool, Vec<[u8; 4]>)> {
    let (width, height, has_alpha) = if is_alpha_chunk {
        (canvas_width, canvas_height, true)
    } else {
        if br.get_bits(8)? != 0x2F {
            return Err(Error::InvalidData.with_context("vp8l: invalid lossless signature"));
        }
        let w = br.get_bits(14)? as usize + 1;
        let h = br.get_bits(14)? as usize + 1;
        let alpha = br.get_bits1()? != 0;
        if br.get_bits(3)? != 0 {
            return Err(Error::InvalidData.with_context("vp8l: invalid lossless version"));
        }
        (w, h, alpha)
    };
    oxmpeg_limits::check_dimensions(width, height)
        .map_err(|_| Error::InvalidData.with_context("vp8l: image size out of range"))?;

    let mut reduced_width = width;
    let mut transforms: Vec<Transform> = Vec::new();
    let mut used: u32 = 0;
    let mut predictor: Option<SubImage> = None;
    let mut colour: Option<SubImage> = None;
    let mut palette: Option<SubImage> = None;

    while br.get_bits1()? != 0 {
        let kind = br.get_bits(2)?;
        if used & (1 << kind) != 0 {
            return Err(Error::InvalidData.with_context("vp8l: transform used twice"));
        }
        used |= 1 << kind;
        match kind {
            0 => {
                let (block_bits, bw, bh) = parse_block_size(br, reduced_width, height)?;
                let mut img = decode_entropy_coded_image(br, Role::Predictor, bw, bh, bw)?;
                img.size_reduction = block_bits;
                predictor = Some(img);
                transforms.push(Transform::Predictor);
            }
            1 => {
                let (block_bits, bw, bh) = parse_block_size(br, reduced_width, height)?;
                let mut img = decode_entropy_coded_image(br, Role::ColorTransform, bw, bh, bw)?;
                img.size_reduction = block_bits;
                colour = Some(img);
                transforms.push(Transform::Colour);
            }
            2 => transforms.push(Transform::SubtractGreen),
            3 => {
                let index_size = br.get_bits(8)? as usize + 1;
                let width_bits = if index_size <= 2 {
                    3
                } else if index_size <= 4 {
                    2
                } else if index_size <= 16 {
                    1
                } else {
                    0
                };
                let mut img =
                    decode_entropy_coded_image(br, Role::ColorIndexing, index_size, 1, index_size)?;
                img.size_reduction = width_bits;
                if width_bits > 0 {
                    reduced_width = width.div_ceil(1usize << width_bits);
                }
                // Palette entries are delta-coded per component.
                for i in 1..img.pixels.len() {
                    let prev = img.pixels[i - 1];
                    for c in 0..4 {
                        img.pixels[i][c] = img.pixels[i][c].wrapping_add(prev[c]);
                    }
                }
                palette = Some(img);
                transforms.push(Transform::ColourIndexing);
            }
            _ => unreachable!(),
        }
    }

    let primary = decode_entropy_coded_image(br, Role::Primary, width, height, reduced_width)?;
    let mut pixels = primary.pixels;

    for transform in transforms.iter().rev() {
        match transform {
            Transform::Predictor => {
                let img = predictor.as_ref().ok_or(Error::InvalidData)?;
                apply_predictor_transform(&mut pixels, width, height, reduced_width, img)?;
            }
            Transform::Colour => {
                let img = colour.as_ref().ok_or(Error::InvalidData)?;
                apply_colour_transform(&mut pixels, width, height, reduced_width, img);
            }
            Transform::SubtractGreen => {
                apply_subtract_green_transform(&mut pixels, width, height, reduced_width);
            }
            Transform::ColourIndexing => {
                let img = palette.as_ref().ok_or(Error::InvalidData)?;
                apply_colour_indexing_transform(
                    &mut pixels,
                    width,
                    height,
                    img,
                    &mut reduced_width,
                )?;
            }
        }
    }

    Ok((width, height, has_alpha, pixels))
}

/// A decoded lossless image in packed ARGB byte order.
pub struct LosslessImage {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    pub argb: Vec<u8>,
}

fn pixels_to_argb(pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for p in pixels {
        out.extend_from_slice(p);
    }
    out
}

/// Decode a `VP8L` chunk payload (signature byte included).
pub fn decode_lossless(data: &[u8]) -> Result<LosslessImage> {
    let mut br = BitReader::new(data);
    let (width, height, has_alpha, pixels) = decode_vp8l_body(&mut br, false, 0, 0)?;
    Ok(LosslessImage {
        width: width as u32,
        height: height as u32,
        has_alpha,
        argb: pixels_to_argb(&pixels),
    })
}

/// Decode the VP8L-compressed alpha of an `ALPH` chunk (signature and
/// dimensions are absent; `width`/`height` are the image dimensions).
/// Returns the green byte of each decoded pixel, which is where the
/// alpha payload is stored, before alpha filtering is applied.
pub fn decode_alpha_lossless(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut br = BitReader::new(data);
    let (_, _, _, pixels) = decode_vp8l_body(&mut br, true, width as usize, height as usize)?;
    Ok(pixels.iter().map(|p| p[2]).collect())
}

fn alpha_filter_value(filter: u8, left: u8, top: u8, top_left: u8) -> u8 {
    match filter {
        1 => left,
        2 => top,
        3 => (i32::from(left) + i32::from(top) - i32::from(top_left)).clamp(0, 255) as u8,
        _ => 0,
    }
}

/// Inverse-filter a raw alpha plane in place, following FFmpeg's
/// `alpha_inverse_prediction`: first row horizontal, first column
/// vertical, the rest with the chunk's filter method (0 none).
pub fn apply_alpha_filter(alpha: &mut [u8], width: usize, height: usize, filter: u8) {
    if filter == 0 || width == 0 || height == 0 {
        return;
    }
    for x in 1..width {
        let v = alpha[x - 1];
        alpha[x] = alpha[x].wrapping_add(v);
    }
    for y in 1..height {
        let v = alpha[(y - 1) * width];
        alpha[y * width] = alpha[y * width].wrapping_add(v);
    }
    for y in 1..height {
        for x in 1..width {
            let idx = y * width + x;
            let value = alpha_filter_value(
                filter,
                alpha[idx - 1],
                alpha[idx - width],
                alpha[idx - width - 1],
            );
            alpha[idx] = alpha[idx].wrapping_add(value);
        }
    }
}
