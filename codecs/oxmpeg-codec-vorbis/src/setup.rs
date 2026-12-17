//! Vorbis identification and setup header parsing.
//!
//! Ported from FFmpeg `libavcodec/vorbisdec.c` (`vorbis_parse_id_hdr`,
//! `vorbis_parse_setup_hdr_*`) and the shared helpers in
//! `libavcodec/vorbis.c`.

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::codebook::{Codebook, nth_root};

/// `V_MAX_VLCS`: hard limit on codebook entries.
const V_MAX_VLCS: usize = 1 << 16;
/// `V_MAX_PARTITIONS`: hard limit on residue partitions.
const V_MAX_PARTITIONS: usize = 1 << 20;

fn invalid(msg: &str) -> Error {
    Error::InvalidData.with_context(msg.to_string())
}

/// `ilog(i)` from `vorbis.h`: `av_log2(2 * i)`.
pub fn ilog(i: u32) -> u32 {
    if i == 0 {
        return 0;
    }
    let v = i.wrapping_mul(2);
    31 - v.leading_zeros()
}

/// Parse the identification header body (after the packet type byte).
#[derive(Debug, Clone)]
pub struct VorbisIdHeader {
    pub version: u32,
    pub channels: usize,
    pub sample_rate: u32,
    pub bitrate_maximum: u32,
    pub bitrate_nominal: u32,
    pub bitrate_minimum: u32,
    /// `[small, large]` block sizes.
    pub blocksize: [usize; 2],
}

pub fn parse_id_header(br: &mut BitReader<'_>) -> Result<VorbisIdHeader> {
    let mut sig = [0u8; 6];
    for b in &mut sig {
        *b = br.bits(8) as u8;
    }
    if &sig != b"vorbis" {
        return Err(invalid("vorbis id header: no vorbis signature"));
    }

    let version = br.bits(32);
    let channels = br.bits(8) as usize;
    if channels == 0 {
        return Err(invalid("vorbis id header: invalid number of channels"));
    }
    let sample_rate = br.bits(32);
    if sample_rate == 0 {
        return Err(invalid("vorbis id header: invalid sample rate"));
    }
    let bitrate_maximum = br.bits(32);
    let bitrate_nominal = br.bits(32);
    let bitrate_minimum = br.bits(32);
    let bl0 = br.bits(4);
    let bl1 = br.bits(4);
    if !(6..=13).contains(&bl0) || !(6..=13).contains(&bl1) || bl1 < bl0 {
        return Err(invalid("vorbis id header: illegal blocksize"));
    }
    if !br.bit() {
        return Err(invalid("vorbis id header: framing flag not set"));
    }

    Ok(VorbisIdHeader {
        version,
        channels,
        sample_rate,
        bitrate_maximum,
        bitrate_nominal,
        bitrate_minimum,
        blocksize: [1usize << bl0, 1usize << bl1],
    })
}

/// Floor configuration.
pub enum Floor {
    Floor0(Floor0),
    Floor1(Box<Floor1>),
}

pub struct Floor0 {
    pub order: u8,
    pub bark_map_size: u16,
    pub map: [Vec<i32>; 2],
    pub map_size: [usize; 2],
    pub amplitude_bits: u8,
    pub amplitude_offset: u8,
    pub book_list: Vec<u8>,
    pub lsp: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Floor1Entry {
    pub x: u16,
    pub sort: u16,
    pub low: u16,
    pub high: u16,
}

pub struct Floor1 {
    pub partitions: usize,
    pub partition_class: [u8; 32],
    pub class_dimensions: [u8; 16],
    pub class_subclasses: [u8; 16],
    pub class_masterbook: [u8; 16],
    pub subclass_books: [[i16; 8]; 16],
    pub multiplier: u8,
    pub x_list_dim: usize,
    pub list: Vec<Floor1Entry>,
}

pub struct Residue {
    pub residue_type: u16,
    pub begin: u32,
    pub end: u32,
    pub partition_size: u32,
    pub classifications: u8,
    pub classbook: u8,
    pub books: [[i16; 8]; 64],
    pub maxpass: u8,
    pub ptns_to_read: usize,
    pub classifs: Vec<u8>,
}

pub struct Mapping {
    pub submaps: u8,
    pub coupling_steps: usize,
    pub magnitude: Vec<u8>,
    pub angle: Vec<u8>,
    pub mux: Vec<u8>,
    pub submap_floor: [u8; 16],
    pub submap_residue: [u8; 16],
}

pub struct Mode {
    pub blockflag: bool,
    pub mapping: u8,
}

pub struct VorbisSetup {
    pub codebooks: Vec<Codebook>,
    pub floors: Vec<Floor>,
    pub residues: Vec<Residue>,
    pub mappings: Vec<Mapping>,
    pub modes: Vec<Mode>,
}

/// `vorbisfloat2float`: the packed 32-bit float format used by Vorbis
/// headers.
fn vorbisfloat2float(val: u32) -> f32 {
    let mut mant = (val & 0x1f_ffff) as f32;
    let exp = ((val & 0x7fe0_0000) >> 21) as i32;
    if val & 0x8000_0000 != 0 {
        mant = -mant;
    }
    mant * 2.0f32.powi(exp - 20 - 768)
}

/// Parse the setup header body (after the packet type byte).
pub fn parse_setup_header(
    br: &mut BitReader<'_>,
    channels: usize,
    blocksize: &[usize; 2],
) -> Result<VorbisSetup> {
    let mut sig = [0u8; 6];
    for b in &mut sig {
        *b = br.bits(8) as u8;
    }
    if &sig != b"vorbis" {
        return Err(invalid("vorbis setup header: no vorbis signature"));
    }

    let codebooks = parse_codebooks(br)?;
    parse_tdtransforms(br)?;
    let floors = parse_floors(br, &codebooks, blocksize)?;
    let residues = parse_residues(br, &codebooks, channels)?;
    let mappings = parse_mappings(br, channels, floors.len(), residues.len())?;
    let modes = parse_modes(br, mappings.len())?;

    if !br.bit() {
        return Err(invalid("vorbis setup header: framing flag unset"));
    }

    Ok(VorbisSetup {
        codebooks,
        floors,
        residues,
        mappings,
        modes,
    })
}

fn parse_codebooks(br: &mut BitReader<'_>) -> Result<Vec<Codebook>> {
    let count = br.bits(8) as usize + 1;
    let mut codebooks = Vec::with_capacity(count);

    for cb in 0..count {
        if br.bits(24) != 0x0056_4342 {
            return Err(invalid("vorbis codebook: corrupt sync pattern"));
        }
        let dimensions = br.bits(16) as usize;
        if dimensions == 0 || dimensions > 16 {
            return Err(invalid("vorbis codebook: invalid dimensions"));
        }
        let mut entries = br.bits(24) as usize;
        if entries > V_MAX_VLCS {
            return Err(invalid("vorbis codebook: too many entries"));
        }
        let ordered = br.bit();

        let mut lengths = vec![0u8; entries];
        let mut used_entries = 0usize;
        if !ordered {
            if br.bit() {
                // Sparse.
                for len in lengths.iter_mut() {
                    if br.bit() {
                        *len = br.bits(5) as u8 + 1;
                        used_entries += 1;
                    }
                }
            } else {
                used_entries = entries;
                for len in lengths.iter_mut() {
                    *len = br.bits(5) as u8 + 1;
                }
            }
        } else {
            let mut current_entry = 0usize;
            let mut current_length = br.bits(5) + 1;
            used_entries = entries;
            while current_entry < used_entries && current_length <= 32 {
                let number = br.bits(ilog((entries - current_entry) as u32) as usize) as usize;
                for i in current_entry..current_entry + number {
                    if i < entries {
                        lengths[i] = current_length as u8;
                    }
                }
                current_entry += number;
                current_length += 1;
            }
            if current_entry > used_entries {
                return Err(invalid("vorbis codebook: more code lengths than entries"));
            }
        }

        let lookup_type = br.bits(4) as u8;
        let mut codevectors = Vec::new();
        if lookup_type == 1 {
            let lookup_values = nth_root(entries as u32, dimensions as u32) as usize;
            let minimum_value = vorbisfloat2float(br.bits(32));
            let delta_value = vorbisfloat2float(br.bits(32));
            let value_bits = br.bits(4) as usize + 1;
            let sequence_p = br.bit();
            if !minimum_value.is_finite() || !delta_value.is_finite() {
                return Err(invalid("vorbis codebook: non-finite VQ range"));
            }

            let mut multiplicands = vec![0u32; lookup_values.max(1)];
            for m in multiplicands.iter_mut().take(lookup_values) {
                *m = br.bits(value_bits);
            }

            codevectors = vec![0f32; used_entries * dimensions];
            let mut j = 0usize;
            for i in 0..entries {
                if lengths[i] != 0 {
                    let mut last = 0f32;
                    let mut lookup_offset = i;
                    for k in 0..dimensions {
                        let multiplicand_offset = lookup_offset % lookup_values;
                        let v = multiplicands[multiplicand_offset] as f32 * delta_value
                            + minimum_value
                            + last;
                        codevectors[j * dimensions + k] = v;
                        if sequence_p {
                            last = v;
                        }
                        lookup_offset /= lookup_values;
                    }
                    lengths[j] = lengths[i];
                    j += 1;
                }
            }
            if j != used_entries {
                return Err(invalid("vorbis codebook: VQ compaction mismatch"));
            }
            entries = used_entries;
        } else if lookup_type >= 2 {
            return Err(invalid("vorbis codebook: unsupported lookup type"));
        }

        tracing::trace!(cb, dimensions, entries, lookup_type, "vorbis codebook");
        codebooks.push(Codebook::new(dimensions, &lengths[..entries], codevectors)?);
    }

    Ok(codebooks)
}

fn parse_tdtransforms(br: &mut BitReader<'_>) -> Result<()> {
    let count = br.bits(6) as usize + 1;
    for _ in 0..count {
        if br.bits(16) != 0 {
            return Err(invalid("vorbis: time domain transform data nonzero"));
        }
    }
    Ok(())
}

fn parse_floors(
    br: &mut BitReader<'_>,
    codebooks: &[Codebook],
    blocksize: &[usize; 2],
) -> Result<Vec<Floor>> {
    let count = br.bits(6) as usize + 1;
    let mut floors = Vec::with_capacity(count);

    for i in 0..count {
        let floor_type = br.bits(16);
        tracing::trace!(i, floor_type, "vorbis floor");
        match floor_type {
            1 => {
                let mut maximum_class: i32 = -1;
                let partitions = br.bits(5) as usize;
                let mut partition_class = [0u8; 32];
                for j in 0..partitions {
                    partition_class[j] = br.bits(4) as u8;
                    if partition_class[j] as i32 > maximum_class {
                        maximum_class = partition_class[j] as i32;
                    }
                }

                let mut class_dimensions = [0u8; 16];
                let mut class_subclasses = [0u8; 16];
                let mut class_masterbook = [0u8; 16];
                let mut subclass_books = [[0i16; 8]; 16];
                for j in 0..=maximum_class as usize {
                    class_dimensions[j] = br.bits(3) as u8 + 1;
                    class_subclasses[j] = br.bits(2) as u8;
                    if class_subclasses[j] != 0 {
                        class_masterbook[j] = br.bits(8) as u8;
                        if class_masterbook[j] as usize >= codebooks.len() {
                            return Err(invalid("vorbis floor1: masterbook out of range"));
                        }
                    }
                    for k in 0..(1usize << class_subclasses[j]) {
                        let bits = br.bits(8) as i16 - 1;
                        if bits != -1 && bits as usize >= codebooks.len() {
                            return Err(invalid("vorbis floor1: subclass book out of range"));
                        }
                        subclass_books[j][k] = bits;
                    }
                }

                let multiplier = br.bits(2) as u8 + 1;
                let mut x_list_dim = 2usize;
                for j in 0..partitions {
                    x_list_dim += class_dimensions[partition_class[j] as usize] as usize;
                }

                let rangebits = br.bits(4);
                if rangebits == 0 && partitions != 0 {
                    return Err(invalid("vorbis floor1: rangebits 0 violates the spec"));
                }
                let rangemax = 1usize << rangebits;
                if rangemax > blocksize[1] / 2 {
                    return Err(invalid(
                        "vorbis floor1: floor value too large for blocksize",
                    ));
                }

                let mut list = vec![Floor1Entry::default(); x_list_dim];
                list[0].x = 0;
                list[1].x = rangemax as u16;
                let mut floor1_values = 2usize;
                for j in 0..partitions {
                    for _ in 0..class_dimensions[partition_class[j] as usize] {
                        list[floor1_values].x = br.bits(rangebits as usize) as u16;
                        floor1_values += 1;
                    }
                }
                ready_floor1_list(&mut list)?;

                floors.push(Floor::Floor1(Box::new(Floor1 {
                    partitions,
                    partition_class,
                    class_dimensions,
                    class_subclasses,
                    class_masterbook,
                    subclass_books,
                    multiplier,
                    x_list_dim,
                    list,
                })));
            }
            0 => {
                let order = br.bits(8) as u8;
                if order == 0 {
                    return Err(invalid("vorbis floor0: order is 0"));
                }
                let rate = br.bits(16) as u16;
                if rate == 0 {
                    return Err(invalid("vorbis floor0: rate is 0"));
                }
                let bark_map_size = br.bits(16) as u16;
                if bark_map_size == 0 {
                    return Err(invalid("vorbis floor0: bark map size is 0"));
                }
                let amplitude_bits = br.bits(6) as u8;
                let amplitude_offset = br.bits(8) as u8;
                let num_books = br.bits(4) as usize + 1;

                let mut book_list = vec![0u8; num_books];
                let mut max_codebook_dim = 0usize;
                for book in book_list.iter_mut() {
                    let idx = br.bits(8) as usize;
                    if idx >= codebooks.len() {
                        return Err(invalid("vorbis floor0: book index out of range"));
                    }
                    *book = idx as u8;
                    max_codebook_dim = max_codebook_dim.max(codebooks[idx].dimensions);
                }

                let (map, map_size) = create_map(rate, bark_map_size, blocksize);
                let lsp = vec![0f32; order as usize + 1 + max_codebook_dim];

                floors.push(Floor::Floor0(Floor0 {
                    order,
                    bark_map_size,
                    map,
                    map_size,
                    amplitude_bits,
                    amplitude_offset,
                    book_list,
                    lsp,
                }));
            }
            _ => return Err(invalid("vorbis: invalid floor type")),
        }
    }
    Ok(floors)
}

/// `BARK` macro from `vorbisdec.c`.
fn bark(x: f32) -> f64 {
    13.1f32 as f64 * ((0.00074f32 * x) as f64).atan()
        + 2.24f32 as f64 * ((1.85e-8f32 * x * x) as f64).atan()
        + (1e-4f32 * x) as f64
}

pub(crate) fn create_map(
    rate: u16,
    bark_map_size: u16,
    blocksize: &[usize; 2],
) -> ([Vec<i32>; 2], [usize; 2]) {
    let mut map: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
    let mut map_size = [0usize; 2];
    for blockflag in 0..2 {
        let n = blocksize[blockflag] / 2;
        let mut m = vec![0i32; n + 1];
        let scale = bark_map_size as f64 / bark(rate as f32 / 2.0);
        for (idx, slot) in m.iter_mut().take(n).enumerate() {
            let x = rate as f32 * idx as f32 / (2.0 * n as f32);
            let mut v = (bark(x) * scale).floor() as i32;
            if (bark_map_size as i32 - 1) < v {
                v = bark_map_size as i32 - 1;
            }
            *slot = v;
        }
        m[n] = -1;
        map[blockflag] = m;
        map_size[blockflag] = n;
    }
    (map, map_size)
}

/// `ff_vorbis_ready_floor1_list`: precompute neighbour and sort order for
/// floor 1 X coordinates.
pub(crate) fn ready_floor1_list(list: &mut [Floor1Entry]) -> Result<()> {
    let values = list.len();
    list[0].sort = 0;
    list[1].sort = 1;
    for i in 2..values {
        list[i].low = 0;
        list[i].high = 1;
        list[i].sort = i as u16;
        for j in 2..i {
            let tmp = list[j].x;
            if tmp < list[i].x {
                if tmp > list[list[i].low as usize].x {
                    list[i].low = j as u16;
                }
            } else if tmp < list[list[i].high as usize].x {
                list[i].high = j as u16;
            }
        }
    }
    for i in 0..values - 1 {
        for j in i + 1..values {
            if list[i].x == list[j].x {
                return Err(invalid("vorbis floor1: duplicate X coordinate"));
            }
            if list[list[i].sort as usize].x > list[list[j].sort as usize].x {
                let (si, sj) = (list[i].sort, list[j].sort);
                list[i].sort = sj;
                list[j].sort = si;
            }
        }
    }
    Ok(())
}

fn parse_residues(
    br: &mut BitReader<'_>,
    codebooks: &[Codebook],
    channels: usize,
) -> Result<Vec<Residue>> {
    let count = br.bits(6) as usize + 1;
    let mut residues = Vec::with_capacity(count);

    for _ in 0..count {
        let residue_type = br.bits(16) as u16;
        let begin = br.bits(24);
        let end = br.bits(24);
        let partition_size = br.bits(24) + 1;
        if begin > end || (end - begin) / partition_size > V_MAX_PARTITIONS.min(65535) as u32 {
            return Err(invalid("vorbis residue: partition out of bounds"));
        }

        let classifications = br.bits(6) as u8 + 1;
        let classbook = br.bits(8) as u8;
        if classbook as usize >= codebooks.len() {
            return Err(invalid("vorbis residue: classbook out of range"));
        }

        let ptns_to_read = ((end - begin) / partition_size) as usize;
        let classifs = vec![0u8; ptns_to_read * channels];

        let mut cascade = [0u8; 64];
        for c in cascade.iter_mut().take(classifications as usize) {
            let low_bits = br.bits(3);
            let mut high_bits = 0;
            if br.bit() {
                high_bits = br.bits(5);
            }
            *c = ((high_bits << 3) + low_bits) as u8;
        }

        let mut books = [[-1i16; 8]; 64];
        let mut maxpass = 0u8;
        for j in 0..classifications as usize {
            for k in 0..8 {
                if cascade[j] & (1 << k) != 0 {
                    let book = br.bits(8) as u8;
                    if book as usize >= codebooks.len() {
                        return Err(invalid("vorbis residue: book out of range"));
                    }
                    books[j][k] = book as i16;
                    if k as u8 > maxpass {
                        maxpass = k as u8;
                    }
                }
            }
        }

        residues.push(Residue {
            residue_type,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books,
            maxpass,
            ptns_to_read,
            classifs,
        });
    }
    Ok(residues)
}

fn parse_mappings(
    br: &mut BitReader<'_>,
    channels: usize,
    floor_count: usize,
    residue_count: usize,
) -> Result<Vec<Mapping>> {
    let count = br.bits(6) as usize + 1;
    let mut mappings = Vec::with_capacity(count);

    for _ in 0..count {
        if br.bits(16) != 0 {
            return Err(invalid("vorbis mapping: non-zero mapping type"));
        }
        let submaps = if br.bit() { br.bits(4) as u8 + 1 } else { 1 };

        let mut coupling_steps = 0usize;
        let mut magnitude = Vec::new();
        let mut angle = Vec::new();
        if br.bit() {
            coupling_steps = br.bits(8) as usize + 1;
            if channels < 2 {
                return Err(invalid(
                    "vorbis mapping: coupling with less than 2 channels",
                ));
            }
            magnitude = vec![0u8; coupling_steps];
            angle = vec![0u8; coupling_steps];
            let bits = ilog((channels - 1) as u32) as usize;
            for j in 0..coupling_steps {
                let m = br.bits(bits) as u8;
                if m as usize >= channels {
                    return Err(invalid("vorbis mapping: magnitude channel out of range"));
                }
                let a = br.bits(bits) as u8;
                if a as usize >= channels {
                    return Err(invalid("vorbis mapping: angle channel out of range"));
                }
                magnitude[j] = m;
                angle[j] = a;
            }
        }

        if br.bits(2) != 0 {
            return Err(invalid("vorbis mapping: reserved bits set"));
        }

        let mut mux = Vec::new();
        if submaps > 1 {
            mux = vec![0u8; channels];
            for m in mux.iter_mut() {
                *m = br.bits(4) as u8;
            }
        }

        let mut submap_floor = [0u8; 16];
        let mut submap_residue = [0u8; 16];
        for j in 0..submaps as usize {
            br.skip(8); // Time configuration; must be zero per the spec.
            submap_floor[j] = br.bits(8) as u8;
            if submap_floor[j] as usize >= floor_count {
                return Err(invalid("vorbis mapping: submap floor out of range"));
            }
            submap_residue[j] = br.bits(8) as u8;
            if submap_residue[j] as usize >= residue_count {
                return Err(invalid("vorbis mapping: submap residue out of range"));
            }
        }

        mappings.push(Mapping {
            submaps,
            coupling_steps,
            magnitude,
            angle,
            mux,
            submap_floor,
            submap_residue,
        });
    }
    Ok(mappings)
}

fn parse_modes(br: &mut BitReader<'_>, mapping_count: usize) -> Result<Vec<Mode>> {
    let count = br.bits(6) as usize + 1;
    let mut modes = Vec::with_capacity(count);

    for _ in 0..count {
        let blockflag = br.bit();
        let windowtype = br.bits(16) as u16;
        let transformtype = br.bits(16) as u16;
        if windowtype != 0 || transformtype != 0 {
            tracing::warn!(
                windowtype,
                transformtype,
                "vorbis mode: window/transform type must be 0"
            );
        }
        let mapping = br.bits(8) as u8;
        if mapping as usize >= mapping_count {
            return Err(invalid("vorbis mode: mapping out of range"));
        }
        modes.push(Mode { blockflag, mapping });
    }
    Ok(modes)
}
