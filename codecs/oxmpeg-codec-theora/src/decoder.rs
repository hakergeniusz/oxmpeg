// Theora/VP3 decoder: frame decoding, coefficient unpacking, dequantization
// and rendering. Translated from FFmpeg's libavcodec/vp3.c
// (`vp3_decode_frame`, `unpack_superblocks`, `unpack_modes`,
// `unpack_vectors`, `unpack_block_qpis`, `unpack_vlcs`, `unpack_dct_coeffs`,
// `reverse_dc_prediction`, `vp3_dequant`, `render_slice`, `apply_loop_filter`,
// `init_dequantizer`, `init_loop_filter`, `init_block_mapping`).
// LGPL-2.1-or-later, same as FFmpeg.
//
// Scope: the keyframe (intra) path with a single quality index per frame.
// Inter frames and multi-QP frames are reported as unsupported.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use tracing::{debug, trace, warn};

use crate::bitreader::BitReader;
use crate::header::{self, IdentHeader, SetupTables};
use crate::huffman::HuffmanTable;
use crate::idct;
use crate::loopfilter::{self, BoundingValues};
use crate::tables;

const FRAGMENT_PIXELS: usize = 8;

const MODE_INTRA: u8 = 1;
const MODE_COPY: u8 = 8;

/// One 8x8 block of a plane (`Vp3Fragment`).
#[derive(Debug, Clone, Copy, Default)]
struct Fragment {
    dc: i16,
    coding_method: u8,
    qpi: u8,
}

/// Lengths of the static superblock run-length VLC (`vp3data.h`).
const SUPERBLOCK_RUN_LENGTH_VLC_LENS: [u8; 34] = [
    1, 3, 3, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 6,
];

/// Maximum length of a single long bit run for superblock coding or block
/// QPs; Theora special-cases this to read a bit instead of flipping it.
const MAXIMUM_LONG_BIT_RUN: i32 = 4129;

/// Hilbert-order offsets of the 16 blocks inside a superblock.
const HILBERT_OFFSET: [[usize; 2]; 16] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 3],
    [1, 2],
    [2, 2],
    [2, 3],
    [3, 3],
    [3, 2],
    [3, 1],
    [2, 1],
    [2, 0],
    [3, 0],
];

/// JPEG zigzag order (`ff_zigzag_direct`).
const ZIGZAG_DIRECT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[inline]
fn transpose(x: usize) -> usize {
    (x >> 3) | ((x & 7) << 3)
}

/// Predictor transform table for DC prediction (`predictor_transform`).
const PREDICTOR_TRANSFORM: [[i32; 4]; 16] = [
    [0, 0, 0, 0],
    [0, 0, 0, 128],      // PL
    [0, 0, 128, 0],      // PUR
    [0, 0, 53, 75],      // PUR|PL
    [0, 128, 0, 0],      // PU
    [0, 64, 0, 64],      // PU |PL
    [0, 128, 0, 0],      // PU |PUR
    [0, 0, 53, 75],      // PU |PUR|PL
    [128, 0, 0, 0],      // PUL
    [0, 0, 0, 128],      // PUL|PL
    [64, 0, 64, 0],      // PUL|PUR
    [0, 0, 53, 75],      // PUL|PUR|PL
    [0, 128, 0, 0],      // PUL|PU
    [-104, 116, 0, 116], // PUL|PU |PL
    [24, 80, 24, 0],     // PUL|PU |PUR
    [-104, 116, 0, 116], // PUL|PU |PUR|PL
];

/// Which frame types may predict from each other (`compatible_frame`).
const COMPATIBLE_FRAME: [u8; 9] = [1, 0, 1, 1, 1, 2, 2, 1, 3];

const PUL: u32 = 8;
const PU: u32 = 4;
const PUR: u32 = 2;
const PL: u32 = 1;

/// Native Theora decoder.
pub struct TheoraDecoder {
    #[allow(dead_code)]
    params: CodecParameters,
    output_queue: VecDeque<Frame>,
    draining: bool,
    codec_descriptor: CodecDescriptor,

    ident: Option<IdentHeader>,
    setup: Option<SetupTables>,
    coeff_vlc: Vec<HuffmanTable>,

    // Geometry, derived from the identification header (`vp3_decode_init`).
    width: usize,
    height: usize,
    chroma_x_shift: usize,
    chroma_y_shift: usize,
    y_sb_width: usize,
    y_sb_height: usize,
    c_sb_width: usize,
    c_sb_height: usize,
    superblock_count: usize,
    u_sb_start: usize,
    v_sb_start: usize,
    macroblock_width: usize,
    macroblock_height: usize,
    macroblock_count: usize,
    frag_width: [usize; 2],
    frag_height: [usize; 2],
    frag_count: usize,
    frag_start: [usize; 3],

    // Per-block state.
    all_fragments: Vec<Fragment>,
    superblock_fragments: Vec<i32>,
    kf_coded_fragments: [Vec<usize>; 3],
    num_kf_coded_fragment: [i32; 3],

    // Coefficient tokens (`dct_tokens` in the C code).
    dct_tokens_base: Vec<i16>,
    dct_pos: [[usize; 64]; 3],
    num_coded_frags: [[i32; 64]; 3],
    /// Static run-length VLC used by `unpack_block_qpis`.
    superblock_run_length_vlc: HuffmanTable,

    // Quantization.
    qmat: [[[[i16; 64]; 3]; 2]; 3],
    qps: [i32; 3],
    nqps: usize,

    idct_permutation: [usize; 64],
    idct_scantable: [usize; 64],

    bounding: BoundingValues,
    skip_loop_filter: bool,
    frame_count: u64,
}

impl TheoraDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        let mut dec = Self {
            params,
            output_queue: VecDeque::new(),
            draining: false,
            codec_descriptor: CodecDescriptor {
                id: CodecId::Theora,
                media_type: MediaType::Video,
                name: "theora",
                long_name: "Theora Video",
                properties: CodecProperties::LOSSY,
                profiles: &[],
            },
            ident: None,
            setup: None,
            coeff_vlc: Vec::new(),
            width: 0,
            height: 0,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            y_sb_width: 0,
            y_sb_height: 0,
            c_sb_width: 0,
            c_sb_height: 0,
            superblock_count: 0,
            u_sb_start: 0,
            v_sb_start: 0,
            macroblock_width: 0,
            macroblock_height: 0,
            macroblock_count: 0,
            frag_width: [0; 2],
            frag_height: [0; 2],
            frag_count: 0,
            frag_start: [0; 3],
            all_fragments: Vec::new(),
            superblock_fragments: Vec::new(),
            kf_coded_fragments: [Vec::new(), Vec::new(), Vec::new()],
            num_kf_coded_fragment: [-1; 3],
            dct_tokens_base: Vec::new(),
            dct_pos: [[0; 64]; 3],
            num_coded_frags: [[0; 64]; 3],
            superblock_run_length_vlc: HuffmanTable::default(),
            qmat: [[[[0; 64]; 3]; 2]; 3],
            qps: [-1; 3],
            nqps: 0,
            idct_permutation: [0; 64],
            idct_scantable: [0; 64],
            bounding: BoundingValues::new(0),
            skip_loop_filter: true,
            frame_count: 0,
        };
        for i in 0..64 {
            dec.idct_permutation[i] = transpose(i);
            dec.idct_scantable[i] = transpose(ZIGZAG_DIRECT[i]);
        }
        if !dec.params.extradata.is_empty() {
            dec.parse_extradata()?;
        }
        Ok(dec)
    }

    /// Parse Xiph-packed identification, comment and setup headers.
    fn parse_extradata(&mut self) -> Result<()> {
        let extradata = self.params.extradata.clone();
        let [h0, _h1, h2] = header::split_xiph_headers(&extradata)?;
        let ident = header::parse_ident(h0)?;
        let setup = header::parse_setup(h2, ident.version)?;
        self.set_headers(ident, setup)
    }

    fn set_headers(&mut self, ident: IdentHeader, setup: SetupTables) -> Result<()> {
        self.ident = Some(ident);
        self.setup = Some(setup);
        self.configure()
    }

    /// Rebuild geometry-dependent state after (new) headers
    /// (`vp3_decode_init` + `allocate_tables` + `init_block_mapping`).
    fn configure(&mut self) -> Result<()> {
        let ident = self.ident.as_ref().ok_or(Error::InvalidData)?;
        let setup = self.setup.as_ref().ok_or(Error::InvalidData)?;

        let (cx, cy) = ident.pixel_format.chroma_shifts();
        self.chroma_x_shift = cx as usize;
        self.chroma_y_shift = cy as usize;

        // FFmpeg: s->width = FFALIGN(avctx->coded_width, 16).
        self.width = (ident.width as usize + 15) & !15;
        self.height = (ident.height as usize + 15) & !15;

        self.y_sb_width = self.width.div_ceil(32);
        self.y_sb_height = self.height.div_ceil(32);
        let y_sb_count = self.y_sb_width * self.y_sb_height;

        let c_width = self.width >> self.chroma_x_shift;
        let c_height = self.height >> self.chroma_y_shift;
        self.c_sb_width = c_width.div_ceil(32);
        self.c_sb_height = c_height.div_ceil(32);
        let c_sb_count = self.c_sb_width * self.c_sb_height;

        self.superblock_count = y_sb_count + 2 * c_sb_count;
        self.u_sb_start = y_sb_count;
        self.v_sb_start = self.u_sb_start + c_sb_count;

        self.macroblock_width = self.width.div_ceil(16);
        self.macroblock_height = self.height.div_ceil(16);
        self.macroblock_count = self.macroblock_width * self.macroblock_height;

        self.frag_width[0] = self.width / FRAGMENT_PIXELS;
        self.frag_height[0] = self.height / FRAGMENT_PIXELS;
        self.frag_width[1] = self.frag_width[0] >> self.chroma_x_shift;
        self.frag_height[1] = self.frag_height[0] >> self.chroma_y_shift;

        let y_frag_count = self.frag_width[0] * self.frag_height[0];
        let c_frag_count = self.frag_width[1] * self.frag_height[1];
        self.frag_count = y_frag_count + 2 * c_frag_count;
        self.frag_start = [0, y_frag_count, y_frag_count + c_frag_count];

        // init_block_mapping: superblock -> fragment indexes.
        self.superblock_fragments = vec![-1i32; self.superblock_count * 16];
        let mut j = 0usize;
        for plane in 0..3 {
            let sb_width = if plane > 0 {
                self.c_sb_width
            } else {
                self.y_sb_width
            };
            let sb_height = if plane > 0 {
                self.c_sb_height
            } else {
                self.y_sb_height
            };
            let fw = self.frag_width[usize::from(plane > 0)];
            let fh = self.frag_height[usize::from(plane > 0)];
            for sb_y in 0..sb_height {
                for sb_x in 0..sb_width {
                    for h in HILBERT_OFFSET {
                        let x = 4 * sb_x + h[0];
                        let y = 4 * sb_y + h[1];
                        self.superblock_fragments[j] = if x < fw && y < fh {
                            (self.frag_start[plane] + y * fw + x) as i32
                        } else {
                            -1
                        };
                        j += 1;
                    }
                }
            }
        }

        self.all_fragments = vec![Fragment::default(); self.frag_count];
        for p in 0..3 {
            self.num_kf_coded_fragment[p] = -1;
            self.kf_coded_fragments[p].clear();
        }
        self.dct_tokens_base = vec![0i16; self.frag_count * 64];
        self.qps = [-1; 3];

        // Coefficient VLCs from the setup header's Huffman tables.
        self.coeff_vlc = setup.huffman_tables.clone();

        // Static superblock run-length VLC for block QP runs. The C code
        // initializes it with offset 1, so symbol i encodes run length i + 1
        // (34 means "read 12 more bits").
        let entries: Vec<(u8, u16)> = SUPERBLOCK_RUN_LENGTH_VLC_LENS
            .iter()
            .enumerate()
            .map(|(i, &len)| (len, i as u16 + 1))
            .collect();
        self.superblock_run_length_vlc = HuffmanTable::from_entries(&entries);

        Ok(())
    }

    /// Decode one Theora packet (`vp3_decode_frame`).
    fn decode_frame(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let version = match &self.ident {
            Some(ident) => ident.version,
            None => return Err(Error::InvalidData),
        };
        let mut gb = BitReader::new(data);

        // Header packets can be fed in-band (FFmpeg allows midstream
        // reconfiguration); the Ogg demuxer normally puts them in extradata.
        if gb.bit() == 1 {
            let ptype = gb.bits(7);
            gb.skip(6 * 8); // "theora"
            debug!(ptype, "Theora header packet in band");
            match ptype {
                0 => {
                    self.ident = Some(header::parse_ident(data)?);
                }
                1 => {
                    // Comment header: stream metadata only.
                }
                2 => {
                    let version = self.ident.as_ref().ok_or(Error::InvalidData)?.version;
                    self.setup = Some(header::parse_setup(data, version)?);
                }
                _ => {
                    warn!(ptype, "unknown Theora config packet");
                    return Ok(());
                }
            }
            if self.ident.is_some() && self.setup.is_some() {
                self.configure()?;
            }
            return Ok(());
        }

        let keyframe = gb.bit() == 0;

        let last_qps = self.qps;
        self.nqps = 0;
        loop {
            self.qps[self.nqps] = gb.bits(6) as i32;
            self.nqps += 1;
            if !(version >= 0x030200 && self.nqps < 3 && gb.bit() == 1) {
                break;
            }
        }
        for q in self.qps.iter_mut().skip(self.nqps) {
            *q = -1;
        }
        trace!(
            keyframe,
            qpi = self.qps[0],
            nqps = self.nqps,
            "Theora frame header"
        );

        if !keyframe {
            // Inter frames (motion compensation, golden/last references) are
            // outside this milestone.
            return Err(Error::PatchwelcomeNotImplemented);
        }

        self.skip_loop_filter = {
            let setup = self.setup.as_ref().ok_or(Error::InvalidData)?;
            setup.filter_limit_values[self.qps[0] as usize] == 0
        };
        if self.qps[0] != last_qps[0] {
            self.init_loop_filter();
        }
        for i in 0..self.nqps {
            if self.qps[i] != last_qps[i] || self.qps[0] != last_qps[0] {
                self.init_dequantizer(i);
            }
        }

        // Keyframe extra header bits.
        if gb.bit() == 1 {
            warn!("unsupported keyframe coding type");
        }
        gb.skip(2); // reserved

        // FFmpeg memsets all fragments at the start of every frame.
        self.all_fragments
            .iter_mut()
            .for_each(|f| *f = Fragment::default());

        self.unpack_superblocks_keyframe();
        // unpack_modes: every fragment of a keyframe is intra.
        for frag in self.all_fragments.iter_mut() {
            frag.coding_method = MODE_INTRA;
        }
        // unpack_vectors: nothing to read for a keyframe.

        self.unpack_block_qpis(&mut gb)?;

        self.unpack_dct_coeffs(&mut gb)?;
        self.render(pts)?;
        Ok(())
    }

    /// `init_loop_filter`.
    fn init_loop_filter(&mut self) {
        let limit = self
            .setup
            .as_ref()
            .map(|s| s.filter_limit_values[self.qps[0].max(0) as usize])
            .unwrap_or(0);
        self.bounding = BoundingValues::new(limit as i32);
    }

    /// `init_dequantizer`.
    fn init_dequantizer(&mut self, qpi: usize) {
        let setup = match &self.setup {
            Some(s) => s,
            None => return,
        };
        let qp = self.qps[qpi].max(0);
        let ac_scale_factor = setup.coded_ac_scale_factor[qp as usize] as i32;

        for inter in 0..2 {
            for plane in 0..3 {
                let dc_scale_factor =
                    setup.coded_dc_scale_factor[usize::from(plane > 0)][qp as usize] as i32;
                let mut sum = 0i32;
                let mut qri = 0usize;
                for q in 0..setup.qr_count[inter][plane] as usize {
                    sum += setup.qr_size[inter][plane][q] as i32;
                    qri = q;
                    if qp <= sum {
                        break;
                    }
                }
                let qistart = sum - setup.qr_size[inter][plane][qri] as i32;
                let bmi = setup.qr_base[inter][plane][qri] as usize;
                let bmj = setup.qr_base[inter][plane][qri + 1] as usize;
                for i in 0..64 {
                    let coeff = (2 * (sum - qp) * setup.base_matrix[bmi][i] as i32
                        - 2 * (qistart - qp) * setup.base_matrix[bmj][i] as i32
                        + setup.qr_size[inter][plane][qri] as i32)
                        / (2 * setup.qr_size[inter][plane][qri] as i32);

                    let qmin = 8 << (inter + i32::from(i == 0) as usize);
                    let qscale = if i != 0 {
                        ac_scale_factor
                    } else {
                        dc_scale_factor
                    };
                    // For Theora s->version is always 1 (the VP3 codec
                    // version), so the first form of the C expression always
                    // applies and no bias is subtracted.
                    let val = ((qscale * coeff) / 100 * 4).clamp(qmin, 4096);
                    self.qmat[qpi][inter][plane][self.idct_permutation[i]] = val as i16;
                }
                // All DC coefficients use the same quant so as not to
                // interfere with DC prediction.
                self.qmat[qpi][inter][plane][0] = self.qmat[0][inter][plane][0];
            }
        }
    }

    /// Keyframe branch of `unpack_superblocks`: every superblock is fully
    /// coded, so the coded-fragment list is just the Hilbert order walk and
    /// can be cached.
    fn unpack_superblocks_keyframe(&mut self) {
        let starts = [0usize, self.u_sb_start, self.v_sb_start];
        for plane in 0..3 {
            if self.num_kf_coded_fragment[plane] == -1 {
                let sb_start = starts[plane];
                let sb_end = sb_start
                    + if plane > 0 {
                        self.c_sb_width * self.c_sb_height
                    } else {
                        self.y_sb_width * self.y_sb_height
                    };
                let mut list = Vec::new();
                for i in sb_start..sb_end {
                    for j in 0..16 {
                        let f = self.superblock_fragments[i * 16 + j];
                        if f != -1 {
                            list.push(f as usize);
                        }
                    }
                }
                self.num_kf_coded_fragment[plane] = list.len() as i32;
                self.kf_coded_fragments[plane] = list;
            }
            for i in 0..64 {
                self.num_coded_frags[plane][i] = self.num_kf_coded_fragment[plane];
            }
        }
    }

    /// `unpack_block_qpis`: distribute fragments over the frame's quality
    /// indexes. Only the Y-plane coded-fragment list is walked, matching the
    /// C code (chroma fragments keep qpi 0 unless reached through it).
    fn unpack_block_qpis(&mut self, gb: &mut BitReader) -> Result<()> {
        let total: i32 = self.num_kf_coded_fragment.iter().sum();
        let mut num_blocks = total;

        for qpi in 0..self.nqps.saturating_sub(1) {
            if num_blocks <= 0 {
                break;
            }
            let mut i = 0usize;
            let mut blocks_decoded = 0i32;
            let mut num_blocks_at_qpi = 0i32;
            let mut bit = (gb.bit() as i32) ^ 1;
            let mut run_length = 0i32;

            loop {
                if run_length == MAXIMUM_LONG_BIT_RUN {
                    bit = gb.bit() as i32;
                } else {
                    bit ^= 1;
                }

                run_length =
                    self.superblock_run_length_vlc.decode(gb).ok_or_else(|| {
                        Error::InvalidData.with_context("theora: block QP run VLC")
                    })? as i32;
                if run_length == 34 {
                    run_length += gb.bits(12) as i32;
                }
                blocks_decoded += run_length;
                if bit == 0 {
                    num_blocks_at_qpi += run_length;
                }

                let mut j = 0i32;
                while j < run_length {
                    if i >= total as usize {
                        return Err(Error::InvalidData
                            .with_context("theora: block QP run past the fragment list"));
                    }
                    // The C coded_fragment_list is one array holding the Y
                    // list followed by the U and V lists.
                    let l0 = self.kf_coded_fragments[0].len();
                    let l1 = self.kf_coded_fragments[1].len();
                    let frag = if i < l0 {
                        self.kf_coded_fragments[0][i]
                    } else if i < l0 + l1 {
                        self.kf_coded_fragments[1][i - l0]
                    } else {
                        self.kf_coded_fragments[2][i - l0 - l1]
                    };
                    if self.all_fragments[frag].qpi as usize == qpi {
                        self.all_fragments[frag].qpi += bit as u8;
                        j += 1;
                    }
                    i += 1;
                }

                if !(blocks_decoded < num_blocks && gb.bits_left() > 0) {
                    break;
                }
            }
            num_blocks -= num_blocks_at_qpi;
        }
        Ok(())
    }

    /// `unpack_vlcs`: decode the token VLCs for one plane at one coefficient
    /// index, returning the residual EOB run.
    fn unpack_vlcs(
        &mut self,
        gb: &mut BitReader,
        table_idx: usize,
        coeff_index: usize,
        plane: usize,
        eob_run: i32,
    ) -> Result<i32> {
        let mut j = 0usize;
        let mut eob_run = eob_run;
        let num_coeffs = self.num_coded_frags[plane][coeff_index];
        if num_coeffs < 0 {
            return Err(Error::InvalidData.with_context(format!(
                "theora: negative coefficient count (plane {plane}, level {coeff_index})"
            )));
        }

        let mut coeff_i;
        let mut blocks_ended;
        if eob_run > num_coeffs {
            coeff_i = num_coeffs;
            blocks_ended = num_coeffs;
            eob_run -= num_coeffs;
        } else {
            coeff_i = eob_run;
            blocks_ended = eob_run;
            eob_run = 0;
        }

        let start = self.dct_pos[plane][coeff_index];
        // Insert a fake EOB token to cover the split between planes or zzi.
        if blocks_ended != 0 {
            self.dct_tokens_base[start + j] = (blocks_ended << 2) as i16;
            j += 1;
        }

        while coeff_i < num_coeffs && gb.bits_left() > 0 {
            let token = match self.coeff_vlc[table_idx].decode(gb) {
                Some(t) => t as i32,
                None => {
                    return Err(Error::InvalidData.with_context(format!(
                        "theora: invalid Huffman code (plane {plane}, level {coeff_index}, table {table_idx})"
                    )))
                }
            };

            if (0..=6).contains(&token) {
                let (base, bits) = tables::EOB_RUN_TABLE[token as usize];
                let mut er = base as i32;
                if bits != 0 {
                    er += gb.bits(bits as u32) as i32;
                }
                if er == 0 {
                    er = i32::MAX;
                }
                if er > num_coeffs - coeff_i {
                    let run = num_coeffs - coeff_i;
                    self.dct_tokens_base[start + j] = (run << 2) as i16;
                    j += 1;
                    blocks_ended += run;
                    eob_run = er - run;
                    coeff_i = num_coeffs;
                } else {
                    self.dct_tokens_base[start + j] = (er << 2) as i16;
                    j += 1;
                    blocks_ended += er;
                    coeff_i += er;
                    eob_run = 0;
                }
            } else {
                let mut bits_to_get = tables::COEFF_GET_BITS[token as usize] as u32;
                if bits_to_get != 0 {
                    bits_to_get = gb.bits(bits_to_get);
                }
                let coeff = tables::coeff_table(token as usize, bits_to_get as usize);

                let mut zero_run = tables::ZERO_RUN_BASE[token as usize] as i32;
                let zrb = tables::ZERO_RUN_GET_BITS[token as usize];
                if zrb != 0 {
                    zero_run += gb.bits(zrb as u32) as i32;
                }

                if zero_run != 0 {
                    self.dct_tokens_base[start + j] =
                        (coeff as i32 * 512 + (zero_run << 2) + 1) as i16;
                    j += 1;
                } else {
                    // Save DC into the fragment structure: DC prediction runs
                    // in raster order, so it can't be interleaved with tokens.
                    if coeff_index == 0 {
                        let frag = self.kf_coded_fragments[plane][coeff_i as usize];
                        self.all_fragments[frag].dc = coeff;
                    }
                    self.dct_tokens_base[start + j] = (coeff as i32 * 4 + 2) as i16;
                    j += 1;
                }

                if coeff_index as i32 + zero_run > 64 {
                    debug!(
                        zero_run,
                        coeff_index, "Theora: invalid zero run past the block end"
                    );
                    zero_run = 64 - coeff_index as i32;
                }

                // Zero runs code multiple coefficients: don't decode coeffs
                // for those higher levels.
                for i in (coeff_index + 1)..=(coeff_index + zero_run as usize) {
                    if i < 64 {
                        self.num_coded_frags[plane][i] -= 1;
                    }
                }
                coeff_i += 1;
            }
        }

        if blocks_ended > self.num_coded_frags[plane][coeff_index] {
            warn!("Theora: more blocks ended than coded");
        }

        // Decrement the number of blocks that have higher coefficients for
        // each EOB run at this level.
        if blocks_ended != 0 {
            for i in (coeff_index + 1)..64 {
                self.num_coded_frags[plane][i] -= blocks_ended;
            }
        }

        // Set up the next buffer.
        if plane < 2 {
            self.dct_pos[plane + 1][coeff_index] = start + j;
        } else if coeff_index < 63 {
            self.dct_pos[0][coeff_index + 1] = start + j;
        }

        Ok(eob_run)
    }

    /// `unpack_dct_coeffs`.
    fn unpack_dct_coeffs(&mut self, gb: &mut BitReader) -> Result<()> {
        self.dct_pos = [[0; 64]; 3];

        if gb.bits_left() < 16 {
            return Err(Error::InvalidData.with_context("theora: truncated DC table header"));
        }
        let dc_y_table = gb.bits(4) as usize;
        let dc_c_table = gb.bits(4) as usize;

        let mut residual = self.unpack_vlcs(gb, dc_y_table, 0, 0, 0)?;
        if gb.bits_left() < 8 {
            return Err(Error::InvalidData.with_context("theora: truncated after Y DC"));
        }
        self.reverse_dc_prediction(0, self.frag_width[0], self.frag_height[0]);

        residual = self.unpack_vlcs(gb, dc_c_table, 0, 1, residual)?;
        residual = self.unpack_vlcs(gb, dc_c_table, 0, 2, residual)?;
        self.reverse_dc_prediction(self.frag_start[1], self.frag_width[1], self.frag_height[1]);
        self.reverse_dc_prediction(self.frag_start[2], self.frag_width[1], self.frag_height[1]);

        if gb.bits_left() < 8 {
            return Err(Error::InvalidData.with_context("theora: truncated after chroma DC"));
        }
        let ac_y_table = gb.bits(4) as usize;
        let ac_c_table = gb.bits(4) as usize;

        for i in 1..=63 {
            let group = match i {
                1..=5 => 16,
                6..=14 => 32,
                15..=27 => 48,
                _ => 64,
            };
            residual = self.unpack_vlcs(gb, ac_y_table + group, i, 0, residual)?;
            residual = self.unpack_vlcs(gb, ac_c_table + group, i, 1, residual)?;
            residual = self.unpack_vlcs(gb, ac_c_table + group, i, 2, residual)?;
        }
        Ok(())
    }

    /// `reverse_dc_prediction`: undo the DC delta coding in raster order.
    fn reverse_dc_prediction(
        &mut self,
        first_fragment: usize,
        fragment_width: usize,
        fragment_height: usize,
    ) {
        let dc = |frags: &[Fragment], i: usize| frags[i].dc as i32;
        // COMPATIBLE_FRAME(x): may the neighbor predict from the current block?
        let compatible = |frags: &[Fragment], i: usize, current: u8| -> bool {
            COMPATIBLE_FRAME[frags[i].coding_method as usize] == current
        };

        let mut last_dc = [0i32; 3];
        let mut i = first_fragment;
        for y in 0..fragment_height {
            for x in 0..fragment_width {
                if self.all_fragments[i].coding_method != MODE_COPY {
                    let current_frame_type =
                        COMPATIBLE_FRAME[self.all_fragments[i].coding_method as usize] as usize;
                    let mut transform = 0u32;
                    let (mut vl, mut vul, mut vu, mut vur) = (0i32, 0i32, 0i32, 0i32);
                    if x > 0 {
                        let l = i - 1;
                        vl = dc(&self.all_fragments, l);
                        if compatible(&self.all_fragments, l, current_frame_type as u8) {
                            transform |= PL;
                        }
                    }
                    if y > 0 {
                        let u = i - fragment_width;
                        vu = dc(&self.all_fragments, u);
                        if compatible(&self.all_fragments, u, current_frame_type as u8) {
                            transform |= PU;
                        }
                        if x > 0 {
                            let ul = i - fragment_width - 1;
                            vul = dc(&self.all_fragments, ul);
                            if compatible(&self.all_fragments, ul, current_frame_type as u8) {
                                transform |= PUL;
                            }
                        }
                        if x + 1 < fragment_width {
                            let ur = i - fragment_width + 1;
                            vur = dc(&self.all_fragments, ur);
                            if compatible(&self.all_fragments, ur, current_frame_type as u8) {
                                transform |= PUR;
                            }
                        }
                    }

                    let mut predicted_dc;
                    if transform == 0 {
                        predicted_dc = last_dc[current_frame_type];
                    } else {
                        let t = &PREDICTOR_TRANSFORM[transform as usize];
                        predicted_dc = t[0] * vul + t[1] * vu + t[2] * vur + t[3] * vl;
                        predicted_dc /= 128;
                        if transform == 15 || transform == 13 {
                            if (predicted_dc - vu).abs() > 128 {
                                predicted_dc = vu;
                            } else if (predicted_dc - vl).abs() > 128 {
                                predicted_dc = vl;
                            } else if (predicted_dc - vul).abs() > 128 {
                                predicted_dc = vul;
                            }
                        }
                    }

                    self.all_fragments[i].dc =
                        (self.all_fragments[i].dc as i32 + predicted_dc) as i16;
                    last_dc[current_frame_type] = self.all_fragments[i].dc as i32;
                }
                i += 1;
            }
        }
    }

    /// `vp3_dequant`: pull the tokens for one block and dequantize them.
    fn vp3_dequant(
        &mut self,
        frag_idx: usize,
        plane: usize,
        inter: bool,
        block: &mut [i16; 64],
    ) -> usize {
        let inter_i = usize::from(inter);
        let qpi = self.all_fragments[frag_idx].qpi as usize;
        let dequantizer = self.qmat[qpi][inter_i][plane];
        let mut i = 0usize;

        loop {
            let token = self.dct_tokens_base[self.dct_pos[plane][i]];
            match token & 3 {
                0 => {
                    // EOB
                    let token = token - 1;
                    if token < 4 {
                        // 0-3 are token types so the EOB run must now be 0
                        self.dct_pos[plane][i] += 1;
                    } else {
                        self.dct_tokens_base[self.dct_pos[plane][i]] = token & !3;
                    }
                    break;
                }
                1 => {
                    // zero run
                    self.dct_pos[plane][i] += 1;
                    i += ((token >> 2) & 0x7f) as usize;
                    if i > 63 {
                        warn!("Theora: coefficient index overflow");
                        return i;
                    }
                    let p = self.idct_scantable[i];
                    block[p] = ((token as i32 >> 9) * dequantizer[p] as i32) as i16;
                    i += 1;
                }
                2 => {
                    // coeff
                    let p = self.idct_scantable[i];
                    block[p] = ((token as i32 >> 2) * dequantizer[p] as i32) as i16;
                    self.dct_pos[plane][i] += 1;
                    i += 1;
                }
                _ => return i,
            }
            if i >= 64 {
                i -= 1;
                break;
            }
        }

        // The actual DC+prediction is in the fragment structure.
        block[0] = (self.all_fragments[frag_idx].dc as i32 * self.qmat[0][inter_i][plane][0] as i32)
            as i16;
        i
    }

    /// `render_slice` for all slices plus the final filter row: reconstruct
    /// every plane and produce the output frame.
    fn render(&mut self, pts: i64) -> Result<()> {
        let ident = self.ident.as_ref().ok_or(Error::InvalidData)?;
        let pixel_format = match ident.pixel_format {
            header::TheoraPixelFormat::Yuv420P => PixelFormat::Yuv420p,
            header::TheoraPixelFormat::Yuv422P => PixelFormat::Yuv422p,
            header::TheoraPixelFormat::Yuv444P => PixelFormat::Yuv444p,
        };
        let visible_width = ident.visible_width;
        let visible_height = ident.visible_height;
        let ident_offset_x = ident.offset_x;
        let ident_offset_y = ident.offset_y;
        let aspect_num = ident.aspect_num;
        let aspect_den = ident.aspect_den;

        let mut planes: [Vec<u8>; 3] = [
            vec![0u8; self.width * self.height],
            vec![0u8; (self.width >> self.chroma_x_shift) * (self.height >> self.chroma_y_shift)],
            vec![0u8; (self.width >> self.chroma_x_shift) * (self.height >> self.chroma_y_shift)],
        ];
        let linesizes = [
            self.width,
            self.width >> self.chroma_x_shift,
            self.width >> self.chroma_x_shift,
        ];
        let plane_heights = [
            self.height,
            self.height >> self.chroma_y_shift,
            self.height >> self.chroma_y_shift,
        ];

        let mut block = [0i16; 64];

        for plane in 0..3 {
            let frag_w = self.frag_width[usize::from(plane > 0)];
            let frag_h = self.frag_height[usize::from(plane > 0)];
            let sb_w = if plane > 0 {
                self.c_sb_width
            } else {
                self.y_sb_width
            };
            let sb_h = if plane > 0 {
                self.c_sb_height
            } else {
                self.y_sb_height
            };
            let linesize = linesizes[plane] as isize;
            let stride = -linesize;
            let data_offset = (plane_heights[plane] as isize - 1) * linesize;

            for sb_y in 0..sb_h {
                for sb_x in 0..sb_w {
                    for h in HILBERT_OFFSET {
                        let x = 4 * sb_x + h[0];
                        let y = 4 * sb_y + h[1];
                        if x >= frag_w || y >= frag_h {
                            continue;
                        }
                        let fragment = y * frag_w + x;
                        let i = self.frag_start[plane] + fragment;
                        let first_pixel = data_offset + 8 * y as isize * stride + 8 * x as isize;

                        self.vp3_dequant(i, plane, false, &mut block);
                        idct::idct_put(&mut planes[plane], first_pixel, stride, &mut block);
                    }
                }

                // Filter up to the last row in the superblock row.
                if !self.skip_loop_filter {
                    let ystart = 4 * sb_y - usize::from(sb_y > 0);
                    let yend = (4 * sb_y + 3).min(frag_h - 1);
                    self.apply_loop_filter(
                        plane,
                        &mut planes[plane],
                        linesize,
                        plane_heights[plane],
                        ystart,
                        yend,
                    );
                }
            }
        }

        // Filter the last row.
        for plane in 0..3 {
            let frag_h = self.frag_height[usize::from(plane > 0)];
            let linesize = linesizes[plane] as isize;
            self.apply_loop_filter(
                plane,
                &mut planes[plane],
                linesize,
                plane_heights[plane],
                frag_h - 1,
                frag_h,
            );
        }

        // Crop to the visible area and build the output frame.
        let offset_y_top = self.height as u32 - visible_height - ident_offset_y;
        let vis_w = visible_width as usize;
        let vis_h = visible_height as usize;
        let crop_x = ident_offset_x as usize;
        let crop_y = offset_y_top as usize;

        let mut frame = Frame::new_video(vis_w as u32, vis_h as u32, pixel_format);
        frame.pts = pts;
        frame.best_effort_timestamp = pts;
        frame.time_base = self.params.time_base;
        frame.flags = FrameFlags::KEY;
        if let FrameData::Video(ref mut video) = frame.data {
            video.picture_type = PictureType::I;
            video.sample_aspect_ratio = Rational::new(aspect_num as i32, aspect_den.max(1) as i32);
            let mut out_planes = Vec::with_capacity(3);
            for plane in 0..3 {
                let (pw, ph, px, py) = if plane == 0 {
                    (vis_w, vis_h, crop_x, crop_y)
                } else {
                    let cw = vis_w.div_ceil(1 << self.chroma_x_shift);
                    let ch = vis_h.div_ceil(1 << self.chroma_y_shift);
                    (
                        cw,
                        ch,
                        crop_x >> self.chroma_x_shift,
                        crop_y >> self.chroma_y_shift,
                    )
                };
                let stride = linesizes[plane];
                let mut buf = vec![0u8; pw * ph];
                for row in 0..ph {
                    let src = (py + row) * stride + px;
                    buf[row * pw..(row + 1) * pw].copy_from_slice(&planes[plane][src..src + pw]);
                }
                out_planes.push(FramePlane {
                    buffer: Buffer::from_slice(&buf),
                    offset: 0,
                    linesize: pw,
                });
            }
            video.planes = out_planes;
        }

        self.output_queue.push_back(frame);
        Ok(())
    }

    /// `apply_loop_filter` for one plane and fragment-row range.
    fn apply_loop_filter(
        &self,
        plane: usize,
        plane_data: &mut [u8],
        linesize: isize,
        plane_height: usize,
        ystart: usize,
        yend: usize,
    ) {
        let stride = -linesize;
        let width = self.frag_width[usize::from(plane > 0)];
        let height = self.frag_height[usize::from(plane > 0)];
        let mut fragment = self.frag_start[plane] + ystart * width;
        let bounding = &self.bounding;

        let mut base = (plane_height as isize - 1) * linesize + 8 * ystart as isize * stride;

        for y in ystart..yend {
            for x in 0..width {
                if self.all_fragments[fragment].coding_method != MODE_COPY {
                    // Do not perform left edge filter for left column frags.
                    if x > 0 {
                        loopfilter::h_loop_filter(
                            plane_data,
                            base + 8 * x as isize,
                            stride,
                            8,
                            bounding,
                        );
                    }
                    // Do not perform top edge filter for top row fragments.
                    if y > 0 {
                        loopfilter::v_loop_filter(
                            plane_data,
                            base + 8 * x as isize,
                            stride,
                            8,
                            bounding,
                        );
                    }
                    // Right edge only when the right neighbor is not coded in
                    // this frame (it will be filtered in the next iteration otherwise).
                    if x < width - 1 && self.all_fragments[fragment + 1].coding_method == MODE_COPY
                    {
                        loopfilter::h_loop_filter(
                            plane_data,
                            base + 8 * x as isize + 8,
                            stride,
                            8,
                            bounding,
                        );
                    }
                    // Bottom edge only when the bottom neighbor is not coded.
                    if y < height - 1
                        && self.all_fragments[fragment + width].coding_method == MODE_COPY
                    {
                        loopfilter::v_loop_filter(
                            plane_data,
                            base + 8 * x as isize + 8 * stride,
                            stride,
                            8,
                            bounding,
                        );
                    }
                }
                fragment += 1;
            }
            base += 8 * stride;
        }
    }
}

impl Decoder for TheoraDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let frame_count = self.frame_count;
                self.frame_count += 1;
                match self.decode_frame(pkt.data.data(), pkt.pts) {
                    Ok(()) => Ok(()),
                    Err(Error::PatchwelcomeNotImplemented) => {
                        debug!(frame = frame_count, "Theora: skipping unsupported frame");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.output_queue.clear();
        self.draining = false;
        self.qps = [-1; 3];
        self.num_kf_coded_fragment = [-1; 3];
        self.all_fragments
            .iter_mut()
            .for_each(|f| *f = Fragment::default());
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

struct TheoraDecoderFactory;

impl DecoderFactory for TheoraDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Theora,
            name: "theora",
            long_name: "Theora Video",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(TheoraDecoder::new(params)?))
    }
}

inventory::submit!(&TheoraDecoderFactory as &dyn DecoderFactory);
