//! Layer III constants ported from FFmpeg's MPEG audio reference
//! (LGPL-2.1-or-later): `libavcodec/mpegaudiodec_common.c` and
//! `libavcodec/mpegaudiodata.c`.

/// MPEG-1 sample rates (`ff_mpa_freq_tab`).
pub const FREQ_TAB: [u32; 3] = [44100, 48000, 32000];

/// MPEG-1 Layer III bitrates in kbit/s (`ff_mpa_bitrate_tab[0][2]`).
pub const BITRATE_TAB_L3: [u16; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];

/// Long-block scalefactor band widths for the three MPEG-1 sample rates
/// (`ff_band_size_long`, rows 44100/48000/32000).  The last entry is the
/// remainder; scalefactor band 21 reuses band 20's scalefactor.
pub const BAND_SIZE_LONG: [[u8; 22]; 3] = [
    [
        4, 4, 4, 4, 4, 4, 6, 6, 8, 8, 10, 12, 16, 20, 24, 28, 34, 42, 50, 54, 76, 158,
    ],
    [
        4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 10, 12, 16, 18, 22, 28, 34, 40, 46, 54, 54, 192,
    ],
    [
        4, 4, 4, 4, 4, 4, 6, 6, 8, 10, 12, 16, 20, 24, 30, 38, 46, 56, 68, 84, 102, 26,
    ],
];

/// Number of scalefactor bands that carry a transmitted scalefactor
/// (MPEG-1 long blocks).
pub const SFB_LONG: usize = 21;

/// `ff_mpa_huff_data`: per `table_select` value, the VLC index (0 = all
/// zero) and the number of linbits.
pub const MPA_HUFF_DATA: [(u8, u8); 32] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (0, 0),
    (13, 0),
    (14, 1),
    (14, 2),
    (14, 3),
    (14, 4),
    (14, 6),
    (14, 8),
    (14, 10),
    (14, 13),
    (15, 4),
    (15, 5),
    (15, 6),
    (15, 7),
    (15, 8),
    (15, 9),
    (15, 11),
    (15, 13),
];

/// Quad-region Huffman codes (`mpa_quad_codes`), table A and B.
pub const QUAD_CODES: [[u8; 16]; 2] = [
    [1, 5, 4, 5, 6, 5, 4, 4, 7, 3, 6, 0, 7, 2, 3, 1],
    [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
];

/// Quad-region Huffman code lengths (`mpa_quad_bits`), table A and B.
pub const QUAD_BITS: [[u8; 16]; 2] = [
    [1, 4, 4, 5, 4, 6, 5, 6, 4, 5, 5, 6, 5, 6, 6, 6],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
];

/// `(slen1, slen2)` for each `scalefac_compress` value (`ff_slen_table`,
/// ISO 11172-3 Table B.5, MPEG-1).
pub const SCF_COMPRESS_SLEN: [(u8, u8); 16] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (3, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 1),
    (3, 2),
    (3, 3),
    (4, 2),
    (4, 3),
];
