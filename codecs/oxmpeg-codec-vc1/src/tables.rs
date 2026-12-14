//! Tables copied from FFmpeg `libavcodec/vc1data.c` / `vc1data.h`.
//! LGPL-2.1-or-later, same licence as FFmpeg.

use oxmpeg_core::Rational;

/// `ff_vc1_fps_nr` (`vc1data.c`).
pub const FPS_NR: [u32; 7] = [24, 25, 30, 50, 60, 48, 72];
/// `ff_vc1_fps_dr` (`vc1data.c`).
pub const FPS_DR: [u32; 2] = [1000, 1001];

/// `ff_vc1_pquant_table[3][32]` (`vc1data.c`).
/// Row 0: implicit quantizer. Row 1: explicit, uniform (`pquantizer` set).
/// Row 2: explicit, non-uniform. The frame-header parsers in `vc1.c` only
/// index rows 0 and 1 (`quantizer_mode == QUANT_FRAME_IMPLICIT` picks row 0).
pub const PQUANT_TABLE: [[u8; 32]; 3] = [
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
        23, 24, 25, 27, 29, 31,
    ],
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31,
    ],
    [
        0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 29, 31,
    ],
];

/// `ff_vc1_bfraction_lut[23]` with `B_FRACTION_DEN == 256` (`vc1data.h:100`),
/// the configuration FFmpeg builds. Index 21 is invalid (`-1` sentinel in C,
/// rejected by `read_bfraction`), index 22 is 0 (BI frame).
pub const BFRACTION_LUT: [i16; 23] = [
    128, 85, 170, 64, 192, 51, 102, 153, 204, 43, 215, 37, 74, 111, 148, 185, 222, 32, 96, 160,
    224, -1, 0,
];

/// `ff_vc1_pixel_aspect[16]` (`vc1data.c`), "same as H.264".
pub const PIXEL_ASPECT: [Rational; 16] = [
    Rational { num: 0, den: 1 },
    Rational { num: 1, den: 1 },
    Rational { num: 12, den: 11 },
    Rational { num: 10, den: 11 },
    Rational { num: 16, den: 11 },
    Rational { num: 40, den: 33 },
    Rational { num: 24, den: 11 },
    Rational { num: 20, den: 11 },
    Rational { num: 32, den: 11 },
    Rational { num: 80, den: 33 },
    Rational { num: 18, den: 11 },
    Rational { num: 15, den: 11 },
    Rational { num: 64, den: 33 },
    Rational { num: 160, den: 99 },
    Rational { num: 0, den: 1 },
    Rational { num: 0, den: 1 },
];
