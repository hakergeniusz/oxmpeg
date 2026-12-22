// Default CDF tables needed by the keyframe tile writer.
//
// Values come from the AV1 specification's default CDF tables (the same
// numbers rav1d ships in `cdf.rs`), stored the way the symbol coder consumes
// them: `stored = (32768 - spec) & 0x7fff`, in descending order, with a
// trailing adaptation count slot (see `symbol::update_cdf`). The spec values
// are kept here and inverted at compile time so every table can be checked
// against the specification text directly.
//
// The tables cover the M4 syntax: the partition CDFs of a 64x64-superblock
// tree, block skip, the full keyframe luma mode CDF (5 above-contexts by 5
// left-contexts), the chroma mode CDF (with and without CFL), the transform
// size and transform type CDFs for 16x16 luma blocks, angle deltas for the
// directional modes and the transform partition booleans.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// Invert one spec-domain probability into the stored CDF form.
pub(crate) const fn invert(p: u16) -> u16 {
    (32768 - p) & 0x7fff
}

/// Build a stored CDF (inverted thresholds, then count 0) from spec values.
///
/// A macro rather than a `const fn` because stable Rust cannot use a const
/// generic parameter in the length expression `N + 1` of the return type; the
/// trailing zero is the adaptation count slot and the array length comes from
/// the declared type of each table.
macro_rules! cdf {
    ($($p:expr),* $(,)?) => {
        [$(invert($p)),*, 0]
    };
}

/// Intra prediction modes in the specification's order
/// (`intra_frame_y_mode` / `uv_mode` enum).
pub(crate) const DC_PRED: usize = 0;
pub(crate) const V_PRED: usize = 1;
pub(crate) const H_PRED: usize = 2;
pub(crate) const SMOOTH_PRED: usize = 9;
pub(crate) const SMOOTH_V_PRED: usize = 10;
pub(crate) const SMOOTH_H_PRED: usize = 11;
pub(crate) const PAETH_PRED: usize = 12;
/// `CFL_PRED`: the chroma-from-luma mode, the last `uv_mode` symbol.
pub(crate) const CFL_PRED: usize = 13;
/// Partition types in the specification's order (`partition` enum).
pub(crate) const PARTITION_NONE: usize = 0;
/// `PARTITION_SPLIT`: four quadrants.
pub(crate) const PARTITION_SPLIT: usize = 3;

/// `partition_cdf[BLOCK_64X64][ctx]`, 10 symbols.
pub(crate) const PARTITION_64: [[u16; 10]; 4] = [
    cdf!(
        20137, 21547, 23078, 29566, 29837, 30261, 30524, 30892, 31724,
    ),
    cdf!(6732, 7490, 9497, 27944, 28250, 28515, 28969, 29630, 30104),
    cdf!(5945, 7663, 8348, 28683, 29117, 29749, 30064, 30298, 32238),
    cdf!(870, 1212, 1487, 31198, 31394, 31574, 31743, 31881, 32332),
];

/// `partition_cdf[BLOCK_32X32][ctx]`, 10 symbols.
pub(crate) const PARTITION_32: [[u16; 10]; 4] = [
    cdf!(
        18462, 20920, 23124, 27647, 28227, 29049, 29519, 30178, 31544,
    ),
    cdf!(7689, 9060, 12056, 24992, 25660, 26182, 26951, 28041, 29052),
    cdf!(6015, 9009, 10062, 24544, 25409, 26545, 27071, 27526, 32047),
    cdf!(1394, 2208, 2796, 28614, 29061, 29466, 29840, 30185, 31899),
];

/// `partition_cdf[BLOCK_16X16][ctx]`, 10 symbols.
pub(crate) const PARTITION_16: [[u16; 10]; 4] = [
    cdf!(
        15597, 20929, 24571, 26706, 27664, 28821, 29601, 30571, 31902,
    ),
    cdf!(7925, 11043, 16785, 22470, 23971, 25043, 26651, 28701, 29834),
    cdf!(5414, 13269, 15111, 20488, 22360, 24500, 25537, 26336, 32117),
    cdf!(2662, 6362, 8614, 20860, 23053, 24778, 26436, 27829, 31171),
];

/// `partition_cdf[BLOCK_8X8][0]`, 4 symbols.
/// Context 0 is the only reachable context: the tree below a split never
/// leaves 8x8-sized partition records behind.
pub(crate) const PARTITION_8: [u16; 4] = cdf!(19132, 25510, 30392);

/// `skip_cdf[ctx]`, 2 symbols.
pub(crate) const SKIP: [[u16; 2]; 3] = [cdf!(31671), cdf!(16515), cdf!(4576)];

// Generated from rav1d's default CDFs by gen_cdf.py; do not edit.

pub(crate) const KF_Y_MODE: [[[u16; 13]; 5]; 5] = [
    [
        [
            17180, 15741, 13430, 12550, 12086, 11658, 10943, 9524, 8579, 4603, 3675, 2302, 0,
        ],
        [
            20752, 14702, 13252, 12465, 12049, 11324, 10880, 9736, 8334, 4110, 2596, 1359, 0,
        ],
        [
            22716, 21997, 10472, 9980, 9713, 9529, 8635, 7148, 6608, 3432, 2839, 1201, 0,
        ],
        [
            18677, 17362, 16326, 13960, 13632, 13222, 12770, 10672, 8022, 3183, 1810, 306, 0,
        ],
        [
            20646, 19503, 17165, 16267, 14159, 12735, 10377, 7185, 6331, 2507, 1695, 293, 0,
        ],
    ],
    [
        [
            22745, 13183, 11920, 11328, 10936, 10008, 9679, 8745, 7387, 3754, 2286, 1332, 0,
        ],
        [
            26785, 8669, 8208, 7882, 7702, 6973, 6855, 6345, 5158, 2863, 1492, 974, 0,
        ],
        [
            25324, 19987, 12591, 12040, 11691, 11161, 10598, 9363, 8299, 4853, 3678, 2276, 0,
        ],
        [
            24231, 18079, 17336, 15681, 15360, 14596, 14360, 12943, 8119, 3615, 1672, 558, 0,
        ],
        [
            25225, 18537, 17272, 16573, 14863, 12051, 10784, 8252, 6767, 3093, 1787, 774, 0,
        ],
    ],
    [
        [
            20155, 19177, 11385, 10764, 10456, 10191, 9367, 7713, 7039, 3230, 2463, 691, 0,
        ],
        [
            23081, 19298, 14262, 13538, 13164, 12621, 12073, 10706, 9549, 5025, 3557, 1861, 0,
        ],
        [
            26585, 26263, 6744, 6516, 6402, 6334, 5686, 4414, 4213, 2301, 1974, 682, 0,
        ],
        [
            22050, 21034, 17814, 15544, 15203, 14844, 14207, 11245, 8890, 3793, 2481, 516, 0,
        ],
        [
            23574, 22910, 16267, 15505, 14344, 13597, 11205, 6807, 6207, 2696, 2031, 305, 0,
        ],
    ],
    [
        [
            20166, 18369, 17280, 14387, 13990, 13453, 13044, 11349, 7708, 3072, 1851, 359, 0,
        ],
        [
            24565, 18947, 18244, 15663, 15329, 14637, 14364, 13300, 7543, 3283, 1610, 426, 0,
        ],
        [
            24317, 23037, 17764, 15125, 14756, 14343, 13698, 11230, 8163, 3650, 2690, 750, 0,
        ],
        [
            25054, 23720, 23252, 16101, 15951, 15774, 15615, 14001, 6025, 2379, 1232, 240, 0,
        ],
        [
            23925, 22488, 21272, 17451, 16116, 14825, 13660, 10050, 6999, 2815, 1785, 283, 0,
        ],
    ],
    [
        [
            20190, 19097, 16789, 15934, 13693, 11855, 9779, 7319, 6549, 2554, 1618, 291, 0,
        ],
        [
            23205, 19142, 17688, 16876, 15012, 11905, 10561, 8532, 7388, 3115, 1625, 491, 0,
        ],
        [
            24412, 23867, 15152, 14512, 13418, 12662, 10170, 6821, 6302, 2868, 2245, 507, 0,
        ],
        [
            21933, 20953, 19644, 16726, 15750, 14729, 13821, 10015, 8153, 3279, 1885, 286, 0,
        ],
        [
            25150, 24480, 22909, 22259, 17382, 14111, 9865, 3992, 3588, 1413, 966, 175, 0,
        ],
    ],
];

pub(crate) const UV_MODE: [[[u16; 16]; 13]; 2] = [
    [
        [
            10137, 8616, 7390, 7107, 6782, 6248, 5713, 4845, 4524, 2709, 1827, 807, 0, 0, 0, 0,
        ],
        [
            23255, 5887, 5795, 5722, 5650, 5104, 5029, 4944, 4409, 3263, 2968, 972, 0, 0, 0, 0,
        ],
        [
            22923, 22853, 4105, 4064, 4011, 3988, 3570, 2946, 2914, 2004, 991, 739, 0, 0, 0, 0,
        ],
        [
            19129, 18871, 18597, 7437, 7162, 7041, 6815, 5620, 4191, 2156, 1413, 275, 0, 0, 0, 0,
        ],
        [
            23004, 22933, 22838, 22814, 7382, 5715, 4810, 4620, 4525, 1667, 1024, 405, 0, 0, 0, 0,
        ],
        [
            20943, 19179, 19091, 19048, 17720, 3555, 3467, 3310, 3057, 1607, 1327, 218, 0, 0, 0, 0,
        ],
        [
            18593, 18369, 16160, 15947, 15050, 14993, 4217, 2568, 2523, 931, 426, 101, 0, 0, 0, 0,
        ],
        [
            19883, 19730, 17790, 17178, 17095, 17020, 16592, 3640, 3501, 2125, 807, 307, 0, 0, 0, 0,
        ],
        [
            20742, 19107, 18894, 17463, 17278, 17042, 16773, 16495, 4325, 2380, 2001, 352, 0, 0, 0,
            0,
        ],
        [
            13716, 12928, 12189, 11852, 11618, 11301, 10883, 10049, 9594, 3907, 2389, 593, 0, 0, 0,
            0,
        ],
        [
            14141, 13119, 11794, 11549, 11276, 10952, 10569, 9649, 9241, 5715, 1371, 620, 0, 0, 0,
            0,
        ],
        [
            15742, 13764, 12771, 12429, 12182, 11665, 11419, 10861, 10286, 6872, 6227, 949, 0, 0,
            0, 0,
        ],
        [
            20644, 19009, 17809, 17776, 17761, 17717, 17690, 17602, 17513, 17015, 16729, 16162, 0,
            0, 0, 0,
        ],
    ],
    [
        [
            22361, 21560, 19868, 19587, 18945, 18593, 17869, 17112, 16782, 12682, 11773, 10313,
            8556, 0, 0, 0,
        ],
        [
            28236, 12988, 12711, 12553, 12340, 11697, 11569, 11317, 10669, 8540, 8075, 5736, 3296,
            0, 0, 0,
        ],
        [
            27495, 27389, 12591, 12498, 12383, 12329, 11819, 11073, 10994, 9630, 8512, 8065, 6089,
            0, 0, 0,
        ],
        [
            26028, 25601, 25106, 18616, 18232, 17983, 17734, 16027, 14397, 11248, 10562, 9379,
            8586, 0, 0, 0,
        ],
        [
            27781, 27400, 26840, 26700, 13654, 12453, 10911, 10515, 10357, 7857, 7388, 6741, 6392,
            0, 0, 0,
        ],
        [
            27398, 25879, 25521, 25375, 23270, 11654, 11366, 11015, 10787, 7988, 7382, 6251, 5592,
            0, 0, 0,
        ],
        [
            27952, 27807, 25564, 25442, 24003, 23838, 12599, 12086, 11965, 9580, 9005, 8313, 7828,
            0, 0, 0,
        ],
        [
            26160, 26028, 24239, 23719, 23511, 23412, 23033, 13941, 13709, 10432, 9564, 8804, 7975,
            0, 0, 0,
        ],
        [
            26770, 25349, 24987, 23835, 23513, 23219, 23015, 22351, 13870, 10274, 9629, 8004, 6779,
            0, 0, 0,
        ],
        [
            22108, 21470, 20218, 19811, 19446, 19144, 18728, 17764, 17234, 12054, 10979, 9325,
            7907, 0, 0, 0,
        ],
        [
            22246, 21238, 20216, 19805, 19390, 18989, 18523, 17533, 16866, 12666, 10072, 8994,
            6930, 0, 0, 0,
        ],
        [
            22669, 22077, 20129, 19719, 19382, 19103, 18643, 17605, 17132, 13092, 12294, 9249,
            7560, 0, 0, 0,
        ],
        [
            29624, 27681, 25386, 25264, 25175, 25078, 24967, 24704, 24536, 23520, 22893, 22247,
            3720, 0, 0, 0,
        ],
    ],
];

/// `cfl_sign_cdf`, 8 symbols: the joint sign of the two CFL alphas
/// (`signU * 3 + signV`, coded minus one).
pub(crate) const CFL_SIGN: [u16; 8] = cdf!(1418, 2123, 13340, 18405, 26972, 28343, 32294);

/// `cfl_alpha_cdf[ctx]`, 16 symbols: the magnitude minus one of one plane's
/// CFL alpha. The context is `(sign - 1) * 3 + other_sign`.
pub(crate) const CFL_ALPHA: [[u16; 16]; 6] = [
    cdf!(
        7637, 20719, 31401, 32481, 32657, 32688, 32692, 32696, 32700, 32704, 32708, 32712, 32716,
        32720, 32724,
    ),
    cdf!(
        14365, 23603, 28135, 31168, 32167, 32395, 32487, 32573, 32620, 32647, 32668, 32672, 32676,
        32680, 32684,
    ),
    cdf!(
        11532, 22380, 28445, 31360, 32349, 32523, 32584, 32649, 32673, 32677, 32681, 32685, 32689,
        32693, 32697,
    ),
    cdf!(
        26990, 31402, 32282, 32571, 32692, 32696, 32700, 32704, 32708, 32712, 32716, 32720, 32724,
        32728, 32732,
    ),
    cdf!(
        17248, 26058, 28904, 30608, 31305, 31877, 32126, 32321, 32394, 32464, 32516, 32560, 32576,
        32593, 32622,
    ),
    cdf!(
        14738, 21678, 25779, 27901, 29024, 30302, 30980, 31843, 32144, 32413, 32520, 32594, 32622,
        32656, 32660,
    ),
];

pub(crate) const TXSZ: [[[u16; 4]; 3]; 4] = [
    [[12800, 0, 0, 0], [12800, 0, 0, 0], [8448, 0, 0, 0]],
    [
        [20496, 2596, 0, 0],
        [20496, 2596, 0, 0],
        [14091, 1920, 0, 0],
    ],
    [
        [19782, 17588, 0, 0],
        [19782, 17588, 0, 0],
        [8466, 7166, 0, 0],
    ],
    [
        [26986, 21293, 0, 0],
        [26986, 21293, 0, 0],
        [15965, 10009, 0, 0],
    ],
];

pub(crate) const TXTP_INTRA2: [[[u16; 8]; 13]; 3] = [
    [
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
    ],
    [
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
        [26214, 19661, 13107, 6554, 0, 0, 0, 0],
    ],
    [
        [31641, 19954, 9996, 5285, 0, 0, 0, 0],
        [32623, 26007, 20788, 6101, 0, 0, 0, 0],
        [32406, 26881, 21090, 16043, 0, 0, 0, 0],
        [32383, 17555, 14181, 2075, 0, 0, 0, 0],
        [32743, 29854, 9634, 4865, 0, 0, 0, 0],
        [32708, 28298, 21019, 8777, 0, 0, 0, 0],
        [32731, 29436, 18257, 11320, 0, 0, 0, 0],
        [32611, 26448, 19732, 15329, 0, 0, 0, 0],
        [32649, 26049, 19862, 3372, 0, 0, 0, 0],
        [32721, 27231, 20192, 11269, 0, 0, 0, 0],
        [32499, 26692, 21510, 9653, 0, 0, 0, 0],
        [32685, 27153, 20767, 15540, 0, 0, 0, 0],
        [30800, 27212, 20745, 14221, 0, 0, 0, 0],
    ],
];

pub(crate) const ANGLE_DELTA: [[u16; 8]; 8] = [
    [30588, 27736, 25201, 9992, 5779, 2551, 0, 0],
    [30467, 27160, 23967, 9281, 5794, 2438, 0, 0],
    [28988, 21750, 19069, 13414, 9685, 1482, 0, 0],
    [28187, 21542, 17621, 15630, 10934, 4371, 0, 0],
    [31031, 21841, 18259, 13180, 10023, 3945, 0, 0],
    [30104, 22592, 20283, 15118, 11168, 2273, 0, 0],
    [30528, 21672, 17315, 12427, 10207, 3851, 0, 0],
    [29163, 22340, 20309, 15092, 11524, 2113, 0, 0],
];

pub(crate) const COEF_SKIP_8X8: [[u16; 2]; 13] = [
    [1220, 0],
    [31219, 0],
    [22638, 0],
    [16112, 0],
    [14177, 0],
    [6460, 0],
    [231, 0],
    [27365, 0],
    [14672, 0],
    [2765, 0],
    [16384, 0],
    [16384, 0],
    [16384, 0],
];

// coef.skip[2][*] for 16x16 luma transform blocks
pub(crate) const COEF_SKIP_16X16_CTX: [[u16; 2]; 13] = [
    [2811, 0],
    [27377, 0],
    [14729, 0],
    [9202, 0],
    [10337, 0],
    [6946, 0],
    [571, 0],
    [28990, 0],
    [17432, 0],
    [3787, 0],
    [16384, 0],
    [16384, 0],
    [16384, 0],
];

/// dav1d's `intra_mode_context`: maps a luma mode to its kf_y_mode context.
pub(crate) const INTRA_MODE_CONTEXT: [u8; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

/// dav1d's `al_part_ctx` for partition levels 64/32/16/8, indexed
/// `[dir][level - 1][partition]`; dir 0 is above, 1 is left.
///
/// A set bit `(4 - level)` records that the neighbour was partitioned at that
/// level; `get_partition_ctx` reads exactly that bit.
pub(crate) const AL_PART_CTX: [[[u8; 10]; 4]; 2] = [
    [
        [0x10, 0x10, 0x18, 0xff, 0x10, 0x18, 0x18, 0x18, 0x10, 0x1c],
        [0x18, 0x18, 0x1c, 0xff, 0x18, 0x1c, 0x1c, 0x1c, 0x18, 0x1e],
        [0x1c, 0x1c, 0x1e, 0xff, 0x1c, 0x1e, 0x1e, 0x1e, 0x1c, 0x1f],
        [0x1e, 0x1e, 0x1f, 0x1f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    ],
    [
        [0x10, 0x18, 0x10, 0xff, 0x18, 0x18, 0x10, 0x18, 0x1c, 0x10],
        [0x18, 0x1c, 0x18, 0xff, 0x1c, 0x1c, 0x18, 0x1c, 0x1e, 0x18],
        [0x1c, 0x1e, 0x1c, 0xff, 0x1e, 0x1e, 0x1c, 0x1e, 0x1f, 0x1c],
        [0x1e, 0x1f, 0x1e, 0x1f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every table must be strictly descending (a valid inverted CDF) up to
    /// the count slot, which starts at zero.
    #[test]
    fn tables_are_valid_descending_cdfs() {
        fn check(table: &[u16]) {
            // Rows are padded to the decoder's array size, so only the
            // meaningful prefix (up to the count slot) is checked.
            let end = table.iter().position(|&v| v == 0).unwrap_or(table.len());
            let values = &table[..end];
            assert!(!values.is_empty() && values[0] < 32768);
            assert!(values.windows(2).all(|w| w[0] > w[1]), "{values:?}");
        }
        for table in &PARTITION_64 {
            check(table);
        }
        for table in &PARTITION_32 {
            check(table);
        }
        for table in &PARTITION_16 {
            check(table);
        }
        check(&PARTITION_8);
        for table in &SKIP {
            check(table);
        }
        for above in &KF_Y_MODE {
            for table in above {
                check(table);
            }
        }
        for cfl in &UV_MODE {
            for table in cfl {
                check(table);
            }
        }
        for max in &TXSZ {
            for table in max {
                check(table);
            }
        }
        check(&CFL_SIGN);
        for table in &CFL_ALPHA {
            check(table);
        }
        for min in &TXTP_INTRA2 {
            for table in min {
                check(table);
            }
        }
        for table in &ANGLE_DELTA {
            check(table);
        }
        for table in &COEF_SKIP_8X8 {
            check(table);
        }
        for table in &COEF_SKIP_16X16_CTX {
            check(table);
        }
    }

    /// The inversion convention is `stored = 32768 - spec`.
    #[test]
    fn inversion_matches_spec_values() {
        assert_eq!(PARTITION_64[0][0], 32768 - 20137);
        assert_eq!(PARTITION_8[0], 32768 - 19132);
        assert_eq!(SKIP[0][0], 32768 - 31671);
        assert_eq!(KF_Y_MODE[0][0][0], 32768 - 15588);
    }

    #[test]
    fn intra_mode_context_is_dav1d() {
        assert_eq!(INTRA_MODE_CONTEXT[DC_PRED], 0);
        assert_eq!(INTRA_MODE_CONTEXT[V_PRED], 1);
        assert_eq!(INTRA_MODE_CONTEXT[H_PRED], 2);
        assert_eq!(INTRA_MODE_CONTEXT[SMOOTH_PRED], 0);
        assert_eq!(INTRA_MODE_CONTEXT[PAETH_PRED], 0);
        assert_eq!(INTRA_MODE_CONTEXT.len(), 13);
    }
}
