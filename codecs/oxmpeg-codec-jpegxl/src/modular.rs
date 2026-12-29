//! JPEG XL modular still decoding (M2b).
//!
//! Implements the modular frame payload on top of the M2a entropy
//! foundation: the DC-global stream (global MA tree, histograms and
//! group header), DC and AC group streams, MA-tree context modelling
//! with the modular predictors (including the weighted predictor),
//! and the RCT, palette and squeeze transforms. Colour conversion is
//! limited to the identity case: non-XYB, non-YCbCr 8/16-bit integer
//! samples, i.e. lossless Gray/RGB/RGBA stills. Anything else (VarDCT,
//! XYB, YCbCr, upsampling, patches/splines/noise, multi-frame input)
//! is rejected cleanly with `JxlError::Unsupported` rather than
//! producing partial pixels.
//!
//! The bitstream semantics follow the JPEG XL modular spec as exposed
//! by libjxl's decoder structure (group header, tree, transforms,
//! channel order, stream IDs used as the group property).

use crate::bitstream::BitReader;
use crate::container::collect_codestream;
use crate::entropy::EntropyDecoder;
use crate::error::{JxlError, Result};
use crate::frame::{FrameEncoding, FrameType};
use crate::header::{ColorSpace, ExtraChannelType, jxl_u32};

fn invalid(msg: &'static str) -> JxlError {
    JxlError::InvalidData(msg)
}

fn unsupported(msg: &'static str) -> JxlError {
    JxlError::Unsupported(msg)
}

/// XYB to sRGB conversion (inverse of forward_xyb from vardct.rs).
fn xyb_to_srgb(xyb: [f64; 3]) -> [f64; 3] {
    let gamma0 = xyb[1] + xyb[0];
    let gamma1 = xyb[1] - xyb[0];
    let gamma2 = xyb[2];
    let cbrt_bias = 0.15595420054924863f64;
    let mixed0 = (gamma0 + cbrt_bias).powi(3).max(0.0);
    let mixed1 = (gamma1 + cbrt_bias).powi(3).max(0.0);
    let mixed2 = (gamma2 + cbrt_bias).powi(3).max(0.0);
    let mixed = [mixed0, mixed1, mixed2];
    // Inverse of libjxl OPSIN_ABSORBANCE matrix:
    // [[11.03156690463986678, -9.86694390813156730, -0.16462299650830028],
    //  [-3.25414738107442592, 4.41877037758272539, -0.16462299650829884],
    //  [-3.65885128671368332, 2.71292304593609401, 1.94592824077758952]]
    let inv_matrix = [
        [11.03156690463986678, -9.86694390813156730, -0.16462299650830028],
        [-3.25414738107442592, 4.41877037758272539, -0.16462299650829884],
        [-3.65885128671368332, 2.71292304593609401, 1.94592824077758952],
    ];
    let lin0 = inv_matrix[0][0] * mixed[0] + inv_matrix[0][1] * mixed[1] + inv_matrix[0][2] * mixed[2];
    let lin1 = inv_matrix[1][0] * mixed[0] + inv_matrix[1][1] * mixed[1] + inv_matrix[1][2] * mixed[2];
    let lin2 = inv_matrix[2][0] * mixed[0] + inv_matrix[2][1] * mixed[1] + inv_matrix[2][2] * mixed[2];
    // Apply inverse gamma (sRGB transfer function)
    let lin_to_srgb = |v: f64| -> f64 {
        if v <= 0.0031308 {
            v / 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    [lin_to_srgb(lin0), lin_to_srgb(lin1), lin_to_srgb(lin2)]
}

/// Scale a linear-light sRGB value in [0,1] to an integer sample value.
fn srgb_to_u32(v: f64, bit_depth: u32) -> u32 {
    let max_val = if bit_depth >= 32 { u32::MAX } else { (1u32 << bit_depth) - 1 };
    (max_val as f64 * v.max(0.0).min(1.0)) as u32
}

fn mlog(msg: String) {
    tracing::debug!(target: "oxmpeg_codec_jpegxl::modular", "{msg}");
}

/// UnpackSigned from the JPEG XL spec (zigzag to signed).
fn unpack_signed(v: u32) -> i32 {
    ((v >> 1) as i32) ^ if v & 1 == 1 { -1 } else { 0 }
}

fn div_ceil(a: usize, b: usize) -> usize {
    a.div_ceil(b.max(1))
}

// ---------------------------------------------------------------------
// Weighted predictor header and state
// ---------------------------------------------------------------------

/// Weighted predictor parameters from a group header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WpHeader {
    pub p1c: i64,
    pub p2c: i64,
    pub p3ca: i64,
    pub p3cb: i64,
    pub p3cc: i64,
    pub p3cd: i64,
    pub p3ce: i64,
    pub w: [u32; 4],
}

impl Default for WpHeader {
    fn default() -> Self {
        Self {
            p1c: 16,
            p2c: 10,
            p3ca: 7,
            p3cb: 7,
            p3cc: 7,
            p3cd: 0,
            p3ce: 0,
            w: [0xd, 0xc, 0xc, 0xc],
        }
    }
}

fn read_wp_header(br: &mut BitReader<'_>) -> Result<WpHeader> {
    if br.get_bits1()? != 0 {
        return Ok(WpHeader::default());
    }
    let p1c = br.get_bits(5)? as i64;
    let p2c = br.get_bits(5)? as i64;
    let p3ca = br.get_bits(5)? as i64;
    let p3cb = br.get_bits(5)? as i64;
    let p3cc = br.get_bits(5)? as i64;
    let p3cd = br.get_bits(5)? as i64;
    let p3ce = br.get_bits(5)? as i64;
    let w = [
        br.get_bits(4)?,
        br.get_bits(4)?,
        br.get_bits(4)?,
        br.get_bits(4)?,
    ];
    Ok(WpHeader {
        p1c,
        p2c,
        p3ca,
        p3cb,
        p3cc,
        p3cd,
        p3ce,
        w,
    })
}

const DIVLOOKUP: [u32; 64] = [
    16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152, 1864135, 1677721,
    1525201, 1398101, 1290555, 1198372, 1118481, 1048576, 986895, 932067, 883011, 838860, 798915,
    762600, 729444, 699050, 671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288, 508400,
    493447, 479349, 466033, 453438, 441505, 430185, 419430, 409200, 399457, 390167, 381300, 372827,
    364722, 356962, 349525, 342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593, 294337,
    289262, 284359, 279620, 275036, 270600, 266305, 262144,
];

/// Weighted predictor state for one channel (spec: weighted predictor).
struct WpState<'a> {
    header: &'a WpHeader,
    prediction: [i64; 4],
    pred: i64,
    pred_errors: [Vec<u32>; 4],
    error: Vec<i64>,
}

impl<'a> WpState<'a> {
    fn new(header: &'a WpHeader, w: usize) -> Self {
        let n = (w + 2) * 2;
        Self {
            header,
            prediction: [0; 4],
            pred: 0,
            pred_errors: [vec![0; n], vec![0; n], vec![0; n], vec![0; n]],
            error: vec![0; n],
        }
    }

    fn error_weight(&self, x: u64, maxweight: u32) -> u32 {
        let v = x + 1;
        let log2 = 63 - v.leading_zeros();
        let mut shift = log2 as i32 - 5;
        if shift < 0 {
            shift = 0;
        }
        let idx = ((x >> shift) as usize).min(63);
        4 + ((u64::from(maxweight) * u64::from(DIVLOOKUP[idx])) >> shift) as u32
    }

    fn weighted_average(&self, p: &[i64; 4], mut w: [u32; 4]) -> i64 {
        let mut weight_sum: u32 = w.iter().sum();
        let log_weight = 31 - weight_sum.max(1).leading_zeros();
        for wi in w.iter_mut() {
            *wi >>= log_weight - 4;
        }
        weight_sum = w.iter().sum();
        let mut sum: i64 = i64::from(weight_sum >> 1) - 1;
        for i in 0..4 {
            sum += p[i] * w[i] as i64;
        }
        (sum * DIVLOOKUP[(weight_sum as usize).saturating_sub(1).min(63)] as i64) >> 24
    }

    // The many neighbour arguments mirror the predictor signature.
    #[allow(clippy::too_many_arguments)]
    fn predict(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        n_: i64,
        w_: i64,
        ne: i64,
        nw: i64,
        nn: i64,
        props: &mut [i32],
        prop_offset: usize,
    ) -> i64 {
        let cur_row = if y & 1 == 1 { 0 } else { w + 2 };
        let prev_row = if y & 1 == 1 { w + 2 } else { 0 };
        let pos_n = prev_row + x;
        let pos_ne = if x < w - 1 { pos_n + 1 } else { pos_n };
        let pos_nw = if x > 0 { pos_n - 1 } else { pos_n };
        let mut weights = [0u32; 4];
        for i in 0..4 {
            let s = self.pred_errors[i][pos_n] as u64
                + self.pred_errors[i][pos_ne] as u64
                + self.pred_errors[i][pos_nw] as u64;
            weights[i] = self.error_weight(s, self.header.w[i]);
        }
        let n = n_ << 3;
        let wv = w_ << 3;
        let ne = ne << 3;
        let nw = nw << 3;
        let nn = nn << 3;
        let te_w = if x == 0 {
            0
        } else {
            self.error[cur_row + x - 1]
        };
        let te_n = self.error[pos_n];
        let te_nw = self.error[pos_nw];
        let sum_wn = te_n + te_w;
        let te_ne = self.error[pos_ne];
        if prop_offset < props.len() {
            let mut p = te_w;
            if te_n.abs() > p.abs() {
                p = te_n;
            }
            if te_nw.abs() > p.abs() {
                p = te_nw;
            }
            if te_ne.abs() > p.abs() {
                p = te_ne;
            }
            props[prop_offset] = p as i32;
        }
        self.prediction[0] = wv + ne - n;
        self.prediction[1] = n - (((sum_wn + te_ne) * self.header.p1c) >> 5);
        self.prediction[2] = wv - (((sum_wn + te_nw) * self.header.p2c) >> 5);
        self.prediction[3] = n
            - ((te_nw * self.header.p3ca
                + te_n * self.header.p3cb
                + te_ne * self.header.p3cc
                + (nn - n) * self.header.p3cd
                + (nw - wv) * self.header.p3ce)
                >> 5);
        self.pred = self.weighted_average(&self.prediction, weights);
        if ((te_n ^ te_w) | (te_n ^ te_nw)) > 0 {
            return (self.pred + 3) >> 3;
        }
        let mx = wv.max(ne).max(n);
        let mn = wv.min(ne).min(n);
        self.pred = self.pred.clamp(mn, mx);
        (self.pred + 3) >> 3
    }

    fn update_errors(&mut self, val: i64, x: usize, y: usize, w: usize) {
        let cur_row = if y & 1 == 1 { 0 } else { w + 2 };
        let prev_row = if y & 1 == 1 { w + 2 } else { 0 };
        let val = val << 3;
        self.error[cur_row + x] = self.pred - val;
        for i in 0..4 {
            let err = ((self.prediction[i] - val).abs() + 3) >> 3;
            self.pred_errors[i][cur_row + x] = err as u32;
            self.pred_errors[i][prev_row + x + 1] =
                self.pred_errors[i][prev_row + x + 1].wrapping_add(err as u32);
        }
    }
}

// ---------------------------------------------------------------------
// Predictors
// ---------------------------------------------------------------------

fn clamped_gradient(n: i64, wv: i64, l: i64) -> i64 {
    let m = n.min(wv);
    let mx = n.max(wv);
    let grad = n.wrapping_add(wv).wrapping_sub(l);
    if l < m {
        mx
    } else if l > mx {
        m
    } else {
        grad
    }
}

fn select_pred(a: i64, b: i64, c: i64) -> i64 {
    let p = a + b - c;
    if (p - a).abs() < (p - b).abs() { a } else { b }
}

/// Neighbourhood of a pixel, with the spec edge rules.
#[derive(Debug, Clone, Copy)]
struct Neighbours {
    left: i64,
    top: i64,
    topleft: i64,
    topright: i64,
    leftleft: i64,
    toptop: i64,
    toprightright: i64,
}

fn predict_one(predictor: u32, nb: &Neighbours, wp_pred: i64) -> i64 {
    match predictor {
        0 => 0,
        1 => nb.left,
        2 => nb.top,
        3 => (nb.left + nb.top) / 2,
        4 => select_pred(nb.left, nb.top, nb.topleft),
        5 => clamped_gradient(nb.left, nb.top, nb.topleft),
        6 => wp_pred,
        7 => nb.topright,
        8 => nb.topleft,
        9 => nb.leftleft,
        10 => (nb.left + nb.topleft) / 2,
        11 => (nb.topleft + nb.top) / 2,
        12 => (nb.top + nb.topright) / 2,
        13 => {
            (6 * nb.top - 2 * nb.toptop
                + 7 * nb.left
                + nb.leftleft
                + nb.toprightright
                + 3 * nb.topright
                + 8)
                / 16
        }
        _ => 0,
    }
}

// ---------------------------------------------------------------------
// Modular image and transforms
// ---------------------------------------------------------------------

const NUM_STATIC_PROPERTIES: usize = 2;
const NUM_NONREF_PROPERTIES: usize = NUM_STATIC_PROPERTIES + 13 + 1;
const WP_PROPERTY: usize = NUM_NONREF_PROPERTIES - 1;
const EXTRA_PROPS_PER_CHANNEL: usize = 4;

#[derive(Debug, Clone)]
pub(crate) struct Channel {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) hshift: i32,
    pub(crate) vshift: i32,
    pub(crate) data: Vec<i32>,
}

impl Channel {
    pub(crate) fn new(w: usize, h: usize, hshift: i32, vshift: i32) -> Self {
        Self {
            w,
            h,
            hshift,
            vshift,
            data: vec![0; w.saturating_mul(h)],
        }
    }
    fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.w + x]
    }
    fn resize_dims(&mut self, w: usize, h: usize) {
        self.w = w;
        self.h = h;
        self.data.resize(w.saturating_mul(h), 0);
        self.data.truncate(w.saturating_mul(h));
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ModImage {
    pub(crate) channels: Vec<Channel>,
    pub(crate) nb_meta: usize,
    pub(crate) bitdepth: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SqueezeParams {
    horizontal: bool,
    in_place: bool,
    begin_c: u32,
    num_c: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Transform {
    Rct {
        begin_c: u32,
        rct_type: u32,
    },
    Palette {
        begin_c: u32,
        num_c: u32,
        nb_colors: u32,
        nb_deltas: u32,
        predictor: u32,
    },
    Squeeze {
        squeezes: Vec<SqueezeParams>,
    },
}

fn check_equal_channels(image: &ModImage, c1: usize, c2: usize) -> Result<()> {
    if c2 >= image.channels.len() || c2 < c1 {
        return Err(invalid("transform channel range out of bounds"));
    }
    if c1 < image.nb_meta && c2 >= image.nb_meta {
        return Err(invalid("transform mixes meta and non-meta channels"));
    }
    let ch1 = &image.channels[c1];
    for c in (c1 + 1)..=c2 {
        let ch2 = &image.channels[c];
        if ch1.w != ch2.w || ch1.h != ch2.h || ch1.hshift != ch2.hshift || ch1.vshift != ch2.vshift
        {
            return Err(invalid("transform channels have differing dimensions"));
        }
    }
    Ok(())
}

fn default_squeeze_params(image: &ModImage) -> Vec<SqueezeParams> {
    let mut params = Vec::new();
    if image.nb_meta >= image.channels.len() {
        return params;
    }
    let nb_channels = image.channels.len() - image.nb_meta;
    let mut w = image.channels[image.nb_meta].w;
    let mut h = image.channels[image.nb_meta].h;
    if nb_channels > 2
        && image.channels[image.nb_meta + 1].w == w
        && image.channels[image.nb_meta + 1].h == h
    {
        params.push(SqueezeParams {
            horizontal: true,
            in_place: false,
            begin_c: (image.nb_meta + 1) as u32,
            num_c: 2,
        });
        params.push(SqueezeParams {
            horizontal: false,
            in_place: false,
            begin_c: (image.nb_meta + 1) as u32,
            num_c: 2,
        });
    }
    let main = SqueezeParams {
        horizontal: false,
        in_place: true,
        begin_c: image.nb_meta as u32,
        num_c: nb_channels as u32,
    };
    if w <= h && h > 8 {
        params.push(SqueezeParams {
            horizontal: false,
            ..main
        });
        h = h.div_ceil(2);
    }
    while w > 8 || h > 8 {
        if w > 8 {
            params.push(SqueezeParams {
                horizontal: true,
                ..main
            });
            w = w.div_ceil(2);
        }
        if h > 8 {
            params.push(SqueezeParams {
                horizontal: false,
                ..main
            });
            h = h.div_ceil(2);
        }
    }
    params
}

impl Transform {
    fn meta_apply(&mut self, image: &mut ModImage) -> Result<()> {
        match self {
            Transform::Rct { begin_c, .. } => {
                let b = *begin_c as usize;
                check_equal_channels(image, b, b + 2)
            }
            Transform::Palette {
                begin_c,
                num_c,
                nb_colors,
                nb_deltas,
                ..
            } => {
                let begin = *begin_c as usize;
                let nb = *num_c as usize;
                if nb == 0 {
                    return Err(invalid("palette transform with no channels"));
                }
                let end = begin + nb - 1;
                check_equal_channels(image, begin, end)?;
                if begin >= image.nb_meta {
                    image.nb_meta += 1;
                } else {
                    if end >= image.nb_meta {
                        return Err(invalid("palette transform mixes meta channels"));
                    }
                    image.nb_meta = (image.nb_meta as i64 + 2 - nb as i64).max(0) as usize;
                }
                let total = (*nb_colors + *nb_deltas) as usize;
                let nrows = nb;
                image.channels.drain(begin + 1..=end);
                image.channels.insert(0, Channel::new(total, nrows, -1, -1));
                Ok(())
            }
            Transform::Squeeze { squeezes } => {
                if squeezes.is_empty() {
                    // Fill in the default parameters before mutating, so the
                    // inverse pass sees the same list.
                    let defs = default_squeeze_params(image);
                    *squeezes = defs;
                }
                let params = squeezes.clone();
                for p in &params {
                    meta_squeeze_one(image, p)?;
                }
                Ok(())
            }
        }
    }

    fn inverse(&self, image: &mut ModImage, wp: &WpHeader) -> Result<()> {
        match self {
            Transform::Rct { begin_c, rct_type } => inv_rct(image, *begin_c as usize, *rct_type),
            Transform::Palette {
                begin_c,
                nb_deltas,
                predictor,
                ..
            } => inv_palette(image, *begin_c as usize, *nb_deltas, *predictor, wp),
            Transform::Squeeze { squeezes } => inv_squeeze(image, squeezes),
        }
    }
}

fn meta_squeeze_one(image: &mut ModImage, p: &SqueezeParams) -> Result<()> {
    let beginc = p.begin_c as usize;
    if p.num_c == 0 {
        return Err(invalid("squeeze with no channels"));
    }
    let endc = beginc + p.num_c as usize - 1;
    if endc >= image.channels.len() {
        return Err(invalid("squeeze channel range out of bounds"));
    }
    if beginc < image.nb_meta {
        if endc >= image.nb_meta {
            return Err(invalid("squeeze mixes meta and non-meta channels"));
        }
        if !p.in_place {
            return Err(invalid("meta squeeze must be in place"));
        }
        image.nb_meta += p.num_c as usize;
    }
    let offset = if p.in_place {
        endc + 1
    } else {
        image.channels.len()
    };
    for c in beginc..=endc {
        let (w, h, hs, vs) = {
            let ch = &image.channels[c];
            if ch.hshift > 30 || ch.vshift > 30 {
                return Err(invalid("too many squeezes"));
            }
            if ch.w == 0 || ch.h == 0 {
                return Err(invalid("squeezing an empty channel"));
            }
            (ch.w, ch.h, ch.hshift, ch.vshift)
        };
        let (new_w, new_h, res_w, res_h, nhs, nvs);
        if p.horizontal {
            new_w = w.div_ceil(2);
            new_h = h;
            res_w = w - new_w;
            res_h = h;
            nhs = if hs >= 0 { hs + 1 } else { hs };
            nvs = vs;
        } else {
            new_w = w;
            new_h = h.div_ceil(2);
            res_w = w;
            res_h = h - new_h;
            nhs = hs;
            nvs = if vs >= 0 { vs + 1 } else { vs };
        }
        {
            let ch = &mut image.channels[c];
            ch.hshift = nhs;
            ch.vshift = nvs;
            ch.resize_dims(new_w, new_h);
        }
        let placeholder = Channel::new(res_w, res_h, nhs, nvs);
        image.channels.insert(offset + (c - beginc), placeholder);
    }
    Ok(())
}

pub(crate) fn undo_transforms(
    image: &mut ModImage,
    transforms: &[Transform],
    wp: &WpHeader,
) -> Result<()> {
    for t in transforms.iter().rev() {
        t.inverse(image, wp)?;
    }
    Ok(())
}

fn inv_rct(image: &mut ModImage, begin: usize, rct_type: u32) -> Result<()> {
    check_equal_channels(image, begin, begin + 2)?;
    if rct_type == 0 {
        return Ok(());
    }
    let permutation = (rct_type / 7) as usize;
    if permutation >= 6 {
        return Err(invalid("invalid RCT permutation"));
    }
    let custom = (rct_type % 7) as i64;
    let dest = |which: usize| -> usize {
        begin
            + match which {
                0 => permutation % 3,
                1 => (permutation + 1 + permutation / 3) % 3,
                _ => (permutation + 2 - permutation / 3) % 3,
            }
    };
    let (d0, d1, d2) = (dest(0), dest(1), dest(2));
    if custom == 0 {
        let dummy = Channel::new(0, 0, 0, 0);
        let ch0 = std::mem::replace(&mut image.channels[begin], dummy.clone());
        let ch1 = std::mem::replace(&mut image.channels[begin + 1], dummy.clone());
        let ch2 = std::mem::replace(&mut image.channels[begin + 2], dummy);
        image.channels[d0] = ch0;
        image.channels[d1] = ch1;
        image.channels[d2] = ch2;
        return Ok(());
    }
    let (w, h) = (image.channels[begin].w, image.channels[begin].h);
    for y in 0..h {
        for x in 0..w {
            let in0 = image.channels[begin].at(x, y);
            let in1 = image.channels[begin + 1].at(x, y);
            let in2 = image.channels[begin + 2].at(x, y);
            let (o0, o1, o2): (i32, i32, i32);
            if custom == 6 {
                let tmp = in0.wrapping_sub(in2 >> 1);
                let g = in2.wrapping_add(tmp);
                let b = tmp.wrapping_sub(in1 >> 1);
                let r = b.wrapping_add(in1);
                o0 = r;
                o1 = g;
                o2 = b;
            } else {
                let first = in0;
                let mut second = in1;
                let mut third = in2;
                if custom & 1 == 1 {
                    third = third.wrapping_add(first);
                }
                let second_mode = custom >> 1;
                if second_mode == 1 {
                    second = second.wrapping_add(first);
                } else if second_mode == 2 {
                    second = second.wrapping_add(first.wrapping_add(third) >> 1);
                }
                o0 = first;
                o1 = second;
                o2 = third;
            }
            image.channels[d0].data[y * w + x] = o0;
            image.channels[d1].data[y * w + x] = o1;
            image.channels[d2].data[y * w + x] = o2;
        }
    }
    Ok(())
}

const DELTA_PALETTE: [[i32; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];

fn palette_scale(value: i64, bit_depth: i32) -> i32 {
    ((value * ((1i64 << bit_depth) - 1)) >> 2) as i32
}

fn get_palette_value(
    palette: &[i32],
    palette_w: usize,
    index: i32,
    c: usize,
    palette_size: usize,
    bit_depth: i32,
) -> i32 {
    const SMALL_CUBE_OFFSET: i32 = 64;
    if index < 0 {
        if c >= 3 {
            return 0;
        }
        let mut idx = -(index + 1);
        idx %= 1 + 2 * (DELTA_PALETTE.len() as i32 - 1);
        let mult = if idx & 1 == 1 { 1 } else { -1 };
        let mut result = DELTA_PALETTE[((idx + 1) >> 1) as usize][c] * mult;
        if bit_depth > 8 {
            result *= 1 << (bit_depth - 8);
        }
        return result;
    }
    let index = index as usize;
    if index >= palette_size && index < palette_size + SMALL_CUBE_OFFSET as usize {
        if c >= 3 {
            return 0;
        }
        let v = (index - palette_size) >> (c * 2);
        return palette_scale((v % 4) as i64, bit_depth) + (1 << (bit_depth - 3).max(0));
    }
    if index >= palette_size + SMALL_CUBE_OFFSET as usize {
        if c >= 3 {
            return 0;
        }
        let mut v = index - palette_size - SMALL_CUBE_OFFSET as usize;
        if c == 1 {
            v /= 5;
        } else if c == 2 {
            v /= 25;
        }
        return palette_scale((v % 5) as i64, bit_depth);
    }
    palette[c * palette_w + index]
}

fn neighbours_of(ch: &Channel, x: usize, y: usize) -> Neighbours {
    let w = ch.w;
    let get = |xx: usize, yy: usize| -> i64 { ch.at(xx, yy) as i64 };
    let left = if x > 0 {
        get(x - 1, y)
    } else if y > 0 {
        get(x, y - 1)
    } else {
        0
    };
    let top = if y > 0 { get(x, y - 1) } else { left };
    let topleft = if x > 0 && y > 0 {
        get(x - 1, y - 1)
    } else {
        left
    };
    let topright = if y > 0 && x + 1 < w {
        get(x + 1, y - 1)
    } else {
        top
    };
    let leftleft = if x > 1 { get(x - 2, y) } else { left };
    let toptop = if y > 1 { get(x, y - 2) } else { top };
    let toprightright = if y > 0 && x + 2 < w {
        get(x + 2, y - 1)
    } else {
        topright
    };
    Neighbours {
        left,
        top,
        topleft,
        topright,
        leftleft,
        toptop,
        toprightright,
    }
}

fn inv_palette(
    image: &mut ModImage,
    begin_c: usize,
    nb_deltas: u32,
    predictor: u32,
    wp: &WpHeader,
) -> Result<()> {
    if image.nb_meta < 1 {
        return Err(invalid("palette transform without a palette channel"));
    }
    let nb_meta_before = image.nb_meta;
    let nb = image.channels[0].h;
    let c0 = begin_c + 1;
    if c0 >= image.channels.len() {
        return Err(invalid("palette channel out of range"));
    }
    if nb < 1 {
        return Err(invalid("corrupt palette transform"));
    }
    let (w, h, hs, vs) = {
        let ch = &image.channels[c0];
        (ch.w, ch.h, ch.hshift, ch.vshift)
    };
    for _ in 1..nb {
        image.channels.insert(c0 + 1, Channel::new(w, h, hs, vs));
    }
    let palette_w = image.channels[0].w;
    let palette = image.channels[0].data.clone();
    let bit_depth = (image.bitdepth as i32).min(24);
    if w > 0 && h > 0 {
        if nb_deltas == 0 && predictor == 0 {
            if nb == 1 {
                for y in 0..h {
                    for x in 0..w {
                        let raw = image.channels[c0].at(x, y);
                        let index = raw.clamp(0, palette_w as i32 - 1);
                        let v =
                            get_palette_value(&palette, palette_w, index, 0, palette_w, bit_depth);
                        image.channels[c0].data[y * w + x] = v;
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let index = image.channels[c0].at(x, y);
                        for c in 0..nb {
                            let v = get_palette_value(
                                &palette, palette_w, index, c, palette_w, bit_depth,
                            );
                            image.channels[c0 + c].data[y * w + x] = v;
                        }
                    }
                }
            }
        } else {
            let indices = image.channels[c0].data.clone();
            for c in 0..nb {
                let mut wp_state = if predictor == 6 {
                    Some(WpState::new(wp, w))
                } else {
                    None
                };
                for y in 0..h {
                    for x in 0..w {
                        let index = indices[y * w + x];
                        let entry =
                            get_palette_value(&palette, palette_w, index, c, palette_w, bit_depth);
                        let val: i32;
                        if (index as i64) < nb_deltas as i64 {
                            let nbhr = neighbours_of(&image.channels[c0 + c], x, y);
                            let guess = if let Some(state) = wp_state.as_mut() {
                                let mut dummy_props = [0i32; 16];
                                state.predict(
                                    x,
                                    y,
                                    w,
                                    nbhr.top,
                                    nbhr.left,
                                    nbhr.topright,
                                    nbhr.topleft,
                                    nbhr.toptop,
                                    &mut dummy_props,
                                    WP_PROPERTY,
                                )
                            } else {
                                predict_one(predictor, &nbhr, 0)
                            };
                            val = guess.wrapping_add(entry as i64) as i32;
                        } else {
                            val = entry;
                            if let Some(state) = wp_state.as_mut() {
                                // Keep the weighted state in step even for
                                // non-delta pixels, as libjxl does.
                                let nbhr = neighbours_of(&image.channels[c0 + c], x, y);
                                let mut dummy_props = [0i32; 16];
                                let _ = state.predict(
                                    x,
                                    y,
                                    w,
                                    nbhr.top,
                                    nbhr.left,
                                    nbhr.topright,
                                    nbhr.topleft,
                                    nbhr.toptop,
                                    &mut dummy_props,
                                    WP_PROPERTY,
                                );
                            }
                        }
                        image.channels[c0 + c].data[y * w + x] = val;
                        if let Some(state) = wp_state.as_mut() {
                            state.update_errors(val as i64, x, y, w);
                        }
                    }
                }
            }
        }
    }
    if c0 >= nb_meta_before {
        image.nb_meta -= 1;
    } else {
        image.nb_meta = (image.nb_meta as i64 - 2 + nb as i64).max(0) as usize;
    }
    image.channels.remove(0);
    Ok(())
}

fn smooth_tendency(b: i64, a: i64, n: i64) -> i64 {
    let mut diff: i64 = 0;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff
}

fn inv_h_squeeze(image: &mut ModImage, c: usize, rc: usize) -> Result<()> {
    let (cw, chh, chs, cvs) = {
        let ch = &image.channels[c];
        (ch.w, ch.h, ch.hshift, ch.vshift)
    };
    let (rw, rh) = (image.channels[rc].w, image.channels[rc].h);
    if cw != div_ceil(cw + rw, 2) || chh != rh {
        return Err(invalid("corrupt horizontal squeeze"));
    }
    let new_hshift = if chs > 0 { chs - 1 } else { chs };
    if rw == 0 {
        image.channels[c].hshift = new_hshift;
        return Ok(());
    }
    let mut out = Channel::new(cw + rw, chh, new_hshift, cvs);
    if rh == 0 {
        image.channels[c] = out;
        return Ok(());
    }
    for y in 0..chh {
        for x in 0..rw {
            let residual = image.channels[rc].at(x, y) as i64;
            let avg = image.channels[c].at(x, y) as i64;
            let next_avg = if x + 1 < cw {
                image.channels[c].at(x + 1, y) as i64
            } else {
                avg
            };
            let left = if x > 0 {
                out.at(2 * x - 1, y) as i64
            } else {
                avg
            };
            let diff = residual + smooth_tendency(left, avg, next_avg);
            let a_val = avg + diff / 2;
            let ow = out.w;
            out.data[y * ow + 2 * x] = a_val as i32;
            out.data[y * ow + 2 * x + 1] = (a_val - diff) as i32;
        }
        if out.w % 2 == 1 {
            let ow = out.w;
            let v = image.channels[c].at(cw - 1, y);
            out.data[y * ow + ow - 1] = v;
        }
    }
    image.channels[c] = out;
    Ok(())
}

fn inv_v_squeeze(image: &mut ModImage, c: usize, rc: usize) -> Result<()> {
    let (cw, chh, chs, cvs) = {
        let ch = &image.channels[c];
        (ch.w, ch.h, ch.hshift, ch.vshift)
    };
    let (rw, rh) = (image.channels[rc].w, image.channels[rc].h);
    if chh != div_ceil(chh + rh, 2) || cw != rw {
        return Err(invalid("corrupt vertical squeeze"));
    }
    let new_vshift = if cvs > 0 { cvs - 1 } else { cvs };
    if rh == 0 {
        image.channels[c].vshift = new_vshift;
        return Ok(());
    }
    let mut out = Channel::new(cw, chh + rh, chs, new_vshift);
    if rw == 0 {
        image.channels[c] = out;
        return Ok(());
    }
    for y in 0..rh {
        for x in 0..cw {
            let residual = image.channels[rc].at(x, y) as i64;
            let avg = image.channels[c].at(x, y) as i64;
            let next_avg = if y + 1 < chh {
                image.channels[c].at(x, y + 1) as i64
            } else {
                avg
            };
            let top = if y > 0 {
                out.at(x, 2 * y - 1) as i64
            } else {
                avg
            };
            let diff = residual + smooth_tendency(top, avg, next_avg);
            let o_val = avg + diff / 2;
            out.data[(2 * y) * cw + x] = o_val as i32;
            out.data[(2 * y + 1) * cw + x] = (o_val - diff) as i32;
        }
    }
    if out.h % 2 == 1 {
        let y = chh - 1;
        for x in 0..cw {
            let v = image.channels[c].at(x, y);
            out.data[(2 * y) * cw + x] = v;
        }
    }
    image.channels[c] = out;
    Ok(())
}

fn inv_squeeze(image: &mut ModImage, parameters: &[SqueezeParams]) -> Result<()> {
    for p in parameters.iter().rev() {
        let beginc = p.begin_c as usize;
        if p.num_c == 0 || beginc + p.num_c as usize > image.channels.len() {
            return Err(invalid("squeeze channel range out of bounds"));
        }
        let endc = beginc + p.num_c as usize - 1;
        let offset = if p.in_place {
            endc + 1
        } else {
            image.channels.len() + beginc - endc - 1
        };
        if beginc < image.nb_meta {
            if image.nb_meta <= p.num_c as usize {
                return Err(invalid("corrupt squeeze meta channels"));
            }
            image.nb_meta -= p.num_c as usize;
        }
        for c in beginc..=endc {
            let rc = offset + (c - beginc);
            if rc >= image.channels.len() {
                return Err(invalid("squeeze residual out of range"));
            }
            if image.channels[c].w < image.channels[rc].w
                || image.channels[c].h < image.channels[rc].h
            {
                return Err(invalid("corrupt squeeze transform"));
            }
            if p.horizontal {
                inv_h_squeeze(image, c, rc)?;
            } else {
                inv_v_squeeze(image, c, rc)?;
            }
        }
        image.channels.drain(offset..offset + p.num_c as usize);
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Group header and MA tree
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub(crate) struct GroupHeader {
    pub(crate) use_global_tree: bool,
    pub(crate) wp: WpHeader,
    pub(crate) transforms: Vec<Transform>,
}

fn read_transform(br: &mut BitReader<'_>) -> Result<Transform> {
    // U32(Val(0), Val(1), Val(2), Val(3), default 0) is a plain 2-bit read.
    let id = br.get_bits(2)? as usize;
    if id == 3 {
        return Err(invalid("invalid modular transform id"));
    }
    let read_begin =
        |br: &mut BitReader<'_>| -> Result<u32> { jxl_u32(br, [0, 8, 72, 1096], [3, 6, 10, 13]) };
    match id {
        0 => {
            let begin_c = read_begin(br)?;
            let rct_type = jxl_u32(br, [6, 0, 2, 10], [0, 2, 4, 6])?;
            if rct_type >= 42 {
                return Err(invalid("invalid RCT type"));
            }
            Ok(Transform::Rct { begin_c, rct_type })
        }
        1 => {
            let begin_c = read_begin(br)?;
            let num_c = jxl_u32(br, [1, 3, 4, 1], [0, 0, 0, 13])?;
            let nb_colors = jxl_u32(br, [0, 256, 1280, 5376], [8, 10, 12, 16])?;
            let nb_deltas = jxl_u32(br, [0, 1, 257, 1281], [0, 8, 10, 16])?;
            let predictor = br.get_bits(4)?;
            if predictor >= 14 {
                return Err(invalid("invalid palette predictor"));
            }
            Ok(Transform::Palette {
                begin_c,
                num_c,
                nb_colors,
                nb_deltas,
                predictor,
            })
        }
        _ => {
            let num_squeezes = jxl_u32(br, [0, 1, 9, 41], [0, 4, 6, 8])?;
            let mut squeezes = Vec::new();
            for _ in 0..num_squeezes {
                let horizontal = br.get_bits1()? != 0;
                let in_place = br.get_bits1()? != 0;
                let begin_c = read_begin(br)?;
                let num_c = jxl_u32(br, [1, 2, 3, 4], [0, 0, 0, 4])?;
                squeezes.push(SqueezeParams {
                    horizontal,
                    in_place,
                    begin_c,
                    num_c,
                });
            }
            Ok(Transform::Squeeze { squeezes })
        }
    }
}

fn read_group_header(br: &mut BitReader<'_>) -> Result<GroupHeader> {
    let use_global_tree = br.get_bits1()? != 0;
    let wp = read_wp_header(br)?;
    let num_transforms = jxl_u32(br, [0, 1, 2, 18], [0, 0, 4, 8])?;
    let mut transforms = Vec::new();
    for _ in 0..num_transforms {
        transforms.push(read_transform(br)?);
    }
    Ok(GroupHeader {
        use_global_tree,
        wp,
        transforms,
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TreeNode {
    property: i32,
    splitval: i32,
    lchild: u32,
    rchild: u32,
    predictor: u32,
    predictor_offset: i64,
    multiplier: i32,
}

const CTX_SPLITVAL: u32 = 0;
const CTX_PROPERTY: u32 = 1;
const CTX_PREDICTOR: u32 = 2;
const CTX_OFFSET: u32 = 3;
const CTX_MUL_LOG: u32 = 4;
const CTX_MUL_BITS: u32 = 5;

pub(crate) fn decode_tree(br: &mut BitReader<'_>, tree_size_limit: usize) -> Result<Vec<TreeNode>> {
    let mut dec = EntropyDecoder::init(br, 6)?;
    let mut tree: Vec<TreeNode> = Vec::new();
    let mut leaf_id: u32 = 0;
    let mut to_decode: usize = 1;
    while to_decode > 0 {
        if tree.len() > tree_size_limit {
            return Err(invalid("MA tree too large"));
        }
        to_decode -= 1;
        let prop1 = dec.read_symbol(br, CTX_PROPERTY)?;
        if prop1 > 256 {
            return Err(invalid("invalid MA tree property"));
        }
        let property = prop1 as i32 - 1;
        if property == -1 {
            let predictor = dec.read_symbol(br, CTX_PREDICTOR)?;
            if predictor >= 14 {
                return Err(invalid("invalid MA predictor"));
            }
            let predictor_offset = unpack_signed(dec.read_symbol(br, CTX_OFFSET)?) as i64;
            let mul_log = dec.read_symbol(br, CTX_MUL_LOG)?;
            if mul_log >= 31 {
                return Err(invalid("invalid MA multiplier log"));
            }
            let mul_bits = dec.read_symbol(br, CTX_MUL_BITS)?;
            if mul_bits >= (1u32 << (31 - mul_log)) - 1 {
                return Err(invalid("invalid MA multiplier"));
            }
            let multiplier = ((mul_bits + 1) << mul_log) as i32;
            tree.push(TreeNode {
                property: -1,
                splitval: 0,
                lchild: leaf_id,
                rchild: 0,
                predictor,
                predictor_offset,
                multiplier,
            });
            leaf_id += 1;
            continue;
        }
        let splitval = unpack_signed(dec.read_symbol(br, CTX_SPLITVAL)?);
        let lchild = (tree.len() + to_decode + 1) as u32;
        let rchild = (tree.len() + to_decode + 2) as u32;
        tree.push(TreeNode {
            property,
            splitval,
            lchild,
            rchild,
            predictor: 0,
            predictor_offset: 0,
            multiplier: 1,
        });
        to_decode += 2;
    }
    for node in &tree {
        if node.property >= 0
            && (node.lchild as usize >= tree.len() || node.rchild as usize >= tree.len())
        {
            return Err(invalid("MA tree child out of range"));
        }
    }
    Ok(tree)
}

// ---------------------------------------------------------------------
// Channel decoding
// ---------------------------------------------------------------------

fn decode_channel(
    br: &mut BitReader<'_>,
    decoder: &mut EntropyDecoder,
    tree: &[TreeNode],
    wp_header: &WpHeader,
    chan: usize,
    group_id: usize,
    image: &mut ModImage,
) -> Result<()> {
    let (w, h) = (image.channels[chan].w, image.channels[chan].h);
    if w == 0 || h == 0 {
        return Ok(());
    }
    let max_prop = tree
        .iter()
        .map(|n| n.property.max(0) as usize)
        .max()
        .unwrap_or(0);
    let nprops = if max_prop < NUM_NONREF_PROPERTIES {
        NUM_NONREF_PROPERTIES
    } else {
        NUM_NONREF_PROPERTIES
            + div_ceil(
                max_prop + 1 - NUM_NONREF_PROPERTIES,
                EXTRA_PROPS_PER_CHANNEL,
            ) * EXTRA_PROPS_PER_CHANNEL
    };
    let mut props = vec![0i32; nprops];
    let mut wp_state = WpState::new(wp_header, w);
    let extra_slots = nprops - NUM_NONREF_PROPERTIES;
    // Eligible previous channels for the reference properties, in the
    // order libjxl collects them (nearest previous first).
    let (cur_w, cur_h, cur_hs, cur_vs) = {
        let ch = &image.channels[chan];
        (ch.w, ch.h, ch.hshift, ch.vshift)
    };
    let mut ref_channels: Vec<usize> = Vec::new();
    {
        let mut j = chan as i64 - 1;
        while j >= 0 && ref_channels.len() * EXTRA_PROPS_PER_CHANNEL < extra_slots {
            let pc = &image.channels[j as usize];
            if pc.w == cur_w && pc.h == cur_h && pc.hshift == cur_hs && pc.vshift == cur_vs {
                ref_channels.push(j as usize);
            }
            j -= 1;
        }
    }
    let mut ref_values: Vec<[i32; 4]> = vec![[0; 4]; ref_channels.len()];

    for y in 0..h {
        props[0] = chan as i32;
        props[1] = group_id as i32;
        props[2] = y as i32;
        props[9] = 0;
        for x in 0..w {
            // Snapshot neighbours and reference values before mutably
            // borrowing the current channel.
            let nbhr = neighbours_of(&image.channels[chan], x, y);
            for (slot, &rc) in ref_channels.iter().enumerate() {
                let pc = &image.channels[rc];
                let v = pc.at(x, y) as i64;
                let vleft = if x > 0 { pc.at(x - 1, y) as i64 } else { 0 };
                let vtop = if y > 0 { pc.at(x, y - 1) as i64 } else { vleft };
                let vtopleft = if x > 0 && y > 0 {
                    pc.at(x - 1, y - 1) as i64
                } else {
                    vleft
                };
                let vpred = clamped_gradient(vleft, vtop, vtopleft);
                ref_values[slot] = [
                    v.abs() as i32,
                    v as i32,
                    (v - vpred).abs() as i32,
                    (v - vpred) as i32,
                ];
            }
            props[3] = x as i32;
            props[4] = nbhr.top.abs() as i32;
            props[5] = nbhr.left.abs() as i32;
            props[6] = nbhr.top as i32;
            props[7] = nbhr.left as i32;
            props[8] = nbhr.left.wrapping_sub(props[9] as i64) as i32;
            props[9] = nbhr.left.wrapping_add(nbhr.top).wrapping_sub(nbhr.topleft) as i32;
            props[10] = nbhr.left.wrapping_sub(nbhr.topleft) as i32;
            props[11] = nbhr.topleft.wrapping_sub(nbhr.top) as i32;
            props[12] = nbhr.top.wrapping_sub(nbhr.topright) as i32;
            props[13] = nbhr.top.wrapping_sub(nbhr.toptop) as i32;
            props[14] = nbhr.left.wrapping_sub(nbhr.leftleft) as i32;
            let wp_pred = wp_state.predict(
                x,
                y,
                w,
                nbhr.top,
                nbhr.left,
                nbhr.topright,
                nbhr.topleft,
                nbhr.toptop,
                &mut props,
                WP_PROPERTY,
            );
            props[NUM_NONREF_PROPERTIES..].fill(0);
            for (slot, vals) in ref_values.iter().enumerate() {
                for k in 0..4 {
                    let idx = NUM_NONREF_PROPERTIES + slot * 4 + k;
                    if idx < props.len() {
                        props[idx] = vals[k];
                    }
                }
            }
            // MA tree lookup.
            let mut node_idx: usize = 0;
            let leaf: TreeNode;
            let mut guard = 0usize;
            loop {
                guard += 1;
                if guard > tree.len() + 1 || node_idx >= tree.len() {
                    return Err(invalid("MA tree lookup out of bounds"));
                }
                let node = tree[node_idx];
                if node.property < 0 {
                    leaf = node;
                    break;
                }
                let pv = props.get(node.property as usize).copied().unwrap_or(0);
                // In the JPEG XL MA tree the left child is the
                // greater-than branch and the right child the
                // less-or-equal branch (libjxl FilterTree).
                node_idx = if pv > node.splitval {
                    node.lchild as usize
                } else {
                    node.rchild as usize
                };
            }
            let ctx = leaf.lchild;
            let v = decoder.read_symbol(br, ctx)?;
            let guess = predict_one(leaf.predictor, &nbhr, wp_pred);
            let pixel = (unpack_signed(v) as i64 * leaf.multiplier as i64)
                .wrapping_add(leaf.predictor_offset)
                .wrapping_add(guess);
            let pixel32 = pixel as i32;
            image.channels[chan].data[y * w + x] = pixel32;
            wp_state.update_errors(pixel32 as i64, x, y, w);
        }
    }
    Ok(())
}

/// One modular stream decode (group header, transforms meta-apply,
/// tree/histograms, channel data), mirroring libjxl's ModularDecode.
/// Transforms are meta-applied but not undone; the caller decides.
///
/// Returns libjxl's ANS final-state verdict for the stream just decoded
/// (`Some(true)` passes, `Some(false)` fails), or `None` when no channel
/// data was decoded (empty image or every channel beyond `max_chan_size`),
/// mirroring the places libjxl only checks streams it actually read.
pub(crate) fn modular_decode(
    br: &mut BitReader<'_>,
    image: &mut ModImage,
    header: &mut GroupHeader,
    group_id: usize,
    max_chan_size: usize,
    global_tree: Option<&[TreeNode]>,
    global_code: Option<&EntropyDecoder>,
) -> Result<Option<bool>> {
    if image.channels.is_empty() {
        return Ok(None);
    }
    *header = read_group_header(br)?;
    for t in header.transforms.iter_mut() {
        t.meta_apply(image)?;
    }
    // Channels to decode in this stream and the LZ77 distance multiplier.
    let mut distance_multiplier: usize = 0;
    let mut num_chans = 0usize;
    for (i, ch) in image.channels.iter().enumerate() {
        if i >= image.nb_meta && (ch.w > max_chan_size || ch.h > max_chan_size) {
            break;
        }
        if ch.w == 0 || ch.h == 0 {
            continue;
        }
        distance_multiplier = distance_multiplier.max(ch.w);
        num_chans += 1;
    }
    if num_chans == 0 {
        return Ok(None);
    }
    mlog(format!(
        "modular_decode group={group_id} use_global={} transforms={} channels={} meta={} dist_mult={distance_multiplier}",
        header.use_global_tree,
        header.transforms.len(),
        image.channels.len(),
        image.nb_meta
    ));
    for (i, ch) in image.channels.iter().enumerate() {
        mlog(format!(
            "  ch{i} {}x{} shift=({},{}){}",
            ch.w,
            ch.h,
            ch.hshift,
            ch.vshift,
            if i < image.nb_meta { " meta" } else { "" }
        ));
    }
    for t in &header.transforms {
        mlog(format!("  transform {t:?}"));
    }
    let (tree, mut decoder): (Vec<TreeNode>, EntropyDecoder) = if header.use_global_tree {
        let gt = global_tree.ok_or_else(|| invalid("no global tree but one was requested"))?;
        let gc = global_code.ok_or_else(|| invalid("no global histograms"))?;
        (gt.to_vec(), gc.fresh_for_stream(distance_multiplier as u32))
    } else {
        let mut max_tree_size: usize = 1024;
        for (i, ch) in image.channels.iter().enumerate() {
            if i >= image.nb_meta && (ch.w > max_chan_size || ch.h > max_chan_size) {
                break;
            }
            max_tree_size += ch.w.saturating_mul(ch.h);
        }
        max_tree_size = max_tree_size.min(1 << 20);
        let tree = decode_tree(br, max_tree_size)?;
        let num_ctx = tree.len().div_ceil(2) as u32;
        let mut dec = EntropyDecoder::init(br, num_ctx)?;
        dec.set_distance_multiplier(distance_multiplier as u32);
        (tree, dec)
    };
    mlog(format!(
        "  tree nodes={} bundle_clusters={} prefix={} lz77={}",
        tree.len(),
        decoder.bundle().num_clusters,
        decoder.bundle().use_prefix_code,
        decoder.bundle().lz77_enabled
    ));
    if std::env::var_os("JXL_M2B_DEBUG").is_some() {
        for (i, node) in tree.iter().enumerate() {
            mlog(format!(
                "  node{i} prop={} split={} l={} r={} pred={} off={} mul={}",
                node.property,
                node.splitval,
                node.lchild,
                node.rchild,
                node.predictor,
                node.predictor_offset,
                node.multiplier
            ));
        }
        mlog(format!("  wp={:?}", header.wp));
    }
    for chan in 0..image.channels.len() {
        let (w, h) = (image.channels[chan].w, image.channels[chan].h);
        if chan >= image.nb_meta && (w > max_chan_size || h > max_chan_size) {
            break;
        }
        if w == 0 || h == 0 {
            continue;
        }
        decode_channel(br, &mut decoder, &tree, &header.wp, chan, group_id, image)?;
    }
    mlog(format!(
        "  done group={group_id} ans_state={:#x} bitpos={}",
        decoder.ans_state(),
        br.bit_pos()
    ));
    Ok(Some(decoder.check_ans_final_state()))
}

// ---------------------------------------------------------------------
// Frame-level decoding
// ---------------------------------------------------------------------

/// A decoded still image: interleaved samples in display order
/// (Gray[, Alpha] or R,G,B[, Alpha...]), each sample already scaled
/// to the declared integer bit depth range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u32,
    /// True for grayscale output (one colour channel).
    pub is_gray: bool,
    /// Number of samples per pixel (colour channels plus extra).
    pub channels: usize,
    /// Interleaved samples, row-major.
    pub samples: Vec<u32>,
}

impl DecodedImage {
    /// Interleaved sample bytes for 8-bit images.
    pub fn to_bytes_8bit(&self) -> std::result::Result<Vec<u8>, JxlError> {
        if self.bit_depth != 8 {
            return Err(unsupported("8-bit byte output for non-8-bit image"));
        }
        Ok(self.samples.iter().map(|&v| v as u8).collect())
    }
}

struct FrameDims {
    dc_group_dim: usize,
    xsize_groups: usize,
    xsize_dc_groups: usize,
    num_groups: usize,
    num_dc_groups: usize,
}

// Group decoding mirrors libjxl's DecodeGroup parameter list.
#[allow(clippy::too_many_arguments)]
fn decode_group(
    br: &mut BitReader<'_>,
    rect: (usize, usize, usize, usize),
    min_shift: i32,
    max_shift: i32,
    stream_id: usize,
    full: &mut ModImage,
    group_dim: usize,
    global_tree: Option<&[TreeNode]>,
    global_code: Option<&EntropyDecoder>,
) -> Result<()> {
    let (rx, ry, rw, rh) = rect;
    let beginc = (full.nb_meta..full.channels.len())
        .find(|&c| full.channels[c].w > group_dim || full.channels[c].h > group_dim)
        .unwrap_or(full.channels.len());
    struct Slice {
        full_idx: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    }
    let mut slices: Vec<Slice> = Vec::new();
    for c in beginc..full.channels.len() {
        let ch = &full.channels[c];
        let shift = ch.hshift.min(ch.vshift);
        if shift > max_shift || shift < min_shift {
            continue;
        }
        if ch.hshift < 0 || ch.vshift < 0 {
            return Err(unsupported("group channel with negative shift"));
        }
        let x0 = rx >> ch.hshift;
        let y0 = ry >> ch.vshift;
        if x0 >= ch.w || y0 >= ch.h {
            continue;
        }
        let w = (rw >> ch.hshift).min(ch.w - x0);
        let h = (rh >> ch.vshift).min(ch.h - y0);
        if w == 0 || h == 0 {
            continue;
        }
        slices.push(Slice {
            full_idx: c,
            x0,
            y0,
            w,
            h,
        });
    }
    if slices.is_empty() {
        return Ok(());
    }
    let mut gi = ModImage {
        channels: slices
            .iter()
            .map(|s| {
                let ch = &full.channels[s.full_idx];
                Channel::new(s.w, s.h, ch.hshift, ch.vshift)
            })
            .collect(),
        nb_meta: 0,
        bitdepth: full.bitdepth,
    };
    let req_sizes: Vec<(usize, usize)> = gi.channels.iter().map(|c| (c.w, c.h)).collect();
    let mut header = GroupHeader::default();
    let _ = modular_decode(
        br,
        &mut gi,
        &mut header,
        stream_id,
        usize::MAX / 2,
        global_tree,
        global_code,
    )?;
    let wp = header.wp;
    let transforms = header.transforms;
    undo_transforms(&mut gi, &transforms, &wp)?;
    if gi.channels.len() != req_sizes.len()
        || gi
            .channels
            .iter()
            .zip(req_sizes.iter())
            .any(|(c, &(w, h))| c.w != w || c.h != h)
    {
        return Err(invalid("group decode did not restore channel sizes"));
    }
    for (s, gc) in slices.iter().zip(gi.channels.iter()) {
        let fc = &mut full.channels[s.full_idx];
        let fw = fc.w;
        for row in 0..s.h {
            let src = &gc.data[row * s.w..(row + 1) * s.w];
            let dst_start = (s.y0 + row) * fw + s.x0;
            fc.data[dst_start..dst_start + s.w].copy_from_slice(src);
        }
    }
    Ok(())
}

fn pass_bracket(pass: u32, num_passes: u32, downsampling: &[(u32, u32)]) -> (i32, i32) {
    let mut max_shift: i32 = 2;
    let mut min_shift: i32 = 3;
    let mut i = 0u32;
    loop {
        for &(ds, last) in downsampling {
            if i == last {
                if ds == 8 {
                    min_shift = 3;
                }
                if ds == 4 {
                    min_shift = 2;
                }
                if ds == 2 {
                    min_shift = 1;
                }
                if ds == 1 {
                    min_shift = 0;
                }
            }
        }
        if i == num_passes - 1 {
            min_shift = 0;
        }
        if i == pass {
            return (min_shift, max_shift);
        }
        max_shift = min_shift - 1;
        i += 1;
    }
}

/// Decode a complete JPEG XL still image (bare codestream or ISOBMFF
/// container) to interleaved integer samples.
///
/// Currently supported: a single regular modular frame, no patches /
/// splines / noise / LF frame, upsampling 1, non-XYB non-YCbCr colour,
/// integer bit depth up to 16, alpha extra channels only. Everything
/// else is rejected with `JxlError::Unsupported`.
pub fn decode_input(input: &[u8]) -> Result<DecodedImage> {
    let parsed = crate::parse_input(input)?;
    let codestream: Vec<u8> = if parsed.kind == crate::InputKind::BareCodestream {
        input.to_vec()
    } else {
        collect_codestream(input)?.codestream
    };
    if parsed.frames.len() != 1 {
        return Err(unsupported("multi-frame JPEG XL input"));
    }
    let meta = &parsed.metadata;
    let frame = &parsed.frames[0];
    let prefix = &frame.prefix;
    if prefix.encoding != FrameEncoding::Modular {
        return Err(unsupported("VarDCT JPEG XL frame"));
    }
    if prefix.frame_type != FrameType::Regular {
        return Err(unsupported("non-regular JPEG XL frame"));
    }
    if prefix.flags & (1 | 2 | 16 | 32) != 0 {
        return Err(unsupported(
            "JPEG XL frame with noise, patches, splines or LF frame",
        ));
    }
    if prefix.upsampling != 1 {
        return Err(unsupported("upsampled modular frame"));
    }
    if prefix.do_y_cb_cr {
        return Err(unsupported("YCbCr modular frame"));
    }
    if meta.xyb_encoded {
        return Err(unsupported("XYB-encoded modular frame"));
    }
    if meta.bit_depth == 0 || meta.bit_depth > 16 {
        return Err(unsupported("modular frame with unsupported bit depth"));
    }
    if meta.alpha_associated {
        return Err(unsupported("modular frame with associated alpha"));
    }
    for ec in &meta.extra_channels {
        if ec.channel_type != ExtraChannelType::Alpha {
            return Err(unsupported("modular frame with non-alpha extra channel"));
        }
    }
    let is_gray = matches!(meta.color_space, ColorSpace::Gray);
    if !is_gray && !matches!(meta.color_space, ColorSpace::Rgb) {
        return Err(unsupported("modular frame with unsupported colour space"));
    }
    let nb_extra = meta.num_extra_channels() as usize;
    // Extra channel upsampling factors (choice << dim_shift) must be 1.
    for (i, ec) in meta.extra_channels.iter().enumerate() {
        let choice = if prefix.all_default {
            1
        } else {
            prefix.extra_channel_upsampling.get(i).copied().unwrap_or(1)
        };
        let ups = (choice as usize) << ec.dim_shift;
        if ups != 1 {
            return Err(unsupported("modular frame with extra channel upsampling"));
        }
    }

    let w = prefix.effective_width as usize;
    let h = prefix.effective_height as usize;
    if w == 0 || h == 0 {
        return Err(invalid("zero-size modular frame"));
    }
    if prefix.crop.is_some_and(|crop| {
        !crop.full_frame || w != meta.coded_width as usize || h != meta.coded_height as usize
    }) {
        return Err(unsupported("cropped modular frame"));
    }
    let group_dim = 128usize << prefix.group_size_shift;
    let xsize_blocks = div_ceil(w, 8);
    let ysize_blocks = div_ceil(h, 8);
    let dims = FrameDims {
        dc_group_dim: group_dim * 8,
        xsize_groups: div_ceil(w, group_dim),
        xsize_dc_groups: div_ceil(xsize_blocks, group_dim),
        num_groups: div_ceil(w, group_dim) * div_ceil(h, group_dim),
        num_dc_groups: div_ceil(xsize_blocks, group_dim) * div_ceil(ysize_blocks, group_dim),
    };
    let num_passes = prefix.num_passes as usize;
    let single_section = dims.num_groups == 1 && num_passes == 1;
    let expected_toc = if single_section {
        1
    } else {
        2 + dims.num_dc_groups + dims.num_groups * num_passes
    };
    if frame.toc.entries.len() != expected_toc {
        return Err(invalid("TOC entry count does not match frame dimensions"));
    }
    // Section byte ranges in logical order.
    let body_start_bit = parsed
        .bits_consumed
        .checked_sub(frame.toc.body_length)
        .ok_or(JxlError::Truncated)?;
    if body_start_bit % 8 != 0 {
        return Err(invalid("frame body is not byte aligned"));
    }
    let body_start = (body_start_bit / 8) as usize;
    let n = frame.toc.entries.len();
    let mut logical_of_file = (0..n as u32).collect::<Vec<u32>>();
    if frame.toc.permuted {
        // Lehmer decode of the stored codes (zero-filled past `end`).
        let mut available: Vec<u32> = (0..n as u32).collect();
        let mut perm = vec![0u32; n];
        for i in 0..n {
            let code = frame.toc.permutation.get(i).copied().unwrap_or(0) as usize;
            if code >= available.len() {
                return Err(invalid("invalid TOC permutation"));
            }
            perm[i] = available.remove(code);
        }
        for (i, &p) in perm.iter().enumerate() {
            logical_of_file[p as usize] = i as u32;
        }
    }
    let mut sections: Vec<Option<(usize, usize)>> = vec![None; n];
    {
        let mut pos = body_start;
        for (file_idx, &size) in frame.toc.entries.iter().enumerate() {
            let logical = logical_of_file[file_idx] as usize;
            sections[logical] = Some((pos, size as usize));
            pos += size as usize;
        }
    }
    fn section_slice<'x>(
        sections: &[Option<(usize, usize)>],
        logical: usize,
        codestream: &'x [u8],
    ) -> Result<&'x [u8]> {
        let (start, len) = sections[logical].ok_or(JxlError::Truncated)?;
        codestream
            .get(start..start + len)
            .ok_or(JxlError::Truncated)
    }

    let nb_chans = if is_gray { 1 } else { 3 };
    let make_full_image = || {
        let mut channels = Vec::new();
        for _ in 0..nb_chans {
            channels.push(Channel::new(w, h, 0, 0));
        }
        for _ in 0..nb_extra {
            channels.push(Channel::new(w, h, 0, 0));
        }
        ModImage {
            channels,
            nb_meta: 0,
            bitdepth: meta.bit_depth,
        }
    };

    let decode_dc_global =
        |br: &mut BitReader<'_>,
         full: &mut ModImage|
         -> Result<(Option<Vec<TreeNode>>, Option<EntropyDecoder>, GroupHeader)> {
            // DC quantisation prologue (unused by modular decoding).
            if br.get_bits1()? == 0 {
                for _ in 0..3 {
                    let _ = br.get_bits(16)?;
                }
            }
            let has_tree = br.get_bits1()? != 0;
            let (gtree, gcode): (Option<Vec<TreeNode>>, Option<EntropyDecoder>) = if has_tree {
                let limit = (1usize << 22).min(1024 + w * h * (nb_chans + nb_extra) / 16);
                let tree = decode_tree(br, limit)?;
                let num_ctx = tree.len().div_ceil(2) as u32;
                let code = EntropyDecoder::init(br, num_ctx)?;
                (Some(tree), Some(code))
            } else {
                (None, None)
            };
            mlog(format!(
                "dc_global has_tree={has_tree} tree={:?} clusters={:?}",
                gtree.as_ref().map(|t| t.len()),
                gcode.as_ref().map(|c| c.bundle().num_clusters)
            ));
            let mut header = GroupHeader::default();
            let _ = modular_decode(
                br,
                full,
                &mut header,
                0,
                group_dim,
                gtree.as_deref(),
                gcode.as_ref(),
            )?;
            Ok((gtree, gcode, header))
        };

    let mut full_image = make_full_image();
    let (global_tree, global_code, global_header);
    if single_section {
        let slice = section_slice(&sections, 0, &codestream)?;
        let mut br = BitReader::new(slice);
        let res = decode_dc_global(&mut br, &mut full_image)?;
        global_tree = res.0;
        global_code = res.1;
        global_header = res.2;
        // DC group 0 and AC pass 0: no-ops when everything fit in the
        // global stream (the usual single-group case).
        decode_group(
            &mut br,
            (0, 0, dims.dc_group_dim, dims.dc_group_dim),
            3,
            1000,
            1 + dims.num_dc_groups,
            &mut full_image,
            group_dim,
            global_tree.as_deref(),
            global_code.as_ref(),
        )?;
        let (min_s, max_s) = pass_bracket(0, num_passes as u32, &prefix.pass_downsampling);
        decode_group(
            &mut br,
            (0, 0, group_dim, group_dim),
            min_s,
            max_s,
            1 + 3 * dims.num_dc_groups + 17,
            &mut full_image,
            group_dim,
            global_tree.as_deref(),
            global_code.as_ref(),
        )?;
    } else {
        {
            let slice = section_slice(&sections, 0, &codestream)?;
            let mut br = BitReader::new(slice);
            let res = decode_dc_global(&mut br, &mut full_image)?;
            global_tree = res.0;
            global_code = res.1;
            global_header = res.2;
        }
        for dc_id in 0..dims.num_dc_groups {
            let logical = 1 + dc_id;
            let slice = section_slice(&sections, logical, &codestream)?;
            let gx = dc_id % dims.xsize_dc_groups.max(1);
            let gy = dc_id / dims.xsize_dc_groups.max(1);
            let mut br = BitReader::new(slice);
            decode_group(
                &mut br,
                (
                    gx * dims.dc_group_dim,
                    gy * dims.dc_group_dim,
                    dims.dc_group_dim,
                    dims.dc_group_dim,
                ),
                3,
                1000,
                1 + dims.num_dc_groups + dc_id,
                &mut full_image,
                group_dim,
                global_tree.as_deref(),
                global_code.as_ref(),
            )?;
        }
        // AC global section: a no-op for modular frames.
        for pass in 0..num_passes {
            let (min_s, max_s) =
                pass_bracket(pass as u32, num_passes as u32, &prefix.pass_downsampling);
            for g in 0..dims.num_groups {
                let logical = 2 + dims.num_dc_groups + pass * dims.num_groups + g;
                let slice = section_slice(&sections, logical, &codestream)?;
                let gx = g % dims.xsize_groups.max(1);
                let gy = g / dims.xsize_groups.max(1);
                let mut br = BitReader::new(slice);
                let stream_id = 1 + 3 * dims.num_dc_groups + 17 + dims.num_groups * pass + g;
                decode_group(
                    &mut br,
                    (gx * group_dim, gy * group_dim, group_dim, group_dim),
                    min_s,
                    max_s,
                    stream_id,
                    &mut full_image,
                    group_dim,
                    global_tree.as_deref(),
                    global_code.as_ref(),
                )?;
            }
        }
    }

    let wp = global_header.wp;
    let transforms = global_header.transforms;
    undo_transforms(&mut full_image, &transforms, &wp)?;
    let expected_channels = nb_chans + nb_extra;
    if full_image.channels.len() != expected_channels {
        return Err(invalid("modular decode did not restore the channel count"));
    }
    for ch in full_image.channels.iter() {
        if ch.w != w || ch.h != h {
            return Err(invalid("modular decode did not restore channel sizes"));
        }
    }
    let max_val: u32 = if meta.bit_depth >= 32 {
        u32::MAX
    } else {
        (1u32 << meta.bit_depth) - 1
    };
    let mut samples: Vec<u32> = Vec::with_capacity(w * h * expected_channels);
    for y in 0..h {
        for x in 0..w {
            for ch in &full_image.channels {
                let v = ch.at(x, y);
                samples.push((v.clamp(0, max_val as i32)) as u32);
            }
        }
    }
    Ok(DecodedImage {
        width: w as u32,
        height: h as u32,
        bit_depth: meta.bit_depth,
        is_gray,
        channels: expected_channels,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_signed_roundtrip_values() {
        for (v, want) in [
            (0u32, 0),
            (1, -1),
            (2, 1),
            (3, -2),
            (4, 2),
            (5, -3),
            (255, -128),
            (254, 127),
        ] {
            assert_eq!(unpack_signed(v), want, "{v}");
        }
    }

    #[test]
    fn clamped_gradient_edges() {
        assert_eq!(clamped_gradient(10, 20, 15), 15);
        assert_eq!(clamped_gradient(10, 20, 0), 20);
        assert_eq!(clamped_gradient(10, 20, 100), 10);
        assert_eq!(clamped_gradient(-5, 5, 0), 0);
    }

    #[test]
    fn pass_bracket_single_and_multi() {
        assert_eq!(pass_bracket(0, 1, &[]), (0, 2));
        // Two passes, downsample 2 at last_pass 0: pass0 keeps shift>=1
        // channels within max 2, pass1 takes the rest.
        assert_eq!(pass_bracket(0, 2, &[(2, 0)]), (1, 2));
        assert_eq!(pass_bracket(1, 2, &[(2, 0)]), (0, 0));
    }

    /// Parse a djxl PPM/PGM/PAM reference payload (simple generated
    /// headers only).
    fn ref_payload(path: &std::path::Path) -> Option<Vec<u8>> {
        let data = std::fs::read(path).ok()?;
        if data.starts_with(b"P7") {
            let pos = data.windows(7).position(|w| w == b"ENDHDR\n")?;
            return Some(data[pos + 7..].to_vec());
        }
        // P6/P5: three newline-terminated header lines.
        let mut rest = &data[..];
        for _ in 0..3 {
            let nl = rest.iter().position(|&b| b == b'\n')?;
            rest = &rest[nl + 1..];
        }
        Some(rest.to_vec())
    }

    #[test]
    fn external_modular_samples_match_djxl() {
        let Ok(dir) = std::env::var("JXL_M0_SAMPLES_DIR") else {
            eprintln!("JXL_M0_SAMPLES_DIR unset; skipping external modular check");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let refdir = dir.join("../ref");
        // name -> djxl reference payload file (when present)
        let cases: &[(&str, Option<&str>)] = &[
            (
                "gray-lossless-modular.jxl",
                Some("gray-lossless-modular.pgm"),
            ),
            ("rgb-lossless-modular.jxl", Some("rgb-lossless-modular.ppm")),
            (
                "rgb-lossless-modular-container.jxl",
                Some("rgb-lossless-modular-container.ppm"),
            ),
            (
                "rgb-lossless-modular-jxlp-synthetic.jxl",
                Some("rgb-lossless-modular-jxlp-synthetic.ppm"),
            ),
            (
                "rgb-lossless-modular-largesize-synthetic.jxl",
                Some("rgb-lossless-modular-largesize-synthetic.ppm"),
            ),
            (
                "rgb16-lossless-modular.jxl",
                Some("rgb16-lossless-modular.ppm"),
            ),
            (
                "rgba-lossless-modular.jxl",
                Some("rgba-lossless-modular.pam"),
            ),
            ("rgb-icc-srgb.jxl", Some("rgb-lossless-modular.ppm")),
            ("rgb512-modular.jxl", Some("rgb512-modular.ppm")),
            (
                "rgb512-modular-grouporder.jxl",
                Some("rgb512-modular-grouporder.ppm"),
            ),
        ];
        for (name, reffile) in cases {
            let Some(reffile) = reffile else { continue };
            let refpath = refdir.join(reffile);
            let Some(want) = ref_payload(&refpath) else {
                eprintln!("{name}: djxl reference {reffile} unavailable, skipping");
                continue;
            };
            let data = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let img = crate::modular::decode_input(&data)
                .unwrap_or_else(|e| panic!("decode {name}: {e}"));
            let got = img
                .to_bytes_8bit()
                .unwrap_or_else(|e| panic!("bytes {name}: {e}"));
            assert_eq!(got.len(), want.len(), "{name} payload length");
            if got != want {
                let idx = got
                    .iter()
                    .zip(want.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(usize::MAX);
                panic!(
                    "{name} pixels must match djxl bit-exactly; first diff at byte {idx} \
                     (pixel {}, channel {}): got {} want {}",
                    idx / img.channels.max(1),
                    idx % img.channels.max(1),
                    got[idx],
                    want[idx]
                );
            }
        }
        // VarDCT samples must stay clean-unsupported.
        for name in [
            "rgb-lossy-vardct.jxl",
            "gray-lossy-vardct.jxl",
            "rgba-lossy-vardct.jxl",
            "rgb512-vardct.jxl",
        ] {
            let data = std::fs::read(dir.join(name)).unwrap();
            let res = crate::modular::decode_input(&data);
            assert!(
                matches!(res, Err(JxlError::Unsupported(_))),
                "{name} must be clean-unsupported, got {res:?}"
            );
        }
    }
}
