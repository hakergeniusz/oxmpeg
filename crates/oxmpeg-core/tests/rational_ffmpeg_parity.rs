//! FFmpeg parity tests for [`oxmpeg_core::rational`].
//!
//! `proptest` is not a dependency of this workspace, so the inputs come from a
//! fixed-seed xorshift generator: deterministic and reproducible, while still
//! spanning the full 64-bit range, every rounding mode, and the extreme
//! values FFmpeg's arithmetic guards against.
//!
//! Ground truth is a direct transcription of FFmpeg's C code
//! (`libavutil/mathematics.c`) with the original expressions quoted, plus a
//! table of values measured from a real libavutil build at the bottom of this
//! file.

use oxmpeg_core::rational::{
    Rational, Rounding, compare_ts, rescale_q, rescale_q_rnd, rescale_rnd,
};
use std::cmp::Ordering;

const RND_MODES: [Rounding; 5] = [
    Rounding::Zero,
    Rounding::Inf,
    Rounding::Down,
    Rounding::Up,
    Rounding::NearInf,
];

/// xorshift64 generator (Marsaglia); any nonzero seed is valid.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        assert_ne!(seed, 0);
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    /// Uniform value in `lo..=hi`, without overflow on the full i64 range.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(lo <= hi);
        let span = (hi as i128 - lo as i128 + 1) as u128;
        (lo as i128 + (self.next_u64() as u128 % span) as i128) as i64
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next_u64() % items.len() as u64) as usize]
    }

    /// Uniform positive `i32`.
    fn pos_i32(&mut self) -> i32 {
        self.range(1, i32::MAX as i64) as i32
    }
}

/// FFmpeg `av_rescale_rnd`, transcribed from `libavutil/mathematics.c`.
fn c_rescale_rnd(a: i64, b: i64, c: i64, rnd: Rounding, pass_minmax: bool) -> i64 {
    // if (c <= 0 || b < 0 || !(...)) return INT64_MIN;
    if c <= 0 || b < 0 {
        return i64::MIN;
    }
    // if (rnd & AV_ROUND_PASS_MINMAX) { if (a == INT64_MIN || a == INT64_MAX) return a; }
    if pass_minmax && (a == i64::MIN || a == i64::MAX) {
        return a;
    }
    // if (a < 0)
    //     return -(uint64_t)av_rescale_rnd(-FFMAX(a, -INT64_MAX), b, c,
    //                                     rnd ^ ((rnd >> 1) & 1));
    if a < 0 {
        let neg_rnd = match rnd {
            Rounding::Down => Rounding::Up,
            Rounding::Up => Rounding::Down,
            other => other,
        };
        let abs_a = if a == i64::MIN { i64::MAX } else { -a };
        return c_rescale_rnd(abs_a, b, c, neg_rnd, false).wrapping_neg();
    }

    // if (rnd == AV_ROUND_NEAR_INF) r = c / 2; else if (rnd & 1) r = c - 1;
    let r: i64 = match rnd {
        Rounding::NearInf => c / 2,
        Rounding::Inf | Rounding::Up => c - 1,
        Rounding::Zero | Rounding::Down => 0,
    };

    // if (b <= INT_MAX && c <= INT_MAX) { if (a <= INT_MAX) return (a * b + r) / c; ... }
    if b <= i32::MAX as i64 && c <= i32::MAX as i64 {
        if a <= i32::MAX as i64 {
            return (a * b + r) / c;
        }
        let ad = a / c;
        let a2 = (a % c * b + r) / c;
        if ad >= i32::MAX as i64 && b != 0 && ad > (i64::MAX - a2) / b {
            return i64::MIN;
        }
        return ad * b + a2;
    }

    // 64x64 -> 128 bit product from 32-bit halves, then restoring division.
    // uint64_t a0 = a & 0xFFFFFFFF; uint64_t a1 = a >> 32; ... (same for b)
    let mut a0 = a as u64 & 0xFFFF_FFFF;
    let a1_hi = a as u64 >> 32;
    let b0 = b as u64 & 0xFFFF_FFFF;
    let b1 = b as u64 >> 32;
    // uint64_t t1 = a0 * b1 + a1 * b0; uint64_t t1a = t1 << 32;
    let mut t1 = a0.wrapping_mul(b1).wrapping_add(a1_hi.wrapping_mul(b0));
    let t1a = t1 << 32;
    // a0 = a0 * b0 + t1a; a1 = a1 * b1 + (t1 >> 32) + (a0 < t1a);
    a0 = a0.wrapping_mul(b0).wrapping_add(t1a);
    let mut a1 = a1_hi
        .wrapping_mul(b1)
        .wrapping_add(t1 >> 32)
        .wrapping_add(u64::from(a0 < t1a));
    // a0 += r; a1 += a0 < r;
    a0 = a0.wrapping_add(r as u64);
    a1 = a1.wrapping_add(u64::from(a0 < r as u64));

    let c = c as u64;
    for i in (0..64).rev() {
        // a1 += a1 + ((a0 >> i) & 1); t1 += t1;
        a1 = a1.wrapping_add(a1).wrapping_add((a0 >> i) & 1);
        t1 = t1.wrapping_add(t1);
        // if (c <= a1) { a1 -= c; t1++; }
        if c <= a1 {
            a1 -= c;
            t1 = t1.wrapping_add(1);
        }
    }
    // if (t1 > INT64_MAX) return INT64_MIN; return t1;
    if t1 > i64::MAX as u64 {
        return i64::MIN;
    }
    t1 as i64
}

/// FFmpeg `av_rescale_q`, from `libavutil/mathematics.c`:
/// `b = bq.num * (int64_t)cq.den; c = cq.num * (int64_t)bq.den;`
/// then `av_rescale_rnd(a, b, c, rnd)`.
fn c_rescale_q_rnd(a: i64, bq: Rational, cq: Rational, rnd: Rounding) -> i64 {
    let b = bq.num as i64 * cq.den as i64;
    let c = cq.num as i64 * bq.den as i64;
    c_rescale_rnd(a, b, c, rnd, false)
}

/// FFmpeg `av_compare_ts`, transcribed from `libavutil/mathematics.c`.
fn c_compare_ts(ts_a: i64, tb_a: Rational, ts_b: i64, tb_b: Rational) -> Ordering {
    let a = tb_a.num as i64 * tb_b.den as i64;
    let b = tb_b.num as i64 * tb_a.den as i64;
    // FFABS64U(a) = ((a) <= 0 ? -(uint64_t)(a) : (uint64_t)(a))
    fn abs64u(v: i64) -> u64 {
        if v <= 0 {
            v.wrapping_neg() as u64
        } else {
            v as u64
        }
    }
    if (abs64u(ts_a) | a as u64 | abs64u(ts_b) | b as u64) <= i32::MAX as u64 {
        return (ts_a * a).cmp(&(ts_b * b));
    }
    if c_rescale_rnd(ts_a, a, b, Rounding::Down, false) < ts_b {
        return Ordering::Less;
    }
    if c_rescale_rnd(ts_b, b, a, Rounding::Down, false) < ts_a {
        return Ordering::Greater;
    }
    Ordering::Equal
}

/// A spread of rescale triples: ordinary values, the full 64-bit range, and
/// products whose quotient overflows 64 bits (the 128-bit path).
fn rescale_cases(rng: &mut Rng) -> Vec<(i64, i64, i64)> {
    let mut cases = vec![
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),
        (i64::MIN, 1, 2),
        (i64::MAX, 1, 2),
        (i64::MIN, i64::MAX, i64::MAX),
        (i64::MAX, i64::MAX, 1),
        (i64::MAX, i64::MAX, i32::MAX as i64 + 1),
        (1 << 62, 1 << 62, 1 << 31),
        (1, i32::MAX as i64 + 1, i32::MAX as i64 + 1),
        (i64::MAX, i64::MIN, 3),
        (i64::MIN, i64::MIN, i64::MIN),
    ];
    for _ in 0..2000 {
        let a = rng.next_i64();
        let b = match rng.next_u64() % 4 {
            0 => rng.range(0, i32::MAX as i64),
            1 => rng.range(0, i64::MAX),
            2 => rng.pick(&[0, 1, -1, 3, i32::MAX as i64, 1 << 31, i64::MAX, i64::MIN]),
            _ => rng.next_i64(),
        };
        let c = match rng.next_u64() % 4 {
            0 => rng.range(1, i32::MAX as i64),
            1 => rng.range(1, i64::MAX),
            2 => rng.pick(&[1, 2, 3, 7, i32::MAX as i64, 1 << 31, i64::MAX]),
            _ => rng.next_i64(),
        };
        cases.push((a, b, c));
    }
    // Force the 128-bit path with a quotient far beyond 64 bits.
    for _ in 0..500 {
        let a = rng.range(1 << 40, i64::MAX);
        let b = rng.range(1 << 40, i64::MAX);
        let c = rng.range(i32::MAX as i64 + 1, 1 << 35);
        cases.push((a, b, c));
    }
    cases
}

#[test]
fn rescale_rnd_matches_ffmpeg() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
    for (a, b, c) in rescale_cases(&mut rng) {
        for rnd in RND_MODES {
            for pass_minmax in [false, true] {
                assert_eq!(
                    rescale_rnd(a, b, c, rnd, pass_minmax),
                    c_rescale_rnd(a, b, c, rnd, pass_minmax),
                    "rescale_rnd({a}, {b}, {c}, {rnd:?}, {pass_minmax})"
                );
            }
        }
    }
}

#[test]
fn rescale_rnd_exact_when_quotient_fits() {
    // Whenever the exact quotient fits in i64, FFmpeg's arithmetic is exact:
    // the 128-bit loop is a plain restoring division and the INT_MAX path has
    // no overflow. Independent of the C transcription above, this checks the
    // mathematical value `round(a*b/c)` in i128.
    let mut rng = Rng::new(0x5EED_1234_ABCD_0002);
    for (a, b, c) in rescale_cases(&mut rng) {
        if c <= 0 || b < 0 {
            continue;
        }
        for rnd in RND_MODES {
            let neg_rnd = match rnd {
                Rounding::Down => Rounding::Up,
                Rounding::Up => Rounding::Down,
                other => other,
            };
            // The C recursion negates the result, so for a < 0 the inner call
            // runs with the flipped rounding mode.
            let eff_rnd = if a < 0 { neg_rnd } else { rnd };
            let r: i128 = match eff_rnd {
                Rounding::NearInf => c as i128 / 2,
                Rounding::Inf | Rounding::Up => c as i128 - 1,
                Rounding::Zero | Rounding::Down => 0,
            };
            let (abs_a, sign) = if a == i64::MIN {
                (i64::MAX as i128, -1)
            } else {
                (a.unsigned_abs() as i128, if a < 0 { -1 } else { 1 })
            };
            let exact = (abs_a * b as i128 + r) / c as i128;
            if exact <= i64::MAX as i128 {
                let expected = if sign < 0 {
                    (exact as i64).wrapping_neg()
                } else {
                    exact as i64
                };
                assert_eq!(
                    rescale_rnd(a, b, c, rnd, false),
                    expected,
                    "exact rescale_rnd({a}, {b}, {c}, {rnd:?})"
                );
            }
        }
    }
}

#[test]
fn rescale_rnd_overflow_saturates() {
    // FFmpeg's guard: when the true quotient does not fit in i64, av_rescale_rnd
    // returns INT64_MIN (the "impossible" sentinel) for the cases below.
    assert_eq!(
        rescale_rnd(i64::MAX, i64::MAX, 1, Rounding::Zero, false),
        i64::MIN
    );
    assert_eq!(
        rescale_rnd(i64::MAX, i64::MAX, 1, Rounding::NearInf, false),
        i64::MIN
    );
    assert_eq!(
        rescale_rnd(i64::MAX, i64::MAX, i32::MAX as i64 + 1, Rounding::Up, false),
        i64::MIN
    );
    // ...but the sentinel is returned unchanged, not re-negated, for negative a:
    // -(uint64_t)INT64_MIN == INT64_MIN.
    assert_eq!(
        rescale_rnd(i64::MIN, i64::MAX, 1, Rounding::NearInf, false),
        i64::MIN
    );
}

#[test]
fn rescale_rnd_guards() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0003);
    for _ in 0..1000 {
        let a = rng.next_i64();
        let b = rng.range(0, i64::MAX);
        for rnd in RND_MODES {
            // c <= 0 returns INT64_MIN, even when PASS_MINMAX would pass a through.
            assert_eq!(rescale_rnd(a, b, 0, rnd, false), i64::MIN);
            assert_eq!(
                rescale_rnd(a, b, -rng.range(1, i64::MAX), rnd, false),
                i64::MIN
            );
            assert_eq!(rescale_rnd(a, b, 0, rnd, true), i64::MIN);
            // b < 0 returns INT64_MIN.
            assert_eq!(
                rescale_rnd(a, -rng.range(1, i64::MAX), 3, rnd, false),
                i64::MIN
            );
        }
        // PASS_MINMAX passes INT64_MIN/INT64_MAX through untouched.
        assert_eq!(
            rescale_rnd(i64::MIN, b, 3, Rounding::NearInf, true),
            i64::MIN
        );
        assert_eq!(
            rescale_rnd(i64::MAX, b, 3, Rounding::NearInf, true),
            i64::MAX
        );
    }
}

#[test]
fn rescale_q_matches_ffmpeg() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0004);
    let tbs = [
        Rational::new(1, 1000),
        Rational::new(1, 48000),
        Rational::new(1, 90000),
        Rational::new(1001, 30000),
        Rational::new(1, 1),
        Rational::new(0, 1),
        Rational::new(1, 0),
        Rational::new(-1, 2),
        Rational::new(2, -3),
        Rational::new(i32::MIN, 1),
        Rational::new(1, i32::MAX),
    ];
    for _ in 0..4000 {
        let a = rng.next_i64();
        let bq = rng.pick(&tbs);
        let cq = rng.pick(&tbs);
        for rnd in RND_MODES {
            assert_eq!(
                rescale_q_rnd(a, bq, cq, rnd, false),
                c_rescale_q_rnd(a, bq, cq, rnd),
                "rescale_q_rnd({a}, {bq:?}, {cq:?}, {rnd:?})"
            );
        }
        assert_eq!(
            rescale_q(a, bq, cq),
            c_rescale_q_rnd(a, bq, cq, Rounding::NearInf)
        );
    }
}

#[test]
fn rescale_q_identity() {
    // Rescaling from a time base to itself is exact.
    let mut rng = Rng::new(0x5EED_1234_ABCD_0005);
    for _ in 0..1000 {
        let a = rng.next_i64();
        let tb = Rational::new(rng.pos_i32(), rng.pos_i32());
        assert_eq!(rescale_q(a, tb, tb), a, "rescale_q({a}, {tb:?}, {tb:?})");
    }
}

#[test]
fn compare_ts_matches_ffmpeg() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0006);
    let tbs = [
        Rational::new(1, 1000),
        Rational::new(1, 48000),
        Rational::new(1, 90000),
        Rational::new(1001, 30000),
        Rational::new(1, 1),
        Rational::new(0, 1),
        Rational::new(1, 0),
        Rational::new(0, 0),
        Rational::new(-1, 2),
        Rational::new(2, -3),
        Rational::new(i32::MAX, i32::MAX),
        Rational::new(i32::MIN, 1),
        Rational::new(1, i32::MIN),
    ];
    for _ in 0..8000 {
        let ts_a = match rng.next_u64() % 3 {
            0 => rng.range(-1000, 1000),
            1 => rng.next_i64(),
            _ => rng.pick(&[i64::MIN, i64::MAX, 0, 1, -1, i32::MAX as i64]),
        };
        let ts_b = match rng.next_u64() % 3 {
            0 => rng.range(-1000, 1000),
            1 => rng.next_i64(),
            _ => rng.pick(&[i64::MIN, i64::MAX, 0, 1, -1, i32::MAX as i64]),
        };
        let tb_a = rng.pick(&tbs);
        let tb_b = rng.pick(&tbs);
        assert_eq!(
            compare_ts(ts_a, tb_a, ts_b, tb_b),
            c_compare_ts(ts_a, tb_a, ts_b, tb_b),
            "compare_ts({ts_a}, {tb_a:?}, {ts_b}, {tb_b:?})"
        );
    }
}

#[test]
fn compare_ts_same_time_base_orders_timestamps() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0007);
    for _ in 0..1000 {
        let ta = rng.next_i64();
        let tb = rng.next_i64();
        let tb_q = Rational::new(rng.pos_i32(), rng.pos_i32());
        assert_eq!(compare_ts(ta, tb_q, tb, tb_q), ta.cmp(&tb));
    }
}

/// Values measured from a real libavutil build
/// (`/var/cache/zstd5/ffmpeg-src-w61`, FFmpeg 8.x) with a small C harness.
/// They pin the transcription above to the actual C implementation.
#[test]
fn measured_ffmpeg_reference() {
    use Rounding::*;
    // (a, b, c, rnd, pass_minmax, expected)
    let rescale_cases: &[(i64, i64, i64, Rounding, bool, i64)] = &[
        (3, 1, 2, NearInf, false, 2),
        (-3, 1, 2, NearInf, false, -2),
        (3, 1, 2, Down, false, 1),
        (-3, 1, 2, Down, false, -2),
        (3, 1, 2, Up, false, 2),
        (-3, 1, 2, Up, false, -1),
        (3, 1, 2, Zero, false, 1),
        (-3, 1, 2, Zero, false, -1),
        (7, 3, 5, NearInf, false, 4),
        (-7, 3, 5, NearInf, false, -4),
        (i64::MAX, i64::MAX, 1, Zero, false, i64::MIN),
        (i64::MIN, 1, 2, NearInf, false, i64::MIN / 2),
        (i64::MIN, 1, 2, NearInf, true, i64::MIN),
        (i64::MAX, 1, 2, NearInf, true, i64::MAX),
        (100, 0, 7, NearInf, false, 0),
        (100, 5, 0, NearInf, false, i64::MIN),
        (100, -5, 7, NearInf, false, i64::MIN),
        (
            1_234_567_890_123,
            987_654_321,
            12_345,
            NearInf,
            false,
            98_770_863_608_573_039,
        ),
        (i64::MAX, 3, 7, Down, false, 3_952_873_730_080_618_203),
        (1 << 62, 1 << 62, 1 << 31, Zero, false, i64::MIN),
        (1, 1 << 31, 1 << 31, NearInf, false, 1),
        (
            i64::MAX,
            1 << 31,
            (1 << 31) + 1,
            NearInf,
            false,
            9_223_372_032_559_808_513,
        ),
        (i64::MIN, i64::MAX, 3, Inf, false, i64::MIN),
    ];
    for &(a, b, c, rnd, pass_minmax, expected) in rescale_cases {
        assert_eq!(
            rescale_rnd(a, b, c, rnd, pass_minmax),
            expected,
            "rescale_rnd({a}, {b}, {c}, {rnd:?}, {pass_minmax})"
        );
        assert_eq!(c_rescale_rnd(a, b, c, rnd, pass_minmax), expected);
    }

    // (a, bq, cq, expected)
    let q_cases: &[(i64, Rational, Rational, i64)] = &[
        (
            48_000,
            Rational::new(1, 48_000),
            Rational::new(1, 1000),
            1000,
        ),
        (
            1000,
            Rational::new(1, 1000),
            Rational::new(1, 48_000),
            48_000,
        ),
        (
            -1000,
            Rational::new(1, 1000),
            Rational::new(1, 48_000),
            -48_000,
        ),
        (i64::MAX, Rational::new(1, 1), Rational::new(1, 2), i64::MIN),
        (100, Rational::new(1, 0), Rational::new(1, 2), i64::MIN),
        (100, Rational::new(1, 2), Rational::new(0, 1), i64::MIN),
        (100, Rational::new(-1, 2), Rational::new(1, 3), i64::MIN),
    ];
    for &(a, bq, cq, expected) in q_cases {
        assert_eq!(
            rescale_q(a, bq, cq),
            expected,
            "rescale_q({a}, {bq:?}, {cq:?})"
        );
        assert_eq!(c_rescale_q_rnd(a, bq, cq, NearInf), expected);
    }

    // (ts_a, tb_a, ts_b, tb_b, expected)
    let ts_cases: &[(i64, Rational, i64, Rational, Ordering)] = &[
        (
            1000,
            Rational::new(1, 1000),
            1,
            Rational::new(1, 48_000),
            Ordering::Greater,
        ),
        (
            0,
            Rational::new(1, 1000),
            10,
            Rational::new(1, 48_000),
            Ordering::Less,
        ),
        (
            i64::MAX,
            Rational::new(1, 1),
            0,
            Rational::new(1, 2),
            Ordering::Less,
        ),
        (
            100,
            Rational::new(1, 90_000),
            100,
            Rational::new(1, 90_000),
            Ordering::Equal,
        ),
        (
            -5,
            Rational::new(1, 2),
            -5,
            Rational::new(1, 2),
            Ordering::Equal,
        ),
        (
            5,
            Rational::new(1, -2),
            5,
            Rational::new(1, 2),
            Ordering::Less,
        ),
        (
            i64::MAX,
            Rational::new(1, 1),
            i64::MAX,
            Rational::new(1, 1),
            Ordering::Equal,
        ),
        (
            i64::MAX,
            Rational::new(1, 2),
            i64::MAX,
            Rational::new(1, 3),
            Ordering::Less,
        ),
        (
            i64::MIN,
            Rational::new(1, 2),
            i64::MAX,
            Rational::new(1, 3),
            Ordering::Less,
        ),
        (
            1,
            Rational::new(0, 1),
            2,
            Rational::new(1, 1),
            Ordering::Less,
        ),
        (
            1,
            Rational::new(1, 1),
            2,
            Rational::new(0, 1),
            Ordering::Greater,
        ),
    ];
    for &(ts_a, tb_a, ts_b, tb_b, expected) in ts_cases {
        assert_eq!(
            compare_ts(ts_a, tb_a, ts_b, tb_b),
            expected,
            "compare_ts({ts_a}, {tb_a:?}, {ts_b}, {tb_b:?})"
        );
        assert_eq!(c_compare_ts(ts_a, tb_a, ts_b, tb_b), expected);
    }
}
