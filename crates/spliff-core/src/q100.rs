//! Q100 fixed point in `i128` for the response samplers. Loop counts and
//! table indices depend only on public precision parameters. Products use
//! 256 bits before truncation. Callers must keep scaled results in range.

pub const ONE: i128 = 1 << 100;
/// pi/2, pi^2/8 and ln 2, rounded down.
pub const PI_HALF: i128 = 1991220906497848681844175556976;
pub const PI2_8: i128 = 1563901242882012501531320752944;
pub const LN2: i128 = 878668439483319573618263538048;

/// floor(2^100 / i). Index zero is unused.
const INV: [i128; 64] = {
    let mut table = [0; 64];
    let mut i = 1;
    while i < 64 {
        table[i] = ONE / i as i128;
        i += 1;
    }
    table
};

/// ln(1 + 2^-k) for k = 1..=56, rounded down.
const LN1P: [u128; 56] = [
    513988087664918502664379931600,
    282868056760516704587288403551,
    149307735846517431710496325151,
    76850838234213039211339811703,
    39007711578928510356320964382,
    19653891368366787217279216038,
    9865035002431334521674204049,
    4942113862982039281727810381,
    2473465370571361236998660435,
    1237335969618107820179851826,
    618818953088548474197683595,
    309447237037271122750341742,
    154733060946250769603598818,
    77368891368167226577385336,
    38685035943867099020071014,
    19342665541382659815016581,
    9671369663616534889284676,
    4835694055109936024999458,
    2417849333389181162531505,
    1208925243154243374896469,
    604462765692172324465322,
    302231418874866001334613,
    151115718444630107925098,
    75557861474114599212369,
    37778931300007219473066,
    18889465790741093897557,
    9444732930554918513322,
    4722366474073552213333,
    2361183239235799354026,
    1180591620167655489877,
    590295810221266698282,
    295147905144993087493,
    147573952581086478336,
    73786976292690722816,
    36893488146882232320,
    18446744073575333888,
    9223372036821221376,
    4611686018418999296,
    2305843009211596800,
    1152921504606322688,
    576460752303292416,
    288230376151678976,
    144115188075847680,
    72057594037925888,
    36028797018963456,
    18014398509481856,
    9007199254740960,
    4503599627370488,
    2251799813685246,
    1125899906842623,
    562949953421311,
    281474976710655,
    140737488355327,
    70368744177663,
    35184372088831,
    17592186044415,
];

/// The 256-bit product as (high, low).
#[inline(always)]
pub const fn wide(a: u128, b: u128) -> (u128, u128) {
    use crate::field::wide_mul;
    const LOW: u128 = 0xffff_ffff_ffff_ffff;
    let (a1, a0) = ((a >> 64) as u64, a as u64);
    let (b1, b0) = ((b >> 64) as u64, b as u64);
    let (m1, m2) = (wide_mul(a1, b0), wide_mul(a0, b1));
    let low = wide_mul(a0, b0);
    let mid = (low >> 64) + (m1 & LOW) + (m2 & LOW);
    (
        wide_mul(a1, b1) + (m1 >> 64) + (m2 >> 64) + (mid >> 64),
        (mid << 64) | (low & LOW),
    )
}

/// floor(a b / 2^shift) for 1 <= shift <= 127. The quotient must fit.
#[inline(always)]
pub fn scale(a: u128, b: u128, shift: u32) -> u128 {
    assert!((1..=127).contains(&shift));
    let (high, low) = wide(a, b);
    debug_assert_eq!(high >> shift, 0);
    (high << (128 - shift)) | (low >> shift)
}

/// The Q100 product, truncated toward zero.
#[inline(always)]
pub fn mul(a: i128, b: i128) -> i128 {
    let sign = (a ^ b) >> 127;
    let v = scale(a.unsigned_abs(), b.unsigned_abs(), 100) as i128;
    (v ^ sign).wrapping_sub(sign)
}

/// floor(n 2^frac / d) modulo 2^128, by restoring division with nonzero d.
pub fn div(n: u128, d: u128, frac: u32) -> u128 {
    assert_ne!(d, 0);
    let (mut rem, mut q) = (0u128, 0u128);
    let integer = (0..128).rev().map(|i| (n >> i) & 1);
    for bit in integer.chain((0..frac).map(|_| 0)) {
        // The shifted remainder may need a 129th bit for large divisors.
        let carry = rem >> 127;
        rem = (rem << 1) | bit;
        let take = carry | u128::from(rem >= d);
        rem = rem.wrapping_sub(d & take.wrapping_neg());
        q = (q << 1) | take;
    }
    q
}

/// exp(-x) for x >= 0. Split off floor(x / ln 2), then sum the series on
/// [0, ln 2). The omitted term is below 2^-140. The result is within
/// 2^-93 of the true value.
pub fn exp_neg(x: i128) -> i128 {
    // The reciprocal rounds down by less than one unit in 2^128.
    // Thus the estimated quotient is exact or one short for x >= 0.
    const RECIP: u128 = u128::MAX / LN2 as u128;
    let n = wide(x as u128, RECIP).0;
    let f = x - n as i128 * LN2;
    let correction = i128::from(f >= LN2);
    let f = f - correction * LN2;
    let n = n + correction as u128;
    // The initial accumulator and INV[1] are both exactly one.
    let mut acc = ONE - mul(f, INV[32]);
    for i in (2..32).rev() {
        acc = ONE - mul(mul(f, acc), INV[i]);
    }
    let acc = ONE - mul(f, acc);
    // Shifts of 127 or more give zero. Clamp the count without a branch.
    let keep = u128::from(n < 127).wrapping_neg() as i128;
    (acc >> (n.min(126) as u32)) & keep
}

/// cos(pi/2 t), by the even series on the reduced angle in [-pi, pi).
/// The omitted term pi^50/50! is below 2^-130. The error is below 2^-90.
pub fn cos_quarter(t: i128) -> i128 {
    let reduced = (t.wrapping_add(2 * ONE) & (4 * ONE - 1)) - 2 * ONE;
    let angle = mul(reduced, PI_HALF);
    let square = mul(angle, angle);
    let mut sum = ONE - mul(mul(square, INV[48]), INV[47]);
    for i in (2..24).rev() {
        sum = ONE - mul(mul(mul(sum, square), INV[2 * i]), INV[2 * i - 1]);
    }
    ONE - mul(mul(sum, square), INV[2])
}

/// ln(1 + e) for |e| < 2^-12. The omitted term is below 2^-120.
pub fn ln1p(e: i128) -> i128 {
    let mut acc = INV[9];
    for i in (1..9).rev() {
        acc = INV[i] - mul(e, acc);
    }
    mul(e, acc)
}

/// 1 / (1 + e) for |e| < 2^-12. The omitted term is below 2^-120.
pub fn inv1p(e: i128) -> i128 {
    let mut acc = ONE - e;
    for _ in 1..10 {
        acc = ONE - mul(e, acc);
    }
    acc
}

/// -ln(u / 2^128). Normalize the mantissa to [1/2, 1), multiply it toward
/// one by the factors 1 + 2^-k (each is used at most once, which suffices
/// because their tail product exceeds 1 + 2^-k), and add the tabulated
/// logarithms. The remainder 1 - m is below 2^-55, so its square is
/// dropped. The error is below 2^-93. Zero is read as one unit.
pub fn neg_log(u: u128) -> i128 {
    let u = u | u128::from(u == 0);
    let n = u.leading_zeros();
    let mut m = u << n;
    let mut acc = 0u128;
    for (k, &ln) in LN1P.iter().enumerate() {
        let (next, over) = m.overflowing_add(m >> (k + 1));
        let take = u128::from(!over).wrapping_neg();
        m = (next & take) | (m & !take);
        acc += ln & take;
    }
    i128::from(n) * LN2 + acc as i128 + (m.wrapping_neg() >> 28) as i128
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    fn close(a: i128, x: f64) -> bool {
        (a as f64 / ONE as f64 - x).abs() < 4e-15 * x.abs().max(1.0)
    }

    #[test]
    fn products_and_quotients_are_exact_on_integers() {
        assert_eq!(wide(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
        assert_eq!(scale(3 << 100, 5 << 100, 100), 15 << 100);
        assert_eq!(mul(-3 * ONE, 5 * ONE), -15 * ONE);
        assert_eq!(mul(-3 * ONE, -ONE / 2), 3 * ONE / 2);
        assert_eq!(mul(i128::MIN, ONE), i128::MIN);
        assert_eq!(cos_quarter(i128::MAX), cos_quarter(-1));
        assert_eq!(div(1 << 127, u128::MAX, 1), 1);
        assert_eq!(div(u128::MAX - 1, u128::MAX, 127), (1 << 127) - 1);
        assert_eq!(div(22, 7, 0), 3);
        assert_eq!(div(1, 3, 100), (1 << 100) / 3);
        assert_eq!(div(u128::MAX, (1 << 127) - 1, 0), 2);
        // The wrapped quotient keeps its low bits.
        assert_eq!(div(9, 2, 127), 1 << 126);
        for i in 1..64 {
            assert_eq!(INV[i], ONE / i as i128);
        }
    }

    #[test]
    fn series_match_double_precision_and_their_identities() {
        for i in 0..400 {
            let x = i as f64 * 0.37;
            assert!(close(exp_neg((x * ONE as f64) as i128), (-x).exp()));
            let t = i as f64 * 0.173 - 31.0;
            assert!(close(cos_quarter((t * ONE as f64) as i128) + 2 * ONE, 2.0
                + (core::f64::consts::FRAC_PI_2 * t).cos()));
            let e = (i as f64 - 200.0) * 1e-6;
            let q = (e * ONE as f64) as i128;
            assert!(close(ln1p(q) + ONE, 1.0 + e.ln_1p()));
            assert!(close(inv1p(q), 1.0 / (1.0 + e)));
        }
        // Beyond double precision: exp(-a) exp(-b) = exp(-(a + b)),
        // cos^2 + sin^2 = 1, exp(-neg_log(u)) = u / 2^128 and
        // (1 + e) inv1p(e) = 1, each to well below 2^-85.
        let tight = |a: i128, b: i128| (a - b).abs() < 1 << 15;
        for i in 1..200i128 {
            let (a, b) = (i * ONE / 7, i * ONE / 13 + 12345);
            assert!(tight(mul(exp_neg(a), exp_neg(b)), exp_neg(a + b)));
            let t = i * ONE / 17 - 5 * ONE;
            let (c, s) = (cos_quarter(t), cos_quarter(t - ONE));
            assert!(tight(mul(c, c) + mul(s, s), ONE));
            let u = (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) | 1 << 90;
            assert!(tight(exp_neg(neg_log(u)), (u >> 28) as i128));
            let e = (i - 100) * (ONE >> 20);
            assert!(tight(mul(ONE + e, inv1p(e)), ONE));
            assert!(tight(ln1p(e) + ln1p(inv1p(e) - ONE), 0));
        }
        assert_eq!(exp_neg(0), ONE);
        for n in 1..=101 {
            assert_eq!(exp_neg(n * LN2), ONE >> n);
            assert_eq!(exp_neg(n * LN2 + 1), (ONE - 1) >> n);
        }
        assert_eq!(exp_neg(i128::MAX), 0);
        assert_eq!(exp_neg(200 * ONE), 0);
        assert_eq!(cos_quarter(0), ONE);
        assert!(tight(cos_quarter(ONE), 0));
        assert!(tight(cos_quarter(2 * ONE), -ONE));
        assert!(tight(neg_log(1 << 127), LN2));
        assert!(tight(neg_log(0), 128 * LN2));
    }
}
