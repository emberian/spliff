//! One language-head logit. Constrain the conversion of an INT32 dot
//! product to binary32 and both *separately rounded* scale multiplies.
//! The accepted domain is positive normal scales, normal products and
//! |dot| < 2^25. Zero uses the same path with magnitude one and a final
//! zero mask. There is no host floating-point arithmetic in this gadget.
use crate::positive_cone::{Cone, Mode, Wire};

const H: i32 = 1 << 23;
pub struct Ports {
    pub dot: Wire,
    pub weight: Wire,
    pub input: Wire,
    pub magnitude: Wire,
    pub sign: Wire,
}

struct Normal {
    mant: Wire,
    exp: Wire,
}

fn exponent(c: &mut Cone, x: i32) -> Option<Wire> {
    if !(1..=254).contains(&x) {
        return None;
    }
    let e = c.alloc(x, 8, 0);
    let lo = c.alloc(x - 1, 8, 0);
    let hi = c.alloc(254 - x, 8, 0);
    c.equation(&[(e, 1), (lo, -1)], -1);
    c.equation(&[(e, 1), (hi, 1)], -254);
    Some(e)
}

fn significand(c: &mut Cone, x: i32) -> Wire {
    // Store just the fraction. The implicit leading one is a fixed bias.
    c.alloc(x, 23, -H)
}

fn scale(c: &mut Cone, raw: u32) -> Option<(Normal, Wire)> {
    let exp = exponent(c, (raw >> 23) as i32)?;
    let mant = significand(c, H + (raw as i32 & (H - 1)));
    let word = c.alloc(raw as i32, 31, 0);
    c.equation(&[(word, -1), (exp, H), (mant, 1)], -H);
    Some((Normal { mant, exp }, word))
}

// q = roundTiesToEven(a*b/div). In the normalized interval q can
// reach 2^24 exactly. Renormalize that case by carrying into the exponent.
// The residuals are nonnegative iff |2ab - 2q*div| <= div - (q mod 2).
fn rounded(c: &mut Cone, a: Wire, b: Wire, div: Wire) -> (Wire, Wire) {
    let n = i64::from(a.x) * i64::from(b.x);
    let d = i64::from(div.x);
    let (q, r) = (n / d, n % d);
    let q = q + i64::from(2 * r > d || (2 * r == d && q % 2 == 1));
    let carry = c.alloc(i32::from(q == i64::from(2 * H)), 1, 0);
    let mant = significand(c, q as i32 - H * carry.x);
    c.prod(carry, mant, 1);
    c.equation(&[(carry, -H)], 0);
    let odd = c.alloc(mant.x & 1, 1, 0);
    let half = c.alloc(mant.x >> 1, 23, 0);
    c.equation(&[(mant, 1), (half, -2), (odd, -1)], 0);
    for sign in [1, -1] {
        let slack = d - i64::from(odd.x) + 2 * i64::from(sign) * (n - q * d);
        let slack = c.alloc(slack as i32, 26, 0);
        c.prod(a, b, 2 * sign);
        c.prod(mant, div, -2 * sign);
        c.prod(carry, div, -2 * H * sign);
        c.equation(&[(div, 1), (odd, -1), (slack, -1)], 0);
    }
    (mant, carry)
}

fn multiply(c: &mut Cone, a: Normal, b: Normal) -> Option<Normal> {
    let n = i64::from(a.mant.x) * i64::from(b.mant.x);
    let top = c.alloc((n >> 23) as i32, 25, 0);
    let low = c.alloc(n as i32 & (H - 1), 23, 0);
    c.prod(a.mant, b.mant, 1);
    c.equation(&[(top, -H), (low, -1)], 0);
    let shift = c.alloc(i32::from(top.x >= 2 * H), 1, 0);
    let div = c.alloc(H << shift.x, 25, 0);
    c.equation(&[(div, 1), (shift, -H)], -H);
    let diff = c.alloc(top.x - div.x, 24, 0);
    let rest = c.alloc(2 * div.x - 1 - top.x, 24, 0);
    c.equation(&[(top, 1), (div, -1), (diff, -1)], 0);
    c.equation(&[(div, 2), (top, -1), (rest, -1)], -1);
    let (mant, carry) = rounded(c, a.mant, b.mant, div);
    let exp = exponent(c, a.exp.x + b.exp.x - 127 + shift.x + carry.x)?;
    c.equation(
        &[(a.exp, 1), (b.exp, 1), (shift, 1), (carry, 1), (exp, -1)],
        -127,
    );
    Some(Normal { mant, exp })
}

pub fn build(c: &mut Cone, dot: i32, weight: u32, input: u32) -> Option<Ports> {
    if dot.unsigned_abs() >= 1 << 25 {
        return None;
    }
    let sign = c.alloc(i32::from(dot < 0), 1, 0);
    let zero = c.alloc(i32::from(dot == 0), 1, 0);
    let abs = c.alloc(dot.abs(), 25, 0);
    let dot = c.int(dot, 26);
    c.prod(abs, sign, -2);
    c.equation(&[(abs, 1), (dot, -1)], 0);
    c.prod(abs, zero, 1);
    c.prod(sign, zero, 1);
    c.end(0);
    let nonzero = c.alloc(abs.x + zero.x, 25, 0);
    c.equation(&[(abs, 1), (zero, 1), (nonzero, -1)], 0);

    // One-hot binary exponent and exact power-of-two left shift.
    let i = nonzero.x.ilog2();
    let shift = c.alloc(1 << (24 - i), 25, 0);
    let index = c.alloc(i as i32, 5, 0);
    let bits: [Wire; 25] = std::array::from_fn(|j| c.alloc(i32::from(j == i as usize), 1, 0));
    for &b in &bits {
        c.lin(b, 1);
    }
    c.end(-1);
    for (j, &b) in bits.iter().enumerate() {
        c.lin(b, 1 << (24 - j));
    }
    c.equation(&[(shift, -1)], 0);
    for (j, &b) in bits.iter().enumerate() {
        c.lin(b, j as i32);
    }
    c.equation(&[(index, -1)], 0);
    let lo = c.alloc(nonzero.x * shift.x - 2 * H, 24, 0);
    c.prod(nonzero, shift, 1);
    c.equation(&[(lo, -1)], -2 * H);
    let two = c.alloc(2, 2, 0);
    c.equation(&[(two, 1)], -2);
    let (mant, carry) = rounded(c, nonzero, shift, two);
    let exp = exponent(c, 127 + index.x + carry.x)?;
    c.equation(&[(index, 1), (carry, 1), (exp, -1)], 127);

    let (w, weight) = scale(c, weight)?;
    let (x, input) = scale(c, input)?;
    let first = multiply(c, Normal { mant, exp }, w)?;
    let y = multiply(c, first, x)?;
    let magnitude = c.alloc((y.mant.x + (y.exp.x - 1) * H) * (1 - zero.x), 31, 0);
    c.prod(y.mant, zero, -1);
    c.prod(y.exp, zero, -H);
    c.equation(&[(y.mant, 1), (y.exp, H), (zero, H), (magnitude, -1)], -H);
    Some(Ports {
        dot,
        weight,
        input,
        magnitude,
        sign,
    })
}

pub fn template() -> (Cone, Ports) {
    let mut c = Cone::new(Mode::Verify);
    let ports = build(&mut c, 0, 1f32.to_bits(), 1f32.to_bits()).unwrap();
    (c, ports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::choices::check;

    fn sample(d: i32, a: u32, b: u32, mutate: bool) {
        let mut c = Cone::new(Mode::Prove);
        let p = build(&mut c, d, a, b).unwrap();
        let y = (d as f32 * f32::from_bits(a)) * f32::from_bits(b);
        assert_eq!(
            (p.magnitude.x as u32) | (p.sign.x as u32) << 31,
            y.to_bits()
        );
        check(&c).unwrap();
        if mutate {
            let (template, _) = template();
            assert_eq!(c.linear, template.linear);
            assert_eq!(c.products, template.products);
            assert_eq!(c.bits, template.bits);
            assert!(c.gates.iter().zip(&template.gates).all(|(a, b)| (
                a.constant, a.linear, a.products
            ) == (
                b.constant, b.linear, b.products
            )));
            for i in 0..c.values.len() {
                c.values[i] ^= 1;
                assert!(check(&c).is_err(), "cell {i}");
                c.values[i] ^= 1;
            }
        }
    }

    #[test]
    fn score_ties_carries_and_domains() {
        let (c, _) = template();
        assert_eq!((c.bits, c.gates.len(), c.products.len()), (962, 44, 29));
        for i in [
            0,
            1,
            3,
            7,
            (1 << 24) - 1,
            (1 << 24) + 1,
            (1 << 24) + 3,
            (1 << 25) - 1,
        ] {
            for d in [i, -i] {
                for scale in [0x3f80_0000, 0x3fc0_0000, 0x3fff_ffff, 0x3980_0001] {
                    sample(d, scale, 0x3f00_0111, true);
                }
            }
        }
        for (dot, a, b) in [
            (1 << 25, 1., 1.),
            (i32::MIN, 1., 1.),
            (1, 0., 1.),
            (1, 1., -1.),
            (1, f32::INFINITY, 1.),
            (1, 1., f32::NAN),
            (1, 1e-30, 1e-30),
            (2, f32::MAX, 1.),
            (1, f32::from_bits(1), 1.),
        ] {
            assert!(build(&mut Cone::new(Mode::Prove), dot, a.to_bits(), b.to_bits()).is_none());
        }
    }

    #[test]
    fn score_matches_sequential_binary32() {
        let mut state = 42u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..4096 {
            let d = (next() as i32 >> 6).max(1 - (1 << 25));
            let a = (next() & 0x1fff_ffff) + (90 << 23);
            let b = (next() & 0x1fff_ffff) + (90 << 23);
            sample(d, a, b, false);
        }
    }
}
