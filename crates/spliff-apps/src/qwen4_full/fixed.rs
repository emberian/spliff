//! Signed Q20. Round to nearest with ties away from zero and saturate only
//! at the destination. Dot products have a single rounding boundary.
pub const SCALE: i32 = 1 << 20;
pub const EPS: u128 = 1_099_512; // round(1e-6 * 2^40)
pub(super) const TABLES: &[u8; 1024 * 16 + 32 * 16] = include_bytes!("tables.bin");

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Lut {
    Silu,
    Sigmoid,
    Softplus,
    Exp,
}

pub fn clamp(x: i128) -> i32 {
    x.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

pub fn round_div(x: i128, d: i128) -> i32 {
    debug_assert!(d > 0);
    clamp((x + x.signum() * (d / 2)) / d)
}

pub fn rescale(x: i64, shift: u8) -> i32 {
    round_div(x as i128, 1i128 << shift)
}

#[inline]
pub fn mul(a: i32, b: i32) -> i32 {
    let p = i64::from(a) * i64::from(b);
    ((p + (1 << 19) - i64::from(p < 0)) >> 20).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn dot(a: &[i32], b: &[i32]) -> i32 {
    assert_eq!(a.len(), b.len());
    round_div(
        a.iter()
            .zip(b)
            .map(|(&x, &y)| i128::from(x) * i128::from(y))
            .sum(),
        SCALE as i128,
    )
}

/// Exact inverse bracket: s² D <= n 2^96 < (s+1)² D.
/// n=width for RMSNorm or n=1 for GDN's L2 normalization.
pub fn inverse(x: &[i32], l2: bool) -> u64 {
    let n = if l2 { 1 } else { x.len() as u128 };
    let d = x
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum::<u128>()
        + n * EPS;
    ((n << 96) / d).isqrt() as u64
}

pub fn norm(x: &[i32], l2: bool) -> Vec<i32> {
    let s = inverse(x, l2);
    x.iter()
        .map(|&v| round_div(v as i128 * s as i128, 1 << 28))
        .collect()
}

pub fn signed_sqrt(x: i32) -> i32 {
    x.signum() * ((u64::from(x.unsigned_abs()) << 20).max(EPS as u64)).isqrt() as i32
}

/// Samples at -i/64. The last interval ends at the Q20 asymptote.
pub fn sample(kind: Lut, i: usize) -> i32 {
    if i >= 1024 {
        return 0;
    }
    let offset = 16 * i + 4 * kind as usize;
    i32::from_le_bytes(TABLES[offset..offset + 4].try_into().unwrap())
}

/// Exp is used exclusively on nonpositive arguments (decay, shifted logits).
pub fn lut(kind: Lut, x: i32) -> i32 {
    if kind == Lut::Exp && x > 0 {
        return SCALE;
    }
    let a = x.unsigned_abs() as usize;
    let i = a >> 14;
    let lo = sample(kind, i);
    let hi = sample(kind, i + 1);
    let frac = (a & 16383) as i128;
    let y = round_div((16384 - frac) * lo as i128 + frac * hi as i128, 16384);
    if x <= 0 {
        y
    } else {
        match kind {
            Lut::Sigmoid => SCALE - y,
            Lut::Silu | Lut::Softplus => x.saturating_add(y),
            Lut::Exp => SCALE,
        }
    }
}

pub fn softmax(x: &[i32]) -> Vec<i32> {
    let Some(&max) = x.iter().max() else {
        return vec![];
    };
    let mut v: Vec<_> = x
        .iter()
        .map(|&z| lut(Lut::Exp, z.saturating_sub(max)))
        .collect();
    let sum = v.iter().map(|&z| z as i128).sum();
    for z in &mut v {
        *z = round_div(*z as i128 * SCALE as i128, sum);
    }
    v
}

/// Raise the committed Q48 phase increments to the absolute position.
pub fn rope(position: usize) -> [(i32, i32); 32] {
    fn cmul((a, b): (i128, i128), (c, d): (i128, i128)) -> (i128, i128) {
        let shift = |x: i128| (x + (1 << 47) - i128::from(x < 0)) >> 48;
        (shift(a * c - b * d), shift(a * d + b * c))
    }
    std::array::from_fn(|i| {
        let off = 16384 + 16 * i;
        let get = |j: usize| i64::from_le_bytes(TABLES[j..j + 8].try_into().unwrap()) as i128;
        let mut p = (get(off), get(off + 8));
        let mut r = (1i128 << 48, 0);
        let mut n = position;
        while n != 0 {
            if n & 1 != 0 {
                r = cmul(r, p);
            }
            p = cmul(p, p);
            n >>= 1;
        }
        (round_div(r.0, 1 << 28), round_div(r.1, 1 << 28))
    })
}
