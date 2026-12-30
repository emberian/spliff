//! Coefficient and eight-slot representations, in PM60V01 order.
pub const P: u64 = (1 << 60) - 399;
pub const D: usize = 64;
pub const RANK: usize = 20;
pub const H: usize = 65536;
pub const L: usize = H / D;
pub type Ring = [u64; D];
const ZETA: u64 = 155081206635847819;
pub const fn add(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P {
        s - P
    } else {
        s
    }
}
pub const fn sub(a: u64, b: u64) -> u64 {
    if a < b {
        a + P - b
    } else {
        a - b
    }
}
pub const fn red(a: u128) -> u64 {
    const MASK: u128 = (1 << 60) - 1;
    let x = (a & MASK) + 399 * (a >> 60);
    let t = (x & MASK) as u64 + 399 * ((x >> 60) as u64);
    add(t & MASK as u64, 399 * (t >> 60))
}
pub const fn mul(a: u64, b: u64) -> u64 {
    red(a as u128 * b as u128)
}
pub fn signed(a: i128) -> u64 {
    let x = red(a.unsigned_abs());
    if a < 0 {
        sub(0, x)
    } else {
        x
    }
}
pub const fn pow(mut a: u64, mut k: u64) -> u64 {
    let mut x = 1;
    while k != 0 {
        if k & 1 != 0 {
            x = mul(x, a)
        }
        a = mul(a, a);
        k >>= 1;
    }
    x
}
const fn roots(inverse: bool) -> [u64; 8] {
    let mut a = [0; 8];
    let mut i = 0;
    while i < 8 {
        let e = [0, 4, 2, 6, 1, 5, 3, 7][i];
        a[i] = pow(ZETA, if inverse { 16 - e } else { e });
        i += 1
    }
    a
}
const FWD: [u64; 8] = roots(false);
const INV: [u64; 8] = roots(true);
pub const OMEGA: [u64; 8] = {
    let mut a = [0; 8];
    let mut i = 0;
    while i < 8 {
        a[i] = pow(ZETA, [1, 9, 5, 13, 3, 11, 7, 15][i]);
        i += 1
    }
    a
};
pub fn transform(x: &mut Ring, inverse: bool) {
    for level in 0..3 {
        let n = if inverse { 4 >> level } else { 1 << level };
        let half = 32 / n;
        for i in 0..n {
            let w = if inverse { INV[n + i] } else { FWD[n + i] };
            for j in 2 * i * half..(2 * i + 1) * half {
                let a = x[j];
                let mut b = x[j + half];
                if !inverse {
                    b = mul(b, w)
                }
                x[j] = add(a, b);
                x[j + half] = if inverse {
                    mul(sub(a, b), w)
                } else {
                    sub(a, b)
                };
            }
        }
    }
    if inverse {
        for a in x {
            *a = mul(*a, P - (P - 1) / 8)
        }
    }
}
pub fn slots(x: &[i64]) -> Ring {
    let mut r = std::array::from_fn(|i| {
        if x[i] < 0 {
            (P as i64 + x[i]) as u64
        } else {
            x[i] as u64
        }
    });
    transform(&mut r, false);
    r
}
// Reduce after each 22-ring tile. Every accumulator holds at most
// 176 products of canonical 60-bit residues.
pub fn inner(a: &[Ring], b: &[Ring]) -> Ring {
    assert_eq!(a.len(), b.len());
    let mut out = [0; D];
    for (i, &omega) in OMEGA.iter().enumerate() {
        for (xs, ys) in a.chunks(22).zip(b.chunks(22)) {
            let mut accum = [0u128; 15];
            for (x, y) in xs.iter().zip(ys) {
                for j in 0..8 {
                    for k in 0..8 {
                        accum[j + k] += x[8 * i + j] as u128 * y[8 * i + k] as u128;
                    }
                }
            }
            for j in 0..8 {
                let u = if j < 7 {
                    accum[j] + omega as u128 * red(accum[j + 8]) as u128
                } else {
                    accum[j]
                };
                out[8 * i + j] = add(out[8 * i + j], red(u));
            }
        }
    }
    out
}
pub fn uniform(xof: &mut blake3::OutputReader) -> u64 {
    loop {
        let mut b = [0; 8];
        xof.fill(&mut b);
        let v = u64::from_le_bytes(b) & ((1 << 60) - 1);
        if v < P {
            return v;
        }
    }
}
// Bulk reads have the same rejection order as calling uniform one word
// at a time, without re-expanding the current XOF block for each lane.
pub fn expand(r: &mut blake3::OutputReader, count: usize) -> Vec<Ring> {
    let mut bytes = [0; 8192];
    let mut offset = bytes.len();
    (0..count)
        .map(|_| {
            std::array::from_fn(|_| loop {
                if offset == bytes.len() {
                    r.fill(&mut bytes);
                    offset = 0
                }
                let x = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
                    & ((1 << 60) - 1);
                offset += 8;
                if x < P {
                    break x;
                }
            })
        })
        .collect()
}
pub fn encode(a: &[Ring]) -> Vec<u8> {
    a.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arithmetic() {
        for x in [0, 1, P as u128 - 1, P as u128, 1 << 120, u128::MAX] {
            assert_eq!(red(x) as u128, x % P as u128)
        }
        let a = std::array::from_fn(|i| pow(31, i as u64));
        let mut b = a;
        transform(&mut b, false);
        let mut c = inner(&[b; 45], &[b; 45]);
        transform(&mut c, true);
        let mut expected = [0; 64];
        for i in 0..64 {
            for j in 0..64 {
                let x = mul(45, mul(a[i], a[j]));
                let t = &mut expected[(i + j) % 64];
                *t = if i + j >= 64 { sub(*t, x) } else { add(*t, x) };
            }
        }
        assert_eq!(c, expected);
        transform(&mut b, true);
        assert_eq!(a, b);
    }
}
