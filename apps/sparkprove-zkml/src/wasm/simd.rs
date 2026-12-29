//! Matrix contraction for 61-bit keys. Split each key at bit 32, and
//! each weight into three 21-bit limbs. At most 512 terms per batch,
//! so even an unreduced low-half accumulator uses at most 62 bits.
use crate::{field::*, ntt::C};
use core::arch::wasm32::*;
pub fn contract(matrix: &[u64], w: &[F]) -> Vec<F> {
    assert_eq!(matrix.len(), C * w.len());
    let mut result = vec![ZERO; C];
    for (a, weights) in matrix.chunks(C * 512).zip(w.chunks(512)) {
        for c in 0..3 {
            let limbs: Vec<_> = weights
                .iter()
                .map(|v| {
                    let x = v.0[c];
                    [x & 0x1fffff, (x >> 21) & 0x1fffff, x >> 42].map(|x| u32x4_splat(x as u32))
                })
                .collect();
            for (j, dst) in result.chunks_exact_mut(4).enumerate() {
                let mut sum = [[u64x2_splat(0); 4]; 3];
                for (row, limb) in a.chunks_exact(C).zip(&limbs) {
                    // C is a multiple of four. Both loads are inside row.
                    let p = row[4 * j..].as_ptr();
                    let (x, y) = unsafe { (v128_load(p.cast()), v128_load(p.add(2).cast())) };
                    // Keep the low/high halves interleaved in memory
                    // order. Pair them only once after the stripe.
                    for k in 0..3 {
                        let v = limb[k];
                        let s = &mut sum[k];
                        s[0] = u64x2_add(s[0], u64x2_extmul_low_u32x4(x, v));
                        s[1] = u64x2_add(s[1], u64x2_extmul_high_u32x4(x, v));
                        s[2] = u64x2_add(s[2], u64x2_extmul_low_u32x4(y, v));
                        s[3] = u64x2_add(s[3], u64x2_extmul_high_u32x4(y, v));
                    }
                }
                let t: [[u64; 8]; 3] = unsafe { std::mem::transmute(sum) };
                for i in 0..4 {
                    let limb = |k: usize| t[k][2 * i] as u128 + ((t[k][2 * i + 1] as u128) << 32);
                    let v = limb(0) + (limb(1) << 21);
                    let u = red(reduce_u128(v) + mul(reduce_u128(limb(2)), 1 << 42));
                    dst[i].0[c] = red(dst[i].0[c] + u);
                }
            }
        }
    }
    result
}

// Wasm has no high-half i64 multiply. Accumulate the polynomial
// product at radix 2^31, and split the fold by 49663 at bit 45.
// Even for three products, low < 3*2^62, mid < 6*2^61, high < 3*2^60.
#[inline(always)]
fn product<const N: usize>(x: [u64; N], y: [u64; N]) -> u64 {
    const M: u64 = (1 << 61) - 1;
    let (mut lo, mut mid, mut hi) = (0, 0, 0);
    for i in 0..N {
        let (a, b) = (x[i] & 0x7fffffff, x[i] >> 31);
        let (c, d) = (y[i] & 0x7fffffff, y[i] >> 31);
        lo += a * c;
        mid += a * d + b * c;
        hi += b * d;
    }
    let q = (lo >> 61) + (mid >> 30) + (hi << 1);
    let upper = (q >> 45) * 49663;
    let v = (lo & M)
        + ((mid & 0x3fffffff) << 31)
        + (q & ((1 << 45) - 1)) * 49663
        + ((upper & 65535) << 45)
        + (upper >> 16) * 49663;
    red((v & M) + (v >> 61) * 49663)
}
#[inline(always)]
pub fn mul61(x: u64, y: u64) -> u64 {
    product([x], [y])
}
#[inline(never)]
pub fn cubic(F([a, b, c]): F, F([x, y, z]): F) -> F {
    let five = |u: u64| {
        let v = u * 5;
        red((v & ((1 << 61) - 1)) + (v >> 61) * 49663)
    };
    let b5 = five(b);
    let c5 = five(c);
    F([
        product([a, b5, c5], [x, z, y]),
        product([a, b, c5], [y, x, z]),
        product([a, b, c], [z, y, x]),
    ])
}

// Each plane is the sum of exactly eight subset entries, hence < 8p <
// 2^64. Fold the unsigned sums before subtracting. Keep only one stripe
// of the request-dependent BLAKE3 projection in memory.
pub fn bin1_verifier_dot(seed: &[u8; 32], h: usize, jy: &[F], rows: &[F]) -> F {
    const STRIPE: usize = 1024;
    assert_eq!(rows.len(), h);
    assert_eq!(jy.len(), 256);
    assert_eq!(h % STRIPE, 0);
    let mut stream = blake3::Hasher::new_keyed(seed).finalize_xof();
    let mut sums = [ZERO; 256];
    let mut tables = vec![[ZERO; 256]; STRIPE / 8];
    let mut buf = [0; STRIPE / 4];
    let fold = |x: u64| red((x & ((1 << 61) - 1)) + (x >> 61) * 49663);
    for (i, stripe) in rows.chunks_exact(STRIPE).enumerate() {
        for (t, group) in tables.iter_mut().zip(stripe.chunks_exact(8)) {
            for k in 0..8 {
                let bit = 1 << k;
                for j in 0..bit {
                    t[bit + j] = t[j] + group[k];
                }
            }
        }
        for (b, sum) in sums.iter_mut().enumerate() {
            stream.set_position(((b * h + i * STRIPE) / 4) as u64);
            stream.fill(&mut buf);
            for (group, masks) in tables.chunks_exact(8).zip(buf.chunks_exact(16)) {
                let mut plus = [0u64; 3];
                let mut minus = [0u64; 3];
                for j in 0..8 {
                    let a = group[j][masks[j] as usize];
                    let b = group[j][masks[j + 8] as usize];
                    for k in 0..3 {
                        plus[k] += a.0[k];
                        minus[k] += b.0[k];
                    }
                }
                *sum += F(plus.map(fold)) - F(minus.map(fold));
            }
        }
    }
    crate::sumcheck::dot(&sums, jy)
}
