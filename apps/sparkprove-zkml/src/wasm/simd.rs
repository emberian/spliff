//! Store pairs of 61-bit coefficients together in setup, so contractions
//! read consecutive vectors instead of stepping 14 KiB per ring.
use crate::limbs::{finish, product};
use crate::{
    field::*,
    ntt::{transpose, C, D, RANK},
};
use core::arch::wasm32::*;

pub fn pack(a: Vec<u64>) -> Vec<u64> {
    assert!(!a.is_empty() && a.len() % C == 0);
    let n = a.len() / C;
    let mut packed = vec![0; a.len()];
    for (i, chunk) in a.chunks(C * 32).enumerate() {
        for (j, dst) in packed.chunks_exact_mut(n * 2).enumerate() {
            for (row, d) in chunk.chunks_exact(C).zip(dst[i * 64..].chunks_exact_mut(2)) {
                d.copy_from_slice(&row[j * 2..j * 2 + 2]);
            }
        }
    }
    packed
}

pub fn row(a: &[u64], i: usize) -> [u64; C] {
    let n = a.len() / C;
    assert!(i < n);
    std::array::from_fn(|j| a[(j / 2 * n + i) * 2 + j % 2])
}

#[inline(always)]
fn limbs(x: u64) -> [v128; 3] {
    [x & 0x1fffff, (x >> 21) & 0x1fffff, x >> 42].map(|u| u32x4_splat(u as u32))
}

// The final fold needs the entire adjoint. Sum the seven rank terms
// directly on the packed public key, without transposing it back.
pub fn adjoint(a: &[u64], w: &[F], dst: &mut [F]) {
    let n = a.len() / C;
    let rings = dst.len() / D;
    assert!(rings <= n && w.len() == C && dst.len() == rings * D);
    for j in (0..D).step_by(2) {
        let rows: [&[u64]; RANK] = std::array::from_fn(|k| {
            let start = (k * D + j) * n;
            &a[start..start + 2 * rings]
        });
        for c in 0..3 {
            let l: [_; RANK] = std::array::from_fn(|k| limbs(w[k * D + j].0[c]));
            let h: [_; RANK] = std::array::from_fn(|k| limbs(w[k * D + j + 1].0[c]));
            for (r, out) in dst.chunks_exact_mut(D).enumerate() {
                let mut s = [[u64x2_splat(0); 3]; 2];
                for k in 0..RANK {
                    // Each stripe contains both halves at ring r.
                    let x = unsafe { v128_load(rows[k].as_ptr().add(2 * r).cast()) };
                    for t in 0..3 {
                        s[0][t] = u64x2_add(s[0][t], u64x2_extmul_low_u32x4(x, l[k][t]));
                        s[1][t] = u64x2_add(s[1][t], u64x2_extmul_high_u32x4(x, h[k][t]));
                    }
                }
                let v: [[u64; 6]; 2] = unsafe { std::mem::transmute(s) };
                out[j].0[c] = finish(v[0]);
                out[j + 1].0[c] = finish(v[1]);
            }
        }
    }
    for x in dst.chunks_exact_mut(D) {
        transpose(x)
    }
}

pub fn contract(matrix: &[u64], start: usize, w: &[F]) -> Vec<F> {
    let n = matrix.len() / C;
    assert!(start + w.len() <= n);
    let mut result = vec![ZERO; C];
    for (i, weights) in w.chunks(512).enumerate() {
        let first = 2 * (start + i * 512);
        let limbs: Vec<_> = weights.iter().map(|v| v.0.map(limbs)).collect();
        for (stripe, dst) in matrix.chunks_exact(n * 2).zip(result.chunks_exact_mut(2)) {
            let mut sums = [[[u64x2_splat(0); 2]; 3]; 3];
            for (pair, limb) in stripe[first..].chunks_exact(2).zip(&limbs) {
                // The two coefficients contain four interleaved u32 halves.
                let x = unsafe { v128_load(pair.as_ptr().cast()) };
                for c in 0..3 {
                    for k in 0..3 {
                        let v = limb[c][k];
                        let s = &mut sums[c][k];
                        s[0] = u64x2_add(s[0], u64x2_extmul_low_u32x4(x, v));
                        s[1] = u64x2_add(s[1], u64x2_extmul_high_u32x4(x, v));
                    }
                }
            }
            let t: [[[[u64; 2]; 2]; 3]; 3] = unsafe { std::mem::transmute(sums) };
            for c in 0..3 {
                for j in 0..2 {
                    let u = finish(std::array::from_fn(|k| t[c][k / 2][j][k % 2]));
                    dst[j].0[c] = red(dst[j].0[c] + u);
                }
            }
        }
    }
    result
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

// Signed rotations draw 48 terms per column. Both signs are shared
// across columns. Eight canonical residues sum without overflowing.
pub fn signed_table(row: &[F]) -> Vec<[F; 2]> {
    row.iter().map(|&x| [x, -x]).collect()
}
#[inline(always)]
pub fn signed_sum(row: &[[F; 2]], terms: &[(usize, i64)]) -> F {
    assert_eq!(terms.len(), 48);
    let mut sum = [0; 3];
    for chunk in terms.chunks_exact(8) {
        let mut v = [0; 3];
        for &(i, s) in chunk {
            let f = row[i][usize::from(s < 0)];
            for j in 0..3 {
                v[j] += f.0[j];
            }
        }
        for j in 0..3 {
            sum[j] += (v[j] & ((1 << 61) - 1)) + (v[j] >> 61) * 49663;
        }
    }
    F(sum.map(|x| red((x & ((1 << 61) - 1)) + (x >> 61) * 49663)))
}

// Accumulate the 18 signed-byte Freivalds rows in groups of at
// most eight. The table index is the raw two's-complement byte.
pub fn freivalds(r: &mut crate::transcript::Coins, dst: &mut [F]) {
    let mut table = [ZERO; 256];
    // The first group starts from zero. Later groups start with a
    // canonical residue, leaving space for seven more.
    for n in [8, 7, 3] {
        for _ in 0..n {
            let a = r.f();
            table[128] = -a.scale(128);
            for j in 1..128 {
                table[j] = table[j - 1] + a;
                table[j + 128] = table[j + 127] + a;
            }
            for xs in dst.chunks_mut(8) {
                for (x, b) in xs.iter_mut().zip(r.word().to_le_bytes()) {
                    let y = table[b as usize];
                    for j in 0..3 {
                        x.0[j] += y.0[j];
                    }
                }
            }
        }
        for x in &mut *dst {
            x.0 = x.0.map(|v| red((v & ((1 << 61) - 1)) + (v >> 61) * 49663));
        }
    }
}
