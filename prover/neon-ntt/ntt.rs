//! Profile B4 Module-SIS Ajtai Commitment over R_q = Z_q[X]/(X^256 + 1):
//! Two 31-bit Pseudo-Mersenne NTT primes p1 = 2147483137 (2^31 - 511), p2 = 2147478017 (2^31 - 5631),
//! rank kappa = 4 (n_SIS = 1024).
//!
//! Memory layout of AjtaiKey: `a_ntt[(r * 4 + row) * 256 + coeff]` (`8 KiB` contiguous per ring `r`!),
//! with outer-ring / inner-column loop tiling so each key block is read from DRAM ONCE for all K columns!

use std::arch::aarch64::*;
use std::thread;

use crate::aligned::AlignedBuf;
use crate::hash::Hash;

pub const RING_D: usize = 256;
pub const KAPPA: usize = 4;
pub const P1: u32 = 2_147_483_137; // 2^31 - 511, 1 mod 512
pub const P2: u32 = 2_147_478_017; // 2^31 - 5631, 1 mod 512
pub const C1_MERSENNE: u64 = 511; // 2^31 - P1
pub const C2_MERSENNE: u64 = 5631; // 2^31 - P2
pub const Q_CRT: i128 = (P1 as i128) * (P2 as i128);

#[inline(always)]
pub fn reduce64_p1(x: u64) -> u32 {
    let x1 = (x & 0x7FFF_FFFF) + (x >> 31) * C1_MERSENNE;
    let x2 = (x1 & 0x7FFF_FFFF) + (x1 >> 31) * C1_MERSENNE;
    let r = x2 as u32;
    if r >= P1 {
        r - P1
    } else {
        r
    }
}

#[inline(always)]
pub fn reduce64_p2(x: u64) -> u32 {
    let x1 = (x & 0x7FFF_FFFF) + (x >> 31) * C2_MERSENNE;
    let x2 = (x1 & 0x7FFF_FFFF) + (x1 >> 31) * C2_MERSENNE;
    let r = x2 as u32;
    if r >= P2 {
        r - P2
    } else {
        r
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RnsCommitment {
    pub c1: [u32; KAPPA * RING_D],
    pub c2: [u32; KAPPA * RING_D],
}

impl Default for RnsCommitment {
    fn default() -> Self {
        Self {
            c1: [0u32; KAPPA * RING_D],
            c2: [0u32; KAPPA * RING_D],
        }
    }
}

#[inline]
pub fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    res
}

#[inline]
pub fn mod_inv(a: i128, m: i128) -> i128 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m, a.rem_euclid(m));
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1, "mod_inv: not coprime");
    t.rem_euclid(m)
}

pub fn crt_centered(r1: u32, r2: u32) -> i128 {
    let p1 = P1 as i128;
    let p2 = P2 as i128;
    let p1_inv_p2 = mod_inv(p1, p2);
    let diff = ((r2 as i128) - (r1 as i128)).rem_euclid(p2);
    let k = (diff * p1_inv_p2).rem_euclid(p2);
    let x = (r1 as i128) + p1 * k;
    if x > Q_CRT / 2 {
        x - Q_CRT
    } else {
        x
    }
}

fn find_primitive_512th_root(p: u32) -> u32 {
    let pm1 = (p - 1) as u64;
    assert_eq!(pm1 % 512, 0);
    for g in 2u64..1000 {
        let psi = mod_pow(g, pm1 / 512, p as u64);
        if mod_pow(psi, 256, p as u64) == (p as u64 - 1) {
            return psi as u32;
        }
    }
    panic!("No primitive 512-th root found for p={}", p);
}

#[inline(always)]
fn bit_reverse_8(mut x: u8) -> u8 {
    x = ((x & 0xF0) >> 4) | ((x & 0x0F) << 4);
    x = ((x & 0xCC) >> 2) | ((x & 0x33) << 2);
    x = ((x & 0xAA) >> 1) | ((x & 0x55) << 1);
    x
}

const fn build_nibble_u32_lut() -> [[u32; 4]; 16] {
    let mut lut = [[0u32; 4]; 16];
    let mut n = 0usize;
    while n < 16 {
        lut[n][0] = (n & 1) as u32;
        lut[n][1] = ((n >> 1) & 1) as u32;
        lut[n][2] = ((n >> 2) & 1) as u32;
        lut[n][3] = ((n >> 3) & 1) as u32;
        n += 1;
    }
    lut
}

static NIBBLE_U32_LUT: [[u32; 4]; 16] = build_nibble_u32_lut();

#[derive(Clone)]
pub struct NttTables31 {
    pub p: u32,
    pub zeta: [u32; RING_D],
    pub zeta_shoup: [u32; RING_D],
}

impl NttTables31 {
    pub fn new(p: u32) -> Self {
        let psi = find_primitive_512th_root(p);
        let mut zeta = [0u32; RING_D];
        let mut zeta_shoup = [0u32; RING_D];
        for i in 0..RING_D {
            let rev = bit_reverse_8(i as u8) as u64;
            let z = mod_pow(psi as u64, rev, p as u64) as u32;
            zeta[i] = z;
            zeta_shoup[i] = (((z as u64) << 32) / (p as u64)) as u32;
        }
        Self {
            p,
            zeta,
            zeta_shoup,
        }
    }

    #[inline(always)]
    pub fn mul_twiddle(&self, x: u32, k: usize) -> u32 {
        let w = self.zeta[k];
        let ws = self.zeta_shoup[k];
        let q = (((x as u64) * (ws as u64)) >> 32) as u32;
        let t = x.wrapping_mul(w).wrapping_sub(q.wrapping_mul(self.p));
        if t >= self.p {
            t - self.p
        } else {
            t
        }
    }

    #[inline]
    pub fn forward_ntt_neon(&self, a: &mut [u32; RING_D]) {
        let p = self.p;
        unsafe {
            let vp = vdupq_n_u32(p);
            let mut k = 1usize;
            let mut len = 128usize;
            while len >= 4 {
                let mut start = 0usize;
                while start < RING_D {
                    let w = self.zeta[k];
                    let ws = self.zeta_shoup[k];
                    k += 1;
                    let vw = vdupq_n_u32(w);
                    let vws = vdupq_n_u32(ws);
                    let mut j = start;
                    while j < start + len {
                        let u = vld1q_u32(a.as_ptr().add(j));
                        let x = vld1q_u32(a.as_ptr().add(j + len));

                        let prod_lo = vmull_u32(vget_low_u32(x), vget_low_u32(vws));
                        let prod_hi = vmull_u32(vget_high_u32(x), vget_high_u32(vws));
                        let q = vcombine_u32(vshrn_n_u64(prod_lo, 32), vshrn_n_u64(prod_hi, 32));

                        let t = vsubq_u32(vmulq_u32(x, vw), vmulq_u32(q, vp));
                        let v = vbslq_u32(vcgeq_u32(t, vp), vsubq_u32(t, vp), t);

                        let sum = vaddq_u32(u, v);
                        let out0 = vbslq_u32(vcgeq_u32(sum, vp), vsubq_u32(sum, vp), sum);

                        let ge_uv = vcgeq_u32(u, v);
                        let out1 =
                            vbslq_u32(ge_uv, vsubq_u32(u, v), vsubq_u32(vaddq_u32(u, vp), v));

                        vst1q_u32(a.as_mut_ptr().add(j), out0);
                        vst1q_u32(a.as_mut_ptr().add(j + len), out1);
                        j += 4;
                    }
                    start += 2 * len;
                }
                len >>= 1;
            }

            for start in (0..RING_D).step_by(4) {
                let k_idx = k;
                k += 1;
                for off in 0..2 {
                    let u = a[start + off];
                    let v = self.mul_twiddle(a[start + off + 2], k_idx);
                    let sum = u + v;
                    a[start + off] = if sum >= p { sum - p } else { sum };
                    a[start + off + 2] = if u >= v { u - v } else { u + p - v };
                }
            }

            for start in (0..RING_D).step_by(2) {
                let k_idx = k;
                k += 1;
                let u = a[start];
                let v = self.mul_twiddle(a[start + 1], k_idx);
                let sum = u + v;
                a[start] = if sum >= p { sum - p } else { sum };
                a[start + 1] = if u >= v { u - v } else { u + p - v };
            }
        }
    }
}

/// Contiguous L1-friendly Ajtai key layout: `a_ntt1[(r * KAPPA + row) * RING_D + coeff]`!
/// Each ring block `r` is 4 KiB (`p1`) + 4 KiB (`p2`) = 8 KiB total, loaded ONCE across all K columns!
pub struct AjtaiKey {
    pub r_col: usize,
    pub t1: NttTables31,
    pub t2: NttTables31,
    pub a_ntt1: AlignedBuf<u32>,
    pub a_ntt2: AlignedBuf<u32>,
}

impl AjtaiKey {
    pub fn expand_from_seed(seed_domain: &[u8], r_col: usize) -> Self {
        let t1 = NttTables31::new(P1);
        let t2 = NttTables31::new(P2);
        assert!(r_col <= u32::MAX as usize / 2);
        const WIDTH: usize = KAPPA * RING_D;
        let total = r_col.checked_mul(WIDTH).expect("key size overflow");
        let mut a_ntt1 = AlignedBuf::<u32>::new_zeroed(total);
        let mut a_ntt2 = AlignedBuf::<u32>::new_zeroed(total);
        // Independent, non-overlapping slices. Prime 2 starts after *all*
        // rings of prime 1, regardless of the number of worker threads.
        let batch = r_col.div_ceil(12).max(1) * WIDTH;
        thread::scope(|scope| {
            for (prime, (table, dst)) in [(&t1, &mut a_ntt1), (&t2, &mut a_ntt2)]
                .into_iter()
                .enumerate()
            {
                for (idx, chunk) in dst.chunks_mut(batch).enumerate() {
                    scope.spawn(move || {
                        for (r, ring) in chunk.chunks_exact_mut(WIDTH).enumerate() {
                            let mut h = Hash::new(seed_domain);
                            h.put_u32((prime * r_col + idx * (batch / WIDTH) + r) as u32);
                            let mut buf = [0u8; WIDTH * 4];
                            let mut seek = 0;
                            let mut written = 0;
                            while written < WIDTH {
                                h.get(seek, &mut buf);
                                seek += buf.len() as u64;
                                for bytes in buf.chunks_exact(4) {
                                    let x =
                                        u32::from_le_bytes(bytes.try_into().unwrap()) & 0x7fff_ffff;
                                    if x < table.p {
                                        ring[written] = x;
                                        written += 1;
                                        if written == WIDTH {
                                            break;
                                        }
                                    }
                                }
                            }
                            for row in ring.chunks_exact_mut(RING_D) {
                                table.forward_ntt_neon(row.try_into().unwrap());
                            }
                        }
                    });
                }
            }
        });

        Self {
            r_col,
            t1,
            t2,
            a_ntt1,
            a_ntt2,
        }
    }

    /// Vectorized NEON 256-bit unpack via 16-entry nibble LUT (64 `vld1q_u32` + `vst1q_u32` ops).
    #[inline(always)]
    pub fn unpack_256_bits_neon(words8: &[u32], out: &mut [u32; RING_D]) {
        unsafe {
            let dst = out.as_mut_ptr();
            for w_idx in 0..8 {
                let w = if w_idx < words8.len() {
                    words8[w_idx]
                } else {
                    0
                };
                let base = w_idx * 32;
                for nib in 0..8 {
                    let v = ((w >> (nib * 4)) & 0xF) as usize;
                    let fv = vld1q_u32(NIBBLE_U32_LUT[v].as_ptr());
                    vst1q_u32(dst.add(base + nib * 4), fv);
                }
            }
        }
    }

    /// Cache-tiled outer-ring / inner-column NEON commitment:
    /// Partitions `r in 0..r_col` across threads on the OUTSIDE so each 8 KiB key block `a_ntt[r]`
    /// is loaded from DRAM ONCE into L1 cache and reused across all `k_cols` columns (`256x` less DRAM traffic!).
    pub fn commit_batch_neon(
        &self,
        w_u32: &[u32],
        n_u32_col: usize,
        k_cols: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        let nt = threads.max(1).min(self.r_col.max(1));
        let r_per_thread = (self.r_col + nt - 1) / nt;

        let partials: Vec<(Vec<[u32; KAPPA * RING_D]>, Vec<[u32; KAPPA * RING_D]>)> =
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for tid in 0..nt {
                    let r_start = tid * r_per_thread;
                    let r_end = (r_start + r_per_thread).min(self.r_col);
                    handles.push(s.spawn(move || {
                        let mut out1 = vec![[0u32; KAPPA * RING_D]; k_cols];
                        let mut out2 = vec![[0u32; KAPPA * RING_D]; k_cols];
                        if r_start >= r_end {
                            return (out1, out2);
                        }

                        // Stream each pair of 4 KiB key blocks across the full batch.
                        let col_slab = k_cols;
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; col_slab.min(k_cols)];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; col_slab.min(k_cols)];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut c_base = 0usize;
                        while c_base < k_cols {
                            let c_len = (k_cols - c_base).min(col_slab);
                            for c in 0..c_len {
                                acc1[c].fill(0);
                                acc2[c].fill(0);
                            }

                            let mut step_cnt = 0usize;
                            for r in r_start..r_end {
                                let a_off = r * KAPPA * RING_D;
                                let w_off = r * 8;
                                unsafe {
                                    let a1_blk = self.a_ntt1.as_ptr().add(a_off);
                                    let a2_blk = self.a_ntt2.as_ptr().add(a_off);

                                    for c in 0..c_len {
                                        let col = c_base + c;
                                        let col_base = col * n_u32_col;
                                        // Zero-extend only an incomplete final ring.
                                        let slice = if w_off < n_u32_col {
                                            let end = (w_off + 8).min(n_u32_col);
                                            &w_u32[col_base + w_off..col_base + end]
                                        } else {
                                            &[]
                                        };
                                        Self::unpack_256_bits_neon(slice, &mut buf1);
                                        buf2.copy_from_slice(&buf1);

                                        self.t1.forward_ntt_neon(&mut buf1);
                                        self.t2.forward_ntt_neon(&mut buf2);

                                        let ac1_ptr = acc1[c].as_mut_ptr();
                                        let ac2_ptr = acc2[c].as_mut_ptr();
                                        for idx in (0..(KAPPA * RING_D)).step_by(4) {
                                            let off_in_ring = idx & 255;
                                            let vw1 = vld1q_u32(buf1.as_ptr().add(off_in_ring));
                                            let va1 = vld1q_u32(a1_blk.add(idx));
                                            vst1q_u64(
                                                ac1_ptr.add(idx),
                                                vmlal_u32(
                                                    vld1q_u64(ac1_ptr.add(idx)),
                                                    vget_low_u32(va1),
                                                    vget_low_u32(vw1),
                                                ),
                                            );
                                            vst1q_u64(
                                                ac1_ptr.add(idx + 2),
                                                vmlal_u32(
                                                    vld1q_u64(ac1_ptr.add(idx + 2)),
                                                    vget_high_u32(va1),
                                                    vget_high_u32(vw1),
                                                ),
                                            );

                                            let vw2 = vld1q_u32(buf2.as_ptr().add(off_in_ring));
                                            let va2 = vld1q_u32(a2_blk.add(idx));
                                            vst1q_u64(
                                                ac2_ptr.add(idx),
                                                vmlal_u32(
                                                    vld1q_u64(ac2_ptr.add(idx)),
                                                    vget_low_u32(va2),
                                                    vget_low_u32(vw2),
                                                ),
                                            );
                                            vst1q_u64(
                                                ac2_ptr.add(idx + 2),
                                                vmlal_u32(
                                                    vld1q_u64(ac2_ptr.add(idx + 2)),
                                                    vget_high_u32(va2),
                                                    vget_high_u32(vw2),
                                                ),
                                            );
                                        }
                                    }
                                }
                                step_cnt += 1;
                                if step_cnt == 4 {
                                    for c in 0..c_len {
                                        for idx in 0..(KAPPA * RING_D) {
                                            acc1[c][idx] = reduce64_p1(acc1[c][idx]) as u64;
                                            acc2[c][idx] = reduce64_p2(acc2[c][idx]) as u64;
                                        }
                                    }
                                    step_cnt = 0;
                                }
                            }

                            for c in 0..c_len {
                                let col = c_base + c;
                                for idx in 0..(KAPPA * RING_D) {
                                    out1[col][idx] = reduce64_p1(acc1[c][idx]);
                                    out2[col][idx] = reduce64_p2(acc2[c][idx]);
                                }
                            }
                            c_base += c_len;
                        }
                        (out1, out2)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        let mut final_cms = vec![RnsCommitment::default(); k_cols];
        for (p1_vec, p2_vec) in partials {
            for col in 0..k_cols {
                let cm = &mut final_cms[col];
                for idx in 0..(KAPPA * RING_D) {
                    let s1 = cm.c1[idx] + p1_vec[col][idx];
                    cm.c1[idx] = if s1 >= P1 { s1 - P1 } else { s1 };
                    let s2 = cm.c2[idx] + p2_vec[col][idx];
                    cm.c2[idx] = if s2 >= P2 { s2 - P2 } else { s2 };
                }
            }
        }
        final_cms
    }

    /// Commit `tau1` signed `i16` folded witness columns in outer-ring / inner-column L1-tiled order (Verifier Check V4!).
    pub fn commit_i16_batch(
        &self,
        w_folded: &[i16],
        m_rows: usize,
        tau1: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        let nt = threads.max(1).min(self.r_col.max(1));
        let r_per_thread = (self.r_col + nt - 1) / nt;
        assert_eq!(w_folded.len(), m_rows.checked_mul(tau1).unwrap());
        let p1_i = P1 as i32;
        let p2_i = P2 as i32;

        let partials: Vec<(Vec<[u32; KAPPA * RING_D]>, Vec<[u32; KAPPA * RING_D]>)> =
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for tid in 0..nt {
                    let r_start = tid * r_per_thread;
                    let r_end = (r_start + r_per_thread).min(self.r_col);
                    handles.push(s.spawn(move || {
                        let mut out1 = vec![[0u32; KAPPA * RING_D]; tau1];
                        let mut out2 = vec![[0u32; KAPPA * RING_D]; tau1];
                        if r_start >= r_end {
                            return (out1, out2);
                        }
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; tau1];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; tau1];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut step_cnt = 0usize;
                        for r in r_start..r_end {
                            let a_off = r * KAPPA * RING_D;
                            let row_base = r * RING_D;
                            unsafe {
                                let a1_blk = self.a_ntt1.as_ptr().add(a_off);
                                let a2_blk = self.a_ntt2.as_ptr().add(a_off);

                                for j in 0..tau1 {
                                    for i in 0..RING_D {
                                        let v = if row_base + i < m_rows {
                                            w_folded[(row_base + i) * tau1 + j] as i32
                                        } else {
                                            0
                                        };
                                        buf1[i] = (if v >= 0 { v } else { v + p1_i }) as u32;
                                        buf2[i] = (if v >= 0 { v } else { v + p2_i }) as u32;
                                    }
                                    self.t1.forward_ntt_neon(&mut buf1);
                                    self.t2.forward_ntt_neon(&mut buf2);

                                    let ac1_ptr = acc1[j].as_mut_ptr();
                                    let ac2_ptr = acc2[j].as_mut_ptr();
                                    for idx in (0..(KAPPA * RING_D)).step_by(4) {
                                        let off_in_ring = idx & 255;
                                        let vw1 = vld1q_u32(buf1.as_ptr().add(off_in_ring));
                                        let va1 = vld1q_u32(a1_blk.add(idx));
                                        vst1q_u64(
                                            ac1_ptr.add(idx),
                                            vmlal_u32(
                                                vld1q_u64(ac1_ptr.add(idx)),
                                                vget_low_u32(va1),
                                                vget_low_u32(vw1),
                                            ),
                                        );
                                        vst1q_u64(
                                            ac1_ptr.add(idx + 2),
                                            vmlal_u32(
                                                vld1q_u64(ac1_ptr.add(idx + 2)),
                                                vget_high_u32(va1),
                                                vget_high_u32(vw1),
                                            ),
                                        );

                                        let vw2 = vld1q_u32(buf2.as_ptr().add(off_in_ring));
                                        let va2 = vld1q_u32(a2_blk.add(idx));
                                        vst1q_u64(
                                            ac2_ptr.add(idx),
                                            vmlal_u32(
                                                vld1q_u64(ac2_ptr.add(idx)),
                                                vget_low_u32(va2),
                                                vget_low_u32(vw2),
                                            ),
                                        );
                                        vst1q_u64(
                                            ac2_ptr.add(idx + 2),
                                            vmlal_u32(
                                                vld1q_u64(ac2_ptr.add(idx + 2)),
                                                vget_high_u32(va2),
                                                vget_high_u32(vw2),
                                            ),
                                        );
                                    }
                                }
                            }
                            step_cnt += 1;
                            if step_cnt == 4 {
                                for j in 0..tau1 {
                                    for idx in 0..(KAPPA * RING_D) {
                                        acc1[j][idx] = reduce64_p1(acc1[j][idx]) as u64;
                                        acc2[j][idx] = reduce64_p2(acc2[j][idx]) as u64;
                                    }
                                }
                                step_cnt = 0;
                            }
                        }
                        for j in 0..tau1 {
                            for idx in 0..(KAPPA * RING_D) {
                                out1[j][idx] = reduce64_p1(acc1[j][idx]);
                                out2[j][idx] = reduce64_p2(acc2[j][idx]);
                            }
                        }
                        (out1, out2)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        let mut out = vec![RnsCommitment::default(); tau1];
        for (p1_vec, p2_vec) in partials {
            for j in 0..tau1 {
                for idx in 0..(KAPPA * RING_D) {
                    let s1 = out[j].c1[idx] + p1_vec[j][idx];
                    out[j].c1[idx] = if s1 >= P1 { s1 - P1 } else { s1 };
                    let s2 = out[j].c2[idx] + p2_vec[j][idx];
                    out[j].c2[idx] = if s2 >= P2 { s2 - P2 } else { s2 };
                }
            }
        }
        out
    }

    pub fn commit_i128_col_prefix(&self, z_col: &[i128], max_rings: usize) -> RnsCommitment {
        let rings = max_rings.min(self.r_col);
        let mut acc1 = [0u64; KAPPA * RING_D];
        let mut acc2 = [0u64; KAPPA * RING_D];
        let mut buf1 = [0u32; RING_D];
        let mut buf2 = [0u32; RING_D];
        let p1_i = P1 as i128;
        let p2_i = P2 as i128;

        let mut step_cnt = 0usize;
        for r in 0..rings {
            let base = r * RING_D;
            for i in 0..RING_D {
                let v = if base + i < z_col.len() {
                    z_col[base + i]
                } else {
                    0
                };
                buf1[i] = v.rem_euclid(p1_i) as u32;
                buf2[i] = v.rem_euclid(p2_i) as u32;
            }
            self.t1.forward_ntt_neon(&mut buf1);
            self.t2.forward_ntt_neon(&mut buf2);

            let a_base = r * KAPPA * RING_D;
            for row in 0..KAPPA {
                let a_off = a_base + row * RING_D;
                let c_off = row * RING_D;
                for j in 0..RING_D {
                    acc1[c_off + j] += (self.a_ntt1[a_off + j] as u64) * (buf1[j] as u64);
                    acc2[c_off + j] += (self.a_ntt2[a_off + j] as u64) * (buf2[j] as u64);
                }
            }
            step_cnt += 1;
            if step_cnt == 4 {
                for idx in 0..(KAPPA * RING_D) {
                    acc1[idx] = reduce64_p1(acc1[idx]) as u64;
                    acc2[idx] = reduce64_p2(acc2[idx]) as u64;
                }
                step_cnt = 0;
            }
        }
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            out.c1[idx] = reduce64_p1(acc1[idx]);
            out.c2[idx] = reduce64_p2(acc2[idx]);
        }
        out
    }

    pub fn linear_comb_commitments(cm: &[RnsCommitment], alpha_col: &[i64]) -> RnsCommitment {
        assert_eq!(cm.len(), alpha_col.len());
        let p1 = P1 as i128;
        let p2 = P2 as i128;
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            let mut s1 = 0i128;
            let mut s2 = 0i128;
            for a in 0..cm.len() {
                let c = alpha_col[a] as i128;
                s1 += (cm[a].c1[idx] as i128) * c;
                s2 += (cm[a].c2[idx] as i128) * c;
            }
            out.c1[idx] = s1.rem_euclid(p1) as u32;
            out.c2[idx] = s2.rem_euclid(p2) as u32;
        }
        out
    }
}
