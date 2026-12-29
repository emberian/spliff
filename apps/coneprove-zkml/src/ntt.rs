//! Profile B4 Module-SIS + Module-LWE Hiding Ajtai Commitment over `R_q = Z_q[X]/(X^256 + 1)`:
//!   - Two 31-bit NTT primes `p1 = 2147483137`, `p2 = 2147478017` (`p_u = 1 mod 512`, `q = p1*p2 ≈ 2^62.00`),
//!   - Rank `kappa = 4` (`n_SIS = 1024`).
//!   - `BLIND_RINGS = 5` (`1,280` short coordinates) for blinded commitments,
//!   - Cache-optimal L1-contiguous key layout `[(r * KAPPA + row) * 256 + coeff]` with outer-`r`-block /
//!     inner-`col in 0..K` multi-threaded ARM64 NEON NTT loop so each 8 KiB key block is loaded ONCE from DRAM!

use std::arch::aarch64::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::aligned::AlignedBuf;
use crate::transcript::{FastPrg, Transcript};

pub const RING_D: usize = 256;
pub const KAPPA: usize = 4;
pub const BLIND_RINGS: usize = 5;
pub const BLIND_LEN: usize = BLIND_RINGS * RING_D; // 1280 short ints -> MLWE_{4,5,q} hiding
pub const P1: u32 = 2_147_483_137; // 2^31 - 511, 1 mod 512
pub const P2: u32 = 2_147_478_017; // 2^31 - 5631, 1 mod 512
pub const Q_CRT: i128 = (P1 as i128) * (P2 as i128);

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

impl RnsCommitment {
    #[inline]
    pub fn add_mod(&self, other: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..(KAPPA * RING_D) {
            let s1 = self.c1[i] + other.c1[i];
            out.c1[i] = if s1 >= P1 { s1 - P1 } else { s1 };
            let s2 = self.c2[i] + other.c2[i];
            out.c2[i] = if s2 >= P2 { s2 - P2 } else { s2 };
        }
        out
    }

    #[inline]
    pub fn add_assign_mod(&mut self, other: &Self) {
        for i in 0..(KAPPA * RING_D) {
            let s1 = self.c1[i] + other.c1[i];
            self.c1[i] = if s1 >= P1 { s1 - P1 } else { s1 };
            let s2 = self.c2[i] + other.c2[i];
            self.c2[i] = if s2 >= P2 { s2 - P2 } else { s2 };
        }
    }

    #[inline]
    pub fn scale_mod(&self, scalar: i64) -> Self {
        let p1 = P1 as i128;
        let p2 = P2 as i128;
        let c1_s = (scalar as i128).rem_euclid(p1);
        let c2_s = (scalar as i128).rem_euclid(p2);
        let mut out = Self::default();
        for i in 0..(KAPPA * RING_D) {
            out.c1[i] = (((self.c1[i] as i128) * c1_s) % p1) as u32;
            out.c2[i] = (((self.c2[i] as i128) * c2_s) % p2) as u32;
        }
        out
    }

    pub fn absorb_into(&self, tr: &mut Transcript) {
        tr.absorb_u32_slice(&self.c1);
        tr.absorb_u32_slice(&self.c2);
    }

    /// Packed wire size in bytes: 2048 residues * 31 bits = 7,936 bytes (or 8,192 bytes unpacked u32).
    pub const fn packed_bytes() -> usize {
        (2 * KAPPA * RING_D * 31 + 7) / 8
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
        Self { p, zeta, zeta_shoup }
    }

    #[inline(always)]
    pub fn mul_twiddle(&self, x: u32, k: usize) -> u32 {
        let w = self.zeta[k];
        let ws = self.zeta_shoup[k];
        let q = (((x as u64) * (ws as u64)) >> 32) as u32;
        let t = x.wrapping_mul(w).wrapping_sub(q.wrapping_mul(self.p));
        if t >= self.p { t - self.p } else { t }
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
                        let ge_t = vcgeq_u32(t, vp);
                        let v = vbslq_u32(ge_t, vsubq_u32(t, vp), t);

                        let sum = vaddq_u32(u, v);
                        let ge_s = vcgeq_u32(sum, vp);
                        let out0 = vbslq_u32(ge_s, vsubq_u32(sum, vp), sum);

                        let ge_uv = vcgeq_u32(u, v);
                        let diff_pos = vsubq_u32(u, v);
                        let diff_neg = vsubq_u32(vaddq_u32(u, vp), v);
                        let out1 = vbslq_u32(ge_uv, diff_pos, diff_neg);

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

/// Seed-expanded Ajtai + MLWE-Blinding Key with L1-contiguous block layout `[(r * KAPPA + row) * 256 + coeff]`.
pub struct AjtaiKey {
    pub r_col: usize,
    pub t1: NttTables31,
    pub t2: NttTables31,
    pub a_ntt1: AlignedBuf<u32>,
    pub a_ntt2: AlignedBuf<u32>,
    pub blind_ntt1: Vec<u32>, // [BLIND_RINGS * KAPPA * RING_D]
    pub blind_ntt2: Vec<u32>,
}

impl AjtaiKey {
    pub fn expand_from_seed(seed_domain: &[u8], r_col: usize) -> Self {
        let t1 = NttTables31::new(P1);
        let t2 = NttTables31::new(P2);
        let total = r_col * KAPPA * RING_D;
        let mut a_ntt1 = AlignedBuf::<u32>::new_zeroed(total);
        let mut a_ntt2 = AlignedBuf::<u32>::new_zeroed(total);

        let n_threads = 12usize.min(r_col.max(1));
        let next_r = AtomicUsize::new(0);
        let s1_ptr = a_ntt1.as_mut_ptr() as usize;
        let s2_ptr = a_ntt2.as_mut_ptr() as usize;

        thread::scope(|s| {
            for _ in 0..n_threads {
                let nr = &next_r;
                s.spawn(move || {
                    loop {
                        let r_base = nr.fetch_add(64, Ordering::Relaxed);
                        if r_base >= r_col {
                            break;
                        }
                        let r_end = (r_base + 64).min(r_col);
                        for r in r_base..r_end {
                            let mut prg = FastPrg::from_domain(seed_domain, r as u64);
                            for row in 0..KAPPA {
                                let off = (r * KAPPA + row) * RING_D;
                                for i in 0..RING_D {
                                    let u = prg.next_u64();
                                    let v1 = ((u as u32) & 0x7FFF_FFFF) % P1;
                                    let v2 = (((u >> 32) as u32) & 0x7FFF_FFFF) % P2;
                                    unsafe {
                                        *(s1_ptr as *mut u32).add(off + i) = v1;
                                        *(s2_ptr as *mut u32).add(off + i) = v2;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut blind_ntt1 = vec![0u32; BLIND_RINGS * KAPPA * RING_D];
        let mut blind_ntt2 = vec![0u32; BLIND_RINGS * KAPPA * RING_D];
        for b in 0..BLIND_RINGS {
            let mut prg = FastPrg::from_domain(seed_domain, (0xB11D_0000_0000_0000u64) | (b as u64));
            for row in 0..KAPPA {
                let off = (b * KAPPA + row) * RING_D;
                for i in 0..RING_D {
                    let u = prg.next_u64();
                    blind_ntt1[off + i] = ((u as u32) & 0x7FFF_FFFF) % P1;
                    blind_ntt2[off + i] = (((u >> 32) as u32) & 0x7FFF_FFFF) % P2;
                }
            }
        }

        Self {
            r_col,
            t1,
            t2,
            a_ntt1,
            a_ntt2,
            blind_ntt1,
            blind_ntt2,
        }
    }

    #[inline(always)]
    pub fn unpack_256_bits(words8: &[u32], out: &mut [u32; RING_D]) {
        for w_idx in 0..8 {
            let w = if w_idx < words8.len() { words8[w_idx] } else { 0 };
            let base = w_idx * 32;
            for b in 0..32 {
                out[base + b] = (w >> b) & 1;
            }
        }
    }

    #[inline]
    unsafe fn mac_ring_neon(
        a1_ring: *const u32,
        a2_ring: *const u32,
        buf1: &[u32; RING_D],
        buf2: &[u32; RING_D],
        acc1: &mut [u64; KAPPA * RING_D],
        acc2: &mut [u64; KAPPA * RING_D],
    ) {
        for row in 0..KAPPA {
            let a1_ptr = a1_ring.add(row * RING_D);
            let a2_ptr = a2_ring.add(row * RING_D);
            let ac1_ptr = acc1.as_mut_ptr().add(row * RING_D);
            let ac2_ptr = acc2.as_mut_ptr().add(row * RING_D);
            for j in (0..RING_D).step_by(4) {
                let va1 = vld1q_u32(a1_ptr.add(j));
                let vw1 = vld1q_u32(buf1.as_ptr().add(j));
                vst1q_u64(
                    ac1_ptr.add(j),
                    vmlal_u32(vld1q_u64(ac1_ptr.add(j)), vget_low_u32(va1), vget_low_u32(vw1)),
                );
                vst1q_u64(
                    ac1_ptr.add(j + 2),
                    vmlal_u32(vld1q_u64(ac1_ptr.add(j + 2)), vget_high_u32(va1), vget_high_u32(vw1)),
                );

                let va2 = vld1q_u32(a2_ptr.add(j));
                let vw2 = vld1q_u32(buf2.as_ptr().add(j));
                vst1q_u64(
                    ac2_ptr.add(j),
                    vmlal_u32(vld1q_u64(ac2_ptr.add(j)), vget_low_u32(va2), vget_low_u32(vw2)),
                );
                vst1q_u64(
                    ac2_ptr.add(j + 2),
                    vmlal_u32(vld1q_u64(ac2_ptr.add(j + 2)), vget_high_u32(va2), vget_high_u32(vw2)),
                );
            }
        }
    }

    /// Cache-optimal multi-column binary commitment:
    /// Outer parallel partition over `r` ring blocks across threads, inner loop over `col in 0..k_cols`,
    /// so each 8 KiB AjtaiKey block is loaded from DRAM ONCE across all `K` columns!
    pub fn commit_batch_binary_l2_tiled(
        &self,
        w_u32: &[u32],
        n_u32_col: usize,
        k_cols: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        let active_rings = ((n_u32_col + 7) / 8).min(self.r_col).max(1);
        let nt = threads.max(1).min(active_rings);
        let rings_per_t = (active_rings + nt - 1) / nt;

        let mut thread_partials = vec![vec![RnsCommitment::default(); k_cols]; nt];

        thread::scope(|s| {
            for (t_idx, part_out) in thread_partials.iter_mut().enumerate() {
                let r_start = t_idx * rings_per_t;
                let r_end = (r_start + rings_per_t).min(active_rings);
                s.spawn(move || {
                    if r_start >= r_end {
                        return;
                    }
                    // Tile columns in groups of 32 so accumulators stay 100% L2-resident (512 KiB)!
                    const COL_TILE: usize = 32;
                    let mut col_base = 0usize;
                    while col_base < k_cols {
                        let c_len = (k_cols - col_base).min(COL_TILE);
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut step_cnt = 0usize;
                        for r in r_start..r_end {
                            let w_off = r * 8;
                            let a_off = r * KAPPA * RING_D;
                            let a1_ring = unsafe { self.a_ntt1.as_ptr().add(a_off) };
                            let a2_ring = unsafe { self.a_ntt2.as_ptr().add(a_off) };

                            for c_local in 0..c_len {
                                let col = col_base + c_local;
                                let col_base_u32 = col * n_u32_col;
                                let slice = if w_off < n_u32_col {
                                    let end = (w_off + 8).min(n_u32_col);
                                    &w_u32[col_base_u32 + w_off..col_base_u32 + end]
                                } else {
                                    &[]
                                };
                                Self::unpack_256_bits(slice, &mut buf1);
                                buf2.copy_from_slice(&buf1);
                                self.t1.forward_ntt_neon(&mut buf1);
                                self.t2.forward_ntt_neon(&mut buf2);

                                unsafe {
                                    Self::mac_ring_neon(
                                        a1_ring,
                                        a2_ring,
                                        &buf1,
                                        &buf2,
                                        &mut acc1[c_local],
                                        &mut acc2[c_local],
                                    );
                                }
                            }
                            step_cnt += 1;
                            if step_cnt == 4 {
                                for c_local in 0..c_len {
                                    for idx in 0..(KAPPA * RING_D) {
                                        acc1[c_local][idx] %= P1 as u64;
                                        acc2[c_local][idx] %= P2 as u64;
                                    }
                                }
                                step_cnt = 0;
                            }
                        }

                        for c_local in 0..c_len {
                            let cm = &mut part_out[col_base + c_local];
                            for idx in 0..(KAPPA * RING_D) {
                                cm.c1[idx] = (acc1[c_local][idx] % (P1 as u64)) as u32;
                                cm.c2[idx] = (acc2[c_local][idx] % (P2 as u64)) as u32;
                            }
                        }
                        col_base += c_len;
                    }
                });
            }
        });

        let mut out = vec![RnsCommitment::default(); k_cols];
        for part in &thread_partials {
            for col in 0..k_cols {
                out[col].add_assign_mod(&part[col]);
            }
        }
        out
    }

    /// Commit `A_blind * r_blind mod (p1, p2)` for an `i64` blinding vector of length `BLIND_LEN = 1280`.
    pub fn commit_blinding(&self, r_blind: &[i64]) -> RnsCommitment {
        assert_eq!(r_blind.len(), BLIND_LEN);
        let mut acc1 = [0u64; KAPPA * RING_D];
        let mut acc2 = [0u64; KAPPA * RING_D];
        let mut buf1 = [0u32; RING_D];
        let mut buf2 = [0u32; RING_D];
        let p1_i = P1 as i128;
        let p2_i = P2 as i128;

        for b in 0..BLIND_RINGS {
            let base = b * RING_D;
            for i in 0..RING_D {
                let v = r_blind[base + i] as i128;
                buf1[i] = v.rem_euclid(p1_i) as u32;
                buf2[i] = v.rem_euclid(p2_i) as u32;
            }
            self.t1.forward_ntt_neon(&mut buf1);
            self.t2.forward_ntt_neon(&mut buf2);
            let a_off = b * KAPPA * RING_D;
            unsafe {
                Self::mac_ring_neon(
                    self.blind_ntt1.as_ptr().add(a_off),
                    self.blind_ntt2.as_ptr().add(a_off),
                    &buf1,
                    &buf2,
                    &mut acc1,
                    &mut acc2,
                );
            }
            if b == 3 {
                for idx in 0..(KAPPA * RING_D) {
                    acc1[idx] %= P1 as u64;
                    acc2[idx] %= P2 as u64;
                }
            }
        }

        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            out.c1[idx] = (acc1[idx] % (P1 as u64)) as u32;
            out.c2[idx] = (acc2[idx] % (P2 as u64)) as u32;
        }
        out
    }

    /// Commit a signed `i16` column `z_col` (length `<= r_col * 256`).
    pub fn commit_i16_col(&self, z_col: &[i16]) -> RnsCommitment {
        let active_rings = ((z_col.len() + RING_D - 1) / RING_D).min(self.r_col);
        let mut acc1 = [0u64; KAPPA * RING_D];
        let mut acc2 = [0u64; KAPPA * RING_D];
        let mut buf1 = [0u32; RING_D];
        let mut buf2 = [0u32; RING_D];
        let p1_i = P1 as i64;
        let p2_i = P2 as i64;

        let mut step_cnt = 0usize;
        for r in 0..active_rings {
            let base = r * RING_D;
            let a_off = r * KAPPA * RING_D;
            for i in 0..RING_D {
                let v = if base + i < z_col.len() { z_col[base + i] as i64 } else { 0 };
                buf1[i] = (if v >= 0 { v } else { v + p1_i }) as u32;
                buf2[i] = (if v >= 0 { v } else { v + p2_i }) as u32;
            }
            self.t1.forward_ntt_neon(&mut buf1);
            self.t2.forward_ntt_neon(&mut buf2);
            unsafe {
                Self::mac_ring_neon(
                    self.a_ntt1.as_ptr().add(a_off),
                    self.a_ntt2.as_ptr().add(a_off),
                    &buf1,
                    &buf2,
                    &mut acc1,
                    &mut acc2,
                );
            }
            step_cnt += 1;
            if step_cnt == 4 {
                for idx in 0..(KAPPA * RING_D) {
                    acc1[idx] %= P1 as u64;
                    acc2[idx] %= P2 as u64;
                }
                step_cnt = 0;
            }
        }
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            out.c1[idx] = (acc1[idx] % (P1 as u64)) as u32;
            out.c2[idx] = (acc2[idx] % (P2 as u64)) as u32;
        }
        out
    }

    /// Commit a signed `i128` column `z_col` (with optional `r_blind` for MLWE hiding, zero `i64` truncation!).
    pub fn commit_i128_col(&self, z_col: &[i128], r_blind: Option<&[i128]>) -> RnsCommitment {
        let active_rings = ((z_col.len() + RING_D - 1) / RING_D).min(self.r_col);
        let mut acc1 = [0u64; KAPPA * RING_D];
        let mut acc2 = [0u64; KAPPA * RING_D];
        let mut buf1 = [0u32; RING_D];
        let mut buf2 = [0u32; RING_D];
        let p1_i = P1 as i128;
        let p2_i = P2 as i128;

        let mut step_cnt = 0usize;
        for r in 0..active_rings {
            let base = r * RING_D;
            let a_off = r * KAPPA * RING_D;
            for i in 0..RING_D {
                let v = if base + i < z_col.len() { z_col[base + i] } else { 0 };
                buf1[i] = v.rem_euclid(p1_i) as u32;
                buf2[i] = v.rem_euclid(p2_i) as u32;
            }
            self.t1.forward_ntt_neon(&mut buf1);
            self.t2.forward_ntt_neon(&mut buf2);
            unsafe {
                Self::mac_ring_neon(
                    self.a_ntt1.as_ptr().add(a_off),
                    self.a_ntt2.as_ptr().add(a_off),
                    &buf1,
                    &buf2,
                    &mut acc1,
                    &mut acc2,
                );
            }
            step_cnt += 1;
            if step_cnt == 4 {
                for idx in 0..(KAPPA * RING_D) {
                    acc1[idx] %= P1 as u64;
                    acc2[idx] %= P2 as u64;
                }
                step_cnt = 0;
            }
        }
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            out.c1[idx] = (acc1[idx] % (P1 as u64)) as u32;
            out.c2[idx] = (acc2[idx] % (P2 as u64)) as u32;
        }
        if let Some(rb) = r_blind {
            assert_eq!(rb.len(), BLIND_LEN);
            let mut acc_b1 = [0u64; KAPPA * RING_D];
            let mut acc_b2 = [0u64; KAPPA * RING_D];
            for b in 0..BLIND_RINGS {
                let base = b * RING_D;
                for i in 0..RING_D {
                    buf1[i] = rb[base + i].rem_euclid(p1_i) as u32;
                    buf2[i] = rb[base + i].rem_euclid(p2_i) as u32;
                }
                self.t1.forward_ntt_neon(&mut buf1);
                self.t2.forward_ntt_neon(&mut buf2);
                let a_off = b * KAPPA * RING_D;
                unsafe {
                    Self::mac_ring_neon(
                        self.blind_ntt1.as_ptr().add(a_off),
                        self.blind_ntt2.as_ptr().add(a_off),
                        &buf1,
                        &buf2,
                        &mut acc_b1,
                        &mut acc_b2,
                    );
                }
                if b == 3 {
                    for idx in 0..(KAPPA * RING_D) {
                        acc_b1[idx] %= P1 as u64;
                        acc_b2[idx] %= P2 as u64;
                    }
                }
            }
            let mut b_cm = RnsCommitment::default();
            for idx in 0..(KAPPA * RING_D) {
                b_cm.c1[idx] = (acc_b1[idx] % (P1 as u64)) as u32;
                b_cm.c2[idx] = (acc_b2[idx] % (P2 as u64)) as u32;
            }
            out.add_assign_mod(&b_cm);
        }
        out
    }

    /// Commit a signed `i64` column `z_col` (with optional `r_blind` for MLWE hiding!).
    pub fn commit_i64_col(&self, z_col: &[i64], r_blind: Option<&[i64]>) -> RnsCommitment {
        let active_rings = ((z_col.len() + RING_D - 1) / RING_D).min(self.r_col);
        let mut acc1 = [0u64; KAPPA * RING_D];
        let mut acc2 = [0u64; KAPPA * RING_D];
        let mut buf1 = [0u32; RING_D];
        let mut buf2 = [0u32; RING_D];
        let p1_i = P1 as i128;
        let p2_i = P2 as i128;

        let mut step_cnt = 0usize;
        for r in 0..active_rings {
            let base = r * RING_D;
            let a_off = r * KAPPA * RING_D;
            for i in 0..RING_D {
                let v = if base + i < z_col.len() { z_col[base + i] as i128 } else { 0 };
                buf1[i] = v.rem_euclid(p1_i) as u32;
                buf2[i] = v.rem_euclid(p2_i) as u32;
            }
            self.t1.forward_ntt_neon(&mut buf1);
            self.t2.forward_ntt_neon(&mut buf2);
            unsafe {
                Self::mac_ring_neon(
                    self.a_ntt1.as_ptr().add(a_off),
                    self.a_ntt2.as_ptr().add(a_off),
                    &buf1,
                    &buf2,
                    &mut acc1,
                    &mut acc2,
                );
            }
            step_cnt += 1;
            if step_cnt == 4 {
                for idx in 0..(KAPPA * RING_D) {
                    acc1[idx] %= P1 as u64;
                    acc2[idx] %= P2 as u64;
                }
                step_cnt = 0;
            }
        }
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            out.c1[idx] = (acc1[idx] % (P1 as u64)) as u32;
            out.c2[idx] = (acc2[idx] % (P2 as u64)) as u32;
        }
        if let Some(rb) = r_blind {
            let b_cm = self.commit_blinding(rb);
            out.add_assign_mod(&b_cm);
        }
        out
    }

    /// Cache-optimal L2-tiled commitment for `n_cols` unblinded signed `i64` columns (`[n_cols][col_len]`):
    /// Outer parallel partition over `r` ring blocks across all 12 threads, inner loop over `col`,
    /// so each `AjtaiKey` block is loaded ONCE across all `n_cols` columns!
    pub fn commit_matrix_i64_cols_no_blind(
        &self,
        cols_colmajor: &[i64],
        col_len: usize,
        n_cols: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        assert_eq!(cols_colmajor.len(), col_len * n_cols);
        if n_cols == 0 {
            return Vec::new();
        }
        let active_rings = ((col_len + RING_D - 1) / RING_D).min(self.r_col).max(1);
        let nt = threads.max(1).min(active_rings);
        let rings_per_t = (active_rings + nt - 1) / nt;

        let mut thread_partials = vec![vec![RnsCommitment::default(); n_cols]; nt];

        thread::scope(|s| {
            for (t_idx, part_out) in thread_partials.iter_mut().enumerate() {
                let r_start = t_idx * rings_per_t;
                let r_end = (r_start + rings_per_t).min(active_rings);
                s.spawn(move || {
                    if r_start >= r_end {
                        return;
                    }
                    const COL_TILE: usize = 32;
                    let p1_i = P1 as i128;
                    let p2_i = P2 as i128;
                    let mut col_base = 0usize;
                    while col_base < n_cols {
                        let c_len = (n_cols - col_base).min(COL_TILE);
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut step_cnt = 0usize;
                        for r in r_start..r_end {
                            let row_off = r * RING_D;
                            let a_off = r * KAPPA * RING_D;
                            let a1_ring = unsafe { self.a_ntt1.as_ptr().add(a_off) };
                            let a2_ring = unsafe { self.a_ntt2.as_ptr().add(a_off) };

                            for c_local in 0..c_len {
                                let col = col_base + c_local;
                                let c_off = col * col_len;
                                for i in 0..RING_D {
                                    let v = if row_off + i < col_len {
                                        cols_colmajor[c_off + row_off + i] as i128
                                    } else {
                                        0
                                    };
                                    buf1[i] = v.rem_euclid(p1_i) as u32;
                                    buf2[i] = v.rem_euclid(p2_i) as u32;
                                }
                                self.t1.forward_ntt_neon(&mut buf1);
                                self.t2.forward_ntt_neon(&mut buf2);
                                unsafe {
                                    Self::mac_ring_neon(
                                        a1_ring,
                                        a2_ring,
                                        &buf1,
                                        &buf2,
                                        &mut acc1[c_local],
                                        &mut acc2[c_local],
                                    );
                                }
                            }
                            step_cnt += 1;
                            if step_cnt == 4 {
                                for c_local in 0..c_len {
                                    for idx in 0..(KAPPA * RING_D) {
                                        acc1[c_local][idx] %= P1 as u64;
                                        acc2[c_local][idx] %= P2 as u64;
                                    }
                                }
                                step_cnt = 0;
                            }
                        }
                        for c_local in 0..c_len {
                            let cm = &mut part_out[col_base + c_local];
                            for idx in 0..(KAPPA * RING_D) {
                                cm.c1[idx] = (acc1[c_local][idx] % (P1 as u64)) as u32;
                                cm.c2[idx] = (acc2[c_local][idx] % (P2 as u64)) as u32;
                            }
                        }
                        col_base += c_len;
                    }
                });
            }
        });

        let mut out = vec![RnsCommitment::default(); n_cols];
        for part in &thread_partials {
            for col in 0..n_cols {
                out[col].add_assign_mod(&part[col]);
            }
        }
        out
    }

    /// Cache-optimal L2-tiled commitment for `n_cols` signed `i128` columns (`[n_cols][col_len]`) with optional `i128` blinds!
    pub fn commit_matrix_i128_cols(
        &self,
        cols_colmajor: &[i128],
        col_len: usize,
        n_cols: usize,
        blinds: Option<&[i128]>,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        assert_eq!(cols_colmajor.len(), col_len * n_cols);
        if n_cols == 0 {
            return Vec::new();
        }
        let active_rings = ((col_len + RING_D - 1) / RING_D).min(self.r_col).max(1);
        let nt = threads.max(1).min(active_rings);
        let rings_per_t = (active_rings + nt - 1) / nt;

        let mut thread_partials = vec![vec![RnsCommitment::default(); n_cols]; nt];
        let p1_i = P1 as i128;
        let p2_i = P2 as i128;

        thread::scope(|s| {
            for (t_idx, part_out) in thread_partials.iter_mut().enumerate() {
                let r_start = t_idx * rings_per_t;
                let r_end = (r_start + rings_per_t).min(active_rings);
                s.spawn(move || {
                    if r_start >= r_end {
                        return;
                    }
                    let mut acc1 = vec![[0u64; KAPPA * RING_D]; n_cols];
                    let mut acc2 = vec![[0u64; KAPPA * RING_D]; n_cols];
                    let mut buf1 = [0u32; RING_D];
                    let mut buf2 = [0u32; RING_D];

                    let mut step_cnt = 0usize;
                    for r in r_start..r_end {
                        let row_off = r * RING_D;
                        let a_off = r * KAPPA * RING_D;
                        let a1_ring = unsafe { self.a_ntt1.as_ptr().add(a_off) };
                        let a2_ring = unsafe { self.a_ntt2.as_ptr().add(a_off) };

                        for col in 0..n_cols {
                            let c_off = col * col_len;
                            for i in 0..RING_D {
                                let v = if row_off + i < col_len {
                                    cols_colmajor[c_off + row_off + i]
                                } else {
                                    0
                                };
                                buf1[i] = v.rem_euclid(p1_i) as u32;
                                buf2[i] = v.rem_euclid(p2_i) as u32;
                            }
                            self.t1.forward_ntt_neon(&mut buf1);
                            self.t2.forward_ntt_neon(&mut buf2);
                            unsafe {
                                Self::mac_ring_neon(
                                    a1_ring,
                                    a2_ring,
                                    &buf1,
                                    &buf2,
                                    &mut acc1[col],
                                    &mut acc2[col],
                                );
                            }
                        }
                        step_cnt += 1;
                        if step_cnt == 4 {
                            for col in 0..n_cols {
                                for idx in 0..(KAPPA * RING_D) {
                                    acc1[col][idx] %= P1 as u64;
                                    acc2[col][idx] %= P2 as u64;
                                }
                            }
                            step_cnt = 0;
                        }
                    }
                    for col in 0..n_cols {
                        for idx in 0..(KAPPA * RING_D) {
                            part_out[col].c1[idx] = (acc1[col][idx] % (P1 as u64)) as u32;
                            part_out[col].c2[idx] = (acc2[col][idx] % (P2 as u64)) as u32;
                        }
                    }
                });
            }
        });

        let mut out = vec![RnsCommitment::default(); n_cols];
        for part in &thread_partials {
            for col in 0..n_cols {
                out[col].add_assign_mod(&part[col]);
            }
        }

        if let Some(rb_all) = blinds {
            assert_eq!(rb_all.len(), n_cols * BLIND_LEN);
            for col in 0..n_cols {
                let rb = &rb_all[col * BLIND_LEN..(col + 1) * BLIND_LEN];
                let mut acc_b1 = [0u64; KAPPA * RING_D];
                let mut acc_b2 = [0u64; KAPPA * RING_D];
                let mut buf1 = [0u32; RING_D];
                let mut buf2 = [0u32; RING_D];
                for b in 0..BLIND_RINGS {
                    let base = b * RING_D;
                    for i in 0..RING_D {
                        buf1[i] = rb[base + i].rem_euclid(p1_i) as u32;
                        buf2[i] = rb[base + i].rem_euclid(p2_i) as u32;
                    }
                    self.t1.forward_ntt_neon(&mut buf1);
                    self.t2.forward_ntt_neon(&mut buf2);
                    let a_off = b * KAPPA * RING_D;
                    unsafe {
                        Self::mac_ring_neon(
                            self.blind_ntt1.as_ptr().add(a_off),
                            self.blind_ntt2.as_ptr().add(a_off),
                            &buf1,
                            &buf2,
                            &mut acc_b1,
                            &mut acc_b2,
                        );
                    }
                    if b == 3 {
                        for idx in 0..(KAPPA * RING_D) {
                            acc_b1[idx] %= P1 as u64;
                            acc_b2[idx] %= P2 as u64;
                        }
                    }
                }
                let mut b_cm = RnsCommitment::default();
                for idx in 0..(KAPPA * RING_D) {
                    b_cm.c1[idx] = (acc_b1[idx] % (P1 as u64)) as u32;
                    b_cm.c2[idx] = (acc_b2[idx] % (P2 as u64)) as u32;
                }
                out[col].add_assign_mod(&b_cm);
            }
        }
        out
    }

    /// Cache-optimal L2-tiled commitment for `n_cols` signed `i8` columns (e.g. `W^T` `[d_in x d_out]` or `X` `[d_in x B_tok]`),
    /// each blinded by an optional column of `blinds` (`[n_cols][BLIND_LEN]`)!
    pub fn commit_matrix_i8_cols(
        &self,
        cols_colmajor: &[i8],
        col_len: usize,
        n_cols: usize,
        blinds: Option<&[i64]>,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        assert_eq!(cols_colmajor.len(), col_len * n_cols);
        let active_rings = ((col_len + RING_D - 1) / RING_D).min(self.r_col).max(1);
        let nt = threads.max(1).min(active_rings);
        let rings_per_t = (active_rings + nt - 1) / nt;

        let mut thread_partials = vec![vec![RnsCommitment::default(); n_cols]; nt];

        thread::scope(|s| {
            for (t_idx, part_out) in thread_partials.iter_mut().enumerate() {
                let r_start = t_idx * rings_per_t;
                let r_end = (r_start + rings_per_t).min(active_rings);
                s.spawn(move || {
                    if r_start >= r_end {
                        return;
                    }
                    const COL_TILE: usize = 32;
                    let p1_i = P1 as i32;
                    let p2_i = P2 as i32;
                    let mut col_base = 0usize;
                    while col_base < n_cols {
                        let c_len = (n_cols - col_base).min(COL_TILE);
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut step_cnt = 0usize;
                        for r in r_start..r_end {
                            let row_off = r * RING_D;
                            let a_off = r * KAPPA * RING_D;
                            let a1_ring = unsafe { self.a_ntt1.as_ptr().add(a_off) };
                            let a2_ring = unsafe { self.a_ntt2.as_ptr().add(a_off) };

                            for c_local in 0..c_len {
                                let col = col_base + c_local;
                                let c_off = col * col_len;
                                for i in 0..RING_D {
                                    let v = if row_off + i < col_len {
                                        cols_colmajor[c_off + row_off + i] as i32
                                    } else {
                                        0
                                    };
                                    buf1[i] = (if v >= 0 { v } else { v + p1_i }) as u32;
                                    buf2[i] = (if v >= 0 { v } else { v + p2_i }) as u32;
                                }
                                self.t1.forward_ntt_neon(&mut buf1);
                                self.t2.forward_ntt_neon(&mut buf2);
                                unsafe {
                                    Self::mac_ring_neon(
                                        a1_ring,
                                        a2_ring,
                                        &buf1,
                                        &buf2,
                                        &mut acc1[c_local],
                                        &mut acc2[c_local],
                                    );
                                }
                            }
                            step_cnt += 1;
                            if step_cnt == 4 {
                                for c_local in 0..c_len {
                                    for idx in 0..(KAPPA * RING_D) {
                                        acc1[c_local][idx] %= P1 as u64;
                                        acc2[c_local][idx] %= P2 as u64;
                                    }
                                }
                                step_cnt = 0;
                            }
                        }
                        for c_local in 0..c_len {
                            let cm = &mut part_out[col_base + c_local];
                            for idx in 0..(KAPPA * RING_D) {
                                cm.c1[idx] = (acc1[c_local][idx] % (P1 as u64)) as u32;
                                cm.c2[idx] = (acc2[c_local][idx] % (P2 as u64)) as u32;
                            }
                        }
                        col_base += c_len;
                    }
                });
            }
        });

        let mut out = vec![RnsCommitment::default(); n_cols];
        for part in &thread_partials {
            for col in 0..n_cols {
                out[col].add_assign_mod(&part[col]);
            }
        }

        if let Some(bl) = blinds {
            assert_eq!(bl.len(), n_cols * BLIND_LEN);
            let out_ptr = out.as_mut_ptr() as usize;
            let next_c = AtomicUsize::new(0);
            let nt_b = threads.max(1).min(n_cols);
            thread::scope(|s| {
                for _ in 0..nt_b {
                    let nc = &next_c;
                    s.spawn(move || {
                        loop {
                            let col = nc.fetch_add(16, Ordering::Relaxed);
                            if col >= n_cols {
                                break;
                            }
                            let end = (col + 16).min(n_cols);
                            for c in col..end {
                                let b_cm = self.commit_blinding(&bl[c * BLIND_LEN..(c + 1) * BLIND_LEN]);
                                unsafe {
                                    (*(out_ptr as *mut RnsCommitment).add(c)).add_assign_mod(&b_cm);
                                }
                            }
                        }
                    });
                }
            });
        }
        out
    }

    /// Cache-optimal L2-tiled commitment for `n_cols` signed `i32` columns (e.g. raw `Y = W X` `[d_out x B_tok]`)!
    pub fn commit_matrix_i32_cols(
        &self,
        cols_colmajor: &[i32],
        col_len: usize,
        n_cols: usize,
        blinds: Option<&[i64]>,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        assert_eq!(cols_colmajor.len(), col_len * n_cols);
        let active_rings = ((col_len + RING_D - 1) / RING_D).min(self.r_col).max(1);
        let nt = threads.max(1).min(active_rings);
        let rings_per_t = (active_rings + nt - 1) / nt;

        let mut thread_partials = vec![vec![RnsCommitment::default(); n_cols]; nt];

        thread::scope(|s| {
            for (t_idx, part_out) in thread_partials.iter_mut().enumerate() {
                let r_start = t_idx * rings_per_t;
                let r_end = (r_start + rings_per_t).min(active_rings);
                s.spawn(move || {
                    if r_start >= r_end {
                        return;
                    }
                    const COL_TILE: usize = 32;
                    let p1_i = P1 as i64;
                    let p2_i = P2 as i64;
                    let mut col_base = 0usize;
                    while col_base < n_cols {
                        let c_len = (n_cols - col_base).min(COL_TILE);
                        let mut acc1 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut acc2 = vec![[0u64; KAPPA * RING_D]; c_len];
                        let mut buf1 = [0u32; RING_D];
                        let mut buf2 = [0u32; RING_D];

                        let mut step_cnt = 0usize;
                        for r in r_start..r_end {
                            let row_off = r * RING_D;
                            let a_off = r * KAPPA * RING_D;
                            let a1_ring = unsafe { self.a_ntt1.as_ptr().add(a_off) };
                            let a2_ring = unsafe { self.a_ntt2.as_ptr().add(a_off) };

                            for c_local in 0..c_len {
                                let col = col_base + c_local;
                                let c_off = col * col_len;
                                for i in 0..RING_D {
                                    let v = if row_off + i < col_len {
                                        cols_colmajor[c_off + row_off + i] as i64
                                    } else {
                                        0
                                    };
                                    buf1[i] = v.rem_euclid(p1_i) as u32;
                                    buf2[i] = v.rem_euclid(p2_i) as u32;
                                }
                                self.t1.forward_ntt_neon(&mut buf1);
                                self.t2.forward_ntt_neon(&mut buf2);
                                unsafe {
                                    Self::mac_ring_neon(
                                        a1_ring,
                                        a2_ring,
                                        &buf1,
                                        &buf2,
                                        &mut acc1[c_local],
                                        &mut acc2[c_local],
                                    );
                                }
                            }
                            step_cnt += 1;
                            if step_cnt == 4 {
                                for c_local in 0..c_len {
                                    for idx in 0..(KAPPA * RING_D) {
                                        acc1[c_local][idx] %= P1 as u64;
                                        acc2[c_local][idx] %= P2 as u64;
                                    }
                                }
                                step_cnt = 0;
                            }
                        }
                        for c_local in 0..c_len {
                            let cm = &mut part_out[col_base + c_local];
                            for idx in 0..(KAPPA * RING_D) {
                                cm.c1[idx] = (acc1[c_local][idx] % (P1 as u64)) as u32;
                                cm.c2[idx] = (acc2[c_local][idx] % (P2 as u64)) as u32;
                            }
                        }
                        col_base += c_len;
                    }
                });
            }
        });

        let mut out = vec![RnsCommitment::default(); n_cols];
        for part in &thread_partials {
            for col in 0..n_cols {
                out[col].add_assign_mod(&part[col]);
            }
        }

        if let Some(bl) = blinds {
            assert_eq!(bl.len(), n_cols * BLIND_LEN);
            let out_ptr = out.as_mut_ptr() as usize;
            let next_c = AtomicUsize::new(0);
            let nt_b = threads.max(1).min(n_cols);
            thread::scope(|s| {
                for _ in 0..nt_b {
                    let nc = &next_c;
                    s.spawn(move || {
                        loop {
                            let col = nc.fetch_add(16, Ordering::Relaxed);
                            if col >= n_cols {
                                break;
                            }
                            let end = (col + 16).min(n_cols);
                            for c in col..end {
                                let b_cm = self.commit_blinding(&bl[c * BLIND_LEN..(c + 1) * BLIND_LEN]);
                                unsafe {
                                    (*(out_ptr as *mut RnsCommitment).add(c)).add_assign_mod(&b_cm);
                                }
                            }
                        }
                    });
                }
            });
        }
        out
    }

    /// Compute homomorphic linear combination `sum_a cm[a] * weights[a] mod (p1, p2)`.
    pub fn linear_comb_i8(cm: &[RnsCommitment], weights: &[i8]) -> RnsCommitment {
        assert_eq!(cm.len(), weights.len());
        let p1 = P1 as i64;
        let p2 = P2 as i64;
        let mut out = RnsCommitment::default();
        for idx in 0..(KAPPA * RING_D) {
            let mut s1 = 0i64;
            let mut s2 = 0i64;
            for a in 0..cm.len() {
                let w = weights[a] as i64;
                s1 += (cm[a].c1[idx] as i64) * w;
                s2 += (cm[a].c2[idx] as i64) * w;
            }
            out.c1[idx] = s1.rem_euclid(p1) as u32;
            out.c2[idx] = s2.rem_euclid(p2) as u32;
        }
        out
    }

    /// Parallel batch of `n_out` linear combinations `C * R` where `R` has `n_out` columns of length `cm.len()`.
    pub fn batch_linear_comb_i8(
        cm: &[RnsCommitment],
        r_colmajor: &[i8], // [n_out][cm.len()]
        n_out: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        let n_in = cm.len();
        assert_eq!(r_colmajor.len(), n_out * n_in);
        if threads <= 1 || n_out <= 2 {
            return (0..n_out)
                .map(|j| Self::linear_comb_i8(cm, &r_colmajor[j * n_in..(j + 1) * n_in]))
                .collect();
        }
        let mut out = vec![RnsCommitment::default(); n_out];
        let out_ptr = out.as_mut_ptr() as usize;
        let next_j = AtomicUsize::new(0);
        let nt = threads.min(n_out);
        thread::scope(|s| {
            for _ in 0..nt {
                let nj = &next_j;
                s.spawn(move || {
                    loop {
                        let j = nj.fetch_add(1, Ordering::Relaxed);
                        if j >= n_out {
                            break;
                        }
                        let res = Self::linear_comb_i8(cm, &r_colmajor[j * n_in..(j + 1) * n_in]);
                        unsafe {
                            *(out_ptr as *mut RnsCommitment).add(j) = res;
                        }
                    }
                });
            }
        });
        out
    }

    /// Cache-optimal single-pass multi-trial commitment combination:
    /// Streams `cm[0..n_in]` ONCE across threads (partitioning the 1024 ring indices across threads!)
    /// so `C_W` is read from unified memory ONCE for all `n_out` Freivalds trials!
    pub fn stream_once_linear_comb_i8(
        cm: &[RnsCommitment],
        r_colmajor: &[i8], // [n_out][n_in]
        n_out: usize,
        threads: usize,
    ) -> Vec<RnsCommitment> {
        let n_in = cm.len();
        assert_eq!(r_colmajor.len(), n_out * n_in);
        let mut out = vec![RnsCommitment::default(); n_out];
        if n_in == 0 || n_out == 0 {
            return out;
        }
        const TOTAL_IDX: usize = KAPPA * RING_D; // 1024
        let nt = threads.max(1).min(12);
        let chunk = (TOTAL_IDX + nt - 1) / nt;
        let out_ptr = out.as_mut_ptr() as usize;

        thread::scope(|s| {
            for t_id in 0..nt {
                let idx_start = t_id * chunk;
                let idx_end = (idx_start + chunk).min(TOTAL_IDX);
                s.spawn(move || {
                    if idx_start >= idx_end {
                        return;
                    }
                    let span = idx_end - idx_start;
                    let mut acc1 = vec![0i64; n_out * span];
                    let mut acc2 = vec![0i64; n_out * span];
                    for a in 0..n_in {
                        let c1_slice = &cm[a].c1[idx_start..idx_end];
                        let c2_slice = &cm[a].c2[idx_start..idx_end];
                        for j in 0..n_out {
                            let w = r_colmajor[j * n_in + a] as i64;
                            if w == 0 {
                                continue;
                            }
                            let row1 = &mut acc1[j * span..(j + 1) * span];
                            let row2 = &mut acc2[j * span..(j + 1) * span];
                            for k in 0..span {
                                row1[k] += (c1_slice[k] as i64) * w;
                                row2[k] += (c2_slice[k] as i64) * w;
                            }
                        }
                    }
                    let p1 = P1 as i64;
                    let p2 = P2 as i64;
                    for j in 0..n_out {
                        let dst = unsafe { &mut *(out_ptr as *mut RnsCommitment).add(j) };
                        let row1 = &acc1[j * span..(j + 1) * span];
                        let row2 = &acc2[j * span..(j + 1) * span];
                        for k in 0..span {
                            dst.c1[idx_start + k] = row1[k].rem_euclid(p1) as u32;
                            dst.c2[idx_start + k] = row2[k].rem_euclid(p2) as u32;
                        }
                    }
                });
            }
        });
        out
    }
}
