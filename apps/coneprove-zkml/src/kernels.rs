//! Apple Silicon Hardware Acceleration Kernels on M2 Max:
//!   1. Apple `AMX` via `Accelerate.framework` `cblas_sgemm` on `K_TILE = 1024` exact 24-bit integer
//!      mantissa tiles (`127 * 127 * 1024 = 16,516,096 < 2^24`, 100% bit-exact over Z!) for both
//!      Native `INT4 x INT8 -> INT32` MoE Forward Pass AND Freivalds `U = R_F * W_model`, `X' = X * R_tok`.
//!   2. Zero-Copy Metal 4 GPU (`MTLResourceStorageModeShared`) for Positive-Cone Gram popcount,
//!      `Bin1^(2)` ternary projection, `INT8` high-arity folding, and 256-pt NTT commitment.
//!   3. Bit-sliced ARM64 NEON `Bin1^(2)` projections, `4x4` NEON Gram, and 18-register NEON `INT8` fold.

use std::arch::aarch64::*;
use std::ffi::CStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::aligned::AlignedBuf;
use crate::ntt::{AjtaiKey, RnsCommitment, KAPPA, P1, P2, RING_D};
use crate::transcript::FastPrg;

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    fn metal_ctx_create() -> *mut core::ffi::c_void;
    fn metal_ctx_device_name(ctx: *const core::ffi::c_void) -> *const core::ffi::c_char;
    fn metal_ctx_destroy(ctx: *mut core::ffi::c_void);

    fn metal_run_gram(
        ctx: *mut core::ffi::c_void,
        v_ptr: *mut core::ffi::c_void,
        v_bytes_aligned: usize,
        z_out_ptr: *mut core::ffi::c_void,
        z_bytes_aligned: usize,
        n_u128: u32,
        k_cols: u32,
    ) -> i32;

    fn metal_run_proj_and_gram(
        ctx: *mut core::ffi::c_void,
        w_ptr: *mut core::ffi::c_void,
        w_bytes_aligned: usize,
        nz1_ptr: *const core::ffi::c_void,
        neg1_ptr: *const core::ffi::c_void,
        neg1_pop_ptr: *const core::ffi::c_void,
        u_out_ptr: *mut core::ffi::c_void,
        u_bytes_aligned: usize,
        n_u128_col: u32,
        m_blocks: u32,
        v_ptr: *mut core::ffi::c_void,
        v_bytes_aligned: usize,
        z_out_ptr: *mut core::ffi::c_void,
        z_bytes_aligned: usize,
        v_n_u128: u32,
        k_cols: u32,
    ) -> i32;

    fn metal_run_fold_int8(
        ctx: *mut core::ffi::c_void,
        w_ptr: *mut core::ffi::c_void,
        w_bytes_aligned: usize,
        alpha_ptr: *const i8,
        w_out_ptr: *mut core::ffi::c_void,
        w_out_bytes_aligned: usize,
        m_rows: u32,
        n_u32_col: u32,
        k_cols: u32,
        tau1: u32,
    ) -> i32;

    fn metal_run_ntt_commit(
        ctx: *mut core::ffi::c_void,
        w_ptr: *mut core::ffi::c_void,
        w_bytes_aligned: usize,
        a_ntt1_ptr: *mut core::ffi::c_void,
        a_ntt2_ptr: *mut core::ffi::c_void,
        a_bytes_aligned: usize,
        zeta1: *const u32,
        zeta1_shoup: *const u32,
        zeta2: *const u32,
        zeta2_shoup: *const u32,
        partial_c1_ptr: *mut core::ffi::c_void,
        partial_c2_ptr: *mut core::ffi::c_void,
        partial_bytes_aligned: usize,
        r_col: u32,
        n_u32_col: u32,
        k_cols: u32,
        num_tiles: u32,
        p1: u32,
        p2: u32,
    ) -> i32;
}

/// NEON vectorized `i8 -> f32` slice conversion.
#[inline]
pub fn convert_i8_to_f32_neon(src: &[i8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let v8 = vld1q_s8(src.as_ptr().add(i));
            let lo16 = vmovl_s8(vget_low_s8(v8));
            let hi16 = vmovl_s8(vget_high_s8(v8));

            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));

            vst1q_f32(dst.as_mut_ptr().add(i), f0);
            vst1q_f32(dst.as_mut_ptr().add(i + 4), f1);
            vst1q_f32(dst.as_mut_ptr().add(i + 8), f2);
            vst1q_f32(dst.as_mut_ptr().add(i + 12), f3);
            i += 16;
        }
    }
    while i < n {
        dst[i] = src[i] as f32;
        i += 1;
    }
}

/// Exact Bit-for-Bit Integer GEMM on Apple `AMX` (`Accelerate` `cblas_sgemm`):
/// Computes `C = A * B` over `Z`, where:
///   - `a_rowmajor`: `[m x k]` row-major `i8` (`INT4` weights in `[-8, 7]` or `INT8` in `[-127, 127]`),
///   - `b_colmajor`: `[k x n]` col-major `i8` (`INT8` activations in `[-127, 127]`),
///   - `c_colmajor`: `[m x n]` col-major `i32` output.
/// Tiles `k` in chunks of `1024` (`127 * 127 * 1024 = 16,516,096 < 2^24`), guaranteeing 0.0 ULP rounding!
pub fn amx_int_gemm_colmajor(
    a_rowmajor: &[i8],
    b_colmajor: &[i8],
    m: usize,
    k: usize,
    n: usize,
    c_colmajor: &mut [i32],
) {
    assert_eq!(a_rowmajor.len(), m * k);
    assert_eq!(b_colmajor.len(), k * n);
    assert_eq!(c_colmajor.len(), m * n);
    c_colmajor.fill(0);
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    const K_TILE: usize = 1024;
    // Notice: `b_colmajor` [k x n] col-major IS `B^T` [n x k] row-major with leading dimension `k`!
    // When `k <= K_TILE`, we convert `a_rowmajor` and `b_colmajor` directly once without sub-striding!
    if k <= K_TILE {
        let mut a_f32 = vec![0.0f32; m * k];
        let mut bt_f32 = vec![0.0f32; n * k];
        convert_i8_to_f32_neon(a_rowmajor, &mut a_f32);
        convert_i8_to_f32_neon(b_colmajor, &mut bt_f32);

        // Compute C^T [n x m] row-major = B^T [n x k] (NO_TRANS) * A^T [k x m] (A [m x k] TRANS)!
        // Because `C^T` [n x m] row-major IS `C` [m x n] col-major in memory!! ZERO TRANSPOSE COPIES!!
        let mut ct_f32 = vec![0.0f32; n * m];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                n as i32,
                m as i32,
                k as i32,
                1.0f32,
                bt_f32.as_ptr(),
                k as i32,
                a_f32.as_ptr(),
                k as i32,
                0.0f32,
                ct_f32.as_mut_ptr(),
                m as i32,
            );
        }
        let tot = n * m;
        let mut idx = 0usize;
        unsafe {
            while idx + 4 <= tot {
                let vf = vld1q_f32(ct_f32.as_ptr().add(idx));
                vst1q_s32(c_colmajor.as_mut_ptr().add(idx), vcvtq_s32_f32(vf));
                idx += 4;
            }
        }
        while idx < tot {
            c_colmajor[idx] = ct_f32[idx] as i32;
            idx += 1;
        }
        return;
    }

    let mut a_tile = vec![0.0f32; m * K_TILE];
    let mut bt_tile = vec![0.0f32; n * K_TILE];
    let mut ct_tile = vec![0.0f32; n * m];

    let mut k0 = 0usize;
    while k0 < k {
        let kt = (k - k0).min(K_TILE);
        for r in 0..m {
            convert_i8_to_f32_neon(
                &a_rowmajor[r * k + k0..r * k + k0 + kt],
                &mut a_tile[r * kt..(r + 1) * kt],
            );
        }
        for col in 0..n {
            convert_i8_to_f32_neon(
                &b_colmajor[col * k + k0..col * k + k0 + kt],
                &mut bt_tile[col * kt..(col + 1) * kt],
            );
        }
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                n as i32,
                m as i32,
                kt as i32,
                1.0f32,
                bt_tile.as_ptr(),
                kt as i32,
                a_tile.as_ptr(),
                kt as i32,
                0.0f32,
                ct_tile.as_mut_ptr(),
                m as i32,
            );
        }
        let tot = n * m;
        let mut idx = 0usize;
        unsafe {
            while idx + 4 <= tot {
                let vf = vld1q_f32(ct_tile.as_ptr().add(idx));
                let vi = vcvtq_s32_f32(vf);
                let prev = vld1q_s32(c_colmajor.as_ptr().add(idx));
                vst1q_s32(c_colmajor.as_mut_ptr().add(idx), vaddq_s32(prev, vi));
                idx += 4;
            }
        }
        while idx < tot {
            c_colmajor[idx] += ct_tile[idx] as i32;
            idx += 1;
        }
        k0 += kt;
    }
}

/// Pre-converted `f32` AMX Weight Buffer so repeated native inference benchmarks don't re-convert static weights,
/// matching real quantized inference engines (`vLLM` / `llama.cpp` AMX).
pub fn amx_int_gemm_preconverted_w(
    w_rowmajor_f32: &[f32],
    b_colmajor: &[i8],
    m: usize,
    k: usize,
    n: usize,
    c_colmajor: &mut [i32],
) {
    assert_eq!(w_rowmajor_f32.len(), m * k);
    assert_eq!(b_colmajor.len(), k * n);
    assert_eq!(c_colmajor.len(), m * n);
    if k <= 16384 {
        // Note: For INT4 weights in [-8, 7] and INT8 activations in [-127, 127],
        // max |dot| <= 8 * 127 * 16384 = 16,646,144 < 2^24 = 16,777,216 (100% BIT-EXACT IN ONE CALL!).
        let mut bt_f32 = vec![0.0f32; n * k];
        convert_i8_to_f32_neon(b_colmajor, &mut bt_f32);
        let mut ct_f32 = vec![0.0f32; n * m];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                n as i32,
                m as i32,
                k as i32,
                1.0f32,
                bt_f32.as_ptr(),
                k as i32,
                w_rowmajor_f32.as_ptr(),
                k as i32,
                0.0f32,
                ct_f32.as_mut_ptr(),
                m as i32,
            );
        }
        let tot = n * m;
        let mut idx = 0usize;
        unsafe {
            while idx + 4 <= tot {
                let vf = vld1q_f32(ct_f32.as_ptr().add(idx));
                vst1q_s32(c_colmajor.as_mut_ptr().add(idx), vcvtq_s32_f32(vf));
                idx += 4;
            }
        }
        while idx < tot {
            c_colmajor[idx] = ct_f32[idx] as i32;
            idx += 1;
        }
    } else {
        c_colmajor.fill(0);
        const KT: usize = 8192;
        let mut bt_f32 = vec![0.0f32; n * KT];
        let mut ct_f32 = vec![0.0f32; n * m];
        let mut k0 = 0usize;
        while k0 < k {
            let kt = (k - k0).min(KT);
            for col in 0..n {
                convert_i8_to_f32_neon(
                    &b_colmajor[col * k + k0..col * k + k0 + kt],
                    &mut bt_f32[col * kt..(col + 1) * kt],
                );
            }
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    n as i32,
                    m as i32,
                    kt as i32,
                    1.0f32,
                    bt_f32.as_ptr(),
                    kt as i32,
                    w_rowmajor_f32.as_ptr().add(k0),
                    k as i32,
                    0.0f32,
                    ct_f32.as_mut_ptr(),
                    m as i32,
                );
            }
            for idx in 0..(n * m) {
                c_colmajor[idx] += ct_f32[idx] as i32;
            }
            k0 += kt;
        }
    }
}

pub struct MetalContext {
    raw: *mut core::ffi::c_void,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Self {
        let raw = unsafe { metal_ctx_create() };
        assert!(!raw.is_null(), "Failed to initialize Apple M2 Max Metal 4 context");
        Self { raw }
    }

    pub fn device_name(&self) -> String {
        let cstr = unsafe { CStr::from_ptr(metal_ctx_device_name(self.raw)) };
        cstr.to_string_lossy().into_owned()
    }

    pub fn commit_batch(
        &self,
        key: &mut AjtaiKey,
        w_buf: &mut AlignedBuf<u64>,
        n_u64_w_col: usize,
        k_cols: usize,
    ) -> Vec<RnsCommitment> {
        let n_u32_col = n_u64_w_col * 2;
        let active_rings = ((n_u32_col + 7) / 8).min(key.r_col).max(1);
        let num_tiles = if active_rings >= 1024 {
            32usize
        } else if active_rings >= 256 {
            16usize
        } else {
            4usize.min(active_rings)
        };
        let partial_len = num_tiles * k_cols * KAPPA * RING_D;
        let mut partial_c1 = AlignedBuf::<u32>::new_zeroed(partial_len);
        let mut partial_c2 = AlignedBuf::<u32>::new_zeroed(partial_len);

        let rc = unsafe {
            metal_run_ntt_commit(
                self.raw,
                w_buf.as_mut_void(),
                w_buf.alloc_bytes(),
                key.a_ntt1.as_mut_void(),
                key.a_ntt2.as_mut_void(),
                key.a_ntt1.alloc_bytes(),
                key.t1.zeta.as_ptr(),
                key.t1.zeta_shoup.as_ptr(),
                key.t2.zeta.as_ptr(),
                key.t2.zeta_shoup.as_ptr(),
                partial_c1.as_mut_void(),
                partial_c2.as_mut_void(),
                partial_c1.alloc_bytes(),
                active_rings as u32,
                n_u32_col as u32,
                k_cols as u32,
                num_tiles as u32,
                P1,
                P2,
            )
        };
        assert_eq!(rc, 0, "metal_run_ntt_commit failed: {}", rc);

        let mut out = vec![RnsCommitment::default(); k_cols];
        for tile in 0..num_tiles {
            for col in 0..k_cols {
                let base = (tile * k_cols + col) * (KAPPA * RING_D);
                let cm = &mut out[col];
                for idx in 0..(KAPPA * RING_D) {
                    let s1 = cm.c1[idx] + partial_c1[base + idx];
                    cm.c1[idx] = if s1 >= P1 { s1 - P1 } else { s1 };
                    let s2 = cm.c2[idx] + partial_c2[base + idx];
                    cm.c2[idx] = if s2 >= P2 { s2 - P2 } else { s2 };
                }
            }
        }
        out
    }

    pub fn run_gram_only(
        &self,
        v_buf: &mut AlignedBuf<u64>,
        n_u64_v_col: usize,
        k_cols: usize,
    ) -> Vec<i128> {
        assert_eq!(n_u64_v_col % 2, 0);
        let v_n_u128 = (n_u64_v_col / 2) as u32;
        let mut z_out = AlignedBuf::<u32>::new_zeroed(k_cols * k_cols);
        let rc = unsafe {
            metal_run_gram(
                self.raw,
                v_buf.as_mut_void(),
                v_buf.alloc_bytes(),
                z_out.as_mut_void(),
                z_out.alloc_bytes(),
                v_n_u128,
                k_cols as u32,
            )
        };
        assert_eq!(rc, 0, "metal_run_gram failed: {}", rc);

        let mut g = vec![0i128; k_cols * k_cols];
        for a in 0..k_cols {
            for b in a..k_cols {
                let val = z_out[a * k_cols + b] as i128;
                g[a * k_cols + b] = val;
                g[b * k_cols + a] = val;
            }
        }
        g
    }

    pub fn run_proj_and_gram(
        &self,
        proj: &Bin1SqKey,
        w_buf: &mut AlignedBuf<u64>,
        n_u64_w_col: usize,
        v_buf: &mut AlignedBuf<u64>,
        n_u64_v_col: usize,
        k_cols: usize,
    ) -> (Vec<[i64; PROJ_ROWS]>, Vec<i128>) {
        assert_eq!(n_u64_w_col % 2, 0);
        assert_eq!(n_u64_v_col % 2, 0);
        let w_n_u128 = (n_u64_w_col / 2) as u32;
        let v_n_u128 = (n_u64_v_col / 2) as u32;
        let mut u_out = AlignedBuf::<i16>::new_zeroed(k_cols * proj.m_blocks * PROJ_ROWS);
        let mut z_out = AlignedBuf::<u32>::new_zeroed(k_cols * k_cols);

        let rc = unsafe {
            metal_run_proj_and_gram(
                self.raw,
                w_buf.as_mut_void(),
                w_buf.alloc_bytes(),
                proj.nz1.as_const_void(),
                proj.neg1.as_const_void(),
                proj.neg1_pop.as_ptr() as *const core::ffi::c_void,
                u_out.as_mut_void(),
                u_out.alloc_bytes(),
                w_n_u128,
                proj.m_blocks as u32,
                v_buf.as_mut_void(),
                v_buf.alloc_bytes(),
                z_out.as_mut_void(),
                z_out.alloc_bytes(),
                v_n_u128,
                k_cols as u32,
            )
        };
        assert_eq!(rc, 0, "metal_run_proj_and_gram failed: {}", rc);

        let y = proj.collapse_u_to_y(&u_out, k_cols, 12);
        let mut g = vec![0i128; k_cols * k_cols];
        for a in 0..k_cols {
            for b in a..k_cols {
                let val = z_out[a * k_cols + b] as i128;
                g[a * k_cols + b] = val;
                g[b * k_cols + a] = val;
            }
        }
        (y, g)
    }

    pub fn run_fold_int8(
        &self,
        w_buf: &mut AlignedBuf<u64>,
        n_u64_w_col: usize,
        k_cols: usize,
        alpha: &[i8],
        tau1: usize,
        w_out: &mut AlignedBuf<i16>,
    ) {
        let m_rows = n_u64_w_col * 64;
        let n_u32_col = n_u64_w_col * 2;
        let rc = unsafe {
            metal_run_fold_int8(
                self.raw,
                w_buf.as_mut_void(),
                w_buf.alloc_bytes(),
                alpha.as_ptr(),
                w_out.as_mut_void(),
                w_out.alloc_bytes(),
                m_rows as u32,
                n_u32_col as u32,
                k_cols as u32,
                tau1 as u32,
            )
        };
        assert_eq!(rc, 0, "metal_run_fold_int8 failed: {}", rc);
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        unsafe {
            metal_ctx_destroy(self.raw);
        }
    }
}

pub const PROJ_ROWS: usize = 256;
pub const PROJ_BLK_BITS: usize = 4096;
pub const PROJ_BLK_U64: usize = PROJ_BLK_BITS / 64;

pub struct Bin1SqKey {
    pub m_rows_col: usize,
    pub m_blocks: usize,
    pub nz1: AlignedBuf<u64>,
    pub neg1: AlignedBuf<u64>,
    pub pos1: Vec<u64>,
    pub neg1_pop: [i32; PROJ_ROWS],
    pub j2_pos: Vec<u64>,
    pub j2_neg: Vec<u64>,
    pub j2_words: usize,
}

impl Bin1SqKey {
    pub fn expand_from_seed(seed: &[u8; 32], m_rows_col: usize) -> Self {
        let m_blocks = (m_rows_col + PROJ_BLK_BITS - 1) / PROJ_BLK_BITS;
        assert!(m_blocks <= 65536);
        let mut prg = FastPrg::from_seed(seed);

        let mut nz1 = AlignedBuf::<u64>::new_zeroed(PROJ_ROWS * PROJ_BLK_U64);
        let mut neg1 = AlignedBuf::<u64>::new_zeroed(PROJ_ROWS * PROJ_BLK_U64);
        let mut pos1 = vec![0u64; PROJ_ROWS * PROJ_BLK_U64];
        let mut neg1_pop = [0i32; PROJ_ROWS];

        for r in 0..PROJ_ROWS {
            let mut pop = 0i32;
            for w in 0..PROJ_BLK_U64 {
                let b0 = prg.next_u64();
                let b1 = prg.next_u64();
                let nz = b0 ^ b1;
                let neg = (!b0) & b1;
                let pos = b0 & (!b1);
                nz1[r * PROJ_BLK_U64 + w] = nz;
                neg1[r * PROJ_BLK_U64 + w] = neg;
                pos1[r * PROJ_BLK_U64 + w] = pos;
                pop += neg.count_ones() as i32;
            }
            neg1_pop[r] = pop;
        }

        let u_len = m_blocks * PROJ_ROWS;
        let j2_words = (u_len + 63) / 64;
        let mut j2_pos = vec![0u64; PROJ_ROWS * j2_words];
        let mut j2_neg = vec![0u64; PROJ_ROWS * j2_words];
        for r in 0..PROJ_ROWS {
            for w in 0..j2_words {
                let b0 = prg.next_u64();
                let b1 = prg.next_u64();
                j2_pos[r * j2_words + w] = b0 & (!b1);
                j2_neg[r * j2_words + w] = (!b0) & b1;
            }
        }

        Self {
            m_rows_col,
            m_blocks,
            nz1,
            neg1,
            pos1,
            neg1_pop,
            j2_pos,
            j2_neg,
            j2_words,
        }
    }

    #[inline]
    fn collapse_one_u(&self, u_col: &[i16]) -> [i64; PROJ_ROWS] {
        let u_len = self.m_blocks * PROJ_ROWS;
        let mut y = [0i64; PROJ_ROWS];
        for r in 0..PROJ_ROWS {
            let mut acc = 0i64;
            let base = r * self.j2_words;
            for w in 0..self.j2_words {
                let mut pm = self.j2_pos[base + w];
                let mut nm = self.j2_neg[base + w];
                let idx_base = w * 64;
                while pm != 0 {
                    let b = pm.trailing_zeros() as usize;
                    if idx_base + b < u_len {
                        acc += u_col[idx_base + b] as i64;
                    }
                    pm &= pm - 1;
                }
                while nm != 0 {
                    let b = nm.trailing_zeros() as usize;
                    if idx_base + b < u_len {
                        acc -= u_col[idx_base + b] as i64;
                    }
                    nm &= nm - 1;
                }
            }
            y[r] = acc;
        }
        y
    }

    pub fn collapse_u_to_y(&self, u_all: &[i16], k_cols: usize, threads: usize) -> Vec<[i64; PROJ_ROWS]> {
        let u_len = self.m_blocks * PROJ_ROWS;
        if threads <= 1 {
            return (0..k_cols)
                .map(|a| self.collapse_one_u(&u_all[a * u_len..(a + 1) * u_len]))
                .collect();
        }
        let mut out = vec![[0i64; PROJ_ROWS]; k_cols];
        let out_ptr = out.as_mut_ptr() as usize;
        let next_a = AtomicUsize::new(0);
        let nt = threads.min(k_cols);
        thread::scope(|s| {
            for _ in 0..nt {
                let na = &next_a;
                s.spawn(move || {
                    loop {
                        let a = na.fetch_add(1, Ordering::Relaxed);
                        if a >= k_cols {
                            break;
                        }
                        let ya = self.collapse_one_u(&u_all[a * u_len..(a + 1) * u_len]);
                        unsafe {
                            *(out_ptr as *mut [i64; PROJ_ROWS]).add(a) = ya;
                        }
                    }
                });
            }
        });
        out
    }

    /// Bit-sliced ARM64 NEON `Bin1^(2)` ternary projection keeping the 128 KiB `nz1`/`neg1` masks L2-pinned!
    pub fn project_binary_col_neon(&self, w_col_u64: &[u64]) -> [i64; PROJ_ROWS] {
        let mut u_col = vec![0i16; self.m_blocks * PROJ_ROWS];
        for blk in 0..self.m_blocks {
            let off = blk * PROJ_BLK_U64;
            let rem = if off < w_col_u64.len() {
                (w_col_u64.len() - off).min(PROJ_BLK_U64)
            } else {
                0
            };
            if rem == PROJ_BLK_U64 {
                let w_ptr = unsafe { w_col_u64.as_ptr().add(off) as *const u8 };
                for r in 0..PROJ_ROWS {
                    let nz_ptr = unsafe { self.nz1.as_ptr().add(r * PROJ_BLK_U64) as *const u8 };
                    let ng_ptr = unsafe { self.neg1.as_ptr().add(r * PROJ_BLK_U64) as *const u8 };
                    let mut sum_u32 = 0u32;
                    unsafe {
                        for half in 0..2 {
                            let mut b_acc = vdupq_n_u8(0);
                            for v in 0..16 {
                                let byte_off = (half * 16 + v) * 16;
                                let wv = vld1q_u8(w_ptr.add(byte_off));
                                let nzv = vld1q_u8(nz_ptr.add(byte_off));
                                let ngv = vld1q_u8(ng_ptr.add(byte_off));
                                let x = veorq_u8(vandq_u8(wv, nzv), ngv);
                                b_acc = vaddq_u8(b_acc, vcntq_u8(x));
                            }
                            sum_u32 += vaddvq_u32(vpaddlq_u16(vpaddlq_u8(b_acc)));
                        }
                    }
                    u_col[blk * PROJ_ROWS + r] = (sum_u32 as i32 - self.neg1_pop[r]) as i16;
                }
            } else {
                for r in 0..PROJ_ROWS {
                    let mut pop = 0i32;
                    let mask_base = r * PROJ_BLK_U64;
                    for u in 0..rem {
                        let x = (w_col_u64[off + u] & self.nz1[mask_base + u]) ^ self.neg1[mask_base + u];
                        pop += x.count_ones() as i32;
                    }
                    for u in rem..PROJ_BLK_U64 {
                        pop += self.neg1[mask_base + u].count_ones() as i32;
                    }
                    u_col[blk * PROJ_ROWS + r] = (pop - self.neg1_pop[r]) as i16;
                }
            }
        }
        self.collapse_one_u(&u_col)
    }

    pub fn project_batch_neon(
        &self,
        w_u64: &[u64],
        n_u64_w_col: usize,
        k_cols: usize,
        threads: usize,
    ) -> Vec<[i64; PROJ_ROWS]> {
        let mut out = vec![[0i64; PROJ_ROWS]; k_cols];
        let out_ptr = out.as_mut_ptr() as usize;
        let next_a = AtomicUsize::new(0);
        let nt = threads.max(1).min(k_cols);
        thread::scope(|s| {
            for _ in 0..nt {
                let na = &next_a;
                s.spawn(move || {
                    loop {
                        let a = na.fetch_add(1, Ordering::Relaxed);
                        if a >= k_cols {
                            break;
                        }
                        let ya = self.project_binary_col_neon(&w_u64[a * n_u64_w_col..(a + 1) * n_u64_w_col]);
                        unsafe {
                            *(out_ptr as *mut [i64; PROJ_ROWS]).add(a) = ya;
                        }
                    }
                });
            }
        });
        out
    }

    /// Exact integer `Bin1^(2)` projection on a signed `i16` folded witness column (Verifier Check V5).
    pub fn project_i16_col(&self, z_col: &[i16]) -> [i64; PROJ_ROWS] {
        let mut u_col = vec![0i64; self.m_blocks * PROJ_ROWS];
        for blk in 0..self.m_blocks {
            let row_off = blk * PROJ_BLK_BITS;
            for r in 0..PROJ_ROWS {
                let mut acc = 0i64;
                let mask_base = r * PROJ_BLK_U64;
                for w in 0..PROJ_BLK_U64 {
                    let base = row_off + w * 64;
                    if base >= z_col.len() {
                        break;
                    }
                    let mut pm = self.pos1[mask_base + w];
                    let mut nm = self.neg1[mask_base + w];
                    while pm != 0 {
                        let b = pm.trailing_zeros() as usize;
                        if base + b < z_col.len() {
                            acc += z_col[base + b] as i64;
                        }
                        pm &= pm - 1;
                    }
                    while nm != 0 {
                        let b = nm.trailing_zeros() as usize;
                        if base + b < z_col.len() {
                            acc -= z_col[base + b] as i64;
                        }
                        nm &= nm - 1;
                    }
                }
                u_col[blk * PROJ_ROWS + r] = acc;
            }
        }

        let u_len = self.m_blocks * PROJ_ROWS;
        let mut y = [0i64; PROJ_ROWS];
        for r in 0..PROJ_ROWS {
            let mut acc = 0i64;
            let base = r * self.j2_words;
            for w in 0..self.j2_words {
                let mut pm = self.j2_pos[base + w];
                let mut nm = self.j2_neg[base + w];
                let idx_base = w * 64;
                while pm != 0 {
                    let b = pm.trailing_zeros() as usize;
                    if idx_base + b < u_len {
                        acc += u_col[idx_base + b];
                    }
                    pm &= pm - 1;
                }
                while nm != 0 {
                    let b = nm.trailing_zeros() as usize;
                    if idx_base + b < u_len {
                        acc -= u_col[idx_base + b];
                    }
                    nm &= nm - 1;
                }
            }
            y[r] = acc;
        }
        y
    }
}

const fn build_byte_mask_lut() -> [[i16; 8]; 256] {
    let mut lut = [[0i16; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut r = 0usize;
        while r < 8 {
            lut[b][r] = if ((b >> r) & 1) == 1 { 1i16 } else { 0i16 };
            r += 1;
        }
        b += 1;
    }
    lut
}

static BYTE_TO_MASK8: [[i16; 8]; 256] = build_byte_mask_lut();

pub fn fold_int8_neon(
    w_u64: &[u64],
    n_u64_w_col: usize,
    k_cols: usize,
    alpha: &[i8],
    tau1: usize,
    w_out: &mut [i16],
    threads: usize,
) {
    assert!(tau1 <= 18);
    let m_rows = n_u64_w_col * 64;
    let n_bytes_col = n_u64_w_col * 8;
    assert_eq!(w_out.len(), m_rows * tau1);

    let alpha_i16: Vec<i16> = alpha.iter().map(|&x| x as i16).collect();
    let w_bytes_ptr = w_u64.as_ptr() as usize;
    let out_ptr = w_out.as_mut_ptr() as usize;

    let chunk_bytes = 512usize;
    let num_chunks = (n_bytes_col + chunk_bytes - 1) / chunk_bytes;
    let next_chunk = AtomicUsize::new(0);
    let nt = threads.max(1).min(num_chunks);

    thread::scope(|s| {
        for _ in 0..nt {
            let nc = &next_chunk;
            let alpha_ref = &alpha_i16;
            s.spawn(move || {
                loop {
                    let c_idx = nc.fetch_add(1, Ordering::Relaxed);
                    if c_idx >= num_chunks {
                        break;
                    }
                    let b_start = c_idx * chunk_bytes;
                    let b_end = (b_start + chunk_bytes).min(n_bytes_col);

                    for b_idx in b_start..b_end {
                        let row_base = b_idx * 8;
                        unsafe {
                            let mut acc = [vdupq_n_s16(0); 18];
                            for a in 0..k_cols {
                                let byte_val = *((w_bytes_ptr as *const u8).add(a * n_bytes_col + b_idx)) as usize;
                                if byte_val == 0 {
                                    continue;
                                }
                                let bits01 = vld1q_s16(BYTE_TO_MASK8[byte_val].as_ptr());
                                let a_off = a * tau1;
                                for j in 0..tau1 {
                                    let va = vdupq_n_s16(*alpha_ref.get_unchecked(a_off + j));
                                    acc[j] = vmlaq_s16(acc[j], bits01, va);
                                }
                            }
                            for j in 0..tau1 {
                                vst1q_s16((out_ptr as *mut i16).add(j * m_rows + row_base), acc[j]);
                            }
                        }
                    }
                }
            });
        }
    });
}
