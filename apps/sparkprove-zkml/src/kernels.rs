//! Exact AMX prefill and NEON decode for INT4 by INT8.
use std::arch::aarch64::*;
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

/// W is row-major, X and the i32 result are column-major. With INT4
/// weights and INT8 activations, even the absolute sum of 1,024 terms
/// is at most 1,048,576 and is exact in the f32 AMX accumulator.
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
    assert!(k <= 1024);
    let mut bt_f32 = vec![0.0f32; n * k];
    convert_i8_to_f32_neon(b_colmajor, &mut bt_f32);
    // f32 and i32 have identical size and alignment on this target.
    // BLAS overwrites all lanes (beta=0) before the in-place conversion.
    let ct_f32 = c_colmajor.as_mut_ptr().cast::<f32>();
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
            ct_f32,
            m as i32,
        );
    }
    let tot = n * m;
    let mut idx = 0usize;
    unsafe {
        while idx + 4 <= tot {
            let vf = vld1q_f32(ct_f32.add(idx));
            vst1q_s32(c_colmajor.as_mut_ptr().add(idx), vcvtq_s32_f32(vf));
            idx += 4;
        }
    }
    while idx < tot {
        c_colmajor[idx] = f32::from_bits(c_colmajor[idx] as u32) as i32;
        idx += 1;
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot(x: &[i8], y: &[i8]) -> i32 {
    let mut a = vdupq_n_s32(0);
    for (l, r) in x.chunks_exact(16).zip(y.chunks_exact(16)) {
        a = vdotq_s32(a, vld1q_s8(l.as_ptr()), vld1q_s8(r.as_ptr()));
    }
    vaddvq_s32(a)
}
pub fn gemm_into(w: &[i8], fp: &[f32], x: &[i8], k: usize, out: &mut [i32]) {
    let m = w.len() / k;
    let n = x.len() / k;
    assert_eq!(out.len(), m * n);
    if n == 1 && k.is_multiple_of(16) && std::arch::is_aarch64_feature_detected!("dotprod") {
        for (s, row) in out.iter_mut().zip(w.chunks_exact(k)) {
            *s = unsafe { dot(row, x) };
        }
    } else if n != 0 {
        amx_int_gemm_preconverted_w(fp, x, m, k, n, out);
    }
}
pub fn gemm(w: &[i8], fp: &[f32], x: &[i8], k: usize) -> Vec<i32> {
    let mut out = vec![0; w.len() / k * (x.len() / k)];
    gemm_into(w, fp, x, k, &mut out);
    out
}

#[test]
fn prefill_and_decode_agree_with_signed_integer_dot() {
    let w: Vec<_> = (0..4096).map(|i| (i % 16) as i8 - 8).collect();
    let fp: Vec<_> = w.iter().map(|&v| v as f32).collect();
    let x: Vec<_> = (0..2048).map(|i| ((i * 17) % 256) as i8).collect();
    let reference: Vec<_> = x
        .chunks(1024)
        .flat_map(|u| {
            w.chunks(1024).map(move |v| {
                u.iter()
                    .zip(v)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum::<i32>()
            })
        })
        .collect();
    assert_eq!(gemm(&w, &fp, &x, 1024), reference);
    assert_eq!(gemm(&w, &fp, &x[..1024], 1024), reference[..4]);
}
