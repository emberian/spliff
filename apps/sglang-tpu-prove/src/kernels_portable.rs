//! Exact INT4 by INT8 products for hosts without the AMX/NEON path of the
//! sparkprove app. Same signatures, same results.
use rayon::prelude::*;

#[inline]
fn dot(x: &[i8], y: &[i8]) -> i32 {
    // Sixteen-lane blocks keep the widening multiply-add vectorisable.
    let mut acc = [0i32; 16];
    let (xa, xr) = x.split_at(x.len() & !15);
    let (ya, yr) = y.split_at(xa.len());
    for (a, b) in xa.chunks_exact(16).zip(ya.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += i32::from(a[i]) * i32::from(b[i]);
        }
    }
    let tail: i32 = xr.iter().zip(yr).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
    acc.iter().sum::<i32>() + tail
}

/// `out[n][m] = sum_k x[n][k] * w[m][k]`: one row of `out` per input vector.
pub fn gemm_into(w: &[i8], _fp: &[f32], x: &[i8], k: usize, out: &mut [i32]) {
    let m = w.len() / k;
    let n = x.len() / k;
    assert_eq!(out.len(), m * n);
    if n == 0 {
        return;
    }
    let row = |(dst, u): (&mut [i32], &[i8])| {
        for (s, v) in dst.iter_mut().zip(w.chunks_exact(k)) {
            *s = dot(u, v);
        }
    };
    if m * n * k < 1 << 16 {
        out.chunks_exact_mut(m).zip(x.chunks_exact(k)).for_each(row);
    } else if n == 1 {
        out.par_chunks_mut(64)
            .zip(w.par_chunks(64 * k))
            .for_each(|(dst, rows)| {
                for (s, v) in dst.iter_mut().zip(rows.chunks_exact(k)) {
                    *s = dot(x, v);
                }
            });
    } else {
        out.par_chunks_exact_mut(m).zip(x.par_chunks_exact(k)).for_each(row);
    }
}

pub fn gemm(w: &[i8], fp: &[f32], x: &[i8], k: usize) -> Vec<i32> {
    let mut out = vec![0; w.len() / k * (x.len() / k)];
    gemm_into(w, fp, x, k, &mut out);
    out
}

#[test]
fn matches_signed_integer_dot() {
    let w: Vec<_> = (0..4096).map(|i| (i % 16) as i8 - 8).collect();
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
    assert_eq!(gemm(&w, &[], &x, 1024), reference);
    assert_eq!(gemm(&w, &[], &x[..1024], 1024), reference[..4]);
}
