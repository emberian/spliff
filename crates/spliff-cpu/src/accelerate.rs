//! Striped Accelerate projections, packed folds and signed weight products.
#[cfg(target_arch = "aarch64")]
pub(super) use spliff_prover::accelerate::ProjectionScratch;
pub use spliff_prover::accelerate::{fold, Projection};

// W is already [channels][K], the FC weight layout. Batch all four E4
// limbs and eight balanced digits per limb in a single signed INT8 call.
// A filter may be unavailable on a different OS. Recompute the entire
// result with SDOT in that case, including any already completed strips.
#[cfg(target_arch = "aarch64")]
pub(super) fn weight_projection(
    digits: &[[[i8; 16]; 8]],
    weights: &[i8],
    out: &mut [spliff_core::E4],
) -> bool {
    use rayon::prelude::*;
    use spliff_core::field::signed60;
    extern "C" {
        fn spliff_bnns_i8(
            digits: *const i8,
            weights: *const i8,
            sums: *mut i32,
            k: usize,
            n: usize,
        ) -> i32;
    }

    let k = digits.len() * 4;
    if !matches!(k, 256 | 1024 | 2048)
        || out.len() < 2048
        || !out.len().is_multiple_of(512)
        || weights.len() != k * out.len()
        || !spliff_prover::accelerate::native_m2_max()
    {
        return false;
    }
    let mut batch = vec![0i8; 32 * k];
    for (i, group) in digits.iter().enumerate() {
        for (row, src) in batch
            .chunks_exact_mut(k)
            .zip(group.as_flattened().chunks_exact(4))
        {
            row[4 * i..4 * i + 4].copy_from_slice(src);
        }
    }

    // Bound the filter's internal weight copy as well as the i32 scratch.
    let strip = if out.len() <= 4096 { out.len() } else { 1024 };
    out.par_chunks_mut(strip)
        .zip(weights.par_chunks(strip * k))
        .all(|(dst, w)| {
            let n = dst.len();
            let mut sums = zeroize::Zeroizing::new(vec![0i32; 32 * n]);
            // SAFETY: contiguous [32,K], [N,K], [32,N]. No pointers survive
            // the synchronous call. K * 128^2 <= 2^25 fits the i32 output.
            if unsafe { spliff_bnns_i8(batch.as_ptr(), w.as_ptr(), sums.as_mut_ptr(), k, n) } != 0 {
                return false;
            }
            for (j, value) in dst.iter_mut().enumerate() {
                for (limb, rows) in value.0.iter_mut().zip(sums.chunks_exact(8 * n)) {
                    *limb = signed60(
                        (0..8)
                            .rev()
                            .fold(0i128, |s, d| (s << 8) + i128::from(rows[d * n + j])),
                    );
                }
            }
            true
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tensor_signs_match_verifier() {
        crate::tests::check_tensor_projection(|stride, j, w| Projection::new(stride, j).project(w));
    }

    #[test]
    fn exact_at_bounds_and_across_stripes() {
        for (k, m) in [(1, 2048), (1024, 1), (19, 77), (128, 1904), (65, 257)] {
            let mut w = vec![!0u32; k * m];
            let mut j = vec![0; 4 * m];
            j[..m].fill(!0);
            j[3 * m..].fill(!0);
            let alpha = vec![127; k];
            let y = Projection::new(m, &j).project(&w);
            let z = fold(&w, m, &alpha);
            assert_eq!(y[..k], vec![32 * m as i32; k]);
            assert_eq!(y[k..], vec![-32 * m as i32; k]);
            assert_eq!(z, vec![127 * k as i32; 32 * m]);
            for (i, x) in w.iter_mut().chain(&mut j).enumerate() {
                *x = (i as u32).wrapping_mul(0x9e3779b9);
            }
            let alpha: Vec<i8> = (0..k).map(|x| x.wrapping_mul(99) as i8).collect();
            let y = Projection::new(m, &j).project(&w);
            let z = fold(&w, m, &alpha);
            let u = crate::product::counts(crate::Isa::Scalar, &j, &w, m);
            assert_eq!(
                y,
                (0..2 * k).map(|i| u[i] - u[i + 2 * k]).collect::<Vec<_>>()
            );
            assert_eq!(z, crate::product::fold(crate::Isa::Scalar, &w, m, &alpha));
        }
    }
}
