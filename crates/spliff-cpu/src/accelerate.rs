//! Striped Accelerate projections and the standalone packed fold.
#[cfg(target_arch = "aarch64")]
pub(super) use spliff_prover::accelerate::ProjectionScratch;
pub use spliff_prover::accelerate::{fold, Projection};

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
