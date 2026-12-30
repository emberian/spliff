//! Evaluate the public Shout columns at a common address point.
use super::{eq_table, Vec, F};
use spliff_core::field::{red128_p60, wide_mul, P60};

/// Split the address so the low equality table has at most 256 entries.
/// A 16-bit ROM needs two 256-element tables and one extension product
/// per block per column. All products inside a block are by base scalars.
pub(super) fn evaluate(cols: &[Vec<i64>], mix: &[F], point: &[F]) -> F {
    let split = point.len().div_ceil(2).min(8);
    let low = eq_table(&point[..split]);
    let high = eq_table(&point[split..]);
    let column = |(&a, col): (&F, &Vec<i64>)| {
        let total = F::sum_products(
            col.chunks_exact(low.len())
                .zip(&high)
                .map(|(block, &weight)| (weight, rom_col_dot(block, &low))),
        );
        a.mul(total)
    };
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if cols.len() >= 4 && point.len() >= 8 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        return mix
            .par_iter()
            .zip(cols.par_iter())
            .map(column)
            .reduce(|| F::ZERO, F::add);
    }
    mix.iter().zip(cols).map(column).fold(F::ZERO, F::add)
}

#[inline]
fn rom_col_dot(block: &[i64], low: &[F]) -> F {
    // Every product is below 2^120. Even 256 terms fit exactly in u128.
    debug_assert!(block.len() <= 256);
    let mut sum = [0u128; 4];
    for (&x, y) in block.iter().zip(low) {
        match x {
            0 => {}
            1 => {
                for (dst, limb) in sum.iter_mut().zip(y.0) {
                    *dst += u128::from(limb);
                }
            }
            _ => {
                let k = x.rem_euclid(P60 as i64) as u64;
                for (dst, limb) in sum.iter_mut().zip(y.0) {
                    *dst += wide_mul(k, limb);
                }
            }
        }
    }
    F(sum.map(red128_p60))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::links::protocol::point;
    use alloc::vec;
    use spliff_core::{field::signed60, Transcript};

    #[test]
    fn rom_dot_matches_each_signed_coefficient() {
        let mut tr = Transcript::new(&[7; 32], &[11; 32]);
        let mut values = point(&mut tr, b"rom", 256);
        values[..16].fill(F([P60 - 1; 4]));
        let coefficients = [0, 1, -1, i64::MIN, i64::MAX, -(P60 as i64), P60 as i64 + 5];
        let mut col = vec![1; 16];
        col.extend((16..values.len()).map(|i| coefficients[i % coefficients.len()]));
        for n in [0, 1, 15, 16, 17, 32, 67, 256] {
            let expected = col[..n].iter().zip(&values).fold(F::ZERO, |sum, (&k, &v)| {
                sum.add(v.scale(signed60(k.into())))
            });
            assert_eq!(rom_col_dot(&col[..n], &values[..n]), expected);
        }
        let largest = F([P60 - 1; 4]);
        assert_eq!(rom_col_dot(&[-1; 256], &[largest; 256]), F([256; 4]));
    }

    #[test]
    fn split_rom_matches_dense_mle() {
        let mut tr = Transcript::cascade();
        let mix = point(&mut tr, b"mix", 4);
        for bits in [0, 1, 7, 8, 9, 16, 17] {
            let r = point(&mut tr, b"address", bits);
            let eq = eq_table(&r);
            let cols: Vec<Vec<i64>> = (0..4)
                .map(|j| {
                    (0..eq.len())
                        .map(|i| ((i ^ j) as i64 * 31337) - 3)
                        .collect()
                })
                .collect();
            let mut expected = F::ZERO;
            for (&a, col) in mix.iter().zip(&cols) {
                let v = col
                    .iter()
                    .zip(&eq)
                    .fold(F::ZERO, |s, (&k, &e)| s.add(e.scale(signed60(k.into()))));
                expected = expected.add(a.mul(v));
            }
            assert_eq!(evaluate(&cols, &mix, &r), expected);
        }
    }
}
