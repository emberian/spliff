//! Kestrel §3.4. The second matrix acts on all first-level
//! outputs, i.e. J2 (I_blocks ⊗ J1). Both matrices have 256 rows.
use super::protocol::eq_table;
use crate::tensor_bin1::{sample_bin1, signed_dot};
use alloc::{vec, vec::Vec};
use spliff_core::{Transcript, E4 as F};
pub const R: usize = 256;
pub struct Bin1 {
    pub low: usize,
    pub blocks: usize,
    pub inner: Vec<i8>,
    pub outer: Vec<i8>,
}
fn sample(tr: &mut Transcript, label: &[u8], len: usize) -> Option<Vec<i8>> {
    let mut rng = blake3::Hasher::new_keyed(&tr.squeeze_digest(label)).finalize_xof();
    sample_bin1(&mut rng, len)
}
/// Evaluate a single J_row ⊗ J_col summand without expanding the
/// product. Columns occupy the low bits of the multilinear point.
/// The full chain below shares the same inner products across 256 rows.
pub fn tensor_mle(row: &[i8], col: &[i8], point: &[F]) -> Option<F> {
    if !row.len().is_power_of_two()
        || !col.len().is_power_of_two()
        || row.iter().chain(col).any(|v| v.unsigned_abs() > 1)
    {
        return None;
    }
    let low = col.len().ilog2() as usize;
    if point.len() != low + row.len().ilog2() as usize {
        return None;
    }
    Some(signed_dot(row, &eq_table(&point[low..])).mul(signed_dot(col, &eq_table(&point[..low]))))
}

impl Bin1 {
    /// Number of signed bytes in each factor, without sampling the transcript.
    pub fn factor_lengths(log_m: usize) -> Option<(usize, usize)> {
        // Balance n1 and n2=256*blocks, retaining power-of-two factors.
        let low = (log_m.checked_add(8)? / 2).min(log_m);
        if log_m - low > 16 || log_m >= usize::BITS as usize {
            return None;
        }
        let blocks = 1usize << (log_m - low);
        let inner = R.checked_mul(1usize << low)?;
        let outer = (R * R).checked_mul(blocks)?;
        (inner.max(outer) <= isize::MAX as usize).then_some((inner, outer))
    }
    pub fn new(tr: &mut Transcript, log_m: usize) -> Option<Self> {
        let (inner, outer) = Self::factor_lengths(log_m)?;
        Some(Self {
            low: (inner / R).ilog2() as usize,
            blocks: outer / (R * R),
            inner: sample(tr, b"Bin1-inner", inner)?,
            outer: sample(tr, b"Bin1-outer", outer)?,
        })
    }
    /// O(256 * (n1 + n2)) using only the two factors. No M-entry array.
    pub fn evaluate(&self, eta: &[F], r: &[F]) -> Option<F> {
        if eta.len() != R || r.len() != self.low + self.blocks.ilog2() as usize {
            return None;
        }
        let low = eq_table(&r[..self.low]);
        let high = eq_table(&r[self.low..]);
        let inner = |i: usize| signed_dot(&self.inner[i * low.len()..][..low.len()], &low);
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let tmp = if self.inner.len() >= 131_072 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let mut tmp = [F::ZERO; R];
            tmp.par_iter_mut().enumerate().for_each(|(i, v)| *v = inner(i));
            tmp
        } else {
            core::array::from_fn(inner)
        };
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        let tmp: [F; R] = core::array::from_fn(inner);
        let n = R * self.blocks;
        let project = |(&a, row): (&F, &[i8])| {
            let v = F::sum_products(high.iter().zip(row.chunks_exact(R))
                .map(|(&b, block)| (b, signed_dot(block, &tmp))));
            a.mul(v)
        };
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if self.outer.len() >= 131_072 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            return Some(eta.par_iter().zip(self.outer.par_chunks_exact(n))
                .map(project).reduce(|| F::ZERO, F::add));
        }
        Some(eta.iter().zip(self.outer.chunks_exact(n)).map(project).fold(F::ZERO, F::add))
    }
    /// Dense prover table for the product sumcheck.
    pub fn transpose(&self, eta: &[F]) -> Vec<F> {
        let mut mid = vec![F::ZERO; R * self.blocks];
        for (&a, row) in eta.iter().zip(self.outer.chunks_exact(R * self.blocks)) {
            axpy(&mut mid, a, row);
        }
        let n = 1 << self.low;
        let mut out = vec![F::ZERO; self.blocks * n];
        for (dst, block) in out.chunks_exact_mut(n).zip(mid.chunks_exact(R)) {
            for (&a, row) in block.iter().zip(self.inner.chunks_exact(n)) {
                axpy(dst, a, row);
            }
        }
        out
    }
    /// Exact integer product for the no-sumcheck linear-only case.
    pub fn apply(&self, x: &[i16]) -> [i64; R] {
        let n = 1 << self.low;
        let mut mid = vec![0i64; R * self.blocks];
        for (dst, block) in mid.chunks_exact_mut(R).zip(x.chunks(n)) {
            for (v, row) in dst.iter_mut().zip(self.inner.chunks_exact(n)) {
                *v = row
                    .iter()
                    .zip(block)
                    .map(|(&w, &b)| i64::from(w) * i64::from(b))
                    .sum();
            }
        }
        core::array::from_fn(|i| {
            self.outer[i * mid.len()..]
                .iter()
                .zip(&mid)
                .map(|(&w, &v)| i64::from(w) * v)
                .sum()
        })
    }
}
fn axpy(dst: &mut [F], a: F, row: &[i8]) {
    for (v, &w) in dst.iter_mut().zip(row) {
        match w {
            1 => *v = v.add(a),
            -1 => *v = v.sub(a),
            _ => {}
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_matches_dense_and_integer() {
        let mut tr = Transcript::new(&[1; 32], &[2; 32]);
        for d in [0, 5, 11, 14] {
            let j = Bin1::new(&mut tr, d).unwrap();
            let r: Vec<_> = (0..d).map(|_| tr.draw_e4(b"point")).collect();
            let eta: Vec<_> = (0..R).map(|_| tr.draw_e4(b"row")).collect();
            let dense = j.transpose(&eta);
            let row = &j.outer[..j.blocks];
            let col = &j.inner[..1 << j.low];
            let expanded: Vec<_> = row
                .iter()
                .flat_map(|&a| col.iter().map(move |&b| a * b))
                .collect();
            assert_eq!(
                tensor_mle(row, col, &r),
                Some(signed_dot(&expanded, &eq_table(&r)))
            );
            let expected = dense
                .iter()
                .zip(eq_table(&r))
                .fold(F::ZERO, |a, (&x, y)| a.add(x.mul(y)));
            assert_eq!(j.evaluate(&eta, &r), Some(expected));
            let x: Vec<_> = (0..dense.len()).map(|i| (i % 31) as i16 - 15).collect();
            let dot = |a: &[F], v: &[i64]| {
                a.iter().zip(v).fold(F::ZERO, |acc, (&w, &b)| {
                    acc.add(w.scale(spliff_core::field::signed60(b.into())))
                })
            };
            assert_eq!(
                dot(&eta, &j.apply(&x)),
                dot(&dense, &x.iter().map(|&v| v as i64).collect::<Vec<_>>())
            );
        }
    }
}
