//! Exact 3-way All-`Bin1` Tensor projection (`R = 768` independent rows).
//!
//! Row `k` is `J_k = s1_k ⊗ s2_k ⊗ b3_k` where `s1_k ∈ Bin1^{n1}`, `s2_k ∈ Bin1^{n2}`,
//! and `b3_k ∈ Bin1^{n3}` (`n1 * n2 * n3 = 2^{log_m}`, each entry `bit0 - bit1 ∈ {-1, 0, +1}`
//! with weights `1/4, 1/2, 1/4`).
//!
//! The three factors share one XOF stream in outer-to-inner order.
//! Each signed entry is the difference of two consecutive bits.

use alloc::{vec, vec::Vec};
use spliff_core::{Transcript, E4};

/// Three-factor clearing at 768 rows is bounded in ConfidenceTheorems.lean.
pub const R: usize = 768;
/// The largest factor occupies at most `768 × 8192` signed bytes (`6 MiB`).
/// The logical coordinate is a u64 even on 32-bit verifier targets.
pub const MAX_LOG_J: usize = 38;

/// Balanced 3-way all-`Bin1` tensor projection over `2^(l1 + l2 + l3)` coordinates.
pub struct TensorBin1 {
    pub l1: usize,
    pub l2: usize,
    pub l3: usize,
    /// `R` rows of `n1 = 1 << l1` `Bin1` values (`-1, 0, +1`, probs `1/4, 1/2, 1/4`).
    pub s1: Vec<i8>,
    /// `R` rows of `n2 = 1 << l2` `Bin1` values (`-1, 0, +1`, probs `1/4, 1/2, 1/4`).
    pub s2: Vec<i8>,
    /// `R` rows of `n3 = 1 << l3` `Bin1` values (`-1, 0, +1`, probs `1/4, 1/2, 1/4`).
    pub b3: Vec<i8>,
}

/// Decode complete groups of four in bounded scratch space. Each worker
/// reads its own byte range, including when a previous axis ended mid-block.
pub(crate) fn sample_bin1(xof: &mut blake3::OutputReader, len: usize) -> Option<Vec<i8>> {
    const CHUNK: usize = 16 * 1024;
    if len % 4 != 0 {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    out.resize(len, 0);
    let decode = |reader: &mut blake3::OutputReader, dst: &mut [i8]| {
        let mut bytes = [0u8; CHUNK / 4];
        reader.fill(&mut bytes[..dst.len() / 4]);
        for (group, &b) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&bytes) {
            *group = [0, 2, 4, 6]
                .map(|i| ((b >> i) & 1) as i8 - ((b >> (i + 1)) & 1) as i8);
        }
    };
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if len >= 8 * CHUNK && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let base = xof.position();
        let end = base.checked_add((len / 4) as u64)?;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(i, dst)| {
            let mut reader = xof.clone();
            reader.set_position(base + (i * (CHUNK / 4)) as u64);
            decode(&mut reader, dst);
        });
        xof.set_position(end);
        return Some(out);
    }
    for chunk in out.chunks_mut(CHUNK) {
        decode(xof, chunk);
    }
    Some(out)
}

fn eq_e4_seq(r: &[E4]) -> Vec<E4> {
    let mut v = vec![E4::ZERO; 1 << r.len()];
    v[0] = E4::ONE;
    for (i, &x) in r.iter().enumerate() {
        let n = 1 << i;
        for j in 0..n {
            v[j + n] = v[j].mul(x);
            v[j] = v[j].sub(v[j + n]);
        }
    }
    v
}

pub fn eq_e4(r: &[E4]) -> Vec<E4> {
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if r.len() >= 10 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let mid = r.len() / 2;
        let lo = eq_e4_seq(&r[..mid]);
        let hi = eq_e4_seq(&r[mid..]);
        let lo_len = lo.len();
        let mut out = vec![E4::ZERO; 1 << r.len()];
        out.par_chunks_mut(lo_len)
            .zip(hi.par_iter())
            .for_each(|(chunk, &h)| {
                for (dst, &l) in chunk.iter_mut().zip(&lo) {
                    *dst = h.mul(l);
                }
            });
        return out;
    }
    eq_e4_seq(r)
}

#[inline]
pub(crate) fn signed_dot(w: &[i8], eq: &[E4]) -> E4 {
    use spliff_core::field::{add60, canon60, P60};
    let mut total = [0; 4];
    // Each term is in [0, P60]. Even sixteen copies of P60 fit in
    // u64. Avoid branching on two independent bits per coefficient.
    for (wc, ec) in w.chunks(16).zip(eq.chunks(16)) {
        let mut sum = [0u64; 4];
        for (&c, e) in wc.iter().zip(ec) {
            let pos = u64::from(c == 1).wrapping_neg();
            let neg = u64::from(c == -1).wrapping_neg();
            for (a, x) in sum.iter_mut().zip(e.0) {
                *a += (x & pos) | ((P60 - x) & neg);
            }
        }
        for (dst, x) in total.iter_mut().zip(sum) {
            *dst = add60(*dst, canon60((x & ((1 << 60) - 1)) + (x >> 60) * 399));
        }
    }
    E4(total)
}

/// Cache each axis only within one verified transcript. Tables often
/// have identical wire coordinates and distinct Boolean table prefixes.
pub(crate) struct Projections<'a> {
    tensor: &'a TensorBin1,
    axes: [Vec<(Vec<E4>, Vec<E4>)>; 3],
}

impl Projections<'_> {
    fn axis<'a>(cache: &'a mut Vec<(Vec<E4>, Vec<E4>)>, matrix: &[i8], point: &[E4]) -> &'a [E4] {
        if let Some(i) = cache.iter().position(|(p, _)| p == point) {
            return &cache[i].1;
        }
        // High Boolean coordinates restrict the MLE to one contiguous
        // slice. This also avoids scanning the padding of narrow tables.
        let n = 1 << point.len();
        let mut bits = point.len();
        let mut offset = 0;
        while bits != 0 {
            match point[bits - 1] {
                E4::ONE => offset |= 1 << (bits - 1),
                E4::ZERO => (),
                _ => break,
            }
            bits -= 1;
        }
        let eq = eq_e4(&point[..bits]);
        let row = |x: &[i8]| signed_dot(&x[offset..offset + eq.len()], &eq);
        let serial = || matrix.chunks_exact(n).map(row).collect::<Vec<_>>();
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let values = if eq.len() >= 128 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            matrix.par_chunks_exact(n).map(row).collect()
        } else {
            serial()
        };
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        let values = serial();
        // Bound retained memory independently of the table count.
        if cache.len() == 8 {
            cache.swap_remove(0);
        }
        cache.push((point.to_vec(), values));
        &cache.last().unwrap().1
    }

    pub(crate) fn evaluate(&mut self, eta: &[E4], r: &[E4]) -> Option<E4> {
        let t = self.tensor;
        if eta.len() != R || r.len() != t.l1 + t.l2 + t.l3 {
            return None;
        }
        let [a, b, c] = &mut self.axes;
        let v1 = Self::axis(a, &t.s1, &r[t.l3 + t.l2..]);
        let v2 = Self::axis(b, &t.s2, &r[t.l3..t.l3 + t.l2]);
        let v3 = Self::axis(c, &t.b3, &r[..t.l3]);
        Some((0..R).fold(E4::ZERO, |sum, k| {
            sum.add(eta[k].mul(v1[k].mul(v2[k]).mul(v3[k])))
        }))
    }
}

impl TensorBin1 {
    pub(crate) fn projections(&self) -> Projections<'_> {
        Projections {
            tensor: self,
            axes: Default::default(),
        }
    }

    /// Axis widths in outer-to-inner order for a virtual coordinate.
    pub fn dimensions(log_m: usize) -> Option<(usize, usize, usize)> {
        if log_m > MAX_LOG_J {
            return None;
        }
        let l3 = log_m / 3;
        let l2 = (log_m - l3) / 2;
        Some((log_m - l3 - l2, l2, l3))
    }

    pub fn new(tr: &mut Transcript, log_m: usize) -> Option<Self> {
        let (l1, l2, l3) = Self::dimensions(log_m)?;
        let (n1, n2, n3) = (1usize << l1, 1usize << l2, 1usize << l3);

        let mut xof =
            blake3::Hasher::new_keyed(&tr.squeeze_digest(b"tensor-bin1/v3")).finalize_xof();

        let s1 = sample_bin1(&mut xof, R * n1)?;
        let s2 = sample_bin1(&mut xof, R * n2)?;
        let b3 = sample_bin1(&mut xof, R * n3)?;
        Some(Self {
            l1,
            l2,
            l3,
            s1,
            s2,
            b3,
        })
    }

    /// Evaluate `\sum_{k<R} eta[k] * \tilde{J_k}(r)` where `r` is ordered LSB-first:
    /// `r[0..l3]` selects `i3`, `r[l3..l3+l2]` selects `i2`, `r[l3+l2..]` selects `i1`.
    pub fn evaluate(&self, eta: &[E4], r: &[E4]) -> Option<E4> {
        self.projections().evaluate(eta, r)
    }

    /// Exact integer projection `J * x` for a binary column `x ∈ {0,1}^m` (packed LSB-first in `u64`s).
    pub fn apply_bits(&self, bits: &[u64], m: usize) -> [i32; R] {
        assert!(bits.len() >= m.div_ceil(64));
        let (n1, n2, n3) = (1usize << self.l1, 1usize << self.l2, 1usize << self.l3);
        assert!(m as u64 <= 1u64 << (self.l1 + self.l2 + self.l3));
        let mut out = [0i32; R];
        let project = |(k, result): (usize, &mut i32)| {
            let s1 = &self.s1[k * n1..(k + 1) * n1];
            let s2 = &self.s2[k * n2..(k + 1) * n2];
            let b3 = &self.b3[k * n3..(k + 1) * n3];
            // Every full inner axis starts on a word boundary. The signs
            // are public and reused for all outer coordinates of this row.
            let mut masks = [(0u64, 0u64); (1 << (MAX_LOG_J / 3)) / 64];
            for (mask, signs) in masks.iter_mut().zip(b3.chunks_exact(64)) {
                for (i, &sign) in signs.iter().enumerate() {
                    mask.0 |= u64::from(sign == 1) << i;
                    mask.1 |= u64::from(sign == -1) << i;
                }
            }
            let mut acc = 0i64;
            for i1 in 0..n1 {
                if s1[i1] == 0 {
                    continue;
                }
                let base1 = (i1 as u64) << (self.l2 + self.l3);
                if base1 >= m as u64 {
                    break;
                }
                let base1 = base1 as usize;
                let mut acc1 = 0i64;
                for i2 in 0..n2 {
                    if s2[i2] == 0 {
                        continue;
                    }
                    let Some(base2) = base1.checked_add(i2 << self.l3).filter(|&base| base < m)
                    else {
                        break;
                    };
                    let limit = n3.min(m - base2);
                    let mut acc2 = 0i64;
                    let words = limit / 64;
                    for (i, &(pos, neg)) in masks[..words].iter().enumerate() {
                        let word = bits[base2 / 64 + i];
                        acc2 += i64::from((word & pos).count_ones())
                            - i64::from((word & neg).count_ones());
                    }
                    for i3 in words * 64..limit {
                        let idx = base2 + i3;
                        let bit = (bits[idx / 64] >> (idx % 64)) & 1;
                        acc2 += i64::from(b3[i3]) * bit as i64;
                    }
                    acc1 += i64::from(s2[i2]) * acc2;
                }
                acc += i64::from(s1[i1]) * acc1;
            }
            *result = i32::try_from(acc).expect("projection exceeds i32");
        };
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if m >= 512 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            out.par_iter_mut().enumerate().for_each(project);
            return out;
        }
        out.iter_mut().enumerate().for_each(project);
        out
    }

    /// Reference transpose for the original small domains only.
    /// Use evaluate for arbitrary points of a large tensor.
    pub fn transpose(&self, eta: &[E4]) -> Vec<E4> {
        assert!(self.l1 + self.l2 + self.l3 <= 27, "dense tensor too large");
        let (n1, n2, n3) = (1usize << self.l1, 1usize << self.l2, 1usize << self.l3);
        let mut out = vec![E4::ZERO; n1 * n2 * n3];
        for k in 0..R {
            let e = eta[k];
            let s1 = &self.s1[k * n1..(k + 1) * n1];
            let s2 = &self.s2[k * n2..(k + 1) * n2];
            let b3 = &self.b3[k * n3..(k + 1) * n3];
            for i1 in 0..n1 {
                let e1 = match s1[i1] {
                    1 => e,
                    -1 => E4::ZERO.sub(e),
                    _ => continue,
                };
                for i2 in 0..n2 {
                    let e2 = match s2[i2] {
                        1 => e1,
                        -1 => E4::ZERO.sub(e1),
                        _ => continue,
                    };
                    let dst = &mut out[((i1 << self.l2) + i2) << self.l3..][..n3];
                    for (d, &w) in dst.iter_mut().zip(b3) {
                        if w == 1 {
                            *d = d.add(e2);
                        } else if w == -1 {
                            *d = d.sub(e2);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::field::signed60;

    #[test]
    fn bin1_chunks_preserve_the_stream_and_signed_bit_order() {
        let mut reader = blake3::Hasher::new_keyed(&[13; 32]).finalize_xof();
        let mut reference = reader.clone();
        for n in [4, 16384, 16388, 131072, 131084, 16] {
            let mut bytes = vec![0; n / 4];
            reference.fill(&mut bytes);
            let got = sample_bin1(&mut reader, n).unwrap();
            for (i, &x) in got.iter().enumerate() {
                let pair = bytes[i / 4] >> (2 * (i % 4));
                assert_eq!(x, (pair & 1) as i8 - ((pair >> 1) & 1) as i8);
            }
        }
    }

    #[test]
    fn packed_projection_handles_partial_words() {
        let mut tr = Transcript::cascade();
        let j = TensorBin1::new(&mut tr, 21).unwrap();
        let bits = [0x3af1_8bb2_c04e_51bd_u64; 10];
        let n = 597;
        for (k, got) in j.apply_bits(&bits, n).into_iter().enumerate() {
            let want: i32 = (0..n).map(|i| {
                let bit = (bits[i / 64] >> (i % 64)) & 1;
                let sign = j.s1[k * 128] * j.s2[k * 128 + i / 128] * j.b3[k * 128 + i % 128];
                i32::from(sign) * bit as i32
            }).sum();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn large_tensor_selects_high_coordinate() {
        let mut tr = Transcript::new(&[8; 32], &[3; 32]);
        for bits in [28, 32, 33, 36, 37, MAX_LOG_J] {
            let j = TensorBin1::new(&mut tr, bits).unwrap();
            let eta: Vec<_> = (0..R).map(|_| tr.draw_e4(b"eta")).collect();
            let r = vec![E4::ONE; bits];
            let mut want = E4::ZERO;
            for k in 0..R {
                let x = j.s1[((k + 1) << j.l1) - 1]
                    * j.s2[((k + 1) << j.l2) - 1]
                    * j.b3[((k + 1) << j.l3) - 1];
                want = want.add(eta[k].scale(signed60(x.into())));
            }
            assert_eq!(j.evaluate(&eta, &r), Some(want));
        }
        assert!(TensorBin1::new(&mut tr, MAX_LOG_J + 1).is_none());
    }

    #[test]
    fn tensor_bin1_matches_dense_and_bits() {
        let mut tr = Transcript::new(&[7; 32], &[9; 32]);
        for log_m in [0, 3, 6, 10, 13] {
            let j = TensorBin1::new(&mut tr, log_m).unwrap();
            let eta: Vec<_> = (0..R).map(|_| tr.draw_e4(b"eta")).collect();
            let r: Vec<_> = (0..log_m).map(|_| tr.draw_e4(b"r")).collect();
            let dense = j.transpose(&eta);
            let eq = eq_e4(&r);
            let expected = dense
                .iter()
                .zip(&eq)
                .fold(E4::ZERO, |acc, (&a, &b)| acc.add(a.mul(b)));
            assert_eq!(j.evaluate(&eta, &r), Some(expected));

            let m = ((1usize << log_m) * 3 / 4).max(1);
            let mut bits = vec![0u64; m.div_ceil(64)];
            for idx in 0..m {
                if (idx * 7 + 3) % 5 < 2 {
                    bits[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            let y = j.apply_bits(&bits, m);
            let lhs = eta.iter().zip(y).fold(E4::ZERO, |acc, (&e, v)| {
                acc.add(e.scale(signed60(v.into())))
            });
            let rhs = (0..m).fold(E4::ZERO, |acc, idx| {
                if (bits[idx / 64] >> (idx % 64)) & 1 != 0 {
                    acc.add(dense[idx])
                } else {
                    acc
                }
            });
            assert_eq!(lhs, rhs);
        }
    }

    #[test]
    fn clears_tooth13_half_integer_blindspot() {
        // Under Rademacher outer factors s1, s2 ∈ {-1,+1}^2, the all-ones
        // half-integer vector x = (1/2) * 1 has even inner product <s1 ⊗ s2 ⊗ b3, 1>
        // with probability 1 (Tooth 13). All-Bin1 catches it on ~1/8 of rows.
        let mut tr = Transcript::new(&[13; 32], &[13; 32]);
        let j = TensorBin1::new(&mut tr, 3).unwrap();
        let bits = [0xffu64];
        let y = j.apply_bits(&bits, 8);
        let odd_rows = y.iter().filter(|&&v| v & 1 != 0).count();
        assert!(
            odd_rows > 50,
            "expected ~128 odd rows clearing 1/2-witness, got {odd_rows}"
        );
    }
}
