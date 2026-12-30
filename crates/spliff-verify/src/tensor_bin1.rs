//! Exact 3-way All-`Bin1` Tensor projection (`R = 1024` independent rows).
//!
//! Row `k` is `J_k = s1_k ⊗ s2_k ⊗ b3_k` where `s1_k ∈ Bin1^{n1}`, `s2_k ∈ Bin1^{n2}`,
//! and `b3_k ∈ Bin1^{n3}` (`n1 * n2 * n3 = 2^{log_m}`, each entry `bit0 - bit1 ∈ {-1, 0, +1}`
//! with weights `1/4, 1/2, 1/4`).
//!
//! **Exact CLT-free discrete fractional clearing (`< 2^-197`, `ConfidenceTheorems.tensor_bin1_fractional_clearing`):**
//! Unlike Rademacher `{-1, +1}` outer factors (which suffer the `mod 2` `2×2` blindspot of
//! `DesignLaws.tooth13_rademacher_tensor_mod2_blindspot`), sampling every tensor factor from `Bin1`
//! clears any reduced rational `x = u/nu` with `nu ∤ u_{i1,i2,i3}` with probability `>= 1/8` per row
//! (`<= 7/8` pass rate per row). Across `R = 1024` (`16 * 64`, exact power-of-two `FoldedLayout` stride)
//! independent rows, the exact CLT-free error is `(7/8)^1024 < 2^-197`.
//!
//! Evaluation visits `1024 * (n1 + n2 + n3)` signed entries (50% zeros per factor, 75% zero outer products).
//! Each factor fits in `<= 8 MiB` even at `MAX_LOG_J = 38`.

use alloc::{vec, vec::Vec};
use spliff_core::{Transcript, E4};

pub const R: usize = 1024;
/// The largest factor occupies at most `1024 × 8192` signed bytes (`8 MiB`).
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
fn signed_dot(w: &[i8], eq: &[E4]) -> E4 {
    const MASK60: u64 = (1u64 << 60) - 1;
    let mut total = [0u64; 4];
    for (wc, ec) in w.chunks(15).zip(eq.chunks(15)) {
        let mut pos = [0u64; 4];
        let mut neg = [0u64; 4];
        for (&c, e) in wc.iter().zip(ec) {
            if c == 1 {
                pos[0] += e.0[0];
                pos[1] += e.0[1];
                pos[2] += e.0[2];
                pos[3] += e.0[3];
            } else if c == -1 {
                neg[0] += e.0[0];
                neg[1] += e.0[1];
                neg[2] += e.0[2];
                neg[3] += e.0[3];
            }
        }
        for i in 0..4 {
            let p = spliff_core::field::canon60((pos[i] & MASK60) + (pos[i] >> 60) * 399);
            let n = spliff_core::field::canon60((neg[i] & MASK60) + (neg[i] >> 60) * 399);
            total[i] = spliff_core::field::add60(total[i], spliff_core::field::sub60(p, n));
        }
    }
    E4(total)
}

impl TensorBin1 {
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

        let mut xof = blake3::Hasher::new_keyed(&tr.squeeze_digest(b"tensor-bin1/v2")).finalize_xof();

        let mut sample_bin1 = |len: usize| -> Vec<i8> {
            let mut raw = vec![0u8; len.div_ceil(4)];
            xof.fill(&mut raw);
            let mut out = Vec::with_capacity(len);
            for b in raw {
                for shift in [0, 2, 4, 6] {
                    if out.len() == len {
                        break;
                    }
                    let v = ((b >> shift) & 1) as i8 - ((b >> (shift + 1)) & 1) as i8;
                    out.push(v);
                }
            }
            out
        };

        let s1 = sample_bin1(R * n1);
        let s2 = sample_bin1(R * n2);
        let b3 = sample_bin1(R * n3);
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
        if eta.len() != R || r.len() != self.l1 + self.l2 + self.l3 {
            return None;
        }
        let eq3 = eq_e4(&r[..self.l3]);
        let eq2 = eq_e4(&r[self.l3..self.l3 + self.l2]);
        let eq1 = eq_e4(&r[self.l3 + self.l2..]);
        let (n1, n2, n3) = (eq1.len(), eq2.len(), eq3.len());
        let eval_row = |k: usize| -> E4 {
            let v1 = signed_dot(&self.s1[k * n1..(k + 1) * n1], &eq1);
            let v2 = signed_dot(&self.s2[k * n2..(k + 1) * n2], &eq2);
            let v3 = signed_dot(&self.b3[k * n3..(k + 1) * n3], &eq3);
            eta[k].mul(v1.mul(v2).mul(v3))
        };
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        {
            use rayon::prelude::*;
            if n1 + n2 + n3 >= 64 && rayon::current_num_threads() > 1 {
                let sum = (0..R)
                    .into_par_iter()
                    .map(eval_row)
                    .reduce(|| E4::ZERO, E4::add);
                return Some(sum);
            }
        }
        let mut sum = E4::ZERO;
        for k in 0..R {
            sum = sum.add(eval_row(k));
        }
        Some(sum)
    }

    /// Exact integer projection `J * x` for a binary column `x ∈ {0,1}^m` (packed LSB-first in `u64`s).
    pub fn apply_bits(&self, bits: &[u64], m: usize) -> [i32; R] {
        assert!(bits.len() >= m.div_ceil(64));
        let (n1, n2, n3) = (1usize << self.l1, 1usize << self.l2, 1usize << self.l3);
        let mut out = [0i32; R];
        for k in 0..R {
            let s1 = &self.s1[k * n1..(k + 1) * n1];
            let s2 = &self.s2[k * n2..(k + 1) * n2];
            let b3 = &self.b3[k * n3..(k + 1) * n3];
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
                    for i3 in 0..limit {
                        let idx = base2 + i3;
                        if (bits[idx / 64] >> (idx % 64)) & 1 != 0 {
                            acc2 += i64::from(b3[i3]);
                        }
                    }
                    acc1 += i64::from(s2[i2]) * acc2;
                }
                acc += i64::from(s1[i1]) * acc1;
            }
            out[k] = i32::try_from(acc).expect("projection exceeds i32");
        }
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
            let lhs = eta
                .iter()
                .zip(y)
                .fold(E4::ZERO, |acc, (&e, v)| acc.add(e.scale(signed60(v.into()))));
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
