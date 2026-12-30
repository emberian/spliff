//! Zhao, ePrint 2026/3579. One aggregate opening, independent uniform
//! ternary masks and uniform public matrices. The disclosure consists of
//! commitments and the two integer totals. Publishing individual openings
//! or projections of the messages is outside this experiment.
use super::{delegation::Threshold, Result};
use spliff_core::{field::B4_RANK, B4_N, B4_P1, B4_P2, P60, PM60_D, PM60_RANK, PM60_SLOTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskRing {
    Zhao12289,
    Zhao12251,
    /// Two independent keys AND independent masks, one per CRT limb.
    B4,
    Pm60,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskWidth {
    /// Per participant, per prime.
    pub polynomials: usize,
    /// True only under Theorem 1.3, including the two-honest case.
    pub proved_minimum: bool,
    pub max_passive_coalition: usize,
}

// For alpha = 1/a, these are lower bounds on -4096 log2 Z_alpha,
// Z_alpha = E[K^-alpha], Pr(K=1,2,3) = (2,4,3)/9, eq. (4.1).
// The test below certifies the direction of rounding with integers.
const MOMENTS: [(u64, u64); 5] = [(2, 1868), (4, 965), (8, 490), (16, 247), (32, 124)];

impl MaskRing {
    /// h commitment rows and b=1 binary message polynomial. The privacy
    /// target covers *all* static passive coalitions leaving two or more
    /// honest participants, hence also min(t-1,N-2). The maximum hybrid
    /// loss is N-1 even when fewer corruptions are allowed (Theorem 1.2).
    pub fn width(self, h: u32, threshold: Threshold, lambda: u32) -> Result<MaskWidth> {
        let n = threshold.custodians();
        if n < 2 || h == 0 || lambda == 0 {
            return Err("aggregate privacy requires N >= 2, h >= 1 and lambda >= 1".into());
        }
        let (p, d, r) = match self {
            Self::Zhao12289 => (12289, 1024, 1024),
            Self::Zhao12251 => (12251, 1024, 2),
            Self::B4 => (u64::from(B4_P1.max(B4_P2)), B4_N, B4_N),
            Self::Pm60 => (P60, PM60_D, PM60_SLOTS),
        };
        let exact = matches!(self, Self::Zhao12289 | Self::Zhao12251)
            && h == 1
            && lambda == 128
            && n <= 1024;
        let polynomials = if exact {
            // Sections 7.1–7.3. Fourteen fails for two honest parties.
            15
        } else {
            // Split the error budget between limbs in B4. No assumption
            // about the joint law of two hashes of a *shared* mask.
            let loss = u64::from(lambda)
                + u64::from(self == Self::B4)
                + ceil_log2(n as u64 - 1)
                + ceil_log2(r as u64);
            finite_width(d as u64, r as u64, u64::from(h) * ceil_log2(p), loss)
        };
        Ok(MaskWidth {
            polynomials: polynomials.try_into()?,
            proved_minimum: exact,
            max_passive_coalition: n - 2,
        })
    }
}

/// Convenience profiles. d=1024 uses Zhao's one-row split example.
/// Degrees 256 and 64 use SPLIFF's actual module ranks.
pub fn m_mask(d: usize, n: usize, t: usize, lambda: u32) -> Result<MaskWidth> {
    let (ring, rows) = match d {
        1024 => (MaskRing::Zhao12289, 1),
        B4_N => (MaskRing::B4, B4_RANK),
        PM60_D => (MaskRing::Pm60, PM60_RANK),
        _ => return Err("unknown mask profile (need modulus, degree, rank and splitting)".into()),
    };
    ring.width(rows as u32, Threshold::new(t, n)?, lambda)
}

fn ceil_log2(n: u64) -> u64 {
    u64::from(u64::BITS - (n - 1).leading_zeros())
}

// Sufficient finite certificate. The O(log n / sqrt n) remainder in
// Corollary 4.1 cannot certify a 2^-128 tail. Use (6.1), (6.4), (6.12)
// and the fixed-window argument in the proof of Proposition 7.2.
// For support j, u=d*j/r coefficients per column determine the projection
// after the rest are fixed. Thus, conditional on Z, every collision term
// is at most prod(1/K) on the SAME first u coefficients of each column.
// Jensen + capping bounds the contribution to D by
//   (binom(r,j) p^(h*u))^alpha Z_alpha^(m*u).
// Alternatively, a=floor(r/j) complete windows in (6.4) give
//   sqrt(binom(r,j) p^(h*u) b_a^(m*u)).
// Allocate 1/r of the target to each j. All comparisons round outwards.
fn finite_width(d: u64, r: u64, output_bits: u64, loss: u64) -> u64 {
    (1..=r)
        .map(|j| {
            let u = (d / r) * j;
            let count = r.min(j.min(r - j) * ceil_log2(r));
            let bits = count + output_bits * u;
            let fractional = MOMENTS
                .iter()
                .map(|&(a, z)| ((loss * a + bits) * (4096 / a)).div_ceil(z * u))
                .min()
                .unwrap();
            // Lower bounds on -256 log2 b_a for the available complete windows.
            let rate = match r / j {
                1 => 217,
                2..=3 => 357,
                4..=7 => 508,
                8..=15 => 644,
                _ => 774,
            };
            fractional.min(((2 * loss + bits) * 256).div_ceil(rate * u))
        })
        .max()
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    #[test]
    fn moment_enclosures() {
        // Round both irrational roots upwards at 32 fractional bits.
        for (a, z) in MOMENTS {
            let scale = 1u64 << 32;
            let root = |k: u64| {
                let mut lo = 0;
                let mut hi = scale;
                while hi - lo > 1 {
                    let x = (lo + hi) / 2;
                    if BigUint::from(x).pow(a as u32) * k >= BigUint::from(scale).pow(a as u32) {
                        hi = x;
                    } else {
                        lo = x;
                    }
                }
                hi
            };
            let num = 2 * scale + 4 * root(2) + 3 * root(3);
            assert!(
                (BigUint::from(num).pow(4096) << z as usize) <= BigUint::from(9 * scale).pow(4096)
            );
        }
        // b_a is the central coefficient of ((1,5,15,5,1)/27)^a
        // by (6.2) and orthogonality (2a < p).
        let mut poly = vec![BigUint::from(1u32)];
        for a in 1usize..=16 {
            let mut next = vec![BigUint::default(); poly.len() + 4];
            for (i, v) in poly.iter().enumerate() {
                for (j, k) in [1u32, 5, 15, 5, 1].into_iter().enumerate() {
                    next[i + j] += v * k;
                }
            }
            poly = next;
            if a.is_power_of_two() {
                let bits = [217usize, 357, 508, 644, 774][a.ilog2() as usize];
                assert!((poly[2 * a].pow(256) << bits) <= BigUint::from(27u32).pow(256 * a as u32));
            }
        }
    }

    #[test]
    fn concrete_profiles() -> Result<()> {
        for (t, n) in [(1, 2), (2, 3), (3, 5), (7, 11), (16, 24), (1024, 1024)] {
            let threshold = Threshold::new(t, n)?;
            for ring in [MaskRing::Zhao12289, MaskRing::Zhao12251] {
                let bound = ring.width(1, threshold, 128)?;
                assert!(bound.proved_minimum);
                assert_eq!(
                    (bound.polynomials, bound.max_passive_coalition),
                    (15, n - 2)
                );
                assert!(!ring.width(2, threshold, 128)?.proved_minimum);
            }
            for d in [B4_N, PM60_D] {
                let bound = m_mask(d, n, t, 128)?;
                assert!(!bound.proved_minimum);
                assert!(bound.polynomials > 15);
                assert!(m_mask(d, n, t, 192)?.polynomials >= bound.polynomials);
            }
        }
        assert!(!m_mask(1024, 1025, 2, 128)?.proved_minimum);
        let committee = Threshold::new(16, 24)?;
        for (rows, expected) in [(5, 172), (6, 205)] {
            assert_eq!(
                MaskRing::B4.width(rows, committee, 128)?.polynomials,
                expected
            );
        }
        assert_eq!(
            m_mask(B4_N, 24, 16, 128)?,
            MaskRing::B4.width(B4_RANK as u32, committee, 128)?
        );
        assert_eq!(m_mask(B4_N, 24, 16, 128)?.polynomials, 205);
        for (rows, expected) in [(1, 74), (20, 1283), (24, 1534)] {
            assert_eq!(
                MaskRing::Pm60.width(rows, committee, 128)?.polynomials,
                expected
            );
        }
        assert_eq!(
            m_mask(PM60_D, 24, 16, 128)?,
            MaskRing::Pm60.width(PM60_RANK as u32, committee, 128)?
        );
        assert!(m_mask(1024, 1, 1, 128).is_err());
        assert!(m_mask(1024, 5, 6, 128).is_err());
        assert!(m_mask(1024, 3, 0, 128).is_err());
        Ok(())
    }
}
