//! Exact integer lift of the two independent B4 polynomials. For each
//! key use its native NTT and a second NTT of *that same integer key*
//! over the other prime. Combining the two backend images as a CRT pair
//! would instead mix unrelated polynomials.
use crate::FoldedTableState;
use rayon::prelude::*;
#[path = "prefold.rs"]
mod prefold;
pub use prefold::PlaneFold;
use spliff_core::{
    b4::{spectrum, transform, BlockKey, IMAGE, PRIMES},
    field::B4_RANK as R,
    B4Ring, B4_N as N, B4_P1, B4_P2, P60,
};

#[derive(Debug, PartialEq, Eq)]
pub enum BridgeError {
    Shape,
    NonCanonical,
    Wrap,
    Residue { index: usize },
    Quotient { index: usize },
}

pub struct Bridge {
    /// Coefficient order [rank, prime, coefficient].
    pub image: Vec<u32>,
    pub quotient: Vec<i32>,
}

const P: i64 = B4_P1 as i64;
const Q: i64 = B4_P2 as i64;
const _: () = assert!(P < Q && Q < 1 << 31);
const MODULUS: i64 = P * Q;
const INV: i64 = {
    let (mut v, mut e, mut a) = (1, Q - 2, P);
    while e > 0 {
        if e & 1 == 1 {
            v = v * a % Q;
        }
        a = a * a % Q;
        e >>= 1;
    }
    v
};

/// Center the CRT lift of two canonical residues of one polynomial.
/// Both products fit in 62 bits because the primes are below 2^31.
#[inline]
pub(crate) fn centered(a: u32, b: u32) -> i64 {
    let a = i64::from(a);
    let t = ((i64::from(b) - a) * INV).rem_euclid(Q);
    let x = a + P * t;
    if x > MODULUS / 2 {
        x - MODULUS
    } else {
        x
    }
}

fn dot(key: &[B4Ring], z: &[B4Ring], rank: usize) -> B4Ring {
    dot_pairs(key[rank..].iter().step_by(R).zip(z))
}

fn dot_pairs<'a>(pairs: impl Iterator<Item = (&'a B4Ring, &'a B4Ring)>) -> B4Ring {
    let mut a = [0u128; N];
    let mut b = [0u128; N];
    for (k, w) in pairs {
        for i in 0..N {
            a[i] += u128::from(u64::from(k.p1[i]) * u64::from(w.p1[i]));
            b[i] += u128::from(u64::from(k.p2[i]) * u64::from(w.p2[i]));
        }
    }
    let mut result = B4Ring {
        p1: a.map(|x| (x % B4_P1 as u128) as u32),
        p2: b.map(|x| (x % B4_P2 as u128) as u32),
    };
    transform(&mut result, true);
    result
}
impl Bridge {
    pub fn checked(key: &BlockKey, state: &FoldedTableState) -> Result<Self, BridgeError> {
        let bridge = Self::checked_split(key, state)?;
        // The direct relation projects the quotient into two short digits.
        if let Some(index) = bridge
            .quotient
            .iter()
            .position(|&v| !(-(1 << 23)..1 << 23).contains(&v))
        {
            return Err(BridgeError::Quotient { index });
        }
        Ok(bridge)
    }

    // The cascade encodes all four bytes of every signed quotient.
    // Keep the uniqueness, canonicality and PM60 no-wrap checks identical.
    pub(crate) fn checked_split(
        key: &BlockKey,
        state: &FoldedTableState,
    ) -> Result<Self, BridgeError> {
        let image = BlockKey::lift_image(&state.folded_b4_cm).ok_or(BridgeError::NonCanonical)?;
        Self::from_image(key, &state.folded_z, image)
    }

    fn from_image(key: &BlockKey, z: &[i32], image: Vec<u32>) -> Result<Self, BridgeError> {
        if z.is_empty() || z.len().div_ceil(N) > key.rings() {
            return Err(BridgeError::Shape);
        }
        // A priori l1 bound ensures uniqueness before centered reconstruction.
        let bound = z.iter().map(|v| i128::from(v.unsigned_abs())).sum::<i128>() * i128::from(Q - 1);
        if bound >= i128::from(MODULUS / 2) {
            return Err(BridgeError::Wrap);
        }
        let freq: Vec<_> = z
            .par_chunks(N)
            .map(|c| spectrum(c.iter().copied()))
            .collect();
        let mut quotient = vec![0; IMAGE];
        quotient
            .par_chunks_mut(2 * N)
            .enumerate()
            .try_for_each(|(rank, q)| {
                let native = dot(&key.native, &freq, rank);
                let cross = dot(&key.cross, &freq, rank);
                for (prime, p) in PRIMES.into_iter().enumerate() {
                    for j in 0..N {
                        let i = prime * N + j;
                        let index = rank * 2 * N + i;
                        let az = if prime == 0 {
                            centered(native.p1[j], cross.p2[j])
                        } else {
                            centered(cross.p1[j], native.p2[j])
                        };
                        let diff = az - i64::from(image[index]);
                        if az.unsigned_abs() >= P60 / 2 || diff.unsigned_abs() >= P60 / 2 {
                            return Err(BridgeError::Wrap);
                        }
                        if diff % i64::from(p) != 0 {
                            return Err(BridgeError::Residue { index });
                        }
                        let v = diff / i64::from(p);
                        q[i] = i32::try_from(v).map_err(|_| BridgeError::Quotient { index })?;
                    }
                }
                Ok(())
            })?;
        Ok(Self { image, quotient })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_split_is_exact_and_direct_stays_bounded() {
        let key = BlockKey::new(1);
        let scale = 1i32 << 26;
        let mut cm = key.native.clone();
        for r in &mut cm {
            for (poly, p) in [(&mut r.p1, B4_P1), (&mut r.p2, B4_P2)] {
                for x in poly.iter_mut() {
                    *x = (u64::from(*x) * scale as u64 % u64::from(p)) as u32;
                }
            }
        }
        let mut state = FoldedTableState {
            table_idx: 0,
            active_rows: 1,
            pack_rows: 1,
            num_panels: 1,
            folded_z: vec![scale],
            folded_b4_cm: cm,
            panel_commitments_digest: [0; 32],
            link_eval_claims: vec![],
            telemetry: Default::default(),
        };
        assert!(matches!(
            Bridge::checked(&key, &state),
            Err(BridgeError::Quotient { .. })
        ));
        let lifted = Bridge::checked_split(&key, &state).unwrap();
        for poly in 0..2 * R {
            let coeff = key.poly(0, poly / 2, poly % 2);
            for (i, c) in coeff.into_iter().enumerate() {
                let j = poly * N + i;
                assert_eq!(
                    i128::from(c) * i128::from(scale),
                    i128::from(lifted.image[j])
                        + i128::from(lifted.quotient[j]) * i128::from(PRIMES[poly % 2])
                );
            }
        }
        state.folded_z[0] += 1;
        assert!(matches!(
            Bridge::checked_split(&key, &state),
            Err(BridgeError::Residue { .. })
        ));
        state.folded_z[0] = i32::MAX;
        assert!(matches!(
            Bridge::checked_split(&key, &state),
            Err(BridgeError::Wrap)
        ));
    }
}
