//! Dealer-side verification of PM60 share responses. The caller supplies
//! authenticated roster positions. Never accept W_i or M_i from the party
//! whose response is being adjudicated as the reference opening.
use super::{masks::MaskRing, Result};
use spliff_core::{
    field::{add60, inner60, mul60, pow60, sub60},
    transform_ring60, Ring60, P60, PM60_D,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threshold {
    t: usize,
    n: usize,
}
impl Threshold {
    pub fn new(t: usize, n: usize) -> Result<Self> {
        if t == 0 || t > n || n as u64 >= P60 {
            return Err("require 1 <= t <= N with distinct nonzero PM60 points".into());
        }
        Ok(Self { t, n })
    }
    pub fn required(self) -> usize {
        self.t
    }
    pub fn custodians(self) -> usize {
        self.n
    }

    // Zero-based roster index i has evaluation point i+1.
    fn interpolation(self, indices: &[usize]) -> Result<Vec<u64>> {
        if indices.len() < self.t || indices.len() > self.n || indices.iter().any(|&i| i >= self.n)
        {
            return Err("invalid threshold committee".into());
        }
        indices
            .iter()
            .enumerate()
            .map(|(pos, &i)| {
                let (mut num, mut den) = (1, 1);
                for (other, &j) in indices.iter().enumerate() {
                    if pos == other {
                        continue;
                    }
                    if i == j {
                        return Err("duplicate roster position".into());
                    }
                    num = mul60(num, j as u64 + 1);
                    den = mul60(den, sub60(j as u64, i as u64));
                }
                Ok(mul60(num, pow60(den, P60 - 2)))
            })
            .collect()
    }
}

/// Coefficient representation. Keep dealer openings on the private side.
#[derive(Clone, PartialEq, Eq)]
pub struct CustodianShare {
    pub witness: Ring60,
    pub mask: Vec<Ring60>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareImage {
    pub commitment: Ring60,
    pub projection: Ring60,
}

/// Zhao §4.2. The public record contains the individual commitments
/// and these two integer totals. Keep individual projections private.
#[derive(Clone)]
pub struct AggregateOpening {
    pub message_total: [u64; PM60_D],
    pub mask_total: Vec<[i64; PM60_D]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareFault {
    pub custodian: usize,
    pub commitment_failed: bool,
    pub projection_failed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Audit {
    pub aggregate_matches: bool,
    pub faults: Vec<ShareFault>,
}

impl Audit {
    pub fn accepted(&self) -> bool {
        self.aggregate_matches && self.faults.is_empty()
    }
}

fn canonical(r: &Ring60) -> bool {
    r.iter().all(|&v| v < P60)
}
fn scaled_add(dst: &mut Ring60, src: &Ring60, k: u64) {
    for (a, &b) in dst.iter_mut().zip(src) {
        *a = add60(*a, mul60(b, k));
    }
}
fn slots(mut x: Ring60) -> Ring60 {
    transform_ring60(&mut x, false);
    x
}
fn coeffs(mut x: Ring60) -> Ring60 {
    transform_ring60(&mut x, true);
    x
}

// Rejection sampling directly from OS entropy for the uniform setup,
// independent Shamir coefficients and independent ternary masks.
fn sample_ring(ternary: bool) -> Result<Ring60> {
    let mut out = [0; PM60_D];
    let mut used = 0;
    while used < PM60_D {
        if ternary {
            let mut buf = [0u8; PM60_D];
            getrandom::fill(&mut buf).map_err(|_| "mask entropy")?;
            for b in buf {
                if b == 255 {
                    continue;
                }
                out[used] = [P60 - 1, 0, 1][usize::from(b % 3)];
                used += 1;
                if used == PM60_D {
                    break;
                }
            }
        } else {
            let mut buf = [0u8; PM60_D * 8];
            getrandom::fill(&mut buf).map_err(|_| "share entropy")?;
            for bytes in buf.chunks_exact(8) {
                let v = u64::from_le_bytes(bytes.try_into()?) >> 4;
                if v >= P60 {
                    continue;
                }
                out[used] = v;
                used += 1;
                if used == PM60_D {
                    break;
                }
            }
        }
    }
    Ok(out)
}

impl CustodianShare {
    fn zero(m: usize) -> Self {
        Self {
            witness: [0; PM60_D],
            mask: vec![[0; PM60_D]; m],
        }
    }
    fn add(&mut self, rhs: &Self, k: u64) {
        scaled_add(&mut self.witness, &rhs.witness, k);
        for (a, b) in self.mask.iter_mut().zip(&rhs.mask) {
            scaled_add(a, b, k);
        }
    }
}

/// Single commitment row and one projection row over R_60. The public
/// constructor takes coefficient-domain polynomials. Internally all key
/// products use the shared eight-slot negacyclic ring implementation.
pub struct DelegationKey {
    a: Vec<Ring60>,
    j: Ring60,
}
impl DelegationKey {
    pub fn new(a_blk: Ring60, a_mask: Vec<Ring60>, j_blk: Ring60) -> Result<Self> {
        if a_mask.is_empty()
            || !canonical(&a_blk)
            || !canonical(&j_blk)
            || !a_mask.iter().all(canonical)
        {
            return Err("invalid PM60 delegation key".into());
        }
        Ok(Self {
            a: std::iter::once(a_blk).chain(a_mask).map(slots).collect(),
            j: slots(j_blk),
        })
    }

    /// Uniform one-row setup for Zhao's *additive* opening experiment.
    /// For Shamir custody use the same maps but the separate sharing
    /// guarantee. Never publish individual Y_i under Zhao's guarantee.
    pub fn aggregate_setup(threshold: Threshold, lambda: u32) -> Result<Self> {
        if threshold.n as u64 > P60 / 2 {
            return Err("aggregate binding requires 2N < p".into());
        }
        let m = MaskRing::Pm60.width(1, threshold, lambda)?.polynomials;
        Self::new(
            sample_ring(false)?,
            (0..m).map(|_| sample_ring(false)).collect::<Result<_>>()?,
            sample_ring(false)?,
        )
    }
    pub fn mask_width(&self) -> usize {
        self.a.len() - 1
    }

    pub fn masked_binary(&self, bits: [bool; PM60_D]) -> Result<CustodianShare> {
        Ok(CustodianShare {
            witness: bits.map(u64::from),
            mask: (0..self.mask_width())
                .map(|_| sample_ring(true))
                .collect::<Result<_>>()?,
        })
    }
    fn validate(&self, share: &CustodianShare) -> Result<()> {
        if share.mask.len() != self.mask_width()
            || !canonical(&share.witness)
            || !share.mask.iter().all(canonical)
        {
            return Err("invalid PM60 share or wrong mask dimension".into());
        }
        Ok(())
    }

    pub fn image(&self, share: &CustodianShare) -> Result<ShareImage> {
        self.validate(share)?;
        let x: Vec<_> = std::iter::once(&share.witness)
            .chain(&share.mask)
            .copied()
            .map(slots)
            .collect();
        Ok(ShareImage {
            commitment: coeffs(inner60(&self.a, &x)),
            projection: coeffs(inner60(std::slice::from_ref(&self.j), &x[..1])),
        })
    }

    /// Each input must be an independent call to masked_binary under
    /// the same key. Shamir evaluations are a different distribution.
    pub fn open_aggregate(&self, participants: &[CustodianShare]) -> Result<AggregateOpening> {
        if participants.len() < 2 || participants.len() as u64 > P60 / 2 {
            return Err("need 2 <= N and 2N < p".into());
        }
        let mut opening = AggregateOpening {
            message_total: [0; PM60_D],
            mask_total: vec![[0; PM60_D]; self.mask_width()],
        };
        for share in participants {
            self.validate(share)?;
            for (total, &bit) in opening.message_total.iter_mut().zip(&share.witness) {
                if bit > 1 {
                    return Err("non-binary aggregate input".into());
                }
                *total += bit;
            }
            for (dst, mask) in opening.mask_total.iter_mut().zip(&share.mask) {
                for (total, &v) in dst.iter_mut().zip(mask) {
                    *total += match v {
                        0 | 1 => v as i64,
                        v if v == P60 - 1 => -1,
                        _ => return Err("non-ternary aggregate mask".into()),
                    };
                }
            }
        }
        Ok(opening)
    }

    /// Verify the published total against the complete ordered roster.
    /// A failure alone gives no evidence against an individual.
    pub fn verify_aggregate(
        &self,
        roster: Threshold,
        commitments: &[Ring60],
        opening: &AggregateOpening,
    ) -> bool {
        let n = roster.n as u64;
        if !(2..=P60 / 2).contains(&n)
            || commitments.len() != roster.n
            || !commitments.iter().all(canonical)
            || opening.mask_total.len() != self.mask_width()
            || opening.message_total.iter().any(|&x| x > n)
            || opening
                .mask_total
                .iter()
                .flatten()
                .any(|x| x.unsigned_abs() > n)
        {
            return false;
        }
        let sum = CustodianShare {
            witness: opening.message_total,
            mask: opening
                .mask_total
                .iter()
                .map(|r| r.map(|x| x.rem_euclid(P60 as i64) as u64))
                .collect(),
        };
        let mut actual = [0; PM60_D];
        for c in commitments {
            scaled_add(&mut actual, c, 1);
        }
        self.image(&sum).is_ok_and(|y| y.commitment == actual)
    }

    /// Random degree < t polynomials for every witness and mask coordinate.
    /// All N evaluations belong to the same dealer-issued roster.
    pub fn deal(&self, threshold: Threshold, secret: &CustodianShare) -> Result<Custody<'_>> {
        self.validate(secret)?;
        let mut assigned = vec![secret.clone(); threshold.n];
        let mut powers = vec![1; threshold.n];
        for _ in 1..threshold.t {
            let coefficient = CustodianShare {
                witness: sample_ring(false)?,
                mask: (0..self.mask_width())
                    .map(|_| sample_ring(false))
                    .collect::<Result<_>>()?,
            };
            for (i, (share, power)) in assigned.iter_mut().zip(&mut powers).enumerate() {
                *power = mul60(*power, i as u64 + 1);
                share.add(&coefficient, *power);
            }
        }
        Ok(Custody {
            key: self,
            threshold,
            assigned,
        })
    }
}

pub struct Custody<'a> {
    key: &'a DelegationKey,
    threshold: Threshold,
    assigned: Vec<CustodianShare>,
}
impl Custody<'_> {
    pub fn share(&self, i: usize) -> Result<&CustodianShare> {
        self.assigned
            .get(i)
            .ok_or_else(|| "unknown custodian".into())
    }
    pub fn recover(&self, indices: &[usize]) -> Result<CustodianShare> {
        let weights = self.threshold.interpolation(indices)?;
        let mut out = CustodianShare::zero(self.key.mask_width());
        for (&i, k) in indices.iter().zip(weights) {
            out.add(&self.assigned[i], k);
        }
        Ok(out)
    }

    /// Returns evidence of exactly which equations disagree at roster
    /// position i. Neither the aggregate nor other parties enter this test.
    pub fn verify_custodian_share(
        &self,
        i: usize,
        response: &ShareImage,
    ) -> Result<Option<ShareFault>> {
        let expected = self.key.image(self.share(i)?)?;
        Ok((expected != *response).then_some(ShareFault {
            custodian: i,
            commitment_failed: expected.commitment != response.commitment,
            projection_failed: expected.projection != response.projection,
        }))
    }

    /// Check a committee of any size >= t. Invalid rosters are protocol
    /// errors, never grounds for attributing a fault. Check individuals
    /// even on aggregate success, since two discrepancies can cancel.
    pub fn audit(&self, responses: &[(usize, ShareImage)]) -> Result<Audit> {
        let indices: Vec<_> = responses.iter().map(|(i, _)| *i).collect();
        let weights = self.threshold.interpolation(&indices)?;
        let mut opening = CustodianShare::zero(self.key.mask_width());
        let mut sum = ShareImage {
            commitment: [0; PM60_D],
            projection: [0; PM60_D],
        };
        let mut valid = true;
        for ((i, y), k) in responses.iter().zip(weights) {
            opening.add(&self.assigned[*i], k);
            if canonical(&y.commitment) && canonical(&y.projection) {
                scaled_add(&mut sum.commitment, &y.commitment, k);
                scaled_add(&mut sum.projection, &y.projection, k);
            } else {
                valid = false;
            }
        }
        let aggregate_matches = valid && self.key.image(&opening)? == sum;
        let mut faults = vec![];
        for (i, y) in responses {
            if let Some(fault) = self.verify_custodian_share(*i, y)? {
                faults.push(fault);
            }
        }
        Ok(Audit {
            aggregate_matches,
            faults,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additive_opening_has_only_integer_totals() -> Result<()> {
        let roster = Threshold::new(3, 5)?;
        let key = DelegationKey::aggregate_setup(roster, 128)?;
        let mut shares: Vec<_> = (0..roster.n)
            .map(|i| key.masked_binary(std::array::from_fn(|j| j == i)))
            .collect::<Result<_>>()?;
        let mut commitments: Vec<_> = shares
            .iter()
            .map(|s| Ok(key.image(s)?.commitment))
            .collect::<Result<_>>()?;
        let mut opened = key.open_aggregate(&shares)?;
        assert_eq!(opened.message_total[..5], [1; 5]);
        assert!(key.verify_aggregate(roster, &commitments, &opened));
        assert!(!key.verify_aggregate(roster, &commitments[..4], &opened));
        opened.mask_total[0][0] = i64::MIN;
        assert!(!key.verify_aggregate(roster, &commitments, &opened));
        let opened = key.open_aggregate(&shares)?;
        commitments[3][0] = add60(commitments[3][0], 1);
        assert!(!key.verify_aggregate(roster, &commitments, &opened));
        shares[0].mask[0][0] = 2;
        assert!(key.open_aggregate(&shares).is_err());
        Ok(())
    }
    #[test]
    fn every_position_both_maps_and_recovery() -> Result<()> {
        let mut x = [0; PM60_D];
        x[1] = 1;
        let key = DelegationKey::new(x, vec![x, [3; PM60_D]], [7; PM60_D])?;
        for (t, n) in [(1, 1), (1, 5), (2, 3), (3, 5), (7, 11), (16, 24), (5, 5)] {
            let threshold = Threshold::new(t, n)?;
            let secret = key.masked_binary(std::array::from_fn(|j| j % 3 == 0))?;
            let roster = key.deal(threshold, &secret)?;
            let mut responses: Vec<_> = (0..n)
                .map(|i| Ok((i, key.image(roster.share(i)?)?)))
                .collect::<Result<_>>()?;
            assert!(roster.audit(&responses)?.accepted());
            assert!(roster.audit(&responses[..t - 1]).is_err());
            assert!(roster.share(n).is_err());
            for start in 0..n {
                let indices: Vec<_> = (0..t).map(|j| (start + j) % n).collect();
                assert!(roster.recover(&indices)? == secret);
                assert!(roster.audit(&responses[..t])?.accepted());
                responses.rotate_left(1);
            }
            for i in 0..n {
                for commitment in [true, false] {
                    let mut bad = responses.clone();
                    let y = &mut bad[i].1;
                    let r = if commitment {
                        &mut y.commitment
                    } else {
                        &mut y.projection
                    };
                    r[i] = add60(r[i], 1);
                    let result = roster.audit(&bad)?;
                    assert!(!result.aggregate_matches);
                    assert_eq!(
                        result.faults,
                        [ShareFault {
                            custodian: i,
                            commitment_failed: commitment,
                            projection_failed: !commitment
                        }]
                    );
                }
            }
            let mut bad = responses.clone();
            for (i, y) in &mut bad {
                if *i % 2 == 0 {
                    y.commitment[0] = P60;
                    y.projection[0] = P60;
                }
            }
            let audit = roster.audit(&bad)?;
            assert!(!audit.accepted());
            assert_eq!(
                audit.faults.iter().map(|f| f.custodian).collect::<Vec<_>>(),
                (0..n).step_by(2).collect::<Vec<_>>()
            );
            if n > 1 {
                bad[1].0 = 0;
                assert!(roster.audit(&bad).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn cancelling_faults_are_not_accepted() -> Result<()> {
        let threshold = Threshold::new(2, 3)?;
        let key = DelegationKey::aggregate_setup(threshold, 128)?;
        assert_eq!(
            key.mask_width(),
            MaskRing::Pm60.width(1, threshold, 128)?.polynomials
        );
        let secret = key.masked_binary([false; PM60_D])?;
        assert!(secret
            .mask
            .iter()
            .flatten()
            .all(|&x| x <= 1 || x == P60 - 1));
        let roster = key.deal(threshold, &secret)?;
        // Three-point interpolation has weights (3,-3,1).
        let mut responses: Vec<_> = (0..3)
            .map(|i| Ok((i, key.image(roster.share(i)?)?)))
            .collect::<Result<_>>()?;
        for (_, y) in &mut responses[..2] {
            y.projection[0] = add60(y.projection[0], 1);
        }
        let result = roster.audit(&responses)?;
        assert!(result.aggregate_matches && !result.accepted());
        assert_eq!(
            result
                .faults
                .iter()
                .map(|f| f.custodian)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        Ok(())
    }
}
