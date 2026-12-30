//! Dealer-side verification of PM60 share responses. The caller supplies
//! authenticated roster positions. Never accept W_i or M_i from the party
//! whose response is being adjudicated as the reference opening.
use super::{masks::MaskRing, Result};
use rayon::prelude::*;
use spliff_core::{
    field::{add60, inner60, mul60, pow60, sub60},
    transform_ring60, Ring60, P60, PM60_D, PM60_RANK,
};
use zeroize::{Zeroize, Zeroizing};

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
        if indices.len() == 1 {
            return Ok(vec![1]);
        }
        // At zero, lambda_i = product(x_j) / (x_i * product_{j != i}(x_j - x_i)).
        // Form both signed differences per pair, then invert the batch once.
        let mut den: Vec<_> = indices.iter().map(|&i| i as u64 + 1).collect();
        let numerator = den.iter().copied().fold(1, mul60);
        for (i, &x) in indices.iter().enumerate() {
            for (j, &y) in indices[..i].iter().enumerate() {
                if x == y {
                    return Err("duplicate roster position".into());
                }
                let delta = sub60(x as u64, y as u64);
                den[j] = mul60(den[j], delta);
                den[i] = mul60(den[i], P60 - delta);
            }
        }
        let mut weights = Vec::with_capacity(den.len());
        let mut product = 1;
        for &d in &den {
            weights.push(product);
            product = mul60(product, d);
        }
        let mut inverse = mul60(numerator, pow60(product, P60 - 2));
        for (w, d) in weights.iter_mut().zip(den).rev() {
            *w = mul60(*w, inverse);
            inverse = mul60(inverse, d);
        }
        Ok(weights)
    }
}

/// Coefficient representation. Keep dealer openings on the private side.
#[derive(Clone, PartialEq, Eq)]
pub struct CustodianShare {
    pub witness: Ring60,
    pub mask: Vec<Ring60>,
}

impl Zeroize for CustodianShare {
    fn zeroize(&mut self) {
        self.witness.zeroize();
        self.mask.zeroize();
    }
}

/// Coefficient representation of the complete module image.
pub type Commitment = [Ring60; PM60_RANK];

/// Euclidean radius for the *difference* of two accepted openings.
/// Binding assumes Module-SIS for the sampled matrix at this radius.
pub const B_SIS: u64 = 1 << 20;
const OPENING_NORM_SQ: u128 = (B_SIS as u128 / 2).pow(2);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareImage {
    pub commitment: Commitment,
    pub projection: Ring60,
}

/// Zhao §4.2. The public record contains the individual commitments
/// and these two integer totals. Keep individual projections private.
#[derive(Clone)]
pub struct AggregateOpening {
    pub message_total: [u64; PM60_D],
    pub mask_total: Vec<[i64; PM60_D]>,
}

impl AggregateOpening {
    fn bounded(&self, n: u64, width: usize) -> bool {
        if self.mask_total.len() != width {
            return false;
        }
        let mut norm_sq = 0u128;
        for x in self
            .message_total
            .iter()
            .copied()
            .chain(self.mask_total.iter().flatten().map(|x| x.unsigned_abs()))
        {
            if x > n {
                return false;
            }
            norm_sq += u128::from(x).pow(2);
            if norm_sq > OPENING_NORM_SQ {
                return false;
            }
        }
        true
    }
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
    if k == 1 {
        for (a, &b) in dst.iter_mut().zip(src) {
            *a = add60(*a, b);
        }
        return;
    }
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
            let mut buf = Zeroizing::new([0u8; PM60_D]);
            getrandom::fill(&mut buf[..]).map_err(|_| "mask entropy")?;
            for &b in buf.iter() {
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
            let mut buf = Zeroizing::new([0u8; PM60_D * 8]);
            getrandom::fill(&mut buf[..]).map_err(|_| "share entropy")?;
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

/// Each commitment row has an independent message polynomial followed
/// by the same number of mask polynomials. The projection is separate.
pub struct DelegationKey {
    rows: [Vec<Ring60>; PM60_RANK],
    j: Ring60,
    aggregate: Option<Threshold>,
}

impl DelegationKey {
    /// Import a coefficient-domain matrix for dealer-side Shamir checks.
    /// Only uniform aggregate_setup keys support public aggregate openings.
    pub fn new(mut rows: [Vec<Ring60>; PM60_RANK], j_blk: Ring60) -> Result<Self> {
        let width = rows[0].len();
        if width < 2
            || !canonical(&j_blk)
            || rows
                .iter()
                .any(|row| row.len() != width || !row.iter().all(canonical))
        {
            return Err("invalid PM60 delegation key".into());
        }
        for poly in rows.iter_mut().flatten() {
            transform_ring60(poly, false);
        }
        Ok(Self {
            rows,
            j: slots(j_blk),
            aggregate: None,
        })
    }

    /// Sample a uniform matrix with PM60_RANK rows for the additive experiment.
    /// Budget for every possible sum of N binary and ternary openings,
    /// so even maximally aligned honest contributions fit the norm cap.
    pub fn aggregate_setup(threshold: Threshold, lambda: u32) -> Result<Self> {
        let m = MaskRing::Pm60
            .width(PM60_RANK as u32, threshold, lambda)?
            .polynomials;
        let n = threshold.n as u128;
        let coordinates = (m as u128 + 1) * PM60_D as u128;
        if n > B_SIS as u128 / 2 || coordinates * n * n > OPENING_NORM_SQ {
            return Err("aggregate roster exceeds the Module-SIS opening budget".into());
        }
        let mut rows = std::array::from_fn(|_| Vec::new());
        for row in &mut rows {
            *row = (0..=m).map(|_| sample_ring(false)).collect::<Result<_>>()?;
        }
        let mut key = Self::new(rows, sample_ring(false)?)?;
        key.aggregate = Some(threshold);
        Ok(key)
    }
    pub fn mask_width(&self) -> usize {
        self.rows[0].len() - 1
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
        let mut x = Zeroizing::new(Vec::with_capacity(1 + share.mask.len()));
        x.push(slots(share.witness));
        x.extend(share.mask.iter().copied().map(slots));
        Ok(ShareImage {
            commitment: std::array::from_fn(|i| coeffs(inner60(&self.rows[i], &x))),
            projection: coeffs(inner60(std::slice::from_ref(&self.j), &x[..1])),
        })
    }

    /// Each input must be an independent call to masked_binary under
    /// the same key. Shamir evaluations are a different distribution.
    pub fn open_aggregate(&self, participants: &[CustodianShare]) -> Result<AggregateOpening> {
        let roster = self.aggregate.ok_or("expected an aggregate setup key")?;
        if participants.len() != roster.n {
            return Err("aggregate requires the complete setup roster".into());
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
        if !opening.bounded(roster.n as u64, self.mask_width()) {
            return Err("aggregate opening exceeds the norm budget".into());
        }
        Ok(opening)
    }

    /// Check the sum over the full roster. The caller authenticates the
    /// individual commitments and roster membership. Addition ignores order.
    /// Each coordinate has magnitude at most N and the Euclidean norm is at
    /// most B_SIS/2. Two distinct openings of the same sum would therefore
    /// give a nonzero kernel vector of norm at most B_SIS. A failure alone
    /// gives no evidence against an individual.
    pub fn verify_aggregate(
        &self,
        roster: Threshold,
        commitments: &[Commitment],
        opening: &AggregateOpening,
    ) -> bool {
        if self.aggregate != Some(roster)
            || commitments.len() != roster.n
            || !commitments.iter().flatten().all(canonical)
            || !opening.bounded(roster.n as u64, self.mask_width())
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
        let mut actual = [[0; PM60_D]; PM60_RANK];
        for c in commitments {
            for (row, src) in actual.iter_mut().zip(c) {
                scaled_add(row, src, 1);
            }
        }
        self.image(&sum).is_ok_and(|y| y.commitment == actual)
    }

    /// Random degree < t polynomials for every witness and mask coordinate.
    /// All N evaluations belong to the same dealer-issued roster.
    pub fn deal(&self, threshold: Threshold, secret: &CustodianShare) -> Result<Custody<'_>> {
        self.validate(secret)?;
        let mut assigned = Zeroizing::new(Vec::<CustodianShare>::new());
        assigned.try_reserve_exact(threshold.n)?;
        let mut powers = Vec::new();
        powers.try_reserve_exact(threshold.n)?;
        powers.resize(threshold.n, 1);
        assigned.resize_with(threshold.n, || secret.clone());
        let mut coefficient = Zeroizing::new(CustodianShare::zero(self.mask_width()));
        for _ in 1..threshold.t {
            coefficient.witness = sample_ring(false)?;
            for ring in &mut coefficient.mask {
                *ring = sample_ring(false)?;
            }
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
    assigned: Zeroizing<Vec<CustodianShare>>,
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
        let commitment_failed = expected.commitment != response.commitment;
        let projection_failed = expected.projection != response.projection;
        Ok((commitment_failed || projection_failed).then_some(ShareFault {
            custodian: i,
            commitment_failed,
            projection_failed,
        }))
    }

    /// Check a committee of any size >= t. Invalid rosters are protocol
    /// errors, never grounds for attributing a fault. Check individuals
    /// even on aggregate success, since two discrepancies can cancel.
    pub fn audit(&self, responses: &[(usize, ShareImage)]) -> Result<Audit> {
        let indices: Vec<_> = responses.iter().map(|(i, _)| *i).collect();
        let weights = self.threshold.interpolation(&indices)?;
        let mut opening = Zeroizing::new(CustodianShare::zero(self.key.mask_width()));
        let mut sum = ShareImage {
            commitment: [[0; PM60_D]; PM60_RANK],
            projection: [0; PM60_D],
        };
        let mut valid = true;
        for ((i, y), k) in responses.iter().zip(weights) {
            opening.add(&self.assigned[*i], k);
            if y.commitment.iter().all(canonical) && canonical(&y.projection) {
                for (row, src) in sum.commitment.iter_mut().zip(&y.commitment) {
                    scaled_add(row, src, k);
                }
                scaled_add(&mut sum.projection, &y.projection, k);
            } else {
                valid = false;
            }
        }
        let aggregate_matches = valid && self.key.image(&opening)? == sum;
        // An indexed collection keeps faults in authenticated response order.
        let check = |(i, y): &(usize, ShareImage)| self.verify_custodian_share(*i, y);
        let checks: Result<Vec<_>> = if responses.len() >= 4 {
            responses.par_iter().map(check).collect()
        } else {
            responses.iter().map(check).collect()
        };
        Ok(Audit {
            aggregate_matches,
            faults: checks?.into_iter().flatten().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_preserves_roster_order() -> Result<()> {
        let threshold = Threshold::new(2, 7)?;
        assert_eq!(threshold.interpolation(&[2, 0, 1])?, [1, 3, P60 - 3]);
        assert!(threshold.interpolation(&[2, 1, 2]).is_err());
        assert!(threshold.interpolation(&[7, 0]).is_err());
        Ok(())
    }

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
        assert!(!key.verify_aggregate(Threshold::new(2, 5)?, &commitments, &opened));
        assert!(key.open_aggregate(&shares[..4]).is_err());
        for row in 0..PM60_RANK {
            commitments[3][row][0] = add60(commitments[3][row][0], 1);
            assert!(!key.verify_aggregate(roster, &commitments, &opened));
            commitments[3][row][0] = sub60(commitments[3][row][0], 1);
        }
        let mut opened = opened;
        opened.message_total[0] += 1;
        assert!(!key.verify_aggregate(roster, &commitments, &opened));
        shares[0].mask[0][0] = 2;
        assert!(key.open_aggregate(&shares).is_err());
        Ok(())
    }
    #[test]
    fn aggregate_norm_and_roster_bounds() -> Result<()> {
        let n = usize::try_from(P60 / 2).unwrap_or(usize::MAX);
        assert!(DelegationKey::aggregate_setup(Threshold::new(2, n)?, 128).is_err());
        let mut opening = AggregateOpening {
            message_total: [0; PM60_D],
            mask_total: vec![[0; PM60_D]],
        };
        opening.mask_total[0][0] = -(B_SIS as i64 / 2);
        assert!(opening.bounded(B_SIS / 2, 1));
        assert!(!opening.bounded(B_SIS / 2 - 1, 1));
        opening.message_total[0] = 1;
        assert!(!opening.bounded(B_SIS / 2, 1));
        Ok(())
    }

    #[test]
    fn every_position_both_maps_and_recovery() -> Result<()> {
        let mut x = [0; PM60_D];
        x[1] = 1;
        let key = DelegationKey::new(std::array::from_fn(|_| vec![x, [3; PM60_D]]), [7; PM60_D])?;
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
                        &mut y.commitment[i % PM60_RANK]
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
                    y.commitment[0][0] = P60;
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
            MaskRing::Pm60
                .width(PM60_RANK as u32, threshold, 128)?
                .polynomials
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
