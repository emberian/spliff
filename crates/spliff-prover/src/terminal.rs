//! Mod-4 iterative PM60 opening. All retries are local to CompactZk.
//! The finite random tables and numerical transitions below approximate
//! their ideal Gaussian kernels. This is experimental, not a TV certificate.
use spliff_core::wire::TieRings;
use spliff_core::{
    codec::{
        compress_root, expand_root, high_bits, mod4_label, pack_hint, pack_lift, use_hint,
        DiscreteGaussian,
    },
    field::*,
    rice_pack, SpliffProof, TerminalProfile, Transcript,
};
use spliff_verify::{
    sumcheck::{bank_width, Rows, Targets, LIMBS, MASK_RINGS},
    terminal::{nonce, profile_operator_bound, TerminalKey},
};

// Only the rounded indices go on the wire. Retain the full image in
// slot order locally, including the identity block of the secret.
pub struct Commitment {
    pub root: Vec<Ring60>,
    pub exact: Vec<Ring60>,
}

fn stream(rng: &mut blake3::OutputReader) -> blake3::OutputReader {
    let mut seed = [0; 32];
    rng.fill(&mut seed);
    blake3::Hasher::new_keyed(&seed).finalize_xof()
}

pub fn commit(
    key: &TerminalKey,
    x: &mut Vec<i64>,
    profile: TerminalProfile,
    rounds: usize,
    rng: &mut blake3::OutputReader,
) -> Option<Commitment> {
    blind(key, x, profile, rounds, rng, false, 0)
}

pub fn commit_column(
    second: bool,
    key: &TerminalKey,
    x: &mut Vec<i64>,
    profile: TerminalProfile,
    rounds: usize,
    rng: &mut blake3::OutputReader,
) -> Option<Commitment> {
    blind(
        key,
        x,
        profile,
        rounds,
        rng,
        true,
        if second { MASK_RINGS } else { 0 },
    )
}

/// Four independent 15-bit digits alone would sample modulo 2^60.
/// Reduce 256 fresh bits modulo P60 before splitting, preserving the
/// independent three high bits of each signed 18-bit salt coefficient.
/// The high bits add a translation modulo P60. A tie uses strided limbs,
/// while the sumcheck uses consecutive limbs.
fn statistical_pads(bank: &mut [i64], two: bool) -> Option<()> {
    let tie_len = MASK_RINGS * PM60_D * if two { 2 } else { 1 };
    let mut buf = vec![0; 32 * (bank.len() / LIMBS)];
    getrandom::fill(&mut buf).ok()?;
    for (group, bytes) in buf.chunks_exact(32).enumerate() {
        let mut v = 0;
        for b in bytes.chunks_exact(8) {
            let word = u64::from_le_bytes(b.try_into().unwrap());
            v = red128_p60((u128::from(v) << 64) | u128::from(word));
        }
        for j in 0..LIMBS {
            let i = if group * LIMBS < tie_len {
                (group / PM60_D * LIMBS + j) * PM60_D + group % PM60_D
            } else {
                group * LIMBS + j
            };
            bank[i] = (bank[i] & !32767) | ((v >> (15 * j)) & 32767) as i64;
        }
    }
    Some(())
}

fn blind(
    key: &TerminalKey,
    x: &mut Vec<i64>,
    profile: TerminalProfile,
    rounds: usize,
    rng: &mut blake3::OutputReader,
    two: bool,
    tie_start: usize,
) -> Option<Commitment> {
    x.resize(x.len().next_multiple_of(PM60_D), 0);
    let start = x.len();
    let bank = bank_width(profile, rounds, two);
    let n = (bank + profile.rank()) * PM60_D;
    if matches!(
        profile,
        TerminalProfile::StatisticalLhlZk | TerminalProfile::StatisticalLhlZk72
    ) {
        let mut salt = vec![0; 3 * n];
        // The LHL source model needs independent salt coordinates.
        // Request the entire bank from the OS. Expanding the proof's
        // 256-bit seed here would cap the source entropy at 256 bits.
        getrandom::fill(&mut salt).ok()?;
        x.extend(
            salt.chunks_exact(3)
                .map(|b| i64::from(u32::from_le_bytes([b[0], b[1], b[2] & 3, 0])) - (1 << 17)),
        );
        // Keep the rectangular 18-bit source for both bank widths.
        let _ = statistical_pads;
    } else {
        let mut g = DiscreteGaussian::new(16, stream(rng))?;
        x.resize(start + profile.secret_rings() * PM60_D, 0);
        g.fill_fixed(&mut x[start..]);
        // Additional pad capacity for wider matrices is separate from
        // the Gaussian secret and error. Use short radix-2^15 digits.
        let mut extra = vec![0; 2 * (bank - profile.secret_rings()) * PM60_D];
        rng.fill(&mut extra);
        x.extend(
            extra
                .chunks_exact(2)
                .map(|b| i64::from(u16::from_le_bytes([b[0], b[1]]) & 32767) - 16384),
        );
        let error = x.len();
        x.resize(error + profile.rank() * PM60_D, 0);
        g.fill_fixed(&mut x[error..]);
    }
    // These positions reconstruct the constant coefficient of m_lin.
    // All mask digits are covered by the root before drawing any row coin.
    for j in tie_start..tie_start + MASK_RINGS {
        x[start + j * PM60_D] = 0;
    }
    let data: Vec<_> = x.chunks_exact(PM60_D).map(slots60).collect();
    let exact = key.map(&data, profile.rank())?;
    let root = exact.iter().copied().map(compress_root).collect();
    Some(Commitment { root, exact })
}

pub(crate) fn shift(dst: &mut [i64], x: &[i64], c: &[i8; PM60_D]) {
    dst.fill(0);
    for (j, &k) in c.iter().enumerate() {
        rotate_add(dst, x, j, i64::from(k));
    }
}

fn rotate_add(dst: &mut [i64], x: &[i64], j: usize, k: i64) {
    for (row, a) in dst.chunks_exact_mut(PM60_D).zip(x.chunks_exact(PM60_D)) {
        for i in 0..PM60_D - j {
            row[i + j] += k * a[i];
        }
        for i in PM60_D - j..PM60_D {
            row[i + j - PM60_D] -= k * a[i];
        }
    }
}

// Consecutive windows in [-x, x] are the 64 signed rotations.
// Kernel::new checks ||x||_2 <= sigma/4 and sigma <= 2^30 for
// every profile, so both signs fit in i32. Each pair of signs occupies one i64,
// removing two variable-length loops per ring.
struct Rotations(Vec<[i32; 2 * PM60_D]>);

impl Rotations {
    fn new(x: &[i64]) -> Self {
        Self(
            x.chunks_exact(PM60_D)
                .map(|a| {
                    let mut row = [0; 2 * PM60_D];
                    for i in 0..PM60_D {
                        row[i] = -a[i] as i32;
                        row[i + PM60_D] = a[i] as i32;
                    }
                    row
                })
                .collect(),
        )
    }

    fn add(&self, dst: &mut [i64], j: usize, scale: i8) {
        for (row, a) in dst.as_chunks_mut::<PM60_D>().0.iter_mut().zip(&self.0) {
            let r = &a[PM60_D - j..2 * PM60_D - j];
            for i in 0..PM60_D {
                row[i] += i64::from(scale) * i64::from(r[i]);
            }
        }
    }

    fn dot(&self, z: &[i64], j: usize, small: bool) -> i128 {
        let rows = z.as_chunks::<PM60_D>().0.iter().zip(&self.0);
        if small {
            // The initial draw has |z_i| < 10 sigma. Each |delta| <= 3,
            // so the shift adds <= 3 sqrt(64) ||x||_2 <= 6 sigma per
            // coordinate. For sigma <= 2^26 and len <= 65536, z fits
            // i32 and 16 sigma sqrt(len) ||x||_2 <= 2^62 bounds the
            // sum of absolute products. Use widening signed MACs.
            let mut sum = 0i64;
            for (row, a) in rows {
                let r = &a[PM60_D - j..2 * PM60_D - j];
                for i in 0..PM60_D {
                    sum += i64::from(row[i] as i32) * i64::from(r[i]);
                }
            }
            i128::from(sum)
        } else {
            let mut sum = 0i128;
            for (row, a) in rows {
                let r = &a[PM60_D - j..2 * PM60_D - j];
                for i in 0..PM60_D {
                    sum += i128::from(row[i]) * i128::from(r[i]);
                }
            }
            sum
        }
    }
}

fn norm(x: &[i64]) -> u128 {
    x.iter().map(|&v| i128::from(v).pow(2) as u128).sum()
}

// Floor(2^64 Pr[|c0| >= 4j]) for D_sigma_c conditioned on 4Z.
// Every draw visits every threshold, including the vanishing tail.
const C4: [u64; 9] = [
    11087557966338133598,
    2160413957034067760,
    168498884569955603,
    4992538587815687,
    55074766210742,
    224497708836,
    337198131,
    186433,
    37,
];
const C6: [u64; 14] = [
    13540619975878016648,
    5683585838907634317,
    1649650008163572564,
    321706619415569163,
    41414835884152760,
    3481467971033188,
    189825405684375,
    6685002302223,
    151652770355,
    2212429085,
    20734482,
    124745,
    481,
    1,
];

fn initial_lift(compact: bool, rng: &mut blake3::OutputReader) -> [i8; 64] {
    let tails: &[u64] = if compact { &C4 } else { &C6 };
    let mut bytes = [0; 8 + 64 * 8];
    rng.fill(&mut bytes);
    core::array::from_fn(|i| {
        let u = u64::from_le_bytes(bytes[8 + i * 8..16 + i * 8].try_into().unwrap());
        let magnitude = tails.iter().map(|&t| (u < t) as i8).sum::<i8>();
        let sign = 1 - 2 * ((bytes[i / 8] >> (i % 8)) & 1) as i8;
        4 * sign * magnitude
    })
}

// Fixed-trip binary division for the secret-dependent normalizer.
// The denominator is a positive scaled kappa smaller than 2^63.
fn quotient(n: i128, d: i128) -> i128 {
    let mut rem = 0i128;
    let mut result = 0i128;
    for j in (0..127).rev() {
        rem = (rem << 1) | ((n >> j) & 1);
        let take = i128::from(rem >= d);
        rem -= take * d;
        result = (result << 1) | take;
    }
    result
}

// Q63 first Poisson harmonic, 2 exp(-pi^2/(8 kappa)). Scale the
// exponent down by 1024 for the Taylor evaluation and square ten times.
fn harmonic(denom: i128, kappa: i128) -> i128 {
    let h = quotient(347255833617502 * denom, kappa) << 5;
    let one = 1i128 << 63;
    let mut e = one;
    for i in (1..=12).rev() {
        e = one - ((h * e) >> 63) / i;
    }
    for _ in 0..10 {
        e = (e * e + (1 << 62)) >> 63;
    }
    2 * e
}

// cos(pi/2 * t), with four-periodic reduction and Q36 coefficients.
fn cosine(t: i128) -> i128 {
    let one = 1i128 << 36;
    let reduced = ((t + 2 * one) & (4 * one - 1)) - 2 * one;
    let angle = (reduced * 107944301636) >> 36;
    let square = (angle * angle) >> 36;
    let mut sum = one;
    for i in (1..=12).rev() {
        sum = one - ((sum * square) >> 36) / (2 * i * (2 * i - 1));
    }
    sum
}

struct Kernel {
    compact: bool,
    variance: i128,
    denom: i128,
    kappa: i128,
    harmonic: i128,
}

impl Kernel {
    fn new(profile: TerminalProfile, k: u32, sq: u128) -> Option<Self> {
        let compact = profile == TerminalProfile::CompactZk;
        let sigma_sq = 1u128 << (2 * k);
        let (a, b) = if compact { (109, 25) } else { (42, 5) };
        if sq.checked_mul(a * a)? > sigma_sq * b * b {
            return None;
        }
        let variance = if compact { 16 } else { 36 };
        let denom = sigma_sq as i128 * variance;
        let kappa = sigma_sq as i128 + sq as i128 * variance;
        Some(Self {
            compact,
            variance,
            denom,
            kappa,
            harmonic: harmonic(denom, kappa),
        })
    }

    // At kappa <= 1/36 + 1/8.4^2, log(Omega_r/Omega_0) equals
    // h*(cos(pi/2*(tau/kappa+r))-cos(pi/2*tau/kappa)) to first order.
    // h < 2^-41, so the omitted log-series terms are below Q63 precision.
    fn normalized_correction(&self, tau: i128, r: i128) -> i128 {
        let phase = quotient(tau << 36, self.kappa);
        let diff = cosine(phase + (r << 36)) - cosine(phase);
        let log_q63 = (self.harmonic * diff) >> 36;
        (2 * self.denom * log_q63 + (1 << 62)) >> 63
    }

    // Whiteout: shift to the peak so even extreme dot products do not
    // overflow, then sum the four-spaced Gaussian progression.
    fn compact_ratio(&self, tau: i128, r: i128) -> f64 {
        let offset = tau as f64 / self.kappa as f64;
        let k = -0.5 * self.kappa as f64 / self.denom as f64;
        let omega = |s: f64| {
            let d = s - 4.0 * (s / 4.0).round();
            (-18..=18)
                .map(|i| (k * (d + 4.0 * f64::from(i)).powi(2)).exp())
                .sum::<f64>()
        };
        omega(offset + r as f64) / omega(offset)
    }

    fn step(&self, tau: i128, residue: i8, coins: &mut DiscreteGaussian) -> Option<i64> {
        let sign = 1 - 2 * i128::from(tau < 0);
        let r = (sign * i128::from(residue)) & 3;
        let tau = tau.abs();
        let correction = if self.compact {
            let ratio = self.compact_ratio(tau, r);
            // Whiteout Def. 2.5, including the independent dummy test.
            const M: f64 = 1099739136083.0 / 1099511627776.0;
            const M_PRIME: f64 = 1099511639543.0 / 1099511627776.0;
            let theta = |a: i128| {
                (-18..=18)
                    .map(|j| (-((4 * j + a) as f64).powi(2) / 32.0).exp())
                    .sum::<f64>()
            };
            if coins.unit() * M >= ratio || coins.unit() * M_PRIME * theta(r) >= theta(0) {
                return None;
            }
            ((2 * self.denom) as f64 * ratio.ln()).round() as i128
        } else {
            self.normalized_correction(tau, r)
        };
        // Reflect the line if needed, then take the outward step with
        // probability sum_{n>=0}(w(4n+r)/R - w(4n+4)). The intervals
        // are disjoint. Use one random log and integer endpoints in
        // units of 1/(2 sigma^2 sigma_c^2). No normalized retry branch.
        let log_sigma_sq = (self.denom / self.variance).ilog2();
        let lambda = ((coins.neg_log_q62() * self.variance as u128) >> (61 - log_sigma_sq)) as i128;
        let cost = |t: i128| t * (2 * tau + t * self.kappa);
        let mut outward = false;
        for j in 0..20i128 {
            outward |= (lambda >= cost(4 * j + r) + correction) & (lambda < cost(4 * j + 4));
        }
        let delta = sign * (r - 4 * i128::from(!outward)) * i128::from(r != 0);
        Some(delta as i64)
    }

    fn transition(
        &self,
        z: &mut [i64],
        x: &Rotations,
        c: &mut [i8; 64],
        label: [i8; 64],
        coins: &mut DiscreteGaussian,
    ) -> Option<()> {
        let sigma_sq = self.denom / self.variance;
        let small = sigma_sq <= 1 << 52 && z.len() <= 65536;
        for j in 0..PM60_D {
            let tau = sigma_sq * i128::from(c[j]) + self.variance * x.dot(z, j, small);
            let delta = self.step(tau, label[j], coins)? as i8;
            c[j] += delta;
            x.add(z, j, delta);
        }
        Some(())
    }
}

pub fn open(
    key: &TerminalKey,
    p: &mut SpliffProof,
    tr: Transcript,
    linear: &Rows,
    rhs: Targets,
    x: &[i64],
    exact: Vec<Ring60>,
    rng: blake3::OutputReader,
) -> Option<()> {
    let data: Vec<_> = x
        .get(..linear[0].len() * PM60_D)?
        .chunks_exact(PM60_D)
        .map(slots60)
        .collect();
    let tie = core::array::from_fn(|j| inner60(&linear[j], &data));
    spliff_verify::terminal::check_constants(&tie, rhs)?;
    p.linear_tie_rings = tie;
    let root: Vec<_> = p.root_commitment.iter().map(expand_root).collect();
    respond(key, p, tr, linear, &root, exact, &tie, x, rng).map(|_| ())
}

// The transition preserves y = z - c*x. Thus for W = [A I]y and
// T = [A I]x, A*z1 - c*T_hat = W + c*(T - T_hat) - z2.
// W and z2 are already coefficients. Only the product needs an inverse.
fn response_base(w: &mut [Ring60], low: &[Ring60], c: &Ring60, z2: &[i64]) {
    for ((row, t), e) in w.iter_mut().zip(low).zip(z2.chunks_exact(PM60_D)) {
        let mut ct = inner60(core::slice::from_ref(c), core::slice::from_ref(t));
        transform_ring60(&mut ct, true);
        for ((v, d), &z) in row.iter_mut().zip(ct).zip(e) {
            // The response coefficients are signed and strictly below P in magnitude.
            let z = (z + ((z >> 63) & P60 as i64)) as u64;
            *v = sub60(add60(*v, d), z);
        }
    }
}

pub fn respond(
    key: &TerminalKey,
    p: &mut SpliffProof,
    mut tr: Transcript,
    linear: &Rows,
    root: &[Ring60],
    mut exact: Vec<Ring60>,
    tie: &TieRings,
    x: &[i64],
    mut rng: blake3::OutputReader,
) -> Option<usize> {
    tr.absorb_rings(b"linear", tie);
    let anchor = tr.squeeze_digest(b"terminal");
    let profile = p.profile;
    let rank = profile.rank();
    if x.len() != (linear[0].len() + rank) * PM60_D || root.len() != rank || exact.len() != rank {
        return None;
    }
    for (row, rounded) in exact.iter_mut().zip(root) {
        for (t, &h) in row.iter_mut().zip(rounded) {
            *t = sub60(*t, h);
        }
    }
    let low = exact;
    let k = profile.rice(p.columns);
    let kernel = Kernel::new(profile, k, norm(x))?;
    let rotations = Rotations::new(x);
    let mut g = DiscreteGaussian::new(k, stream(&mut rng))?;
    let mut z = vec![0; x.len()];
    let mut y = vec![0; x.len()];
    let bound = (2 * x.len() as u128) << (2 * k);
    // CompactZk retries on Whiteout acceptance; normalized SHUTTLE profiles have zero
    // secret-dependent aborts and retry only on rare (~2e-4) public challenge/tail bounds.
    let attempts = if kernel.compact { 128 } else { 8 };
    for attempt in 1..=attempts {
        let mut c = initial_lift(kernel.compact, &mut rng);
        g.fill_fixed(&mut z);
        y.copy_from_slice(&z);
        for (j, &v) in c.iter().enumerate() {
            rotations.add(&mut y, j, -v);
        }
        let mask: Vec<_> = y.chunks_exact(PM60_D).map(slots60).collect();
        let mut base = key.map(&mask, rank)?;
        let mut high = Vec::with_capacity(rank);
        for row in &mut base {
            transform_ring60(row, true);
            high.push(row.map(|v| high_bits(v, k + 2)));
        }
        let lt = core::array::from_fn(|j| inner60(&linear[j], &mask[..linear[j].len()]));
        let digest = nonce(&anchor, &high, &lt);
        if kernel
            .transition(&mut z, &rotations, &mut c, mod4_label(&digest), &mut g)
            .is_none()
        {
            continue;
        }
        let Some(mut bytes) = pack_lift(profile, &c) else {
            continue;
        };
        if !profile_operator_bound(profile, &c) {
            continue;
        }
        let (z1, z2) = z.split_at(linear[0].len() * PM60_D);
        let c = slots60(&c.map(i64::from));
        response_base(&mut base, &low, &c, z2);
        #[cfg(test)]
        {
            let slots: Vec<_> = z1.chunks_exact(PM60_D).map(slots60).collect();
            assert_eq!(
                Some(&base),
                spliff_verify::terminal::hint_base(key, &slots, root, &c).as_ref()
            );
        }
        let hint = pack_hint(&base, &high, k + 2)?;
        let total = norm(z1) + use_hint(&mut base, &hint, k + 2)?;
        if total > bound || z1.iter().any(|z| z.unsigned_abs() > 12u64 << k) {
            continue;
        }
        bytes.extend(hint);
        bytes.extend(rice_pack(z1, k)?);
        p.schnorr_digest = digest;
        p.rice_response = bytes;
        return Some(attempt);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use TerminalProfile::*;
    #[test]
    fn statistical_salt_budget_for_three_ties() {
        use spliff_core::wire::TIES;
        // Check the integer budget across the 255 nonempty supports.
        // This is conditional on the collision law, not a proof of it.
        for profile in [StatisticalLhlZk, StatisticalLhlZk72] {
            let single = bank_width(profile, 0, false);
            let pair = bank_width(profile, 0, true);
            assert_eq!((single, pair), (72, 92));
            for rounds in 1..=32 {
                assert_eq!(bank_width(profile, rounds, false), single + rounds + 1);
                assert_eq!(
                    bank_width(profile, rounds, true),
                    pair + (rounds + 1).div_ceil(2)
                );
            }
            let rank = profile.rank();
            for support in 1..=255u8 {
                let slots = support.count_ones() as usize;
                let coeffs = slots * (PM60_D / PM60_SLOTS);
                let source = |rings| (coeffs * rings - MASK_RINGS) * 18;
                let required = |rings| coeffs * 60 * rings + 256 + 8;
                assert!(source(single + rank) >= required(rank + TIES));
                // Count both roots and all three projections per tie. Also
                // check the conservative budget crediting only 14 of the
                // rank error rings in each column. Exclude all Libra pads.
                let target = required(2 * rank + 3 * TIES);
                assert!(2 * source(pair + rank) >= target);
                assert!(2 * source(pair + rank.min(14)) >= target);
            }
        }
    }

    #[test]
    fn integer_normalization_matches_gaussian_sums() {
        for k in [25, 26, 29, 30] {
            let var = 1u128 << (2 * k);
            for sq in [0, var / 100, var * 25 / 1764] {
                let kernel = Kernel::new(ZeroAbortZk, k, sq).unwrap();
                for r in 0..4 {
                    for j in [0, 1, 7, 21, 98, 1297] {
                        let tau = j * kernel.kappa / 9;
                        let approx =
                            kernel.normalized_correction(tau, r) as f64 / (2 * kernel.denom) as f64;
                        let reference = kernel.compact_ratio(tau, r).ln();
                        assert!((approx - reference).abs() < 3e-15);
                    }
                }
            }
        }
    }

    #[test]
    fn transitions_preserve_mask_and_label() {
        for profile in [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72] {
            let mut rng = blake3::Hasher::new_keyed(&[27; 32]).finalize_xof();
            let k = profile.rice(1);
            let x: Vec<_> = (0..128).map(|i| (i - 61) * 4000).collect();
            let kernel = Kernel::new(profile, k, norm(&x)).unwrap();
            let mut coins = DiscreteGaussian::new(k, stream(&mut rng)).unwrap();
            let mut c = initial_lift(kernel.compact, &mut rng);
            let mut z: Vec<_> = (0..x.len()).map(|_| coins.sample_fixed()).collect();
            let mask = |z: &[i64], c: &[i8; 64]| {
                let mut v = vec![0; x.len()];
                shift(&mut v, &x, c);
                v.iter().zip(z).map(|(&a, &b)| b - a).collect::<Vec<_>>()
            };
            let before = mask(&z, &c);
            let rotations = Rotations::new(&x);
            for j in 0..PM60_D {
                let mut row = vec![0; x.len()];
                rotate_add(&mut row, &x, j, 1);
                let expected: i128 = row
                    .iter()
                    .zip(&z)
                    .map(|(&a, &b)| i128::from(a) * i128::from(b))
                    .sum();
                assert_eq!(rotations.dot(&z, j, true), expected);
                assert_eq!(rotations.dot(&z, j, false), expected);
            }
            let label = mod4_label(&[0xe4; 32]);
            kernel
                .transition(&mut z, &rotations, &mut c, label, &mut coins)
                .unwrap();
            assert_eq!(label, c.map(|v| v & 3));
            assert_eq!(before, mask(&z, &c));
        }
    }
    #[test]
    fn normalized_profiles_respond_in_one_attempt() {
        use spliff_verify::terminal::{begin, expand, verify};
        for profile in [ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72] {
            let mut rng = blake3::Hasher::new_keyed(&[11; 32]).finalize_xof();
            let mut x = vec![57; 8 * PM60_D];
            let width = 8 + profile.secret_rings();
            let key = TerminalKey::from(expand(&[3; 32], width));
            let Commitment {
                root: root_commitment,
                exact,
            } = commit(&key, &mut x, profile, 0, &mut rng).unwrap();
            let mut p = SpliffProof {
                profile,
                columns: 1,
                vk_digest: [3; 32],
                statement_digest: [1; 32],
                continuation: None,
                tables: vec![],
                root_commitment,
                sumcheck_rounds: vec![],
                cascade_commitments: vec![],
                linear_tie_rings: [[0; 64]; 3],
                schnorr_digest: [0; 32],
                rice_response: vec![],
            };
            let row: Rows = core::array::from_fn(|i| {
                let mut r = vec![[0; PM60_D]; width];
                for (j, d) in spliff_verify::sumcheck::DIGITS.into_iter().enumerate() {
                    r[8 + 4 * i + j][0] = d;
                    transform_ring60(&mut r[8 + 4 * i + j], false);
                }
                r
            });
            let root: Vec<_> = p.root_commitment.iter().map(expand_root).collect();
            let data: Vec<_> = x[..width * 64].chunks_exact(64).map(slots60).collect();
            let tie = core::array::from_fn(|i| inner60(&row[i], &data));
            assert!(tie.iter().all(|a| *a != [0; 64]));
            p.linear_tie_rings = tie;
            let tr = begin(&p);
            assert_eq!(
                respond(&key, &mut p, tr.clone(), &row, &root, exact, &tie, &x, rng),
                Some(1)
            );
            assert_eq!(verify(&key, &p, tr, &row, [0; 3]), Some(()));
        }
    }
}
