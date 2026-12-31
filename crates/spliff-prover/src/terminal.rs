//! Mod-4 iterative PM60 opening (Whiteout, ePrint 2026/3534, Def. 2.5).
//!
//! Every profile runs the line-mass acceptance test at each of the 64
//! steps. For an exact Gaussian start and exact tests, a step accepts with
//! probability 1/(M M') whatever the secret and the label, and the accepted
//! (lift, response) has the simulator's law. An abort restarts with a fresh
//! mask and nonce. The ideal law in `Spliff.ZK` is separate from the
//! finite-precision implementation here. CompactZk uses lift variance 16.
//! The other single-prover profiles use variance 36 and M - 1 = 5/2^20.
//!
//! Finite-precision bounds per attempt against the ideal chain
//! * each response coordinate of the start: below 2^-110 (`sample_fixed`);
//! * each lift coordinate of the start: 128-bit tail thresholds;
//! * each step: the two acceptance thresholds and the move thresholds are
//!   Q100 values with error below 2^-88 (`q100`), compared with 100-bit and
//!   128-bit uniform words; harmonics beyond the second are below 2^-130.
//!   `one_step_carries_the_target_law_to_the_scaled_target_law` enumerates
//!   a step exactly on one coefficient and bounds its L1 error by 2^-75.
//! For at most 2^17 response coordinates the sum is below 2^-80.
use crate::ProveError;
use rayon::prelude::*;
use spliff_core::wire::TieRings;
use spliff_core::{
    codec::{
        compress_root, expand_root, high_bits, mod4_label, pack_hint, pack_lift, use_hint,
        DiscreteGaussian,
    },
    field::*,
    q100, rice_pack, SpliffProof, TerminalProfile, Transcript,
};
use spliff_verify::{
    sumcheck::{bank_width, exposed_rings, mask_rings, Rows, Targets, LIMBS, MASK_RINGS},
    terminal::{nonce, profile_operator_bound, TerminalKey},
};
use zeroize::Zeroizing;

// Only the rounded indices go on the wire. Retain the full image in
// slot order locally, including the identity block of the secret.
pub struct Commitment {
    pub root: Vec<Ring60>,
    pub exact: Zeroizing<Vec<Ring60>>,
}

fn stream(rng: &mut blake3::OutputReader) -> blake3::OutputReader {
    let mut seed = Zeroizing::new([0; 32]);
    rng.fill(&mut seed[..]);
    blake3::Hasher::new_keyed(&seed).finalize_xof()
}

pub fn commit(
    key: &TerminalKey,
    x: &mut Vec<i64>,
    profile: TerminalProfile,
    rounds: usize,
    rng: &mut blake3::OutputReader,
) -> Result<Commitment, ProveError> {
    commit_reserved(key, x, profile, rounds, rng, 0)
}

/// Give every four-limb group of `rings` a sum that is exactly uniform
/// modulo `P60`. Four independent 15-bit digits would be uniform modulo
/// 2^60, which leaves 399 residues with double mass (2^-51.36 per sum).
/// Draw 60 bits, reject values of at least `P60`, and split the result into
/// four radix-2^15 digits. `put` maps the old coordinate and a digit to the
/// new coordinate: any map that changes the sum by a constant or by an
/// independent amount keeps it uniform. A tie reads its limbs from four
/// consecutive rings at one coefficient. The sumcheck reads four
/// consecutive coefficients.
fn uniform_groups(
    rings: &mut [i64],
    two: bool,
    fill: &mut dyn FnMut(&mut [u8]) -> Result<(), ProveError>,
    put: impl Fn(i64, i64) -> i64,
) -> Result<(), ProveError> {
    const MASK60: u64 = (1u64 << 60) - 1;
    let tie_len = mask_rings(two) * PM60_D;
    let mut buf = Zeroizing::new(vec![0u8; 8 * (rings.len() / LIMBS)]);
    fill(&mut buf)?;
    for (group, bytes) in buf.chunks_exact(8).enumerate() {
        let mut v = u64::from_le_bytes(bytes.try_into().unwrap()) & MASK60;
        while v >= P60 {
            let mut retry = Zeroizing::new([0u8; 8]);
            fill(&mut retry[..])?;
            v = u64::from_le_bytes(*retry) & MASK60;
        }
        for j in 0..LIMBS {
            let i = if group * LIMBS < tie_len {
                (group / PM60_D * LIMBS + j) * PM60_D + group % PM60_D
            } else {
                group * LIMBS + j
            };
            rings[i] = put(rings[i], ((v >> (15 * j)) & 32767) as i64);
        }
    }
    Ok(())
}

/// Largest squared norm of the bank and error block for which a direct
/// opening of bits is always admitted by `Kernel::new` at the base Rice
/// parameter. The data of a direct matrix has at most 2^20 coordinates.
fn blind_budget(profile: TerminalProfile) -> u128 {
    let (a, b) = Kernel::admission(profile == TerminalProfile::CompactZk);
    ((b * b) << (2 * profile.rice(1))) / (a * a) - (1 << 20)
}

/// Reserve the squared norm of independent link pads beyond the allowance
/// for a matrix of bits. Only a budget failure can trigger a size fallback.
pub fn commit_reserved(
    key: &TerminalKey,
    x: &mut Vec<i64>,
    profile: TerminalProfile,
    rounds: usize,
    rng: &mut blake3::OutputReader,
    reserved: u128,
) -> Result<Commitment, ProveError> {
    // The three-party tag has its own bank, masks and response rule in
    // spliff-apps. A single prover never commits under it.
    if profile == TerminalProfile::CoSpliffZk {
        return Err(ProveError::Response);
    }
    x.resize(x.len().next_multiple_of(PM60_D), 0);
    let start = x.len();
    let budget = blind_budget(profile).checked_sub(reserved).ok_or(ProveError::Size)?;
    let bank = bank_width(profile, rounds, false);
    let n = (bank + profile.rank()) * PM60_D;
    let statistical = matches!(
        profile,
        TerminalProfile::StatisticalLhlZk | TerminalProfile::StatisticalLhlZk72
    );
    // The LHL source model needs independent salt coordinates. Request
    // them from the OS: expanding the proof's 256-bit seed here would cap
    // the source entropy at 256 bits.
    let salt = |dst: &mut [i64]| {
        let mut bytes = Zeroizing::new(vec![0; 3 * dst.len()]);
        getrandom::fill(&mut bytes).map_err(|_| ProveError::Entropy)?;
        for (v, b) in dst.iter_mut().zip(bytes.chunks_exact(3)) {
            *v = i64::from(u32::from_le_bytes([b[0], b[1], b[2] & 3, 0])) - (1 << 17);
        }
        Ok::<_, ProveError>(())
    };
    x.resize(start + n, 0);
    // The rings whose sums are published are drawn once. Redrawing them
    // together with the norm test would favour short digits in sums that
    // must be exactly uniform.
    let published = if statistical {
        let bank = &mut x[start..start + bank * PM60_D];
        salt(bank)?;
        // The low 15 bits of each limb carry the uniform residue. The
        // three high bits stay independent and translate the sum.
        uniform_groups(
            bank,
            false,
            &mut |buf| getrandom::fill(buf).map_err(|_| ProveError::Entropy),
            |old, digit| (old & !32767) | digit,
        )?;
        bank.len()
    } else {
        // Mask and pad rings: centered digits of a uniform residue.
        // Nothing else in the bank or the error block enters a
        // published relation.
        let exposed = exposed_rings(rounds, false) * PM60_D;
        uniform_groups(
            &mut x[start..start + exposed],
            false,
            &mut |buf| {
                rng.fill(buf);
                Ok(())
            },
            |_, digit| digit - 16384,
        )?;
        exposed
    };
    // These positions reconstruct the constant coefficient of m_lin.
    // All mask digits are covered by the root before drawing any row coin.
    for j in 0..MASK_RINGS {
        x[start + j * PM60_D] = 0;
    }
    let refused = if reserved > 0 { ProveError::Size } else { ProveError::Response };
    let Some(budget) = budget.checked_sub(norm(&x[start..start + published])) else {
        return Err(refused);
    };
    // Only the secret block is redrawn until its norm is within what the
    // published rings left of the budget. The test reads no witness data,
    // so it leaves the commitment's dependence on the witness unchanged,
    // and the response sampler then never refuses a direct opening. For
    // Gaussian blocks the budget is six standard deviations above the
    // mean (CompactZk) or more.
    for _ in 0..16 {
        let secret = &mut x[start + published..];
        if statistical {
            salt(secret)?;
        } else {
            let mut g = DiscreteGaussian::new(16, stream(rng)).ok_or(ProveError::Response)?;
            g.fill_fixed(secret);
        }
        if norm(secret) <= budget {
            let data = slot_buffer(x);
            let exact = Zeroizing::new(key.map(&data, profile.rank()).ok_or(ProveError::Response)?);
            let root = exact.iter().copied().map(compress_root).collect();
            return Ok(Commitment { root, exact });
        }
    }
    Err(refused)
}

fn slot_buffer(x: &[i64]) -> Zeroizing<Vec<Ring60>> {
    Zeroizing::new(x.chunks_exact(PM60_D).map(slots60).collect())
}

pub(crate) fn shift(dst: &mut [i64], x: &[i64], c: &[i8; PM60_D]) {
    let apply = |(row, a): (&mut [i64], &[i64])| {
        let mut sum = [0; PM60_D];
        for (j, &k) in c.iter().enumerate() {
            if k != 0 {
                rotate_add(&mut sum, a, j, i64::from(k));
            }
        }
        row.copy_from_slice(&sum);
    };
    let used = dst.len().min(x.len()) / PM60_D * PM60_D;
    dst[used..].fill(0);
    if x.len() >= 64 * PM60_D {
        dst.par_chunks_exact_mut(PM60_D)
            .zip(x.par_chunks_exact(PM60_D))
            .for_each(apply);
    } else {
        dst.chunks_exact_mut(PM60_D)
            .zip(x.chunks_exact(PM60_D))
            .for_each(apply);
    }
}

#[inline]
fn rotate_add(row: &mut [i64], a: &[i64], j: usize, k: i64) {
    let (wrapped, direct) = row.split_at_mut(j);
    let (lo, hi) = a.split_at(PM60_D - j);
    for (d, &v) in direct.iter_mut().zip(lo) {
        *d += k * v;
    }
    for (d, &v) in wrapped.iter_mut().zip(hi) {
        *d -= k * v;
    }
}

// Consecutive windows in [-x, x] are the 64 signed rotations.
// Kernel::new checks ||x||_2 <= sigma/4 and sigma <= 2^30 for
// every profile, so both signs fit in i32. Each pair of signs occupies one i64,
// removing two variable-length loops per ring.
type Rotation = [i32; 2 * PM60_D];
struct Rotations {
    rows: Zeroizing<Vec<Rotation>>,
    gram: Zeroizing<[i128; PM60_D]>,
}

impl Rotations {
    fn new(x: &[i64]) -> Self {
        let rows = x
            .chunks_exact(PM60_D)
            .map(|a| {
                let mut row = [0; 2 * PM60_D];
                for i in 0..PM60_D {
                    row[i] = -a[i] as i32;
                    row[i + PM60_D] = a[i] as i32;
                }
                row
            })
            .collect();
        let mut rotations = Self {
            rows: Zeroizing::new(rows),
            gram: Zeroizing::new([0; PM60_D]),
        };
        // Each partial autocorrelation is bounded by ||x||² <= 2^56.
        rotations.gram = rotations.dot(x, true);
        rotations
    }

    fn parallel(&self) -> bool {
        self.rows.len() >= 256 && rayon::current_num_threads() > 1
    }

    #[inline(always)]
    fn window(a: &Rotation, j: usize) -> &[i32; PM60_D] {
        a[PM60_D - j..].first_chunk().unwrap()
    }

    #[inline(always)]
    fn add_row(row: &mut [i64; PM60_D], r: &[i32; PM60_D], scale: i8) {
        for i in 0..PM60_D {
            row[i] += i64::from(scale) * i64::from(r[i]);
        }
    }

    fn add(&self, dst: &mut [i64], scales: &[i8; PM60_D]) {
        let rows = dst.as_chunks_mut::<PM60_D>().0;
        let apply = |(row, a): (&mut [i64; PM60_D], &Rotation)| {
            for (j, &scale) in scales.iter().enumerate() {
                Self::add_row(row, Self::window(a, j), scale);
            }
        };
        if self.parallel() {
            rows.par_iter_mut()
                .zip(self.rows.par_iter())
                .with_min_len(32)
                .for_each(apply);
        } else {
            rows.iter_mut().zip(self.rows.iter()).for_each(apply);
        }
    }

    #[inline(always)]
    fn dot_row(row: &[i64; PM60_D], r: &[i32; PM60_D], small: bool) -> i128 {
        if small {
            // The initial draw is below 13 sigma. The steps add at most
            // 3 sqrt(64) ||x||_2 <= 6 sigma. For sigma <= 2^26, z fits
            // i32 and each ring sums to at most 19 sigma sqrt(64) ||x||_2
            // in absolute value. Widen between rings for any input length.
            let mut sum = 0i64;
            for i in 0..PM60_D {
                sum += i64::from(row[i] as i32) * i64::from(r[i]);
            }
            i128::from(sum)
        } else {
            let mut sum = 0i128;
            for i in 0..PM60_D {
                sum += i128::from(row[i]) * i128::from(r[i]);
            }
            sum
        }
    }

    // Accumulate all rotations while each pair of rings is in cache.
    fn dot(&self, z: &[i64], small: bool) -> Zeroizing<[i128; PM60_D]> {
        let rows = z.as_chunks::<PM60_D>().0;
        let block = |(rows, rotations): (&[[i64; PM60_D]], &[Rotation])| {
            let mut sums = Zeroizing::new([0i128; PM60_D]);
            for (row, a) in rows.iter().zip(rotations) {
                for (j, sum) in sums.iter_mut().enumerate() {
                    *sum += Self::dot_row(row, Self::window(a, j), small);
                }
            }
            sums
        };
        if self.parallel() {
            rows.par_chunks(32)
                .zip(self.rows.par_chunks(32))
                .map(block)
                .reduce(
                    || Zeroizing::new([0; PM60_D]),
                    |mut a, b| {
                        for j in 0..PM60_D {
                            a[j] += b[j];
                        }
                        a
                    },
                )
        } else {
            block((rows, &self.rows))
        }
    }
}

fn norm(x: &[i64]) -> u128 {
    x.iter().map(|&v| i128::from(v).pow(2) as u128).sum()
}

// Floor(2^128 Pr[|c0| >= 4j]) for D_sigma_c conditioned on 4Z, sigma_c = 4
// and 6. Every draw visits every threshold, including the vanishing tail.
const C4: [u128; 13] = [
    204529344207459094135583303701305944541,
    39852603358677591331261684385110816018,
    3108255800367498332018154081568038941,
    92096081607555293875355100801886133,
    1015950117208958475938771815854703,
    4141251780046948035987201896728,
    6220207627339686184634771533,
    3439097164367787995335042,
    699657500898863248737,
    52368166392114315,
    1442008261193,
    14607585,
    54,
];
const C6: [u128; 19] = [
    249780351294380975364297513984564299351,
    104843653391288933649960913030746918714,
    30430671511786295648363839849731398361,
    5934439675177284634583229709827040967,
    763968878409648612391375199319607862,
    64221748662466092504543546845661867,
    3501660677347759575735287371284703,
    123316526601281814436847729281505,
    2797499842822915725986576459702,
    40812113126643081859313175441,
    382483697997316773499838931,
    2301148731274846356285156,
    8883714431982190249476,
    22000938360389109364,
    34946749080430238,
    35599304400065,
    23254846423,
    9740970,
    2616,
];

fn initial_lift(compact: bool, rng: &mut blake3::OutputReader) -> [i8; 64] {
    let tails: &[u128] = if compact { &C4 } else { &C6 };
    let mut bytes = Zeroizing::new([0; 8 + 64 * 16]);
    rng.fill(&mut bytes[..]);
    core::array::from_fn(|i| {
        let u = u128::from_le_bytes(bytes[8 + i * 16..24 + i * 16].try_into().unwrap());
        let magnitude = tails.iter().map(|&t| (u < t) as i8).sum::<i8>();
        let sign = 1 - 2 * ((bytes[i / 8] >> (i % 8)) & 1) as i8;
        4 * sign * magnitude
    })
}

/// The line through (c, z) in direction (1, X^j x) carries the weights
/// w(t) = exp(-(kappa t^2 + 2 tau t) / (2 denom)). By Poisson summation the
/// mass of its residue class r modulo 4 is proportional to
/// N_r = 1 + h_1 cos(phi + r pi/2) + h_2 cos(2 phi + r pi) + ...,
/// phi = (pi/2) tau / kappa, h_k = 2 exp(-k^2 pi^2 denom / (8 kappa)).
struct Kernel {
    compact: bool,
    variance: i128,
    denom: i128,
    kappa: i128,
    /// h_1 and h_2 in Q100. h_3 is below 2^-130 for every admitted secret.
    harmonics: [i128; 2],
    /// 1/M in Q100.
    inv_m: i128,
    #[cfg(test)]
    inv_m_prime: i128,
    /// Abort thresholds 1 - theta(0) / (M' theta(r)) of the dummy test.
    dummy: [i128; 4],
    /// Fractional bits kept below one unit 1/(2 denom) of the line cost,
    /// chosen so that 2 denom 2^shift lies in [2^106, 2^107). The rounded
    /// correction then moves an exponent by less than 2^-106. Costs stay
    /// below 2^14 in natural units, so scaled costs fit in 121 bits.
    shift: u32,
}

impl Kernel {
    /// The response sampler admits a secret with a ||x||_2 <= b sigma.
    const fn admission(compact: bool) -> (u128, u128) {
        if compact {
            (109, 25)
        } else {
            (4, 1)
        }
    }

    fn new(profile: TerminalProfile, k: u32, sq: u128) -> Option<Self> {
        if k > 30 {
            return None;
        }
        let compact = profile == TerminalProfile::CompactZk;
        let sigma_sq = 1u128 << (2 * k);
        let (a, b) = Self::admission(compact);
        if sq.checked_mul(a * a)? > sigma_sq * b * b {
            return None;
        }
        Self::with(compact, sigma_sq, sq)
    }

    fn with(compact: bool, sigma_sq: u128, sq: u128) -> Option<Self> {
        use q100::{exp_neg, inv1p, mul, ONE};
        let variance = if compact { 16 } else { 36 };
        let denom = sigma_sq as i128 * variance;
        let kappa = sigma_sq as i128 + sq as i128 * variance;
        // M - 1 and M' - 1. CompactZk keeps the constants of Def. 2.5.
        // The others have sigma_c = 6, where 5/2^20 exceeds the largest
        // line ratio at ||x|| = sigma/4 (1 + 4.657e-6) and 2^-61 exceeds
        // theta(0)/theta(2) - 1 = 2^-62.07.
        let (m, m_prime) = if compact {
            ((1099739136083 - (1i128 << 40)) << 60, (1099511639543 - (1i128 << 40)) << 60)
        } else {
            (5 << 80, 1 << 39)
        };
        let harmonics = |inverse: i128| {
            let x = mul(inverse, q100::PI2_8);
            [2 * exp_neg(x), 2 * exp_neg(4 * x)]
        };
        let line = harmonics(q100::div(denom as u128, kappa as u128, 100) as i128);
        // The largest line ratio (1 + h)/(1 - h) must stay below M.
        let top = line[0] + line[1];
        if top >= ONE >> 12 || mul(ONE + top, inv1p(-top)) >= ONE + m {
            return None;
        }
        // theta(r) is the class mass of the lift alone: kappa' = 1/variance
        // at phase zero.
        let [g1, g2] = harmonics(variance * ONE);
        let theta = [ONE + g1 + g2, ONE - g2, ONE - g1 + g2, ONE - g2];
        let inv_m_prime = inv1p(m_prime);
        let mut dummy = [0; 4];
        for (d, t) in dummy.iter_mut().zip(theta) {
            *d = ONE - mul(mul(theta[0], inv1p(t - ONE)), inv_m_prime);
            if *d < 0 {
                return None;
            }
        }
        Some(Self {
            compact,
            variance,
            denom,
            kappa,
            harmonics: line,
            inv_m: inv1p(m),
            #[cfg(test)]
            inv_m_prime,
            dummy,
            shift: 106 - (2 * denom).ilog2(),
        })
    }

    /// For the reflected line (tau >= 0) and target class r, the abort
    /// threshold 1 - N_r / (M N_0) and the correction
    /// 2 denom ln(N_r / N_0) in cost units scaled by 2^shift.
    fn line(&self, tau: i128, r: i128) -> (i128, i128) {
        use q100::{cos_quarter, inv1p, ln1p, mul, ONE};
        // Only the phase modulo four quarter turns matters, so the
        // quotient may wrap.
        let t = q100::div(tau as u128, self.kappa as u128, 100) & ((1 << 102) - 1);
        let (c, s) = (cos_quarter(t as i128), cos_quarter(t as i128 - ONE));
        // cos(phi + r pi/2) is c, -s, -c, s. The second harmonic alternates.
        let odd = -(r & 1);
        let flip = -(((r + 1) >> 1) & 1);
        let first = (((s & odd) | (c & !odd)) ^ flip) - flip;
        let double = 2 * mul(c, c) - ONE;
        let [h1, h2] = self.harmonics;
        let e0 = mul(h1, c) + mul(h2, double);
        let er = mul(h1, first) + mul(h2, (double ^ odd) - odd);
        let abort = ONE - mul(mul(ONE + er, inv1p(e0)), self.inv_m);
        let log = ln1p(er) - ln1p(e0);
        let sign = log >> 127;
        let correction = q100::scale(log.unsigned_abs(), self.cost_unit(), 100) as i128;
        (abort, (correction ^ sign) - sign)
    }

    /// 2 denom, scaled by 2^shift.
    fn cost_unit(&self) -> u128 {
        (2 * self.denom as u128) << self.shift
    }

    /// The disjoint intervals [low, high) of the scaled exponential
    /// variable on which the reflected line steps outward:
    /// sum over n >= 0 of w(4n + r) / R - w(4n + 4), R = N_r / N_0.
    /// The dropped terms n >= 20 are below 2^-128.
    fn outward(&self, tau: i128, r: i128, correction: i128) -> [(i128, i128); 20] {
        let cost = |t: i128| (t * (2 * tau + t * self.kappa)) << self.shift;
        core::array::from_fn(|n| {
            let n = n as i128;
            (cost(4 * n + r) + correction, cost(4 * n + 4))
        })
    }

    /// One step from three uniform words: the Whiteout line test, the
    /// independent dummy test, and the coupling of class 0 with class r.
    /// The work does not depend on the outcome.
    fn decide(&self, tau: i128, residue: i8, [line, dummy, log]: [u128; 3]) -> Option<i64> {
        let sign = 1 - 2 * i128::from(tau < 0);
        let r = (sign * i128::from(residue)) & 3;
        let tau = tau.abs();
        let (abort, correction) = self.line(tau, r);
        // theta is even, so the public residue indexes the dummy table.
        let reject = (((line >> 28) as i128) < abort)
            | (((dummy >> 28) as i128) < self.dummy[(residue & 3) as usize]);
        let lambda = q100::scale(q100::neg_log(log) as u128, self.cost_unit(), 100) as i128;
        let mut outward = false;
        for (low, high) in self.outward(tau, r, correction) {
            outward |= (lambda >= low) & (lambda < high);
        }
        let delta = sign * (r - 4 * i128::from(!outward)) * i128::from(r != 0);
        (!reject).then_some(delta as i64)
    }

    fn step(&self, tau: i128, residue: i8, coins: &mut DiscreteGaussian) -> Option<i64> {
        self.decide(tau, residue, [coins.wide(), coins.wide(), coins.wide()])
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
        // Signed rotation R is orthogonal. Each earlier update contributes
        // delta_i <R^i x, R^j x> = delta_i <x, R^(j-i) x> to the next dot.
        // Decide in order, then apply the 64 updates in a single pass.
        let dots = x.dot(z, sigma_sq <= 1 << 52);
        let mut deltas = Zeroizing::new([0i8; PM60_D]);
        for j in 0..PM60_D {
            let mut dot = dots[j];
            for i in 0..j {
                dot += i128::from(deltas[i]) * x.gram[j - i];
            }
            let tau = sigma_sq * i128::from(c[j]) + self.variance * dot;
            deltas[j] = self.step(tau, label[j], coins)? as i8;
            c[j] += deltas[j];
        }
        x.add(z, &deltas);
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
    exact: Zeroizing<Vec<Ring60>>,
    rng: blake3::OutputReader,
) -> Option<()> {
    let data = slot_buffer(x.get(..linear[0].len() * PM60_D)?);
    let tie = core::array::from_fn(|j| inner60(&linear[j], &data));
    drop(data);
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
    mut exact: Zeroizing<Vec<Ring60>>,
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
    let mut z = Zeroizing::new(vec![0; x.len()]);
    let mut y = Zeroizing::new(vec![0; x.len()]);
    let bound = (2 * x.len() as u128) << (2 * k);
    // Every restart draws a fresh mask, so a fresh nonce and label. The
    // kernel aborts with a probability that does not depend on the secret.
    // The other restarts are functions of the lift, the response and the
    // public rounding hints.
    let attempts = if kernel.compact { 128 } else { 8 };
    let mut high = Zeroizing::new(Vec::with_capacity(rank));
    for attempt in 1..=attempts {
        let mut c = initial_lift(kernel.compact, &mut rng);
        g.fill_fixed(&mut z);
        y.copy_from_slice(&z);
        rotations.add(&mut y, &c.map(|v| -v));
        let mask = slot_buffer(&y);
        let mut base = Zeroizing::new(key.map(&mask, rank)?);
        high.clear();
        for row in base.iter_mut() {
            transform_ring60(row, true);
            high.push(row.map(|v| high_bits(v, k + 2)));
        }
        let lt = core::array::from_fn(|j| inner60(&linear[j], &mask[..linear[j].len()]));
        drop(mask);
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
                Some(&*base),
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

    /// A failed norm test redraws the secret block and leaves the rings
    /// with published sums as first drawn.
    #[test]
    fn published_rings_survive_a_redraw() {
        let rounds = 3;
        let exposed = exposed_rings(rounds, false) * PM60_D;
        for profile in [CompactZk, ZeroAbortZk] {
            let key = TerminalKey::from(spliff_verify::terminal::expand(&[7; 32], 64));
            let run = |reserved| {
                let mut rng = blake3::Hasher::new_keyed(&[9; 32]).finalize_xof();
                let mut x = Vec::new();
                commit_reserved(&key, &mut x, profile, rounds, &mut rng, reserved).map(|_| x)
            };
            let first = run(0).unwrap();
            let (pads, secret) = first.split_at(exposed);
            // Leave one less than the first secret block needs.
            let reserved = blind_budget(profile) - norm(pads) - norm(secret) + 1;
            let second = run(reserved).unwrap();
            assert_eq!(second[..exposed], *pads);
            assert_ne!(second[exposed..], *secret);
            assert!(norm(&second[exposed..]) < norm(secret));
            // Nothing fits below the published rings alone.
            let all = blind_budget(profile) - norm(pads) + 1;
            assert!(matches!(run(all), Err(ProveError::Size)));
        }
    }

    #[test]
    fn statistical_salt_budget_for_three_ties() {
        use spliff_core::wire::TIES;
        // Check the integer budget across the 255 nonempty supports.
        // This is conditional on the collision law, not a proof of it.
        for profile in [StatisticalLhlZk, StatisticalLhlZk72] {
            let single = bank_width(profile, 0, false);
            let pair = bank_width(profile, 0, true);
            assert_eq!((single, pair), (78, 92));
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

    // Direct Gaussian sums in double precision.
    fn reference_ratio(kernel: &Kernel, tau: i128, r: i128) -> f64 {
        let offset = tau as f64 / kernel.kappa as f64;
        let k = -0.5 * kernel.kappa as f64 / kernel.denom as f64;
        let omega = |s: f64| {
            let d = s - 4.0 * (s / 4.0).round();
            (-18..=18)
                .map(|i| (k * (d + 4.0 * f64::from(i)).powi(2)).exp())
                .sum::<f64>()
        };
        omega(offset + r as f64) / omega(offset)
    }

    #[test]
    fn line_thresholds_match_gaussian_sums() {
        let one = q100::ONE as f64;
        for (profile, m) in [
            (CompactZk, 1099739136083.0 / 1099511627776.0),
            (ZeroAbortZk, 1.0 + 5.0 / 1048576.0),
        ] {
            for k in [24, 26, 30] {
                let var = 1u128 << (2 * k);
                let (a, b) = Kernel::admission(profile == CompactZk);
                for sq in [0, var / 100, var * b * b / (a * a)] {
                    let kernel = Kernel::new(profile, k, sq).unwrap();
                    assert!(Kernel::new(profile, k, sq + var / 1000 + 1).is_none() || sq < var / 50);
                    for r in 0..4 {
                        for j in [0, 1, 7, 21, 98, 1297] {
                            let tau = j * kernel.kappa / 9;
                            let (abort, correction) = kernel.line(tau, r);
                            let ratio = reference_ratio(&kernel, tau, r);
                            assert!(abort > 0);
                            assert!((abort as f64 / one - (1.0 - ratio / m)).abs() < 1e-15);
                            let log = correction as f64 / kernel.cost_unit() as f64;
                            assert!((log - ratio.ln()).abs() < 1e-15);
                        }
                    }
                }
            }
        }
        // The dummy thresholds: 1 - theta(0) / (M' theta(r)).
        for (compact, variance, m_prime) in [
            (true, 16.0, 1099511639543.0 / 1099511627776.0),
            (false, 36.0, 1.0 + 0.5f64.powi(61)),
        ] {
            let kernel = Kernel::with(compact, 1 << 50, 0).unwrap();
            let theta = |r: i32| {
                (-40..=40)
                    .map(|n| (-f64::from(4 * n + r).powi(2) / (2.0 * variance)).exp())
                    .sum::<f64>()
            };
            for r in 0..4 {
                let expected = 1.0 - theta(0) / (m_prime * theta(r));
                assert!((kernel.dummy[r as usize] as f64 / one - expected).abs() < 2e-15);
                assert!(kernel.dummy[r as usize] >= 0);
            }
            assert_eq!(kernel.dummy[1], kernel.dummy[3]);
        }
    }

    #[test]
    fn decisions_follow_their_thresholds() {
        let kernel = Kernel::new(ZeroAbortZk, 25, (1u128 << 50) / 20).unwrap();
        for (i, residue) in [0i8, 1, 2, 3, 1, 2, 3].into_iter().enumerate() {
            let tau = (i as i128 * 37 - 90) * kernel.kappa / 11;
            let sign = 1 - 2 * i128::from(tau < 0);
            let r = (sign * i128::from(residue)) & 3;
            let (abort, correction) = kernel.line(tau.abs(), r);
            let pass = u128::MAX;
            // A word maps to its top 100 bits, and the test is strict.
            let edge = (abort as u128) << 28;
            assert!(kernel.decide(tau, residue, [edge - 1, pass, pass]).is_none());
            assert!(kernel.decide(tau, residue, [edge, pass, pass]).is_some());
            let edge = (kernel.dummy[residue as usize] as u128) << 28;
            assert!(kernel.decide(tau, residue, [pass, edge - 1, pass]).is_none());
            let inward = kernel.decide(tau, residue, [pass, edge, pass]).unwrap();
            // The largest word has the smallest logarithm, below every
            // interval unless the first one starts at zero or below.
            let first = kernel.outward(tau.abs(), r, correction)[0];
            let expected = if r == 0 {
                0
            } else if first.0 <= 0 {
                sign * r
            } else {
                sign * (r - 4)
            };
            assert_eq!(i128::from(inward), expected);
            assert_eq!(i128::from(inward) & 3, i128::from(residue));
            // A word whose scaled logarithm lies inside the first interval
            // steps outward.
            if r != 0 {
                let target = (first.0.max(0) + first.1) / 2;
                let exponent = q100::div(target as u128, kernel.cost_unit(), 100) as i128;
                let word = (q100::exp_neg(exponent) as u128) << 28;
                let out = kernel.decide(tau, residue, [pass, pass, word]).unwrap();
                assert_eq!(i128::from(out), sign * r);
            }
        }
    }

    /// The exact one-coefficient analogue of a kernel step: points (c, z)
    /// with z = y + c x, secret x, lift variance and sigma as given. Returns
    /// (Z_0, L1) in Q100, where Z_0 is the mass of class 0 under the target
    /// weight and L1 = sum over class-r points q of
    /// |moved mass at q - weight(q) (Z_0 / Z_r) / (M M')|.
    /// With `rejection` off the acceptance tests are skipped and the
    /// comparison is with weight(q) Z_0 / Z_r, the normalized kernel.
    fn one_step_l1(compact: bool, sigma: i128, x: i128, r: i128, rejection: bool) -> (i128, i128) {
        use q100::{div, exp_neg, mul, ONE};
        let kernel = Kernel::with(compact, (sigma * sigma) as u128, (x * x) as u128).unwrap();
        let (variance, denom) = (kernel.variance, kernel.denom);
        let weight = |c: i128, y: i128| {
            let z = y + c * x;
            let exponent = sigma * sigma * c * c + variance * z * z;
            if exponent > 180 * denom {
                return 0;
            }
            exp_neg(div(exponent as u128, 2 * denom as u128, 100) as i128)
        };
        let probability = |bound: i128| {
            if bound <= 0 {
                return ONE;
            }
            let exponent = div(bound as u128, kernel.cost_unit(), 100);
            if exponent > 180 << 100 {
                0
            } else {
                exp_neg(exponent as i128)
            }
        };
        let reach = if compact { 56 } else { 84 };
        let lines = 13 * sigma + reach * x;
        let (mut z0, mut zr) = (0i128, 0i128);
        let mut moved = std::collections::HashMap::<(i128, i128), i128>::new();
        for y in -lines..=lines {
            for c in (-reach..=reach).step_by(4) {
                let w = weight(c, y);
                z0 += w;
                zr += weight(c + r, y);
                if w == 0 {
                    continue;
                }
                let tau = sigma * sigma * c + variance * (y + c * x) * x;
                let sign = 1 - 2 * i128::from(tau < 0);
                let reflected = (sign * r) & 3;
                let (abort, correction) = kernel.line(tau.abs(), reflected);
                let mut out = 0;
                for (low, high) in kernel.outward(tau.abs(), reflected, correction) {
                    assert!(low < high);
                    out += probability(low) - probability(high);
                }
                assert!((0..=ONE).contains(&out));
                let keep = if rejection {
                    mul(ONE - abort, ONE - kernel.dummy[r as usize])
                } else {
                    ONE
                };
                let mass = mul(w, keep);
                *moved.entry((c + sign * reflected, y)).or_default() += mul(mass, out);
                *moved.entry((c + sign * (reflected - 4), y)).or_default() += mul(mass, ONE - out);
            }
        }
        let scale = div(z0 as u128, zr as u128, 100) as i128;
        let scale = if rejection {
            mul(mul(scale, kernel.inv_m), kernel.inv_m_prime)
        } else {
            scale
        };
        let mut l1 = 0;
        for y in -lines..=lines {
            for c in (-reach - 4..=reach + 4).step_by(4) {
                let expected = mul(weight(c + r, y), scale);
                l1 += (moved.remove(&(c + r, y)).unwrap_or(0) - expected).abs();
            }
        }
        assert!(moved.is_empty());
        (z0, l1)
    }

    // A step must carry the target law of class 0 to the target law of
    // class r scaled by 1/(M M'), at the largest admitted secret.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "about a minute unoptimized")]
    fn one_step_carries_the_target_law_to_the_scaled_target_law() {
        for (compact, sigma, x) in [(false, 40, 10), (true, 44, 10)] {
            let (a, b) = Kernel::admission(compact);
            assert!((a * x as u128) <= b * sigma as u128);
            assert!((a * (x as u128 + 1)) > b * sigma as u128);
            for r in 1..4 {
                let (z0, l1) = one_step_l1(compact, sigma, x, r, true);
                // Half the L1 distance per unit of input mass is below
                // 2^-76. The enumeration itself rounds at about 2^-80.
                assert!(l1 << 75 < z0, "compact {compact} r {r}: {l1} of {z0}");
            }
        }
    }

    // The same enumeration without the acceptance tests is the kernel that
    // tags 2 to 4 ran before: its output differs from the simulator's law
    // by about half the first harmonic. This keeps the test above honest.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "about a minute unoptimized")]
    fn one_step_without_acceptance_drifts_by_the_first_harmonic() {
        for r in 1..4 {
            let (z0, l1) = one_step_l1(false, 40, 10, r, false);
            assert!(l1 << 30 > z0, "r {r}: {l1} of {z0}");
            assert!(l1 << 12 < z0);
        }
    }

    #[test]
    fn shift_matches_negacyclic_convolution_across_parallel_threshold() {
        let c = core::array::from_fn(|i| (i % 5) as i8 - 2);
        for n in [1, 63, 64, 65] {
            let x: Vec<_> = (0..n * PM60_D).map(|i| i as i64 - 781).collect();
            let mut out = vec![-1; x.len()];
            shift(&mut out, &x, &c);
            for (a, row) in x.chunks_exact(PM60_D).zip(out.chunks_exact(PM60_D)) {
                let mut want = [0; PM60_D];
                for (i, &v) in a.iter().enumerate() {
                    for (j, &k) in c.iter().enumerate() {
                        let sign = if i + j < PM60_D { 1 } else { -1 };
                        want[(i + j) % PM60_D] += sign * v * i64::from(k);
                    }
                }
                assert_eq!(row, want);
            }
        }
    }

    #[test]
    fn rotations_match_scalar_across_parallel_threshold() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            for n in [255, 256, 257, 1214] {
                let x: Vec<_> = (0..n * PM60_D).map(|i| (i % 401) as i64 - 200).collect();
                let rotations = Rotations::new(&x);
                let mut z: Vec<_> = x.iter().map(|&v| v * 1_000_000).collect();
                let mut want = z.clone();
                let scales = core::array::from_fn(|i| (i % 7) as i8 - 3);
                rotations.add(&mut z, &scales);
                for (row, a) in want.chunks_exact_mut(PM60_D).zip(x.chunks_exact(PM60_D)) {
                    for (j, &scale) in scales.iter().enumerate() {
                        rotate_add(row, a, j, i64::from(scale));
                    }
                }
                assert_eq!(z, want);
                let narrow = rotations.dot(&z, true);
                let wide = rotations.dot(&z, false);
                for j in [0, 1, 31, 63] {
                    let mut rotated = vec![0; z.len()];
                    for (r, a) in rotated.chunks_exact_mut(PM60_D).zip(x.chunks_exact(PM60_D)) {
                        rotate_add(r, a, j, 1);
                    }
                    let expected = rotated
                        .iter()
                        .zip(&z)
                        .map(|(&a, &b)| i128::from(a) * i128::from(b))
                        .sum::<i128>();
                    assert_eq!(narrow[j], expected);
                    assert_eq!(wide[j], expected);
                }
            }
        });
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
            let narrow = rotations.dot(&z, true);
            let wide = rotations.dot(&z, false);
            // Compare each corrected dot with an explicit rotation and
            // update, including all signs and wrap positions.
            let mut updated = z.clone();
            let deltas: [i64; PM60_D] = core::array::from_fn(|j| (j % 7) as i64 - 3);
            for j in 0..PM60_D {
                let mut row = vec![0; x.len()];
                for (dst, src) in row.chunks_exact_mut(PM60_D).zip(x.chunks_exact(PM60_D)) {
                    rotate_add(dst, src, j, 1);
                }
                let expected: i128 = row
                    .iter()
                    .zip(&z)
                    .map(|(&a, &b)| i128::from(a) * i128::from(b))
                    .sum();
                assert_eq!(narrow[j], expected);
                assert_eq!(wide[j], expected);
                let mut corrected = narrow[j];
                for i in 0..j {
                    corrected += i128::from(deltas[i]) * rotations.gram[j - i];
                }
                let mut direct = 0i128;
                for (v, r) in updated.iter_mut().zip(row) {
                    direct += i128::from(*v) * i128::from(r);
                    *v += deltas[j] * r;
                }
                assert_eq!(corrected, direct);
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
            let width = 8 + bank_width(profile, 0, false);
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

    #[test]
    fn single_prover_refuses_the_three_party_tag() {
        use spliff_verify::terminal::expand;
        let mut rng = blake3::Hasher::new_keyed(&[1; 32]).finalize_xof();
        let width = 1 + bank_width(CoSpliffZk, 0, false);
        let key = TerminalKey::from(expand(&[2; 32], width));
        assert!(matches!(
            commit(&key, &mut vec![1; PM60_D], CoSpliffZk, 0, &mut rng),
            Err(ProveError::Response)
        ));
    }

    #[test]
    fn mask_entropy_failure_propagates_on_retry() {
        let mut rings = vec![0; MASK_RINGS * PM60_D];
        let mut calls = 0;
        let result = uniform_groups(
            &mut rings,
            false,
            &mut |buf| {
                calls += 1;
                if calls == 1 {
                    buf.fill(0xff);
                    Ok(())
                } else {
                    Err(ProveError::Entropy)
                }
            },
            |_, digit| digit,
        );
        assert!(matches!(result, Err(ProveError::Entropy)));
        assert_eq!(calls, 2);
    }

    #[test]
    fn uniform_groups_are_reduced_and_index_each_coordinate_once() {
        for two in [false, true] {
            let rings = bank_width(StatisticalLhlZk72, 10, two);
            let len = rings * PM60_D;
            let mut bank: Vec<i64> = (0..len)
                .map(|i| (((i * 37) % 8) as i64 - 4) * 32768 + 32767)
                .collect();
            let high_before: Vec<i64> = bank.iter().map(|&v| v & !32767).collect();
            uniform_groups(
                &mut bank,
                two,
                &mut |buf| getrandom::fill(buf).map_err(|_| ProveError::Entropy),
                |old, digit| (old & !32767) | digit,
            )
            .unwrap();
            // Every coordinate stays in signed 18-bit range and preserves its independent 3 high bits.
            for (&v, &hi) in bank.iter().zip(&high_before) {
                assert!((-131072..131072).contains(&v));
                assert_eq!(v & !32767, hi);
            }
            // Every 4-limb group visits distinct coordinates bijectively and has low 60 bits < P60.
            let tie_len = mask_rings(two) * PM60_D;
            let mut seen = vec![false; len];
            for group in 0..(len / LIMBS) {
                let mut low60 = 0u64;
                for j in 0..LIMBS {
                    let i = if group * LIMBS < tie_len {
                        (group / PM60_D * LIMBS + j) * PM60_D + group % PM60_D
                    } else {
                        group * LIMBS + j
                    };
                    assert!(!seen[i], "duplicate pad index {i}");
                    seen[i] = true;
                    low60 |= ((bank[i] & 32767) as u64) << (15 * j);
                }
                assert!(low60 < P60, "unreduced low60 {low60} >= P60");
            }
            assert!(seen.into_iter().all(|b| b));
        }
    }

    // For the Module-LWE profiles the tie masks and
    // Libra pads have their own rings ahead of the Gaussian secret, their
    // limbs recombine to a residue below P60 exactly as the verifier's rows
    // and the sumcheck read them, and `secret_rings()` Gaussian rings plus
    // the error block stay outside every published relation.
    #[test]
    fn exposed_rings_are_uniform_and_leave_the_gaussian_secret_untouched() {
        use spliff_verify::{
            sumcheck::{pad_rings, DIGITS, PAD_START},
            terminal::expand,
        };
        assert_eq!((1u128 << 60) - u128::from(P60), 399);
        for (profile, rounds) in [(CompactZk, 0), (CompactZk, 14), (ZeroAbortZk, 0), (ZeroAbortZk, 9)] {
            let exposed = exposed_rings(rounds, false);
            let bank = bank_width(profile, rounds, false);
            assert_eq!(exposed, MASK_RINGS + pad_rings(rounds, false));
            assert_eq!(bank - exposed, profile.secret_rings());
            assert!(profile.secret_rings() >= 24);
            let mut rng = blake3::Hasher::new_keyed(&[9; 32]).finalize_xof();
            let key = TerminalKey::from(expand(&[5; 32], 2 + bank));
            let mut x = vec![1; 2 * PM60_D];
            commit(&key, &mut x, profile, rounds, &mut rng).unwrap();
            let bank = &x[2 * PM60_D..];
            assert!(norm(bank) <= blind_budget(profile));
            // Digits are centered 15-bit values. A tie mask coefficient is
            // sum_l 2^(15 l) d_l over rings 4i..4i+4 at one coefficient.
            let offset: u128 = DIGITS.iter().map(|&d| u128::from(d) * 16384).sum();
            let residue = |digits: [i64; LIMBS]| {
                assert!(digits.iter().all(|d| (-16384..16384).contains(d)));
                let v: i128 = digits.iter().zip(DIGITS).map(|(&d, w)| i128::from(d) * w as i128).sum();
                (v + offset as i128) as u128
            };
            for tie in 0..MASK_RINGS / LIMBS {
                assert!((0..LIMBS).all(|l| bank[(tie * LIMBS + l) * PM60_D] == 0));
                for k in 1..PM60_D {
                    let v = residue(core::array::from_fn(|l| bank[(tie * LIMBS + l) * PM60_D + k]));
                    assert!(v < u128::from(P60));
                }
            }
            // A pad coefficient is four consecutive coordinates from PAD_START.
            let pads = &bank[PAD_START..exposed * PM60_D];
            assert_eq!(pads.len(), pad_rings(rounds, false) * PM60_D);
            for group in pads.chunks_exact(LIMBS) {
                assert!(residue(group.try_into().unwrap()) < u128::from(P60));
            }
            // The rest is the sigma = 2^16 Gaussian: far wider than 15 bits.
            let secret = &bank[exposed * PM60_D..];
            assert_eq!(secret.len(), (profile.secret_rings() + profile.rank()) * PM60_D);
            assert!(secret.iter().filter(|v| v.abs() > 16384).count() > secret.len() / 2);
        }
    }

}
