//! The tag-5 response: parameter budgets, each party's local rejection,
//! the shared data predicate, and what two witnesses leave in a receipt.
use crate::co_spliff::direct::*;
use crate::co_spliff::*;
use spliff_core::codec::{rice_unpack, split_hint, unpack_lift, DiscreteGaussian};
use spliff_core::wire::{CO_SPLIFF_SIZE_LIMIT, TIES};
use spliff_core::{SpliffProof, TerminalProfile};
use spliff_verify::{
    hop,
    sumcheck::{bank_width, DIGITS, LIMBS, MASK_RINGS, PAD_START},
    terminal, VerifierKey,
};

struct SplitMix(u64);

impl SplitMix {
    fn new(label: &[u8]) -> Self {
        Self(u64::from_le_bytes(
            blake3::hash(label).as_bytes()[..8].try_into().unwrap(),
        ))
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn low_lift(seed: u8) -> [i8; PM60_D] {
    (0u8..)
        .map(|i| lift(blake3::hash(&[seed, i]).as_bytes()))
        .find(|c| terminal::profile_operator_bound(PROFILE, c))
        .unwrap()
}

const TWOS: [i8; PM60_D] = [2; PM60_D];

// ---------------------------------------------------------------- budgets

#[test]
fn rep3_statistical_budget_for_root_and_mask_images() {
    assert_eq!(
        (PROFILE as u8, RANK, FREE_RINGS, SALT_BITS, LOG_SIGMA, K),
        (5, 26, 109, 13, 29, 30)
    );
    // The exact root image is 60 bits a coefficient on RANK rings. The
    // source is ONE honest party's salt on the free and error rings: the
    // other honest party only adds, the corrupt party's is known. Tie
    // masks and pads are not counted: the public ties determine them.
    for support in 1u8..=255 {
        let coefficients = 8 * support.count_ones() as usize;
        let capacity = coefficients * 60 * RANK + 256 + 8;
        let source = |error: usize| coefficients * (FREE_RINGS + error) * SALT_BITS as usize;
        // Crediting 14 error rings, as the two-column budget did.
        assert!(source(14) >= capacity);
        assert!(source(RANK) >= capacity + 1024);
        // A rejected attempt shows the exact mask image. One honest
        // party's Gaussian has at least 30 bits a coordinate, and each of
        // the two honest rejection bits costs at most two.
        let masks = coefficients * (FREE_RINGS + RANK) * 30 - 4;
        assert!(masks >= capacity + 1024);
    }
    // max D_sigma = 1 / (sigma sqrt(2 pi)) up to 2^-100: 30 bits.
    let sigma = (1u64 << LOG_SIGMA) as f64;
    assert!(sigma * (2.0 * std::f64::consts::PI).sqrt() >= (1u64 << 30) as f64);
    // The mask ties of a rejected attempt are limb sums of Gaussians. The
    // limb vectors with sum zero modulo P60 form a lattice with this
    // basis, of length below 2^15.01, so its smoothing parameter for
    // 2^-128 is below 5.4 * 2^15.01, far under sigma.
    let basis: [[i64; LIMBS]; LIMBS] = [
        [1 << 15, -1, 0, 0],
        [0, 1 << 15, -1, 0],
        [0, 0, 1 << 15, -1],
        [-399, 0, 0, 1 << 15],
    ];
    for row in basis {
        let sum = row
            .iter()
            .zip(DIGITS)
            .fold(0, |a, (&d, w)| add60(a, mul60(w, signed60(d.into()))));
        assert_eq!(sum, 0);
        assert!(norm_sq(&row) < 1 << 31);
    }
    assert!(sigma >= 6.0 * (1u64 << 16) as f64);
}

// Moments of d^2 for d uniform on [-m, m).
fn square_moments(m: u128) -> (f64, f64) {
    let fourth = |n: u128| n * (n + 1) * (2 * n + 1) * (3 * n * n + 3 * n - 1) / 30;
    let mean = (m * (2 * m * m + 1) / 3) as f64 / (2 * m) as f64;
    let variance = (fourth(m) + fourth(m - 1)) as f64 / (2 * m) as f64 - mean * mean;
    (mean, variance)
}

#[test]
fn rep3_short_norm_cap_holds_except_with_probability_2_128() -> Result<()> {
    assert_eq!(SHORT_NORM_SQ, (1 << 58) / (36 * 24 * 36 * 24));
    // sigma >= ALPHA * OPERATOR * |s| for every contribution under the cap.
    assert!(SHORT_NORM_SQ * (ALPHA * OPERATOR as u128).pow(2) <= 1 << (2 * LOG_SIGMA));
    // Bernstein for the sum of independent squares. Limb groups drawn
    // below P60 are groups of independent digits conditioned on an event
    // of probability 1 - 399 / 2^60, which costs a factor below 1 + 2^-40
    // over all groups.
    let (digit, digit_var) = square_moments(1 << (DIGIT_BITS - 1));
    let (salt, salt_var) = square_moments(1 << (SALT_BITS - 1));
    let range = (1u64 << (2 * DIGIT_BITS - 2)) as f64;
    for rounds in 1..=MAX_ROUNDS {
        let digits = ((MASK_RINGS + rounds + 1) * PM60_D - MASK_RINGS) as f64;
        let salts = ((FREE_RINGS + RANK) * PM60_D) as f64;
        let t = SHORT_NORM_SQ as f64 - digits * digit - salts * salt;
        assert!(t > 0.0);
        let variance = digits * digit_var + salts * salt_var;
        let exponent = t * t / (2.0 * (variance + range * t / 3.0));
        assert!(exponent > 129.0 * std::f64::consts::LN_2, "rounds {rounds}");
    }
    // The layout the bound is about.
    let dummy: Vec<i64> = (0..PM60_D as i64).map(|i| 16383 - i).collect();
    let s = short_contribution(MAX_ROUNDS, &dummy)?;
    let bank = bank_width(PROFILE, MAX_ROUNDS, false);
    assert_eq!(bank, MASK_RINGS + MAX_ROUNDS + 1 + FREE_RINGS);
    assert_eq!(s.len(), (bank + RANK) * PM60_D);
    assert!(norm_sq(&s) <= SHORT_NORM_SQ);
    let end = PAD_START + MAX_ROUNDS * PM60_D;
    assert_eq!(s[end..end + PM60_D], dummy);
    let canonical = |limbs: [i64; LIMBS]| {
        limbs
            .iter()
            .enumerate()
            .fold(0u64, |v, (l, &d)| v | ((d + 16384) as u64) << (15 * l))
    };
    let mut seen = std::collections::HashSet::new();
    for tie in 0..TIES {
        for k in 0..PM60_D {
            let limbs = array::from_fn(|l| s[(tie * LIMBS + l) * PM60_D + k]);
            if k == 0 {
                assert_eq!(limbs, [0; LIMBS]);
            } else {
                assert!(limbs.iter().all(|d| (-16384..16384).contains(d)));
                assert!(canonical(limbs) < P60);
                seen.insert(canonical(limbs));
            }
        }
    }
    for limbs in s[PAD_START..end].as_chunks::<LIMBS>().0 {
        assert!(canonical(*limbs) < P60);
        seen.insert(canonical(*limbs));
    }
    // Distinct 60-bit values: no group is a copy of another.
    assert_eq!(
        seen.len(),
        TIES * (PM60_D - 1) + MAX_ROUNDS * PM60_D / LIMBS
    );
    let bound = 1 << (SALT_BITS - 1);
    let salts = &s[end + PM60_D..];
    assert!(salts.iter().all(|v| (-bound..bound).contains(v)));
    assert!(salts.iter().any(|&v| v < -bound / 2) && salts.iter().any(|&v| v >= bound / 2));
    Ok(())
}

#[test]
fn rep3_receipt_size_limit_covers_every_valid_response() {
    // The widest opening: every direct coordinate and the deepest bank.
    let bank = bank_width(PROFILE, MAX_ROUNDS, false);
    let width = hop::MULTI / PM60_D + bank;
    assert_eq!((bank, width), (138, 346));
    let n = (width * PM60_D) as u128;
    // The verifier allows sum z^2 <= 2 (N + RANK 64) 2^(2K). A coordinate
    // costs K + 1 bits and floor(zigzag / 2^K) <= 2 |z| / 2^K more, and
    // sum |z| <= sqrt(N sum z^2).
    let unary = 2 * ((2 * n * (n + (RANK * PM60_D) as u128)).isqrt() + 1);
    let rice = ((n * (K as u128 + 1) + unary).div_ceil(8)) as usize;
    let header = 8 + 64 + 2 + 2 + 48;
    let other = header
        + 336 * RANK
        + 2
        + 120 * (MAX_ROUNDS + 1)
        + 2
        + 480 * TIES
        + 32
        + 4
        + 32
        + 8 * RANK
        + 2
        + 2 * RANK * PM60_D;
    assert_eq!((rice, other), (93_926, 15_950));
    assert!(rice + other < CO_SPLIFF_SIZE_LIMIT);
}

// -------------------------------------------------------- local rejection

#[test]
fn local_rejection_threshold_is_the_closed_form() {
    let m = (12.0 / ALPHA as f64 + 1.0 / (2.0 * (ALPHA * ALPHA) as f64)).exp();
    let one = spliff_core::q100::ONE;
    assert!((LN_M as f64 / one as f64 - m.ln()).abs() < 1e-15);
    let two_variance = (1u128 << (2 * LOG_SIGMA + 1)) as f64;
    for t in [
        0i128,
        1,
        -1,
        1 << 40,
        -(1 << 40),
        3 << 57,
        -(3 << 55),
        77 << 59,
    ] {
        // -ln U >= theta has probability min(1, exp(-theta)).
        let theta = (t << (100 - 2 * LOG_SIGMA - 1)) + LN_M;
        assert!(accepts(t, theta) && !accepts(t, theta - 1));
        let expected = t as f64 / two_variance + m.ln();
        assert!((theta as f64 / one as f64 - expected).abs() < 1e-12 * expected.abs().max(1.0));
        if theta > 0 {
            let p = spliff_core::q100::exp_neg(theta) as f64 / one as f64;
            assert!((p - (-expected).exp()).abs() < 1e-12);
        } else {
            // The ratio is over M: the test clamps to probability one.
            assert!(accepts(t, 0));
        }
    }
}

// A vector along `direction` with |c s| as close below `target` as an
// integer scaling allows.
fn secret(c: &[i8; PM60_D], direction: &[i64], target: f64) -> Vec<i64> {
    let unit = (norm_sq(&negacyclic(c, direction)) as f64).sqrt();
    let scale = (target / unit).floor() as i64;
    direction.iter().map(|d| d * scale).collect()
}

#[test]
fn local_rejection_rate_and_centre_do_not_depend_on_the_secret() {
    const TRIALS: usize = 1 << 14;
    let c = low_lift(1);
    let sigma = (1u64 << LOG_SIGMA) as f64;
    let ramp: Vec<i64> = (0..PM60_D as i64).map(|i| i % 7 - 3).collect();
    let spike: Vec<i64> = (0..PM60_D as i64)
        .map(|i| i64::from(i == 5) * 9 - (i % 2))
        .collect();
    // Zero, the largest norm the protocol admits, and three times that.
    let secrets = [
        vec![0; PM60_D],
        secret(&c, &ramp, sigma / ALPHA as f64),
        secret(&c, &spike, sigma / 12.0),
    ];
    let shift = |s: &[i64]| (norm_sq(&negacyclic(&c, s)) as f64).sqrt() / sigma;
    assert!(shift(&secrets[1]) <= 1.0 / ALPHA as f64 && shift(&secrets[1]) > 0.027);
    assert!(shift(&secrets[2]) > 0.083);
    let m = (12.0 / ALPHA as f64 + 1.0 / (2.0 * (ALPHA * ALPHA) as f64)).exp();
    let rate_sd = ((1.0 / m) * (1.0 - 1.0 / m) / TRIALS as f64).sqrt();
    let mut rates = vec![];
    for (i, s) in secrets.iter().enumerate() {
        // The same masks and coins for every secret.
        let mut g = DiscreteGaussian::new(
            LOG_SIGMA,
            blake3::Hasher::new_keyed(&[61; 32]).finalize_xof(),
        )
        .unwrap();
        let v = negacyclic(&c, s);
        let length = shift(s) * sigma;
        let mut y = vec![0; PM60_D];
        let (mut accepted, mut centre, mut raw) = (0usize, 0.0, 0.0);
        for _ in 0..TRIALS {
            g.fill_fixed(&mut y);
            let along: i128 = y
                .iter()
                .zip(&v)
                .map(|(&y, &v)| i128::from(y + v) * i128::from(v))
                .sum();
            // <z, v> / (sigma |v|) is standard normal for a centred z.
            let w = if length > 0.0 {
                along as f64 / (sigma * length)
            } else {
                0.0
            };
            raw += w;
            if accepts(exponent(&c, s, &y), g.neg_log_q100()) {
                accepted += 1;
                centre += w;
            }
        }
        let rate = accepted as f64 / TRIALS as f64;
        assert!(
            (rate - 1.0 / m).abs() < 5.0 * rate_sd,
            "secret {i}: rate {rate}"
        );
        rates.push(rate);
        let tolerance = 5.0 / (accepted as f64).sqrt();
        assert!((centre / accepted as f64).abs() < tolerance, "secret {i}");
        // Without the test the response is centred at v: the statistic
        // above would see it for the long secret.
        let raw = raw / TRIALS as f64;
        assert!((raw - shift(s)).abs() < 5.0 / (TRIALS as f64).sqrt());
        if i == 2 {
            assert!(raw > tolerance);
        }
    }
    for pair in rates.windows(2) {
        assert!((pair[0] - pair[1]).abs() < 5.0 * rate_sd * 2f64.sqrt());
    }
}

// ----------------------------------------------------- the data predicate

fn states() -> Three<PartyState> {
    array::from_fn(|id| PartyState {
        id,
        coins: array::from_fn(|j| {
            blake3::Hasher::new_keyed(&[((id + j) % 3) as u8; 32])
                .update(b"predicate")
                .finalize_xof()
        }),
    })
}

fn xor_shares(bits: &[bool], rng: &mut SplitMix) -> Three<Pair<Vec<u8>>> {
    let len = bits.len().div_ceil(8);
    let mut parts = [vec![0u8; len], vec![0u8; len], vec![0u8; len]];
    for i in 0..len {
        parts[0][i] = rng.next() as u8;
        parts[1][i] = rng.next() as u8;
        parts[2][i] = parts[0][i] ^ parts[1][i];
    }
    for (i, &b) in bits.iter().enumerate() {
        parts[2][i / 8] ^= u8::from(b) << (i % 8);
    }
    array::from_fn(|p| [parts[p].clone(), parts[(p + 1) % 3].clone()])
}

fn shifts(c: &[i8; PM60_D], wires: &[bool]) -> Vec<i64> {
    wires
        .chunks_exact(PM60_D)
        .flat_map(|ring| negacyclic(c, &ring.iter().map(|&b| i64::from(b)).collect::<Vec<_>>()))
        .collect()
}

// The opened bit of the shared predicate, and its traffic.
fn shared(
    c: &[i8; PM60_D],
    wires: &[bool],
    masks: &[u64],
    bits: usize,
    rng: &mut SplitMix,
) -> (bool, ChannelStats) {
    let rings = wires.len() / PM60_D;
    let w = xor_shares(wires, rng);
    let expanded: Vec<bool> = masks
        .iter()
        .flat_map(|&u| (0..bits).map(move |k| (u >> k) & 1 == 1))
        .collect();
    let m = xor_shares(&expanded, rng);
    let inputs =
        array::from_fn(|id| predicate_inputs(id, &w[id], wires.len(), &m[id], rings, bits));
    let mut parties = states();
    let mut channel = ChannelStats::default();
    let bit = data_accept(parties.each_mut(), inputs, c, rings, bits, &mut channel);
    (bit, channel)
}

fn random_wires(n: usize, rng: &mut SplitMix) -> Vec<bool> {
    (0..n).map(|_| rng.next() & 1 == 1).collect()
}

#[test]
fn data_predicate_circuit_is_the_inner_box_test() {
    let mut rng = SplitMix::new(b"predicate circuit");
    let alternating: [i8; PM60_D] = array::from_fn(|i| if i % 2 == 0 { 2 } else { -2 });
    let lifts = [low_lift(2), low_lift(3), TWOS, alternating, [0; PM60_D]];
    for (bits, cases) in [(11usize, 3usize), (DATA_BITS, 1)] {
        let top = 1i64 << bits;
        for c in &lifts[..if bits == 11 { 5 } else { 2 }] {
            for rings in [1usize, 2, 65] {
                // One multi-word case per lift is enough.
                if rings == 65 && (bits != 11 || *c != lifts[0]) {
                    continue;
                }
                let wires = random_wires(rings * PM60_D, &mut rng);
                let v = shifts(c, &wires);
                assert!(v.iter().all(|x| x.abs() <= BETA));
                // Always inside: BETA - v <= u < 2^bits - BETA - v.
                let base: Vec<u64> = (0..wires.len())
                    .map(|_| (2 * BETA) as u64 + rng.next() % (top - 4 * BETA) as u64)
                    .collect();
                assert!(base.iter().zip(&v).all(|(&u, &v)| inner(u, v, bits)));
                let (bit, traffic) = shared(c, &wires, &base, bits, &mut rng);
                assert!(bit);
                // Every AND gate is one bit per ring, per party.
                let (plan, _) = predicate(c, bits);
                assert!(traffic.bytes_per_party >= plan.and_gates() * rings / 8);
                assert_eq!(traffic.broadcast_bytes_per_party, 0);
                // Move one coordinate to each edge of the inner box.
                for case in 0..cases {
                    let at = match case {
                        0 => 0,
                        1 => wires.len() - 1,
                        _ => rng.next() as usize % wires.len(),
                    };
                    let edges = [
                        (BETA - v[at] - 1, false),
                        (BETA - v[at], true),
                        (top - BETA - v[at] - 1, true),
                        (top - BETA - v[at], false),
                        (0, v[at] == BETA),
                        (top - 1, v[at] == -BETA),
                    ];
                    for (u, inside) in edges {
                        if !(0..top).contains(&u) {
                            continue;
                        }
                        let mut masks = base.clone();
                        masks[at] = u as u64;
                        assert_eq!(inner(u as u64, v[at], bits), inside);
                        assert_eq!(shared(c, &wires, &masks, bits, &mut rng).0, inside);
                    }
                }
            }
        }
    }
}

// Two witnesses of two rings: weights 64 and 0 on the first, equal
// weights on disjoint halves on the second.
fn two_witnesses() -> Pair<Vec<bool>> {
    let left: Vec<bool> = (0..2 * PM60_D)
        .map(|i| i < PM60_D || i % PM60_D < 32)
        .collect();
    let right: Vec<bool> = (0..2 * PM60_D)
        .map(|i| i >= PM60_D && i % PM60_D >= 32)
        .collect();
    let weight = |w: &[bool]| w.iter().filter(|&&b| b).count();
    assert_eq!((weight(&left), weight(&right)), (96, 32));
    assert_eq!(weight(&left[PM60_D..]), weight(&right[PM60_D..]));
    assert!(left[PM60_D..]
        .iter()
        .zip(&right[PM60_D..])
        .all(|(a, b)| !(a & b)));
    [left, right]
}

#[test]
fn data_rejection_is_exact_under_mask_translation() {
    // One coordinate: every shift leaves the same number of accepting
    // masks, and they open exactly the inner box, each response once.
    let bits = 10;
    let top = 1i64 << bits;
    for v in -BETA..=BETA {
        let opened: Vec<i64> = (0..top as u64)
            .filter(|&u| inner(u, v, bits))
            .map(|u| u as i64 - top / 2 + v)
            .collect();
        assert_eq!(opened.len() as i64, top - 2 * BETA);
        assert!(opened.iter().copied().eq(-top / 2 + BETA..top / 2 - BETA));
    }
    // Two witnesses under the same public lift, through the shared
    // predicate: translating the mask by c (W - W') keeps the opened bit
    // and the opened response.
    let mut rng = SplitMix::new(b"mask translation");
    let [left, right] = two_witnesses();
    let bits = 11;
    let top = 1i64 << bits;
    let (mut accepted, mut rejected) = (0, 0);
    for trial in 0..96 {
        let c = if trial % 3 == 0 {
            TWOS
        } else {
            low_lift(trial as u8)
        };
        let (v, w) = (shifts(&c, &left), shifts(&c, &right));
        assert_ne!(v, w);
        // Deep inside the box, and on odd trials one coordinate just
        // outside it, so both outcomes occur.
        let mut masks: Vec<u64> = (0..left.len())
            .map(|_| (2 * BETA) as u64 + rng.next() % (top - 4 * BETA) as u64)
            .collect();
        if trial % 2 == 1 {
            let at = rng.next() as usize % masks.len();
            masks[at] = if v[at] < BETA {
                (BETA - v[at] - 1) as u64
            } else {
                (top - BETA - v[at]) as u64
            };
            assert!(!inner(masks[at], v[at], bits));
        }
        let moved: Vec<i64> = masks
            .iter()
            .zip(v.iter().zip(&w))
            .map(|(&u, (v, w))| u as i64 + v - w)
            .collect();
        let (bit, _) = shared(&c, &left, &masks, bits, &mut rng);
        if bit {
            accepted += 1;
            assert!(moved.iter().all(|u| (0..top).contains(u)));
        } else {
            rejected += 1;
        }
        if moved.iter().all(|u| (0..top).contains(u)) {
            let moved: Vec<u64> = moved.iter().map(|&u| u as u64).collect();
            assert_eq!(shared(&c, &right, &moved, bits, &mut rng).0, bit);
            // z = y + c W on both sides.
            for i in 0..masks.len() {
                assert_eq!(masks[i] as i64 + v[i], moved[i] as i64 + w[i]);
            }
        }
    }
    assert_eq!((accepted, rejected), (48, 48));
}

// ------------------------------------------------ two-witness statistics

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// This protocol: a uniform box mask and the inner-box predicate.
    Rejected,
    /// The same mask with the predicate deleted.
    Unrejected,
    /// The response rule this module replaced: three independent uniform
    /// 18-bit contributions, opened without any test.
    Old,
}

struct Sample {
    count: usize,
    sums: Vec<i64>,
    /// Coordinates opened outside the mask's own range.
    outside: usize,
    /// Coordinates in the top and bottom 2 BETA of the inner box.
    band: usize,
}

fn sample(rule: Rule, v: &[i64], draws: usize, rng: &mut SplitMix) -> Sample {
    let half = 1i64 << (DATA_BITS - 1);
    let mut out = Sample {
        count: 0,
        sums: vec![0; v.len()],
        outside: 0,
        band: 0,
    };
    let mut z = vec![0i64; v.len()];
    for _ in 0..draws {
        let mut ok = true;
        for (z, &v) in z.iter_mut().zip(v) {
            let r = rng.next();
            *z = match rule {
                Rule::Old => {
                    let part = |k: u32| ((r >> (18 * k)) & 0x3ffff) as i64 - (1 << 17);
                    part(0) + part(1) + part(2) + v
                }
                _ => {
                    let u = r >> (64 - DATA_BITS);
                    ok &= rule == Rule::Unrejected || inner(u, v, DATA_BITS);
                    u as i64 - half + v
                }
            };
        }
        if !ok {
            continue;
        }
        out.count += 1;
        for (i, &z) in z.iter().enumerate() {
            out.sums[i] += z;
            out.outside += usize::from(!(-half..half).contains(&z));
            let edge = half - BETA;
            out.band += usize::from(z >= edge - 2 * BETA || z < -edge + 2 * BETA);
            if rule == Rule::Rejected {
                assert!((-edge..edge).contains(&z));
            }
        }
    }
    out
}

/// The matched filter for a shift between the two witnesses, in standard
/// deviations of its null law: sum_i d_i (mean_left z_i - mean_right z_i)
/// over |d| sd sqrt(1/n_left + 1/n_right).
fn separation(left: &Sample, right: &Sample, d: &[i64], sd: f64) -> f64 {
    let mean = |s: &Sample, i: usize| s.sums[i] as f64 / s.count as f64;
    let signal: f64 = (0..d.len())
        .map(|i| d[i] as f64 * (mean(left, i) - mean(right, i)))
        .sum();
    let noise = (norm_sq(d) as f64).sqrt() * sd;
    signal / (noise * (1.0 / left.count as f64 + 1.0 / right.count as f64).sqrt())
}

#[test]
fn two_witness_statistics_separate_the_old_rule_and_not_this_one() {
    const DRAWS: usize = 1 << 21;
    const THRESHOLD: f64 = 4.0;
    let c = TWOS;
    let [left, right] = two_witnesses();
    let (v, w) = (shifts(&c, &left), shifts(&c, &right));
    let d: Vec<i64> = v.iter().zip(&w).map(|(a, b)| a - b).collect();
    let length = (norm_sq(&d) as f64).sqrt();
    let old_sd = (3.0 * ((1u64 << 36) as f64 - 1.0) / 12.0).sqrt();
    let width = (1u64 << DATA_BITS) as f64;
    let box_sd = (((width - (2 * BETA) as f64).powi(2) - 1.0) / 12.0).sqrt();
    // What the filter must show on the old rule at this sample count.
    let expected = length / old_sd * (DRAWS as f64 / 2.0).sqrt();
    assert!(expected > THRESHOLD + 2.0, "expected {expected}");

    let run = |rule: Rule, label: &[u8]| {
        let mut rng = SplitMix::new(label);
        [
            sample(rule, &v, DRAWS, &mut rng),
            sample(rule, &w, DRAWS, &mut rng),
        ]
    };
    // (iii) The old rule: the filter finds the witness.
    let [a, b] = run(Rule::Old, b"old rule");
    let old = separation(&a, &b, &d, old_sd);
    assert!(old > THRESHOLD, "old rule separation {old}");
    assert!((old - expected).abs() < 4.0);

    // (ii) This rule, same filter, same draws, same threshold.
    let [a, b] = run(Rule::Rejected, b"this rule");
    let new = separation(&a, &b, &d, box_sd);
    assert!(new.abs() < THRESHOLD, "separation {new}");
    // Acceptance does not depend on the witness: (1 - 2 BETA / 2^26)^128.
    let rate = (1.0 - (2 * BETA) as f64 / width).powi(v.len() as i32);
    let sd = (rate * (1.0 - rate) / DRAWS as f64).sqrt();
    for s in [&a, &b] {
        assert!((s.count as f64 / DRAWS as f64 - rate).abs() < 5.0 * sd);
        assert_eq!(s.outside, 0);
    }
    // Edges: the outer bands of the inner box fill equally.
    let band = 4.0 * BETA as f64 / (width - (2 * BETA) as f64) * (DRAWS * v.len()) as f64;
    assert!(band > 2000.0);
    assert!((a.band as f64 - b.band as f64).abs() < 5.0 * (2.0 * band).sqrt());
    assert!((a.band as f64 - band).abs() < 5.0 * band.sqrt());

    // Deleting the predicate moves the edges with the witness. On the
    // first ring one witness has shift zero and stays inside the mask
    // range; the other leaves it sum |v_i| / 2^26 times per draw.
    assert!(w[..PM60_D].iter().all(|&x| x == 0));
    let ring = |x: &[i64], label: &[u8]| {
        sample(
            Rule::Unrejected,
            &x[..PM60_D],
            DRAWS,
            &mut SplitMix::new(label),
        )
        .outside
    };
    let leak: i64 = v[..PM60_D].iter().map(|x| x.abs()).sum();
    let hits = leak as f64 / width * DRAWS as f64;
    assert!(hits > 100.0);
    let seen = ring(&v, b"no predicate") as f64;
    assert!((seen - hits).abs() < 5.0 * hits.sqrt(), "{seen} {hits}");
    assert_eq!(ring(&w, b"no predicate"), 0);
}

// ------------------------------------------------------------ end to end

// One data ring per row and one equation between two hints: the all-zero
// and the all-one assignments of the 62 hint bits are both witnesses.
fn free_relation(ones: bool) -> Witness {
    let mut t = crate::table("free", 62);
    crate::linear(&mut t, [(2, 1), (3, -1)]);
    let mut w = Witness::new("free", &[]);
    w.table(t, 4, move |_, r| {
        r.put(if ones { (1 << 31) - 1 } else { 0 }, 31);
        r.put(if ones { (1 << 31) - 1 } else { 0 }, 31);
    });
    w
}

struct Opened {
    data: Vec<i64>,
    short: Vec<i64>,
}

fn opened(vk: &VerifierKey, w: &Witness) -> Result<Opened> {
    let receipt = prove_rep3(vk, &w.statement, share_hints(w)?)?;
    assert!(vk.verify_co_spliff(&w.statement, &receipt.proof));
    let p = SpliffProof::from_bytes_co_spliff(&receipt.proof).ok_or("receipt")?;
    let (c, rest) = unpack_lift(PROFILE, &p.schnorr_digest, &p.rice_response).ok_or("lift")?;
    assert_eq!(c, lift(&p.schnorr_digest));
    assert!(terminal::operator_bound(&c, OPERATOR));
    let (_, rice) = split_hint(rest, RANK).ok_or("hint")?;
    let coords = w.srel.tables[0].num_wires as usize * 4;
    let width = coords.div_ceil(PM60_D) + bank_width(PROFILE, receipt.row_rounds, false);
    let z = rice_unpack(rice, width * PM60_D, K, 12 << K, u128::MAX).ok_or("response")?;
    let (data, short) = z.split_at(coords.next_multiple_of(PM60_D));
    Ok(Opened {
        data: data.to_vec(),
        short: short.to_vec(),
    })
}

#[test]
fn rep3_receipts_of_two_witnesses_open_the_same_boxes() -> Result<()> {
    const RECEIPTS: usize = 6;
    let witnesses = [free_relation(false), free_relation(true)];
    let vk = VerifierKey::from_srel(witnesses[0].srel.clone());
    assert_eq!(
        vk.vk_digest,
        VerifierKey::from_srel(witnesses[1].srel.clone()).vk_digest
    );
    let edge = (1i64 << (DATA_BITS - 1)) - BETA;
    let box_sd = (edge as f64) / 3f64.sqrt();
    let mut means = vec![];
    for w in &witnesses {
        let (mut sum, mut n, mut squares, mut m) = (0.0, 0usize, 0.0, 0usize);
        for _ in 0..RECEIPTS {
            let o = opened(&vk, w)?;
            assert_eq!(o.data.len(), 256);
            assert!(o.data.iter().all(|z| (-edge..edge).contains(z)));
            sum += o.data.iter().map(|&z| z as f64).sum::<f64>();
            n += o.data.len();
            squares += o.short.iter().map(|&z| (z as f64).powi(2)).sum::<f64>();
            m += o.short.len();
        }
        // The data response fills its box: mean zero, variance edge^2 / 3.
        let mean = sum / n as f64;
        assert!(mean.abs() < 5.0 * box_sd / (n as f64).sqrt());
        means.push(mean);
        // Three Gaussians of width 2^29 on every short coordinate.
        let variance = squares / m as f64 / (3.0 * (1u128 << (2 * LOG_SIGMA)) as f64);
        assert!(
            (variance - 1.0).abs() < 5.0 * (2.0 / m as f64).sqrt(),
            "{variance}"
        );
    }
    let n = (RECEIPTS * 256) as f64;
    assert!((means[0] - means[1]).abs() < 5.0 * box_sd * (2.0 / n).sqrt());
    // A profile other than tag 5 cannot be asked for these receipts.
    let receipt = prove_rep3(&vk, &witnesses[1].statement, share_hints(&witnesses[1])?)?;
    for profile in super::SINGLE_PROVER {
        assert!(!vk.verify_with_profile(&witnesses[1].statement, &receipt.proof, profile));
    }
    assert!(vk.verify_with_profile(
        &witnesses[1].statement,
        &receipt.proof,
        TerminalProfile::CoSpliffZk
    ));
    Ok(())
}
