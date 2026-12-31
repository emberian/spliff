//! The tag-5 response: parameter budgets, each party's local rejection,
//! the shared data predicate, and what two witnesses leave in a receipt.
use crate::co_spliff::direct::*;
use crate::co_spliff::*;
use rayon::prelude::*;
use spliff_core::codec::{centered, rice_unpack, split_hint, unpack_lift};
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
        // Tag5.budgets charges all mask ties, four outcome bits and
        // conditioning on a rejection of probability at least 2^-128.
        let disclosure = TIES * PM60_D * 60 + 4 + 128;
        let masks = coefficients * (FREE_RINGS + RANK) * 30;
        assert!(masks >= capacity + 1024 + disclosure);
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
    let unit = (norm_sq(&shift_of(c, direction)) as f64).sqrt();
    let scale = (target / unit).floor() as i64;
    direction.iter().map(|d| d * scale).collect()
}

fn shift_of(c: &[i8; PM60_D], s: &[i64]) -> Vec<i64> {
    s.chunks_exact(PM60_D)
        .flat_map(|ring| negacyclic(c, ring))
        .collect()
}

// `exponent` against the product that `respond` opens: |y + c s|^2 - |y|^2
// with `c s` taken in the slot domain.
#[test]
fn local_exponent_is_the_norm_gap_of_the_opened_response() {
    let mut rng = SplitMix::new(b"exponent");
    for seed in 0..8u8 {
        let c = if seed == 0 { TWOS } else { low_lift(seed) };
        let s: Vec<i64> = (0..3 * PM60_D)
            .map(|_| (rng.next() >> 49) as i64 - (1 << 14))
            .collect();
        let y: Vec<i64> = (0..3 * PM60_D)
            .map(|_| (rng.next() >> 30) as i64 - (1 << 33))
            .collect();
        let lifted = slots60(&c.map(i64::from));
        let mut z = vec![];
        for (s, y) in s.chunks_exact(PM60_D).zip(y.chunks_exact(PM60_D)) {
            let mut ring = hop::add_product(&slots60(y), &lifted, &slots60(s));
            transform_ring60(&mut ring, true);
            z.extend(ring.map(centered));
        }
        let v = shift_of(&c, &s);
        assert!(z
            .iter()
            .zip(y.iter().zip(&v))
            .all(|(z, (y, v))| *z == y + v));
        assert_eq!(
            exponent(&c, &s, &y),
            norm_sq(&z) as i128 - norm_sq(&y) as i128
        );
    }
}

#[derive(Default)]
struct Filter {
    trials: usize,
    accepted: usize,
    /// The sum of `<y + v, v>` over the accepted attempts.
    kept: i128,
    /// The same sum over every attempt.
    all: i128,
}

// `chunks * per` attempts of one party that holds `s`, each a fresh mask
// from `Prover::draw_short` and the bit of `Prover::local`.
fn filter(c: &[i8; PM60_D], s: &[i64], label: u8, chunks: usize, per: usize) -> Filter {
    let v = shift_of(c, s);
    (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut seed = [label; 32];
            seed[..8].copy_from_slice(&(chunk as u64).to_le_bytes());
            let mut party = Prover::short_only(s.to_vec(), &seed).unwrap();
            let mut f = Filter::default();
            for _ in 0..per {
                let (y, bit) = party.short_attempt(c);
                let along: i128 = y
                    .iter()
                    .zip(&v)
                    .map(|(&y, &v)| i128::from(y + v) * i128::from(v))
                    .sum();
                f.trials += 1;
                f.all += along;
                if bit {
                    f.accepted += 1;
                    f.kept += along;
                }
            }
            f
        })
        .reduce(Filter::default, |a, b| Filter {
            trials: a.trials + b.trials,
            accepted: a.accepted + b.accepted,
            kept: a.kept + b.kept,
            all: a.all + b.all,
        })
}

// The matched filter for a response that is not centred at zero is
// w = <z, v> / (sigma |v|) with v = c s: standard normal when z is the
// centred Gaussian, so its mean over n accepted attempts has standard
// error 1 / sqrt(n).
//
// At the largest shift the protocol admits, |v| = sigma / ALPHA, the mean
// of w is
//   0            under the rule of `accepts`,
//   |v| / 2sigma with its exponent halved (1 / 72),
//   |v| / sigma  with no test at all (1 / 36),
//   2|v| / sigma with the sign of its exponent flipped (1 / 18).
// 2^19 attempts leave about 375,500 accepted, a standard error of
// 1.63e-3: the three wrong rules sit 8.5, 17 and 34 standard errors from
// zero, and the test allows 3.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "2^19 + 2^16 attempts of fixed-work Gaussian vectors: release only"
)]
fn local_rejection_centres_the_response_at_the_largest_admitted_shift() {
    const CHUNKS: usize = 64;
    let c = low_lift(1);
    let sigma = (1u64 << LOG_SIGMA) as f64;
    let m = (12.0 / ALPHA as f64 + 1.0 / (2.0 * (ALPHA * ALPHA) as f64)).exp();
    let ramp: Vec<i64> = (0..PM60_D as i64).map(|i| i % 7 - 3).collect();
    let long = secret(&c, &ramp, sigma / ALPHA as f64);
    let length = (norm_sq(&shift_of(&c, &long)) as f64).sqrt();
    let shift = length / sigma;
    assert!(shift <= 1.0 / ALPHA as f64 && shift > 0.9999 / ALPHA as f64);

    let f = filter(&c, &long, 1, CHUNKS, 1 << 13);
    assert_eq!(f.trials, 1 << 19);
    let n = f.accepted as f64;
    let se = 1.0 / n.sqrt();
    assert!(se < 1.64e-3 && shift / 2.0 > 8.4 * se, "se {se}");
    let centre = f.kept as f64 / (n * sigma * length);
    println!("accepted {n} of {}, centre {centre}, se {se}", f.trials);
    assert!(centre.abs() < 3.0 * se, "centre {centre}, se {se}");
    // The control: the same filter over every attempt is the response of
    // a party that skips its test, and it finds the shift (20 standard
    // errors of 1.38e-3 from zero).
    let raw = f.all as f64 / (f.trials as f64 * sigma * length);
    let raw_se = 1.0 / (f.trials as f64).sqrt();
    println!("unrejected centre {raw}, shift {shift}, se {raw_se}");
    assert!((raw - shift).abs() < 5.0 * raw_se, "raw {raw}");

    // The bit is a coin of bias 1/M whatever the party holds: the largest
    // admitted secret, and one of half that shift across two rings.
    // Tolerance: five binomial standard deviations, 3.1e-3 at 2^19
    // attempts and 8.8e-3 at 2^16.
    let spike: Vec<i64> = (0..2 * PM60_D as i64)
        .map(|i| i64::from(i % 64 == 5) * 9 - (i % 2))
        .collect();
    let half = secret(&c, &spike, sigma / (2 * ALPHA) as f64);
    let half_shift = (norm_sq(&shift_of(&c, &half)) as f64).sqrt() / sigma;
    assert!(half_shift <= 0.5 / ALPHA as f64 && half_shift > 0.4999 / ALPHA as f64);
    assert!(norm_sq(&half) != norm_sq(&long));
    let other = filter(&c, &half, 2, CHUNKS, 1 << 10);
    for (i, f) in [&f, &other].into_iter().enumerate() {
        let rate = f.accepted as f64 / f.trials as f64;
        let tolerance = 5.0 * ((1.0 / m) * (1.0 - 1.0 / m) / f.trials as f64).sqrt();
        println!("secret {i}: rate {rate} of {}, 1/M {}", f.trials, 1.0 / m);
        assert!(
            (rate - 1.0 / m).abs() < tolerance,
            "secret {i}: rate {rate}"
        );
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

// `c W` on every coordinate of the rings that hold `wires`, the last ring
// padded with zeros as `Prover::new` pads it.
fn shifts(c: &[i8; PM60_D], wires: &[bool]) -> Vec<i64> {
    wires
        .chunks(PM60_D)
        .flat_map(|ring| {
            let mut w = [0; PM60_D];
            for (dst, &b) in w.iter_mut().zip(ring) {
                *dst = i64::from(b);
            }
            negacyclic(c, &w)
        })
        .collect()
}

// The opened bit of the shared predicate, and its traffic, through the
// two calls `opening` makes. One mask word per coordinate of every ring,
// padding included.
fn shared(
    c: &[i8; PM60_D],
    wires: &[bool],
    masks: &[u64],
    bits: usize,
    rng: &mut SplitMix,
) -> (bool, ChannelStats) {
    let rings = masks.len() / PM60_D;
    assert!(masks.len() == rings * PM60_D && wires.len().div_ceil(PM60_D) == rings);
    let w = xor_shares(wires, rng);
    let expanded: Vec<bool> = masks
        .iter()
        .flat_map(|&u| (0..bits).map(move |k| (u >> k) & 1 == 1))
        .collect();
    let m = xor_shares(&expanded, rng);
    let mut predicate = Predicate::new(rings, bits);
    for id in 0..3 {
        predicate.load(id, &w[id], wires.len(), &m[id]);
    }
    let mut parties = states();
    let mut channel = ChannelStats::default();
    let bit = predicate.check(parties.each_mut(), c, &mut channel).unwrap();
    assert!(channel.bytes_per_party >= predicate.and_gates() * rings / 8);
    (bit, channel)
}

fn random_wires(n: usize, rng: &mut SplitMix) -> Vec<bool> {
    (0..n).map(|_| rng.next() & 1 == 1).collect()
}

const HALF: i64 = 1 << (DATA_BITS - 1);
/// The least and the greatest response of the inner box.
const LOW: i64 = -HALF + BETA;
const HIGH: i64 = HALF - BETA - 1;

// The mask words `u = y + 2^(DATA_BITS - 1)` that give the responses `z`.
fn masks_for(z: &[i64], v: &[i64]) -> Vec<u64> {
    z.iter()
        .zip(v)
        .map(|(z, v)| {
            let u = z - v + HALF;
            assert!((0..2 * HALF).contains(&u));
            u as u64
        })
        .collect()
}

// Opens 1 with every response at an end of the inner box, and 0 once one
// coordinate of `at` moves one step past either end while all the others
// stay. Returns how many such single moves it opened.
fn boundary(c: &[i8; PM60_D], wires: &[bool], at: &[usize], label: &[u8]) -> usize {
    let mut rng = SplitMix::new(label);
    let v = shifts(c, wires);
    let n = v.len();
    assert!(v.iter().all(|x| x.abs() <= BETA));
    let open =
        |z: &[i64], rng: &mut SplitMix| shared(c, wires, &masks_for(z, &v), DATA_BITS, rng).0;
    assert!(open(&vec![LOW; n], &mut rng), "all at the low end");
    assert!(open(&vec![HIGH; n], &mut rng), "all at the high end");
    let base: Vec<i64> = (0..n)
        .map(|i| match i % 3 {
            0 => LOW,
            1 => HIGH,
            _ => LOW + (rng.next() % (HIGH - LOW) as u64) as i64,
        })
        .collect();
    assert!(open(&base, &mut rng), "mixed ends");
    let seed = rng.next();
    at.par_iter()
        .map(|&i| {
            let mut rng = SplitMix(seed ^ i as u64);
            // No mask reaches a response past the end that an extreme
            // shift already touches.
            let steps = [(LOW - 1, v[i] < BETA), (HIGH + 1, v[i] > -BETA)];
            let mut opened = 0;
            for (z, reachable) in steps {
                if reachable {
                    let mut moved = base.clone();
                    moved[i] = z;
                    assert!(!open(&moved, &mut rng), "coordinate {i} at {z}");
                    opened += 1;
                }
            }
            opened
        })
        .sum()
}

#[test]
fn data_predicate_opens_one_exactly_on_the_inner_box() {
    let ones = vec![true; PM60_D];
    // Wrapped products: (2 X^63 - X)(X^5 + X^63) = 1 - 2 X^4 - X^6 - 2 X^62.
    let mut wrap = [0i8; PM60_D];
    (wrap[1], wrap[63]) = (-1, 2);
    let mut wires = vec![false; PM60_D];
    (wires[5], wires[63]) = (true, true);
    let v = shifts(&wrap, &wires);
    assert_eq!((v[0], v[4], v[6], v[62]), (1, -2, -1, -2));
    assert_eq!(v.iter().filter(|&&x| x != 0).count(), 4);
    assert_eq!(boundary(&wrap, &wires, &[0, 4, 5, 6, 62], b"wrap"), 10);

    // The extreme shifts: the low end is the mask word 0, the high end
    // the mask word 2^DATA_BITS - 1.
    let v = shifts(&TWOS, &ones);
    assert_eq!((v[0], v[63]), (-124, BETA));
    assert_eq!(masks_for(&[LOW], &v[63..])[0], 0);
    assert_eq!(boundary(&TWOS, &ones, &[0, 63], b"twos"), 3);
    let minus = [-2; PM60_D];
    let v = shifts(&minus, &ones);
    assert_eq!((v[0], v[63]), (124, -BETA));
    assert_eq!(masks_for(&[HIGH], &v[63..])[0], (1 << DATA_BITS) - 1);
    assert_eq!(boundary(&minus, &ones, &[0, 63], b"minus twos"), 3);
    // No shift: the predicate on the mask alone.
    assert_eq!(boundary(&[0; PM60_D], &ones, &[0, 63], b"zero"), 4);

    // Lifts under the operator cut. Two rings, the second with 47 padding
    // coordinates that hold no wire and still carry a mask and a wrapped
    // shift: every coordinate of both.
    let mut rng = SplitMix::new(b"predicate boundary");
    for seed in [2, 3] {
        let c = low_lift(seed);
        let wires = random_wires(PM60_D + 17, &mut rng);
        let v = shifts(&c, &wires);
        assert!(v[PM60_D + 17..].iter().any(|&x| x > 0) && v.iter().any(|&x| x < 0));
        let at: Vec<usize> = (0..2 * PM60_D).collect();
        assert_eq!(boundary(&c, &wires, &at, &[b'p', seed]), 4 * PM60_D);
    }
    // 66 rings, two words of the bit-sliced circuit: the first ring, both
    // sides of the word boundary, and the last ring in its wires and in
    // its padding.
    let c = low_lift(2);
    let wires = random_wires(65 * PM60_D + 17, &mut rng);
    let at = [
        0,
        63 * PM60_D + 7,
        64 * PM60_D + 9,
        65 * PM60_D + 3,
        65 * PM60_D + 40,
        66 * PM60_D - 1,
    ];
    assert_eq!(boundary(&c, &wires, &at, b"two words"), 12);
    // Every AND gate is one bit per ring and party, on private links.
    let v = shifts(&c, &wires);
    let masks = masks_for(&vec![0; v.len()], &v);
    let (bit, traffic) = shared(&c, &wires, &masks, DATA_BITS, &mut rng);
    assert!(bit);
    assert_eq!(traffic.broadcast_bytes_per_party, 0);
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

// ------------------------------------------------------------ end to end

// One data ring per row and one equation between two hints: the all-zero
// and the all-one assignments of the 62 hint bits are both witnesses.
fn free_relation(ones: bool, rows: usize) -> Witness {
    let mut t = crate::table("free", 62);
    crate::linear(&mut t, [(2, 1), (3, -1)]);
    let mut w = Witness::new("free", &[]);
    w.table(t, rows, move |_, r| {
        r.put(if ones { (1 << 31) - 1 } else { 0 }, 31);
        r.put(if ones { (1 << 31) - 1 } else { 0 }, 31);
    });
    w
}

struct Opened {
    data: Vec<i64>,
    short: Vec<i64>,
    attempts: Attempts,
}

fn opened(vk: &VerifierKey, w: &Witness, rows: usize) -> Result<Opened> {
    let receipt = prove_rep3(vk, &w.statement, share_hints(w)?)?;
    assert!(vk.verify_co_spliff(&w.statement, &receipt.proof));
    let p = SpliffProof::from_bytes_co_spliff(&receipt.proof).ok_or("receipt")?;
    let (c, rest) = unpack_lift(PROFILE, &p.schnorr_digest, &p.rice_response).ok_or("lift")?;
    assert_eq!(c, lift(&p.schnorr_digest));
    assert!(terminal::operator_bound(&c, OPERATOR));
    let (_, rice) = split_hint(rest, RANK).ok_or("hint")?;
    let coords = w.srel.tables[0].num_wires as usize * rows;
    let width = coords.div_ceil(PM60_D) + bank_width(PROFILE, receipt.row_rounds, false);
    let z = rice_unpack(rice, width * PM60_D, K, 12 << K, u128::MAX).ok_or("response")?;
    let (data, short) = z.split_at(coords.next_multiple_of(PM60_D));
    Ok(Opened {
        data: data.to_vec(),
        short: short.to_vec(),
        attempts: receipt.attempts,
    })
}

#[derive(Default, Clone, Copy, Debug)]
struct Gates {
    receipts: usize,
    masks: usize,
    local: usize,
    accepts: [usize; 3],
    data: usize,
    opened: usize,
    /// Opened data coordinates outside the inner box.
    outside: usize,
}

impl Gates {
    fn plus(mut self, o: Self) -> Self {
        self.receipts += o.receipts;
        self.masks += o.masks;
        self.local += o.local;
        for (a, b) in self.accepts.iter_mut().zip(o.accepts) {
            *a += b;
        }
        self.data += o.data;
        self.opened += o.opened;
        self.outside += o.outside;
        self
    }
}

// What `opening` counted over `receipts` receipts of one witness of the
// widest direct relation.
fn gates(ones: bool, rows: usize, receipts: usize) -> std::result::Result<Gates, String> {
    let w = free_relation(ones, rows);
    let vk = VerifierKey::from_srel(w.srel.clone());
    let mut g = Gates::default();
    for _ in 0..receipts {
        let o = opened(&vk, &w, rows).map_err(|e| e.to_string())?;
        let a = o.attempts;
        g = g.plus(Gates {
            receipts: 1,
            masks: a.masks,
            local: a.local,
            accepts: a.accepts,
            data: a.data,
            opened: a.opened,
            outside: o.data.iter().filter(|z| !(LOW..=HIGH).contains(z)).count(),
        });
    }
    Ok(g)
}

// Every attempt of `opening` passes three gates in turn, and each has a
// rate that no witness moves:
//   the operator cut on the lift, a function of the digest alone;
//   three local bits, each a coin of bias 1/M = 0.716;
//   the data bit, (1 - 2 BETA / 2^26)^13312 = 0.950 on 208 data rings.
// 1024 receipts take about 3,150 masks, 2,930 lifts under the cut and
// 1,080 data predicates, of which about 53 open 0. Tolerances are five
// binomial standard deviations: 0.023 on the cut, 0.042 on a local bit,
// 0.045 on the three together and 0.033 on the data bit. A gate that
// always passes is off by 0.07, 0.28, 0.63 and 0.050.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "1024 receipts of the widest direct relation: release only"
)]
fn rep3_gates_reject_at_their_expected_rates() {
    const ROWS: usize = hop::MULTI / PM60_D;
    const CHUNKS: usize = 64;
    const PER: usize = 16;
    const LIFTS: usize = 1 << 16;
    let sd = |p: f64, n: usize| (p * (1.0 - p) / n as f64).sqrt();

    // The cut, from the lifts of 2^16 digests the protocol never drew.
    let under = (0..LIFTS as u32)
        .into_par_iter()
        .filter(|i| {
            let digest = blake3::hash(&i.to_le_bytes());
            terminal::profile_operator_bound(PROFILE, &lift(digest.as_bytes()))
        })
        .count();
    let cut = under as f64 / LIFTS as f64;
    assert!((cut - 0.93).abs() < 0.01, "operator cut passes {cut}");
    let m = (12.0 / ALPHA as f64 + 1.0 / (2.0 * (ALPHA * ALPHA) as f64)).exp();
    let coords = ROWS * PM60_D;
    let inside = (1.0 - (2 * BETA) as f64 / (1u64 << DATA_BITS) as f64).powi(coords as i32);
    assert!((1.0 / m - 0.716).abs() < 5e-4 && (inside - 0.9505).abs() < 5e-4);

    let chunks: Vec<Gates> = (0..CHUNKS)
        .into_par_iter()
        .map(|chunk| gates(chunk % 2 == 1, ROWS, PER))
        .collect::<std::result::Result<_, _>>()
        .unwrap();
    let by_witness: [Gates; 2] = array::from_fn(|ones| {
        chunks
            .iter()
            .skip(ones)
            .step_by(2)
            .fold(Gates::default(), |a, &b| a.plus(b))
    });
    let all = by_witness[0].plus(by_witness[1]);
    println!("cut {cut} 1/M {} data {inside}", 1.0 / m);
    println!("zeros {:?}\nones {:?}", by_witness[0], by_witness[1]);
    assert_eq!(all.receipts, CHUNKS * PER);

    let near = |seen: usize, n: usize, p: f64, slack: f64, what: &str| {
        let rate = seen as f64 / n as f64;
        assert!(
            (rate - p).abs() < 5.0 * sd(p, n) + slack,
            "{what}: {seen} of {n} is {rate}, expected {p}"
        );
    };
    near(
        all.local,
        all.masks,
        cut,
        5.0 * sd(cut, LIFTS),
        "operator cut",
    );
    for p in 0..3 {
        near(all.accepts[p], all.local, 1.0 / m, 0.0, "local bit");
    }
    near(all.data, all.local, m.powi(-3), 0.0, "three local bits");
    near(all.opened, all.data, inside, 0.0, "data bit");
    assert_eq!(all.outside, 0);
    // An opened response ends the loop but for the tail events of the
    // hint and the norm, which no receipt here should meet.
    assert_eq!(all.opened, all.receipts);

    // The same rates for both witnesses.
    let [a, b] = by_witness;
    let same = |x: (usize, usize), y: (usize, usize), p: f64, what: &str| {
        let gap = x.0 as f64 / x.1 as f64 - y.0 as f64 / y.1 as f64;
        let tolerance = 5.0 * (sd(p, x.1).powi(2) + sd(p, y.1).powi(2)).sqrt();
        assert!(gap.abs() < tolerance, "{what}: {x:?} against {y:?}");
    };
    same((a.local, a.masks), (b.local, b.masks), cut, "operator cut");
    same(
        (a.data, a.local),
        (b.data, b.local),
        m.powi(-3),
        "local bits",
    );
    same((a.opened, a.data), (b.opened, b.data), inside, "data bit");
}

#[test]
fn rep3_receipts_of_two_witnesses_open_the_same_boxes() -> Result<()> {
    const RECEIPTS: usize = 6;
    let witnesses = [free_relation(false, 4), free_relation(true, 4)];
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
            let o = opened(&vk, w, 4)?;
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
